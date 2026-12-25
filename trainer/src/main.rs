//! Trains Esper's king-bucketed evaluation network ("bucketed net", read by
//! src/bucketed.rs) with bullet, on the GPU: Apple Metal on macOS, CUDA elsewhere
//! (see Cargo.toml for AMD).
//!
//!   (768 x 10 king buckets, mirrored) -> 1024 per perspective, clipped ReLU,
//!   pairwise multiplied -> 2 x 512
//!   -> 16, squared clipped ReLU and clipped ReLU side by side -> 32 -> 1, one
//!   set of these layers for each of 8 material buckets.
//!
//! Workflow (see "A king-bucketed network" in the README):
//!
//!   esper-trainer convert out=data.bin  in1.txt in2.txt ...   # datagen text -> bulletformat
//!   bullet-utils shuffle --input data.bin --output shuf.bin --mem-used-mb 16000
//!   esper-trainer train data=shuf.bin out=checkpoints superbatches=400
//!   esper-trainer pack checkpoints/esper-400 my.esprnet
//!
//! then in the engine: `setoption name EvalFile value my.esprnet`.

use bullet::{
    game::{
        inputs::{Chess768, ChessBucketsMirrored, get_num_buckets},
        outputs::MaterialCount,
    },
    nn::{
        InitSettings, Shape,
        optimiser::{AdamW, AdamWParams},
    },
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{
        ValueTrainerBuilder,
        loader::{
            DirectSequentialDataLoader,
            sfbinpack::{MoveType, PieceType, TrainingDataEntry},
        },
    },
};
use bulletformat::ChessBoard;

mod binpack;
mod threat_net;
#[path = "../../src/threats.rs"]
mod threats;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::time::Instant;

const MAGIC: &[u8; 8] = b"ESPRBKT1";
/// With threat inputs: their weights follow the feature biases.
const MAGIC_THREATS: &[u8; 8] = b"ESPRBKT2";
/// The same two with layer 2 reading `2 * L2` inputs (`dual`): each layer 1
/// output squared-clipped, then each clipped.
const MAGIC_DUAL: &[u8; 8] = b"ESPRBKT3";
const MAGIC_DUAL_THREATS: &[u8; 8] = b"ESPRBKT4";
/// "ESPRBKT4" with any of `pairs`, `wide` and `heads` (see `Extras`): after
/// the king bucket layout comes a u32 saying which (bit 0 pairs, 1 wide,
/// 2 heads) and, with heads, the 192 bytes of `head_map`.
const MAGIC_NEXT: &[u8; 8] = b"ESPRBKT5";
const L2: usize = 16;
const L3: usize = 32;
const OUTPUT_BUCKETS: usize = 8;
/// Feature-transformer scale: weights and biases are stored as round(w * Q0)
/// in i16, so a clipped activation of 1.0 is Q0.
const Q0: i16 = 255;
/// First hidden layer weights are saved as floats; `pack` rounds each output's
/// row to i8 with its own scale, so the row's largest weight becomes +-127.
/// Centipawns per unit of network output.
const SCALE: i32 = 400;

/// `dual` (the default): layer 2 reads each layer 1 output twice, squared
/// clipped and clipped (as Stockfish does). The clipped copy keeps a gradient
/// of 1 just above zero, where the squared one's vanishes, and with it fewer
/// layer 1 outputs die (stay below zero on every position): in the networks
/// trained without it, 44 of the 128 were alive. Also with `dual`: layer 1
/// biases start at L1_BIAS_INIT instead of 0, layers 1 to 3 get no weight
/// decay (it shrank the dead outputs' weights to nothing), and layer 1 weights
/// stay within +-L1_CLIP, so one large weight does not coarsen the i8 step of
/// its whole row (`pack`). `dual=0` is the earlier network and recipe, for its
/// checkpoints.
const L1_BIAS_INIT: f32 = 0.1;
const L1_CLIP: f32 = 1.0;
/// Effective learning-rate multipliers for dense head weights under `dual`:
/// `l1w` sees 1,024 non-negative pairwise inputs every batch (vs sparse 1-in-1000
/// feature updates in `l0`), so full `lr` shifts `l1w @ hl1` ~30-150x faster than
/// `l1b` and slams neurons permanently below zero. Multiplying `l1w` by `s` in
/// the graph cancels in Adam's `m / sqrt(v)` and scales `W_eff = s * l1w`'s step
/// by `s` without changing AdamW or the engine format.
const L1_LR_SCALE: f32 = 0.05;
const L2_LR_SCALE: f32 = 0.2;
const L2_BIAS_INIT: f32 = 0.1;
/// Linear LR warmup across the start of superbatch 1 so bullet's uncorrected
/// AdamW `velocity` (`beta2 = 0.999`) warms up before `lr` hits full speed.
const WARMUP_BATCHES: usize = 1000;

/// True linear warmup over the first `warmup_batches` of superbatch 1,
/// delegating to `inner` afterwards. (bullet's `lr::Warmup` is hyperbolic.)
/// With `batches_per_superbatch` not 0 the warmup counts batches from the
/// start of the run and so may be longer than a superbatch (`schedule=wsd`,
/// or a `batch=` that leaves fewer than `WARMUP_BATCHES` in a superbatch);
/// with 0 it ends with superbatch 1 whatever its length, as it always has.
#[derive(Clone, Debug)]
pub struct LinearWarmup<LR: lr::LrScheduler> {
    pub inner: LR,
    pub warmup_batches: usize,
    pub batches_per_superbatch: usize,
}

impl<LR: lr::LrScheduler> lr::LrScheduler for LinearWarmup<LR> {
    fn lr(&self, batch: usize, superbatch: usize) -> f32 {
        let base = self.inner.lr(batch, superbatch);
        let (first, batch) = match self.batches_per_superbatch {
            0 => (superbatch == 1, batch),
            per => (true, superbatch.saturating_sub(1) * per + batch),
        };
        if first && batch < self.warmup_batches {
            base * ((batch + 1) as f32 / self.warmup_batches as f32)
        } else {
            base
        }
    }

    fn colourful(&self) -> String {
        format!("{}, linear warmup {} batches", self.inner.colourful(), self.warmup_batches)
    }
}

/// Positions in a batch (`batch=`) and batches in a superbatch (`batches=`)
/// when neither is given: 100 million positions a superbatch.
const BATCH_SIZE: usize = 16_384;
const BATCHES: usize = 6104;

/// Batches in a superbatch when `batches=` is not given: as many as keep a
/// superbatch about `BATCHES` x `BATCH_SIZE` positions with `batch` in each.
fn default_batches(batch: usize) -> usize {
    ((BATCHES * BATCH_SIZE) as f64 / batch.max(1) as f64).round().max(1.0) as usize
}

/// `schedule=wsd` without `warmup=` or `decay=`: these shares of the run, as
/// in Stockfish's recipe (one-cycle-warmup-pct, wsd-decay-pct).
const WSD_WARMUP_SHARE: f64 = 0.05;
const WSD_DECAY_SHARE: f64 = 0.45;

/// The learning rate after any warmup, by superbatch.
#[derive(Clone, Debug)]
pub enum Curve {
    /// `schedule=cosine` (the default): from `lr=` at superbatch 1 along a
    /// cosine to `lr-end=` at the last superbatch.
    Cosine(lr::CosineDecayLR),
    /// `schedule=wsd`, the stable and decay parts: `lr` until `decay`
    /// superbatches are left, then along a cosine to `end`, which the last
    /// superbatch has. The warmup before them is `LinearWarmup`'s.
    Wsd { lr: f32, end: f32, decay: usize, superbatches: usize },
}

impl lr::LrScheduler for Curve {
    fn lr(&self, batch: usize, superbatch: usize) -> f32 {
        match self {
            Curve::Cosine(c) => c.lr(batch, superbatch),
            &Curve::Wsd { lr, end, decay, superbatches } => {
                let stable = superbatches - decay;
                if superbatch <= stable {
                    lr
                } else if superbatch >= superbatches {
                    end
                } else {
                    let t = (superbatch - stable) as f32 / decay as f32;
                    end + (lr - end) * 0.5 * (1.0 + (std::f32::consts::PI * t).cos())
                }
            }
        }
    }

    fn colourful(&self) -> String {
        match self {
            Curve::Cosine(c) => c.colourful(),
            Curve::Wsd { lr, end, decay, superbatches } => format!(
                "{lr} to superbatch {}, then cosine decay to {end} at superbatch {superbatches}",
                superbatches - decay
            ),
        }
    }
}

/// The learning rate of a run of `superbatches` superbatches of `batches`
/// batches, from `lr=`, `lr-end=` (or its older name `final-lr=`), `schedule=`,
/// `warmup=` and `decay=`. `adam_warmup` is for the networks that warm up over
/// `WARMUP_BATCHES` at the start whatever the schedule; `spans` lets that
/// warmup run past superbatch 1 (see `LinearWarmup`).
fn lr_schedule(
    kv: &HashMap<String, String>,
    superbatches: usize,
    batches: usize,
    adam_warmup: bool,
    spans: bool,
) -> Result<LinearWarmup<Curve>, String> {
    let initial_lr: f32 = get(kv, "lr", 0.001)?;
    if kv.contains_key("lr-end") && kv.contains_key("final-lr") {
        return Err("lr-end= and final-lr= are the same option: give one".into());
    }
    let end_key = if kv.contains_key("final-lr") { "final-lr" } else { "lr-end" };
    let final_lr: f32 = get(kv, end_key, initial_lr * 0.3f32.powi(5))?;
    if !(initial_lr.is_finite() && initial_lr >= 0.0 && final_lr.is_finite() && final_lr >= 0.0) {
        return Err(format!("lr={initial_lr} and {end_key}={final_lr} must be numbers, not negative"));
    }
    let adam = if adam_warmup { WARMUP_BATCHES } else { 0 };
    match kv.get("schedule").map(String::as_str) {
        None | Some("cosine") => {
            if let Some(k) = ["warmup", "decay"].into_iter().find(|k| kv.contains_key(*k)) {
                return Err(format!("{k}= is for schedule=wsd"));
            }
            Ok(LinearWarmup {
                inner: Curve::Cosine(lr::CosineDecayLR { initial_lr, final_lr, final_superbatch: superbatches }),
                warmup_batches: adam,
                batches_per_superbatch: if spans { batches } else { 0 },
            })
        }
        Some("wsd") => {
            let share = |s: f64| (s * superbatches as f64).round() as usize;
            let warmup: usize = get(kv, "warmup", share(WSD_WARMUP_SHARE))?;
            let decay: usize = get(kv, "decay", share(WSD_DECAY_SHARE))?;
            if warmup.saturating_add(decay) > superbatches {
                return Err(format!("warmup={warmup} and decay={decay} are more than superbatches={superbatches}"));
            }
            Ok(LinearWarmup {
                inner: Curve::Wsd { lr: initial_lr, end: final_lr, decay, superbatches },
                warmup_batches: warmup.saturating_mul(batches).max(adam),
                batches_per_superbatch: batches,
            })
        }
        Some(v) => Err(format!("unknown schedule={v}: cosine or wsd")),
    }
}

/// `batch=` and `batches=`: positions in a batch and batches in a superbatch.
fn batch_sizes(kv: &HashMap<String, String>) -> Result<(usize, usize), String> {
    let batch: usize = get(kv, "batch", BATCH_SIZE)?;
    if batch == 0 {
        return Err("batch must be at least 1".into());
    }
    let batches: usize = get(kv, "batches", default_batches(batch))?;
    if batches == 0 {
        return Err("batches must be at least 1".into());
    }
    Ok((batch, batches))
}

/// `init=CHECKPOINT`: the checkpoint whose weights a new run starts from, as
/// against `resume=`, which carries on the checkpoint's own run.
fn init(kv: &HashMap<String, String>, start: usize) -> Result<Option<String>, String> {
    let Some(ckpt) = kv.get("init") else { return Ok(None) };
    if kv.contains_key("resume") {
        return Err("init= starts a new run from a checkpoint's weights and resume= continues a run: give one".into());
    }
    if start != 1 {
        return Err(format!(
            "init= starts a new run at superbatch 1, not start={start}; to carry on a run begun with init=, \
             use resume= with one of its own checkpoints"
        ));
    }
    let weights = format!("{ckpt}/optimiser_state/weights.bin");
    if !std::path::Path::new(&weights).is_file() {
        return Err(format!("init={ckpt}: no {weights}"));
    }
    Ok(Some(ckpt.clone()))
}

/// Layer 2's input count.
const fn l2_inputs(dual: bool) -> usize {
    if dual { 2 * L2 } else { L2 }
}

const fn l1_scale(dual: bool) -> f32 {
    if dual { L1_LR_SCALE } else { 1.0 }
}

const fn l2_scale(dual: bool) -> f32 {
    if dual { L2_LR_SCALE } else { 1.0 }
}

fn dual(kv: &HashMap<String, String>) -> Result<bool, String> {
    match kv.get("dual").map(String::as_str) {
        None | Some("1") | Some("true") => Ok(true),
        Some("0") | Some("false") => Ok(false),
        Some(v) => Err(format!("bad value for dual: {v} (0 or 1)")),
    }
}

/// Three additions to `arch=threats` (with `dual`), each on its own switch and
/// each taken from Stockfish's network:
///
///   `pairs=1`  pawn-pair inputs (src/threats.rs), their weights after the
///              threat inputs' in the same table;
///   `wide=1`   the output layer reads both hidden layers, each squared
///              clipped and clipped (2 * L2 + 2 * L3 inputs), and the last two
///              sums of layer 1 go straight to the output, one added and one
///              subtracted;
///   `heads=1`  the later layers are chosen by material (`STORED_HEADS`)
///              instead of by piece count alone.
#[derive(Clone, Copy, Default)]
pub struct Extras {
    pub pairs: bool,
    pub wide: bool,
    pub heads: bool,
}

impl Extras {
    fn any(&self) -> bool {
        self.pairs || self.wide || self.heads
    }

    /// Threat inputs and, after them, pawn-pair inputs.
    pub fn threat_inputs(&self) -> usize {
        threats::COUNT + if self.pairs { threats::PAIRS } else { 0 }
    }

    /// Sets of later layers.
    pub fn head_count(&self) -> usize {
        if self.heads { STORED_HEADS.len() } else { OUTPUT_BUCKETS }
    }

    pub fn l3_inputs(&self) -> usize {
        if self.wide { 2 * L2 + 2 * L3 } else { L3 }
    }
}

fn switch(kv: &HashMap<String, String>, k: &str) -> Result<bool, String> {
    match kv.get(k).map(String::as_str) {
        None | Some("0") | Some("false") => Ok(false),
        Some("1") | Some("true") => Ok(true),
        Some(v) => Err(format!("bad value for {k}: {v} (0 or 1)")),
    }
}

fn extras(kv: &HashMap<String, String>) -> Result<Extras, String> {
    let x = Extras { pairs: switch(kv, "pairs")?, wide: switch(kv, "wide")?, heads: switch(kv, "heads")? };
    if x.any() && !(with_threats(kv) && dual(kv)?) {
        return Err("pairs=1, wide=1 and heads=1 are for arch=threats, without dual=0".into());
    }
    Ok(x)
}

/// The kinds of position (`threats::raw_head`) that get a set of later layers
/// of their own with `heads=1`: those that are at least 0.08% of the training
/// positions, as `esper-trainer heads min-share=0.08` counts them in the first
/// 33 million of test80-mix7 (98.9% of the positions together). A network
/// trained with one list cannot be packed or resumed with another.
#[rustfmt::skip]
const STORED_HEADS: &[u8] = &[
    2, 4, 22, 24, 25, 26, 27, 29, 33, 39, 42, 44, 45, 48, 49, 50,
    51, 55, 57, 61, 63, 66, 67, 68, 69, 72, 73, 75, 79, 85, 90, 91,
    93, 96, 97, 103, 109, 115, 121, 139, 145, 163, 187,
];

/// The set of later layers (an index into `STORED_HEADS`) each kind of
/// position uses: its own, or else the nearest kind's that has one. Nearest
/// is by piece-count band first, then by which sides have a queen, then by
/// where the pawns are, then by the number of pieces.
pub fn head_map() -> [u8; threats::RAW_HEADS] {
    let parts = |h: usize| [h / 24, h / 6 % 4, h / 2 % 3, h % 2];
    std::array::from_fn(|raw| {
        let p = parts(raw);
        let cost = |&s: &u8| {
            let q = parts(s as usize);
            16 * p[0].abs_diff(q[0]) + 4 * (p[1] ^ q[1]).count_ones() as usize + 2 * p[2].abs_diff(q[2]) + p[3].abs_diff(q[3])
        };
        (0..STORED_HEADS.len()).min_by_key(|&i| cost(&STORED_HEADS[i])).unwrap() as u8
    })
}

/// The kind of position `pos` is.
pub fn raw_head(pos: &ChessBoard) -> usize {
    let (mut queens, mut officers, mut pawns, mut pieces) = ([false; 2], [0u32; 2], 0u64, 0);
    for (pc, sq) in pos.into_iter() {
        let (theirs, kind) = (usize::from(pc & 8 > 0), pc & 7);
        pieces += 1;
        match kind {
            0 => pawns |= 1 << sq,
            1..=4 => {
                officers[theirs] += 1;
                queens[theirs] |= kind == 4;
            }
            _ => {}
        }
    }
    threats::raw_head(pieces, queens, pawns, officers[0].max(officers[1]))
}

/// Optimiser settings of layers 1 to 3 for `dual`; none for the earlier recipe.
fn head_params(dual: bool) -> Vec<(&'static str, AdamWParams)> {
    if !dual {
        return Vec::new();
    }
    let no_decay = AdamWParams { decay: 0.0, ..Default::default() };
    let l1w = AdamWParams { max_weight: L1_CLIP / L1_LR_SCALE, min_weight: -L1_CLIP / L1_LR_SCALE, ..no_decay };
    let l2w = AdamWParams { max_weight: 1.98 / L2_LR_SCALE, min_weight: -1.98 / L2_LR_SCALE, ..no_decay };
    vec![("l1w", l1w), ("l1b", no_decay), ("l2w", l2w), ("l2b", no_decay), ("l3w", no_decay), ("l3b", no_decay)]
}

/// King buckets for the king's square on files a-d, from the perspective's own
/// first rank up; a king on files e-h uses the mirror square, and the board is
/// mirrored for it.
#[rustfmt::skip]
const BUCKET_LAYOUT: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    8, 8, 8, 8,
    8, 8, 8, 8,
    9, 9, 9, 9,
    9, 9, 9, 9,
];

/// A finer layout, `buckets=16`: every square of the first two ranks, then
/// coarser toward the far side.
#[rustfmt::skip]
const BUCKET_LAYOUT_16: [usize; 32] = [
     0,  1,  2,  3,
     4,  5,  6,  7,
     8,  9, 10, 11,
     8,  9, 10, 11,
    12, 12, 13, 13,
    12, 12, 13, 13,
    14, 14, 15, 15,
    14, 14, 15, 15,
];

/// `buckets=10` (the default) or `buckets=16`: the king bucket layout.
fn layout(kv: &HashMap<String, String>) -> Result<[usize; 32], String> {
    match kv.get("buckets").map(String::as_str) {
        None | Some("10") => Ok(BUCKET_LAYOUT),
        Some("16") => Ok(BUCKET_LAYOUT_16),
        Some(b) => Err(format!("unknown buckets={b}: 10 or 16")),
    }
}

/// Byte value of a pairwise product of 1.0: the engine computes `(a * b) >> 9`
/// from clipped activations `a`, `b` in 0..=Q0 (src/bucketed.rs, PRODUCT_SHIFT).
const PRODUCT_SCALE: f32 = (Q0 as f32 * Q0 as f32) / 512.0;

/// `qat` (quantisation-aware training): the forward pass rounds as the engine
/// does, with gradients passed straight through. Feature weights and biases
/// become multiples of 1/Q0 (the factoriser is added first, as `pack` stores
/// the sum), and each pairwise product is truncated to the engine's byte.
/// Layer 1's i8 rows are not simulated: `pack` gives each row its own step,
/// and bullet's fake quantisation takes one scale per tensor.
macro_rules! make_trainer {
    ($hl:expr, $layout:expr, $qat:expr, $dual:expr) => {{
        let hl: usize = $hl;
        let layout: [usize; 32] = $layout;
        let ib: usize = get_num_buckets(&layout);
        let qat: bool = $qat;
        let dual: bool = $dual;
        let s1: f32 = l1_scale(dual);
        let s2: f32 = l2_scale(dual);
        let mut trainer = ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(ChessBucketsMirrored::new(layout))
            .output_buckets(MaterialCount::<OUTPUT_BUCKETS>)
            .save_format(&[
                // Factoriser folded into every bucket: one row of `hl` per feature.
                SavedFormat::id("l0w")
                    .transform(move |store, weights| {
                        let f = store.get("l0f").values.f32().repeat(ib);
                        weights.into_iter().zip(f).map(|(a, b)| a + b).collect()
                    })
                    .round()
                    .quantise::<i16>(Q0),
                SavedFormat::id("l0b").round().quantise::<i16>(Q0),
                // One row of `hl` inputs per output (bucket-major).
                SavedFormat::id("l1w").transform(move |_, w| w.into_iter().map(|v| v * s1).collect()).transpose(),
                SavedFormat::id("l1b"),
                SavedFormat::id("l2w").transform(move |_, w| w.into_iter().map(|v| v * s2).collect()).transpose(),
                SavedFormat::id("l2b"),
                SavedFormat::id("l3w").transpose(),
                SavedFormat::id("l3b"),
            ])
            .loss_fn(|output, target| output.sigmoid().squared_error(target))
            .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
                let l0f = builder.new_weights("l0f", Shape::new(hl, 768), InitSettings::Zeroed);
                let mut l0 = builder.new_affine("l0", 768 * ib, hl);
                l0.init_with_effective_input_size(32);
                l0.weights = l0.weights + l0f.repeat(ib);
                if qat {
                    l0.weights = l0.weights.faux_quantise(Q0 as f32, true);
                    l0.bias = l0.bias.faux_quantise(Q0 as f32, true);
                }

                let l1_std = if dual { (1.0 / hl as f32).sqrt() / s1 } else { (2.0 / hl as f32).sqrt() };
                let l1w = builder.new_weights(
                    "l1w",
                    Shape::new(OUTPUT_BUCKETS * L2, hl),
                    InitSettings::Normal { mean: 0.0, stdev: l1_std },
                );
                let l1_bias =
                    if dual { InitSettings::Normal { mean: L1_BIAS_INIT, stdev: 0.0 } } else { InitSettings::Zeroed };
                let l1b = builder.new_weights("l1b", Shape::new(OUTPUT_BUCKETS * L2, 1), l1_bias);
                let l2_in = l2_inputs(dual);
                let l2_std = if dual { (1.0 / l2_in as f32).sqrt() / s2 } else { (1.0 / l2_in as f32).sqrt() };
                let l2w = builder.new_weights(
                    "l2w",
                    Shape::new(OUTPUT_BUCKETS * L3, l2_in),
                    InitSettings::Normal { mean: 0.0, stdev: l2_std },
                );
                let l2_bias =
                    if dual { InitSettings::Normal { mean: L2_BIAS_INIT, stdev: 0.0 } } else { InitSettings::Zeroed };
                let l2b = builder.new_weights("l2b", Shape::new(OUTPUT_BUCKETS * L3, 1), l2_bias);
                let l3 = builder.new_affine("l3", L3, OUTPUT_BUCKETS);

                let ft = |input, start, end| l0.slice(start, end).forward(input).crelu();
                let stm_hidden = ft(stm_inputs, 0, hl / 2) * ft(stm_inputs, hl / 2, hl);
                let ntm_hidden = ft(ntm_inputs, 0, hl / 2) * ft(ntm_inputs, hl / 2, hl);

                let mut hl1 = stm_hidden.concat(ntm_hidden);
                if qat {
                    // Products are >= 0, so truncating is the engine's shift.
                    hl1 = hl1.faux_quantise(PRODUCT_SCALE, false);
                }
                let x = if dual {
                    l1w.matmul(hl1).select(output_buckets) * s1 + l1b.select(output_buckets)
                } else {
                    (l1w.matmul(hl1) + l1b).select(output_buckets)
                };
                let hl2 = if dual { x.screlu().concat(x.crelu()) } else { x.screlu() };
                let hl3 = if dual {
                    (l2w.matmul(hl2).select(output_buckets) * s2 + l2b.select(output_buckets)).screlu()
                } else {
                    (l2w.matmul(hl2) + l2b).select(output_buckets).screlu()
                };
                l3.forward(hl3).select(output_buckets)
            });
        // The factoriser is added to every bucket's weights: keep both small
        // enough that their sum still fits the i16 range after scaling by Q0.
        let clip = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
        trainer.optimiser.set_params_for_weight("l0w", clip);
        trainer.optimiser.set_params_for_weight("l0f", clip);
        for (id, params) in head_params(dual) {
            trainer.optimiser.set_params_for_weight(id, params);
        }
        trainer
    }};
}

/// The small network (src/small.rs, "ESPRNET1"), the same design `tools/train.py`
/// trains: 768 -> H per perspective, squared clipped ReLU -> 1. Trained here
/// with `arch=small` to compare bullet with train.py on equal terms.
const SMALL_MAGIC: &[u8; 8] = b"ESPRNET1";
const QA: i16 = 255;
const QB: i16 = 64;

macro_rules! make_small_trainer {
    ($hl:expr) => {{
        let hl: usize = $hl;
        ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(Chess768)
            .save_format(&[
                SavedFormat::id("l0w").round().quantise::<i16>(QA),
                SavedFormat::id("l0b").round().quantise::<i16>(QA),
                SavedFormat::id("l1w").round().quantise::<i16>(QB),
                SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
            ])
            .loss_fn(|output, target| output.sigmoid().squared_error(target))
            .build(|builder, stm_inputs, ntm_inputs| {
                let l0 = builder.new_affine("l0", 768, hl);
                let l1 = builder.new_affine("l1", 2 * hl, 1);
                let hidden = l0.forward(stm_inputs).screlu().concat(l0.forward(ntm_inputs).screlu());
                l1.forward(hidden)
            })
    }};
}

/// `arch=bucketed` (the default) or `arch=small`, and its default width.
fn arch(kv: &HashMap<String, String>) -> Result<(bool, usize), String> {
    let small = match kv.get("arch").map(String::as_str) {
        None | Some("bucketed") | Some("threats") => false,
        Some("small") => true,
        Some(a) => return Err(format!("unknown arch={a}: bucketed, threats or small")),
    };
    let hl = get(kv, "hidden", if small { 256 } else { 1024 })?;
    Ok((small, hl))
}

/// `qat=1` (or `true`): quantisation-aware training of the bucketed network,
/// with or without threat inputs.
fn qat(kv: &HashMap<String, String>, small: bool) -> Result<bool, String> {
    let on = match kv.get("qat").map(String::as_str) {
        None | Some("0") | Some("false") => false,
        Some("1") | Some("true") => true,
        Some(v) => return Err(format!("bad value for qat: {v} (0 or 1)")),
    };
    if on && small {
        return Err("qat is for the bucketed network, not arch=small".into());
    }
    Ok(on)
}

/// `arch=threats`: the bucketed network with threat inputs (threat_net.rs).
fn with_threats(kv: &HashMap<String, String>) -> bool {
    kv.get("arch").is_some_and(|a| a == "threats")
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("convert") => convert(&args[1..]),
        Some("train") => train(&args[1..]),
        Some("pack") => pack(&args[1..]),
        Some("eval") => eval(&args[1..]),
        Some("heads") => heads(&args[1..]),
        Some("sample") => sample(&args[1..]),
        _ => Err(USAGE.to_string()),
    };
    if let Err(e) = result {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

const USAGE: &str = "usage:
  esper-trainer convert out=FILE IN...          datagen text or train.py .packed -> bulletformat
  esper-trainer train data=FILE[,FILE...] [out=DIR] [superbatches=400] [batches=6104] [hidden=1024]
                      [lr=0.001] [lr-end=LR*0.3^5] [wdl=0.75] [threads=4] [save=10] [resume=CHECKPOINT start=N] [stop=N]
                      [batch=16384]  (positions in a batch; without batches=, a superbatch stays
                      about 6104 x 16384 positions, so batch=131072 means batches=763)
                      [schedule=cosine|wsd] [warmup=N] [decay=N]  (cosine: from lr at superbatch 1 to
                      lr-end at the last; wsd: a linear warmup over the first warmup= superbatches,
                      5% of them if not given, then lr, then a cosine to lr-end over the last decay=,
                      45% if not given. final-lr= is the older name of lr-end=)
                      [init=CHECKPOINT]  (a new run, from superbatch 1 with its own schedule, that
                      starts from the checkpoint's weights and not its optimiser state; resume=
                      continues the checkpoint's own run and loads both)
                      [loss=sf]  (arch=threats with binpack=: Stockfish's loss, not squared error)
                      [filter=sf]  (binpack=: Stockfish's choice of positions on top of Esper's)
                      [qat=1]  (train with the engine's rounding simulated; best for the
                      last superbatches, resumed from a checkpoint trained without it)
  esper-trainer train binpack=FILE_OR_DIR[,...] [buffer-mb=4096] [units-per-cp=2.7] ...
                      Stockfish .binpack data instead of data= (a directory means every .binpack
                      file in it; positions are filtered and shuffled buffer-mb megabytes at a
                      time as they are read; a score of units-per-cp counts as one centipawn;
                      with start=N reading starts about where superbatch N-1 left off, or at
                      byte skip-bytes=B of the files end to end, skip-bytes=0 for the start)
  esper-trainer pack CHECKPOINT OUT.esprnet [hidden=1024]
  esper-trainer eval CHECKPOINT [hidden=1024] [qat=1] FEN...   (bullet's own float evaluation,
                      centipawns; qat=1 with the engine's rounding simulated)

  dual=0 with train, pack or eval: the earlier layer 1 (squared clipped ReLU only, layer 1
                      to 3 weight decay, no layer 1 clip), for checkpoints trained with it

  arch=threats with train, pack or eval: the bucketed network with threat inputs
  pairs=1, wide=1, heads=1 with arch=threats (train, pack or eval): pawn-pair inputs; the output
                      layer reading both hidden layers; later layers chosen by material
  esper-trainer heads binpack=FILE[,...] [positions=20000000] [min-share=0.1]
                      how the training positions divide over the kinds of position heads=1
                      tells apart, and the list of those at least min-share percent of them
  esper-trainer sample binpack=FILE out=FILE [positions=2000000] [chunks=2000] [threads=8] [seed=0]
                      training positions from chunks spread evenly over the file, as text:
                      FEN | score | result | ply | move, with score (the file's own units)
                      and result (-1, 0, 1) for the side to move; tools/hardpos.py reads it
  buckets=16 with train, pack or eval: 16 king buckets instead of 10
  arch=small with train, pack or eval: the small network instead (768 -> hidden, default 256, x2 -> 1)";

/// Splits `key=value` arguments from plain ones.
fn parse(args: &[String]) -> (HashMap<String, String>, Vec<String>) {
    let mut kv = HashMap::new();
    let mut rest = Vec::new();
    for a in args {
        match a.split_once('=') {
            Some((k, v)) if !k.contains(' ') && !k.contains('/') => {
                kv.insert(k.to_string(), v.to_string());
            }
            _ => rest.push(a.clone()),
        }
    }
    (kv, rest)
}

fn get<T: std::str::FromStr>(kv: &HashMap<String, String>, k: &str, default: T) -> Result<T, String> {
    match kv.get(k) {
        Some(v) => v.parse().map_err(|_| format!("bad value for {k}: {v}")),
        None => Ok(default),
    }
}

fn convert(args: &[String]) -> Result<(), String> {
    let (kv, inputs) = parse(args);
    let out = kv.get("out").ok_or("convert needs out=FILE")?;
    if inputs.is_empty() {
        return Err("convert needs at least one input file".into());
    }
    let start = Instant::now();
    let mut w = BufWriter::with_capacity(1 << 22, std::fs::File::create(out).map_err(|e| format!("{out}: {e}"))?);
    let (mut good, mut bad) = (0u64, 0u64);
    let mut results = [0u64; 3];
    let mut emit = |b: ChessBoard| -> Result<(), String> {
        results[b.result as usize] += 1;
        // SAFETY: ChessBoard is repr(C), 32 bytes of plain integers.
        let bytes: &[u8; 32] = unsafe { &*(&b as *const ChessBoard as *const [u8; 32]) };
        w.write_all(bytes).map_err(|e| format!("{out}: {e}"))?;
        good += 1;
        if good % 50_000_000 == 0 {
            eprintln!("{good} positions, {:.0}/s", good as f64 / start.elapsed().as_secs_f64());
        }
        Ok(())
    };
    for path in &inputs {
        let f = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let mut r = BufReader::with_capacity(1 << 22, f);
        let packed = r.fill_buf().map_err(|e| format!("{path}: {e}"))?.starts_with(PACKED_MAGIC);
        if packed {
            bad += convert_packed(path, &mut r, &mut emit)?;
            continue;
        }
        let mut line = String::new();
        loop {
            line.clear();
            if r.read_line(&mut line).map_err(|e| format!("{path}: {e}"))? == 0 {
                break;
            }
            let l = line.trim_end();
            if l.is_empty() {
                continue;
            }
            match l.parse::<ChessBoard>() {
                Ok(b) => emit(b)?,
                Err(_) => bad += 1,
            }
        }
    }
    drop(emit);
    w.flush().map_err(|e| format!("{out}: {e}"))?;
    println!(
        "{good} positions written to {out} ({bad} unreadable skipped) in {:.0} s; \
         side to move won {}, drew {}, lost {}",
        start.elapsed().as_secs_f64(),
        results[2],
        results[1],
        results[0]
    );
    Ok(())
}

/// `tools/train.py`'s packed files (`<text>.packed`): a 32-byte header (magic,
/// position count, ...) then 32-byte records: occupancy (bit 0 = a1), pieces
/// in square order at 4 bits each, low nibble first, as indices into
/// "PNBRQKpnbrqk"; score (centipawns, White's view, i16); result for White
/// (0, 1, 2); side to move (0 White); 4 bytes padding.
const PACKED_MAGIC: &[u8] = b"ESPRPOS1";

fn convert_packed(
    path: &str,
    r: &mut impl std::io::Read,
    emit: &mut impl FnMut(ChessBoard) -> Result<(), String>,
) -> Result<u64, String> {
    let io = |e: std::io::Error| format!("{path}: {e}");
    let mut head = [0u8; 32];
    r.read_exact(&mut head).map_err(io)?;
    let count = u64::from_le_bytes(head[8..16].try_into().unwrap());
    let mut bad = 0;
    let mut rec = [0u8; 32];
    for _ in 0..count {
        r.read_exact(&mut rec).map_err(io)?;
        let occ = u64::from_le_bytes(rec[0..8].try_into().unwrap());
        let score = i16::from_le_bytes([rec[24], rec[25]]);
        let (result, stm) = (rec[26], rec[27]);
        let mut bbs = [0u64; 8];
        let mut ok = occ.count_ones() <= 32 && result <= 2 && stm <= 1;
        let mut o = occ;
        let mut idx = 0;
        while o != 0 && ok {
            let sq = o.trailing_zeros();
            o &= o - 1;
            let code = (rec[8 + idx / 2] >> (4 * (idx & 1))) & 15;
            idx += 1;
            if code >= 12 {
                ok = false;
                break;
            }
            bbs[(code / 6) as usize] |= 1 << sq;
            bbs[2 + (code % 6) as usize] |= 1 << sq;
        }
        match ok.then(|| ChessBoard::from_raw(bbs, stm as usize, score, result as f32 / 2.0)) {
            Some(Ok(b)) => emit(b)?,
            _ => bad += 1,
        }
    }
    Ok(bad)
}

fn train(args: &[String]) -> Result<(), String> {
    let (kv, rest) = parse(args);
    if !rest.is_empty() {
        return Err(format!("unexpected arguments: {rest:?}"));
    }
    let list = |k: &str| -> Vec<String> {
        kv.get(k).map(|v| v.split(',').filter(|p| !p.is_empty()).map(str::to_string).collect()).unwrap_or_default()
    };
    let (data, mut binpacks) = (list("data"), Vec::new());
    for d in &data {
        let len = std::fs::metadata(d).map_err(|e| format!("{d}: {e}"))?.len();
        if len == 0 || len % 32 != 0 {
            return Err(format!("{d}: not a bulletformat file ({len} bytes)"));
        }
    }
    for p in list("binpack") {
        let meta = std::fs::metadata(&p).map_err(|e| format!("{p}: {e}"))?;
        if meta.is_dir() {
            let mut found: Vec<String> = std::fs::read_dir(&p)
                .map_err(|e| format!("{p}: {e}"))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|f| f.extension().is_some_and(|x| x == "binpack"))
                .map(|f| f.to_string_lossy().into_owned())
                .collect();
            if found.is_empty() {
                return Err(format!("{p}: no .binpack files in this directory"));
            }
            found.sort();
            binpacks.extend(found);
        } else if meta.len() == 0 {
            return Err(format!("{p}: empty file"));
        } else {
            binpacks.push(p);
        }
    }
    match (data.is_empty(), binpacks.is_empty()) {
        (true, true) => return Err("train needs data=FILE or binpack=FILE".into()),
        (false, false) => return Err("train takes data= or binpack=, not both".into()),
        _ => {}
    }
    let buffer_mb: usize = get(&kv, "buffer-mb", 4096)?;
    let skip_bytes: Option<u64> = kv.get("skip-bytes").map(|v| v.parse().map_err(|_| format!("bad skip-bytes: {v}"))).transpose()?;
    // Stockfish's data is scored in its internal units, not centipawns: a
    // score of about 270 there wins as often as 100 centipawns in Esper's own
    // games and in CCRL's (measured on the 2023 test80 files). Dividing by this
    // keeps the network's output in the centipawns the search expects.
    let units_per_cp: f32 = get(&kv, "units-per-cp", if binpacks.is_empty() { 1.0 } else { BINPACK_UNITS_PER_CP })?;
    if !(0.1..=100.0).contains(&units_per_cp) {
        return Err(format!("units-per-cp out of range: {units_per_cp}"));
    }
    let out: String = get(&kv, "out", "checkpoints".to_string())?;
    let superbatches: usize = get(&kv, "superbatches", 400)?;
    let (batch, batches) = batch_sizes(&kv)?;
    let (small, hl) = arch(&kv)?;
    let qat = qat(&kv, small)?;
    let dual = dual(&kv)?;
    let layout = layout(&kv)?;
    let lr_scheduler = lr_schedule(&kv, superbatches, batches, dual && !small, kv.contains_key("batch"))?;
    let wdl: f32 = get(&kv, "wdl", 0.75)?;
    let loss = match kv.get("loss").map(String::as_str) {
        None | Some("squared") => threat_net::Loss::Squared,
        Some("sf") if with_threats(&kv) && !binpacks.is_empty() => threat_net::Loss::Stockfish,
        Some("sf") => return Err("loss=sf is for arch=threats with binpack= data".into()),
        Some(v) => return Err(format!("unknown loss={v}: squared or sf")),
    };
    let threads: usize = get(&kv, "threads", 4)?;
    let save_rate: usize = get(&kv, "save", 10)?;
    let start: usize = get(&kv, "start", 1)?;
    let stop: usize = get(&kv, "stop", superbatches)?;
    if stop < start || stop > superbatches {
        return Err(format!("stop={stop} must be from start ({start}) to superbatches ({superbatches})"));
    }
    if hl % 64 != 0 {
        return Err("hidden must be a multiple of 64".into());
    }
    let init = init(&kv, start)?;
    if ["batch", "schedule", "lr-end", "init"].iter().any(|k| kv.contains_key(*k)) {
        use lr::LrScheduler;
        println!("Learning rate          : {}", lr_scheduler.colourful());
        if let Some(ckpt) = &init {
            println!("Starting weights       : {ckpt} (weights only: a new run)");
        }
    }

    let schedule = TrainingSchedule {
        net_id: "esper".to_string(),
        eval_scale: SCALE as f32 * units_per_cp,
        steps: TrainingSteps {
            batch_size: batch,
            batches_per_superbatch: batches,
            start_superbatch: start,
            end_superbatch: stop,
        },
        wdl_scheduler: wdl::ConstantWDL { value: wdl },
        lr_scheduler: lr_scheduler.clone(),
        save_rate,
    };
    let settings = LocalSettings { threads, test_set: None, output_directory: &out, batch_queue_size: 32 };
    // The two networks and the two kinds of data are four different types.
    macro_rules! run {
        ($loader:expr) => {{
            let loader = $loader;
            if with_threats(&kv) {
                let cfg = threat_net::Config {
                    hl,
                    layout,
                    out: out.clone(),
                    resume: kv.get("resume").cloned(),
                    init: init.clone(),
                    start,
                    stop,
                    qat,
                    dual,
                    extras: extras(&kv)?,
                    batch,
                    batches,
                    lr_schedule: lr_scheduler.clone(),
                    wdl,
                    eval_scale: SCALE as f32 * units_per_cp,
                    loss,
                    threads,
                    save_rate,
                };
                threat_net::run(&cfg, loader)?;
            } else if small {
                let mut trainer = make_small_trainer!(hl);
                if let Some(ckpt) = kv.get("resume") {
                    trainer.load_from_checkpoint(ckpt);
                }
                if let Some(ckpt) = &init {
                    let weights = format!("{ckpt}/optimiser_state/weights.bin");
                    trainer.optimiser.load_weights_from_file(&weights).map_err(|e| format!("{ckpt}: {e:?}"))?;
                }
                trainer.run(&schedule, &settings, &loader);
            } else {
                let mut trainer = make_trainer!(hl, layout, qat, dual);
                if let Some(ckpt) = kv.get("resume") {
                    trainer.load_from_checkpoint(ckpt);
                }
                if let Some(ckpt) = &init {
                    let weights = format!("{ckpt}/optimiser_state/weights.bin");
                    trainer.optimiser.load_weights_from_file(&weights).map_err(|e| format!("{ckpt}: {e:?}"))?;
                }
                trainer.run(&schedule, &settings, &loader);
            }
        }};
    }
    if binpacks.is_empty() {
        let paths: Vec<&str> = data.iter().map(String::as_str).collect();
        run!(DirectSequentialDataLoader::new(&paths));
    } else {
        println!("{} binpack file(s), the first {}", binpacks.len(), binpacks[0]);
        let paths: Vec<&str> = binpacks.iter().map(String::as_str).collect();
        let filter: fn(&TrainingDataEntry) -> bool = match kv.get("filter").map(String::as_str) {
            None | Some("esper") => keep_binpack_entry,
            Some("sf") => {
                sf_prepare(&paths);
                keep_sf
            }
            Some(v) => return Err(format!("unknown filter={v}: esper or sf")),
        };
        run!(binpack::BinpackLoader::new(&paths, buffer_mb, threads, filter, skip_bytes));
    }
    Ok(())
}

/// Stockfish internal score units per centipawn of Esper's, for `binpack=` data.
const BINPACK_UNITS_PER_CP: f32 = 2.7;

/// Which binpack positions are trained on: the usual choice for Stockfish data,
/// and what `esper datagen` keeps of its own games. Not the opening, not a
/// position in check or one where the move played is a capture or promotion
/// (their scores are not quiet), and no missing or mate scores. Some files
/// hold entries with no move at all, which are dropped before the board is asked
/// about the move's squares.
fn keep_binpack_entry(entry: &TrainingDataEntry) -> bool {
    entry.ply >= 16
        && entry.mv.from().index() < 64
        && entry.mv.to().index() < 64
        && !entry.pos.is_checked(entry.pos.side_to_move())
        && entry.score.unsigned_abs() <= 10_000
        && entry.mv.mtype() == MoveType::Normal
        && entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None
}

/// `filter=sf`: the positions Stockfish's trainer (nnue-pytorch, data_loader/cpp/
/// training_data_loader.cpp at xu-shawn 5bc6f29, with the settings of its threats recipe)
/// would train on, among those `keep_binpack_entry` keeps. It drops zero scores that stand
/// in for a missing one, plies up to 18, positions whose game result the score makes
/// unlikely, 70% of the positions scored 1000 or more, most positions before ply 32, and
/// then thins by piece count towards a set distribution. Its `random-fen-skipping` (three
/// of four positions, whatever they are) is left out: Esper reads the data once. The
/// piece-count step uses a table made once from the start of the data, where nnue-pytorch
/// adapts a running one.
const SF_VALUE_NONE: i32 = 32002;
const SF_EARLY_PLY: u16 = 18;
const SF_SOFT_EARLY_PLY: u16 = 32;
const SF_PLY_POINTS: [(f64, f64); 5] = [(0.0, 0.025), (22.0, 0.05), (25.5, 0.20), (29.5, 0.80), (32.0, 1.0)];
const SF_PIECE_COUNT_Y: [f64; 5] = [-0.20, 0.45, 1.0, 0.95, 0.75];
const SF_MAX_PIECE_COUNT_SKIP: f64 = 0.975;
const SF_DECIDED_SCORE: i32 = 1000;
const SF_DECIDED_ACCEPT: f64 = 0.3;

/// Share of the positions with each piece count that `keep_sf` keeps.
static SF_PIECE_COUNT_ACCEPT: std::sync::OnceLock<[f64; 33]> = std::sync::OnceLock::new();

thread_local! {
    static SF_RNG: std::cell::Cell<u64> = std::cell::Cell::new({
        use std::hash::{BuildHasher, Hasher};
        std::collections::hash_map::RandomState::new().build_hasher().finish() | 1
    });
    /// Ply of the entry before this one and the last score that was not missing.
    static SF_LAST: std::cell::Cell<(i32, i32)> = const { std::cell::Cell::new((-1, SF_VALUE_NONE)) };
}

/// Uniform in [0, 1), xorshift64*.
fn sf_rand() -> f64 {
    let mut x = SF_RNG.get();
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    SF_RNG.set(x);
    (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
}

/// The wanted relative number of positions with `pieces` on the board: a cubic Hermite
/// spline through `SF_PIECE_COUNT_Y` at 0, 8, 16, 24 and 32 pieces.
fn sf_piece_count_weight(pieces: usize) -> f64 {
    let y = SF_PIECE_COUNT_Y;
    if pieces == 0 {
        return y[0].max(0.0);
    }
    if pieces >= 32 {
        return y[4];
    }
    let i = (pieces / 8).min(3);
    let t = (pieces - i * 8) as f64 / 8.0;
    let slope = |k: usize| match k {
        0 => y[1] - y[0],
        4 => y[4] - y[3],
        _ => (y[k + 1] - y[k - 1]) / 2.0,
    };
    let (t2, t3) = (t * t, t * t * t);
    let v = (2.0 * t3 - 3.0 * t2 + 1.0) * y[i]
        + (t3 - 2.0 * t2 + t) * slope(i)
        + (-2.0 * t3 + 3.0 * t2) * y[i + 1]
        + (t3 - t2) * slope(i + 1);
    v.max(0.0)
}

/// Probability of the game's result given the score and ply, by nnue-pytorch's win-rate
/// model (Stockfish's, with the spread widened by half).
fn sf_result_prob(score: i32, ply: u16, result: i32) -> f64 {
    let m = ply.min(240) as f64 / 64.0;
    let a = ((-3.68389304 * m + 30.07065921) * m - 60.52878723) * m + 149.53378557;
    let b = (((-2.0181857 * m + 15.85685038) * m - 29.83452023) * m + 47.59078827) * 1.5;
    let x = (100.0 * score as f64 / 208.0).clamp(-2000.0, 2000.0);
    let w = 1.0 / (1.0 + ((a - x) / b).exp());
    let l = 1.0 / (1.0 + ((a + x) / b).exp());
    match result {
        r if r > 0 => w,
        r if r < 0 => l,
        _ => 1.0 - w - l,
    }
}

fn sf_ply_accept(ply: u16) -> f64 {
    let x = ply as f64;
    for w in SF_PLY_POINTS.windows(2) {
        if x <= w[1].0 {
            return w[0].1 + (x - w[0].0) / (w[1].0 - w[0].0) * (w[1].1 - w[0].1);
        }
    }
    1.0
}

/// Every step of `keep_sf` but the piece-count one.
fn keep_sf_before_piece_count(entry: &TrainingDataEntry) -> bool {
    let (ply, score, result) = (entry.ply, entry.score as i32, entry.result as i32);
    let (last_ply, last_score) = SF_LAST.get();
    if score == SF_VALUE_NONE {
        SF_LAST.set((ply as i32, last_score));
        return false;
    }
    // A zero in a decided game right after a large score is a missing score.
    if ply as i32 > last_ply && last_score != SF_VALUE_NONE && last_score.abs() > 100 && result != 0 && score == 0 {
        SF_LAST.set((ply as i32, last_score));
        return false;
    }
    SF_LAST.set((ply as i32, score));
    ply > SF_EARLY_PLY
        && keep_binpack_entry(entry)
        && sf_rand() < sf_result_prob(score, ply, result)
        && (score.abs() < SF_DECIDED_SCORE || sf_rand() < SF_DECIDED_ACCEPT)
        && (ply >= SF_SOFT_EARLY_PLY || sf_rand() < sf_ply_accept(ply))
}

fn keep_sf(entry: &TrainingDataEntry) -> bool {
    keep_sf_before_piece_count(entry) && {
        let pieces = entry.pos.occupied().count() as usize;
        pieces <= 32 && sf_rand() < SF_PIECE_COUNT_ACCEPT.get().expect("sf_prepare first")[pieces]
    }
}

/// The share to keep of each piece count so that the kept positions follow
/// `sf_piece_count_weight`, given how many of each there are. As in nnue-pytorch, the piece
/// count with the most positions for its weight keeps 1 - `SF_MAX_PIECE_COUNT_SKIP` of
/// them, and no count keeps more than all of its positions.
fn sf_piece_count_accept(counts: &[u64; 33]) -> [f64; 33] {
    let weights: [f64; 33] = std::array::from_fn(sf_piece_count_weight);
    let (total, weight_total) = (counts.iter().sum::<u64>() as f64, weights.iter().sum::<f64>());
    let ratio = |p: usize| (total * weights[p]) / (weight_total * counts[p] as f64);
    let valid = |p: &usize| weights[*p] > 0.0 && counts[*p] > 0;
    let least = (0..33).filter(valid).map(ratio).fold(f64::INFINITY, f64::min);
    std::array::from_fn(|p| {
        if valid(&p) && least.is_finite() { ((1.0 - SF_MAX_PIECE_COUNT_SKIP) / least * ratio(p)).min(1.0) } else { 0.0 }
    })
}

/// Makes the piece-count table for `keep_sf` from the first positions of the data.
fn sf_prepare(paths: &[&str]) {
    use bullet_trainer::reader::DataReader;
    const SAMPLE: usize = 20_000_000;
    let loader = binpack::BinpackLoader::new(paths, 1024, 4, keep_sf_before_piece_count as fn(&TrainingDataEntry) -> bool, None);
    let (mut counts, mut seen) = ([0u64; 33], 0usize);
    loader.read_chunks(0, |chunk| {
        for pos in chunk {
            counts[(pos.occ().count_ones() as usize).min(32)] += 1;
        }
        seen += chunk.len();
        seen >= SAMPLE
    });
    let accept = sf_piece_count_accept(&counts);
    let kept: f64 = counts.iter().zip(&accept).map(|(&c, a)| c as f64 * a).sum();
    println!("filter=sf: the piece-count step keeps {:.1}% of {seen} sampled positions", 100.0 * kept / seen.max(1) as f64);
    for p in (2..=32).step_by(2) {
        println!("  {p:2} pieces: {:5.2}% of the sample, keeps {:5.1}%", 100.0 * counts[p] as f64 / seen.max(1) as f64, 100.0 * accept[p]);
    }
    SF_PIECE_COUNT_ACCEPT.set(accept).ok();
}

fn pack(args: &[String]) -> Result<(), String> {
    let (kv, rest) = parse(args);
    let [ckpt, out] = &rest[..] else { return Err(USAGE.to_string()) };
    let (small, hl) = arch(&kv)?;
    let q = format!("{ckpt}/quantised.bin");
    let body = std::fs::read(&q).map_err(|e| format!("{q}: {e}"))?;
    if small {
        return pack_small(&body, &q, hl, out);
    }
    let layout = layout(&kv)?;
    let ib = get_num_buckets(&layout);
    let x = extras(&kv)?;
    let threat_bytes = if with_threats(&kv) { x.threat_inputs() * hl } else { 0 };
    let ft = 2 * 768 * ib * hl + 2 * hl + threat_bytes;
    let dual = dual(&kv)?;
    let ob = x.head_count();
    let rows = ob * L2;
    let rest = 4 * (rows + ob * L3 * l2_inputs(dual) + ob * L3 + ob * x.l3_inputs() + ob);
    let need = ft + 4 * rows * hl + rest;
    // bullet pads the file to a multiple of 64 bytes.
    if body.len() < need || (x.any() && body.len() - need >= 64) {
        return Err(format!(
            "{q}: {} bytes, this hidden={hl} network needs {need}; wrong hidden=, buckets=, dual=, pairs=, wide= or heads=?",
            body.len()
        ));
    }
    let mut d = match (threat_bytes > 0, dual) {
        _ if x.any() => MAGIC_NEXT.to_vec(),
        (false, false) => MAGIC.to_vec(),
        (true, false) => MAGIC_THREATS.to_vec(),
        (false, true) => MAGIC_DUAL.to_vec(),
        (true, true) => MAGIC_DUAL_THREATS.to_vec(),
    };
    for v in [hl, L2, L3, ob, ib, Q0 as usize, SCALE as usize] {
        d.extend((v as u32).to_le_bytes());
    }
    d.extend(layout.iter().map(|&b| b as u8));
    if x.any() {
        d.extend((x.pairs as u32 | (x.wide as u32) << 1 | (x.heads as u32) << 2).to_le_bytes());
        if x.heads {
            d.extend(head_map());
        }
    }
    d.extend(&body[..ft]);
    // Layer 1: each row as i8 with its own step, then the steps.
    let l1: Vec<f32> =
        body[ft..ft + 4 * rows * hl].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut steps = Vec::with_capacity(rows);
    let mut worst = 0f32;
    for row in l1.chunks_exact(hl) {
        let max = row.iter().fold(0f32, |m, w| m.max(w.abs()));
        let step = if max > 0.0 { max / 127.0 } else { 1.0 };
        for &w in row {
            let q = (w / step).round().clamp(-127.0, 127.0);
            worst = worst.max((q * step - w).abs());
            d.push(q as i8 as u8);
        }
        steps.push(step);
    }
    for s in steps {
        d.extend(s.to_le_bytes());
    }
    d.extend(&body[ft + 4 * rows * hl..need]);
    println!("layer 1 rounding: largest error {worst:.5}");
    std::fs::write(out, &d).map_err(|e| format!("{out}: {e}"))?;
    println!("wrote {out}: {} bytes", d.len());
    Ok(())
}

/// The small network's file: header, then bullet's i16 layers as they are,
/// except the output bias, which the engine reads as an i32.
fn pack_small(body: &[u8], q: &str, hl: usize, out: &str) -> Result<(), String> {
    let need = 2 * (768 * hl + hl + 2 * hl + 1);
    if body.len() < need {
        return Err(format!("{q}: {} bytes, a small hidden={hl} network needs {need}; wrong hidden=?", body.len()));
    }
    let mut d = SMALL_MAGIC.to_vec();
    for v in [hl, QA as usize, QB as usize, SCALE as usize] {
        d.extend((v as u32).to_le_bytes());
    }
    d.extend(&body[..need - 2]);
    let bias = i16::from_le_bytes([body[need - 2], body[need - 1]]) as i32;
    d.extend(bias.to_le_bytes());
    std::fs::write(out, &d).map_err(|e| format!("{out}: {e}"))?;
    println!("wrote {out}: {} bytes", d.len());
    Ok(())
}

fn eval(args: &[String]) -> Result<(), String> {
    let (kv, rest) = parse(args);
    let Some((ckpt, fens)) = rest.split_first() else { return Err(USAGE.to_string()) };
    let (small, hl) = arch(&kv)?;
    let qat = qat(&kv, small)?;
    let dual = dual(&kv)?;
    let layout = layout(&kv)?;
    let weights = format!("{ckpt}/optimiser_state/weights.bin");
    let evals: Vec<f32> = if with_threats(&kv) {
        threat_net::eval(ckpt, hl, layout, qat, dual, extras(&kv)?, fens)?.iter().map(|v| v / SCALE as f32).collect()
    } else if small {
        let mut trainer = make_small_trainer!(hl);
        trainer.optimiser.load_weights_from_file(&weights).map_err(|e| format!("{e:?}"))?;
        fens.iter().map(|fen| trainer.eval(&format!("{fen} | 0 | 0.5"))).collect()
    } else {
        let mut trainer = make_trainer!(hl, layout, qat, dual);
        trainer.optimiser.load_weights_from_file(&weights).map_err(|e| format!("{e:?}"))?;
        fens.iter().map(|fen| trainer.eval(&format!("{fen} | 0 | 0.5"))).collect()
    };
    for (v, fen) in evals.iter().zip(fens) {
        println!("{:.3}\t{fen}", v * SCALE as f32);
    }
    Ok(())
}

/// `heads`: counts the kinds of position in the training data.
fn heads(args: &[String]) -> Result<(), String> {
    use bullet_trainer::reader::DataReader;
    let (kv, _) = parse(args);
    let files = kv.get("binpack").ok_or("heads needs binpack=FILE")?;
    let paths: Vec<&str> = files.split(',').filter(|p| !p.is_empty()).collect();
    let want: u64 = get(&kv, "positions", 20_000_000)?;
    let min_share: f64 = get(&kv, "min-share", 0.1)?;
    let loader = binpack::BinpackLoader::new(&paths, 1024, 4, keep_binpack_entry, None);
    let mut counts = [0u64; threats::RAW_HEADS];
    let mut n = 0u64;
    // Threat inputs, pawn-pair inputs and both together, of every 16th position.
    let mut inputs = [[0u64; 400]; 3];
    loader.read_chunks(0, |chunk| {
        for pos in chunk {
            counts[raw_head(pos)] += 1;
        }
        for pos in chunk.iter().step_by(16) {
            let (t, p) = threat_net::input_counts(pos);
            for (h, v) in inputs.iter_mut().zip([t, p, t + p]) {
                h[v.min(399)] += 1;
            }
        }
        n += chunk.len() as u64;
        n >= want
    });
    println!("{n} positions");
    for (name, h) in ["threat inputs", "pawn-pair inputs", "both together"].iter().zip(&inputs) {
        let total: u64 = h.iter().sum();
        let mean = h.iter().enumerate().map(|(v, &c)| v as u64 * c).sum::<u64>() as f64 / total as f64;
        // The smallest count that at most `share` of the positions exceed.
        let cut = |share: f64| {
            let mut over = total;
            (0..400).find(|&v| { over -= h[v]; over as f64 <= share * total as f64 }).unwrap_or(399)
        };
        println!(
            "{name}: mean {mean:.1}; 1% of positions have more than {}, 0.1% more than {}, 0.01% more than {}; most {}",
            cut(0.01), cut(0.001), cut(0.0001), cut(0.0)
        );
    }
    let share = |h: usize| 100.0 * counts[h] as f64 / n as f64;
    for h in (0..threats::RAW_HEADS).filter(|&h| counts[h] > 0) {
        println!(
            "{h:3}  band {} queens {}{} pawns {} pieces {}  {:.3}%",
            h / 24,
            h / 12 % 2,
            h / 6 % 2,
            ["both wings", "one wing", "none"][h / 2 % 3],
            ["0-1", "2+"][h % 2],
            share(h)
        );
    }
    let stored: Vec<usize> = (0..threats::RAW_HEADS).filter(|&h| share(h) >= min_share).collect();
    println!(
        "{} kinds are at least {min_share}% each, {:.2}% of the positions together:",
        stored.len(),
        stored.iter().map(|&h| share(h)).sum::<f64>()
    );
    for row in stored.chunks(16) {
        println!("    {}", row.iter().map(|h| format!("{h},")).collect::<Vec<_>>().join(" "));
    }
    Ok(())
}

fn sample(args: &[String]) -> Result<(), String> {
    let (kv, _) = parse(args);
    let path = kv.get("binpack").ok_or("sample needs binpack=FILE")?;
    let out = kv.get("out").ok_or("sample needs out=FILE")?;
    let want: usize = get(&kv, "positions", 2_000_000)?;
    let chunks: usize = get(&kv, "chunks", 2000)?;
    let threads: usize = get(&kv, "threads", 8)?;
    let seed: u64 = get(&kv, "seed", 0)?;
    if want == 0 || chunks == 0 || threads == 0 {
        return Err("positions, chunks and threads must be at least 1".into());
    }
    let mut w = BufWriter::with_capacity(1 << 22, std::fs::File::create(out).map_err(|e| format!("{out}: {e}"))?);
    let start = Instant::now();
    let (mut n, mut kept) = (0u64, 0u64);
    binpack::sample(path, chunks, want.div_ceil(chunks), threads, seed, keep_binpack_entry, |text, lines, of| {
        n += lines;
        kept += of;
        w.write_all(text.as_bytes()).map_err(|e| format!("{out}: {e}"))
    })?;
    w.flush().map_err(|e| format!("{out}: {e}"))?;
    println!(
        "{n} positions written to {out}, of {kept} trained on in the chunks read, in {:.0} s",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bullet::trainer::schedule::lr::LrScheduler;

    fn kv(args: &[&str]) -> HashMap<String, String> {
        parse(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>()).0
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-6 * b.abs().max(1e-6)
    }

    #[test]
    fn batches_keep_the_superbatch_size() {
        assert_eq!(batch_sizes(&kv(&[])).unwrap(), (16_384, 6104));
        assert_eq!(batch_sizes(&kv(&["batch=16384"])).unwrap(), (16_384, 6104));
        assert_eq!(batch_sizes(&kv(&["batch=131072"])).unwrap(), (131_072, 763));
        assert_eq!(batch_sizes(&kv(&["batch=65536"])).unwrap(), (65_536, 1526));
        assert_eq!(batch_sizes(&kv(&["batch=32768"])).unwrap(), (32_768, 3052));
        // Not a divisor: the nearest number of batches.
        assert_eq!(batch_sizes(&kv(&["batch=100000"])).unwrap(), (100_000, 1000));
        assert_eq!(batch_sizes(&kv(&["batch=1000000000"])).unwrap(), (1_000_000_000, 1));
        // batches= is taken as given.
        assert_eq!(batch_sizes(&kv(&["batch=131072", "batches=20"])).unwrap(), (131_072, 20));
        assert_eq!(batch_sizes(&kv(&["batches=20"])).unwrap(), (16_384, 20));
        assert!(batch_sizes(&kv(&["batch=0"])).is_err());
        assert!(batch_sizes(&kv(&["batches=0"])).is_err());
        assert!(batch_sizes(&kv(&["batch=64k"])).is_err());
        assert!(batch_sizes(&kv(&["batch=-1"])).is_err());
    }

    /// With none of the new options the learning rate is what it was: bullet's
    /// cosine from 0.001 to 0.001 * 0.3^5 under the warmup of superbatch 1.
    #[test]
    fn default_schedule_is_the_earlier_one() {
        let new = lr_schedule(&kv(&[]), 850, 6104, true, false).unwrap();
        let cosine = lr::CosineDecayLR { initial_lr: 0.001, final_lr: 0.001 * 0.3f32.powi(5), final_superbatch: 850 };
        let old = |batch: usize, superbatch: usize| {
            let base = cosine.lr(batch, superbatch);
            if superbatch == 1 && batch < WARMUP_BATCHES { base * ((batch + 1) as f32 / WARMUP_BATCHES as f32) } else { base }
        };
        for superbatch in [1, 2, 3, 100, 425, 849, 850] {
            for batch in [0, 1, 499, 999, 1000, 6103] {
                assert_eq!(new.lr(batch, superbatch).to_bits(), old(batch, superbatch).to_bits(), "{batch} {superbatch}");
            }
        }
        assert!(close(new.lr(0, 1), 0.001 / 1000.0));
        assert_eq!(new.lr(999, 1), 0.001);
        assert!(close(new.lr(0, 850), 2.43e-6));
        // Short superbatches without batch=: the warmup still ends with superbatch 1.
        let short = lr_schedule(&kv(&[]), 10, 20, true, false).unwrap();
        assert!(close(short.lr(19, 1), 0.001 * 20.0 / 1000.0));
        assert_eq!(short.lr(0, 2), short.inner.lr(0, 2));
        assert!(short.lr(0, 2) > 0.0009);
        // The networks without the warmup.
        assert_eq!(lr_schedule(&kv(&[]), 400, 6104, false, false).unwrap().lr(0, 1), 0.001);
    }

    #[test]
    fn lr_and_its_end() {
        let s = lr_schedule(&kv(&["lr=0.0004", "lr-end=0.0000004"]), 100, 6104, false, false).unwrap();
        assert_eq!(s.lr(0, 1), 0.0004);
        assert!(close(s.lr(0, 100), 0.0000004));
        // Half way along a cosine over superbatches 1 to 99 + 1.
        let half = lr_schedule(&kv(&["lr=0.0004", "lr-end=0"]), 101, 6104, false, false).unwrap();
        assert!(close(half.lr(0, 51), 0.0002));
        // The older name, and the default end.
        let old = lr_schedule(&kv(&["lr=0.0001", "final-lr=0.00000243"]), 100, 6104, false, false).unwrap();
        assert!(close(old.lr(0, 100), 0.00000243));
        let default_end = lr_schedule(&kv(&["lr=0.0004"]), 100, 6104, false, false).unwrap();
        assert!(close(default_end.lr(0, 100), 0.0004 * 0.00243));
    }

    #[test]
    fn warmup_stable_decay() {
        let args = ["schedule=wsd", "lr=0.0004", "lr-end=0.0000004", "warmup=5", "decay=40"];
        let s = lr_schedule(&kv(&args), 100, 763, true, true).unwrap();
        // Warmup: linear by batch over 5 * 763 batches.
        assert!(close(s.lr(0, 1), 0.0004 / 3815.0));
        assert!(close(s.lr(0, 2), 0.0004 * 764.0 / 3815.0));
        assert!(close(s.lr(381, 3), 0.0004 * 1908.0 / 3815.0));
        assert!(close(s.lr(762, 5), 0.0004));
        // Stable: superbatches 6 to 60.
        for superbatch in [6, 30, 60] {
            assert_eq!(s.lr(0, superbatch), 0.0004);
            assert_eq!(s.lr(762, superbatch), 0.0004);
        }
        // Decay: a cosine over superbatches 61 to 100, half way at 80.
        assert!(s.lr(0, 61) < 0.0004 && s.lr(0, 61) > 0.00039);
        assert!(close(s.lr(0, 80), (0.0004 + 0.0000004) / 2.0));
        assert!(close(s.lr(0, 70), 0.0000004 + 0.0003996 * 0.5 * (1.0 + (std::f32::consts::PI * 0.25).cos())));
        assert!(close(s.lr(0, 100), 0.0000004));
        for superbatch in 60..100 {
            assert!(s.lr(0, superbatch + 1) < s.lr(0, superbatch), "{superbatch}");
        }
        // Defaults: 5% warmup and 45% decay of 850 are 43 (42.5 rounded) and 383 (382.5).
        let d = lr_schedule(&kv(&["schedule=wsd"]), 850, 6104, true, false).unwrap();
        assert_eq!(d.warmup_batches, 43 * 6104);
        assert!(close(d.lr(6103, 43), 0.001));
        assert_eq!(d.lr(0, 467), 0.001);
        assert!(d.lr(0, 468) < 0.001);
        assert!(close(d.lr(0, 850), 2.43e-6));
        // No warmup asked for: the 1000 batches of the networks that need them, and
        // across superbatches when one is shorter than that.
        let none = lr_schedule(&kv(&["schedule=wsd", "warmup=0", "decay=0"]), 10, 763, true, true).unwrap();
        assert!(close(none.lr(0, 1), 0.001 / 1000.0));
        assert!(close(none.lr(0, 2), 0.001 * 764.0 / 1000.0));
        assert_eq!(none.lr(236, 2), 0.001);
        assert_eq!(none.lr(0, 10), 0.001);
        let plain = lr_schedule(&kv(&["schedule=wsd", "warmup=0", "decay=0"]), 10, 763, false, true).unwrap();
        assert_eq!(plain.lr(0, 1), 0.001);
        // All decay, and all warmup.
        let all = lr_schedule(&kv(&["schedule=wsd", "warmup=0", "decay=10", "lr-end=0"]), 10, 100, false, true).unwrap();
        assert!(all.lr(0, 1) < 0.001 && all.lr(0, 1) > 0.0009);
        assert_eq!(all.lr(0, 10), 0.0);
        let up = lr_schedule(&kv(&["schedule=wsd", "warmup=10", "decay=0"]), 10, 100, false, true).unwrap();
        assert!(close(up.lr(99, 10), 0.001));
    }

    /// `batch=` with the default schedule: the 1000 warmup batches carry on
    /// into superbatch 2 when a superbatch has fewer.
    #[test]
    fn warmup_spans_short_superbatches_with_batch() {
        let s = lr_schedule(&kv(&["batch=131072"]), 850, 763, true, true).unwrap();
        assert!(close(s.lr(762, 1), 0.001 * 763.0 / 1000.0));
        let base = s.inner.lr(0, 2);
        assert!(close(s.lr(0, 2), base * 764.0 / 1000.0));
        assert_eq!(s.lr(237, 2), base);
        assert_eq!(s.lr(0, 3), s.inner.lr(0, 3));
    }

    #[test]
    fn schedule_option_errors() {
        let err = |args: &[&str]| lr_schedule(&kv(args), 100, 6104, true, false).unwrap_err();
        assert!(err(&["schedule=linear"]).contains("unknown schedule=linear"));
        assert!(err(&["warmup=5"]).contains("warmup= is for schedule=wsd"));
        assert!(err(&["schedule=cosine", "decay=5"]).contains("decay= is for schedule=wsd"));
        assert!(err(&["schedule=wsd", "warmup=60", "decay=41"]).contains("more than superbatches=100"));
        assert!(err(&["schedule=wsd", "warmup=x"]).contains("bad value for warmup"));
        assert!(err(&["schedule=wsd", "decay=-1"]).contains("bad value for decay"));
        assert!(err(&["lr=fast"]).contains("bad value for lr"));
        assert!(err(&["lr=-0.001"]).contains("not negative"));
        assert!(err(&["lr=nan"]).contains("must be numbers"));
        assert!(err(&["lr-end=-1"]).contains("not negative"));
        assert!(err(&["lr-end=0.1", "final-lr=0.1"]).contains("same option"));
        assert!(lr_schedule(&kv(&["schedule=wsd", "warmup=60", "decay=40"]), 100, 6104, true, false).is_ok());
    }

    #[test]
    fn init_option_errors() {
        let dir = std::env::temp_dir().join(format!("esper-init-test-{}", std::process::id()));
        let ckpt = dir.join("esper-850").to_string_lossy().replace('\\', "/");
        std::fs::create_dir_all(format!("{ckpt}/optimiser_state")).unwrap();
        let arg = format!("init={ckpt}");
        assert_eq!(init(&kv(&[]), 1).unwrap(), None);
        assert_eq!(init(&kv(&[]), 5).unwrap(), None);
        // No weights file yet.
        assert!(init(&kv(&[&arg]), 1).unwrap_err().contains("optimiser_state/weights.bin"));
        std::fs::write(format!("{ckpt}/optimiser_state/weights.bin"), b"x").unwrap();
        assert_eq!(init(&kv(&[&arg]), 1).unwrap(), Some(ckpt.clone()));
        assert!(init(&kv(&[&arg, "resume=other"]), 1).unwrap_err().contains("give one"));
        assert!(init(&kv(&[&arg]), 2).unwrap_err().contains("not start=2"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
