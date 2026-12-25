//! Search parameters that can be tuned with SPSA (`tools/spsa.py`).
//!
//! Each one is also a UCI spin option of the same name. They are always
//! accepted by `setoption`, but only listed by `uci` in builds with the `tune`
//! feature, so GUIs normally don't see them.
//!
//! Each kind of network has its own profile of values: `params!` holds the
//! defaults, tuned for Stockfish's network, and `BUCKETED` the values that
//! differ for Esper's own king-bucketed networks (such as the embedded default,
//! `bt4sf-850.esprnet`).
//! Loading a network applies its profile, so a `setoption` of a parameter must
//! come after `EvalFile` to stick.

use std::sync::atomic::{AtomicI32, AtomicU8, Ordering::Relaxed};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Profile {
    /// Networks in Stockfish's format (`EvalFile <stockfish>`).
    Default = 0,
    /// King-bucketed networks (`bucketed.rs`), such as `next.esprnet`.
    Bucketed = 1,
}

impl Profile {
    pub fn name(self) -> &'static str {
        match self {
            Profile::Default => "default",
            Profile::Bucketed => "bucketed",
        }
    }
}

static ACTIVE: AtomicU8 = AtomicU8::new(Profile::Default as u8);

pub fn active() -> Profile {
    if ACTIVE.load(Relaxed) == Profile::Bucketed as u8 {
        Profile::Bucketed
    } else {
        Profile::Default
    }
}

/// Set every parameter to `profile`'s value, dropping any `setoption` changes.
pub fn apply_profile(profile: Profile) {
    ACTIVE.store(profile as u8, Relaxed);
    for p in ALL {
        p.value.store(p.default_for(profile), Relaxed);
    }
}

pub struct Param {
    pub name: &'static str,
    // Kept outside the struct so the struct itself is immutable and the compiler
    // can fold `default` into the search code in normal builds.
    value: &'static AtomicI32,
    pub default: i32,
    pub min: i32,
    pub max: i32,
}

impl Param {
    const fn new(name: &'static str, value: &'static AtomicI32, default: i32, min: i32, max: i32) -> Param {
        Param { name, value, default, min, max }
    }
    /// The current value. Read at run time in every build, since the value
    /// depends on the network (this measured no slower than a constant).
    #[inline(always)]
    pub fn get(&self) -> i32 {
        self.value.load(Relaxed)
    }
    /// This parameter's default under `profile`.
    pub fn default_for(&self, profile: Profile) -> i32 {
        match profile {
            Profile::Default => self.default,
            Profile::Bucketed => BUCKETED
                .iter()
                .find(|(p, _)| core::ptr::eq(*p, self))
                .map_or(self.default, |&(_, v)| v.clamp(self.min, self.max)),
        }
    }
    pub fn set(&self, v: i32) {
        self.value.store(v.clamp(self.min, self.max), Relaxed);
    }
}

macro_rules! params {
    ($($id:ident = $def:expr, $min:expr, $max:expr;)*) => {
        $(#[allow(non_upper_case_globals)] pub static $id: Param = Param::new(stringify!($id), { static V: AtomicI32 = AtomicI32::new($def); &V }, $def, $min, $max);)*
        pub static ALL: &[&Param] = &[$(&$id),*];
    };
}

params! {
    // Quiet move futility (move loop)
    T_FutBase = 152, 50, 300;
    T_FutMult = 112, 50, 200;
    T_FutAboveAlpha = 86, 0, 200;
    // Reverse futility
    T_RfpImproving = 2790, 1000, 4000;
    // Razoring
    T_RazorMargin = 339, 150, 600;
    // Quiescence futility
    T_QsFutBase = 316, 100, 500;
    // Capture futility and exchange pruning (move loop)
    T_CapFutBase = 234, 100, 400;
    T_CapFutMult = 238, 100, 400;
    T_CapSeeMult = 178, 80, 300;
    // Hash-entry ProbCut
    T_SmallProbCut = 404, 200, 700;
    // Singular extensions
    T_SingularMargin = 947, 500, 1400;
    T_DoubleExtMargin = -2, -100, 100;
    T_TripleExtMargin = 70, 0, 200;
    // LMR / LMP / NMP / ProbCut / Quiet pruning
    T_LmrBase = 696, 250, 1200;
    T_LmrImproving = 193, 80, 360;
    T_LmrTtPv = 3188, 1800, 4600;
    T_LmrCutNode = 4267, 2000, 6000;
    T_LmrStatMult = 429, 200, 750;
    T_LmpScale = 1024, 600, 1600;
    T_NmpBase = 368, 180, 650;
    T_ProbCutMargin = 242, 120, 400;
    T_HistPruneMult = 4346, 2000, 7000;
    T_QuietSeeMult = 25, 12, 45;
    // Evaluation / Correction history / Fortress / Time management
    T_FortressRule50 = 30, 16, 60;
    T_CorrPawn = 13423, 6000, 24000;
    T_CorrMinor = 10317, 3000, 18000;
    T_CorrMajor = 8325, 0, 20000;
    T_CorrKp = 7082, 0, 18000;
    T_CorrNonPawn = 12329, 5000, 22000;
    T_CorrCont2 = 8936, 2000, 16000;
    T_TimeFalling = 229, 100, 400;
    T_TimeInstability = 2160, 1000, 3500;
    T_TimeOptScale = 1000, 700, 1300;
    T_TimeMaxScale = 1000, 700, 1300;
    // Material scaling of a bucketed network's output: raw * (this + material)
    // / (this + 16000). 0 turns it off (the network's output is used as it is).
    T_EvalMaterial = 0, 0, 400000;
    // The rest of the search's constants, at Stockfish's values (see their
    // uses in src/search.rs).
    // Move ordering
    T_OrdCapVictim = 7, 0, 20;
    T_OrdQuietThreat = 20, 0, 50;
    T_OrdCheckSee = 75, 0, 300;
    T_OrdCheckBonus = 16384, 6553, 27853;
    T_OrdLowPly = 8, 0, 24;
    T_OrdGoodCapDiv = 18, 6, 40;
    T_OrdSortLimit = 3560, 1424, 6052;
    T_OrdGoodQuiet = 14000, 5600, 23800;
    // History bonuses and maluses
    T_BonusDepth = 133, 53, 227;
    T_BonusOffset = 85, 0, 300;
    T_BonusMax = 1379, 551, 2345;
    T_MalusDepth = 968, 387, 1646;
    T_MalusOffset = 235, 0, 700;
    T_MalusMax = 2244, 897, 3815;
    T_ContW1 = 511, 204, 869;
    T_ContW2 = 345, 138, 587;
    T_ContW3 = 151, 60, 257;
    T_ContW4 = 257, 102, 437;
    T_ContW6 = 203, 81, 346;
    T_ContAgree0 = 95, 40, 200;
    T_ContAgree1 = 98, 40, 200;
    T_ContAgree2 = 113, 40, 200;
    T_ContAgree3 = 108, 40, 200;
    T_ContAgree4 = 123, 40, 200;
    T_ContAgree5 = 119, 40, 200;
    T_ContNearBonus = 73, 0, 200;
    T_QuietLowPly = 734, 293, 1248;
    T_QuietCont = 795, 318, 1352;
    T_QuietPawnBonus = 1056, 422, 1796;
    T_QuietPawnMalus = 423, 169, 720;
    T_LowPlyFill = 105, 0, 400;
    T_MainHistDecay = 720, 300, 1024;
    T_TtCutBonus = 142, 56, 242;
    T_TtCutPrevMalus = 2240, 896, 3808;
    T_EvalHistLo = 191, 76, 325;
    T_EvalHistHi = 177, 70, 301;
    T_EvalHistOffset = 60, 0, 150;
    T_EvalHistMain = 10, 0, 30;
    T_EvalHistPawn = 14, 0, 40;
    T_LmrResearchBonus = 1305, 522, 2219;
    T_BonusTtMove = 378, 151, 643;
    T_BonusPrevStat = 38, 0, 120;
    T_BestQuietBonus = 903, 361, 1536;
    T_QuietMalus = 1168, 467, 1986;
    T_QuietMalusDecay = 922, 500, 1024;
    T_BestCaptureBonus = 1423, 569, 2420;
    T_PrevEarlyMalus = 704, 281, 1197;
    T_CaptureMalus = 1380, 552, 2346;
    T_TtMoveHistHit = 948, 379, 1612;
    T_TtMoveHistMiss = 786, 314, 1337;
    T_TtMoveHistMcBase = 396, 158, 674;
    T_TtMoveHistMcDepth = 102, 40, 174;
    // Bonus for the previous move when a node fails low
    T_PriorBase = 235, 94, 400;
    T_PriorDepth = 59, 23, 101;
    T_PriorDepthMax = 431, 172, 733;
    T_PriorLate = 200, 80, 340;
    T_PriorStatDiv = 109, 43, 186;
    T_PriorEval = 152, 60, 259;
    T_PriorEvalMargin = 111, 44, 189;
    T_PriorPrevEval = 153, 61, 261;
    T_PriorPrevEvalMargin = 64, 25, 109;
    T_PriorBonusDepth = 148, 59, 252;
    T_PriorBonusOffset = 83, 0, 250;
    T_PriorBonusMax = 1217, 486, 2069;
    T_PriorCont = 286, 114, 487;
    T_PriorMain = 212, 84, 361;
    T_PriorPawn = 329, 131, 560;
    T_PriorCapture = 847, 338, 1440;
    // Correction history
    T_CorrCont4 = 8337, 0, 16000;
    T_CorrCont6 = 6237, 0, 16000;
    T_CorrUpdMinorMajor = 144, 57, 245;
    T_CorrUpdNonPawn = 179, 71, 305;
    T_CorrUpdCont2 = 124, 49, 211;
    T_CorrUpdCont4 = 70, 28, 119;
    T_CorrUpdCont6 = 32, 12, 55;
    T_CorrFailLow = 19, 4, 50;
    T_CorrBestMove = 12, 3, 36;
    T_CorrUpdScale = 1057, 422, 1797;
    T_McCorrDiff = 704, 281, 1197;
    T_McCorrScale = 1098, 439, 1867;
    // Quiescence
    T_QsStandPatLean = 546, 0, 1024;
    T_QsSee = 74, 0, 250;
    T_QsFailHighLean = 542, 0, 1024;
    // Hindsight, reverse futility, null move, ProbCut
    T_HindsightEval = 166, 66, 283;
    T_RfpBase = 45, 18, 77;
    T_RfpDepth = 4, 0, 12;
    T_RfpMax = 87, 34, 148;
    T_RfpNoTt = 20, 0, 50;
    T_RfpWorsening = 316, 126, 538;
    T_RfpCorrDiv = 187260, 74904, 318342;
    T_RfpReturnEval = 322, 0, 1024;
    T_NmpPriorFail = 50, 0, 150;
    T_NmpDepth = 14, 0, 40;
    T_NmpImproving = 46, 0, 140;
    T_NmpEvalDiv = 261, 104, 444;
    T_NmpNearMiss = 57, 0, 170;
    T_ProbCutImproving = 66, 0, 200;
    // Move-loop pruning
    T_CapFutHist = 117, 0, 350;
    T_CapSeeHist = 33, 0, 100;
    T_PruneHistCont1 = 961, 384, 1634;
    T_PruneHistCont2 = 923, 369, 1570;
    T_PruneHistPawn = 1012, 404, 1721;
    T_PruneHistMain = 69, 27, 118;
    T_LmrHistDiv = 2989, 1195, 5082;
    T_LmrHistDivCurve = 6, 0, 18;
    // Singular extensions
    T_SingularTtPv = 970, 388, 1649;
    T_SingularCorrDiv = 201447, 80578, 342460;
    T_DoubleExtPv = 191, 76, 325;
    T_DoubleExtQuiet = 161, 64, 274;
    T_DoubleExtTtHist = 383, 153, 652;
    T_DoubleExtDeep = 37, 0, 110;
    T_TripleExtPv = 267, 106, 454;
    T_TripleExtQuiet = 198, 79, 337;
    T_TripleExtTtPv = 79, 0, 240;
    T_TripleExtDeep = 42, 0, 130;
    // Late move reductions
    T_LmrOffset = 961, 384, 1634;
    T_LmrPvNode = 532, 212, 905;
    T_LmrTtPvBase = 958, 383, 1629;
    T_LmrTtPvPv = 986, 394, 1677;
    T_LmrTtPvScore = 889, 355, 1512;
    T_LmrTtPvDepth = 834, 333, 1418;
    T_LmrTtPvDepthCut = 933, 373, 1587;
    T_LmrMoveCount = 70, 0, 200;
    T_LmrCorrDiv = 25622, 10248, 43558;
    T_LmrCutNoTtMove = 1031, 412, 1753;
    T_LmrTtCapture = 1057, 422, 1797;
    T_LmrCutoffs = 257, 102, 437;
    T_LmrCutoffsMore = 1061, 424, 1804;
    T_LmrCutoffsAll = 1154, 461, 1962;
    T_LmrTtMove = 1909, 763, 3246;
    T_LmrAlphaEval = 3, 0, 10;
    T_LmrAlphaEvalLo = 64, 0, 200;
    T_LmrAlphaEvalHi = 96, 0, 300;
    T_LmrAllNode = 268, 107, 456;
    T_LmrAllNodeOffset = 286, 114, 487;
    T_StatCapVictim = 973, 389, 1655;
    T_StatCapHist = 124, 49, 211;
    T_StatMain = 2236, 894, 3802;
    T_StatCont1 = 1160, 464, 1972;
    T_StatCont2 = 1082, 432, 1840;
    T_DeeperMargin = 58, 0, 170;
    T_ShallowerMargin = 8, 0, 30;
    T_FullNoTtMove = 1244, 497, 2115;
    T_FullReduce1 = 5114, 2045, 8694;
    T_FullReduce2 = 5309, 2123, 9026;
    // Aspiration window
    T_AspDelta = 5, 1, 20;
    T_AspMssDiv = 11172, 4468, 18993;
    T_AspGrow = 49, 10, 128;
}

/// Values for king-bucketed networks where they differ from the defaults above
/// (the default network's profile; `tools/spsa.py` tunes it by default). A parameter not listed
/// keeps its default.
pub static BUCKETED: &[(&Param, i32)] = &[
    // Lets the search try a capture that loses more material by SEE, so a
    // sacrifice such as Nxc4 in suites/losses.epd (HURC5iPl.64) is not pruned
    // before it is seen to win. +2.3 +/- 5.0 Elo over 4000 games at 100k nodes
    // with wdl25-400.esprnet.
    (&T_CapSeeMult, 240),
];

/// Set a parameter by its UCI name; returns false if there is none of that name.
pub fn set_by_name(name: &str, value: &str) -> bool {
    match ALL.iter().find(|p| p.name.eq_ignore_ascii_case(name)) {
        Some(p) => {
            if let Ok(v) = value.trim().parse::<i32>() {
                p.set(v);
            }
            true
        }
        None => false,
    }
}

pub fn print_uci_options() {
    if cfg!(feature = "tune") {
        for p in ALL {
            let d = p.default_for(active());
            println!("option name {} type spin default {} min {} max {}", p.name, d, p.min, p.max);
        }
    }
}
