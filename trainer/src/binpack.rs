//! Stockfish binpack loader: bullet's `SfBinpackLoader` (rev d8a6bee) with one
//! change. On a resume (`start=N` with N > 1) it starts reading where the
//! earlier run left off, instead of at the beginning of the first file.
//!
//! The trainer gives the number of positions already trained on
//! (`(start - 1) * batches * 16384`). Positions are kept or dropped by the
//! filter and binpacks compress unevenly, so that count is turned into bytes
//! with the kept positions per byte measured on the first chunks of each file.
//! Reading then starts at the first chunk boundary at or after that byte
//! offset in the files taken end to end, wrapping round past the end. After
//! the first pass through the files everything is read from the beginning, as
//! before. `skip-bytes=N` gives the offset directly (`skip-bytes=0` starts at
//! the beginning, as bullet's loader always does).
//!
//! The shuffle buffer is filled from what is read, so the skip is accurate to
//! about one buffer (`buffer-mb`) and to how well the sample measures the
//! file's density, which is plenty to avoid training on the same stretch
//! twice.

use std::{
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    sync::mpsc::{self, SyncSender},
    thread,
    time::{SystemTime, UNIX_EPOCH},
};

use bullet_trainer::reader::DataReader;
use bulletformat::ChessBoard;
use sfbinpack::{
    ChunkReader, TrainingDataEntry,
    chess::{color::Color, piecetype::PieceType},
    read_chunk_into,
};

/// Chunks read from the start of each file to measure kept positions per byte.
const SAMPLE_CHUNKS: usize = 32;

#[derive(Clone)]
pub struct BinpackLoader<T: Fn(&TrainingDataEntry) -> bool> {
    file_paths: Vec<String>,
    buffer_size: usize,
    threads: usize,
    filter: T,
    /// Byte offset to start at, overriding the one worked out from the
    /// trainer's position count.
    skip_bytes: Option<u64>,
}

impl<T: Fn(&TrainingDataEntry) -> bool> BinpackLoader<T> {
    pub fn new(paths: &[&str], buffer_size_mb: usize, threads: usize, filter: T, skip_bytes: Option<u64>) -> Self {
        Self {
            file_paths: paths.iter().map(|x| x.to_string()).collect(),
            buffer_size: buffer_size_mb * 1024 * 1024 / std::mem::size_of::<ChessBoard>() / 2,
            threads: threads.max(1),
            filter,
            skip_bytes,
        }
    }
}

/// Kept positions per byte, from the first `SAMPLE_CHUNKS` chunks of each file,
/// weighted by file size.
fn kept_per_byte<T: Fn(&TrainingDataEntry) -> bool>(paths: &[String], sizes: &[u64], filter: &T) -> f64 {
    let mut weighted = 0.0;
    for (path, &size) in paths.iter().zip(sizes) {
        let mut reader = BufReader::new(File::open(path).unwrap());
        let (mut bytes, mut kept) = (0u64, 0u64);
        let mut chunk = Vec::new();
        for _ in 0..SAMPLE_CHUNKS {
            if !read_chunk_into(&mut reader, &mut chunk).unwrap() {
                break;
            }
            bytes += chunk.len() as u64 + 8;
            let mut entries = ChunkReader::default();
            while entries.has_next(&chunk) {
                if filter(&entries.next(&chunk)) {
                    kept += 1;
                }
            }
        }
        if bytes > 0 {
            weighted += kept as f64 / bytes as f64 * size as f64;
        }
    }
    weighted / sizes.iter().sum::<u64>().max(1) as f64
}

/// The first chunk boundary at or after `target` in the file, found by
/// stepping over chunk headers.
fn chunk_at_or_after(path: &str, target: u64, size: u64) -> u64 {
    let mut file = File::open(path).unwrap();
    let mut pos = 0u64;
    let mut header = [0u8; 8];
    while pos < target && pos < size {
        file.seek(SeekFrom::Start(pos)).unwrap();
        file.read_exact(&mut header).unwrap();
        assert_eq!(&header[..4], b"BINP", "{path}: no chunk header at byte {pos}");
        pos += 8 + u64::from(u32::from_le_bytes(header[4..].try_into().unwrap()));
    }
    pos
}

/// Where to start in each file on the first pass: the files are taken end to
/// end and `offset` is counted from the start of the first.
fn start_offsets(paths: &[String], sizes: &[u64], mut offset: u64) -> Vec<u64> {
    paths
        .iter()
        .zip(sizes)
        .map(|(path, &size)| {
            if offset >= size {
                offset -= size;
                size
            } else {
                let at = chunk_at_or_after(path, offset, size);
                offset = 0;
                at
            }
        })
        .collect()
}

fn convert_to_bulletformat(entry: &TrainingDataEntry) -> ChessBoard {
    let mut bbs = [0; 8];

    let stm = usize::from(entry.pos.side_to_move().ordinal());
    let pc_bb =
        |pt| entry.pos.pieces_bb_color(Color::Black, pt).bits() | entry.pos.pieces_bb_color(Color::White, pt).bits();

    bbs[0] = entry.pos.pieces_bb(Color::White).bits();
    bbs[1] = entry.pos.pieces_bb(Color::Black).bits();
    bbs[2] = pc_bb(PieceType::Pawn);
    bbs[3] = pc_bb(PieceType::Knight);
    bbs[4] = pc_bb(PieceType::Bishop);
    bbs[5] = pc_bb(PieceType::Rook);
    bbs[6] = pc_bb(PieceType::Queen);
    bbs[7] = pc_bb(PieceType::King);

    let mut score = entry.score;
    let mut result = f32::from(1 + entry.result) / 2.0;

    if stm > 0 {
        score = -score;
        result = 1.0 - result;
    }

    ChessBoard::from_raw(bbs, stm, score, result).expect("Binpack must be malformed!")
}

impl<T> DataReader<ChessBoard> for BinpackLoader<T>
where
    T: Fn(&TrainingDataEntry) -> bool + Clone + Send + Sync + 'static,
{
    fn read_chunks<F: FnMut(&[ChessBoard]) -> bool>(&self, skip_count: usize, mut f: F) {
        let file_paths = self.file_paths.clone();
        let buffer_size = self.buffer_size;
        let threads = self.threads;
        let filter = self.filter.clone();
        let reader_buffer_size = threads.max(1);

        let sizes: Vec<u64> = file_paths.iter().map(|p| std::fs::metadata(p).unwrap().len()).collect();
        let total: u64 = sizes.iter().sum();
        let offset = match self.skip_bytes {
            Some(bytes) => bytes,
            None if skip_count == 0 => 0,
            None => {
                let density = kept_per_byte(&file_paths, &sizes, &filter);
                let bytes = if density > 0.0 { (skip_count as f64 / density) as u64 } else { 0 };
                println!(
                    "binpack: {skip_count} positions trained already; {:.3} kept per byte in samples, so {:.1} GiB",
                    density,
                    bytes as f64 / (1u64 << 30) as f64
                );
                bytes
            }
        };
        let offset = if total > 0 { offset % total } else { 0 };
        let starts = start_offsets(&file_paths, &sizes, offset);
        if offset > 0 {
            let at: u64 = starts.iter().sum();
            println!(
                "binpack: starting at byte {at} of {total} ({:.1}%), then from the beginning",
                100.0 * at as f64 / total as f64
            );
        }

        let (reader_sender, reader_receiver) = mpsc::sync_channel::<Vec<Vec<u8>>>(4);
        let (reader_msg_sender, reader_msg_receiver) = mpsc::sync_channel::<bool>(1);

        std::thread::spawn(move || {
            let mut games = Vec::new();
            let mut first_pass = true;

            'dataloading: loop {
                for (file_path, &start) in file_paths.iter().zip(&starts) {
                    let mut file = File::open(file_path.as_str()).unwrap();
                    if first_pass && start > 0 {
                        file.seek(SeekFrom::Start(start)).unwrap();
                    }
                    let mut reader = BufReader::new(file);

                    let mut chunk = Vec::new();

                    while read_chunk_into(&mut reader, &mut chunk).unwrap() {
                        games.push(std::mem::take(&mut chunk));

                        if games.len() == reader_buffer_size {
                            if reader_msg_receiver.try_recv().unwrap_or(false) || reader_sender.send(games).is_err() {
                                break 'dataloading;
                            }

                            games = Vec::new();
                        }
                    }

                    if !games.is_empty() {
                        if reader_msg_receiver.try_recv().unwrap_or(false) || reader_sender.send(games).is_err() {
                            break 'dataloading;
                        }

                        games = Vec::new();
                    }
                }
                first_pass = false;
            }
        });

        let (converted_sender, converted_receiver) = mpsc::sync_channel::<Vec<ChessBoard>>(4 * threads);
        let (converted_msg_sender, converted_msg_receiver) = mpsc::sync_channel::<bool>(1);

        std::thread::spawn(move || {
            let filter = &filter;
            let mut should_break = false;
            'dataloading: while let Ok(chunks) = reader_receiver.recv() {
                if should_break || converted_msg_receiver.try_recv().unwrap_or(false) {
                    reader_msg_sender.send(true).unwrap();
                    break 'dataloading;
                }

                should_break = convert_buffer(threads, &converted_sender, &chunks, filter);

                if should_break {
                    reader_msg_sender.send(true).unwrap();
                    break 'dataloading;
                }
            }
        });

        let (buffer_sender, buffer_receiver) = mpsc::sync_channel::<Vec<ChessBoard>>(0);
        let (buffer_msg_sender, buffer_msg_receiver) = mpsc::sync_channel::<bool>(1);

        std::thread::spawn(move || {
            let mut shuffle_buffer = Vec::with_capacity(buffer_size);

            'dataloading: while let Ok(converted) = converted_receiver.recv() {
                for entry in converted {
                    shuffle_buffer.push(entry);

                    if shuffle_buffer.len() == buffer_size {
                        shuffle(&mut shuffle_buffer);

                        if buffer_msg_receiver.try_recv().unwrap_or(false)
                            || buffer_sender.send(shuffle_buffer).is_err()
                        {
                            converted_msg_sender.send(true).unwrap();
                            break 'dataloading;
                        }

                        shuffle_buffer = Vec::with_capacity(buffer_size);
                    }
                }
            }
        });

        'dataloading: while let Ok(shuffle_buffer) = buffer_receiver.recv() {
            if f(&shuffle_buffer) {
                buffer_msg_sender.send(true).unwrap();
                break 'dataloading;
            }
        }
    }
}

fn convert_buffer<T>(threads: usize, sender: &SyncSender<Vec<ChessBoard>>, chunks: &[Vec<u8>], filter: &T) -> bool
where
    T: Fn(&TrainingDataEntry) -> bool + Sync,
{
    let chunk_size = chunks.len().div_ceil(threads);
    let mut should_break = false;

    thread::scope(|s| {
        let mut handles = Vec::new();

        for chunk_group in chunks.chunks(chunk_size) {
            let this_sender = sender.clone();
            let handle = s.spawn(move || {
                let mut buffer = Vec::new();

                for chunk in chunk_group {
                    let mut reader = ChunkReader::default();

                    while reader.has_next(chunk) {
                        let entry = reader.next(chunk);
                        if filter(&entry) {
                            buffer.push(convert_to_bulletformat(&entry));
                        }
                    }
                }

                this_sender.send(buffer).is_err()
            });

            handles.push(handle);
        }

        for handle in handles {
            if handle.join().unwrap() {
                should_break = true;
            }
        }
    });

    should_break
}

/// Takes up to `per_chunk` positions that `filter` keeps, at random, from each
/// of `chunks` chunks spread evenly over the file. `emit` gets each chunk's
/// lines ("FEN | score | result | ply | move"), how many there are, and how
/// many positions the filter kept in that chunk. The same seed gives the same
/// positions, in no particular order.
pub fn sample<T, E>(
    path: &str,
    chunks: usize,
    per_chunk: usize,
    threads: usize,
    seed: u64,
    filter: T,
    mut emit: E,
) -> Result<(), String>
where
    T: Fn(&TrainingDataEntry) -> bool + Sync,
    E: FnMut(&str, u64, u64) -> Result<(), String>,
{
    let io = |e: std::io::Error| format!("{path}: {e}");
    let size = std::fs::metadata(path).map_err(io)?.len();
    let mut file = File::open(path).map_err(io)?;
    let (mut offsets, mut pos, mut header) = (Vec::new(), 0u64, [0u8; 8]);
    while pos < size {
        file.seek(SeekFrom::Start(pos)).map_err(io)?;
        file.read_exact(&mut header).map_err(io)?;
        if &header[..4] != b"BINP" {
            return Err(format!("{path}: no chunk header at byte {pos}"));
        }
        offsets.push(pos);
        pos += 8 + u64::from(u32::from_le_bytes(header[4..].try_into().unwrap()));
    }
    let chunks = chunks.min(offsets.len());
    let picked: Vec<u64> = (0..chunks).map(|i| offsets[(2 * i + 1) * offsets.len() / (2 * chunks)]).collect();
    println!("{} chunks in {path}, reading {chunks}", offsets.len());

    let (sender, receiver) = mpsc::sync_channel::<(String, u64, u64)>(2 * threads);
    thread::scope(|s| {
        for t in 0..threads {
            let (sender, picked, filter) = (sender.clone(), &picked, &filter);
            s.spawn(move || {
                let mut file = File::open(path).unwrap();
                let mut chunk = Vec::new();
                for &at in picked.iter().skip(t).step_by(threads) {
                    file.seek(SeekFrom::Start(at)).unwrap();
                    // Nothing is read past the chunk, so the file needs no buffering.
                    assert!(read_chunk_into(&mut file, &mut chunk).unwrap());
                    let mut state = (seed ^ at).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                    let (mut kept, mut lines) = (0u64, Vec::<String>::with_capacity(per_chunk));
                    let mut reader = ChunkReader::default();
                    while reader.has_next(&chunk) {
                        let entry = reader.next(&chunk);
                        if !filter(&entry) {
                            continue;
                        }
                        kept += 1;
                        // Reservoir sampling: every kept position is equally likely.
                        if lines.len() < per_chunk {
                            lines.push(entry_line(&entry));
                            continue;
                        }
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        let i = (u128::from(state) * u128::from(kept)) >> 64;
                        if i < per_chunk as u128 {
                            lines[i as usize] = entry_line(&entry);
                        }
                    }
                    let n = lines.len() as u64;
                    if sender.send((lines.concat(), n, kept)).is_err() {
                        return;
                    }
                }
            });
        }
        drop(sender);
        // Dropping the receiver on an error ends the threads.
        for (text, lines, kept) in receiver {
            emit(&text, lines, kept)?;
        }
        Ok(())
    })
}

/// Castling and en passant rights are left out: the network does not see them.
fn entry_line(entry: &TrainingDataEntry) -> String {
    let mut board = ['\0'; 64];
    for (color, letters) in [(Color::White, "PNBRQK"), (Color::Black, "pnbrqk")] {
        let types = [
            PieceType::Pawn,
            PieceType::Knight,
            PieceType::Bishop,
            PieceType::Rook,
            PieceType::Queen,
            PieceType::King,
        ];
        for (pt, letter) in types.into_iter().zip(letters.chars()) {
            let mut bb = entry.pos.pieces_bb_color(color, pt).bits();
            while bb != 0 {
                board[bb.trailing_zeros() as usize] = letter;
                bb &= bb - 1;
            }
        }
    }
    let mut line = String::with_capacity(96);
    for rank in (0..8).rev() {
        let mut empty = 0;
        for file in 0..8 {
            let c = board[rank * 8 + file];
            if c == '\0' {
                empty += 1;
                continue;
            }
            if empty > 0 {
                line.push_str(&empty.to_string());
                empty = 0;
            }
            line.push(c);
        }
        if empty > 0 {
            line.push_str(&empty.to_string());
        }
        if rank > 0 {
            line.push('/');
        }
    }
    let square = |i: u32| format!("{}{}", (b'a' + (i % 8) as u8) as char, i / 8 + 1);
    let stm = if entry.pos.side_to_move().ordinal() == 0 { 'w' } else { 'b' };
    let (from, to) = (entry.mv.from().index() as u32, entry.mv.to().index() as u32);
    line.push_str(&format!(
        " {stm} - - 0 1 | {} | {} | {} | {}{}\n",
        entry.score,
        entry.result,
        entry.ply,
        square(from),
        square(to)
    ));
    line
}

/// Fisher-Yates with a time-seeded xorshift, as bullet's loader does with
/// oorandom.
fn shuffle(data: &mut [ChessBoard]) {
    let mut state = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64 | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    for i in (0..data.len()).rev() {
        let idx = ((next() as u128 * (i as u128 + 1)) >> 64) as usize;
        data.swap(idx, i);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes chunks of the given body lengths and returns the file and size.
    fn fake(name: &str, lens: &[u32]) -> (String, u64) {
        let path = std::env::temp_dir().join(name).to_string_lossy().into_owned();
        let mut bytes = Vec::new();
        for &len in lens {
            bytes.extend_from_slice(b"BINP");
            bytes.extend_from_slice(&len.to_le_bytes());
            bytes.resize(bytes.len() + len as usize, 0);
        }
        std::fs::write(&path, &bytes).unwrap();
        (path, bytes.len() as u64)
    }

    #[test]
    fn offsets_land_on_chunk_boundaries() {
        // Chunks at 0, 108, 316 in a 424-byte file; 0 and 58 in a 108-byte one.
        let (a, sa) = fake("esper-binpack-a", &[100, 200, 100]);
        let (b, sb) = fake("esper-binpack-b", &[50, 42]);
        let (paths, sizes) = (vec![a, b], vec![sa, sb]);
        assert_eq!(start_offsets(&paths, &sizes, 0), vec![0, 0]);
        assert_eq!(start_offsets(&paths, &sizes, 1), vec![108, 0]);
        assert_eq!(start_offsets(&paths, &sizes, 108), vec![108, 0]);
        assert_eq!(start_offsets(&paths, &sizes, 109), vec![316, 0]);
        assert_eq!(start_offsets(&paths, &sizes, 317), vec![424, 0]);
        assert_eq!(start_offsets(&paths, &sizes, 424), vec![424, 0]);
        assert_eq!(start_offsets(&paths, &sizes, 425), vec![424, 58]);
        assert_eq!(start_offsets(&paths, &sizes, 424 + 58), vec![424, 58]);
    }
}

#[cfg(test)]
mod real_file {
    /// `ESPER_BINPACK=path cargo test --release real_offset -- --ignored --nocapture`:
    /// where a resume at superbatch 171 (6104 batches of 16384) would start.
    #[test]
    #[ignore]
    fn real_offset() {
        let path = std::env::var("ESPER_BINPACK").unwrap();
        let paths = vec![path];
        let sizes = vec![std::fs::metadata(&paths[0]).unwrap().len()];
        let density = super::kept_per_byte(&paths, &sizes, &crate::keep_binpack_entry);
        let bytes = (170.0 * 6104.0 * 16384.0 / density) as u64 % sizes[0];
        let at = super::start_offsets(&paths, &sizes, bytes);
        println!("density {density:.4} kept/byte, offset {bytes}, chunk at {} of {} ({:.1}%)", at[0], sizes[0], 100.0 * at[0] as f64 / sizes[0] as f64);
    }
}
