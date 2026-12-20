//! Qwen4 layer 2 Engram lookup. The checkpoint must stay immutable while
//! mapped. Share one `Ple` across requests and keep a `History` per sequence.
//! No borrowed mapped bytes escape a lookup. Drain readers before sleeping.
use crate::{
    Error::{Ple as Invalid, TokenId},
    Result,
    qwen4::{END_OF_TEXT, VOCAB_SIZE},
};
use memmap2::{Advice, Mmap, MmapOptions, UncheckedAdvice};
use serde::Deserialize;
use std::{array, collections::HashMap, fs::File, io, os::fd::AsRawFd, path::Path};

pub const HEADS: usize = 16;
pub const WIDTH: usize = 128;
pub const DIM: usize = HEADS * WIDTH;
const ROWS: usize = 1_250_028;
const PARTS: usize = 128;
const PREFIX: &str = "model.language_model.layers.1.ple.ple_embedding.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct History {
    previous: u32,
    older: u32,
}
impl Default for History {
    fn default() -> Self {
        Self {
            previous: END_OF_TEXT,
            older: END_OF_TEXT,
        }
    }
}

impl History {
    /// Begin at a chunk boundary, with the newest committed ID first.
    pub fn new(previous: u32, older: u32) -> Result<Self> {
        for id in [previous, older] {
            if id >= VOCAB_SIZE {
                return Err(TokenId(id));
            }
        }
        Ok(Self {
            previous,
            older: if previous == END_OF_TEXT {
                END_OF_TEXT
            } else {
                older
            },
        })
    }

    // Call only after validating id and hashing the current position.
    fn advance(&mut self, id: u32) {
        self.older = if id == END_OF_TEXT {
            END_OF_TEXT
        } else {
            self.previous
        };
        self.previous = id;
    }
}

#[derive(Debug)]
pub struct Metadata {
    pub layer_multipliers: [i64; 3],
    pub ngram_heads_vocab_sizes: [i64; HEADS],
    pub ngram_heads_offsets: [i64; HEADS],
    pub weight_scale: f32,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Tensor {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

struct Shard {
    file: File,
    map: Mmap,
}

impl Shard {
    #[allow(unsafe_code)]
    fn open(dir: &Path, number: usize) -> Result<Self> {
        let file = File::open(dir.join(format!("model-{number:05}-of-00011.safetensors")))?;
        // SAFETY: the model store publishes immutable files. MAP_PRIVATE,
        // PROT_READ, with no external references to the mapping.
        let map = unsafe { MmapOptions::new().map_copy_read_only(&file)? };
        map.advise(Advice::Random)?;
        Ok(Self { file, map })
    }

    fn header(&self) -> Result<(usize, HashMap<String, Tensor>)> {
        let bad = || Invalid("invalid safetensors header length".into());
        let n = u64::from_le_bytes(self.map.get(..8).ok_or_else(bad)?.try_into().unwrap());
        if n > 100_000_000 {
            return Err(bad());
        }
        let end = 8 + n as usize;
        Ok((
            end,
            serde_json::from_slice(self.map.get(8..end).ok_or_else(bad)?)?,
        ))
    }

    #[allow(unsafe_code)]
    fn discard(&mut self) -> io::Result<()> {
        // SAFETY: exclusive borrow rules out concurrent lookups. memmap2
        // 0.9 exposes MADV_DONTNEED only through UncheckedAdvice.
        unsafe {
            self.map.unchecked_advise(UncheckedAdvice::DontNeed)?;
        }
        // Linux distinguishes our page tables from the shared file cache.
        // SAFETY: the owned descriptor stays open for the entire syscall.
        let err =
            unsafe { libc::posix_fadvise(self.file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        if err != 0 {
            return Err(io::Error::from_raw_os_error(err));
        }
        Ok(())
    }
}

impl Metadata {
    fn load(dir: &Path) -> Result<Self> {
        let shard = Shard::open(dir, 6)?;
        let (base, header) = shard.header()?;
        let data = |name: &str, ty: &str, n: usize, width: usize| {
            let bad = || Invalid(format!("invalid {name}"));
            let tensor = header.get(&format!("{PREFIX}{name}")).ok_or_else(bad)?;
            let [lo, hi] = tensor.data_offsets;
            if tensor.dtype != ty || tensor.shape != [n] || hi.checked_sub(lo) != Some(n * width) {
                return Err(bad());
            }
            shard.map[base..].get(lo..hi).ok_or_else(bad)
        };
        fn ints<const N: usize>(bytes: &[u8]) -> [i64; N] {
            array::from_fn(|i| i64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap()))
        }
        let meta = Self {
            layer_multipliers: ints(data("layer_multipliers", "I64", 3, 8)?),
            ngram_heads_vocab_sizes: ints(data("ngram_heads_vocab_sizes", "I64", HEADS, 8)?),
            ngram_heads_offsets: ints(data("ngram_heads_offsets", "I64", HEADS, 8)?),
            weight_scale: f32::from_le_bytes(
                data("ngram_embedding.weight_scale", "F32", 1, 4)?
                    .try_into()
                    .unwrap(),
            ),
        };
        let mut next = 0;
        for (offset, n) in meta
            .ngram_heads_offsets
            .into_iter()
            .zip(meta.ngram_heads_vocab_sizes)
        {
            if offset != next
                || n < 2
                || n > (ROWS * PARTS) as i64 - next
                || (2..=n.isqrt()).any(|d| n % d == 0)
            {
                return Err(Invalid("invalid head offsets or prime sizes".into()));
            }
            next += n;
        }
        if (next as usize).next_multiple_of(512) != ROWS * PARTS
            || meta.weight_scale != 21.0 / 4096.0
        {
            return Err(Invalid("unexpected PLE row count or scale".into()));
        }
        Ok(meta)
    }

    fn rows(&self, id: u32, history: History) -> [usize; HEADS] {
        let [m0, m1, m2] = self.layer_multipliers;
        let h2 = m0.wrapping_mul(id.into()) ^ m1.wrapping_mul(history.previous.into());
        let h3 = h2 ^ m2.wrapping_mul(history.older.into());
        array::from_fn(|i| {
            let h = if i < 8 { h2 } else { h3 };
            (self.ngram_heads_offsets[i] + h.rem_euclid(self.ngram_heads_vocab_sizes[i])) as usize
        })
    }
}

/// E4M3FN has subnormals, signed zeros, finite exponent 15 and two NaNs.
fn fp8(byte: u8) -> f32 {
    let e = (byte >> 3) & 15;
    let m = byte & 7;
    let magnitude = if e == 0 {
        m as f32 / 512.0
    } else if e == 15 && m == 7 {
        f32::NAN
    } else {
        f32::from_bits(((e as u32 + 120) << 23) | ((m as u32) << 20))
    };
    if byte & 128 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

fn bf16_bits(x: f32) -> u16 {
    if x.is_nan() {
        return 0xffff;
    }
    let bits = x.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

pub struct Ple {
    files: Vec<Shard>,
    // Logical part -> (physical file, absolute byte offset).
    parts: [(usize, usize); PARTS],
    meta: Metadata,
    fp32: [f32; 256],
    bf16: [u16; 256],
}

impl Ple {
    /// Map files 1..=5 and read the small tensors via a temporary map of 6.
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let meta = Metadata::load(dir)?;
        let mut files = Vec::with_capacity(5);
        let mut parts = [(0, 0); PARTS];
        for file in 0..5 {
            let shard = Shard::open(dir, file + 1)?;
            let (base, header) = shard.header()?;
            let mut starts = Vec::new();
            for (p, location) in parts.iter_mut().enumerate().skip(file * 27).take(27) {
                let key = format!("{PREFIX}ngram_embedding.shard_{p}.weight");
                let t = header
                    .get(&key)
                    .ok_or_else(|| Invalid(format!("missing {key}")))?;
                let [lo, hi] = t.data_offsets;
                if t.dtype != "F8_E4M3"
                    || t.shape != [ROWS, WIDTH]
                    || hi.checked_sub(lo) != Some(ROWS * WIDTH)
                    || hi > shard.map.len() - base
                {
                    return Err(Invalid(format!("bad shape, dtype or range for {key}")));
                }
                starts.push(lo);
                *location = (file, base + lo);
            }
            starts.sort_unstable();
            if starts
                .iter()
                .enumerate()
                .any(|(i, &lo)| lo != i * ROWS * WIDTH)
                || base + starts.len() * ROWS * WIDTH != shard.map.len()
            {
                return Err(Invalid("overlap or hole in PLE payload".into()));
            }
            files.push(shard);
        }
        // The scale and every E4M3FN finite value are exactly representable
        // in BF16. Round only the product, using ties-to-even.
        let fp32 = array::from_fn(|i| fp8(i as u8) * meta.weight_scale);
        let bf16 = fp32.map(bf16_bits);
        Ok(Self {
            files,
            parts,
            meta,
            fp32,
            bf16,
        })
    }

    pub fn metadata(&self) -> &Metadata {
        &self.meta
    }

    /// Hash before advancing. EOS still sees its own left context.
    pub fn row_ids(&self, id: u32, history: History) -> Result<[usize; HEADS]> {
        if id >= VOCAB_SIZE {
            return Err(TokenId(id));
        }
        Ok(self.meta.rows(id, history))
    }

    fn address(&self, row: usize) -> (usize, usize) {
        let (file, base) = self.parts[row / ROWS];
        (file, base + (row % ROWS) * WIDTH)
    }

    fn read_head<T: Copy>(&self, (file, start): (usize, usize), table: &[T; 256]) -> [T; WIDTH] {
        let raw = &self.files[file].map[start..start + WIDTH];
        array::from_fn(|i| table[raw[i] as usize])
    }

    fn lookup<T: Copy>(
        &self,
        id: u32,
        history: &mut History,
        table: &[T; 256],
        out: &mut [T; DIM],
    ) -> Result<()> {
        let rows = self.row_ids(id, *history)?;
        for (row, head) in rows.into_iter().zip(out.as_chunks_mut::<WIDTH>().0) {
            *head = self.read_head(self.address(row), table);
        }
        history.advance(id);
        Ok(())
    }

    /// Write 16 contiguous 128-element heads. Only successful calls advance history.
    pub fn lookup_f32(&self, id: u32, history: &mut History, out: &mut [f32; DIM]) -> Result<()> {
        self.lookup(id, history, &self.fp32, out)
    }
    /// Same layout, returning raw BF16 bits.
    pub fn lookup_bf16(&self, id: u32, history: &mut History, out: &mut [u16; DIM]) -> Result<()> {
        self.lookup(id, history, &self.bf16, out)
    }

    // Prefill in bounded tiles. Hash in sequence order, gather unique rows
    // in file order and scatter back to the original token and head.
    fn batch<T: Copy>(
        &self,
        ids: &[u32],
        history: &mut History,
        table: &[T; 256],
        out: &mut [[T; DIM]],
    ) -> Result<()> {
        const TILE: usize = 1024;
        if ids.len() != out.len() {
            return Err(Invalid("expected one output vector per input token".into()));
        }
        if let Some(&bad) = ids.iter().find(|&&id| id >= VOCAB_SIZE) {
            return Err(TokenId(bad));
        }
        let mut reads = Vec::with_capacity(ids.len().min(TILE) * HEADS);
        for (tokens, dest) in ids.chunks(TILE).zip(out.chunks_mut(TILE)) {
            reads.clear();
            for (index, &id) in tokens.iter().enumerate() {
                for (head, row) in self.meta.rows(id, *history).into_iter().enumerate() {
                    reads.push((self.address(row), index * HEADS + head));
                }
                history.advance(id);
            }
            reads.sort_unstable_by_key(|r| r.0);
            let heads = dest.as_flattened_mut().as_chunks_mut::<WIDTH>().0;
            for group in reads.chunk_by(|a, b| a.0 == b.0) {
                let head = self.read_head(group[0].0, table);
                for &(_, position) in group {
                    heads[position] = head;
                }
            }
        }
        Ok(())
    }

    /// Prefill a contiguous chunk of one sequence. Invalid input leaves the
    /// request history and caller-owned output unchanged.
    pub fn lookup_batch_f32(
        &self,
        ids: &[u32],
        history: &mut History,
        out: &mut [[f32; DIM]],
    ) -> Result<()> {
        self.batch(ids, history, &self.fp32, out)
    }

    /// Prefill with BF16 output, in the same token-major layout.
    pub fn lookup_batch_bf16(
        &self,
        ids: &[u32],
        history: &mut History,
        out: &mut [[u16; DIM]],
    ) -> Result<()> {
        self.batch(ids, history, &self.bf16, out)
    }

    /// Drop this process's PLE RSS and request file-cache reclamation.
    /// Cache eviction is advisory. The next lookup faults pages back in.
    pub fn drop_pages(&mut self) -> Result<()> {
        let mut first = None;
        for file in &mut self.files {
            if let Err(err) = file.discard() {
                first.get_or_insert(err);
            }
        }
        first.map_or(Ok(()), |e| Err(e.into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats() {
        assert_eq!(fp8(128).to_bits(), (-0.0f32).to_bits());
        assert_eq!(fp8(1), 1.0 / 512.0);
        assert_eq!(fp8(8), 1.0 / 64.0);
        assert_eq!(fp8(56), 1.0);
        assert_eq!(fp8(126), 448.0);
        assert_eq!(fp8(254), -448.0);
        assert!(fp8(127).is_nan() && fp8(255).is_nan());
        assert_eq!(bf16_bits(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(bf16_bits(f32::from_bits(0x3f81_8000)), 0x3f82);
    }
}
