//! Synchronous TP=2 Inkling-2-Mini. Each call owns the sequence slots
//! exclusively. Speculation publishes only the accepted input prefix.
pub mod loader;
mod session;
use crate::{bs_candidate_t, bs_kv_config_t, check, sampling};
use ptx_kv::{BLOCK_TOKENS, HostL2Cache, KvCompressionConfig, KvDtype, L2Entry};
use serde::Serialize;
pub use session::InklingSession;
use std::{ffi::c_void, path::Path, ptr::null_mut, time::Instant};
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
pub const VOCAB: usize = 200058;
const SPEC: i32 = 1;
const CONTEXT: i32 = 2;
const LAST: i32 = 4;
const NO_HEAD: i32 = 8;

// Bit 15 distinguishes the fused short-attention sink. Bits 8..14
// carry the original GEMM row count, including graph padding. A suffix
// resumed from L2 must use the same math as its initial prefill.
fn prefill_plan(rows: usize) -> i32 {
    let rows = rows.min(64);
    let padded = match rows {
        0..=16 => 0,
        17..=24 => 24,
        25..=32 => 32,
        _ => rows as i32,
    };
    (padded << 8) | (i32::from(rows > 21) << 15)
}

fn compatible_plan(a: usize, b: usize) -> bool {
    (a >= 33 && b >= 33) || prefill_plan(a) == prefill_plan(b)
}

#[repr(C)]
struct Native {
    _opaque: [u8; 0],
}
#[repr(C)]
struct Input {
    pos: [i32; 64],
    ids: [i32; 64],
    seq: [i32; 64],
    base: [i32; 64],
    temperature: f32,
    seed: u64,
}
impl Input {
    fn new(temperature: f32, seed: u64) -> Self {
        Self {
            pos: [0; 64],
            ids: [200056; 64],
            seq: [0; 64],
            base: [0; 64],
            temperature,
            seed,
        }
    }
    fn set(&mut self, r: usize, id: i32, seq: usize, pos: usize, base: usize) {
        self.ids[r] = id;
        self.seq[r] = seq as i32;
        self.pos[r] = pos as i32;
        self.base[r] = base as i32;
    }
}
#[repr(C)]
struct Output {
    best: [bs_candidate_t; 64],
    proposals: [i32; 56],
    ids: [i32; 896],
    scores: [f32; 896],
}
unsafe extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, length: i64, advice: i32) -> i32;
    fn bs_inkling_create(
        src: *const loader::Tensor,
        n: usize,
        bytes: usize,
        capacity: usize,
        batch: usize,
        config: *const bs_kv_config_t,
        out: *mut *mut Native,
    ) -> i32;
    fn bs_inkling_run(
        e: *mut Native,
        input: *const Input,
        b: i32,
        m: i32,
        flags: i32,
        out: *mut Output,
        logits: *mut f32,
    ) -> i32;
    fn bs_inkling_warm(e: *mut Native, b: i32) -> i32;
    fn bs_inkling_suspend(e: *mut Native, wake: i32) -> i32;
    fn bs_inkling_prefix(
        e: *mut Native,
        len: i32,
        seq: i32,
        base: i32,
        data: *mut c_void,
        bytes: *mut usize,
        restore: i32,
    ) -> i32;
    fn bs_inkling_kv_bytes(e: *const Native) -> usize;
    fn bs_inkling_destroy(e: *mut Native);
}

pub const DEFAULT_KV: KvCompressionConfig = KvCompressionConfig {
    swa_k_dtype: None,
    swa_v_dtype: None,
    k_dtype: KvDtype::Fp8E4M3,
    v_dtype: KvDtype::Fp8E4M3,
    k_group_size: 64,
    v_group_size: 64,
    block_tokens: BLOCK_TOKENS,
};

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub max_model_len: usize,
    /// Sixteen token pages across all sequences for each global visit.
    pub kv_blocks: usize,
    pub kv: KvCompressionConfig,
    pub max_batch: usize,
    pub host_l2_bytes: usize,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            max_model_len: 4096,
            kv_blocks: 2048,
            kv: DEFAULT_KV,
            max_batch: 8,
            host_l2_bytes: 0,
        }
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Sampling {
    pub dflash: bool,
    pub temperature: f32,
    pub seed: u64,
}
#[derive(Serialize, Debug)]
pub struct Generation {
    pub tokens: Vec<Vec<i32>>,
    /// Accepted proposals per live sequence per iteration, before clipping.
    pub accepted: Vec<Vec<usize>>,
    pub prefill_s: f64,
    pub decode_s: f64,
    #[serde(skip)]
    pub first_logits: Vec<Vec<f32>>,
}
#[derive(PartialEq)]
enum State {
    Ready,
    Sleeping,
    Faulted,
}
pub struct Engine {
    raw: *mut Native,
    config: Config,
    state: State,
    prefills: u64,
    l2: HostL2Cache,
    arena: Vec<u8>,
    files: Vec<std::fs::File>,
}
impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { bs_inkling_destroy(self.raw) }
    }
}
impl Engine {
    pub fn new(config: Config) -> Result<Self> {
        Self::open(config, loader::TARGET.as_ref(), loader::DRAFT.as_ref())
    }
    pub fn open(config: Config, target: &Path, draft: &Path) -> Result<Self> {
        if !(1..=8).contains(&config.max_batch)
            || !(1..=500000).contains(&config.max_model_len)
            || !(1..=31250).contains(&config.kv_blocks)
        {
            return Err("invalid batch, page count or model length".into());
        }
        config.kv.validate(128)?;
        if config.kv.block_tokens != BLOCK_TOKENS {
            return Err("Inkling requires 16-token pages".into());
        }
        let (raw, files) = loader::load(&config, target, draft)?;
        Ok(Self {
            raw,
            files,
            config,
            state: State::Ready,
            prefills: 0,
            l2: HostL2Cache::new(config.host_l2_bytes),
            arena: vec![],
        })
    }
    /// Target global and sliding-window cache bytes per GPU, excluding
    /// draft context, convolution histories and allocator rounding.
    pub fn kv_bytes_per_gpu(&self) -> usize {
        unsafe { bs_inkling_kv_bytes(self.raw) }
    }
    /// Completed prompt predictions, counting a chunked prefill once and
    /// counting each sequence in a grouped prefill separately.
    pub fn prefill_count(&self) -> u64 {
        self.prefills
    }
    fn ready(&self) -> Result<()> {
        if self.state != State::Ready {
            return Err("engine not ready".into());
        }
        Ok(())
    }
    pub fn capture(&mut self) -> Result<()> {
        self.ready()?;
        for b in [1, 4, 8] {
            if b <= self.config.max_batch {
                check(unsafe { bs_inkling_warm(self.raw, b as i32) })?;
            }
        }
        Ok(())
    }
    fn run(
        &mut self,
        input: &Input,
        b: usize,
        m: usize,
        flags: i32,
        read: bool,
    ) -> Result<(Output, Vec<f32>)> {
        self.ready()?;
        let rows = if flags & LAST != 0 {
            1 + ((flags >> 5) & 7) as usize
        } else {
            m * b
        };
        let mut logits = if read { vec![0.; VOCAB * rows] } else { vec![] };
        let ptr = if read {
            logits.as_mut_ptr()
        } else {
            null_mut()
        };
        // SAFETY: the native call is synchronous. Every bit pattern of the
        // flat scalar output record is valid, including its zero initial value.
        let mut out: Output = unsafe { std::mem::zeroed() };
        if let Err(err) = check(unsafe {
            bs_inkling_run(self.raw, input, b as i32, m as i32, flags, &mut out, ptr)
        }) {
            self.state = State::Faulted;
            return Err(err.into());
        }
        if flags & NO_HEAD == 0
            && out.best[..rows]
                .iter()
                .any(|x| !x.score.is_finite() || x.id < 0 || x.id as usize >= VOCAB)
        {
            return Err("invalid target output".into());
        }
        if flags & LAST != 0 {
            self.prefills += rows as u64;
        }
        Ok((out, logits))
    }
    fn validate(&self, ids: &[i32], extra: usize) -> Result<usize> {
        let len = ids.len().checked_add(extra).ok_or("length overflow")?;
        if ids.is_empty()
            || len > self.config.max_model_len.min(self.config.kv_blocks * 16)
            || ids.iter().any(|&t| !(0..VOCAB as i32).contains(&t))
        {
            return Err("invalid token, empty input or capacity exceeded".into());
        }
        Ok(len)
    }
    fn chunk(
        &mut self,
        ids: &[i32],
        seq: usize,
        base: usize,
        start: usize,
        flags: i32,
        read: bool,
    ) -> Result<(Output, Vec<f32>)> {
        let mut input = Input::new(0., 0);
        for (i, &id) in ids.iter().enumerate() {
            input.set(i, id, seq, start + i, base);
        }
        self.run(&input, 1, ids.len(), flags, read)
    }
    /// Exact full-vocabulary capped logits after the last input token.
    pub fn forward(&mut self, ids: &[i32]) -> Result<Vec<f32>> {
        self.validate(ids, 0)?;
        self.prefill(ids, 0, 0, false, true, false)
            .map(|(_, logits)| logits)
    }
    /// Score a supplied continuation with the one-token decode graph.
    /// Each row predicts the corresponding token, including the first row
    /// from prefill. Streaming the rows bounds host storage for long traces.
    pub fn score_continuation(
        &mut self,
        prompt: &[i32],
        tokens: &[i32],
        mut visit: impl FnMut(usize, &[f32]),
    ) -> Result<()> {
        self.validate(prompt, tokens.len())?;
        self.validate(tokens, 0)?;
        visit(0, &self.forward(prompt)?);
        for (i, &token) in tokens[..tokens.len() - 1].iter().enumerate() {
            let mut input = Input::new(0., 0);
            input.set(0, token, 0, prompt.len() + i, 0);
            let (_, scores) = self.run(&input, 1, 1, 0, true)?;
            visit(i + 1, &scores);
        }
        Ok(())
    }
    /// Natural log probabilities of input tokens 1..len, conditioned on
    /// each preceding prefix. The first token has no conditioning input.
    pub fn prompt_logprobs(&mut self, ids: &[i32]) -> Result<Vec<f64>> {
        self.validate(ids, 0)?;
        let mut result = Vec::new();
        for (i, c) in ids[..ids.len() - 1].chunks(64).enumerate() {
            let (_, logits) = self.chunk(c, 0, 0, 64 * i, prefill_plan(c.len()), true)?;
            for row in logits.as_chunks::<VOCAB>().0 {
                let token = ids[result.len() + 1] as usize;
                result.push(row[token] as f64 - logsumexp(row));
            }
        }
        Ok(result)
    }
    fn prefill(
        &mut self,
        ids: &[i32],
        seq: usize,
        base: usize,
        draft: bool,
        read: bool,
        cache: bool,
    ) -> Result<(Output, Vec<f32>)> {
        let mut start = self.restore_prefix(ids, seq, base)?;
        // Snapshot a completed tile during the original prefill. Context
        // features in the snapshot allow a later speculative continuation.
        let prefix = (ids.len() - 1) / 64 * 64;
        let save = cache && prefix > start && self.config.host_l2_bytes > self.arena.len();
        let snapshot = if save {
            self.prefix_bytes(prefix)?
        } else {
            None
        };
        loop {
            let chunk_base = start / 64 * 64;
            let end = (chunk_base + 64).min(ids.len());
            let context = draft || (snapshot.is_some() && end <= prefix);
            let mode = (if context { CONTEXT } else { 0 }) | prefill_plan(end - chunk_base);
            if end == ids.len() {
                return self.chunk(&ids[start..], seq, base, start, mode | LAST, read);
            }
            self.chunk(&ids[start..end], seq, base, start, mode | NO_HEAD, false)?;
            if end == prefix
                && let Some(bytes) = snapshot
            {
                self.store_prefix(&ids[..end], bytes)?;
            }
            start = end;
        }
    }
    pub fn generate(
        &mut self,
        prompts: &[&[i32]],
        count: usize,
        params: Sampling,
        read_first: bool,
    ) -> Result<Generation> {
        let start = Instant::now();
        let b = prompts.len();
        if count == 0
            || b == 0
            || b > self.config.max_batch
            || params.temperature < 0.
            || !params.temperature.is_finite()
        {
            return Err("invalid generation parameters".into());
        }
        let lengths = prompts
            .iter()
            .map(|p| self.validate(p, count))
            .collect::<Result<Vec<_>>>()?;
        let spare = (self.config.kv_blocks * 16)
            .checked_sub(lengths.iter().sum())
            .ok_or("insufficient global pages")?;
        let padding = if params.dflash { 7.min(spare / b) } else { 0 };
        let mut total = 0;
        let mut bases = Vec::with_capacity(b);
        for len in &lengths {
            bases.push(total);
            total += len + padding;
        }
        let sampled = params.temperature > 0.;
        let mut tokens = vec![vec![]; b];
        let mut accepted = vec![vec![]; b];
        let mut first_logits = vec![];
        // Combine compatible short requests without padding the KV cache.
        // The native head gathers just the last row of each sequence.
        for (i, p) in prompts.iter().enumerate() {
            if !tokens[i].is_empty() {
                continue;
            }
            if !sampled && !read_first && self.l2.bytes() == 0 && (17..=47).contains(&p.len()) {
                let mut input = Input::new(0., 0);
                let mut group = Vec::new();
                let mut rows = 0;
                for (j, seq) in prompts.iter().enumerate().skip(i) {
                    if !tokens[j].is_empty()
                        || rows + seq.len() > 64
                        || !compatible_plan(p.len(), seq.len())
                    {
                        continue;
                    }
                    for (pos, &id) in seq.iter().enumerate() {
                        input.set(rows, id, j, pos, bases[j]);
                        rows += 1;
                    }
                    group.push(j);
                }
                if group.len() > 1 {
                    let flags = LAST
                        | (((group.len() - 1) as i32) << 5)
                        | prefill_plan(p.len())
                        | if params.dflash { CONTEXT } else { 0 };
                    let (out, _) = self.run(&input, 1, rows, flags, false)?;
                    for (j, seq) in group.into_iter().enumerate() {
                        tokens[seq].push(out.best[j].id);
                    }
                    continue;
                }
            }
            let (out, mut scores) =
                self.prefill(p, i, bases[i], params.dflash, read_first || sampled, false)?;
            if read_first {
                first_logits.push(scores.clone());
            }
            let token = out.first(params, i, p.len(), &mut scores)?;
            tokens[i].push(token);
        }
        let prefill_s = start.elapsed().as_secs_f64();
        let decode = Instant::now();
        while tokens.iter().any(|v| v.len() < count) {
            let spec = params.dflash
                && tokens.iter().enumerate().all(|(i, v)| {
                    let end = if v.len() == count {
                        8
                    } else {
                        prompts[i].len() + v.len() + 7
                    };
                    end <= self.config.max_model_len.min(lengths[i] + padding)
                });
            let width = if spec { 8 } else { 1 };
            let mut input = Input::new(params.temperature, params.seed);
            for i in 0..b {
                let v = &tokens[i];
                let pos = if v.len() == count {
                    0
                } else {
                    prompts[i].len() + v.len() - 1
                };
                for j in 0..width {
                    input.set(
                        i * width + j,
                        if j == 0 { *v.last().unwrap() } else { 200056 },
                        i,
                        pos + j,
                        bases[i],
                    );
                }
            }
            let flags = if spec {
                SPEC | CONTEXT
            } else if params.dflash {
                CONTEXT
            } else {
                0
            };
            let (out, mut logits) = self.run(&input, b, width, flags, sampled)?;
            for i in 0..b {
                let v = &mut tokens[i];
                if v.len() == count {
                    continue;
                }
                let n = out.extend_verified(v, &input, i, width, &mut logits)?;
                if spec {
                    accepted[i].push(n);
                }
                v.truncate(count);
                // The final emitted token is uncomputed. Re-derive the
                // published end from the length instead of advancing by 8.
            }
        }
        Ok(Generation {
            tokens,
            accepted,
            prefill_s,
            decode_s: decode.elapsed().as_secs_f64(),
            first_logits,
        })
    }
    pub fn cache_prefix(&mut self, ids: &[i32]) -> Result<usize> {
        self.ready()?;
        let len = self.validate(ids, 0)?;
        if !len.is_multiple_of(BLOCK_TOKENS) {
            return Err("unaligned prefix".into());
        }
        let key = ids.iter().map(|&x| x as u32).collect::<Vec<_>>();
        if let Some(entry) = self.l2.get(&key) {
            return Ok(entry.bytes);
        }
        let bytes = self.prefix_bytes(len)?.ok_or("L2 arena full")?;
        for (i, c) in ids.chunks(64).enumerate() {
            let flags = CONTEXT | NO_HEAD | prefill_plan(c.len() + 1);
            self.chunk(c, 0, 0, 64 * i, flags, false)?;
        }
        self.store_prefix(ids, bytes)?;
        Ok(bytes)
    }
    fn prefix_bytes(&self, len: usize) -> Result<Option<usize>> {
        let mut bytes = 0;
        check(unsafe { bs_inkling_prefix(self.raw, len as i32, 0, 0, null_mut(), &mut bytes, 0) })?;
        Ok((bytes <= self.config.host_l2_bytes - self.arena.len()).then_some(bytes))
    }
    fn store_prefix(&mut self, ids: &[i32], mut bytes: usize) -> Result<()> {
        let key = ids.iter().map(|&x| x as u32).collect::<Vec<_>>();
        let len = ids.len();
        let offset = self.arena.len();
        self.arena.try_reserve_exact(bytes)?;
        self.arena.resize(offset + bytes, 0);
        check(unsafe {
            bs_inkling_prefix(
                self.raw,
                len as i32,
                0,
                0,
                self.arena[offset..].as_mut_ptr().cast(),
                &mut bytes,
                0,
            )
        })?;
        self.l2.insert(key, L2Entry { offset, bytes })?;
        Ok(())
    }
    fn restore_prefix(&mut self, ids: &[i32], seq: usize, base: usize) -> Result<usize> {
        self.ready()?;
        if self.l2.bytes() == 0 {
            return Ok(0);
        }
        let key = ids.iter().map(|&x| x as u32).collect::<Vec<_>>();
        for n in (1..=(ids.len() - 1) / BLOCK_TOKENS).rev() {
            let len = n * BLOCK_TOKENS;
            let chunk_base = (len - 1) / 64 * 64;
            if !compatible_plan(len + 1 - chunk_base, ids.len() - chunk_base) {
                continue;
            }
            if let Some(mut entry) = self.l2.get(&key[..len]) {
                check(unsafe {
                    bs_inkling_prefix(
                        self.raw,
                        len as i32,
                        seq as i32,
                        base as i32,
                        self.arena[entry.offset..].as_mut_ptr().cast(),
                        &mut entry.bytes,
                        1,
                    )
                })?;
                return Ok(len);
            }
        }
        Ok(0)
    }
    pub fn sleep(&mut self, level: u32) -> Result<Memory> {
        self.ready()?;
        if level != 1 {
            return Err("only level 1 is supported".into());
        }
        self.state = State::Faulted;
        self.l2.evict_all_l2_for_sleep();
        self.arena = Vec::new();
        // The cgroup includes file cache. Release this model's clean,
        // unmapped checkpoint pages before backing up either GPU.
        use std::os::fd::AsRawFd;
        for f in &self.files {
            unsafe {
                posix_fadvise(f.as_raw_fd(), 0, 0, 4);
            }
        }
        check(unsafe { bs_inkling_suspend(self.raw, 0) })?;
        let mem = Memory::read()?;
        if mem.vram_mib.iter().any(|&x| x > 1024) || mem.rss_bytes.max(mem.cgroup_bytes) > 28 << 30
        {
            return Err(format!("sleep limit exceeded {mem:?}").into());
        }
        self.state = State::Sleeping;
        Ok(mem)
    }
    pub fn wake_up(&mut self) -> Result<()> {
        if self.state != State::Sleeping {
            return Err("engine not sleeping".into());
        }
        self.state = State::Faulted;
        check(unsafe { bs_inkling_suspend(self.raw, 1) })?;
        self.state = State::Ready;
        Ok(())
    }
}

pub fn logsumexp(row: &[f32]) -> f64 {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    max + row
        .iter()
        .map(|&x| (x as f64 - max).exp())
        .sum::<f64>()
        .ln()
}
#[derive(Debug, Serialize)]
pub struct Memory {
    pub rss_bytes: u64,
    pub cgroup_bytes: u64,
    pub vram_mib: [u64; 2],
}
impl Memory {
    pub fn read() -> Result<Self> {
        let status = std::fs::read_to_string("/proc/self/status")?;
        let rss_bytes = status
            .lines()
            .find_map(|l| l.strip_prefix("VmRSS:"))
            .and_then(|s| s.split_whitespace().next())
            .ok_or("missing RSS")?
            .parse::<u64>()?
            * 1024;
        let cgroup_bytes = std::fs::read_to_string("/sys/fs/cgroup/memory.current")?
            .trim()
            .parse()?;
        let output = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
            .output()?;
        if !output.status.success() {
            return Err("nvidia-smi failed".into());
        }
        let vram_mib = std::str::from_utf8(&output.stdout)?
            .lines()
            .map(str::parse)
            .collect::<std::result::Result<Vec<_>, _>>()?
            .try_into()
            .map_err(|_| "expected two GPUs")?;
        Ok(Self {
            rss_bytes,
            cgroup_bytes,
            vram_mib,
        })
    }
}
