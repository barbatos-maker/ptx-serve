//! Muse-Glimmer mixed-precision text inference, one exclusive TP=2 owner.
//! Sessions borrow the engine across prefill and decode. Level 1 discards
//! KV, graph executables and backing storage, keeping the VMM reservations.
pub mod loader;
mod session;
pub use crate::inkling2::{Memory, Result, Sampling, logsumexp};
use crate::{bs_candidate_t, bs_kv_config_t, check};
pub use ptx_kv::{KvCompressionConfig, KvDtype};
use serde::Serialize;
pub use session::{Generation, Session, top20};
pub type MuseGlimmerSession<'a> = Session<'a>;
use std::{
    path::{Path, PathBuf},
    ptr::null_mut,
};

pub const VOCAB: usize = 202048;
pub const DEFAULT_KV: KvCompressionConfig = KvCompressionConfig {
    swa_k_dtype: None,
    swa_v_dtype: None,
    k_dtype: KvDtype::Bf16,
    v_dtype: KvDtype::Bf16,
    k_group_size: 64,
    v_group_size: 32,
    block_tokens: 16,
};
const ROWS: usize = 256;
const BATCH: usize = 8;
#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub max_model_len: usize,
    pub max_batch: usize,
    pub kv: KvCompressionConfig,
    pub graphs: bool,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            max_model_len: 4096,
            max_batch: BATCH,
            kv: DEFAULT_KV,
            graphs: true,
        }
    }
}
#[repr(C)]
struct Native {
    _opaque: [u8; 0],
}
#[repr(C)]
struct Input {
    ids: [u32; ROWS],
    seq: [i32; BATCH],
    pos: [i32; BATCH],
    pitch: i32,
    seed: u64,
    temperature: f32,
    write_logits: i32,
}
impl Default for Input {
    fn default() -> Self {
        Self {
            ids: [0; ROWS],
            seq: [0; BATCH],
            pos: [0; BATCH],
            pitch: 0,
            seed: 0,
            temperature: 0.,
            write_logits: 0,
        }
    }
}
#[repr(C)]
struct Output {
    best: [bs_candidate_t; BATCH * 16],
    proposals: [u32; BATCH * 15],
    conditional: [bs_candidate_t; BATCH * 15 * 16],
}
#[repr(C)]
#[derive(Debug, Serialize, PartialEq, Eq, Clone, Copy, Default)]
pub struct Allocation {
    pub model: [usize; 2],
    pub state: [usize; 2],
    pub kv_bytes: usize,
    pub state_bytes: usize,
    pub weight_bytes: usize,
}
unsafe extern "C" {
    fn bs_muse_create(
        cap: i32,
        batch: i32,
        graphs: i32,
        kv: *const bs_kv_config_t,
        swa: *const bs_kv_config_t,
        qat: i32,
        draft: i32,
        out: *mut *mut Native,
    ) -> i32;
    fn bs_muse_upload(e: *mut Native, ts: *const loader::Tensor, n: usize, wake: i32) -> i32;
    fn bs_muse_memory(e: *mut Native, out: *mut Allocation) -> i32;
    fn bs_muse_capture(e: *mut Native, batch: i32) -> i32;
    fn bs_muse_run(
        e: *mut Native,
        input: *const Input,
        batch: i32,
        width: i32,
        mode: i32,
        out: *mut Output,
        logits: *mut f32,
    ) -> i32;
    fn bs_muse_top20(
        e: *mut Native,
        row: i32,
        candidates: *mut bs_candidate_t,
        sums: *mut f32,
    ) -> i32;
    fn bs_muse_fork(e: *mut Native, src: i32, dst: i32, length: i32, draft: i32) -> i32;
    fn bs_muse_sleep(e: *mut Native) -> i32;
    fn bs_muse_destroy(e: *mut Native);
}
#[derive(PartialEq, Eq, Debug, Clone, Copy)]
pub enum State {
    Ready,
    Sleeping,
    Faulted,
}
pub struct Engine {
    raw: *mut Native,
    config: Config,
    target: PathBuf,
    draft: Option<PathBuf>,
    qat: bool,
    revision: loader::Revision,
    state: State,
    allocation: Allocation,
}
impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { bs_muse_destroy(self.raw) }
    }
}
impl Engine {
    pub fn new(config: Config) -> Result<Self> {
        Self::open(config, Path::new(loader::TARGET))
    }
    pub fn open(config: Config, target: &Path) -> Result<Self> {
        Self::open_pair(config, target, None)
    }
    pub fn open_pair(config: Config, target: &Path, draft: Option<&Path>) -> Result<Self> {
        let extended = target.join("qat_quantization_spec.json").is_file();
        if !(1..=if extended { 1048576 } else { 131072 }).contains(&config.max_model_len)
            || !(1..=BATCH).contains(&config.max_batch)
            || !config.kv.block_tokens.is_power_of_two()
            || config.kv.block_tokens > 128
        {
            return Err("invalid Muse context length, batch or KV page size".into());
        }
        let kv = bs_kv_config_t::try_from(config.kv)?;
        let revision = loader::revision(target, draft)?;
        let layout = loader::Layout::open(target, &revision, draft)?;
        let qat = layout.qat;
        if !qat && config.max_model_len > 131072 {
            return Err("invalid Muse context".into());
        }
        let swa = bs_kv_config_t::try_from(config.kv.sliding())?;
        let mut raw = null_mut();
        // SAFETY: the constructor copies the validated config and either returns
        // a unique handle or releases both partially initialized ranks.
        check(unsafe {
            bs_muse_create(
                config.max_model_len.next_multiple_of(128) as i32,
                config.max_batch as i32,
                config.graphs.into(),
                &kv,
                &swa,
                qat.into(),
                draft.is_some().into(),
                &mut raw,
            )
        })?;
        let mut e = Self {
            raw,
            config,
            revision,
            target: target.into(),
            draft: draft.map(PathBuf::from),
            qat,
            state: State::Faulted,
            allocation: Allocation::default(),
        };
        e.upload(layout, false)?;
        Ok(e)
    }
    fn upload(&mut self, layout: loader::Layout, wake: bool) -> Result<()> {
        // SAFETY: Layout owns every referenced mapping. The synchronous loader
        // drains both staging buffers before returning, including on errors.
        check(unsafe {
            bs_muse_upload(
                self.raw,
                layout.pieces.as_ptr(),
                layout.pieces.len(),
                wake.into(),
            )
        })?;
        drop(layout);
        if loader::revision(&self.target, self.draft.as_deref())? != self.revision {
            return Err("Muse checkpoint changed during upload".into());
        }
        let a = self.allocation()?;
        if wake && self.allocation != a {
            return Err("Muse VMM address or layout changed on wake".into());
        }
        self.allocation = a;
        if self.config.graphs {
            for b in [1, 4, 8] {
                if b <= self.config.max_batch {
                    check(unsafe { bs_muse_capture(self.raw, b as i32) })?;
                }
            }
        }
        self.state = State::Ready;
        Ok(())
    }
    pub fn state(&self) -> State {
        self.state
    }
    pub fn allocation(&self) -> Result<Allocation> {
        let mut info = Allocation::default();
        check(unsafe { bs_muse_memory(self.raw, &mut info) })?;
        Ok(info)
    }
    pub fn kv_bytes_per_gpu(&self) -> usize {
        self.allocation.kv_bytes
    }
    pub fn sleep(&mut self, level: u32) -> Result<Memory> {
        if level != 1 || self.state != State::Ready {
            return Err("Muse requires level 1 and ready state".into());
        }
        self.state = State::Faulted;
        check(unsafe { bs_muse_sleep(self.raw) })?;
        let mut mem = Memory::read()?;
        if mem.cgroup_bytes > 28 << 30 {
            loader::release(&self.revision)?;
        }
        for _ in 0..5 {
            if mem.vram_mib.iter().all(|&v| v <= 1024) && mem.cgroup_bytes <= 28 << 30 {
                self.state = State::Sleeping;
                return Ok(mem);
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
            mem = Memory::read()?;
        }
        Err(format!("Muse sleep exceeds device or cgroup limit {mem:?}").into())
    }
    pub fn wake_up(&mut self) -> Result<()> {
        if self.state != State::Sleeping {
            return Err("Muse engine is not sleeping".into());
        }
        self.state = State::Faulted;
        if self.revision != loader::revision(&self.target, self.draft.as_deref())? {
            return Err("Muse checkpoint changed while asleep".into());
        }
        self.upload(
            loader::Layout::open(&self.target, &self.revision, self.draft.as_deref())?,
            true,
        )
    }
    fn run(
        &mut self,
        input: &Input,
        batch: usize,
        width: usize,
        mode: i32,
        head: bool,
        read: bool,
    ) -> Result<(Output, Vec<f32>)> {
        if self.state != State::Ready {
            return Err("Muse engine unavailable".into());
        }
        // SAFETY: Output consists solely of plain numeric arrays.
        let mut out: Output = unsafe { std::mem::zeroed() };
        let rows = if mode >= 2 { batch * width } else { batch };
        let mut logits = if read { vec![0.; rows * VOCAB] } else { vec![] };
        // SAFETY: input/output are fixed-size ABI records. Native bounds checks
        // precede all copies. No request memory is retained across replays.
        if let Err(err) = check(unsafe {
            bs_muse_run(
                self.raw,
                input,
                batch as i32,
                width as i32,
                mode,
                if head { &mut out } else { null_mut() },
                if read {
                    logits.as_mut_ptr()
                } else {
                    null_mut()
                },
            )
        }) {
            self.state = State::Faulted;
            return Err(err.into());
        }
        Ok((out, logits))
    }
}
