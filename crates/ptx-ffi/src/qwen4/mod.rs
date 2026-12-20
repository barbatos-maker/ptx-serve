//! Qwen4-35B-A3B, TP=2. One owner serializes inference and VMM transitions.
//! Host PLE lookups never outlive a step. No file address is graph-captured.
pub mod loader;
mod session;
pub use crate::inkling2::{DEFAULT_KV, Memory, Result, Sampling, logsumexp};
use crate::{bs_candidate_t, bs_kv_config_t, check};
use ptx_kv::KvCompressionConfig;
use ptx_text::{
    ple::{DIM, History, Ple},
    qwen4::{DFLASH2_MASK, END_OF_TEXT, VOCAB_SIZE},
};
pub use session::{Generation, Qwen4Session};
use std::{
    ffi::c_void,
    path::{Path, PathBuf},
    ptr::null_mut,
};

pub const VOCAB: usize = VOCAB_SIZE as usize;
const PREFILL: i32 = 1;
const CONTEXT: i32 = 2;
const PROPOSE: i32 = 4;
const NO_HEAD: i32 = 8;

#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub max_model_len: usize,
    pub max_batch: usize,
    pub kv: KvCompressionConfig,
    pub graphs: bool,
    pub draft: bool,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            max_model_len: 4096,
            max_batch: 8,
            kv: DEFAULT_KV,
            graphs: true,
            draft: true,
        }
    }
}
#[repr(C)]
struct Native {
    _private: [u8; 0],
}
#[repr(C)]
struct Input {
    seq: [i32; 8],
    pos: [i32; 8],
    ids: [u32; 64],
}
impl Default for Input {
    fn default() -> Self {
        Self {
            seq: [0; 8],
            pos: [0; 8],
            ids: [DFLASH2_MASK; 64],
        }
    }
}
#[repr(C)]
struct Output {
    best: [bs_candidate_t; 64],
    proposals: [u32; 56],
}
unsafe extern "C" {
    fn bs_qwen4_create(
        bytes: usize,
        cap: i32,
        batch: i32,
        draft: i32,
        graphs: i32,
        kv: *const bs_kv_config_t,
        out: *mut *mut Native,
    ) -> i32;
    fn bs_qwen4_upload(
        engine: *mut Native,
        pieces: *const loader::Tensor,
        count: usize,
        wake: i32,
        reader: *mut c_void,
    ) -> i32;
    fn bs_qwen4_capture(engine: *mut Native, batch: i32) -> i32;
    fn bs_qwen4_run(
        engine: *mut Native,
        input: *const Input,
        lookup: unsafe extern "C" fn(*mut c_void, *mut u16) -> i32,
        context: *mut c_void,
        batch: i32,
        width: i32,
        flags: i32,
        out: *mut Output,
        logits: *mut f32,
    ) -> i32;
    fn bs_qwen4_sleep(engine: *mut Native) -> i32;
    fn bs_qwen4_destroy(engine: *mut Native);
}
#[derive(PartialEq)]
enum State {
    Ready,
    Sleeping,
    Faulted,
}

struct Lookup<'a> {
    ple: &'a Ple,
    histories: &'a [History],
    input: &'a Input,
    width: usize,
    error: Option<String>,
}
unsafe extern "C" fn gather(context: *mut c_void, dst: *mut u16) -> i32 {
    // SAFETY: native run invokes this callback synchronously with this
    // step's exclusive Lookup and an initialized, DMA-idle pinned buffer.
    let lookup = unsafe { &mut *context.cast::<Lookup<'_>>() };
    let width = lookup.width;
    let rows = unsafe {
        std::slice::from_raw_parts_mut(dst.cast::<[u16; DIM]>(), width * lookup.histories.len())
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
        for (j, mut history) in lookup.histories.iter().copied().enumerate() {
            let range = j * width..(j + 1) * width;
            if width == 1 {
                lookup
                    .ple
                    .lookup_bf16(lookup.input.ids[j], &mut history, &mut rows[j])?;
            } else {
                lookup.ple.lookup_batch_bf16(
                    &lookup.input.ids[range.clone()],
                    &mut history,
                    &mut rows[range],
                )?;
            }
        }
        Ok(())
    }));
    lookup.error = match result {
        Ok(Ok(())) => None,
        Ok(Err(e)) => Some(e.to_string()),
        Err(_) => Some("PLE lookup panicked".into()),
    };
    i32::from(lookup.error.is_some())
}

pub struct Engine {
    raw: *mut Native,
    config: Config,
    target: PathBuf,
    draft: Option<PathBuf>,
    revision: loader::Revision,
    bytes: usize,
    ple: Option<Ple>,
    state: State,
}
impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { bs_qwen4_destroy(self.raw) }
    }
}
impl Engine {
    pub fn new(config: Config) -> Result<Self> {
        Self::open(config, Path::new(loader::TARGET), Path::new(loader::DRAFT))
    }
    pub fn open(config: Config, target: &Path, draft: &Path) -> Result<Self> {
        if !(1..=8).contains(&config.max_batch)
            || !(1..=500000).contains(&config.max_model_len)
            || !config.kv.block_tokens.is_power_of_two()
            || config.kv.block_tokens > 128
        {
            return Err("invalid Qwen4 context, batch, or KV page size".into());
        }
        let kv = bs_kv_config_t::try_from(config.kv)?;
        let draft = config.draft.then_some(draft);
        let revision = loader::revision(target, draft)?;
        let layout = loader::Layout::open(target, draft, &revision)?;
        let cap = config.max_model_len.next_multiple_of(128);
        let mut raw = null_mut();
        // SAFETY: create copies the validated POD config and initializes both
        // ranks or tears them both down. Engine owns the successful handle.
        check(unsafe {
            bs_qwen4_create(
                layout.bytes,
                cap as i32,
                config.max_batch as i32,
                config.draft.into(),
                config.graphs.into(),
                &kv,
                &mut raw,
            )
        })?;
        let mut e = Self {
            raw,
            config,
            target: target.into(),
            draft: draft.map(PathBuf::from),
            revision,
            bytes: layout.bytes,
            ple: None,
            state: State::Faulted,
        };
        e.upload(layout, false)?;
        Ok(e)
    }
    fn upload(&mut self, layout: loader::Layout, wake: bool) -> Result<()> {
        if self.bytes != layout.bytes {
            return Err("Qwen4 layout changed".into());
        }
        // SAFETY: all mmaps and scale vectors live inside layout. Both rank
        // streams are joined before the call returns, including on failure.
        check(unsafe {
            bs_qwen4_upload(
                self.raw,
                layout.pieces.as_ptr(),
                layout.pieces.len(),
                wake.into(),
                layout.reader(),
            )
        })?;
        drop(layout);
        self.ple = Some(Ple::load(&self.target)?);
        if self.revision != loader::revision(&self.target, self.draft.as_deref())? {
            return Err("Qwen4 checkpoint replaced during upload".into());
        }
        if self.config.graphs {
            for b in [1, 4, 8] {
                if b <= self.config.max_batch {
                    check(unsafe { bs_qwen4_capture(self.raw, b as i32) })?;
                }
            }
        }
        self.state = State::Ready;
        Ok(())
    }
    pub fn sleep(&mut self, level: u32) -> Result<Memory> {
        if level != 1 || self.state != State::Ready {
            return Err("Qwen4 requires ready state and level 1".into());
        }
        self.state = State::Faulted;
        // Exclusive borrow and synchronous native steps drain both DMA paths.
        // Release mappings before VMM. No anonymous weight backup is needed.
        let mut ple = self.ple.take().ok_or("no PLE mapping")?;
        let pages = ple.drop_pages();
        drop(ple);
        check(unsafe { bs_qwen4_sleep(self.raw) })?;
        pages?;
        let mut mem = Memory::read()?;
        if mem.cgroup_bytes > 27 << 30 {
            loader::release_cache(&self.revision)?;
            mem = Memory::read()?;
        }
        for _ in 0..3 {
            if mem.vram_mib.iter().all(|&v| v <= 1024) && mem.cgroup_bytes <= 28 << 30 {
                self.state = State::Sleeping;
                return Ok(mem);
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
            mem = Memory::read()?;
        }
        Err(format!("Qwen4 sleep exceeds device or cgroup limit {mem:?}").into())
    }
    pub fn wake_up(&mut self) -> Result<()> {
        if self.state != State::Sleeping {
            return Err("Qwen4 is not sleeping".into());
        }
        self.state = State::Faulted;
        if self.revision != loader::revision(&self.target, self.draft.as_deref())? {
            return Err("Qwen4 checkpoint changed during sleep".into());
        }
        self.upload(
            loader::Layout::open(&self.target, self.draft.as_deref(), &self.revision)?,
            true,
        )
    }
    fn run(
        &mut self,
        input: &Input,
        histories: &[History],
        width: usize,
        flags: i32,
        read: bool,
    ) -> Result<(Output, Vec<f32>)> {
        let b = histories.len();
        if self.state != State::Ready
            || b == 0
            || b > self.config.max_batch
            || width == 0
            || width > 64 / b
        {
            return Err("invalid Qwen4 step".into());
        }
        let ple = self.ple.as_ref().ok_or("missing PLE")?;
        let mut lookup = Lookup {
            ple,
            histories,
            input,
            width,
            error: None,
        };
        let rows = if flags & PREFILL != 0 { 1 } else { b * width };
        let mut logits = if read { vec![0.; rows * VOCAB] } else { vec![] };
        let mut out = Output {
            best: [bs_candidate_t { score: 0., id: 0 }; 64],
            proposals: [0; 56],
        };
        // SAFETY: the synchronous ABI reads b*width input vectors and writes
        // exactly rows logits when requested. No references escape the step.
        if let Err(e) = check(unsafe {
            bs_qwen4_run(
                self.raw,
                input,
                gather,
                std::ptr::from_mut(&mut lookup).cast(),
                b as i32,
                width as i32,
                flags,
                &mut out,
                if read {
                    logits.as_mut_ptr()
                } else {
                    null_mut()
                },
            )
        }) {
            self.state = State::Faulted;
            if let Some(message) = lookup.error {
                return Err(message.into());
            }
            return Err(e.into());
        }
        if flags & (PROPOSE | NO_HEAD) == 0
            && out.best[..rows]
                .iter()
                .any(|c| !c.score.is_finite() || c.id as u32 >= VOCAB_SIZE)
        {
            return Err("invalid Qwen4 prediction".into());
        }
        Ok((out, logits))
    }
}
