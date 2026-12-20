//! Serve and plan use the same sparse options. Only explicit options shadow
//! earlier sources. A shared cache dtype expands within its own source first.
use crate::Result;
use ptx_ffi::inkling2::{Config, loader};
use ptx_kv::{BLOCK_TOKENS, KvCompressionConfig, KvDtype};
use ptx_weights::{DetectedModelProfile, ModelFamily, WeightPrecision, auto_detect_model};
use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};
use std::{
    net::{IpAddr, SocketAddr},
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EngineKind {
    #[default]
    Auto,
    Mock,
    Inkling2,
    Qwen4,
    #[value(name = "muse_glimmer", alias = "muse-glimmer")]
    #[serde(rename = "muse_glimmer", alias = "muse-glimmer")]
    MuseGlimmer,
    #[value(name = "nemochonk", alias = "nemo-chonk")]
    #[serde(alias = "nemo-chonk")]
    NemoChonk,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpecMode {
    Off,
    Dflash2,
    Mtp,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WeightDtype {
    #[default]
    Auto,
    Bf16,
    Fp16,
    Fp8,
    Mxfp8,
    Nvfp4,
    Mxfp4,
    Int8,
    Int4,
}

impl From<WeightPrecision> for WeightDtype {
    fn from(precision: WeightPrecision) -> Self {
        use WeightPrecision::*;
        match precision {
            Bf16 => Self::Bf16,
            Fp16 => Self::Fp16,
            Fp8E4M3 | Fp8E5M2 => Self::Fp8,
            Mxfp8 => Self::Mxfp8,
            Nvfp4 => Self::Nvfp4,
            Mxfp4 => Self::Mxfp4,
            Int8W8A8 | Int8W8A16 | Int8Q8_0 => Self::Int8,
            Int4Awq | Int4Gptq | Int4Q4_0 | Int4Q4KM | Int4Q4KXL => Self::Int4,
            Mixed => Self::Auto,
        }
    }
}

#[derive(Args, Debug)]
pub(crate) struct Serve {
    /// TOML or JSON settings. CLI arguments take priority.
    #[arg(long)]
    config: Option<PathBuf>,
    #[command(flatten)]
    overrides: EngineConfig,
    #[arg(long,alias="addr",conflicts_with_all=["host","port"])]
    bind: Option<SocketAddr>,
    #[arg(long, conflicts_with = "enable_prefix_caching")]
    no_enable_prefix_caching: bool,
    #[arg(long, conflicts_with = "enable_cudagraph")]
    no_enable_cudagraph: bool,
}

/// Sparse file/command-line input. Absence is distinct from false, zero or auto.
#[derive(Args, Default, Debug, Deserialize, Serialize, Clone)]
#[serde(default, deny_unknown_fields)]
pub struct EngineConfig {
    /// Default auto. Without a path, start idle for compatibility.
    #[arg(long)]
    pub engine: Option<EngineKind>,
    #[arg(long)]
    pub model_path: Option<PathBuf>,
    #[arg(long)]
    pub draft_path: Option<PathBuf>,
    #[arg(long)]
    pub served_model_name: Option<String>,
    #[arg(long)]
    pub host: Option<IpAddr>,
    #[arg(long)]
    pub port: Option<u16>,
    #[arg(long)]
    pub tp_size: Option<usize>,
    /// Fraction of each 16 GiB device available to weights and KV (default 0.90).
    #[arg(long)]
    pub gpu_memory_utilization: Option<f64>,
    #[arg(long,value_parser=clap::value_parser!(u32).range(1..=1048576))]
    pub max_model_len: Option<u32>,
    /// Maximum simultaneous sequences (default 1).
    #[arg(long)]
    pub max_num_seqs: Option<u32>,
    /// Maximum tokens in a prefill batch.
    #[arg(long)]
    pub max_num_batched_tokens: Option<u32>,
    /// Tokens per block, a power of two (default 16).
    #[arg(long)]
    pub kv_block_size: Option<usize>,
    #[arg(long,value_parser=clap::value_parser!(u32).range(1..=65536))]
    pub kv_blocks: Option<u32>,
    /// Shared default for K and V (bf16, fp16, fp8_e4m3, fp8_e5m2, int8, int4, nvfp4).
    #[arg(long)]
    pub kv_cache_dtype: Option<KvDtype>,
    #[arg(long)]
    pub k_cache_dtype: Option<KvDtype>,
    #[arg(long)]
    pub v_cache_dtype: Option<KvDtype>,
    #[arg(long)]
    pub swa_k_cache_dtype: Option<KvDtype>,
    #[arg(long)]
    pub swa_v_cache_dtype: Option<KvDtype>,
    /// Lanes per key group, a power of two dividing the head width.
    #[arg(long)]
    pub k_cache_group_size: Option<usize>,
    /// Lanes per value group, a power of two dividing the head width.
    #[arg(long)]
    pub v_cache_group_size: Option<usize>,
    #[arg(long, visible_alias = "host-l2-gb")]
    #[serde(alias = "host_l2_gb")]
    pub host_l2_kv_gb: Option<u32>,
    #[arg(long,num_args=0..=1,default_missing_value="true",require_equals=true)]
    pub enable_prefix_caching: Option<bool>,
    /// Move the first N physical layers to host memory for planning.
    #[arg(long)]
    pub cpu_offload_layers: Option<usize>,
    #[arg(long)]
    pub hot_expert_cache_mb: Option<u32>,
    #[arg(long,num_args=0..=1,default_missing_value="true",require_equals=true)]
    pub ple_mmap_drop: Option<bool>,
    #[arg(long,num_args=0..=1,default_missing_value="true",require_equals=true)]
    pub enable_cudagraph: Option<bool>,
    /// Speculation method (off, dflash2 or mtp).
    #[arg(long,visible_alias="spec-mode",value_parser=parse_method)]
    #[serde(alias = "spec_mode")]
    pub spec_method: Option<SpecMode>,
    #[arg(long)]
    pub num_speculative_tokens: Option<u32>,
    #[arg(long)]
    pub draft_kv_cache_dtype: Option<KvDtype>,
    #[arg(long)]
    pub draft_quantization: Option<WeightDtype>,
    /// Requested runtime precision. Capacity uses the actual stored payloads.
    #[arg(long)]
    pub weight_dtype: Option<WeightDtype>,
    #[arg(long,num_args=0..=1,default_missing_value="true",require_equals=true)]
    pub enable_sleep_mode: Option<bool>,
    /// Maximum whole-CT sleep usage in GiB (1 to 28).
    #[arg(long)]
    pub max_sleep_ram_gb: Option<u32>,
}

fn parse_method(s: &str) -> std::result::Result<SpecMode, String> {
    SpecMode::from_str(s, false).map_err(|e| format!("--spec-method / --spec-mode: {e}"))
}

impl Serve {
    pub(crate) fn merged(self) -> Result<EngineConfig> {
        let mut file = match self.config {
            Some(path) => EngineConfig::from_file(&path)?,
            None => EngineConfig::default(),
        };
        let mut cli = self.overrides;
        if let Some(addr) = self.bind {
            cli.host = Some(addr.ip());
            cli.port = Some(addr.port())
        }
        if self.no_enable_cudagraph {
            cli.enable_cudagraph = Some(false)
        }
        if self.no_enable_prefix_caching {
            cli.enable_prefix_caching = Some(false)
        }
        file.overlay(cli);
        Ok(file)
    }

    pub(crate) fn resolve(
        self,
        planning: bool,
    ) -> Result<(ResolvedConfig, Option<DetectedModelProfile>)> {
        let options = self.merged()?;
        let engine = options.engine.unwrap_or_default();
        let profile = match options.model_path.as_deref() {
            Some(path) if planning || engine != EngineKind::Mock => Some(auto_detect_model(path)?),
            None if matches!(engine, EngineKind::Qwen4 | EngineKind::NemoChonk) && !planning => {
                return Err(format!("unsupported engine {engine:?} without --model-path").into());
            }
            None if planning || !matches!(engine, EngineKind::Auto | EngineKind::Mock) => {
                return Err("--model-path is required".into());
            }
            _ => None,
        };
        Ok((options.resolve(profile.as_ref())?, profile))
    }
}

impl EngineConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        let data = std::fs::read_to_string(path)?;
        match path.extension().and_then(|s| s.to_str()) {
            Some("toml") => Ok(toml::from_str(&data)?),
            Some("json") => Ok(serde_json::from_str(&data)?),
            _ => Err("expected a .toml or .json config".into()),
        }
    }

    pub fn overlay(&mut self, next: Self) {
        // Let resolve() choose the new method's default when the inherited
        // count belongs to a different method or would disable speculation.
        if let Some(method) = next.spec_method
            && next.num_speculative_tokens.is_none()
            && (method == SpecMode::Off
                || self.num_speculative_tokens == Some(0)
                || self.spec_method.is_some_and(|previous| previous != method))
        {
            self.num_speculative_tokens = None;
        }
        self.k_cache_dtype = next
            .k_cache_dtype
            .or(next.kv_cache_dtype)
            .or(self.k_cache_dtype);
        self.v_cache_dtype = next
            .v_cache_dtype
            .or(next.kv_cache_dtype)
            .or(self.v_cache_dtype);
        macro_rules! merge {
            ($($key:ident),*) => {
                $(if next.$key.is_some() { self.$key = next.$key; })*
            }
        }
        merge!(
            engine,
            model_path,
            draft_path,
            served_model_name,
            host,
            port,
            tp_size,
            gpu_memory_utilization,
            max_model_len,
            max_num_seqs,
            max_num_batched_tokens,
            kv_block_size,
            kv_blocks,
            kv_cache_dtype,
            swa_k_cache_dtype,
            swa_v_cache_dtype,
            k_cache_group_size,
            v_cache_group_size,
            host_l2_kv_gb,
            enable_prefix_caching,
            cpu_offload_layers,
            hot_expert_cache_mb,
            ple_mmap_drop,
            enable_cudagraph,
            spec_method,
            num_speculative_tokens,
            draft_kv_cache_dtype,
            draft_quantization,
            weight_dtype,
            enable_sleep_mode,
            max_sleep_ram_gb
        );
    }

    pub fn resolve(self, model: Option<&DetectedModelProfile>) -> Result<ResolvedConfig> {
        let detected = match model.map(|m| m.family) {
            Some(ModelFamily::Inkling2) => EngineKind::Inkling2,
            Some(ModelFamily::Qwen4) => EngineKind::Qwen4,
            Some(ModelFamily::MuseGlimmer) => EngineKind::MuseGlimmer,
            Some(ModelFamily::NemoChonk) => EngineKind::NemoChonk,
            Some(_) => EngineKind::Auto,
            None => EngineKind::Mock,
        };
        let engine = match self.engine.unwrap_or_default() {
            EngineKind::Auto => detected,
            requested
                if model.is_some() && requested != EngineKind::Mock && requested != detected =>
            {
                return Err(format!(
                    "requested {requested:?} disagrees with detected model family"
                )
                .into());
            }
            explicit => explicit,
        };
        let inkling = engine == EngineKind::Inkling2;
        let qwen = engine == EngineKind::Qwen4;
        let muse = engine == EngineKind::MuseGlimmer;
        let qat = muse && model.is_some_and(|p| p.features.muse_qat);
        if !muse && (self.swa_k_cache_dtype.is_some() || self.swa_v_cache_dtype.is_some()) {
            return Err("SWA overrides require Muse-Glimmer".into());
        }
        let spec_method =
            self.spec_method
                .unwrap_or(if inkling || qwen || (qat && self.draft_path.is_some()) {
                    SpecMode::Dflash2
                } else {
                    SpecMode::Off
                });
        let num_speculative_tokens = self.num_speculative_tokens.unwrap_or(match spec_method {
            SpecMode::Off => 0,
            SpecMode::Dflash2 if qwen => 7,
            SpecMode::Dflash2 if qat => 15,
            SpecMode::Dflash2 => 8,
            SpecMode::Mtp => 1,
        });
        let max_model_len = self.max_model_len.map(|n| n as usize).unwrap_or_else(|| {
            if qwen {
                return 131072 / self.max_num_seqs.unwrap_or(1).max(1) as usize;
            }
            if muse {
                let nv = self.k_cache_dtype.or(self.kv_cache_dtype) == Some(KvDtype::Nvfp4)
                    && self.v_cache_dtype.or(self.kv_cache_dtype) == Some(KvDtype::Nvfp4);
                return (if qat && nv {
                    1_048_576
                } else {
                    ptx_text::muse_glimmer::MAX_LENGTH
                }) / self.max_num_seqs.unwrap_or(1).max(1) as usize;
            }
            model
                .and_then(|p| p.max_position_embeddings)
                .unwrap_or(500000)
                .min(500000)
        });
        let shared = self.kv_cache_dtype.unwrap_or(if inkling || qwen {
            KvDtype::Fp8E4M3
        } else {
            KvDtype::default()
        });
        let default_group = model.map_or(64, |m| 1usize << m.head_dim.trailing_zeros().min(6));
        let default_v_group = if muse {
            ptx_ffi::muse_glimmer::DEFAULT_KV
                .v_group_size
                .min(default_group)
        } else {
            default_group
        };
        let kv = KvCompressionConfig {
            swa_k_dtype: self.swa_k_cache_dtype,
            swa_v_dtype: self.swa_v_cache_dtype,
            k_dtype: self.k_cache_dtype.unwrap_or(shared),
            v_dtype: self.v_cache_dtype.unwrap_or(shared),
            k_group_size: self.k_cache_group_size.unwrap_or(default_group),
            v_group_size: self.v_cache_group_size.unwrap_or(default_v_group),
            block_tokens: self.kv_block_size.unwrap_or(BLOCK_TOKENS),
        };
        if (kv.k_dtype == KvDtype::Nvfp4 && self.k_cache_group_size.is_some_and(|n| n != 16))
            || (kv.v_dtype == KvDtype::Nvfp4 && self.v_cache_group_size.is_some_and(|n| n != 16))
        {
            return Err("NVFP4 KV uses groups of 16".into());
        }
        let kv = kv.effective();
        kv.validate(model.map_or(128, |m| m.head_dim))?;
        let config = ResolvedConfig {
            engine,
            model_path: self.model_path,
            draft_path: self
                .draft_path
                .or_else(|| inkling.then(|| loader::DRAFT.into()))
                .or_else(|| qwen.then(|| ptx_ffi::qwen4::loader::DRAFT.into())),
            served_model_name: self.served_model_name,
            host: self.host.unwrap_or([127, 0, 0, 1].into()),
            port: self.port.unwrap_or(8000),
            tp_size: self.tp_size.unwrap_or(2),
            gpu_memory_utilization: self.gpu_memory_utilization.unwrap_or(0.90),
            max_model_len,
            max_num_seqs: self.max_num_seqs.unwrap_or(1),
            max_num_batched_tokens: self.max_num_batched_tokens.unwrap_or(max_model_len as u32),
            kv,
            kv_blocks: self.kv_blocks,
            host_l2_kv_gb: self.host_l2_kv_gb.unwrap_or(12),
            enable_prefix_caching: self.enable_prefix_caching.unwrap_or(!qwen && !muse),
            cpu_offload_layers: self.cpu_offload_layers.unwrap_or(0),
            hot_expert_cache_mb: self.hot_expert_cache_mb.unwrap_or(0),
            ple_mmap_drop: self
                .ple_mmap_drop
                .unwrap_or_else(|| model.is_some_and(|p| p.features.ple)),
            enable_cudagraph: self.enable_cudagraph.unwrap_or(true),
            spec_method,
            num_speculative_tokens,
            draft_kv_cache_dtype: self.draft_kv_cache_dtype.unwrap_or_default(),
            draft_quantization: self.draft_quantization.unwrap_or_default(),
            weight_dtype: match self.weight_dtype.unwrap_or_default() {
                WeightDtype::Auto => {
                    model.map_or(WeightDtype::Auto, |m| m.dominant_precision.into())
                }
                explicit => explicit,
            },
            enable_sleep_mode: self.enable_sleep_mode.unwrap_or(true),
            max_sleep_ram_gb: self.max_sleep_ram_gb.unwrap_or(28),
        };
        config.validate(model)?;
        Ok(config)
    }
}

#[derive(Debug, Serialize)]
pub struct ResolvedConfig {
    pub engine: EngineKind,
    pub model_path: Option<PathBuf>,
    pub draft_path: Option<PathBuf>,
    pub served_model_name: Option<String>,
    pub host: IpAddr,
    pub port: u16,
    pub tp_size: usize,
    pub gpu_memory_utilization: f64,
    pub max_model_len: usize,
    pub max_num_seqs: u32,
    pub max_num_batched_tokens: u32,
    pub kv: KvCompressionConfig,
    pub kv_blocks: Option<u32>,
    pub host_l2_kv_gb: u32,
    pub enable_prefix_caching: bool,
    pub cpu_offload_layers: usize,
    pub hot_expert_cache_mb: u32,
    pub ple_mmap_drop: bool,
    pub enable_cudagraph: bool,
    pub spec_method: SpecMode,
    pub num_speculative_tokens: u32,
    pub draft_kv_cache_dtype: KvDtype,
    pub draft_quantization: WeightDtype,
    pub weight_dtype: WeightDtype,
    pub enable_sleep_mode: bool,
    pub max_sleep_ram_gb: u32,
}

impl ResolvedConfig {
    pub(crate) fn validate(&self, model: Option<&DetectedModelProfile>) -> Result<()> {
        if !(1..=2).contains(&self.tp_size) {
            return Err("--tp-size must be 1 or 2 on CT211".into());
        }
        if !(self.gpu_memory_utilization > 0. && self.gpu_memory_utilization <= 1.) {
            return Err("--gpu-memory-utilization must be in (0,1]".into());
        }
        let qat =
            self.engine == EngineKind::MuseGlimmer && model.is_none_or(|m| m.features.muse_qat);
        if !(1..=if qat { 1048576 } else { 500000 }).contains(&self.max_model_len) {
            return Err("invalid --max-model-len for this model".into());
        }
        if self
            .kv_blocks
            .is_some_and(|n| !(1..=if qat { 65536 } else { 31250 }).contains(&n))
            || self.max_num_seqs == 0
            || self.max_num_batched_tokens == 0
            || !self.kv.block_tokens.is_power_of_two()
        {
            return Err("invalid context, batch, sequence or block limit".into());
        }
        if !(1..=28).contains(&self.max_sleep_ram_gb) {
            return Err("--max-sleep-ram-gb must be in 1..=28".into());
        }
        if (self.spec_method == SpecMode::Off) != (self.num_speculative_tokens == 0) {
            return Err("speculative tokens must be zero exactly when speculation is off".into());
        }
        if self.engine == EngineKind::MuseGlimmer {
            if !qat && self.max_model_len > ptx_text::muse_glimmer::MAX_LENGTH
                || self.max_num_seqs > 8
                || self.kv.block_tokens > 128
                || self.muse_context() == 0
            {
                return Err("Muse-Glimmer requires the checkpoint context limit, at most 8 sequences and 128 tokens per block, with room for one 128-token slab per sequence".into());
            }
            if self.spec_method == SpecMode::Dflash2 && qat {
                if self.num_speculative_tokens != 15
                    || self.draft_kv_cache_dtype != KvDtype::Bf16
                    || !matches!(
                        self.draft_quantization,
                        WeightDtype::Auto | WeightDtype::Nvfp4
                    )
                {
                    return Err(
                        "Muse DFlash2 requires 15 proposals, W4A16_NVFP4 and BF16 draft KV".into(),
                    );
                }
                let path = self
                    .draft_path
                    .as_deref()
                    .ok_or("Muse DFlash2 requires --draft-path")?;
                ptx_weights::validate_muse_assistant(path)?;
            } else if self.spec_method != SpecMode::Off || (!qat && self.draft_path.is_some()) {
                return Err("Muse-Glimmer 1.0 requires --spec-method off and no draft".into());
            }
        }
        if let Some(p) = model {
            if self.cpu_offload_layers > p.num_hidden_layers {
                return Err("CPU offload exceeds physical layers".into());
            }
            if self.spec_method == SpecMode::Mtp && !p.features.mtp {
                return Err("checkpoint has no MTP head".into());
            }
            if self.spec_method == SpecMode::Dflash2 && !p.features.dflash2 {
                return Err("checkpoint does not support DFlash2".into());
            }
        }
        Ok(())
    }

    /// Muse allocates equal per-sequence capacity rounded up to a full
    /// prefill chunk. Never round a user-supplied KV block budget up.
    pub(crate) fn muse_context(&self) -> usize {
        self.kv_blocks.map_or(self.max_model_len, |blocks| {
            let slots = blocks as usize * self.kv.block_tokens / self.max_num_seqs as usize;
            self.max_model_len.min(slots / 128 * 128)
        })
    }

    pub(crate) fn config(&self) -> Config {
        Config {
            max_model_len: self.max_model_len,
            kv_blocks: self
                .kv_blocks
                .map_or_else(|| self.max_model_len.div_ceil(BLOCK_TOKENS), |n| n as usize),
            max_batch: self.max_num_seqs as usize,
            kv: self.kv,
            host_l2_bytes: if self.enable_prefix_caching {
                (self.host_l2_kv_gb as usize) << 30
            } else {
                0
            },
        }
    }
}
