//! Header-based capacity upper bounds, with no CUDA initialization. KV is
//! sharded by heads, replicating MQA when there are fewer heads than ranks.
use crate::{EngineKind, ResolvedConfig, Result};
use ptx_ffi::{inkling2::loader, muse_glimmer};
use ptx_kv::KvLayout;
use ptx_weights::{DetectedModelProfile, ModelFamily};
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Serialize)]
struct KvPlan {
    global_heads: usize,
    sliding_heads: usize,
    sliding_bytes_per_gpu: usize,
    draft_bytes_per_gpu: usize,
    k_bytes_per_token: usize,
    v_bytes_per_token: usize,
    bytes_per_token: usize,
    k_bytes_per_block: usize,
    v_bytes_per_block: usize,
    per_gpu: Option<KvLayout>,
    #[serde(skip_serializing_if = "Option::is_none")]
    configured_per_gpu: Option<CacheBytes>,
    max_blocks: usize,
    max_context_slots: usize,
    max_single_context: usize,
    full_length_sequences: usize,
    host_l2_max_blocks: usize,
}

#[derive(Serialize)]
struct CacheBytes {
    tokens_per_sequence: usize,
    k_bytes: usize,
    v_bytes: usize,
    bytes: usize,
}

#[derive(Serialize)]
pub(crate) struct Capacity {
    kv: KvPlan,
    vram: Vram,
    weights: Weights,
    sleep: Sleep,
}

#[derive(Serialize)]
struct Weights {
    checkpoint_bytes: usize,
    ple_host_bytes: usize,
    cpu_offload_bytes: usize,
    per_gpu_bytes: usize,
    native_inkling_arena: bool,
    native_muse_arena: bool,
}
#[derive(Serialize)]
struct Vram {
    gpus: usize,
    gib_per_gpu: usize,
    budget_per_gpu_bytes: usize,
    available_for_global_kv_per_gpu_bytes: usize,
    shortfall_per_gpu_bytes: usize,
    configured_per_gpu_bytes: usize,
}
#[derive(Serialize)]
struct Sleep {
    ram_bytes: usize,
    max_ram_bytes: usize,
    ram_feasible: bool,
    max_vram_mib_per_gpu: usize,
}
impl Capacity {
    pub(crate) fn max_blocks(&self) -> usize {
        self.kv.max_blocks
    }
    pub(crate) fn full_length_sequences(&self) -> usize {
        self.kv.full_length_sequences
    }
}

pub(crate) fn capacity(c: &ResolvedConfig, m: &DetectedModelProfile) -> Result<Capacity> {
    c.validate(Some(m))?;
    let tp = c.tp_size;
    let budget = ((16u64 << 30) as f64 * c.gpu_memory_utilization) as usize;
    // Offload from the first physical layer. PLE lookup tables are host
    // mappings even when retained. Dropping their pages matters for sleep.
    let offload: usize = m
        .layer_bytes
        .range(..c.cpu_offload_layers)
        .map(|(_, n)| n)
        .sum();
    let gpu_weights = m.tensor_bytes - m.ple_bytes - offload;
    let hot = (c.hot_expert_cache_mb as usize) << 20;
    let native = c.engine == EngineKind::Inkling2
        && m.family == ModelFamily::Inkling2
        && tp == 2
        && offload == 0
        && m.num_hidden_layers == 24
        && m.hidden_size == 2304
        && m.dominant_precision == ptx_weights::WeightPrecision::Nvfp4
        && m.tensor_bytes > 0;
    let muse = c.engine == EngineKind::MuseGlimmer
        && m.family == ModelFamily::MuseGlimmer
        && tp == 2
        && offload == 0
        && m.num_hidden_layers == 52
        && m.hidden_size == 6656
        && matches!(m.tensor_bytes, 19_667_683_780 | 17_401_086_400);
    let draft = muse && m.features.muse_qat && c.spec_method == crate::SpecMode::Dflash2;
    // Native payloads include replicated tensors and, for Inkling, the draft.
    let rank_weights = if native {
        loader::WEIGHT_BYTES
    } else if muse && m.features.muse_qat {
        muse_glimmer::loader::QAT_WEIGHT_BYTES
            + if draft {
                muse_glimmer::loader::DRAFT_WEIGHT_BYTES
            } else {
                0
            }
    } else if muse {
        muse_glimmer::loader::WEIGHT_BYTES
    } else {
        gpu_weights.div_ceil(tp)
    };
    let sleep_weights = if native || muse {
        2 * rank_weights
    } else {
        gpu_weights
    };
    let sleep_bytes = sleep_weights
        .checked_add(offload)
        .and_then(|n| n.checked_add(if c.ple_mmap_drop { 0 } else { m.ple_bytes }))
        .ok_or("sleep byte overflow")?;
    let sleep_limit = (c.max_sleep_ram_gb as usize) << 30;
    let block = c.kv.block_tokens;
    let seqs = c.max_num_seqs as usize;
    let heads_on_rank = |counts: &BTreeMap<usize, usize>| -> Result<usize> {
        counts.iter().try_fold(0usize, |sum, (heads, visits)| {
            heads
                .div_ceil(tp)
                .checked_mul(*visits)
                .and_then(|n| sum.checked_add(n))
                .ok_or("KV head overflow".into())
        })
    };
    let local = if m.sliding_kv_heads > 0 {
        Some(
            c.kv.sliding()
                .layout(heads_on_rank(&m.sliding_head_counts)?, m.head_dim)?,
        )
    } else {
        None
    };
    // A window may straddle two partial pages. Reserve this independently
    // from full-history slots so repeated local visits do not grow with context.
    let context = if muse {
        c.muse_context()
    } else {
        c.max_model_len
    };
    // Rank::allocate rounds up the global cache and keeps a whole chunk
    // beyond the sliding window so prefill cannot overwrite a live key.
    let (global_blocks, local_blocks) = if muse {
        let cap = context.next_multiple_of(128);
        (
            cap / block,
            cap.min(
                m.sliding_window
                    .saturating_add(if m.features.muse_qat { 256 } else { 128 }),
            ) / block,
        )
    } else {
        let global = context.div_ceil(block);
        let sliding = m
            .sliding_window
            .saturating_sub(1)
            .div_ceil(block)
            .saturating_add(1);
        (global, sliding.min(global))
    };
    let local_bytes = local
        .map_or(0, |l| l.bytes_per_block())
        .checked_mul(local_blocks)
        .and_then(|n| n.checked_mul(seqs))
        .ok_or("window size overflow")?;
    let draft_bytes_per_gpu = if draft {
        seqs * (2048 + 16) * 5 * 2 * 4 * 128 * 2
    } else {
        0
    };
    let fixed = rank_weights
        .checked_add(hot.div_ceil(tp) + draft_bytes_per_gpu)
        .and_then(|n| n.checked_add(local_bytes))
        .ok_or("VRAM size overflow")?;
    let available = budget.saturating_sub(fixed);
    let (logical, rank) = if m.global_kv_heads > 0 {
        (
            Some(c.kv.layout(m.global_kv_heads, m.head_dim)?),
            Some(c.kv.layout(heads_on_rank(&m.global_head_counts)?, m.head_dim)?),
        )
    } else {
        (None, None)
    };
    let configured_per_gpu = if muse {
        let global = rank.ok_or("missing Muse global KV layout")?;
        let sliding = local.ok_or("missing Muse sliding KV layout")?;
        let side = |global_stride: usize, local_stride: usize| -> Result<usize> {
            global_stride
                .checked_mul(global_blocks)
                .and_then(|g| g.checked_add(local_stride.checked_mul(local_blocks)?))
                .and_then(|n| n.checked_mul(seqs))
                .ok_or("Muse cache size overflow".into())
        };
        let k_bytes = side(global.k_bytes_per_block, sliding.k_bytes_per_block)?;
        let v_bytes = side(global.v_bytes_per_block, sliding.v_bytes_per_block)?;
        Some(CacheBytes {
            tokens_per_sequence: context,
            k_bytes,
            v_bytes,
            bytes: k_bytes
                .checked_add(v_bytes)
                .ok_or("Muse cache size overflow")?,
        })
    } else {
        None
    };
    let required = configured_per_gpu.as_ref().map_or(fixed, |cache| {
        fixed.saturating_add(cache.bytes - local_bytes)
    });
    let capacity = if m.tensor_bytes == 0 || fixed > budget {
        0
    } else {
        rank.map_or_else(
            || c.max_model_len.div_ceil(block) * seqs,
            |l| l.max_blocks_for_vram_bytes(available),
        )
    };
    let blocks = capacity.min(c.kv_blocks.map_or(usize::MAX, |n| n as usize));
    let slots = blocks.checked_mul(block).ok_or("context size overflow")?;
    let l2_budget = if c.enable_prefix_caching {
        (c.host_l2_kv_gb as usize) << 30
    } else {
        0
    };
    let host_l2_max_blocks = rank.map_or(0, |l| l.max_blocks_for_vram_bytes(l2_budget / tp));
    Ok(Capacity {
        weights: Weights {
            checkpoint_bytes: m.tensor_bytes,
            ple_host_bytes: m.ple_bytes,
            cpu_offload_bytes: offload,
            per_gpu_bytes: rank_weights,
            native_inkling_arena: native,
            native_muse_arena: muse,
        },
        kv: KvPlan {
            global_heads: m.global_kv_heads,
            sliding_heads: m.sliding_kv_heads,
            sliding_bytes_per_gpu: local_bytes,
            draft_bytes_per_gpu,
            k_bytes_per_token: logical.map_or(0, |l| l.k_bytes_per_token),
            v_bytes_per_token: logical.map_or(0, |l| l.v_bytes_per_token),
            bytes_per_token: logical.map_or(0, |l| l.bytes_per_token()),
            k_bytes_per_block: logical.map_or(0, |l| l.k_bytes_per_block),
            v_bytes_per_block: logical.map_or(0, |l| l.v_bytes_per_block),
            per_gpu: rank,
            configured_per_gpu,
            max_blocks: blocks,
            max_context_slots: slots,
            max_single_context: slots.min(context),
            full_length_sequences: (blocks / global_blocks).min(seqs),
            host_l2_max_blocks,
        },
        vram: Vram {
            gpus: 2,
            gib_per_gpu: 16,
            budget_per_gpu_bytes: budget,
            available_for_global_kv_per_gpu_bytes: available,
            configured_per_gpu_bytes: required,
            shortfall_per_gpu_bytes: required.saturating_sub(budget),
        },
        sleep: Sleep {
            ram_bytes: sleep_bytes,
            max_ram_bytes: sleep_limit,
            ram_feasible: m.tensor_bytes != 0 && sleep_bytes <= sleep_limit,
            max_vram_mib_per_gpu: 1024,
        },
    })
}

pub fn plan(c: &ResolvedConfig, m: &DetectedModelProfile) -> Result<Value> {
    #[derive(Serialize)]
    struct Report<'a> {
        #[serde(flatten)]
        model: &'a DetectedModelProfile,
        config: &'a ResolvedConfig,
        #[serde(flatten)]
        capacity: Capacity,
        assumptions: &'static str,
    }
    Ok(serde_json::to_value(Report {
        model: m,
        config: c,
        capacity: capacity(c, m)?,
        assumptions: concat!(
            "Upper bound using stored weights or native TP payloads. ",
            "No requantization is assumed. Excludes runtime workspaces, non-native drafts, ",
            "recurrent state and process overhead. Sleep budgets the weights conservatively, dropping KV and host L2. ",
            "Runtime telemetry remains mandatory."
        ),
    })?)
}
