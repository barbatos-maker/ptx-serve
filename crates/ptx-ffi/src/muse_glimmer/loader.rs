//! Checkpoint contract and sequential TP fan-out. The native loader consumes
//! the borrowed ranges in file order and retains no file-backed pointers.
use super::{Path, PathBuf, Result};
use ptx_weights::Checkpoint;
use std::{
    fs::File,
    os::{fd::AsRawFd, unix::fs::MetadataExt},
};

pub const TARGET: &str = "/hdd/model/Muse-Glimmer-NVFP4";
pub const WEIGHT_BYTES: usize = 9_835_234_244;
pub const TARGET15: &str = "/hdd/model/Muse-Glimmer-1.5-30B-NVFP4";
pub const ASSISTANT: &str = "/hdd/model/Muse-Glimmer-1.5-30B-NVFP4-assistant";
pub const QAT_WEIGHT_BYTES: usize = 7_836_550_392;
pub const DRAFT_WEIGHT_BYTES: usize = 1_040_603_792;
const INDEX: &str = "model.safetensors.index.json";
const BASE: &str = "model.language_model.";
const H: u64 = 6656;
const I: u64 = 19968;
const V: u64 = 202048;

#[derive(PartialEq)]
pub(super) struct Revision(Vec<(PathBuf, u64, u64, u64, i64, i64)>);
pub(super) fn revision(dir: &Path, draft: Option<&Path>) -> Result<Revision> {
    let mut items = Vec::new();
    for path in [dir.join(INDEX), dir.join("config.json")]
        .into_iter()
        .chain((1..=5).map(|i| dir.join(format!("model-{i:05}-of-00005.safetensors"))))
    {
        let m = path.metadata()?;
        items.push((path, m.dev(), m.ino(), m.len(), m.mtime(), m.mtime_nsec()));
    }
    let mut extra = vec![
        dir.join("hf_quant_config.json"),
        dir.join("qat_quantization_spec.json"),
    ];
    if let Some(d) = draft {
        extra.extend(
            [
                "config.json",
                "hf_quant_config.json",
                INDEX,
                "model.safetensors",
            ]
            .map(|k| d.join(k)),
        );
    }
    for p in extra {
        if p.try_exists()? {
            let m = p.metadata()?;
            items.push((p, m.dev(), m.ino(), m.len(), m.mtime(), m.mtime_nsec()));
        }
    }
    Ok(Revision(items))
}
fn advise(path: &Path, advice: i32) -> Result<()> {
    let file = File::open(path)?;
    // SAFETY: the descriptor is live for this syscall and offset zero covers the file.
    let rc = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, advice) };
    if rc != 0 {
        return Err(std::io::Error::from_raw_os_error(rc).into());
    }
    Ok(())
}
/// Drop clean model pages after a benchmark has unloaded both ranks.
/// This keeps a subsequent model's VMM backup inside the same cgroup.
pub fn release_pair_cache(target: &Path, draft: Option<&Path>) -> Result<()> {
    for (path, ..) in revision(target, draft)?.0 {
        if path.extension().is_some_and(|x| x == "safetensors") {
            advise(&path, libc::POSIX_FADV_DONTNEED)?;
        }
    }
    Ok(())
}
pub(super) fn release(revision: &Revision) -> Result<()> {
    for (p, ..) in &revision.0[2..] {
        if p.extension().is_some_and(|x| x == "safetensors") {
            advise(p, libc::POSIX_FADV_DONTNEED)?;
            // A cold shard is expensive on the backing store. Release
            // only as much as necessary to restore the sleep budget.
            if super::Memory::read()?.cgroup_bytes <= (28 << 30) - (64 << 20) {
                break;
            }
        }
    }
    Ok(())
}
#[repr(i32)]
#[derive(PartialEq, Clone, Copy)]
enum Split {
    Rep,
    Column,
    Row,
}

#[repr(C)]
pub(super) struct Tensor {
    src: *const u8,
    slot: i32,
    rows: i32,
    row_bytes: i32,
    split: Split,
}

pub(super) struct Layout {
    source: Checkpoint,
    draft: Option<Checkpoint>,
    pub qat: bool,
    pub pieces: Vec<Tensor>,
    ranges: Vec<(usize, usize, usize)>,
}
impl Layout {
    pub fn open(dir: &Path, rev: &Revision, draft: Option<&Path>) -> Result<Self> {
        let qat = ptx_weights::auto_detect_model(dir)?.features.muse_qat;
        let cfg: serde_json::Value = serde_json::from_reader(File::open(dir.join("config.json"))?)?;
        let tc = &cfg["text_config"];
        if cfg["architectures"][0] != "MuseGlimmerForConditionalGeneration"
            || cfg["quantization_config"]["quant_algo"] != "MIXED_PRECISION"
            || tc["num_hidden_layers"] != 52
            || tc["hidden_size"] != H
            || tc["intermediate_size"] != I
            || tc["vocab_size"] != V
            || tc["head_dim"] != 128
            || tc["num_attention_heads"] != 32
            || tc["num_key_value_heads"] != 2
            || tc["sliding_window"] != 2048
            || tc["rms_norm_eps"] != 1e-5
            || tc["post_norm_eps"] != 1e-8
            || tc["qk_scale_factor"] != 3.87
            || tc["final_logit_softcapping"].as_f64() != Some(20.)
            || (tc["output_multiplier"].as_f64().unwrap_or_default() - 0.19611613513818404).abs()
                > 1e-15
            || (0..52).any(|i: usize| {
                let full = i % 4 == 3;
                tc["layer_types"][i]
                    != if full {
                        "full_attention"
                    } else {
                        "sliding_attention"
                    }
                    || tc["layer_rope_theta"][i].as_f64() != Some(if full { 0. } else { 500000. })
            })
        {
            return Err("unsupported Muse-Glimmer configuration".into());
        }
        let source = Checkpoint::open(dir.join(INDEX))?;
        let (count, bytes) = if qat {
            (2778, 17_401_086_400)
        } else {
            (1618, 19_667_683_780)
        };
        if source.tensors().len() != count
            || source.shards().len() != 5
            || source.tensors().values().map(|t| t.bytes).sum::<usize>() != bytes
            || (qat
                && source
                    .tensors()
                    .keys()
                    .filter(|n| n.starts_with("model.vision"))
                    .count()
                    != 1159)
            || (!qat && (draft.is_some() || tc["max_position_embeddings"] != 131072))
        {
            return Err("unexpected Muse-Glimmer manifest".into());
        }
        for (i, shard) in source.shards().enumerate() {
            if shard.path != rev.0[i + 2].0 {
                return Err("unexpected Muse shard order".into());
            }
            advise(&shard.path, libc::POSIX_FADV_SEQUENTIAL)?;
        }
        let mut l = Self {
            source,
            qat,
            draft: None,
            pieces: Vec::new(),
            ranges: Vec::new(),
        };
        l.plan()?;
        let mut total = 0;
        l.pieces.sort_unstable_by_key(|t| l.ranges[t.slot as usize]);
        let mut end = 0;
        let mut last = None;
        // POSIX_FADV_SEQUENTIAL applies to the advising file description.
        // Checkpoint owns a separate mmap. Give its payload VMAs the
        // sequential hint as well, once per shard.
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })?;
        let mut mapping = std::ptr::null::<u8>();
        for t in &l.pieces {
            let (shard, off, bytes) = l.ranges[t.slot as usize];
            if last != Some(shard) {
                mapping = t.src.wrapping_sub(off);
            } else if off != end || t.src != mapping.wrapping_add(off) {
                return Err("non-contiguous Muse tensor payload".into());
            }
            end = off + bytes;
            last = Some(shard);
            total += t.rows as usize * t.row_bytes as usize;
            if end == rev.0[shard + 2].3 as usize {
                let pos = page.min(end);
                // SAFETY: the last tensor ends at EOF. Checkpoint holds
                // this mapping until both rank streams finish the upload.
                if unsafe {
                    libc::madvise(
                        mapping.wrapping_add(pos).cast_mut().cast(),
                        end - pos,
                        libc::MADV_SEQUENTIAL,
                    )
                } != 0
                {
                    return Err(std::io::Error::last_os_error().into());
                }
            }
        }
        if total != if qat { QAT_WEIGHT_BYTES } else { WEIGHT_BYTES }
            || l.pieces.len() != if qat { 1619 } else { 1618 }
        {
            return Err("Muse payload size mismatch".into());
        }
        if let Some(d) = draft {
            ptx_weights::validate_muse_assistant(d)?;
            let a = Checkpoint::open(d.join(INDEX))?;
            if a.tensors().len() != 153
                || a.shards().len() != 1
                || a.shards().next().unwrap().path != d.join("model.safetensors")
                || a.tensors().values().map(|v| v.bytes).sum::<usize>() != 1_870_207_632
            {
                return Err("invalid Muse assistant manifest".into());
            }
            l.draft = Some(a);
            let start = l.pieces.len();
            l.plan_assistant()?;
            let pieces = &mut l.pieces[start..];
            pieces.sort_unstable_by_key(|t| l.ranges[t.slot as usize]);
            if pieces.len() != 153
                || pieces
                    .iter()
                    .map(|t| t.rows as usize * t.row_bytes as usize)
                    .sum::<usize>()
                    != DRAFT_WEIGHT_BYTES
            {
                return Err("invalid Muse assistant payload".into());
            }
        }
        Ok(l)
    }
    fn plan_assistant(&mut self) -> Result<()> {
        use Split::*;
        self.nv("fc", H, H * 5, Column)?;
        for key in ["hidden_norm", "norm"] {
            self.add(&format!("{key}.weight"), "BF16", &[H], Rep)?;
        }
        self.add(
            "candidate_selector.hidden_projection.weight",
            "BF16",
            &[256, H],
            Rep,
        )?;
        for side in ["predecessor", "successor"] {
            self.add(
                &format!("candidate_selector.{side}_codebook"),
                "BF16",
                &[V, 256],
                Rep,
            )?;
        }
        for i in 0..5 {
            let p = format!("layers.{i}");
            for key in ["input", "post_attention"] {
                self.add(&format!("{p}.{key}_layernorm.weight"), "BF16", &[H], Rep)?;
            }
            for key in ["q", "k"] {
                self.add(
                    &format!("{p}.self_attn.{key}_norm.weight"),
                    "BF16",
                    &[128],
                    Rep,
                )?;
            }
            for c in ["attention_conv", "mlp_conv"] {
                self.add(&format!("{p}.{c}.base_kernel"), "BF16", &[2, 2, H], Rep)?;
                self.add(
                    &format!("{p}.{c}.kernel_projection.weight"),
                    "BF16",
                    &[H / 4, H],
                    Row,
                )?;
            }
            for (key, n) in [("q", 4096), ("k", 1024), ("v", 1024)] {
                self.nv(&format!("{p}.self_attn.{key}_proj"), n, H, Column)?;
            }
            self.nv(&format!("{p}.self_attn.o_proj"), H, 4096, Column)?;
            for key in ["gate", "up"] {
                self.nv(&format!("{p}.mlp.{key}_proj"), I, H, Column)?;
            }
            self.nv(&format!("{p}.mlp.down_proj"), H, I, Column)?;
        }
        Ok(())
    }
    fn add(&mut self, key: &str, ty: &str, shape: &[u64], split: Split) -> Result<()> {
        let name = if self.draft.is_some() || key.starts_with("lm_head.") {
            key.to_owned()
        } else {
            format!("{BASE}{key}")
        };
        let source = self.draft.as_ref().unwrap_or(&self.source);
        let t = source.tensor(&name)?;
        if t.shape != shape || t.dtype != ty {
            return Err(format!("bad Muse shape or dtype for {name}").into());
        }
        let src = source.data(&name)?;
        let rows = if key.ends_with(".kernel_projection.weight") {
            // Four consecutive [416 groups, H] tensors. Each rank owns
            // half the groups of every side/tap, with full input width.
            4
        } else if shape.len() == 2 {
            shape[0] as usize
        } else {
            1
        };
        let row_bytes = t.bytes / rows;
        self.ranges.push((t.shard, t.offset, t.bytes));
        self.pieces.push(Tensor {
            src: src.as_ptr(),
            slot: self.pieces.len() as i32,
            rows: (rows / if split == Split::Column { 2 } else { 1 }) as i32,
            row_bytes: (row_bytes / if split == Split::Row { 2 } else { 1 }) as i32,
            split,
        });
        Ok(())
    }
    fn nv(&mut self, key: &str, n: u64, k: u64, split: Split) -> Result<()> {
        self.add(&format!("{key}.weight"), "U8", &[n, k / 2], split)?;
        self.add(
            &format!("{key}.weight_scale"),
            "F8_E4M3",
            &[n, k / 16],
            split,
        )?;
        let a4 = self.draft.is_none()
            && if self.qat {
                key.contains(".mlp.")
            } else {
                key != "embed_tokens"
            };
        let vector = self.qat && self.draft.is_none() && !a4;
        self.add(
            &format!("{key}.weight_scale_2"),
            "F32",
            if vector { &[1] } else { &[] },
            Split::Rep,
        )?;
        if a4 {
            self.add(&format!("{key}.input_scale"), "F32", &[], Split::Rep)?;
        }
        Ok(())
    }
    fn mx(&mut self, key: &str, n: u64, k: u64, split: Split) -> Result<()> {
        self.add(&format!("{key}.weight"), "F8_E4M3", &[n, k], split)?;
        self.add(
            &format!("{key}.weight_scale_inv"),
            "U8",
            &[n, k / 32],
            split,
        )
    }
    fn plan(&mut self) -> Result<()> {
        use Split::*;
        self.nv("embed_tokens", V, H, Column)?;
        self.add("norm.weight", "BF16", &[H], Rep)?;
        if self.qat {
            self.nv("lm_head", V, H, Column)?;
        } else {
            self.mx("lm_head", V, H, Column)?;
        }
        for i in 0..52 {
            let p = format!("layers.{i}");
            for name in [
                "input",
                "post_attention",
                "pre_feedforward",
                "post_feedforward",
            ] {
                self.add(&format!("{p}.{name}_layernorm.weight"), "BF16", &[H], Rep)?;
            }
            if !self.qat {
                self.add(
                    &format!("{p}.self_attn.v_proj.weight"),
                    "BF16",
                    &[256, H],
                    Column,
                )?;
            }
            for (name, n) in [("q", 4096), ("k", 256), ("v", 256), ("gate", 4096)] {
                if name == "v" && !self.qat {
                    continue;
                }
                self.nv(&format!("{p}.self_attn.{name}_proj"), n, H, Column)?;
            }
            self.nv(&format!("{p}.self_attn.o_proj"), H, 4096, Row)?;
            for name in ["gate", "up"] {
                self.nv(&format!("{p}.mlp.{name}_proj"), I, H, Column)?;
            }
            if self.qat {
                self.nv(&format!("{p}.mlp.down_proj"), H, I, Row)?;
            } else {
                self.mx(&format!("{p}.mlp.down_proj"), H, I, Row)?;
            }
        }
        Ok(())
    }
}

/// Advise eviction only for this checkpoint's five shards, after the
/// engine has released its mappings.
pub fn release_checkpoint_cache(dir: &Path) -> Result<()> {
    release_pair_cache(dir, None)
}
