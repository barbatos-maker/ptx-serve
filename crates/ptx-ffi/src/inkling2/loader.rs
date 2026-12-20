//! Use mmap for metadata only. Payloads are streamed once in file order.
//! The order here is the physical order of each rank's model arena. In
//! particular, Q/K/V and gate/up have adjacent FP8 data and adjacent scales.
use super::*;
use ptx_weights::Checkpoint;
use std::{ffi::CString, fs::File, os::fd::AsRawFd, path::Path};

pub const WEIGHT_BYTES: usize = 9_902_044_320;
pub const TARGET: &str = "/hdd/model/Inkling-2-Mini";
pub const DRAFT: &str = "/hdd/model/Inkling-2-Mini-DFlash2";

#[repr(i32)]
#[derive(Clone, Copy, PartialEq)]
enum Split {
    Rep,
    Column,
    Row,
}

#[repr(C)]
pub(super) struct Tensor {
    name: *const std::ffi::c_char,
    file_offset: usize,
    shard: i32,
    offset: usize,
    scale: usize,
    bytes: usize,
    rows: i32,
    split: Split,
}

struct Layout<'a> {
    target: &'a Checkpoint,
    draft: &'a Checkpoint,
    names: Vec<CString>,
    tensors: Vec<Tensor>,
    bytes: usize,
    scales: usize,
    online: bool,
}

impl Layout<'_> {
    fn add(
        &mut self,
        key: &str,
        dtype: &str,
        shape: &[u64],
        split: Split,
        fp8: bool,
    ) -> Result<()> {
        let (file, name) = if self.online {
            (self.draft, key.to_owned())
        } else {
            (self.target, format!("model.llm.{key}"))
        };
        let t = file.tensor(&name)?;
        if t.shape != shape || t.dtype != dtype {
            return Err(format!("bad tensor {name} {:?} {}", t.shape, t.dtype).into());
        }
        let bytes = t.bytes / if split == Split::Rep { 1 } else { 2 };
        let rows = shape[0] as usize / if split == Split::Column { 2 } else { 1 };
        let label = CString::new(if self.online {
            format!("draft.{key}")
        } else {
            key.to_owned()
        })?;
        self.bytes = self.bytes.next_multiple_of(16);
        self.tensors.push(Tensor {
            name: label.as_ptr(),
            file_offset: t.offset,
            shard: (t.shard
                + if self.online {
                    self.target.shards().len()
                } else {
                    0
                }) as i32,
            offset: self.bytes,
            scale: if fp8 { self.scales } else { usize::MAX },
            bytes,
            rows: rows as i32,
            split,
        });
        self.names.push(label);
        self.bytes += bytes / if fp8 { 2 } else { 1 };
        if key.ends_with("attn_sink_proj.weight") {
            self.bytes += 4 * 2304 * 2;
        }
        if fp8 {
            self.scales += 4 * rows;
        }
        Ok(())
    }
    fn target(&mut self) -> Result<()> {
        use Split::*;
        for key in ["embed", "unembed"] {
            self.add(
                &format!("{key}.weight"),
                "BF16",
                &[201024, 2304],
                Column,
                false,
            )?;
        }
        for key in ["embed_norm.weight", "norm.weight"] {
            self.add(key, "BF16", &[2304], Rep, false)?;
        }
        for key in [
            "middle_cycle_cross_pass_queries",
            "middle_cycle_cross_pass_kv_queries",
        ] {
            self.add(key, "F32", &[24, 2304], Rep, false)?;
        }
        self.add("attn_res.output_query", "F32", &[2304], Rep, false)?;
        for i in 0..24 {
            let global = i % 6 == 5;
            if i > 0 {
                self.add(
                    &format!("attn_res.attn_queries.{}", i - 1),
                    "F32",
                    if global { &[3, 2304] } else { &[2304] },
                    Rep,
                    false,
                )?;
            }
            self.add(
                &format!("attn_res.mlp_queries.{i}"),
                "F32",
                &[2304],
                Rep,
                false,
            )?;
            let mut bf = |name: &str, dims: &[u64], split| {
                self.add(&format!("layers.{i}.{name}"), "BF16", dims, split, false)
            };
            for (key, n) in [
                ("wq_du", 3072),
                ("wr_du", 384),
                ("gate_attn", 3072),
                ("attn_sink_proj", 24),
                ("wk_dv", 1024),
                ("wv_dv", 1024),
            ] {
                bf(&format!("attn.{key}.weight"), &[n, 2304], Column)?;
            }
            bf("attn.wo_ud.weight", &[2304, 3072], Row)?;
            bf("attn.q_l2_clip.scale", &[24, 128], Column)?;
            bf("attn.rel_l2_clip.scale", &[24, 16], Column)?;
            bf("attn.rel_logits_proj.proj", &[16, 1024], Rep)?;
            for key in ["k", "v"] {
                let p = format!("attn.{key}_sconv");
                if global {
                    bf(&format!("{p}.static_w"), &[4, 1024], Row)?;
                    bf(&format!("{p}.weight_proj"), &[32, 2304], Column)?;
                } else {
                    bf(&format!("{p}.weight"), &[1024, 1, 4], Column)?;
                }
            }
            for key in ["attn", "mlp"] {
                bf(&format!("{key}_sconv.weight"), &[2304, 1, 4], Rep)?;
            }
            if global {
                for key in ["q", "k", "v"] {
                    bf(&format!("{key}_input_norm.weight"), &[2304], Rep)?;
                }
            } else {
                bf("attn_norm.weight", &[2304], Rep)?;
            }
            bf("mlp_norm.weight", &[2304], Rep)?;
            if (6..18).contains(&i) {
                for key in ["attn", "k", "v", "mlp"] {
                    let p = format!("controllers.{key}");
                    bf(&format!("{p}.down_weight"), &[64, 4608], Rep)?;
                    bf(&format!("{p}.gain_weight"), &[2304, 64], Rep)?;
                    bf(&format!("{p}.forget_weight"), &[2304, 64], Rep)?;
                }
            }
            bf("mlp.gate.weight", &[128, 2304], Rep)?;
            self.add(
                &format!("layers.{i}.mlp.gate.bias"),
                "F32",
                &[128],
                Rep,
                false,
            )?;
            for (key, k) in [("w13", 2304), ("w2", 1152)] {
                let p = format!("layers.{i}.mlp.experts.{key}_weight");
                if i < 20 {
                    self.add(&p, "U8", &[128, 2304, k / 2], Column, false)?;
                    self.add(
                        &format!("{p}_scale"),
                        "F8_E4M3",
                        &[128, 2304, k / 16],
                        Column,
                        false,
                    )?;
                    self.add(&format!("{p}_amax"), "F32", &[128], Column, false)?;
                    self.add(
                        &format!("{p}_outer_scale_denominator"),
                        "F32",
                        &[1],
                        Rep,
                        false,
                    )?;
                } else {
                    self.add(&p, "F8_E4M3", &[128, 2304, k], Column, false)?;
                    self.add(
                        &format!("{p}_scale"),
                        "U8",
                        &[128, 2304, k / 32],
                        Column,
                        false,
                    )?;
                }
            }
        }
        Ok(())
    }
    fn draft(&mut self) -> Result<()> {
        use Split::*;
        self.online = true;
        self.add(
            "candidate_selector.hidden_projection.weight",
            "BF16",
            &[256, 2304],
            Rep,
            false,
        )?;
        for key in ["predecessor", "successor"] {
            self.add(
                &format!("candidate_selector.{key}_codebook"),
                "BF16",
                &[201024, 256],
                Rep,
                false,
            )?;
        }
        self.add("fc.weight", "BF16", &[2304, 9216], Rep, true)?;
        for key in ["hidden_norm.weight", "norm.weight"] {
            self.add(key, "BF16", &[2304], Rep, false)?;
        }
        for i in 0..5 {
            let mut add = |key: &str, dims: &[u64], split, fp8| {
                self.add(&format!("layers.{i}.{key}"), "BF16", dims, split, fp8)
            };
            for key in ["attention_conv", "mlp_conv"] {
                add(
                    &format!("{key}.kernel_projection.weight"),
                    &[576, 2304],
                    Rep,
                    true,
                )?;
                add(&format!("{key}.base_kernel"), &[2, 2, 2304], Rep, false)?;
            }
            for key in ["input_layernorm", "post_attention_layernorm"] {
                add(&format!("{key}.weight"), &[2304], Rep, false)?;
            }
            for key in ["q", "k"] {
                add(&format!("self_attn.{key}_norm.weight"), &[128], Rep, false)?;
            }
            for (key, n) in [("q", 4096), ("k", 1024), ("v", 1024)] {
                add(
                    &format!("self_attn.{key}_proj.weight"),
                    &[n, 2304],
                    Column,
                    true,
                )?;
            }
            add("self_attn.o_proj.weight", &[2304, 4096], Row, true)?;
            for key in ["gate", "up"] {
                add(
                    &format!("mlp.{key}_proj.weight"),
                    &[6912, 2304],
                    Column,
                    true,
                )?;
            }
            add("mlp.down_proj.weight", &[2304, 6912], Row, true)?;
        }
        Ok(())
    }
}

struct Sources {
    files: Vec<File>,
    tensors: Vec<Tensor>,
    bytes: usize,
    _names: Vec<CString>,
}
fn sources(target: &Path, draft: &Path) -> Result<Sources> {
    let target = Checkpoint::open(target.join("model.safetensors.index.json"))?;
    let draft = Checkpoint::open(draft.join("model.safetensors"))?;
    if target.tensors().len() != 1244 || draft.tensors().len() != 81 {
        return Err("unexpected Inkling checkpoint".into());
    }
    let mut layout = Layout {
        target: &target,
        draft: &draft,
        names: Vec::new(),
        tensors: Vec::new(),
        bytes: 0,
        scales: 0,
        online: false,
    };
    layout.target()?;
    layout.draft()?;
    let raw: usize = layout
        .tensors
        .iter()
        .map(|t| {
            if t.scale == usize::MAX {
                t.bytes
            } else {
                t.bytes / 2
            }
        })
        .sum();
    if layout.tensors.len() != 903
        || layout.scales != 81024 * 4
        || raw + layout.scales != WEIGHT_BYTES
    {
        return Err("checkpoint footprint mismatch".into());
    }
    for t in &mut layout.tensors {
        if t.scale != usize::MAX {
            t.scale += layout.bytes;
        }
    }
    layout
        .tensors
        .sort_unstable_by_key(|t| (t.shard, t.file_offset));
    let files = target
        .shards()
        .chain(draft.shards())
        .map(|s| File::open(&s.path))
        .collect::<std::io::Result<Vec<_>>>()?;
    for f in &files {
        let rc = unsafe { posix_fadvise(f.as_raw_fd(), 0, 0, 2) };
        if rc != 0 {
            return Err(std::io::Error::from_raw_os_error(rc).into());
        }
    }
    Ok(Sources {
        files,
        tensors: layout.tensors,
        bytes: layout.bytes + layout.scales,
        _names: layout.names,
    })
}
pub(super) fn load(
    config: &Config,
    target: &Path,
    draft: &Path,
) -> Result<(*mut Native, Vec<File>)> {
    let mut plan = sources(target, draft)?;
    for t in &mut plan.tensors {
        t.shard = plan.files[t.shard as usize].as_raw_fd();
    }
    let mut out = std::ptr::null_mut();
    // The native constructor consumes the borrowed names and descriptors
    // synchronously. The files remain open for scoped page-cache release.
    check(unsafe {
        bs_inkling_create(
            plan.tensors.as_ptr(),
            plan.tensors.len(),
            plan.bytes,
            config.kv_blocks * 16,
            config.max_batch,
            &bs_kv_config_t::try_from(config.kv)?,
            &mut out,
        )
    })?;
    Ok((out, plan.files))
}

/// Single-threaded pread baseline with exactly the same tensor ranges.
/// No CUDA initialization, hidden vision weights or TP duplication.
pub fn sequential_read() -> Result<(u64, f64)> {
    use std::os::unix::fs::FileExt;
    let plan = sources(TARGET.as_ref(), DRAFT.as_ref())?;
    let mut buf = vec![0u8; 32 << 20];
    let mut bytes = 0;
    let start = Instant::now();
    for t in &plan.tensors {
        let size = t.bytes * if t.split == Split::Rep { 1 } else { 2 };
        for offset in (0..size).step_by(buf.len()) {
            let n = buf.len().min(size - offset);
            plan.files[t.shard as usize]
                .read_exact_at(&mut buf[..n], (t.file_offset + offset) as u64)?;
            bytes += n as u64;
        }
    }
    Ok((bytes, start.elapsed().as_secs_f64()))
}

pub fn release_checkpoint_pages() -> Result<()> {
    let plan = sources(TARGET.as_ref(), DRAFT.as_ref())?;
    for f in plan.files {
        let rc = unsafe { posix_fadvise(f.as_raw_fd(), 0, 0, 4) };
        if rc != 0 {
            return Err(std::io::Error::from_raw_os_error(rc).into());
        }
    }
    Ok(())
}
