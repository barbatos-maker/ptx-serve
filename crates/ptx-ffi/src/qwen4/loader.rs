//! Validate the full manifest but pass only text projections and routing data
//! to the TP loader. The five page-backed Engram files stay on the CPU.
use super::*;
use ptx_weights::Checkpoint;
use std::os::fd::AsRawFd;
use std::{
    ffi::{CString, c_char},
    fs,
    os::unix::fs::{MetadataExt, OpenOptionsExt},
};

pub const TARGET: &str = "/data/model/Qwen4-35B-A3B-NVFP4-RadixArk-mlfix";
pub const DRAFT: &str = "/data/model/dflash2_block_input";
#[repr(C)]
pub(super) struct Tensor {
    name: *const c_char,
    src: *const u8,
    offset: usize,
    scale: usize,
    bytes: usize,
    rows: i32,
    split: i32,
    shard: i32,
    file_offset: usize,
}

#[repr(C)]
struct Shard {
    fd: i32,
    shard: i32,
    bytes: usize,
}
unsafe extern "C" {
    fn bs_q4_reader_start(shards: *const Shard, n: usize) -> *mut c_void;
    fn bs_q4_reader_destroy(reader: *mut c_void);
}
// Start bounded, aligned reads while the manifest is parsed. The native
// workers can only read from these descriptors. A warm file or a filesystem
// without direct I/O uses the checkpoint's original mmap path.
struct Direct {
    raw: *mut c_void,
    _files: Vec<fs::File>,
}
impl Direct {
    fn start(revision: &Revision) -> Option<Self> {
        let mut files = vec![];
        let mut shards = vec![];
        for (index, (path, dev, ino, size, ..)) in revision.iter().enumerate() {
            if !matches!(index, 6..=10 | 12) {
                continue;
            }
            let file = fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECT)
                .open(path)
                .ok()?;
            let m = file.metadata().ok()?;
            if (m.dev(), m.ino(), m.size()) != (*dev, *ino, *size) {
                return None;
            }
            shards.push(Shard {
                fd: file.as_raw_fd(),
                shard: index as i32,
                bytes: *size as usize,
            });
            files.push(file);
        }
        // SAFETY: the function copies the descriptors and their lengths.
        // Direct retains all backing files through the join in Drop.
        let raw = unsafe { bs_q4_reader_start(shards.as_ptr(), shards.len()) };
        (!raw.is_null()).then_some(Self { raw, _files: files })
    }
}
impl Drop for Direct {
    fn drop(&mut self) {
        // SAFETY: unique owner, and upload has returned before Layout drops.
        unsafe { bs_q4_reader_destroy(self.raw) }
    }
}
#[derive(Clone, Copy, PartialEq)]
#[repr(i32)]
enum Split {
    Rep,
    Column,
    Row,
}
use Split::*;

pub(super) type Revision = Vec<(PathBuf, u64, u64, u64, i64, i64)>;
pub(super) fn revision(target: &Path, draft: Option<&Path>) -> Result<Revision> {
    let mut paths = vec![target.join("model.safetensors.index.json")];
    paths.extend((1..=11).map(|s| target.join(format!("model-{s:05}-of-00011.safetensors"))));
    if let Some(d) = draft {
        paths.push(d.join("model.safetensors"));
    }
    paths
        .into_iter()
        .map(|p| {
            let m = fs::metadata(&p)?;
            Ok((p, m.dev(), m.ino(), m.size(), m.mtime(), m.mtime_nsec()))
        })
        .collect()
}

/// Advise the kernel that the checkpoint files can leave the file cache.
/// Useful after live runs that share a memory cgroup with a different model.
/// This only affects clean pages and does not invalidate mapped addresses.
pub fn release_checkpoint_cache(target: &Path, draft: Option<&Path>) -> Result<()> {
    release_cache(&revision(target, draft)?)
}
pub(super) fn release_cache(files: &Revision) -> Result<()> {
    for (path, ..) in files {
        let file = fs::File::open(path)?;
        // SAFETY: the file descriptor belongs to a live File.
        let rc = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        if rc != 0 {
            return Err(std::io::Error::from_raw_os_error(rc).into());
        }
    }
    Ok(())
}

pub(super) struct Layout {
    // Keep each source mapping, label and alpha vector alive until upload returns.
    target: Checkpoint,
    draft: Option<Checkpoint>,
    direct: Option<Direct>,
    names: Vec<CString>,
    scalars: Vec<Vec<f32>>,
    pub pieces: Vec<Tensor>,
    pub bytes: usize,
    scales: usize,
}
impl Layout {
    pub fn reader(&self) -> *mut c_void {
        self.direct.as_ref().map_or(null_mut(), |d| d.raw)
    }
    pub fn open(dir: &Path, draft: Option<&Path>, revision: &Revision) -> Result<Self> {
        let mut direct = Direct::start(revision);
        let target = Checkpoint::open(dir.join("model.safetensors.index.json"))?;
        let draft = draft
            .map(|p| Checkpoint::open(p.join("model.safetensors")))
            .transpose()?;
        if target.tensors().len() != 124267
            || target.shards().len() != 11
            || target.tensors().values().map(|v| v.bytes).sum::<usize>() != 46_861_194_748
            || draft.as_ref().is_some_and(|d| d.tensors().len() != 81)
        {
            return Err("unexpected Qwen4 or DFlash2 manifest".into());
        }
        if !target
            .shards()
            .enumerate()
            .all(|(i, shard)| shard.path == revision[i + 1].0)
        {
            direct = None;
        }
        let mut l = Self {
            target,
            draft,
            direct,
            names: vec![],
            scalars: vec![],
            pieces: vec![],
            bytes: 0,
            scales: 0,
        };
        l.plan()?;
        l.bytes = l.bytes.next_multiple_of(256);
        for t in &mut l.pieces {
            if t.scale != usize::MAX {
                t.scale += l.bytes;
            }
        }
        l.bytes += l.scales;
        // Adjacent pages are consumed together, irrespective of logical TP order.
        l.pieces.sort_unstable_by_key(|t| t.src as usize);
        Ok(l)
    }
    fn label(&mut self, key: &str) -> Result<*const c_char> {
        if key.is_empty() {
            return Ok(std::ptr::null());
        }
        let name = CString::new(key)?;
        let ptr = name.as_ptr();
        self.names.push(name);
        Ok(ptr)
    }
    fn add(
        &mut self,
        label: &str,
        key: &str,
        shape: &[usize],
        split: Split,
        fp8: bool,
    ) -> Result<()> {
        let (source, name) = if let Some(k) = key.strip_prefix("draft.") {
            (self.draft.as_ref().ok_or("missing draft")?, k.to_owned())
        } else if key == "lm_head.weight" {
            (&self.target, key.to_owned())
        } else {
            (&self.target, format!("model.language_model.{key}"))
        };
        let t = source.tensor(&name)?;
        let dtype = if key.contains(".experts.") {
            if key.ends_with("scale") {
                "F8_E4M3"
            } else {
                "U8"
            }
        } else {
            "BF16"
        };
        if t.dtype != dtype || !t.shape.iter().copied().eq(shape.iter().map(|&n| n as u64)) {
            return Err(format!("unexpected shape or dtype for {name}").into());
        }
        let src = source.data(&name)?;
        let rows = shape[0];
        let stride = src.len() / rows;
        let parts = if key.ends_with("linear_attn.in_proj_qkv.weight")
            || key.ends_with("linear_attn.conv1d.weight")
        {
            &[2048, 2048, 4096][..]
        } else {
            std::slice::from_ref(&rows)
        };
        let ptr = src.as_ptr();
        let shard = if key.starts_with("draft.") {
            12
        } else {
            t.shard as i32 + 1
        };
        let offset = t.offset;
        let mut row = 0;
        for &n in parts {
            let local = n / if split == Column { 2 } else { 1 };
            let bytes = local * stride / if split == Row { 2 } else { 1 };
            let name = self.label(if row == 0 { label } else { "" })?;
            self.bytes = self.bytes.next_multiple_of(16);
            self.pieces.push(Tensor {
                name,
                src: ptr.wrapping_add(row * stride),
                offset: self.bytes,
                scale: if fp8 { self.scales } else { usize::MAX },
                bytes,
                rows: local as i32,
                split: split as i32,
                shard,
                file_offset: offset + row * stride,
            });
            self.bytes += bytes / if fp8 { 2 } else { 1 };
            if fp8 {
                self.scales += local * 4;
            }
            row += n;
        }
        Ok(())
    }
    fn scalar(&self, key: &str) -> Result<f32> {
        let name = format!("model.language_model.{key}");
        let t = self.target.tensor(&name)?;
        let v = f32::from_le_bytes(self.target.data(&name)?.try_into()?);
        if t.dtype != "F32" || !t.shape.is_empty() || !v.is_finite() || v <= 0. {
            return Err(format!("bad scale {name}").into());
        }
        Ok(v)
    }
    fn experts(&mut self, l: usize) -> Result<()> {
        let mut a = [0f32; 2];
        let mut params = vec![0f32; 514];
        for e in 0..256 {
            let key = format!("layers.{l}.mlp.experts.{e}");
            for (j, proj) in ["gate", "up", "down"].iter().enumerate() {
                let k = format!("{key}.{proj}_proj");
                let i = usize::from(j == 2);
                a[i] = a[i].max(self.scalar(&format!("{k}.input_scale"))?);
                let scale = self.scalar(&format!("{k}.weight_scale_2"))?;
                if j == 1 && scale != params[e] {
                    return Err(format!("gate/up scale mismatch at {key}").into());
                }
                params[i * 256 + e] = scale;
            }
        }
        for i in 0..2 {
            for v in &mut params[i * 256..(i + 1) * 256] {
                *v *= a[i];
            }
            params[512 + i] = a[i].recip();
        }
        let name = self.label(&format!("{l}.alpha"))?;
        self.pieces.push(Tensor {
            name,
            src: params.as_ptr().cast(),
            offset: self.bytes,
            scale: usize::MAX,
            bytes: 514 * 4,
            rows: 1,
            split: 0,
            shard: 0,
            file_offset: 0,
        });
        self.bytes += 514 * 4;
        self.scalars.push(params);
        for (tag, projs, n, k, split) in [
            ("gu", &["gate", "up"][..], 512, 2048, Column),
            ("down", &["down"][..], 2048, 512, Row),
        ] {
            for (suffix, div) in [("weight", 2), ("weight_scale", 16)] {
                let mut label = format!("{l}.{tag}.{suffix}");
                for e in 0..256 {
                    for p in projs {
                        self.add(
                            &label,
                            &format!("layers.{l}.mlp.experts.{e}.{p}_proj.{suffix}"),
                            &[n, k / div],
                            split,
                            false,
                        )?;
                        label.clear();
                    }
                }
            }
        }
        Ok(())
    }
    fn hc(&mut self, label: &str, p: &str, inject: bool) -> Result<()> {
        self.add(
            &format!("{label}.n"),
            &format!("{p}.hc_norm.weight"),
            &[8192],
            Rep,
            false,
        )?;
        self.add(
            &format!("{label}.d"),
            &format!("{p}.input_mix_weight_down.weight"),
            &[256, 8192],
            Rep,
            false,
        )?;
        if inject {
            self.add(
                "",
                &format!("{p}.block_inject_weight.weight"),
                &[4, 8192],
                Rep,
                false,
            )?;
            self.bytes += 12 * 8192 * 2;
        }
        self.add(
            &format!("{label}.u"),
            &format!("{p}.input_mix_weight_up.weight"),
            &[8192, 256],
            Rep,
            false,
        )
    }
    fn plan(&mut self) -> Result<()> {
        self.add(
            "embed",
            "embed_tokens.weight",
            &[VOCAB, 2048],
            Column,
            false,
        )?;
        self.add("head", "lm_head.weight", &[VOCAB, 2048], Column, true)?;
        self.hc("final", "hyper_connection_mixer", false)?;
        self.add(
            "ple",
            "layers.1.ple.key_proj.weight",
            &[8192, 2048],
            Rep,
            false,
        )?;
        self.add(
            "",
            "layers.1.ple.value_proj.weight",
            &[2048, 2048],
            Rep,
            false,
        )?;
        for k in ["norm_key", "norm_query", "norm_conv"] {
            self.add(k, &format!("layers.1.ple.{k}.weight"), &[8192], Rep, false)?;
        }
        self.add(
            "pconv",
            "layers.1.ple.conv1d.weight",
            &[8192, 1, 4],
            Rep,
            false,
        )?;
        for l in 0..40 {
            for h in ["attn", "mlp"] {
                self.hc(
                    &format!("{l}.{h}"),
                    &format!("layers.{l}.{h}_hyper_connection"),
                    true,
                )?;
            }
            let mut add = |tag: &str, k: &str, shape: &[usize], split, fp8| {
                self.add(
                    &if tag.is_empty() {
                        String::new()
                    } else {
                        format!("{l}.{tag}")
                    },
                    &format!("layers.{l}.{k}"),
                    shape,
                    split,
                    fp8,
                )
            };
            if l % 4 != 3 {
                add(
                    "in",
                    "linear_attn.in_proj_qkv.weight",
                    &[8192, 2048],
                    Column,
                    true,
                )?;
                add(
                    "",
                    "linear_attn.in_proj_z.weight",
                    &[4096, 2048],
                    Column,
                    true,
                )?;
                for name in ["b", "a"] {
                    add(
                        "",
                        &format!("linear_attn.in_proj_{name}.weight"),
                        &[32, 2048],
                        Column,
                        true,
                    )?;
                }
                add(
                    "out",
                    "linear_attn.out_proj.weight",
                    &[2048, 4096],
                    Row,
                    true,
                )?;
                add(
                    "conv",
                    "linear_attn.conv1d.weight",
                    &[8192, 1, 4],
                    Column,
                    false,
                )?;
                add("A", "linear_attn.A_log", &[32], Column, false)?;
                add("dt", "linear_attn.dt_bias", &[32], Column, false)?;
                add("norm", "linear_attn.norm.weight", &[128], Rep, false)?;
            } else {
                for (tag, key, n) in [("in", "q", 8192), ("", "k", 512), ("", "v", 512)] {
                    add(
                        tag,
                        &format!("self_attn.{key}_proj.weight"),
                        &[n, 2048],
                        Column,
                        true,
                    )?;
                }
                add(
                    "",
                    "self_attn.indexer.index_qk_proj.weight",
                    &[640, 2048],
                    Rep,
                    true,
                )?;
                add("out", "self_attn.o_proj.weight", &[2048, 4096], Row, true)?;
                for (tag, k, n) in [
                    ("qn", "q_norm", 256),
                    ("kn", "k_norm", 256),
                    ("iq", "indexer.q_layernorm", 128),
                    ("ik", "indexer.k_layernorm", 128),
                ] {
                    add(tag, &format!("self_attn.{k}.weight"), &[n], Rep, false)?;
                }
            }
            add("router", "mlp.gate.weight", &[256, 2048], Rep, false)?;
            add(
                "sg",
                "mlp.shared_expert_gate.weight",
                &[1, 2048],
                Rep,
                false,
            )?;
            add(
                "shared",
                "mlp.shared_expert.gate_proj.weight",
                &[512, 2048],
                Column,
                true,
            )?;
            add(
                "",
                "mlp.shared_expert.up_proj.weight",
                &[512, 2048],
                Column,
                true,
            )?;
            add(
                "sd",
                "mlp.shared_expert.down_proj.weight",
                &[2048, 512],
                Row,
                true,
            )?;
            self.experts(l)?;
        }
        if self.draft.is_none() {
            return Ok(());
        }
        self.add("fc", "draft.fc.weight", &[2048, 10240], Rep, true)?;
        self.add("cn", "draft.hidden_norm.weight", &[2048], Rep, false)?;
        self.add("dn", "draft.norm.weight", &[2048], Rep, false)?;
        self.add(
            "sel",
            "draft.candidate_selector.hidden_projection.weight",
            &[256, 2048],
            Rep,
            false,
        )?;
        for k in ["predecessor", "successor"] {
            self.add(
                k,
                &format!("draft.candidate_selector.{k}_codebook"),
                &[VOCAB, 256],
                Rep,
                false,
            )?;
        }
        for j in 0..5 {
            let mut add = |tag: &str, k: &str, shape: &[usize], split, fp8| {
                self.add(
                    &if tag.is_empty() {
                        String::new()
                    } else {
                        format!("d{j}.{tag}")
                    },
                    &format!("draft.layers.{j}.{k}"),
                    shape,
                    split,
                    fp8,
                )
            };
            for (tag, k, n) in [
                ("an", "input_layernorm", 2048),
                ("mn", "post_attention_layernorm", 2048),
                ("qn", "self_attn.q_norm", 128),
                ("kn", "self_attn.k_norm", 128),
            ] {
                add(tag, &format!("{k}.weight"), &[n], Rep, false)?;
            }
            for k in ["attention_conv", "mlp_conv"] {
                add(
                    k,
                    &format!("{k}.kernel_projection.weight"),
                    &[512, 2048],
                    Rep,
                    true,
                )?;
                add(
                    &format!("{k}_base"),
                    &format!("{k}.base_kernel"),
                    &[2, 2, 2048],
                    Rep,
                    false,
                )?;
            }
            for (tag, k, n) in [("qkv", "q", 2048), ("kv", "k", 256), ("", "v", 256)] {
                add(
                    tag,
                    &format!("self_attn.{k}_proj.weight"),
                    &[n, 2048],
                    Column,
                    true,
                )?;
            }
            add("o", "self_attn.o_proj.weight", &[2048, 2048], Row, true)?;
            add("gu", "mlp.gate_proj.weight", &[6144, 2048], Column, true)?;
            add("", "mlp.up_proj.weight", &[6144, 2048], Column, true)?;
            add("down", "mlp.down_proj.weight", &[2048, 6144], Row, true)?;
        }
        Ok(())
    }
}
