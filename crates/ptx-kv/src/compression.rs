//! One block stores K then V. Each side is contiguous, in token, layer,
//! head, group order. BF16/FP16 use little endian words. FP8 is native
//! E4M3FN or E5M2. An integer group stores [f16 scale, u8 zero, payload],
//! with the first INT4 lane in the low nibble. No inter-group padding.
use super::{BLOCK_TOKENS, KvError::InvalidLayout, Result};
use half::{bf16, f16};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvDtype {
    #[default]
    Bf16,
    Fp16,
    #[serde(rename = "fp8_e4m3", alias = "fp8")]
    Fp8E4M3,
    #[serde(rename = "fp8_e5m2")]
    Fp8E5M2,
    Int8,
    Int4,
    Nvfp4,
}

impl std::str::FromStr for KvDtype {
    type Err = &'static str;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        Self::deserialize(serde::de::value::StrDeserializer::<serde::de::value::Error>::new(s))
            .map_err(|_| "expected bf16, fp16, fp8_e4m3, fp8_e5m2, int8, int4 or nvfp4")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct KvCompressionConfig {
    pub k_dtype: KvDtype,
    pub v_dtype: KvDtype,
    /// Optional per-side sliding-window policy. QAT defaults to BF16 on SWA.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub swa_k_dtype: Option<KvDtype>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub swa_v_dtype: Option<KvDtype>,
    pub k_group_size: usize,
    pub v_group_size: usize,
    pub block_tokens: usize,
}

impl Default for KvCompressionConfig {
    fn default() -> Self {
        Self {
            k_dtype: KvDtype::Bf16,
            v_dtype: KvDtype::Bf16,
            swa_k_dtype: None,
            swa_v_dtype: None,
            k_group_size: 64,
            v_group_size: 64,
            block_tokens: BLOCK_TOKENS,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct KvLayout {
    pub(crate) config: KvCompressionConfig,
    heads: usize,
    head_dim: usize,
    pub k_bytes_per_token: usize,
    pub v_bytes_per_token: usize,
    pub k_bytes_per_block: usize,
    pub v_bytes_per_block: usize,
}

impl KvCompressionConfig {
    pub fn sliding(self) -> Self {
        let local = |d| {
            if d == KvDtype::Nvfp4 {
                KvDtype::Bf16
            } else {
                d
            }
        };
        Self {
            k_dtype: self.swa_k_dtype.unwrap_or_else(|| local(self.k_dtype)),
            v_dtype: self.swa_v_dtype.unwrap_or_else(|| local(self.v_dtype)),
            swa_k_dtype: None,
            swa_v_dtype: None,
            ..self
        }
        .effective()
    }

    /// NVFP4 has a fixed block width independent of integer group settings.
    pub fn effective(mut self) -> Self {
        if self.k_dtype == KvDtype::Nvfp4 {
            self.k_group_size = 16;
        }
        if self.v_dtype == KvDtype::Nvfp4 {
            self.v_group_size = 16;
        }
        self
    }

    pub fn validate(&self, head_dim: usize) -> Result<()> {
        let global = self.effective();
        let swa = self.sliding();
        if head_dim == 0 || !self.block_tokens.is_power_of_two() {
            return Err(InvalidLayout);
        }
        for (dtype, group) in [
            (global.k_dtype, global.k_group_size),
            (global.v_dtype, global.v_group_size),
            (swa.k_dtype, swa.k_group_size),
            (swa.v_dtype, swa.v_group_size),
        ] {
            dtype.group_bytes(group)?;
            if !head_dim.is_multiple_of(group) {
                return Err(InvalidLayout);
            }
        }
        Ok(())
    }

    /// heads is the sum of stored KV heads across the layers on this rank.
    pub fn layout(self, heads: usize, head_dim: usize) -> Result<KvLayout> {
        let cfg = self.effective();
        cfg.validate(head_dim)?;
        if heads == 0 {
            return Err(InvalidLayout);
        }
        let side = |dtype: KvDtype, group: usize| -> Result<(usize, usize)> {
            let bytes = dtype
                .group_bytes(group)?
                .checked_mul(head_dim / group)
                .and_then(|n| n.checked_mul(heads))
                .ok_or(InvalidLayout)?;
            Ok((
                bytes,
                bytes.checked_mul(self.block_tokens).ok_or(InvalidLayout)?,
            ))
        };
        let (k_bytes_per_token, k_bytes_per_block) = side(cfg.k_dtype, cfg.k_group_size)?;
        let (v_bytes_per_token, v_bytes_per_block) = side(cfg.v_dtype, cfg.v_group_size)?;
        k_bytes_per_block
            .checked_add(v_bytes_per_block)
            .ok_or(InvalidLayout)?;
        Ok(KvLayout {
            config: cfg,
            heads,
            head_dim,
            k_bytes_per_token,
            v_bytes_per_token,
            k_bytes_per_block,
            v_bytes_per_block,
        })
    }
}

impl KvLayout {
    pub fn config(&self) -> KvCompressionConfig {
        self.config
    }

    /// Encode exactly one block of K and V, with layout-checked lengths.
    pub fn quantize_block(&self, keys: &[f32], values: &[f32]) -> Result<Vec<u8>> {
        let n = self
            .heads
            .checked_mul(self.head_dim)
            .and_then(|n| n.checked_mul(self.config.block_tokens))
            .ok_or(InvalidLayout)?;
        if keys.len() != n || values.len() != n {
            return Err(InvalidLayout);
        }
        let cfg = self.config;
        let mut block = cfg.k_dtype.quantize(keys, cfg.k_group_size)?;
        block.extend(cfg.v_dtype.quantize(values, cfg.v_group_size)?);
        Ok(block)
    }
    pub fn dequantize_block(&self, block: &[u8]) -> Result<(Vec<f32>, Vec<f32>)> {
        if block.len() != self.bytes_per_block() {
            return Err(InvalidLayout);
        }
        let cfg = self.config;
        let (keys, values) = block.split_at(self.k_bytes_per_block);
        Ok((
            cfg.k_dtype.dequantize(keys, cfg.k_group_size)?,
            cfg.v_dtype.dequantize(values, cfg.v_group_size)?,
        ))
    }

    pub fn bytes_per_token(&self) -> usize {
        self.k_bytes_per_token + self.v_bytes_per_token
    }
    pub fn bytes_per_block(&self) -> usize {
        self.k_bytes_per_block + self.v_bytes_per_block
    }
    pub fn max_blocks_for_vram_bytes(&self, bytes: usize) -> usize {
        bytes / self.bytes_per_block()
    }
}

impl KvDtype {
    pub fn group_bytes(self, group: usize) -> Result<usize> {
        if !group.is_power_of_two() {
            return Err(InvalidLayout);
        }
        match self {
            Self::Bf16 | Self::Fp16 => group.checked_mul(2),
            Self::Fp8E4M3 | Self::Fp8E5M2 => Some(group),
            Self::Nvfp4 if group == 16 => Some(9),
            Self::Int8 => group.checked_add(3),
            Self::Int4 if group >= 2 => Some(group / 2 + 3),
            _ => None,
        }
        .ok_or(InvalidLayout)
    }

    /// Encode whole groups. Reject non-finite input or an unrepresentable scale.
    pub fn quantize(self, values: &[f32], group: usize) -> Result<Vec<u8>> {
        let stride = self.group_bytes(group)?;
        if !values.len().is_multiple_of(group) || values.iter().any(|x| !x.is_finite()) {
            return Err(InvalidLayout);
        }
        let mut bytes = Vec::with_capacity(
            (values.len() / group)
                .checked_mul(stride)
                .ok_or(InvalidLayout)?,
        );
        match self {
            // One unit-global E4M3FN scale followed by eight low-nibble-first pairs.
            Self::Nvfp4 => {
                for block in values.as_chunks::<16>().0 {
                    let peak = block.iter().map(|x| x.abs()).fold(0., f32::max);
                    let s = encode_fp8(peak * (1. / 6.), true);
                    let inv = if s == 0 {
                        0.
                    } else {
                        decode_fp8(s, true).recip()
                    };
                    bytes.push(s);
                    let code = |v: f32| {
                        if s == 0 {
                            return 0u8;
                        }
                        let mag = (v * inv).abs();
                        let u = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.]
                            .into_iter()
                            .enumerate()
                            .take_while(|&(i, t)| mag > t || (mag == t && i % 2 == 1))
                            .count() as u8;
                        u | (u8::from(v.is_sign_negative()) << 3)
                    };
                    for pair in block.as_chunks::<2>().0 {
                        bytes.push(code(pair[0]) | code(pair[1]) << 4);
                    }
                }
            }
            Self::Bf16 => {
                for &x in values {
                    bytes.extend(
                        bf16::from_f32(x.clamp(-bf16::MAX.to_f32(), bf16::MAX.to_f32()))
                            .to_le_bytes(),
                    )
                }
            }
            Self::Fp16 => {
                for &x in values {
                    bytes.extend(f16::from_f32(x.clamp(-65504., 65504.)).to_le_bytes())
                }
            }
            Self::Fp8E4M3 | Self::Fp8E5M2 => {
                bytes.extend(values.iter().map(|&x| encode_fp8(x, self == Self::Fp8E4M3)))
            }
            Self::Int8 | Self::Int4 => {
                let max = if self == Self::Int8 { 255. } else { 15. };
                for chunk in values.chunks_exact(group) {
                    // Include zero so constant and one-sided groups also fit.
                    let lo = chunk.iter().copied().fold(0., f32::min);
                    let hi = chunk.iter().copied().fold(0., f32::max);
                    let scale = f16::from_f32(((hi - lo) / max).max(f16::from_bits(1).to_f32()));
                    if !scale.is_finite() {
                        return Err(InvalidLayout);
                    }
                    bytes.extend(scale.to_le_bytes());
                    let scale = scale.to_f32();
                    let zero = (-lo / scale).round_ties_even().min(max);
                    bytes.push(zero as u8);
                    let code = |x: f32| (x / scale + zero).round_ties_even().clamp(0., max) as u8;
                    if self == Self::Int8 {
                        bytes.extend(chunk.iter().copied().map(code))
                    } else {
                        bytes.extend(
                            chunk
                                .as_chunks::<2>()
                                .0
                                .iter()
                                .map(|x| code(x[0]) | code(x[1]) << 4),
                        )
                    }
                }
            }
        }
        Ok(bytes)
    }

    pub fn dequantize(self, bytes: &[u8], group: usize) -> Result<Vec<f32>> {
        let stride = self.group_bytes(group)?;
        if !bytes.len().is_multiple_of(stride) {
            return Err(InvalidLayout);
        }
        let mut out = Vec::with_capacity(
            (bytes.len() / stride)
                .checked_mul(group)
                .ok_or(InvalidLayout)?,
        );
        match self {
            Self::Nvfp4 => {
                for b in bytes.as_chunks::<9>().0 {
                    if b[0] > 126 {
                        return Err(InvalidLayout);
                    }
                    let s = decode_fp8(b[0], true);
                    for &pair in &b[1..] {
                        for u in [pair & 15, pair >> 4] {
                            let a = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][(u & 7) as usize];
                            out.push(if u < 8 { s * a } else { -s * a });
                        }
                    }
                }
            }
            Self::Bf16 | Self::Fp16 => {
                for &word in bytes.as_chunks::<2>().0 {
                    out.push(if self == Self::Bf16 {
                        bf16::from_le_bytes(word).to_f32()
                    } else {
                        f16::from_le_bytes(word).to_f32()
                    });
                }
            }
            Self::Fp8E4M3 | Self::Fp8E5M2 => {
                out.extend(bytes.iter().map(|&b| decode_fp8(b, self == Self::Fp8E4M3)))
            }
            Self::Int8 | Self::Int4 => {
                for part in bytes.chunks_exact(stride) {
                    let scale = f16::from_le_bytes([part[0], part[1]]).to_f32();
                    let zero = part[2];
                    if !scale.is_finite() || scale <= 0. || (self == Self::Int4 && zero > 15) {
                        return Err(InvalidLayout);
                    }
                    let value = |code: u8| (code as f32 - zero as f32) * scale;
                    for &code in &part[3..] {
                        if self == Self::Int8 {
                            out.push(value(code))
                        } else {
                            out.extend([value(code & 15), value(code >> 4)])
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

// Binary FP8 encodings are monotone in magnitude. Round to nearest even
// in the input binade, with fixed spacing below the smallest normal value.
fn encode_fp8(x: f32, e4: bool) -> u8 {
    let (bits, bias, max) = if e4 { (3, 7, 0x7e) } else { (2, 15, 0x7b) };
    let exp = ((x.to_bits() >> 23) & 255) as i32 - 127;
    let bin = exp.max(1 - bias);
    let scaled = x.abs() * 2f32.powi(bits - bin);
    let mag = (((bin + bias - 1) << bits) + scaled.round_ties_even() as i32).min(max);
    (u8::from(x.is_sign_negative()) << 7) | mag as u8
}
fn decode_fp8(code: u8, e4: bool) -> f32 {
    let (bits, bias) = if e4 { (3, 7) } else { (2, 15) };
    let mag = code & 127;
    let exp = (mag >> bits) as i32;
    let frac = (mag & ((1 << bits) - 1)) as f32 / (1 << bits) as f32;
    let val = if mag == 127 || (!e4 && mag > 124) {
        f32::NAN
    } else if !e4 && mag == 124 {
        f32::INFINITY
    } else {
        (if exp == 0 { frac } else { 1. + frac }) * 2f32.powi(exp.max(1) - bias)
    };
    if code >= 128 { -val } else { val }
}
