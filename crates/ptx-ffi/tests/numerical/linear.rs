use super::*;
const NV: u32 = BS_DTYPE_NVFP4;
const MX: u32 = BS_DTYPE_MXFP4;
const F8: u32 = BS_DTYPE_FP8_E4M3;
const MX8: u32 = BS_DTYPE_MXFP8;
const BF: u32 = BS_DTYPE_BF16;

fn e2(x: u8) -> f32 {
    [0., 0.5, 1., 1.5, 2., 3., 4., 6.][(x & 7) as usize] * if x & 8 != 0 { -1. } else { 1. }
}
pub(super) fn e4(x: u8) -> f32 {
    let e = (x >> 3) & 15;
    let v = if e == 0 {
        (x & 7) as f32 / 512.
    } else {
        f32::from(8 + (x & 7)) * 2f32.powi(e as i32 - 10)
    };
    if x & 128 != 0 { -v } else { v }
}
fn mx_scale(x: u8) -> f32 {
    if x == 255 {
        0.
    } else {
        2f64.powi(i32::from(x) - 127) as f32
    }
}

// Independent nearest-even encoder using adjacent representable values.
fn encode(x: f32, fp4: bool) -> u8 {
    let (last, decode, sign): (u8, fn(u8) -> f32, u8) =
        if fp4 { (7, e2, 8) } else { (126, e4, 128) };
    let v = x.abs();
    let (mut lo, mut hi) = (0, last);
    while hi - lo > 1 {
        let mid = (hi + lo) / 2;
        if decode(mid) > v { hi = mid } else { lo = mid }
    }
    let midpoint = (decode(lo) + decode(hi)) * 0.5;
    let code = if v > midpoint || (v == midpoint && hi % 2 == 0) {
        hi
    } else {
        lo
    };
    code | if x.is_sign_negative() { sign } else { 0 }
}
pub(super) fn encode8(x: f32) -> u8 {
    encode(x, false)
}
fn maxabs(row: &[u16]) -> f32 {
    row.iter().map(|&x| f(x).abs()).fold(0., f32::max)
}

#[derive(Default)]
struct Packed {
    codes: Vec<u8>,
    scale: Vec<u8>,
    outer: Vec<f32>,
}
impl Packed {
    fn pack(format: u32, x: &[u16], k: usize) -> Self {
        let mut a = Self::default();
        for row in x.chunks(k) {
            let peak = maxabs(row);
            if format == F8 {
                let scale = (peak / 448.).max(1. / (448. * 512.));
                a.outer.push(scale);
                a.codes
                    .extend(row.iter().map(|&v| encode8(f(v) * scale.recip())));
            } else if format == NV {
                a.outer.push(peak);
                let enc = (1536. / peak).min(f32::MAX);
                let dec = 1. / enc;
                for block in row.chunks(16) {
                    let trial = |den: f32| {
                        let s = encode8((maxabs(block) * (enc * (1. / den))).min(448.));
                        let factor = (1. / (e4(s) * dec)).min(f32::MAX);
                        let mut q = [0u8; 8];
                        let mut error = [0.; 16];
                        for (i, &val) in block.iter().enumerate() {
                            let c = encode(f(val) * factor, true);
                            q[i / 2] |= c << (i % 2 * 4);
                            error[i] = (e2(c) * e4(s) * (peak * (1. / 1536.)) - f(val)).abs();
                        }
                        for n in [8, 4, 2, 1] {
                            for j in 0..n {
                                error[j] = error[2 * j] + error[2 * j + 1];
                            }
                        }
                        (error[0], q, s)
                    };
                    let (six, four) = (trial(6.), trial(4.));
                    let (_, q, s) = if four.0 < six.0 { four } else { six };
                    a.codes.extend(q);
                    a.scale.push(s);
                }
            } else {
                for block in row.chunks(32) {
                    let r = maxabs(block) * if format == MX8 { 1. / 448. } else { 1. / 6. };
                    let b = (f64::from(r).log2().ceil() + 127.).clamp(0., 254.) as u8;
                    a.scale.push(b);
                    let inv = mx_scale(254 - b);
                    if format == MX8 {
                        a.codes.extend(block.iter().map(|&v| encode8(f(v) * inv)));
                    } else {
                        for pair in block.chunks(2) {
                            a.codes.push(
                                encode(f(pair[0]) * inv, true)
                                    | (encode(f(pair[1]) * inv, true) << 4),
                            );
                        }
                    }
                }
            }
        }
        a
    }
    fn unpack(&self, format: u32, i: usize) -> f32 {
        match format {
            NV | MX => {
                let c = e2(self.codes[i / 2] >> (i % 2 * 4));
                c * if format == NV {
                    e4(self.scale[i / 16])
                } else {
                    mx_scale(self.scale[i / 32])
                }
            }
            MX8 => bf(e4(self.codes[i]) * mx_scale(self.scale[i / 32])),
            F8 => e4(self.codes[i]),
            _ => unreachable!(),
        }
    }
    fn weight(format: u32, n: usize, k: usize, seed: u32) -> Self {
        let x = pattern(n * k, seed, 0.75);
        let mut w = Self::pack(format, &x, k);
        if format == NV {
            for (i, a) in w.outer.iter_mut().enumerate() {
                *a = 0.12112041 + (i % 7) as f32 * 0.015625;
            }
            w.codes[..8].copy_from_slice(&[0xf2, 0xc4, 0x8c, 0xd5, 0x03, 0x54, 0x1a, 0x1c]);
            w.scale[0] = 0x75;
        }
        if format == MX8 {
            w.codes[..32].copy_from_slice(&[
                0x73, 0x61, 0x69, 0x6d, 0x6e, 0x62, 0xf1, 0xe6, 0x70, 0xf8, 0xe2, 0xdb, 0xdc, 0x62,
                0x69, 0x54, 0x5d, 0x5d, 0xf1, 0x70, 0xe1, 0x64, 0x70, 0xca, 0x59, 0xdf, 0xf4, 0xea,
                0xe4, 0x72, 0xf0, 0xcf,
            ]);
            w.scale[0] = 115;
        }
        if format == MX8 || format == MX {
            w.scale[3] = 0;
            w.scale[4] = 255;
        }
        w
    }
    fn reference(
        &self,
        format: u32,
        x: &Packed,
        expert: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Vec<f32> {
        let mut results = vec![0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut sum = 0f64;
                for j in 0..k {
                    sum += f64::from(self.unpack(format, (expert * n + c) * k + j))
                        * f64::from(x.unpack(format, r * k + j));
                }
                results[r * n + c] = match format {
                    NV => sum as f32 * ((x.outer[r] * self.outer[expert]) * (1. / (1536. * 2688.))),
                    F8 => sum as f32 * x.outer[r] * self.outer[c],
                    _ => sum as f32,
                }
            }
        }
        results
    }
}

struct Weight<'a> {
    codes: DeviceBuffer<'a>,
    scales: Option<DeviceBuffer<'a>>,
    outer: Option<DeviceBuffer<'a>>,
    nv: bs_nvfp4_scales_t,
}
impl<'a> Weight<'a> {
    fn new(rt: &'a Runtime, w: &Packed) -> Self {
        Self::on(rt, 0, w)
    }
    fn on(rt: &'a Runtime, device: i32, w: &Packed) -> Self {
        let codes = upload_on(rt, device, &w.codes);
        let scales = (!w.scale.is_empty()).then(|| upload_on(rt, device, &w.scale));
        let outer = (!w.outer.is_empty()).then(|| upload_on(rt, device, &w.outer));
        let nv = bs_nvfp4_scales_t {
            blocks: scales.as_ref().map_or(null(), |b| b.as_ptr().cast()),
            amax: outer.as_ref().map_or(null(), |b| b.as_ptr().cast()),
            denominator: 2688.,
        };
        Self {
            codes,
            scales,
            outer,
            nv,
        }
    }
    fn tensor(&self, format: u32, shape: &[usize]) -> bs_tensor_t {
        let mut w = desc(&self.codes, format, shape);
        w.scales = match format {
            NV => std::ptr::from_ref(&self.nv).cast(),
            F8 => self.outer.as_ref().unwrap().as_ptr(),
            _ => self.scales.as_ref().unwrap().as_ptr(),
        };
        w
    }
}

#[test]
fn quantized_matmul_and_packing() {
    for device in [0, 1] {
        check_quantized(device);
    }
}
fn check_quantized(device: i32) {
    let rt = Runtime::new(&[device]).unwrap();
    let s = rt.stream(device).unwrap();
    for fmt in [NV, MX8, F8, MX] {
        for (m, n, k) in [
            (1, 32, 2304),
            (4, 32, 1152),
            (8, 32, 256),
            (9, 32, 128),
            (16, 32, 128),
            (64, 32, 256),
            (3, 13, 96),
        ] {
            let mut x = pattern(m * k, 141, 2.);
            if m > 1 {
                x[k..2 * k].fill(0);
            }
            for (i, v) in x.iter_mut().enumerate().take(16) {
                *v = bits((i as f32 - 8.) / 1024.);
            }
            let w = Packed::weight(fmt, n, k, 12);
            let packed = Packed::pack(fmt, &x, k);
            let xd = upload_on(&rt, device, &x);
            let c = rt.alloc(device, packed.codes.len()).unwrap();
            let b = rt.alloc(device, packed.scale.len().max(1)).unwrap();
            let o = rt.alloc(device, m * 4).unwrap();
            unsafe {
                check(bs_quantize(
                    fmt,
                    xd.as_ptr(),
                    c.as_ptr().cast(),
                    b.as_ptr().cast(),
                    o.as_ptr().cast(),
                    null(),
                    0,
                    m as i32,
                    k as i32,
                    s.as_raw(),
                ))
                .unwrap();
            }
            let got = read::<u8>(&s, &c);
            let mismatch = got.iter().zip(&packed.codes).position(|(x, y)| x != y);
            assert!(mismatch.is_none(), "format {fmt} m {m} code {mismatch:?}");
            if !packed.scale.is_empty() {
                assert_eq!(read::<u8>(&s, &b), packed.scale);
            }
            if !packed.outer.is_empty() {
                assert_eq!(read::<f32>(&s, &o), packed.outer);
            }
            let wd = Weight::on(&rt, device, &w);
            let out = rt.alloc(device, m * n * 4).unwrap();
            let run = || unsafe {
                let op = if device == 1 {
                    bs_linear_dispatch
                } else if m <= 16 {
                    bs_gemv
                } else {
                    bs_gemm
                };
                check(op(
                    rt.as_raw(),
                    &wd.tensor(fmt, &[n, k]),
                    &desc(&xd, BF, &[m, k]),
                    &mut desc(&out, BS_DTYPE_F32, &[m, n]),
                    s.as_raw(),
                ))
            };
            run().unwrap();
            let expected = w.reference(fmt, &packed, 0, m, n, k);
            let metrics = compare(&read::<f32>(&s, &out), &expected, 0.0001);
            eprintln!("linear {fmt} {m} {metrics:?}");
            if m == 4 {
                let graph = s.capture(run).unwrap();
                unsafe {
                    graph.launch(&s).unwrap();
                }
                compare(&read::<f32>(&s, &out), &expected, 0.0001);
            }
        }
    }
}

#[test]
fn ue8m0_edge_and_ptpc_weight() {
    let rt = Runtime::new(&[0]).unwrap();
    let s = rt.stream(0).unwrap();
    for fmt in [MX, MX8] {
        let mut w = Packed::weight(fmt, 16, 64, 9);
        w.scale.fill(255);
        w.scale[0] = 0;
        w.scale[3] = 0;
        w.codes.fill(if fmt == MX { 0x22 } else { 0x38 });
        let wd = Weight::new(&rt, &w);
        let x = upload(&rt, &[bits(1.); 64]);
        let out = alloc::<f32>(&rt, 16);
        unsafe {
            check(bs_gemv(
                rt.as_raw(),
                &wd.tensor(fmt, &[16, 64]),
                &desc(&x, BF, &[1, 64]),
                &mut desc(&out, BS_DTYPE_F32, &[1, 16]),
                s.as_raw(),
            ))
            .unwrap();
        }
        let mut expected = vec![0.; 16];
        expected[..2].fill(mx_scale(0) * 32.);
        assert_eq!(read::<f32>(&s, &out), expected, "edge {fmt}");
    }
    let mut w = pattern(128, 117, 0.125);
    w[64..].fill(0);
    let wd = upload(&rt, &w);
    let maxima = upload(&rt, &[0.5f32, 0.]);
    let codes = alloc::<u8>(&rt, 128);
    let scales = alloc::<f32>(&rt, 2);
    unsafe {
        check(bs_quantize(
            F8,
            wd.as_ptr(),
            codes.as_ptr().cast(),
            null_mut(),
            scales.as_ptr().cast(),
            maxima.as_ptr().cast(),
            1,
            2,
            64,
            s.as_raw(),
        ))
        .unwrap();
    }
    let scale = [0.5 / 448., 1. / (448. * 512.)];
    assert_eq!(read::<f32>(&s, &scales), scale);
    let reference: Vec<_> = w
        .iter()
        .enumerate()
        .map(|(i, &v)| encode8(f(v) / scale[i / 64]))
        .collect();
    assert_eq!(read::<u8>(&s, &codes), reference);
}

#[test]
fn dense_decode_and_lt() {
    for device in [0, 1] {
        check_dense(device);
    }
}
fn check_dense(device: i32) {
    let rt = Runtime::new(&[device]).unwrap();
    let s = rt.stream(device).unwrap();
    for m in [1, 4, 8, 16, 64] {
        let (n, k) = (32, 2304);
        let x = pattern(m * k, 135, 0.25);
        let w = pattern(n * k, 137, 0.25);
        let (xd, wd) = (upload_on(&rt, device, &x), upload_on(&rt, device, &w));
        let mut reference = vec![];
        for a in x.chunks(k) {
            for b in w.chunks(k) {
                reference.push(
                    a.iter()
                        .zip(b)
                        .map(|(&i, &j)| f64::from(f(i) * f(j)))
                        .sum::<f64>() as f32,
                );
            }
        }
        for dtype in [BF, BS_DTYPE_F32] {
            let out = rt
                .alloc(device, n * m * if dtype == BF { 2 } else { 4 })
                .unwrap();
            unsafe {
                check(bs_linear_dispatch(
                    rt.as_raw(),
                    &desc(&wd, BF, &[n, k]),
                    &desc(&xd, BF, &[m, k]),
                    &mut desc(&out, dtype, &[m, n]),
                    s.as_raw(),
                ))
                .unwrap();
            }
            if dtype == BF {
                check_bf(&s, &out, &reference)
            } else {
                compare(&read::<f32>(&s, &out), &reference, 0.00001);
            }
        }
    }
}

fn situ(g: f32, u: f32, gamma: f32) -> f32 {
    bf(4. * (g / 4.).tanh() * (1. / (1. + (-g).exp())) * (25. * (u / 25.).tanh()) * gamma)
}

#[test]
fn router_bias_ties_and_situ() {
    let rt = Runtime::new(&[0]).unwrap();
    let s = rt.stream(0).unwrap();
    let mut logits = vec![0f32; 384];
    logits[128..256].fill(-99.);
    for i in 0..128 {
        logits[256 + i] = (i as f32 - 64.) / 10.;
    }
    let mut bias = vec![0f32; 128];
    bias[50] = 2.;
    bias[51] = 1.;
    let ld = upload(&rt, &logits);
    let bd = upload(&rt, &bias);
    let ids = alloc::<i32>(&rt, 24);
    let gamma = alloc::<f32>(&rt, 24);
    unsafe {
        check(bs_route(
            ld.as_ptr().cast(),
            bd.as_ptr().cast(),
            ids.as_ptr().cast(),
            gamma.as_ptr().cast(),
            3,
            s.as_raw(),
        ))
        .unwrap();
    }
    let got = read::<i32>(&s, &ids);
    let weights = read::<f32>(&s, &gamma);
    for (r, row) in logits.chunks(128).enumerate() {
        let mut order: Vec<_> = (0..128).collect();
        let prob = |i: usize| 1f64 / (1. + (-f64::from(row[i])).exp());
        let score = |i: usize| prob(i) + f64::from(bias[i]);
        order.sort_by(|&a, &b| score(b).total_cmp(&score(a)));
        let z: f64 = order[..8].iter().map(|&i| prob(i)).sum();
        for j in 0..8 {
            assert_eq!(got[8 * r + j], order[j] as i32);
            assert!((weights[8 * r + j] - ((8. * prob(order[j]) / z) as f32)).abs() < 1e-5);
        }
    }
    let pairs = pattern(2 * 24 * 128, 4, 35.);
    let input = upload(&rt, &pairs);
    let out = alloc::<u16>(&rt, 24 * 128);
    unsafe {
        check(bs_situ(
            input.as_ptr(),
            gamma.as_ptr().cast(),
            out.as_ptr(),
            24,
            128,
            s.as_raw(),
        ))
        .unwrap();
    }
    let expected: Vec<_> = pairs
        .chunks(2)
        .enumerate()
        .map(|(i, v)| situ(f(v[0]), f(v[1]), weights[i / 128]))
        .collect();
    check_bf(&s, &out, &expected);
}

#[test]
fn expert_gather_quantize_and_combine() {
    let rt = Runtime::new(&[0]).unwrap();
    let s = rt.stream(0).unwrap();
    let (m, k, h, e) = (3, 128, 64, 8);
    let x = pattern(m * k, 103, 1.);
    let xd = upload(&rt, &x);
    let ids: Vec<i32> = vec![
        7, 0, 8, 4, 3, 1, 5, 2, 5, 7, 4, 3, 2, 0, 1, 6, 8, 9, 10, 11, 12, 13, 14, 15,
    ];
    let gamma: Vec<f32> = (0..24).map(|i| 0.125 + (i % 8) as f32 * 0.25).collect();
    let (id, gd) = (upload(&rt, &ids), upload(&rt, &gamma));
    for format in [NV, MX8] {
        let up = Packed::weight(format, e * 2 * h, k, 11);
        let down = Packed::weight(format, e * k, h, 13);
        let a = Weight::new(&rt, &up);
        let b = Weight::new(&rt, &down);
        let w = [
            a.tensor(format, &[e, 2 * h, k]),
            b.tensor(format, &[e, k, h]),
        ];
        let out = alloc::<u16>(&rt, m * k);
        let run = || unsafe {
            check(bs_moe(
                rt.as_raw(),
                &desc(&xd, BF, &[m, k]),
                w.as_ptr(),
                id.as_ptr().cast(),
                gd.as_ptr().cast(),
                8,
                &mut desc(&out, BF, &[m, k]),
                s.as_raw(),
            ))
        };
        run().unwrap();
        let mut expected = vec![0.; m * k];
        for r in 0..m {
            let input = Packed::pack(format, &x[r * k..(r + 1) * k], k);
            for j in 8 * r..8 * r + 8 {
                let expert = ids[j] as usize;
                if expert >= e {
                    continue;
                }
                let pairs = up.reference(format, &input, expert, 1, 2 * h, k);
                let z: Vec<_> = pairs
                    .chunks(2)
                    .map(|v| bits(situ(bf(v[0]), bf(v[1]), gamma[j])))
                    .collect();
                let act = Packed::pack(format, &z, h);
                let contrib = down.reference(format, &act, expert, 1, k, h);
                for i in 0..k {
                    expected[r * k + i] += bf(contrib[i]);
                }
            }
        }
        check_bf(&s, &out, &expected);
        let graph = s.capture(run).unwrap();
        unsafe {
            graph.launch(&s).unwrap();
        }
        check_bf(&s, &out, &expected);
    }
}

// Exercise full model-width tiles with a closed-form dot product on every
// output. Report wall time including graph submission, after warming L2.
#[test]
fn model_width_replay() {
    use std::time::Instant;
    let rt = Runtime::new(&[0]).unwrap();
    let s = rt.stream(0).unwrap();
    for (format, n, k) in [
        (BF, 2304, 2304),
        (NV, 2304, 2304),
        (MX8, 2304, 2304),
        (F8, 6912, 2304),
        (MX, 768, 4096),
    ] {
        let mut w = Packed::default();
        let value = match format {
            BF => {
                w.codes = bits(0.125).to_ne_bytes().repeat(n * k);
                0.125
            }
            F8 => {
                w.codes = vec![encode8(1.); n * k];
                w.outer = vec![0.125; n];
                0.125
            }
            NV => {
                w.codes = vec![0x22; n * k / 2];
                w.scale = vec![encode8(128.); n * k / 16];
                w.outer = vec![0.125];
                128. * 0.125 / 2688.
            }
            MX8 | MX => {
                w.codes = if format == MX8 {
                    vec![encode8(1.); n * k]
                } else {
                    vec![0x22; n * k / 2]
                };
                w.scale = vec![124; n * k / 32];
                0.125
            }
            _ => unreachable!(),
        };
        let wd = Weight::new(&rt, &w);
        let weights = if format == BF {
            desc(&wd.codes, BF, &[n, k])
        } else {
            wd.tensor(format, &[n, k])
        };
        for m in [1, 8, 64] {
            let x = upload(&rt, &vec![bits(1.); m * k]);
            let y = alloc::<f32>(&rt, m * n);
            let run = || unsafe {
                check(bs_gemm(
                    rt.as_raw(),
                    &weights,
                    &desc(&x, BF, &[m, k]),
                    &mut desc(&y, BS_DTYPE_F32, &[m, n]),
                    s.as_raw(),
                ))
            };
            run().unwrap();
            s.sync().unwrap();
            let graph = s.capture(run).unwrap();
            let replay = |iterations| {
                for _ in 0..iterations {
                    unsafe {
                        graph.launch(&s).unwrap();
                    }
                }
                s.sync().unwrap();
            };
            replay(10);
            let start = Instant::now();
            replay(100);
            let us = start.elapsed().as_secs_f64() * 1e4;
            eprintln!("format {format} M={m} N={n} K={k} warm replay {us:.3} us");
            let expected = value * k as f32;
            for v in read::<f32>(&s, &y) {
                assert!((v - expected).abs() < expected * 1e-6);
            }
        }
    }
}
