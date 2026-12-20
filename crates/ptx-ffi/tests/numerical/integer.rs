use super::*;
use ptx_kv::KvDtype::Fp16;

fn fp16(x: &[f32]) -> Vec<u8> {
    Fp16.quantize(x, 1).unwrap()
}

fn nibbles(x: &[u8]) -> Vec<u8> {
    x.chunks(2)
        .map(|p| p[0] | p.get(1).copied().unwrap_or(0) << 4)
        .collect()
}

// Construct both the GGML blocks and their dense reference from independent
// logical codes. In particular, all six bits of each Q4_K coefficient vary.
fn gguf(fmt: u32, codes: &[u8]) -> (Vec<u8>, Vec<f32>) {
    let mut buf = vec![];
    let mut w = vec![];
    let block = if fmt == BS_DTYPE_Q4_K { 256 } else { 32 };
    for (i, b) in codes.chunks_exact(block).enumerate() {
        let d = ((i % 7 + 1) as f32) / 128. * if i % 2 == 0 { 1. } else { -1. };
        buf.extend(fp16(&[d]));
        match fmt {
            BS_DTYPE_Q8_0 => {
                buf.extend_from_slice(b);
                w.extend(b.iter().map(|&x| f32::from(x as i8) * d));
            }
            BS_DTYPE_Q4_0 => {
                buf.extend((0..16).map(|j| (b[j] & 15) | (b[j + 16] << 4)));
                w.extend(b.iter().map(|&x| (f32::from(x & 15) - 8.) * d));
            }
            _ => {
                let dm = 1. / 64.;
                buf.extend(fp16(&[dm]));
                let mut packed = [0u8; 12];
                for (g, chunk) in b.chunks(32).enumerate() {
                    let a = (i * 43 + g * 17 + 9) as u8 & 63;
                    let z = (i * 29 + g * 39 + 15) as u8 & 63;
                    if g < 4 {
                        packed[g] = a;
                        packed[g + 4] = z;
                    } else {
                        packed[g - 4] |= (a >> 4) << 6;
                        packed[g] |= (z >> 4) << 6;
                        packed[g + 4] = (a & 15) | (z << 4);
                    }
                    w.extend(
                        chunk
                            .iter()
                            .map(|&q| d * f32::from(a) * f32::from(q & 15) - dm * f32::from(z)),
                    );
                }
                buf.extend(packed);
                for pair in b.chunks(64) {
                    buf.extend((0..32).map(|j| (pair[j] & 15) | (pair[j + 32] << 4)));
                }
            }
        }
    }
    (buf, w)
}

fn run(rt: &Runtime, device: i32, fmt: u32, zero_bits: u32, n: usize, k: usize) -> f64 {
    let s = rt.stream(device).unwrap();
    let group = 32;
    let mut seed = 78u32;
    let codes: Vec<_> = (0..n * k)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        })
        .collect();
    let ch: Vec<_> = (0..n).map(|i| (i % 11 + 1) as f32 / 137.).collect();
    let groups = n * k / group;
    let scales: Vec<_> = (0..groups).map(|i| (i % 13 + 1) as f32 / 64.).collect();
    let zeros: Vec<_> = (0..groups).map(|i| (i * 5 + 2) as u8 & 15).collect();
    let zero = |i: usize| match zero_bits {
        4 => f32::from(zeros[i]),
        16 => f32::from(zeros[i]) + 0.25,
        _ => 8.,
    };
    let (raw, w) = match fmt {
        BS_DTYPE_F16 | BS_DTYPE_F32 => {
            let values: Vec<_> = pattern(n * k, 223, 0.7).into_iter().map(f).collect();
            if fmt == BS_DTYPE_F16 {
                let bytes = fp16(&values);
                let values = Fp16.dequantize(&bytes, 1).unwrap();
                (bytes, values)
            } else {
                (
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    values,
                )
            }
        }
        BS_DTYPE_INT8_W8A8 | BS_DTYPE_INT8_W8A16 => {
            let w = codes
                .iter()
                .enumerate()
                .map(|(i, &x)| f32::from(x as i8) * ch[i / k])
                .collect();
            (codes, w)
        }
        BS_DTYPE_INT4_AWQ | BS_DTYPE_INT4_GPTQ => {
            let codes = codes.iter().map(|c| c & 15).collect::<Vec<_>>();
            let w = codes
                .iter()
                .enumerate()
                .map(|(i, &x)| (f32::from(x) - zero(i / group)) * scales[i / group])
                .collect();
            (nibbles(&codes), w)
        }
        _ => gguf(fmt, &codes),
    };
    let wd = upload_on(rt, device, &raw);
    let cd = upload_on(rt, device, &ch);
    let sd = upload_on(rt, device, &fp16(&scales));
    let zd = upload_on(
        rt,
        device,
        &if zero_bits == 4 {
            nibbles(&zeros)
        } else {
            fp16(&(0..groups).map(zero).collect::<Vec<_>>())
        },
    );
    let affine = bs_int4_scales_t {
        scales: sd.as_ptr().cast(),
        zeros: if zero_bits == 0 { null() } else { zd.as_ptr() },
        zero_bits,
        packing: BS_INT4_ROW,
    };
    let mut weight = desc(&wd, fmt, &[n, k]);
    match fmt {
        BS_DTYPE_INT8_W8A8 | BS_DTYPE_INT8_W8A16 => weight.scales = cd.as_ptr(),
        BS_DTYPE_INT4_AWQ | BS_DTYPE_INT4_GPTQ => {
            weight.scales = std::ptr::from_ref(&affine).cast();
            weight.block_elements = group as u32;
        }
        BS_DTYPE_Q4_K => weight.block_elements = 256,
        BS_DTYPE_Q4_0 | BS_DTYPE_Q8_0 => weight.block_elements = 32,
        _ => {}
    }
    let mut min_cos = 1f64;
    for m in [1, 3, 8, 16, 17, 35] {
        let mut x = pattern(m * k, 146, 1.125);
        if m > 1 {
            x[k..2 * k].fill(0);
        }
        let mut values: Vec<_> = x.iter().copied().map(f).collect();
        let (xd, dtype) = if m % 2 == 0 || m == 1 {
            let half = fp16(&values);
            values = Fp16.dequantize(&half, 1).unwrap();
            (upload_on(rt, device, &half), BS_DTYPE_F16)
        } else {
            (upload_on(rt, device, &x), BS_DTYPE_BF16)
        };
        let out = rt.alloc(device, m * n * 4).unwrap();
        let launch = |weight: &bs_tensor_t| unsafe {
            bs_linear_dispatch(
                rt.as_raw(),
                weight,
                &desc(&xd, dtype, &[m, k]),
                &mut desc(&out, BS_DTYPE_F32, &[m, n]),
                s.as_raw(),
            )
        };
        if m == 1 {
            let mut truncated = weight;
            truncated.bytes -= 1;
            assert_eq!(launch(&truncated), BS_INVALID_ARGUMENT);
        }
        check(launch(&weight)).unwrap();
        let got = read::<f32>(&s, &out);
        let reference = |values: &[f32]| {
            let mut out = Vec::new();
            for row in values.chunks(k) {
                for col in w.chunks(k) {
                    out.push(
                        row.iter()
                            .zip(col)
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum::<f64>() as f32,
                    );
                }
            }
            out
        };
        if fmt == BS_DTYPE_INT8_W8A8 {
            let (cos, _) = compare(&got, &reference(&values), 0.02);
            min_cos = min_cos.min(cos);
            for row in values.chunks_mut(k) {
                let scale = row.iter().map(|x| x.abs()).fold(0., f32::max) / 127.;
                if scale != 0. {
                    for x in row {
                        *x = (*x / scale).round_ties_even() * scale;
                    }
                }
            }
        }
        let (cos, _) = compare(&got, &reference(&values), 0.00005);
        min_cos = min_cos.min(cos);
    }
    min_cos
}

#[test]
fn unified_precision_both_devices() {
    let rt = Runtime::new(&[0, 1]).unwrap();
    for device in [0, 1] {
        for fmt in [
            BS_DTYPE_F16,
            BS_DTYPE_F32,
            BS_DTYPE_INT8_W8A8,
            BS_DTYPE_INT8_W8A16,
            BS_DTYPE_Q8_0,
            BS_DTYPE_INT4_AWQ,
            BS_DTYPE_INT4_GPTQ,
            BS_DTYPE_Q4_0,
            BS_DTYPE_Q4_K,
        ] {
            let mut worst = run(&rt, device, fmt, 4, 16, 512);
            if matches!(fmt, BS_DTYPE_INT4_AWQ | BS_DTYPE_INT4_GPTQ) {
                for bits in [0, 16] {
                    worst = worst.min(run(&rt, device, fmt, bits, 13, 96));
                }
            }
            if matches!(fmt, BS_DTYPE_F16 | BS_DTYPE_INT8_W8A8) {
                worst = worst.min(run(&rt, device, fmt, 0, 17, 129));
            }
            eprintln!("device {device} format {fmt} minimum cosine {worst:.10}");
        }
    }
}

// Build packed words from the logical checkpoint axes. AWQ permutes
// output columns inside a word, GPTQ packs eight consecutive inputs.
#[test]
fn native_awq_and_gptq_words() {
    let rt = Runtime::new(&[0, 1]).unwrap();
    let (m, n, k, group) = (17, 24, 128, 64);
    let x = pattern(m * k, 324, 0.875);
    let code = |a: usize, b: usize| ((a * 11 + b * 7 + a * b / 3) % 16) as u8;
    let zero = |a: usize, g: usize| ((a * 5 + g * 3) % 15 + 1) as u8;
    let scale = |a: usize, g: usize| ((a * 3 + g * 5) % 7 + 1) as f32 / 32.;
    let mut reference = Vec::new();
    for row in x.chunks(k) {
        for col in 0..n {
            reference.push(
                row.iter()
                    .enumerate()
                    .map(|(j, &v)| {
                        let w = f64::from(code(col, j)) - f64::from(zero(col, j / group));
                        w * f64::from(scale(col, j / group)) * f64::from(f(v))
                    })
                    .sum::<f64>() as f32,
            );
        }
    }
    for device in [0, 1] {
        let s = rt.stream(device).unwrap();
        let input = upload_on(&rt, device, &x);
        let out = rt.alloc(device, n * m * 4).unwrap();
        for (fmt, packing) in [
            (BS_DTYPE_INT4_AWQ, BS_INT4_NATIVE),
            (BS_DTYPE_INT4_GPTQ, BS_INT4_NATIVE),
            (BS_DTYPE_INT4_GPTQ, BS_INT4_GPTQ_V1),
        ] {
            let awq = fmt == BS_DTYPE_INT4_AWQ;
            let order = if awq {
                [0, 2, 4, 6, 1, 3, 5, 7]
            } else {
                [0, 1, 2, 3, 4, 5, 6, 7]
            };
            let mut packed = Vec::new();
            for word in 0..n * k / 8 {
                for j in order {
                    packed.push(if awq {
                        code(word % (n / 8) * 8 + j, word / (n / 8))
                    } else {
                        code(word % n, word / n * 8 + j)
                    });
                }
            }
            let mut scales = Vec::new();
            let mut zeros = Vec::new();
            for g in 0..k / group {
                scales.extend((0..n).map(|col| scale(col, g)));
                for base in (0..n).step_by(8) {
                    for j in order {
                        zeros.push(zero(base + j, g) - u8::from(packing == BS_INT4_GPTQ_V1));
                    }
                }
            }
            let w = upload_on(&rt, device, &nibbles(&packed));
            let z = upload_on(&rt, device, &nibbles(&zeros));
            let scale = upload_on(&rt, device, &fp16(&scales));
            let meta = bs_int4_scales_t {
                scales: scale.as_ptr().cast(),
                zeros: z.as_ptr(),
                zero_bits: 4,
                packing,
            };
            let mut wd = desc(&w, fmt, &[n, k]);
            wd.block_elements = group as u32;
            wd.scales = std::ptr::from_ref(&meta).cast();
            for rows in [1, 16, m] {
                unsafe {
                    check(bs_linear_dispatch(
                        rt.as_raw(),
                        &wd,
                        &desc(&input, BS_DTYPE_BF16, &[rows, k]),
                        &mut desc(&out, BS_DTYPE_F32, &[rows, n]),
                        s.as_raw(),
                    ))
                    .unwrap();
                }
                compare(
                    &read::<f32>(&s, &out)[..rows * n],
                    &reference[..rows * n],
                    0.00001,
                );
            }
        }
    }
}
