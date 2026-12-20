use super::*;
use ptx_kv::{KvCompressionConfig, KvDtype, KvDtype::*};

const D: usize = 128;
const HEADS: usize = 2;
const WIDTH: usize = HEADS * D;
const Q: usize = HEADS * 2;
const TABLE: [i32; 9] = [4, 3, 8, 2, 0, 6, 1, 5, 7];
const TYPES: [KvDtype; 7] = [Bf16, Fp16, Fp8E4M3, Fp8E5M2, Int8, Int4, Nvfp4];

fn data(n: usize, mut seed: u32) -> Vec<f32> {
    let mut result: Vec<_> = (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32 as f32) * (1.75 / (1u64 << 31) as f32)
        })
        .collect();
    result[..128].fill(-0.);
    result[128..256].fill(0.625);
    result[256..384].fill(-0.875);
    result[384..392].copy_from_slice(&[
        0.,
        -0.,
        1. / 1024.,
        -1. / 65536.,
        1.125,
        -1.0625,
        1.375,
        1.1875,
    ]);
    result
}

fn reference(q: &[u16], k: &[f32], v: &[f32], window: usize) -> Vec<f32> {
    let tokens = k.len() / WIDTH;
    let mut out = Vec::new();
    for (i, query) in q.as_chunks::<D>().0.iter().enumerate() {
        let h = (i % Q) * HEADS / Q;
        let end = tokens - q.len() / (Q * D) + i / Q + 1;
        let start = if window == 0 {
            0
        } else {
            end.saturating_sub(window)
        };
        let mut scores = Vec::new();
        for t in start..end {
            let base = t * WIDTH + h * D;
            let dot = query
                .iter()
                .zip(&k[base..])
                .map(|(&x, &y)| f64::from(f(x)) * f64::from(y))
                .sum::<f64>();
            scores.push(dot / (D as f64).sqrt());
        }
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut total = 0.;
        let mut row = [0.; D];
        for (t, score) in (start..end).zip(scores) {
            let weight = (score - max).exp();
            total += weight;
            for (val, &y) in row.iter_mut().zip(&v[t * WIDTH + h * D..]) {
                *val += weight * f64::from(y);
            }
        }
        out.extend(row.map(|x| (x / total) as f32));
    }
    out
}

#[test]
fn split_cache_49_pairs_both_gpus() {
    let rt = Runtime::new(&[0, 1]).unwrap();
    let tokens = TABLE.len() * 16;
    let keys = data(tokens * WIDTH, 312);
    let values = data(tokens * WIDTH, 402);
    for dev in [0, 1] {
        let stream = rt.stream(dev).unwrap();
        let table = upload_on(&rt, dev, &TABLE);
        let error = upload_on(&rt, dev, &[0i32]);
        let mut min_cos = 1f64;
        for &k_dtype in &TYPES {
            for &v_dtype in &TYPES {
                let cfg = KvCompressionConfig {
                    swa_k_dtype: None,
                    swa_v_dtype: None,
                    k_dtype,
                    v_dtype,
                    k_group_size: 32,
                    v_group_size: 64,
                    block_tokens: 16,
                };
                let layout = cfg.layout(HEADS, D).unwrap();
                let cache = rt
                    .alloc(dev, layout.bytes_per_block() * TABLE.len())
                    .unwrap();
                let c = bs_kv_cache_t {
                    config: cfg.try_into().unwrap(),
                    device: dev,
                    total_heads: HEADS as i32,
                    first_head: 0,
                    kv_heads: HEADS as i32,
                    pages: TABLE.len() as u32,
                    bytes: cache.bytes() as u64,
                    data: cache.as_ptr().cast(),
                    table: table.as_ptr().cast(),
                    error: error.as_ptr().cast(),
                };
                for (start, end) in [(0, 135), (135, 143), (143, 144)] {
                    let dims = [end - start, HEADS, D];
                    let k = upload_on(&rt, dev, &keys[start * WIDTH..end * WIDTH]);
                    let v = upload_on(&rt, dev, &values[start * WIDTH..end * WIDTH]);
                    unsafe {
                        check(bs_kv_append(
                            rt.as_raw(),
                            &c,
                            &desc(&k, BS_DTYPE_F32, &dims),
                            &desc(&v, BS_DTYPE_F32, &dims),
                            start as u32,
                            stream.as_raw(),
                        ))
                        .unwrap();
                    }
                    stream.sync().unwrap();
                }
                assert_eq!(read::<i32>(&stream, &error), [0]);
                let gpu = read::<u8>(&stream, &cache);
                let (mut k, mut v) = (Vec::new(), Vec::new());
                for (page, &physical) in TABLE.iter().enumerate() {
                    let range = page * WIDTH * 16..(page + 1) * WIDTH * 16;
                    let cpu = layout
                        .quantize_block(&keys[range.clone()], &values[range])
                        .unwrap();
                    let offset = physical as usize * layout.bytes_per_block();
                    let mismatch = cpu
                        .iter()
                        .zip(&gpu[offset..])
                        .enumerate()
                        .find(|(_, (a, b))| a != b);
                    assert!(
                        mismatch.is_none(),
                        "device {dev} {cfg:?} page {page} {mismatch:?}"
                    );
                    let (kk, vv) = layout.dequantize_block(&cpu).unwrap();
                    k.extend(kk);
                    v.extend(vv);
                }
                for (m, window) in [(1, 0), (8, 19), (17, 0), (9, 11)] {
                    let query = pattern(m * D * Q, 567, 1.);
                    let q = upload_on(&rt, dev, &query);
                    let o = rt.alloc(dev, query.len() * 2).unwrap();
                    let dims = [m, Q, D];
                    unsafe {
                        check(bs_paged_attention(
                            rt.as_raw(),
                            &c,
                            &desc(&q, BS_DTYPE_BF16, &dims),
                            tokens as u32,
                            window as u32,
                            &mut desc(&o, BS_DTYPE_BF16, &dims),
                            stream.as_raw(),
                        ))
                        .unwrap();
                    }
                    let expected = reference(&query, &k, &v, window);
                    let got = read::<u16>(&stream, &o)
                        .into_iter()
                        .map(f)
                        .collect::<Vec<_>>();
                    let (cos, _) = compare(&got, &expected, 0.005);
                    min_cos = min_cos.min(cos);
                }
            }
        }
        eprintln!(
            "device {dev}, 49 split pairs, all bytes exact, minimum attention cosine {min_cos:.10}"
        );
    }
}

#[test]
fn split_groups_unaligned_and_invalid_inputs() {
    let rt = Runtime::new(&[0]).unwrap();
    let s = rt.stream(0).unwrap();
    let table = upload(&rt, &[0i32]);
    let error = upload(&rt, &[0i32]);
    let mut x = data(4 * D, 77);
    x[0..6].copy_from_slice(&[-0., 1e-13, -1e-9, 0.125, 0.375, 0.625]);
    let mut data = upload(&rt, &x);
    for group in [1, 2, 4, 8, 16, 32, 64, 128] {
        let cfg = KvCompressionConfig {
            swa_k_dtype: None,
            swa_v_dtype: None,
            k_dtype: Int8,
            v_dtype: Int4,
            k_group_size: group,
            v_group_size: (128 / group).max(2),
            block_tokens: 4,
        };
        let layout = cfg.layout(1, D).unwrap();
        let buf = alloc::<u8>(&rt, layout.bytes_per_block());
        let mut c = bs_kv_cache_t {
            config: cfg.try_into().unwrap(),
            device: 0,
            total_heads: 1,
            first_head: 0,
            kv_heads: 1,
            pages: 1,
            bytes: buf.bytes() as u64,
            data: buf.as_ptr().cast(),
            table: table.as_ptr().cast(),
            error: error.as_ptr().cast(),
        };
        let append = |c: &bs_kv_cache_t, data: &DeviceBuffer| unsafe {
            let t = desc(data, BS_DTYPE_F32, &[4, 1, D]);
            bs_kv_append(rt.as_raw(), c, &t, &t, 0, s.as_raw())
        };
        check(append(&c, &data)).unwrap();
        assert_eq!(read::<u8>(&s, &buf), layout.quantize_block(&x, &x).unwrap());
        assert_eq!(read::<i32>(&s, &error), [0]);
        c.bytes -= 1;
        assert_eq!(append(&c, &data), BS_INVALID_ARGUMENT);
        c.bytes += 1;
        if group == 128 {
            x[0] = f32::MAX;
            x[1] = f32::NAN;
            data = upload(&rt, &x);
            check(append(&c, &data)).unwrap();
            assert_eq!(read::<i32>(&s, &error), [BS_INVALID_ARGUMENT]);
        }
    }
}

#[test]
fn nvfp4_rejects_nonfinite_lanes() {
    let rt = Runtime::new(&[0]).unwrap();
    let stream = rt.stream(0).unwrap();
    let table = upload(&rt, &[0i32]);
    let cfg = KvCompressionConfig {
        k_dtype: Nvfp4,
        v_dtype: Nvfp4,
        block_tokens: 4,
        ..Default::default()
    };
    let buf = alloc::<u8>(&rt, cfg.layout(1, D).unwrap().bytes_per_block());
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let error = upload(&rt, &[0i32]);
        let mut x = vec![0.5f32; D];
        x[7] = invalid;
        let data = upload(&rt, &x);
        let c = bs_kv_cache_t {
            config: cfg.try_into().unwrap(),
            device: 0,
            total_heads: 1,
            first_head: 0,
            kv_heads: 1,
            pages: 1,
            bytes: buf.bytes() as u64,
            data: buf.as_ptr().cast(),
            table: table.as_ptr().cast(),
            error: error.as_ptr().cast(),
        };
        let t = desc(&data, BS_DTYPE_F32, &[1, 1, D]);
        unsafe {
            check(bs_kv_append(rt.as_raw(), &c, &t, &t, 0, stream.as_raw())).unwrap();
        }
        assert_eq!(read::<i32>(&stream, &error), [BS_INVALID_ARGUMENT]);
    }
}
