use super::linear::{e4, encode8};
use super::*;

const D: usize = 128;
fn table(length: usize) -> Vec<i32> {
    (0..length.div_ceil(16) as i32).rev().collect()
}
fn slot(table: &[i32], j: usize) -> usize {
    (table[j / 16] as usize) * 16 + j % 16
}

fn clip(x: &[u16], w: Option<&[u16]>) -> Vec<f32> {
    let mut z: Vec<_> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| f(v) * w.map_or(1., |g| f(g[i])))
        .collect();
    let cap = if x.len() == 128 { 512f32.sqrt() } else { 8. };
    let norm = z.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt() as f32;
    for value in &mut z {
        *value *= (cap / (norm + 1e-6)).min(1.);
    }
    z
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
fn attend(q: &[f32], kv: &[f32], bias: impl Fn(usize) -> f32) -> (Vec<f32>, f32) {
    let scores: Vec<_> = kv
        .chunks(256)
        .enumerate()
        .map(|(j, row)| {
            let dot = q.iter().zip(row).map(|(&x, &y)| x * y).sum::<f32>();
            dot / (D as f32).sqrt() + bias(j)
        })
        .collect();
    let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut z = 0f64;
    let mut out = [0f64; D];
    for (&score, row) in scores.iter().zip(kv.chunks(256)) {
        let p = f64::from(score - peak).exp();
        z += p;
        for (value, &v) in out.iter_mut().zip(&row[D..]) {
            *value += p * f64::from(v);
        }
    }
    (
        out.iter().map(|v| (v / z) as f32).collect(),
        peak + z.ln() as f32,
    )
}

fn target(rt: &Runtime, s: &CudaStream, start: usize, rows: usize, window: usize) {
    let pages = table(start + rows);
    let mut cache = vec![0u8; pages.len() * 16 * 4 * 256];
    let history: Vec<_> = (0..1024 * 4 * 256)
        .map(|i| {
            let x = (i as u32).wrapping_mul(0x9e3779b9);
            ((x >> 24) as u8 & 0x9f) + 32
        })
        .collect();
    for j in 0..start {
        let base = slot(&pages, j) * 1024;
        let src = (j % 1024) * 1024;
        cache[base..base + 1024].copy_from_slice(&history[src..src + 1024]);
    }
    let mut q = pattern(12 * D * rows, 13, 4.);
    let r = pattern(12 * 16 * rows, 4, 5.);
    let mut qs = pattern(12 * D, 7, 1.75);
    let rs = pattern(12 * 16, 135, 1.75);
    let mut projection = pattern(16 * 1024, 5, 0.4);
    let g = pattern(12 * D * rows, 120, 1.5);
    let sink: Vec<_> = pattern(12 * rows, 8, 2.)
        .into_iter()
        .map(|v| bits(8. + f(v)))
        .collect();
    let k = pattern(4 * D * rows, 81, 5.);
    let v = pattern(4 * D * rows, 45, 3.);
    // Make the boundary key visible in the result. It falls off the local
    // window at t=1024, but remains a global key with no relative term.
    if start > 0 {
        let base = slot(&pages, 0) * 1024;
        cache[base..base + D].fill(encode8(1.));
        cache[base + D..base + 256].fill(encode8(2.));
        qs[..D].fill(bits(1.));
        for row in 0..rows {
            q[row * 12 * D..row * 12 * D + D].fill(bits(2.));
        }
    }
    projection[1023] = bits(3.);
    let data = [&q, &r, &g, &sink, &k, &v, &qs, &rs, &projection].map(|x| upload(rt, x));
    let [qd, rd, gate, sd, kd, vd, qscale, rscale, proj] =
        data.each_ref().map(DeviceBuffer::as_ptr);
    let cd = upload(rt, &cache);
    let td = upload(rt, &pages);
    let pos = upload(rt, &[start as i32]);
    let out = alloc::<u16>(rt, q.len());
    let p = bs_target_attn_t {
        q: qd,
        r: rd,
        gate,
        sink: sd,
        k: kd,
        v: vd,
        q_scale: qscale,
        r_scale: rscale,
        projection: proj,
        cache: cd.as_ptr().cast(),
        table: td.as_ptr().cast(),
        position: pos.as_ptr().cast(),
        out: out.as_ptr(),
        start: 0,
        rows: rows as i32,
        window: window as i32,
    };
    let run = || check(unsafe { bs_target_attention(&p, s.as_raw()) });
    run().unwrap();
    if rows == 8 {
        let graph = s.capture(run).unwrap();
        unsafe {
            graph.launch(s).unwrap();
        }
    }
    let got_cache = read::<u8>(s, &cd);
    for row in 0..rows {
        for head in 0..4 {
            let base = (slot(&pages, start + row) * 4 + head) * 256;
            let i = (row * 4 + head) * D;
            let key = clip(&k[i..i + D], None);
            let norm = (v[i..i + D]
                .iter()
                .map(|&u| f64::from(f(u)).powi(2))
                .sum::<f64>()
                / 128.
                + 1e-6)
                .sqrt() as f32;
            for c in 0..D {
                cache[base + c] = encode8(key[c]);
                cache[base + D + c] = encode8(f(v[i + c]) / norm);
            }
        }
    }
    let mismatch = got_cache.iter().zip(&cache).position(|(x, y)| x != y);
    assert!(
        mismatch.is_none(),
        "FP8 cache mismatch {mismatch:?} at {start}"
    );
    let mut expected = vec![0f32; q.len()];
    let lut: Vec<_> = (0..=255).map(e4).collect();
    for row in 0..rows {
        let t = start + row;
        let left = if window == 0 {
            0
        } else {
            (t + 1).saturating_sub(window)
        };
        let tau = if window == 0 {
            1. + 0.1 * ((t + 1) as f32 / 8192.).max(1.).ln()
        } else {
            1.
        };
        for a in 0..4 {
            let mut kv = Vec::with_capacity((t + 1 - left) * 256);
            for j in left..=t {
                let base = (slot(&pages, j) * 4 + a) * 256;
                kv.extend(cache[base..base + 256].iter().map(|&u| lut[u as usize]));
            }
            for h in 3 * a..3 * a + 3 {
                let i = row * 12 + h;
                let scaled = |x: &[u16], w: &[u16], d| -> Vec<f32> {
                    clip(&x[i * d..(i + 1) * d], Some(&w[h * d..(h + 1) * d]))
                        .into_iter()
                        .map(|v| bf(bf(v) * tau))
                        .collect()
                };
                let query = scaled(&q, &qs, D);
                let rel = scaled(&r, &rs, 16);
                let (o, lse) = attend(&query, &kv, |j| {
                    let d = t - (left + j);
                    if d >= 1024 {
                        0.
                    } else {
                        bf((0..16).map(|l| rel[l] * f(projection[l * 1024 + d])).sum())
                    }
                });
                for c in 0..D {
                    expected[i * D + c] =
                        bf(o[c] * sigmoid(f(g[i * D + c])) * sigmoid(lse - f(sink[i])));
                }
            }
        }
    }
    let got: Vec<_> = read::<u16>(s, &out).into_iter().map(f).collect();
    let metrics = compare(&got, &expected, 0.008);
    eprintln!("target start {start} rows {rows} window {window} {metrics:?}");
}

#[test]
fn causal_boundary_verify_and_prefill() {
    let rt = Runtime::new(&[0]).unwrap();
    let s = rt.stream(0).unwrap();
    for window in [1024, 0] {
        for (start, rows) in [
            (0, 1),
            (7, 17),
            (1023, 8),
            (1024, 1),
            (8191, 2),
            (8192, 1),
            (12345, 1),
        ] {
            target(&rt, &s, start, rows, window);
        }
    }
}

#[test]
fn draft_symmetric_swa() {
    let rt = Runtime::new(&[0]).unwrap();
    let s = rt.stream(0).unwrap();
    let b = 2055;
    let pages = table(b);
    let td = upload(&rt, &pages);
    let mut slots: Vec<_> = (0..b).map(|j| slot(&pages, j) as i32).collect();
    slots[0] = -1;
    let sd = upload(&rt, &slots);
    let q = pattern(8 * 16 * 128, 23, 1.);
    let k = pattern(b * 4 * 128, 13, 1.);
    let v = pattern(b * 4 * 128, 17, 1.);
    let mut tk = pattern(8 * 4 * 128, 20, 1.);
    let mut tv = pattern(8 * 4 * 128, 21, 1.);
    tk[7 * 512..].fill(bits(0.));
    tv[7 * 512..].fill(bits(256.));
    let data = [&q, &k, &v, &tk, &tv].map(|x| upload(&rt, x));
    let [qd, kd, vd, kt, vt] = data.each_ref().map(DeviceBuffer::as_ptr);
    let cache = upload(&rt, &vec![0u16; pages.len() * 16 * 1024]);
    let out = alloc::<u16>(&rt, q.len());
    unsafe {
        check(bs_draft_store(
            kd,
            vd,
            cache.as_ptr(),
            sd.as_ptr().cast(),
            b as i32,
            s.as_raw(),
        ))
        .unwrap();
        check(bs_draft_attention(
            qd,
            cache.as_ptr(),
            td.as_ptr().cast(),
            kt,
            vt,
            out.as_ptr(),
            b as i32,
            8,
            s.as_raw(),
        ))
        .unwrap();
    }
    let contents = read::<u16>(&s, &cache);
    let mut expected = Vec::new();
    for j in 0..b {
        for head in 0..4 {
            let i = (slot(&pages, j) * 4 + head) * 256;
            let offset = (j * 4 + head) * 128;
            if j == 0 {
                assert_eq!(&contents[i..i + 256], &[0; 256]);
                continue;
            }
            assert_eq!(&contents[i..i + 128], &k[offset..offset + 128]);
            assert_eq!(&contents[i + 128..i + 256], &v[offset..offset + 128]);
        }
    }
    for p in 0..8 {
        for head in 0..4 {
            let mut kv = vec![];
            for j in b + p - 2047..b + 8 {
                let (key, val, row) = if j < b {
                    (&k, &v, j)
                } else {
                    (&tk, &tv, j - b)
                };
                let start = (row * 4 + head) * 128;
                for vec in [key, val] {
                    kv.extend(vec[start..start + 128].iter().map(|&v| f(v)));
                }
            }
            for h in 4 * head..4 * head + 4 {
                let i = (p * 16 + h) * 128;
                let query: Vec<_> = q[i..i + 128].iter().map(|&v| f(v)).collect();
                expected.extend(attend(&query, &kv, |_| 0.).0.into_iter().map(bf));
            }
        }
    }
    check_bf(&s, &out, &expected);
}

#[test]
fn plain_paged_gqa() {
    let rt = Runtime::new(&[0]).unwrap();
    let s = rt.stream(0).unwrap();
    let pages = upload(&rt, &[1i32, 0]);
    let q = upload(&rt, &vec![0u16; 2 * 3 * 128]);
    let out = alloc::<u16>(&rt, 2 * 3 * 128);
    let mut vals = vec![0f32; 32 * 128];
    vals[16 * 128..].fill(3.);
    vals[..128].fill(7.);
    vals[128..256].fill(11.);
    for format in [BS_DTYPE_BF16, BS_DTYPE_FP8_E4M3] {
        let kv = if format == BS_DTYPE_BF16 {
            upload(&rt, &vals.iter().copied().map(bits).collect::<Vec<_>>())
        } else {
            upload(&rt, &vals.iter().copied().map(encode8).collect::<Vec<_>>())
        };
        let kd = desc(&kv, format, &[2, 16, 1, 128]);
        unsafe {
            check(bs_attention(
                rt.as_raw(),
                &desc(&q, BS_DTYPE_BF16, &[2, 3, 128]),
                &kd,
                &kd,
                pages.as_ptr().cast(),
                18,
                2,
                &mut desc(&out, BS_DTYPE_BF16, &[2, 3, 128]),
                s.as_raw(),
            ))
            .unwrap();
        }
        assert_eq!(
            read::<u16>(&s, &out),
            [vec![bits(5.); 384], vec![bits(9.); 384]].concat()
        );
    }
}
