use super::*;

fn rms(x: &[f32]) -> f32 {
    let ss = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
    ((ss / x.len() as f64 + 1e-6).sqrt().recip()) as f32
}
#[test]
fn rms_rounding_residual_swiglu_and_cap() {
    let rt = Runtime::new(&[0]).unwrap();
    let s = rt.stream(0).unwrap();
    let (n, width) = (4, 2304);
    let x = pattern(n * width, 23, 2.);
    let w = pattern(width, 11, 1.);
    let res = pattern(n * width, 42, 1.);
    let xd = upload(&rt, &x);
    let wd = upload(&rt, &w);
    let out = alloc::<u16>(&rt, n * width);
    for (draft, gamma, add) in [
        (0, false, false),
        (0, true, false),
        (1, true, false),
        (1, true, true),
    ] {
        let rd = upload(&rt, &res);
        unsafe {
            check(bs_rms_norm(
                xd.as_ptr(),
                BS_DTYPE_BF16,
                if gamma { wd.as_ptr() } else { null() },
                if add { rd.as_ptr() } else { null_mut() },
                out.as_ptr(),
                n as i32,
                width as i32,
                draft,
                s.as_raw(),
            ))
            .unwrap();
        }
        let values: Vec<_> = x
            .iter()
            .zip(&res)
            .map(|(&a, &b)| f(a) + if add { f(b) } else { 0. })
            .collect();
        let mut expected = vec![];
        for row in values.chunks(width) {
            let a = rms(row);
            expected.extend(row.iter().zip(&w).map(|(&v, &g)| {
                let z = if draft == 1 { bf(v * a) } else { v * a };
                bf(z * if gamma { f(g) } else { 1. })
            }));
        }
        check_bf(&s, &out, &expected);
        if add {
            assert_eq!(
                read::<u16>(&s, &rd),
                values.into_iter().map(bits).collect::<Vec<_>>()
            );
        }
    }
    let pairs = pattern(n * width * 2, 83, 3.);
    let pd = upload(&rt, &pairs);
    unsafe {
        check(bs_swiglu(
            pd.as_ptr(),
            out.as_ptr(),
            n as i32,
            width as i32,
            s.as_raw(),
        ))
        .unwrap();
    }
    let mut expected = vec![];
    for row in pairs.chunks(2 * width) {
        for i in 0..width {
            let g = f(row[i]);
            expected.push(bf(g / (1. + (-g).exp()) * f(row[i + width])));
        }
    }
    check_bf(&s, &out, &expected);
    let logits = [
        -150f32,
        0.,
        36.,
        200.,
        f32::NEG_INFINITY,
        0.,
        -5.,
        45.,
        123.,
        234.,
    ];
    let ld = upload(&rt, &logits);
    unsafe {
        check(bs_softcap(ld.as_ptr().cast(), 2, 5, 4, s.as_raw())).unwrap();
    }
    for (i, v) in read::<f32>(&s, &ld).into_iter().enumerate() {
        if i % 5 == 4 {
            assert_eq!(v, f32::NEG_INFINITY)
        } else {
            assert!((v - 30. * (logits[i] / 30.).tanh()).abs() < 1e-5)
        }
    }
}

#[test]
fn neox_positions() {
    let rt = Runtime::new(&[0]).unwrap();
    let s = rt.stream(0).unwrap();
    let pos = [0, 1, 1024, 8192, 499999];
    let x = pattern(pos.len() * 4 * 128, 17, 2.);
    let xd = upload(&rt, &x);
    let pd = upload(&rt, &pos);
    unsafe {
        check(bs_rope(
            xd.as_ptr(),
            pd.as_ptr().cast(),
            pos.len() as i32,
            4,
            s.as_raw(),
        ))
        .unwrap();
    }
    let mut expected = vec![0.; x.len()];
    for h in 0..4 * pos.len() {
        for j in 0..64 {
            let t = pos[h / 4] as f32 * 10000f64.powf(-(j as f64) / 64.) as f32;
            let (sin, cos) = t.sin_cos();
            let idx = h * 128 + j;
            let (a, b) = (f(x[idx]), f(x[idx + 64]));
            expected[idx] = bf(a * bf(cos) - b * bf(sin));
            expected[idx + 64] = bf(b * bf(cos) + a * bf(sin));
        }
    }
    check_bf(&s, &xd, &expected);
}

#[test]
fn static_dynamic_commit_and_two_tap() {
    let rt = Runtime::new(&[0]).unwrap();
    let s = rt.stream(0).unwrap();
    let (rows, w) = (16, 256);
    let x = pattern(rows * w, 5, 1.);
    let history = pattern(3 * w, 3, 2.);
    let both = [history.clone(), x.clone()].concat();
    let weight = pattern(4 * w, 11, 0.75);
    let delta = pattern(rows * w / 128 * 4, 61, 0.25);
    let xd = upload(&rt, &x);
    let hd = upload(&rt, &history);
    let wd = upload(&rt, &weight);
    let dd = upload(&rt, &delta);
    let out = alloc::<u16>(&rt, x.len());
    for dynamic in [false, true] {
        unsafe {
            check(bs_short_conv(
                xd.as_ptr(),
                hd.as_ptr(),
                wd.as_ptr(),
                if dynamic { dd.as_ptr() } else { null() },
                out.as_ptr(),
                rows as i32,
                w as i32,
                s.as_raw(),
            ))
            .unwrap();
        }
        let mut expect = vec![];
        for (i, &v) in x.iter().enumerate() {
            let mut sum = 0f32;
            for j in 0..4 {
                let (z, tap) = if dynamic {
                    (f(weight[j * w + i % w]) + f(delta[i / 128 * 4 + j]), 3 - j)
                } else {
                    (f(weight[i % w * 4 + j]), j)
                };
                sum = z.mul_add(f(both[i + tap * w]), sum);
            }
            expect.push(bf((sum + f(v)) / if dynamic { 3. } else { 5f32.sqrt() }));
        }
        check_bf(&s, &out, &expect);
        assert_eq!(read::<u16>(&s, &hd), history);
    }
    for committed in [0, 1, 2, 3, 8, 16] {
        let hd = upload(&rt, &history);
        unsafe {
            check(bs_history_commit(
                hd.as_ptr(),
                xd.as_ptr(),
                committed as i32,
                w as i32,
                s.as_raw(),
            ))
            .unwrap();
        }
        assert_eq!(
            read::<u16>(&s, &hd),
            both[committed * w..(committed + 3) * w]
        );
    }
    let delta = pattern(rows * 4 * w / 16, 67, 0.5);
    let dd = upload(&rt, &delta);
    for side in [0, 1] {
        let input = if side == 0 {
            x.clone()
        } else {
            pattern(rows * w, 30, 3.)
        };
        let src = upload(&rt, &input);
        unsafe {
            check(bs_draft_conv(
                src.as_ptr(),
                wd.as_ptr(),
                dd.as_ptr(),
                out.as_ptr(),
                rows as i32,
                w as i32,
                side as i32,
                s.as_raw(),
            ))
            .unwrap();
        }
        let mut expected = vec![];
        for i in 0..rows * w {
            let (r, c) = (i / w, i % w);
            let mut sum = 0.;
            for j in 0..=usize::from(r % 8 != 0) {
                let tap = 2 * side + j;
                let v = f(weight[tap * w + c]) + f(delta[(r * 4 + tap) * (w / 16) + c / 16]);
                sum = v.mul_add(f(input[i - j * w]), sum);
            }
            expected.push(bf(sum));
        }
        check_bf(&s, &out, &expected);
    }
}

const H: usize = 2304;
#[test]
fn depth_mix_and_three_pass_gate() {
    let rt = Runtime::new(&[0]).unwrap();
    let s = rt.stream(0).unwrap();
    let rows = 2;
    let depth = 5;
    let stack = pattern(depth * rows * H, 51, 2.);
    let mut last: Vec<f32> = pattern(rows * H, 57, 1.)
        .into_iter()
        .map(|u| f(u) + 0.003)
        .collect();
    last[0] = 0.000013;
    let queries: Vec<f32> = pattern(3 * H, 15, 1.).into_iter().map(f).collect();
    let st = upload(&rt, &stack);
    let ld = upload(&rt, &last);
    let qd = upload(&rt, &queries);
    let mix = alloc::<f32>(&rt, 3 * rows * H);
    unsafe {
        check(bs_attn_res(
            st.as_ptr(),
            ld.as_ptr().cast(),
            qd.as_ptr().cast(),
            mix.as_ptr().cast(),
            rows as i32,
            depth as i32,
            3,
            s.as_raw(),
        ))
        .unwrap();
    }
    let mut expected = vec![];
    for query in queries.chunks(H) {
        for row in 0..rows {
            let mut values = vec![];
            let mut soft = vec![];
            for j in 0..depth {
                let base = (j * rows + row) * H;
                let source: Vec<f32> = if j == depth - 1 {
                    last[row * H..(row + 1) * H].to_vec()
                } else {
                    stack[base..base + H].iter().copied().map(f).collect()
                };
                let a = rms(&source);
                let z: Vec<_> = source.iter().map(|&x| x * a).collect();
                soft.push(
                    (z.iter()
                        .zip(query)
                        .map(|(&v, &q)| f64::from(v * q))
                        .sum::<f64>()
                        / 48.)
                        .exp(),
                );
                values.push(z);
            }
            let total = soft.iter().sum::<f64>();
            for i in 0..H {
                expected.push(
                    (values
                        .iter()
                        .zip(&soft)
                        .map(|(v, p)| f64::from(v[i]) * p)
                        .sum::<f64>()
                        / total) as f32,
                );
            }
        }
    }
    compare(&read::<f32>(&s, &mix), &expected, 0.00001);
    let down = pattern(64 * 2 * H, 37, 0.01);
    let gain = pattern(H * 64, 38, 0.25);
    let forget = pattern(H * 64, 39, 0.25);
    let gamma = pattern(H, 88, 1.5);
    let weights = [&down, &gain, &forget, &gamma].map(|v| upload(&rt, v));
    let [dw, gw, fw, nw] = weights.each_ref().map(DeviceBuffer::as_ptr);
    let out = alloc::<u16>(&rt, rows * H);
    let dst = upload(&rt, &expected[..rows * H]);
    for pass in 0..3 {
        let msg = &expected[pass * rows * H..(pass + 1) * rows * H];
        let md = upload(&rt, msg);
        unsafe {
            check(bs_loop_controller(
                dst.as_ptr().cast(),
                md.as_ptr().cast(),
                dw,
                gw,
                fw,
                nw,
                out.as_ptr(),
                rows as i32,
                pass as i32,
                s.as_raw(),
            ))
            .unwrap();
        }
        let mut result = vec![];
        for row in 0..rows {
            let d = &expected[row * H..(row + 1) * H];
            let m = &msg[row * H..(row + 1) * H];
            let mut y = d.to_vec();
            if pass > 0 {
                let mut z = vec![];
                for v in [d, m] {
                    let a = rms(v);
                    z.extend(v.iter().map(|&x| bf(x * a)));
                }
                let dot = |x: &[f32], w: &[u16]| {
                    x.iter()
                        .zip(w)
                        .map(|(&a, &b)| f64::from(a * f(b)))
                        .sum::<f64>() as f32
                };
                let h: Vec<_> = down.chunks(2 * H).map(|w| bf(dot(&z, w))).collect();
                for j in 0..H {
                    let g = dot(&h, &gain[j * 64..]).tanh();
                    let forget = dot(&h, &forget[j * 64..]).tanh();
                    y[j] = (1. - forget) * d[j] + g * m[j];
                }
            }
            let a = rms(&y);
            result.extend(y.iter().zip(&gamma).map(|(&x, &w)| bf(x * a * f(w))));
        }
        check_bf(&s, &out, &result);
    }
}

#[test]
fn tp_embedding_graph_and_block_residuals() {
    let rt = Runtime::new(&[0, 1]).unwrap();
    let streams = [0, 1].map(|d| rt.stream(d).unwrap());
    let mut buffers = [0, 1].map(|d| rt.alloc(d, 4 * H * 2).unwrap());
    let input = [3i32, 0, 2, 1];
    let weights = pattern(4 * H, 123, 1.);
    let expected: Vec<_> = input
        .iter()
        .flat_map(|&id| {
            let first = id as usize * H;
            weights[first..first + H].iter().copied()
        })
        .collect();
    for i in 0..2 {
        let mut ids = rt.alloc(i as i32, 16).unwrap();
        ids.copy_from(
            &input
                .iter()
                .flat_map(|id| id.to_ne_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let mut w = rt.alloc(i as i32, 4 * H).unwrap();
        w.copy_from(
            &weights[2 * i * H..2 * (i + 1) * H]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        unsafe {
            check(bs_embedding(
                ids.as_ptr().cast(),
                w.as_ptr(),
                2 * i as i32,
                2,
                buffers[i].as_ptr(),
                4,
                streams[i].as_raw(),
            ))
            .unwrap();
        }
        streams[i].sync().unwrap();
    }
    {
        let graph = rt.capture_all_reduce_bf16(&streams, &mut buffers).unwrap();
        graph.replay().unwrap();
        for i in 0..2 {
            let mut data = vec![0u8; 4 * H * 2];
            graph.copy_to(i, &mut data).unwrap();
            let got: Vec<_> = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| u16::from_ne_bytes(b))
                .collect();
            assert_eq!(got, expected);
        }
    }
    let a = pattern(4 * H, 112, 0.001);
    let m = pattern(4 * H, 12, 0.015625);
    let ad = upload(&rt, &a);
    let md = upload(&rt, &m);
    let tmp = alloc::<f32>(&rt, a.len());
    let out = alloc::<u16>(&rt, a.len());
    let s = &streams[0];
    for first in [true, false] {
        unsafe {
            check(bs_residual_start(
                if first { null() } else { buffers[0].as_ptr() },
                ad.as_ptr(),
                tmp.as_ptr().cast(),
                4,
                s.as_raw(),
            ))
            .unwrap();
            check(bs_residual_finish(
                tmp.as_ptr().cast(),
                md.as_ptr(),
                out.as_ptr(),
                4,
                s.as_raw(),
            ))
            .unwrap();
        }
        let r0: Vec<_> = expected
            .iter()
            .zip(&a)
            .map(|(&p, &v)| if first { f(v) } else { f(p) + f(v) })
            .collect();
        assert_eq!(read::<f32>(s, &tmp), r0);
        assert_eq!(
            read::<u16>(s, &out),
            r0.iter()
                .zip(&m)
                .map(|(&p, &m)| bits(p + f(m)))
                .collect::<Vec<_>>()
        );
    }
}
