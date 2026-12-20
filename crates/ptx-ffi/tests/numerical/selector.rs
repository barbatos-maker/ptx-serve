use super::*;
use ptx_ffi::sampling::{DraftStep, verify};

// Independent scalar hash and double-precision inverse CDF.
fn noise(seed: u64, pos: u32, id: u32) -> f64 {
    let mut hash = 0u32;
    for word in [seed as u32, (seed >> 32) as u32, pos, id] {
        let a = word.wrapping_mul(0xcc9e2d51);
        hash ^= a.rotate_left(15).wrapping_mul(0x1b873593);
        hash = hash
            .rotate_left(13)
            .wrapping_mul(5)
            .wrapping_add(0xe6546b64);
    }
    hash ^= 16;
    for (shift, mul) in [(16, 0x85ebca6bu32), (13, 0xc2b2ae35)] {
        hash = (hash ^ (hash >> shift)).wrapping_mul(mul);
    }
    hash ^= hash >> 16;
    let u = (f64::from(hash) + 0.5) / 4294967296.;
    -(-(-u).ln_1p()).ln()
}

#[test]
fn selector_conditional_scores_and_walk() {
    let rt = Runtime::new(&[0, 1]).unwrap();
    let s = rt.stream(0).unwrap();
    let (valid, stride) = (2061, 2080);
    let mut logits = vec![1000f32; 7 * stride];
    let mut ids = vec![];
    let mut unary = vec![];
    for step in 0..7 {
        let row = &mut logits[step * stride..step * stride + valid];
        for (i, v) in row.iter_mut().enumerate() {
            *v = ((i * 97 + step * 37) % valid) as f32 / 56. - 20.;
        }
        row[valid - 1] = 17.;
        let mut order: Vec<usize> = (0..valid).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
        for &i in &order[..16] {
            ids.push(i as i32);
            unary.push(row[i]);
        }
    }
    let pred = pattern(valid * 256, 18, 1.5);
    let succ = pattern(valid * 256, 35, 1.25);
    let hidden = pattern(7 * 2304, 87, 1.5);
    let mut proj = vec![0u16; 256 * 2304];
    for i in 0..256 {
        for j in 0..8 {
            proj[i * 2304 + i + 256 * j] = bits((j as f32 - 3.) / 8.);
        }
    }
    let mut scores = vec![];
    for step in 0..7 {
        let z: Vec<_> = proj
            .chunks(2304)
            .map(|w| {
                bf(w.iter()
                    .zip(&hidden[step * 2304..])
                    .map(|(&x, &y)| f64::from(f(x) * f(y)))
                    .sum::<f64>() as f32)
            })
            .collect();
        for prev in 0..16 {
            let a = if step == 0 {
                111
            } else {
                ids[(step - 1) * 16 + prev] as usize
            };
            for c in 0..16 {
                let id = ids[step * 16 + c] as usize;
                let edge = (0..256)
                    .map(|j| f64::from(bf(f(pred[a * 256 + j]) * z[j]) * f(succ[id * 256 + j])))
                    .sum::<f64>();
                scores.push(30. * ((unary[step * 16 + c] + edge as f32) / 30.).tanh());
            }
        }
    }
    let l = upload(&rt, &logits);
    let h = upload(&rt, &hidden);
    let w = upload(&rt, &proj);
    let a = upload(&rt, &pred);
    let b = upload(&rt, &succ);
    let id = alloc::<i32>(&rt, 7 * 16);
    let u = alloc::<f32>(&rt, 7 * 16);
    let score = alloc::<f32>(&rt, 7 * 256);
    let used = alloc::<f32>(&rt, 7 * 16);
    let proposals = alloc::<i32>(&rt, 7);
    let peer = rt.stream(1).unwrap();
    let bytes = 7 * 16 * size_of::<bs_candidate_t>();
    let left = rt.alloc(0, bytes).unwrap();
    let right = rt.alloc(1, bytes).unwrap();
    let mut right_logits = rt.alloc(1, size_of_val(logits.as_slice())).unwrap();
    right_logits
        .copy_from(
            &logits
                .iter()
                .flat_map(|x| x.to_ne_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    unsafe {
        check(bs_top16_shard(
            l.as_ptr().cast(),
            stride as i32,
            0,
            1024,
            left.as_ptr().cast(),
            s.as_raw(),
        ))
        .unwrap();
        check(bs_top16_shard(
            right_logits.as_ptr().cast::<f32>().wrapping_add(1024),
            stride as i32,
            1024,
            valid as i32 - 1024,
            right.as_ptr().cast(),
            peer.as_raw(),
        ))
        .unwrap();
    }
    s.sync().unwrap();
    peer.sync().unwrap();
    let seed = 0x12349000006a7u64;
    for temp in [0f32, 1.25, 5.] {
        let params = bs_selector_t {
            logits: l.as_ptr().cast(),
            hidden: h.as_ptr(),
            projection: w.as_ptr(),
            predecessor: a.as_ptr(),
            successor: b.as_ptr(),
            ids: id.as_ptr().cast(),
            unary: u.as_ptr().cast(),
            scores: score.as_ptr().cast(),
            used: used.as_ptr().cast(),
            proposals: proposals.as_ptr().cast(),
            stride: stride as i32,
            valid: valid as i32,
            anchor: 111,
            start: 8192,
            temperature: temp,
            seed,
        };
        unsafe {
            check(bs_select(&params, s.as_raw())).unwrap();
        }
        assert_eq!(read::<i32>(&s, &id), ids);
        assert_eq!(read::<f32>(&s, &u), unary);
        compare(&read::<f32>(&s, &score), &scores, 0.00001);
        let path = read::<i32>(&s, &proposals);
        let used_rows = read::<f32>(&s, &used);
        let tp = bs_selector_t {
            logits: null(),
            stride: 0,
            ..params
        };
        unsafe {
            check(bs_select_tp(
                &tp,
                left.as_ptr().cast(),
                right.as_ptr().cast(),
                s.as_raw(),
            ))
            .unwrap();
        }
        assert_eq!(read::<i32>(&s, &id), ids);
        assert_eq!(read::<f32>(&s, &u), unary);
        assert_eq!(read::<i32>(&s, &proposals), path);
        assert_eq!(read::<f32>(&s, &used), used_rows);
        let mut prev = 0;
        for step in 0..7 {
            let base = step * 256 + prev * 16;
            let conditional = &scores[base..base + 16];
            compare(&used_rows[step * 16..step * 16 + 16], conditional, 0.00001);
            let value = |c: usize| {
                let v = f64::from(conditional[c]);
                if temp == 0. {
                    v
                } else {
                    v / f64::from(temp)
                        + noise(
                            seed ^ ((step as u64) << 32),
                            (1 << 30) + 8192 + step as u32,
                            ids[step * 16 + c] as u32,
                        )
                }
            };
            prev = (0..16)
                .max_by(|&a, &b| value(a).total_cmp(&value(b)))
                .unwrap();
            assert_eq!(path[step], ids[step * 16 + prev]);
        }
    }
}

#[test]
fn sparse_rejection_bonus_and_greedy() {
    let mut drafts: Vec<_> = (0..7)
        .map(|proposal| DraftStep {
            proposal,
            ids: std::array::from_fn(|i| i as i32),
            scores: [0.; 16],
        })
        .collect();
    let mut rows = vec![vec![f32::NEG_INFINITY; 20]; 8];
    for (i, row) in rows.iter_mut().enumerate() {
        row[i] = 0.;
    }
    let evaluate = |rows: &[Vec<f32>], d: &[DraftStep], greedy| {
        verify(
            &rows.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            d,
            1.,
            greedy,
            9,
            17,
        )
        .unwrap()
    };
    for greedy in [true, false] {
        let all = evaluate(&rows, &drafts, greedy);
        assert_eq!(all.accepted, 7);
        assert_eq!(all.tokens, (0..8).collect::<Vec<_>>());
        let bonus = evaluate(&rows[..1], &[], greedy);
        assert_eq!(bonus.accepted, 0);
        assert_eq!(bonus.tokens, [0]);
    }
    // The target is uniform over the exact proposal support in rows 0..2.
    for row in &mut rows[..3] {
        row[..16].fill(0.);
    }
    rows[3].fill(f32::NEG_INFINITY);
    rows[3][18] = 0.;
    let rejected = evaluate(&rows, &drafts, false);
    assert_eq!(rejected.accepted, 3);
    assert_eq!(rejected.tokens, [0, 1, 2, 18]);
    rows[0].fill(f32::NEG_INFINITY);
    rows[0][15] = 0.;
    assert_eq!(evaluate(&rows, &drafts, true).tokens, [15]);
    drafts[0].proposal = -1;
    assert_eq!(evaluate(&rows, &drafts, false).tokens, [15]);

    // q=(1/2,1/2), p=(1/4,1/4,1/2 outside support).
    // Conditional on proposed ID 0, half accept and the entire residual is ID 18.
    let mut d = DraftStep {
        proposal: 0,
        ids: std::array::from_fn(|i| i as i32),
        scores: [f32::NEG_INFINITY; 16],
    };
    d.scores[..2].fill(0.);
    let mut target = [f32::NEG_INFINITY; 20];
    target[0] = 0.;
    target[1] = 0.;
    target[18] = 2f32.ln();
    let mut accepted = 0;
    for seed in 0..1024 {
        let result = verify(
            &[&target, &rows[1]],
            std::slice::from_ref(&d),
            1.,
            false,
            seed,
            8210,
        )
        .unwrap();
        if result.accepted == 1 {
            accepted += 1;
            assert_eq!(result.tokens[0], 0);
        } else {
            assert_eq!(result.tokens, [18]);
        }
    }
    assert!((460..560).contains(&accepted));
    let bonus = verify(&[&target], &[], 1., false, 1234, 123).unwrap();
    let expected = [0u32, 1, 18]
        .into_iter()
        .max_by(|&a, &b| {
            let value = |id: u32| noise(1234, 123, id) + f64::from(target[id as usize]);
            value(a).total_cmp(&value(b))
        })
        .unwrap();
    assert_eq!(bonus.tokens, [expected as i32]);
}
