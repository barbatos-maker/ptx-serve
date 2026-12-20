//! Real checkpoints, with one exclusive TP pair for the entire test.
use ptx_ffi::inkling2::{Config, Engine, Result, Sampling, VOCAB, logsumexp};

#[test]
fn rejects_invalid_capacity_before_opening_checkpoints() {
    for cfg in [
        Config {
            kv: ptx_kv::KvCompressionConfig {
                k_group_size: 48,
                ..Default::default()
            },
            ..Default::default()
        },
        Config {
            kv: ptx_kv::KvCompressionConfig {
                block_tokens: 32,
                ..Default::default()
            },
            ..Default::default()
        },
        Config {
            max_batch: 9,
            ..Config::default()
        },
        Config {
            max_model_len: 500001,
            ..Config::default()
        },
        Config {
            kv_blocks: 0,
            ..Config::default()
        },
    ] {
        assert!(Engine::new(cfg).is_err());
    }
}

#[test]
fn dual_gpu_chunked_prefix_rollback_and_sampling() -> Result<()> {
    let mut e = Engine::new(Config {
        max_model_len: 2304,
        kv_blocks: 144,
        host_l2_bytes: 16 << 20,
        ..Config::default()
    })?;
    let data: serde_json::Value = serde_json::from_slice(&std::fs::read(
        "/data/barbatos-serve/fixtures/inkling2_golden/prompts.json",
    )?)?;
    let p: Vec<i32> = serde_json::from_value(data["p0_hello"]["input_token_ids"].clone())?;
    let direct = e.forward(&p)?;
    // Compare the one-row graph with the multi-row kernels under the
    // same short attention plan, including the first full four-tap histories.
    let reference = e.forward(&p[..6])?;
    let mut checked = false;
    e.score_continuation(&p[..2], &p[2..7], |step, values| {
        if step == 4 {
            assert_eq!(values.len(), reference.len());
            assert!(
                values
                    .iter()
                    .zip(&reference)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "one-row decode changed a capped logit"
            );
            checked = true;
        }
    })?;
    assert!(checked);
    let suffix = e.forward(&p[..17])?;
    // Exercise both padded 24-row attention plans and a mixed 30+32
    // row prefill. Cold and grouped requests must choose the same IDs.
    let code: Vec<i32> = serde_json::from_value(data["p1_code"]["input_token_ids"].clone())?;
    let reason: Vec<i32> = serde_json::from_value(data["p3_reason"]["input_token_ids"].clone())?;
    let together = [&p[..], &reason[..], &code[..], &p[..]];
    let group = e.generate(&together, 12, Sampling::default(), false)?;
    for (index, seq) in together.iter().enumerate() {
        let one = e.generate(&[seq], 12, Sampling::default(), false)?;
        assert_eq!(group.tokens[index], one.tokens[0]);
    }
    let short: Vec<_> = p.iter().copied().cycle().take(22).collect();
    let full = e.forward(&short)?;
    e.cache_prefix(&p[..16])?;
    // A one-token suffix keeps the original padded 24-row GEMM plan.
    let restored = e.forward(&p[..17])?;
    assert_eq!(restored.len(), suffix.len());
    assert!(
        restored
            .iter()
            .zip(&suffix)
            .all(|(x, y)| x.to_bits() == y.to_bits())
    );
    assert_eq!(e.forward(&short)?, full);
    assert_eq!(e.forward(&p)?, direct);
    assert!(e.forward(&[]).is_err());
    assert!(e.forward(&[VOCAB as i32]).is_err());
    assert!(e.cache_prefix(&p).is_err());
    assert!(e.wake_up().is_err());
    let greedy = Sampling::default();
    let draft = Sampling {
        dflash: true,
        ..greedy
    };
    let lp = e.prompt_logprobs(&p)?;
    let y = e.forward(&p[..p.len() - 1])?;
    assert_eq!(lp.len(), p.len() - 1);
    assert_eq!(
        *lp.last().unwrap(),
        f64::from(y[*p.last().unwrap() as usize]) - logsumexp(&y)
    );
    let long = p.repeat(5);
    let plain = e.generate(&[&long], 24, greedy, true)?;
    let spec = e.generate(&[&long], 24, draft, true)?;
    assert_eq!(plain.tokens, spec.tokens);
    assert_eq!(plain.first_logits, spec.first_logits);
    assert!(spec.accepted[0].iter().all(|&n| n <= 7));
    // A completed tile is cached during the original prefill. No decode
    // callback should submit another prompt, including after cancellation.
    let before = e.prefill_count();
    {
        let mut session = e.session(&long, 24, greedy)?;
        assert_eq!(session.step(1)?.unwrap(), &plain.tokens[0][..1]);
        assert_eq!(session.decode_steps(), 0);
        for i in 1..12 {
            assert_eq!(session.step(1)?.unwrap(), &plain.tokens[0][i..=i]);
        }
        assert_eq!(session.decode_steps(), 11);
    }
    assert_eq!(e.prefill_count(), before + 1);
    let mut partial = Vec::new();
    e.generate_stream(&long, 24, draft, 8, |token| {
        partial.push(token);
        Ok(partial.len() < 11)
    })?;
    assert_eq!(partial, plain.tokens[0][..11]);
    assert_eq!(e.prefill_count(), before + 2);
    let mut clipped = Vec::new();
    e.generate_stream(&long, 24, draft, 3, |token| {
        clipped.push(token);
        Ok(true)
    })?;
    assert_eq!(clipped, plain.tokens[0]);
    assert_eq!(e.prefill_count(), before + 3);
    let mut selected = Vec::new();
    e.stream_logits(&long, 24, |row| {
        let best = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as i32;
        selected.push(best);
        Ok((selected.len() < 12).then_some(best))
    })?;
    assert_eq!(selected, plain.tokens[0][..12]);
    assert_eq!(e.prefill_count(), before + 4);
    let cached = e.cache_prefix(&long[..64])?;
    assert!(cached > 0);
    assert_eq!(e.cache_prefix(&long[..64])?, cached);
    let hit = e.generate(&[&long], 24, draft, true)?;
    assert_eq!(hit.tokens, spec.tokens);
    assert_eq!(hit.accepted, spec.accepted);
    assert_eq!(hit.first_logits, plain.first_logits);
    let batch = [p.as_slice(), &long, &p, &long, &p, &long, &p, &long];
    for n in [4, 8] {
        let a = e.generate(&batch[..n], 12, greedy, false)?;
        let b = e.generate(&batch[..n], 12, draft, false)?;
        assert_eq!(a.tokens, b.tokens);
        for i in (1..n).step_by(2) {
            assert_eq!(a.tokens[i], plain.tokens[0][..12]);
        }
    }
    let sample = Sampling {
        temperature: 0.8,
        seed: 29,
        ..draft
    };
    let a = e.generate(&[&p], 9, sample, false)?;
    let b = e.generate(&[&p], 9, sample, false)?;
    assert_eq!(a.tokens, b.tokens);
    assert_eq!(a.accepted, b.accepted);
    let mut streamed = Vec::new();
    e.generate_stream(&p, 9, sample, 8, |id| {
        streamed.push(id);
        Ok(true)
    })?;
    assert_eq!(a.tokens[0], streamed);
    assert!(e.stream_logits(&p, 2, |_| Ok(Some(-1))).is_err());
    // Cross the 2,112-row draft ring during verification, after the
    // target local window and per-visit histories have already wrapped.
    let wrapped: Vec<_> = p.iter().copied().cycle().take(2109).collect();
    let plain = e.generate(&[&wrapped], 24, greedy, true)?;
    let spec = e.generate(&[&wrapped], 24, draft, true)?;
    assert_eq!(spec.first_logits, plain.first_logits);
    assert_eq!(spec.tokens, plain.tokens);
    // Exercise the same one-token graph used by the teacher-forced audit.
    let mut predicted = Vec::new();
    e.score_continuation(&long, &hit.tokens[0][..4], |_, row| {
        let index = row.iter().enumerate().fold(
            0,
            |best, (i, &value)| {
                if value > row[best] { i } else { best }
            },
        );
        predicted.push(index as i32);
    })?;
    assert_eq!(predicted, hit.tokens[0][..4]);
    Ok(())
}
