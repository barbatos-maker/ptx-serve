//! Live TP2 comparison. Load one engine at a time, at identical capacity.
use ptx_ffi::inkling2::{Config, Engine, Memory, Result, Sampling, loader};
use ptx_kv::KvDtype;
use ptx_text::InklingTokenizer;
use serde_json::Value;

fn cosine(x: &[f32], y: &[f32]) -> f64 {
    assert_eq!(x.len(), y.len());
    let (mut xx, mut xy, mut yy) = (0., 0., 0.);
    for (&a, &b) in x.iter().zip(y) {
        let (a, b) = (f64::from(a), f64::from(b));
        xx += a * a;
        xy += a * b;
        yy += b * b;
    }
    xy / (xx * yy).sqrt()
}

#[test]
fn live_fp8_int4_generation_prefix_and_wake() -> Result<()> {
    let golden: Value = serde_json::from_slice(&std::fs::read(
        "/data/barbatos-serve/fixtures/inkling2_golden/golden_spec_off.json",
    )?)?;
    let names = ["p0_hello", "p1_code"];
    let prompts: Vec<Vec<i32>> = names
        .iter()
        .map(|&name| serde_json::from_value(golden[name]["input_token_ids"].clone()))
        .collect::<serde_json::Result<_>>()?;
    let mut config = Config {
        host_l2_bytes: 16 << 20,
        ..Config::default()
    };
    let greedy = Sampling::default();
    let draft = Sampling {
        dflash: true,
        ..greedy
    };
    let mut engine = Engine::new(config)?;
    let mut baseline = Vec::new();
    for (p, name) in prompts.iter().zip(names) {
        let g = engine.generate(&[p], 64, greedy, true)?;
        let ids: Vec<i32> = serde_json::from_value(golden[name]["generated_token_ids"].clone())?;
        assert_eq!(g.tokens[0], ids);
        baseline.push(g);
    }
    let full = engine.kv_bytes_per_gpu();
    let before = Memory::read()?;
    drop(engine);
    config.kv.v_dtype = KvDtype::Int4;
    let mut engine = Engine::new(config)?;
    let reduced = engine.kv_bytes_per_gpu();
    assert_eq!(
        reduced,
        config.kv.layout(32, 128)?.bytes_per_block() * config.kv_blocks
            + config.kv.layout(160, 128)?.bytes_per_token() * 1088 * config.max_batch
    );
    assert!(reduced < full);
    let mut first = Vec::new();
    for (i, name) in names.into_iter().enumerate() {
        let p = &prompts[i];
        let g = engine.generate(&[p], 64, greedy, true)?;
        let cos = cosine(&baseline[i].first_logits[0], &g.first_logits[0]);
        let matches = baseline[i].tokens[0]
            .iter()
            .zip(&g.tokens[0])
            .filter(|(a, b)| a == b)
            .count();
        let mut forced = 0;
        engine.score_continuation(p, &baseline[i].tokens[0], |step, row| {
            let best = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            forced += usize::from(best as i32 == baseline[i].tokens[0][step]);
        })?;
        let ids = g.tokens[0].iter().map(|&x| x as u32).collect::<Vec<_>>();
        let text = InklingTokenizer::load(loader::TARGET)?.decode(&ids, false)?;
        eprintln!(
            "{name} first-logit cosine {cos:.12}, greedy {matches}/64, teacher-forced {forced}/64\n{text}"
        );
        assert!(cos > 0.99 && forced >= 48);
        assert_eq!(g.tokens[0][0], baseline[i].tokens[0][0]);
        assert_eq!(engine.generate(&[p], 64, draft, false)?.tokens, g.tokens);
        first.push(g);
    }
    let after = Memory::read()?;
    eprintln!(
        "target KV bytes/GPU {full} -> {reduced}, loaded MiB {:?} -> {:?}",
        before.vram_mib, after.vram_mib
    );
    let p = &prompts[0];
    engine.cache_prefix(&p[..16])?;
    // Sequence 1 starts partway through a physical page.
    let hit = engine.generate(&[&prompts[1], p], 12, draft, true)?;
    assert_eq!(hit.first_logits[1], first[0].first_logits[0]);
    assert_eq!(hit.tokens[1], first[0].tokens[0][..12]);
    let sleeping = engine.sleep(1)?;
    assert!(sleeping.vram_mib.iter().all(|&v| v <= 1024));
    assert!(engine.forward(p).is_err());
    engine.wake_up()?;
    let replay = engine.generate(&[p], 64, draft, true)?;
    assert_eq!(first[0].first_logits, replay.first_logits);
    assert_eq!(first[0].tokens, replay.tokens);
    eprintln!("split sleep {sleeping:?}, wake replay exact");
    Ok(())
}
