//! CT211 two-rank acceptance run. The supervisor has no CUDA context, so
//! the exit check observes the complete teardown of both worker processes.
#[path = "inkling2_verify/report.rs"]
mod report;
use ptx_ffi::inkling2::{
    Config, Engine, Generation, Memory, Result, Sampling, loader, logsumexp,
};
use serde_json::{Value, json};
use std::{env, fs, path::Path, process::Command, time::Instant};

const FIXTURES: &str = "/data/barbatos-serve/fixtures/inkling2_golden";
const NAMES: [&str; 4] = ["p0_hello", "p1_code", "p2_ko", "p3_reason"];
const OFF: Sampling = Sampling {
    dflash: false,
    temperature: 0.,
    seed: 0,
};
const ON: Sampling = Sampling {
    dflash: true,
    ..OFF
};
const CONFIG: Config = Config {
    max_model_len: 500000,
    kv_blocks: 31250,
    kv: ptx_ffi::inkling2::DEFAULT_KV,
    max_batch: 8,
    host_l2_bytes: 16 << 20,
};

fn fixture(name: &str) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(
        Path::new(FIXTURES).join(name),
    )?)?)
}

fn compare(a: &[i32], b: &[i32]) -> Value {
    assert_eq!(a.len(), b.len());
    let indices: Vec<_> = a
        .iter()
        .zip(b)
        .enumerate()
        .filter_map(|(i, (x, y))| (x != y).then_some(i))
        .collect();
    json!({"length":a.len(),"matches":a.len()-indices.len(),"first_mismatch":indices.first(),"mismatch_indices":indices})
}

fn prefill(row: &[f32], reference: &Value) -> Result<Value> {
    let expected: Vec<(usize, f64)> = serde_json::from_value(reference.clone())?;
    if expected.len() != 20 || !row.iter().all(|v| v.is_finite()) {
        return Err("invalid logit row or golden top 20".into());
    }
    let z = logsumexp(row);
    let mut order: Vec<_> = (0..row.len()).collect();
    let cmp = |&a: &usize, &b: &usize| row[b].total_cmp(&row[a]).then(a.cmp(&b));
    order.select_nth_unstable_by(20, cmp);
    order.truncate(20);
    order.sort_unstable_by(cmp);
    let lp = |i: usize| f64::from(row[i]) - z;
    let top: Vec<_> = order.iter().map(|&id| (id, lp(id))).collect();
    let (mut dot, mut aa, mut bb, mut sum) = (0., 0., 0., 0.);
    let mut errors = Vec::new();
    for &(id, b) in &expected {
        let a = lp(id);
        dot += a * b;
        aa += a * a;
        bb += b * b;
        sum += (a - b).abs();
        errors.push(json!({"id":id,"golden":b,"actual":a,"delta":a-b}));
    }
    Ok(
        json!({"top1":top[0].0==expected[0].0,"actual_top20":top,"on_golden_ids":errors,
        "mae":sum/20.,"cosine":dot/(aa*bb).sqrt()}),
    )
}

fn metrics(runs: &[Generation]) -> Value {
    let n: usize = runs.iter().flat_map(|g| &g.tokens).map(Vec::len).sum();
    let requests: usize = runs.iter().map(|g| g.tokens.len()).sum();
    let prefill: f64 = runs.iter().map(|g| g.prefill_s).sum();
    let decode: f64 = runs.iter().map(|g| g.decode_s).sum();
    let counts: Vec<_> = runs
        .iter()
        .flat_map(|g| g.accepted.iter().flatten().copied())
        .collect();
    let steps = counts.len();
    let accepted: usize = counts.iter().sum();
    let alpha = (steps > 0).then(|| accepted as f64 / steps as f64);
    json!({"tokens":n,"requests":requests,"prefill_s":prefill,"decode_s":decode,
        "tok_s":n as f64/(prefill+decode),"decode_tok_s":(n-requests) as f64/decode,
        "sequence_steps":steps,"accepted_draft_tokens":accepted,"alpha":alpha,
        "mean_acceptance_length":alpha.map(|a|a+1.)})
}

fn file_residency() -> Result<Value> {
    let mut cmd = Command::new("fincore");
    cmd.args(["--bytes", "--noheadings", "--output", "RES,SIZE"]);
    for root in [loader::TARGET, loader::DRAFT] {
        for file in fs::read_dir(root)? {
            let path = file?.path();
            if path.extension().is_some_and(|x| x == "safetensors")
                && path.file_stem().is_some_and(|x| x != "mtp")
            {
                cmd.arg(path);
            }
        }
    }
    let out = cmd.output()?;
    if !out.status.success() {
        return Err("cannot measure checkpoint residency".into());
    }
    let mut resident = 0_u64;
    let mut bytes = 0_u64;
    for line in std::str::from_utf8(&out.stdout)?.lines() {
        let mut parts = line.split_whitespace();
        resident += parts.next().ok_or("fincore RES")?.parse::<u64>()?;
        bytes += parts.next().ok_or("fincore SIZE")?.parse::<u64>()?;
    }
    Ok(json!({"resident_bytes":resident,"file_bytes":bytes}))
}

fn boot() -> Result<(Engine, Value)> {
    let files = file_residency()?;
    let start = Instant::now();
    let mut engine = Engine::new(CONFIG)?;
    let load_s = start.elapsed().as_secs_f64();
    engine.capture()?;
    let ready_s = start.elapsed().as_secs_f64();
    let memory = Memory::read()?;
    eprintln!("TP2 load {load_s:.3}s, graph ready {ready_s:.3}s, {memory:?}");
    Ok((
        engine,
        json!({"files_before_open":files,"load_s":load_s,"ready_s":ready_s,
        "capture_s":ready_s-load_s,"loaded":memory,"payload_bytes_per_rank":loader::WEIGHT_BYTES,
        "payload_mib_per_rank":loader::WEIGHT_BYTES as f64/1048576.,
        "decode_layout_cache_mib_per_rank":720,"global_slots":CONFIG.kv_blocks*16,"graph_batches":[1,4,8],"graph_widths":[1,8]}),
    ))
}

fn sleep_test(e: &mut Engine, p: &[i32], before: &Generation, draft: &Generation) -> Result<Value> {
    let stored = e.cache_prefix(&p[..16])?;
    let hit = e.generate(&[p], 64, OFF, true)?;
    let prefix_ok = hit.tokens == before.tokens && hit.first_logits == before.first_logits;
    let pre = Memory::read()?;
    let start = Instant::now();
    let sleeping = e.sleep(1)?;
    let sleep_s = start.elapsed().as_secs_f64();
    let blocked = e.forward(p).is_err();
    let start = Instant::now();
    e.wake_up()?;
    let wake_s = start.elapsed().as_secs_f64();
    let awake = Memory::read()?;
    let after = e.generate(&[p], 64, OFF, true)?;
    let on = e.generate(&[p], 128, ON, false)?;
    let logits_exact = before.first_logits[0]
        .iter()
        .zip(&after.first_logits[0])
        .all(|(a, b)| a.to_bits() == b.to_bits());
    let replay = before.tokens == after.tokens;
    let verify_replay = draft.tokens == on.tokens && draft.accepted == on.accepted;
    let vram_restored = pre.vram_mib == awake.vram_mib;
    let passed = prefix_ok
        && blocked
        && replay
        && verify_replay
        && logits_exact
        && vram_restored
        && sleeping.vram_mib.iter().all(|&m| m <= 1024)
        && sleeping.rss_bytes.max(sleeping.cgroup_bytes) <= 28 << 30;
    eprintln!(
        "VMM sleep {sleep_s:.3}s {sleeping:?}, wake {wake_s:.3}s, replay {replay}, draft {verify_replay}"
    );
    Ok(
        json!({"pass":passed,"before":pre,"sleeping":sleeping,"after":awake,"sleep_s":sleep_s,"wake_s":wake_s,
        "l2_bytes_before_sleep":stored,"l2_hit_matches":prefix_ok,"generation_blocked_asleep":blocked,
        "restored_vram":vram_restored,"first_logits_bit_exact":logits_exact,
        "spec_off_replay":compare(&before.tokens[0],&after.tokens[0]),"dflash2_ids_and_acceptance_exact":verify_replay}),
    )
}

fn live(parity_only: bool) -> Result<Value> {
    let prompts = fixture("prompts.json")?;
    let off = fixture("golden_spec_off.json")?;
    let on = fixture("golden_dflash2.json")?;
    let meta = fixture("baseline_meta.json")?;
    let ids: Vec<Vec<i32>> = NAMES
        .iter()
        .map(|&name| serde_json::from_value(prompts[name]["input_token_ids"].clone()))
        .collect::<serde_json::Result<_>>()?;
    let (mut e, boot) = boot()?;
    let batch = ids
        .iter()
        .map(Vec::as_slice)
        .cycle()
        .take(8)
        .collect::<Vec<_>>();
    let mut golden = json!({});
    let mut parity = json!({});
    let mut baselines = json!({});
    let mut hits = 0;
    let mut total = 0;
    let mut sum = 0.;
    let mut min_cos: f64 = 1.;
    let mut same = true;
    let mut timings = json!({});
    let mut off_runs = Vec::new();
    let mut on_runs = Vec::new();
    for size in [1, 4, 8] {
        if parity_only && size > 1 && env::var_os("BS_ALL").is_none() {
            break;
        }
        for opts in [OFF, ON] {
            e.generate(&batch[..size], 2, opts, false)?;
        }
        if size == 1 {
            for (i, name) in NAMES.into_iter().enumerate() {
                let p = batch[i];
                if off[name]["input_token_ids"] != prompts[name]["input_token_ids"]
                    || on[name]["input_token_ids"] != prompts[name]["input_token_ids"]
                {
                    return Err("fixture prompt mismatch".into());
                }
                let a = e.generate(&[p], 64, OFF, true)?;
                let b = e.generate(&[p], 128, ON, false)?;
                let g: Vec<i32> = serde_json::from_value(off[name]["generated_token_ids"].clone())?;
                let d: Vec<i32> = serde_json::from_value(on[name]["generated_token_ids"].clone())?;
                let lp = prefill(&a.first_logits[0], &off[name]["top_logprobs"][0])?;
                let cmp = compare(&a.tokens[0], &g);
                let internal = compare(&a.tokens[0], &b.tokens[0][..64]);
                let n = cmp["matches"].as_u64().unwrap();
                hits += usize::from(lp["top1"] == true);
                total += n;
                sum += lp["mae"].as_f64().unwrap();
                min_cos = min_cos.min(lp["cosine"].as_f64().unwrap());
                same &= internal["matches"] == 64;
                eprintln!(
                    "{name} golden {n}/64, first {}, MAE {:.6}, OFF/ON {}/64",
                    cmp["first_mismatch"],
                    lp["mae"].as_f64().unwrap(),
                    internal["matches"]
                );
                golden[name] = json!({"prefill":lp,"greedy":cmp,"run":a,"timing":metrics(std::slice::from_ref(&a))});
                parity[name] = json!({"off_vs_on":internal,"versus_vllm_dflash2":compare(&b.tokens[0],&d),"run":b,"timing":metrics(std::slice::from_ref(&b))});
                baselines[name] = json!({"spec_off":off[name]["tok_s"],"dflash2":on[name]["tok_s"],
                    "off_decode":off[name]["decode_tok_s"],"on_decode":on[name]["decode_tok_s"],
                    "mean_acceptance_length":on[name]["speculative_decoding"]["mean_acceptance_length"]});
                off_runs.push(a);
                on_runs.push(b);
            }
            timings["1"] = json!({"spec_off":metrics(&off_runs),"dflash2":metrics(&on_runs)});
        } else {
            let a = e.generate(&batch[..size], 64, OFF, false)?;
            let b = e.generate(&batch[..size], 128, ON, false)?;
            let mut rows = Vec::new();
            for i in 0..size {
                let cmp = compare(&a.tokens[i], &b.tokens[i][..64]);
                same &= cmp["matches"] == 64 && a.tokens[i] == off_runs[i % 4].tokens[0];
                rows.push(json!({"prompt":NAMES[i%4],"off_vs_on":cmp,"off_vs_b1":compare(&a.tokens[i],&off_runs[i%4].tokens[0]),
                    "on_vs_b1":compare(&b.tokens[i],&on_runs[i%4].tokens[0])}));
            }
            timings[size.to_string()] = json!({"spec_off":metrics(std::slice::from_ref(&a)),"dflash2":metrics(std::slice::from_ref(&b)),
                "comparisons":rows,"spec_off_run":a,"dflash2_run":b});
        }
        let t = &timings[size.to_string()];
        eprintln!(
            "B={size}   OFF {:.2}   ON {:.2} tok/s   alpha {:.4}",
            t["spec_off"]["tok_s"].as_f64().unwrap(),
            t["dflash2"]["tok_s"].as_f64().unwrap(),
            t["dflash2"]["alpha"].as_f64().unwrap()
        );
    }
    // Keep teacher forcing and full D2H logit transfers out of timing.
    if !parity_only {
        for (name, p) in NAMES.into_iter().zip(&ids) {
            let g: Vec<i32> = serde_json::from_value(off[name]["generated_token_ids"].clone())?;
            let mut trace = Vec::new();
            let mut matches = 0;
            e.score_continuation(p, &g, |i, row| {
                let mut best = 0;
                for j in 1..row.len() {
                    if row[j] > row[best] { best = j; }
                }
                matches += usize::from(best == g[i] as usize);
                let z = logsumexp(row);
                let lp = |id: usize| f64::from(row[id])-z;
                trace.push(json!({"step":i, "expected":g[i],"predicted":best,
                    "predicted_logprob":lp(best),"expected_id_logprob":lp(g[i] as usize),
                    "golden_top2":off[name]["top_logprobs"][i].as_array().map(|x|&x[..x.len().min(2)])}));
            })?;
            golden[name]["teacher_forced"] = json!({"matches":matches,"steps":trace});
        }
    }
    let sleep = if parity_only {
        Value::Null
    } else {
        sleep_test(&mut e, batch[0], &off_runs[0], &on_runs[0])?
    };
    drop(e);
    Ok(
        json!({"fixture_dir":FIXTURES,"vllm":{"version":meta["vllm_version"],"sampling":meta["sampling"],"method":meta["method"],
        "modes":meta["modes"],"observed":baselines,"supplied_comparison":{"boot_s":[60,90],"b1_off":[95,98],"b1_on":[215,286],"b8_on":551.4}},
        "boot":boot,
        "gate1":{"pass":hits==4&&sum/4.<0.05&&min_cos>=0.999&&total==256,
            "top1_matches":hits,"mean_abs_error":sum/4.,"minimum_cosine":min_cos,"token_matches":total,
            "prompts":golden},
        "gate2":{"parity_pass":same,"prompts":parity,"timings":timings},
        "gate3":sleep}),
    )
}

// Emit every valid FP32 logit from a fixed, teacher-forced history. The
// binary stream makes a byte comparison across kernel revisions possible.
fn dump_logits() -> Result<()> {
    use std::io::{self, Write};
    let golden = fixture("golden_spec_off.json")?;
    let (mut engine, _) = boot()?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut row = Vec::new();
    for name in NAMES {
        let mut result = Ok(());
        let entry = &golden[name];
        let prompt: Vec<i32> = serde_json::from_value(entry["input_token_ids"].clone())?;
        let tokens: Vec<i32> = serde_json::from_value(entry["generated_token_ids"].clone())?;
        engine.score_continuation(&prompt, &tokens, |_, values| {
            row.clear();
            for v in values {
                row.extend_from_slice(&v.to_le_bytes());
            }
            if result.is_ok() {
                result = out.write_all(&row);
            }
        })?;
        result?;
    }
    out.flush()?;
    Ok(())
}

fn bench_off() -> Result<()> {
    let golden = fixture("golden_spec_off.json")?;
    let (mut engine, _) = boot()?;
    let mut runs = Vec::new();
    for name in NAMES {
        let entry = &golden[name];
        let prompt: Vec<i32> = serde_json::from_value(entry["input_token_ids"].clone())?;
        let tokens: Vec<i32> = serde_json::from_value(entry["generated_token_ids"].clone())?;
        if runs.is_empty() {
            engine.generate(&[&prompt], 2, OFF, false)?;
        }
        let g = engine.generate(&[&prompt], 64, OFF, true)?;
        if g.tokens[0] != tokens {
            return Err(format!(
                "{name} mismatch {}",
                compare(&g.tokens[0], &tokens)["first_mismatch"]
            )
            .into());
        }
        runs.push(g);
    }
    println!("{}", metrics(&runs));
    Ok(())
}

fn main() -> Result<()> {
    match env::args().nth(1).as_deref() {
        Some("--logits") => dump_logits()?,
        Some("--off") => bench_off()?,
        Some("--seq") => {
            loader::release_checkpoint_pages()?;
            let files = file_residency()?;
            let (bytes, seconds) = loader::sequential_read()?;
            loader::release_checkpoint_pages()?;
            let mb_s = bytes as f64 / 1e6 / seconds;
            eprintln!("903 tensor sequential pread {bytes} bytes in {seconds:.3}s, {mb_s:.2} MB/s");
            println!(
                "{}",
                json!({"files_before_open":files,"tensor_count":903,"bytes":bytes,"seconds":seconds,"MB_s":mb_s,"required_MB_s_for_15s":bytes as f64/15e6})
            );
        }
        Some("--live") => println!("{}", live(false)?),
        Some("--parity") => println!("{}", live(true)?),
        Some("--boot") => {
            let (mut e, mut data) = boot()?;
            let prompts = fixture("prompts.json")?;
            let p: Vec<i32> = serde_json::from_value(prompts[NAMES[0]]["input_token_ids"].clone())?;
            data["first_ids"] = json!(e.generate(&[&p], 2, OFF, false)?.tokens[0]);
            println!("{data}");
        }
        None => report::run()?,
        _ => {
            return Err(
                "usage: inkling2_verify [--live|--parity|--off|--logits|--boot|--seq]".into(),
            );
        }
    }
    Ok(())
}
