//! CT211 live acceptance runner. Build with --release. The supervisor
//! checks for residual contexts after the CUDA-owning child has exited.
use ptx_ffi::qwen4::{
    Config, Engine, Generation, Memory, Result, Sampling, loader, logsumexp,
};
use serde_json::{Value, json};
use std::{
    env, fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};
const ROOT: &str = "/data/barbatos-serve";
const REPORT: &str = "/data/barbatos-serve/target/qwen4_e2e_report.json";
const KEYS: [&str; 4] = ["p0_hello", "p1_code", "p2_ko", "p3_reason"];
const N: usize = 64;
fn fixture(name: &str) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(format!(
        "{ROOT}/fixtures/qwen4_golden/{name}.json"
    ))?)?)
}
fn numbers(v: &Value) -> Result<Vec<u32>> {
    Ok(serde_json::from_value(v.clone())?)
}
fn paths() -> Vec<PathBuf> {
    let mut files = (1..=11)
        .map(|i| Path::new(loader::TARGET).join(format!("model-{i:05}-of-00011.safetensors")))
        .collect::<Vec<_>>();
    files.push(Path::new(loader::DRAFT).join("model.safetensors"));
    files
}
fn evict() -> Result<()> {
    loader::release_checkpoint_cache(Path::new(loader::TARGET), Some(Path::new(loader::DRAFT)))
}
fn resident(files: &[PathBuf]) -> Result<u64> {
    let out = Command::new("fincore")
        .args(["--bytes", "--noheadings", "--output", "RES"])
        .args(files)
        .output()?;
    if !out.status.success() {
        return Err("fincore failed".into());
    }
    let mut n = 0;
    for line in std::str::from_utf8(&out.stdout)?.lines() {
        n += line.trim().parse::<u64>()?;
    }
    Ok(n)
}
fn compare(x: &[u32], y: &[u32]) -> Value {
    let equal = x.iter().zip(y).filter(|(a, b)| a == b).count();
    let first = x.iter().zip(y).position(|(a, b)| a != b);
    json!({"matches":equal,"tokens":x.len(),"first_mismatch_zero_based":first,
        "actual_at_mismatch":first.map(|i|x[i]),"expected_at_mismatch":first.map(|i|y[i])})
}
fn top20(row: &[f32], gold: &Value) -> Result<(f64, f64, Value)> {
    let expected: Vec<(usize, f64)> = serde_json::from_value(gold.clone())?;
    if expected.len() != 20 || !row.iter().all(|v| v.is_finite()) {
        return Err("invalid top-20 inputs".into());
    }
    let z = logsumexp(row);
    let (mut dot, mut xx, mut yy, mut mae) = (0., 0., 0., 0.);
    let mut pairs = Vec::new();
    for (id, y) in expected {
        let x = f64::from(*row.get(id).ok_or("invalid oracle token")?) - z;
        dot += x * y;
        xx += x * x;
        yy += y * y;
        mae += (x - y).abs();
        pairs.push([json!(id), json!(x), json!(y)]);
    }
    Ok((dot / (xx * yy).sqrt(), mae / 20., json!(pairs)))
}
fn rate(g: &Generation) -> Value {
    let steps = g.accepted.iter().flatten().count();
    let accepted: usize = g.accepted.iter().flatten().sum();
    let n: usize = g.tokens.iter().map(Vec::len).sum();
    json!({"batch":g.tokens.len(),"tokens":n,"prefill_s":g.prefill_s,"decode_s":g.decode_s,
        "tok_s":n as f64/(g.prefill_s+g.decode_s),"decode_tok_s":(n-g.tokens.len()) as f64/g.decode_s,
        "iterations":g.accepted.len(),"sequence_steps":steps,"accepted_proposals":accepted,
        "mean_acceptance_length":1.+accepted as f64/steps as f64})
}
// The oracle runs an entire warmup request and chooses the median of
// three fresh generations. Keep all the timings, including PLE faults on
// the first request. No KV state or generated prefix is reused.
fn measure_rate(
    engine: &mut Engine,
    prompts: &[&[u32]],
    tokens: usize,
    params: Sampling,
) -> Result<(Generation, Value)> {
    let read = prompts.len() == 1;
    let warmup = engine.generate(prompts, tokens, params, read)?;
    let mut runs = Vec::new();
    for _ in 0..3 {
        let run = engine.generate(prompts, tokens, params, read)?;
        if run.tokens != warmup.tokens || run.accepted != warmup.accepted {
            return Err("Qwen4 tokens or acceptance changed between trials".into());
        }
        runs.push(run);
    }
    let timings = runs.iter().map(rate).collect::<Vec<_>>();
    runs.sort_by(|a, b| (a.prefill_s + a.decode_s).total_cmp(&(b.prefill_s + b.decode_s)));
    let selected = runs.swap_remove(1);
    let mut metrics = rate(&selected);
    metrics["warmup"] = rate(&warmup);
    metrics["trial_timings"] = json!(timings);
    Ok((selected, metrics))
}
fn save(report: &Value) -> Result<()> {
    fs::write(format!("{REPORT}.tmp"), serde_json::to_vec_pretty(report)?)?;
    fs::rename(format!("{REPORT}.tmp"), REPORT)?;
    Ok(())
}
fn measure(report: &mut Value) -> Result<()> {
    let prompts = fixture("prompts")?;
    let off = fixture("golden_spec_off")?;
    let on = fixture("golden_dflash2")?;
    let meta = fixture("baseline_meta")?;
    let ids: Vec<_> = KEYS
        .iter()
        .map(|&key| numbers(&prompts[key]["input_token_ids"]))
        .collect::<Result<_>>()?;
    let files = paths();
    evict()?;
    let before = resident(&files)?;
    let start = Instant::now();
    let mut engine = Engine::new(Config::default())?;
    let ready = start.elapsed().as_secs_f64();
    let loaded = Memory::read()?;
    report["boot"] = json!({"ready_s":ready,"resident_bytes_before_open":before,
        "vllm_s":189,"vllm_version":meta["vllm_version"],"memory":loaded,"graphs":[1,4,8],"tp":2,
        "target":loader::TARGET,"draft":loader::DRAFT,"kv":Config::default().kv,
        "max_batch":Config::default().max_batch,"max_model_len":Config::default().max_model_len});
    eprintln!("ready {ready:.3}s, resident before open {before}, {loaded:?}");
    save(report)?;
    let draft = Sampling {
        dflash: true,
        ..Default::default()
    };
    let mut expected = Vec::new();
    let mut first = 0;
    let mut total = 0;
    let mut exact = 0;
    let mut good = true;
    let mut fast = true;
    for (i, key) in KEYS.into_iter().enumerate() {
        let p = &ids[i];
        let gold = numbers(&off[key]["generated_token_ids"])?;
        if gold.len() != N
            || !numbers(&on[key]["generated_token_ids"])?.starts_with(&gold)
            || *p != numbers(&off[key]["input_token_ids"])?
        {
            return Err("golden fixture mismatch".into());
        }
        let (a, off_rate) = measure_rate(&mut engine, &[p], N, Sampling::default())?;
        let (b, on_rate) = measure_rate(&mut engine, &[p], N, draft)?;
        let baseline_tokens = numbers(&on[key]["generated_token_ids"])?.len();
        let (longer, baseline_rate) = measure_rate(&mut engine, &[p], baseline_tokens, draft)?;
        if !longer.tokens[0].starts_with(&b.tokens[0]) {
            return Err("DFlash2 prefix changed with generation length".into());
        }
        let (cos, mae, pairs) = top20(&a.first_logits[0], &off[key]["next_token_top_logprobs"])?;
        let matches = compare(&a.tokens[0], &gold);
        let num = matches["matches"].as_u64().unwrap();
        first += usize::from(a.tokens[0][0] == gold[0]);
        total += num;
        good &= num >= 60 && cos >= 0.999 && mae < 0.05;
        let parity = compare(&b.tokens[0], &a.tokens[0]);
        exact += parity["matches"].as_u64().unwrap();
        fast &= on_rate["tok_s"].as_f64() > off_rate["tok_s"].as_f64();
        eprintln!(
            "{key} golden {num}/64 cos {cos:.6} MAE {mae:.5}, ON/OFF {}/64, {:.1} -> {:.1} tok/s",
            parity["matches"],
            off_rate["tok_s"].as_f64().unwrap(),
            on_rate["tok_s"].as_f64().unwrap()
        );
        report["gate1"]["prompts"][key] = json!({"golden":matches,"first_top1":a.tokens[0][0]==gold[0],
            "top20_cosine":cos,"top20_mae":mae,"token_id_actual_expected_logprob":pairs,"tokens":a.tokens[0]});
        report["gate2"]["prompts"][key] = json!({"spec_off":off_rate,"dflash2":on_rate,"parity":parity,
            "tokens":b.tokens[0],"vllm_off_tok_s":off[key]["tok_s"],"vllm_dflash2_tok_s":on[key]["tok_s"],
            "vllm_dflash2_tokens":baseline_tokens,"dflash2_at_vllm_length":baseline_rate,
            "decode_iterations_accepted_before_truncation":b.accepted});
        expected.push(a);
        save(report)?;
    }
    report["gate1"]["first_matches"] = json!(first);
    report["gate1"]["matches"] = json!(total);
    report["gate1"]["passed"] = json!(good && first == 4);
    report["gate2"]["matches"] = json!(exact);
    let mut batch_rates = vec![];
    for n in [4, 8] {
        let prompts = ids
            .iter()
            .map(Vec::as_slice)
            .cycle()
            .take(n)
            .collect::<Vec<_>>();
        let (run, mut metrics) = measure_rate(&mut engine, &prompts, N, draft)?;
        let same = run
            .tokens
            .iter()
            .enumerate()
            .all(|(i, y)| *y == expected[i % 4].tokens[0]);
        metrics["identical_to_b1_off"] = json!(same);
        eprintln!(
            "B{n} {}/s, decode {}/s, identical={same}",
            metrics["tok_s"], metrics["decode_tok_s"]
        );
        batch_rates.push(metrics);
    }
    report["gate2"]["batch_prompt_order"] = json!(KEYS);
    report["gate2"]["protocol"] = json!(
        "One full warmup, median of three timed generations including prefill. Each request starts from an empty KV cache."
    );
    report["gate2"]["batches"] = json!(batch_rates);
    report["gate2"]["vllm_b8_tok_s"] = json!(502);
    report["gate2"]["faster_than_off_all_prompts"] = json!(fast);
    report["gate2"]["boot_below_15s"] = json!(ready < 15.);
    report["gate2"]["passed"] = json!(
        exact == 256
            && ready < 15.
            && fast
            && batch_rates.iter().all(|b| b["identical_to_b1_off"] == true)
            && batch_rates[1]["tok_s"].as_f64().unwrap() >= 502.
    );
    save(report)?;
    let ple = &files[..5];
    let before = resident(ple)?;
    let awake = Memory::read()?;
    let start = Instant::now();
    let mem = engine.sleep(1)?;
    let sleep_s = start.elapsed().as_secs_f64();
    let dropped = resident(ple)?;
    report["gate3"] = json!({"before":awake,"sleep":mem,"sleep_s":sleep_s,"backup_bytes":0,
        "ple_resident_before":before,"ple_resident_asleep":dropped});
    save(report)?;
    let start = Instant::now();
    engine.wake_up()?;
    let wake_s = start.elapsed().as_secs_f64();
    let restored = Memory::read()?;
    let mut replay = 0;
    let mut bitwise = true;
    for (i, p) in ids.iter().enumerate() {
        let after = engine.generate(&[p], N, draft, true)?;
        let a = &expected[i];
        replay += after.tokens[0]
            .iter()
            .zip(&a.tokens[0])
            .filter(|(x, y)| x == y)
            .count();
        bitwise &= a.first_logits[0]
            .iter()
            .zip(&after.first_logits[0])
            .all(|(x, y)| x.to_bits() == y.to_bits());
    }
    let refaulted = resident(ple)?;
    let safe = mem.vram_mib.iter().all(|&v| v <= 1024) && mem.cgroup_bytes <= 28 << 30;
    let back = restored
        .vram_mib
        .iter()
        .zip(loaded.vram_mib)
        .all(|(&a, b)| a.abs_diff(b) <= 128);
    let g = &mut report["gate3"];
    g["wake"] = json!(restored);
    g["wake_s"] = json!(wake_s);
    g["post_wake_matches"] = json!(replay);
    g["bit_exact_prefill_logits"] = json!(bitwise);
    g["ple_resident_after_replay"] = json!(refaulted);
    g["passed"] = json!(
        safe && back
            && before > 0
            && dropped == 0
            && refaulted > dropped
            && bitwise
            && replay == 256
    );
    eprintln!(
        "sleep {mem:?}, wake {wake_s:.2}s, replay {replay}/256, PLE {before} -> {dropped} -> {refaulted}"
    );
    save(report)
}
fn sass() -> Result<Value> {
    let path = Path::new(env!("OUT_DIR")).join("libptx_kernels.a");
    let local = Path::new(ROOT).join("bench-build/toolkit/usr/local/cuda-13.3/bin/cuobjdump");
    let mut cmd = Command::new(if local.exists() {
        local.as_path()
    } else {
        Path::new("cuobjdump")
    })
    .arg("--dump-sass")
    .arg(&path)
    .stdout(Stdio::piped())
    .spawn()?;
    let (mut count, mut stl, mut ldl, mut omma, mut routed) = (0, 0, 0, 0, 0);
    let mut q4 = false;
    for line in BufReader::new(cmd.stdout.take().unwrap()).lines() {
        let line = line?;
        if line.contains("Function :") {
            count += 1;
            q4 = line.contains("qwen4_moe") && line.contains("routed");
        }
        for op in line.split_whitespace() {
            match op.split('.').next() {
                Some("STL") => stl += 1,
                Some("LDL") => ldl += 1,
                _ if op.starts_with("OMMA.SF.") => {
                    omma += 1;
                    routed += i32::from(q4);
                }
                _ => {}
            }
        }
    }
    let ok = cmd.wait()?.success() && count > 149 && stl == 0 && ldl == 0 && routed > 0;
    Ok(
        json!({"archive":path,"functions":count,"STL":stl,"LDL":ldl,"OMMA.SF":omma,"qwen4_routed_omma":routed,"passed":ok}),
    )
}
fn supervisor() -> Result<()> {
    let mut r = json!({"passed":false});
    save(&r)?;
    let status = Command::new(env::current_exe()?)
        .arg("--measure")
        .status()?;
    r = serde_json::from_slice(&fs::read(REPORT)?)?;
    // The next model's sleep accounting includes file cache charged to
    // this cgroup. Release our mappings only after the CUDA child exits.
    evict()?;
    let mut ok = status.success();
    let code = sass()?;
    ok &= code["passed"] == true;
    r["gate4"]["sass"] = code;
    let ct_tools = Path::new(ROOT).join("target/tools/bin");
    let mut tools = vec![ct_tools];
    tools.extend(env::split_paths(&env::var_os("PATH").unwrap_or_default()));
    let tool_path = env::join_paths(&tools)?;
    for args in [
        "fmt --all -- --check",
        "clippy --workspace --all-targets -- -D warnings",
        "test --workspace -- --test-threads=1",
        "build --workspace --release",
    ] {
        let log = format!(
            "{ROOT}/target/qwen4_{}.log",
            args.split_whitespace().next().unwrap()
        );
        let file = fs::File::create(&log)?;
        let success = Command::new("cargo")
            .env("PATH", &tool_path)
            .env("CARGO_TARGET_DIR", format!("{ROOT}/target"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
            .args(args.split_whitespace())
            .stdout(file.try_clone()?)
            .stderr(file)
            .status()?
            .success();
        ok &= success;
        eprintln!("cargo {args} success={success}");
        r["gate4"]["cargo"][args] = json!({"passed":success,"log":log});
        save(&r)?;
    }
    let mem = Memory::read()?;
    let smi = Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid", "--format=csv,noheader,nounits"])
        .output()?;
    let procs = std::str::from_utf8(&smi.stdout)?.lines().count();
    ok &= smi.status.success() && procs == 0 && mem.vram_mib == [2, 2];
    r["gate4"]["exit"] = json!({"vram_mib":mem.vram_mib,"processes":procs});
    r["gate4"]["passed"] = json!(ok);
    let passed = ok && (1..=3).all(|i| r[format!("gate{i}")]["passed"] == true);
    r["passed"] = json!(passed);
    save(&r)?;
    eprintln!("{REPORT}");
    if !passed {
        return Err("Qwen4 acceptance gates failed".into());
    }
    Ok(())
}
fn main() -> Result<()> {
    if env::args().nth(1).as_deref() != Some("--measure") {
        return supervisor();
    }
    let mut r = json!({"passed":false,"temperature":0.0,"ignore_eos":true,"tokens_per_prompt":N});
    if let Err(e) = measure(&mut r) {
        r["error"] = json!(e.to_string());
        save(&r)?;
        return Err(e);
    }
    Ok(())
}
