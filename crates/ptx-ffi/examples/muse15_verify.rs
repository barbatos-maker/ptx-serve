//! Pair 5C, live CT211 acceptance. Source the CT211 profile, then run
//! cargo run --release -p ptx-ffi --example muse15_verify
//! The GPU phase runs in a separate process so the final driver check
//! also catches leaked servers and contexts from workspace tests.
use ptx_ffi::muse_glimmer::{
    Allocation, Config, Engine, Generation, KvCompressionConfig, KvDtype, Memory, Result, Sampling,
    loader::{ASSISTANT, TARGET15},
    logsumexp, top20,
};
use serde_json::{Value, json};
use std::{
    env, fs,
    io::{BufRead, BufReader},
    path::Path,
    process::{Command, Stdio},
    time::{Duration, Instant},
};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
const TARGET: &str = "/data/barbatos-serve/target";
const REPORT: &str = "/data/barbatos-serve/target/muse15_e2e_report.json";
const FIXTURES: &str = "/data/barbatos-serve/fixtures/muse15_golden";
const KEYS: [&str; 4] = ["p0_hello", "p1_code", "p2_ko", "p3_reason"];

fn fixture(name: &str) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(format!(
        "{FIXTURES}/{name}.json"
    ))?)?)
}
fn write(v: &Value) -> Result<()> {
    let temp = format!("{REPORT}.tmp");
    fs::write(&temp, serde_json::to_vec_pretty(v)?)?;
    Ok(fs::rename(temp, REPORT)?)
}
fn compare<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x == y).count()
}
fn cosine<T: Copy + Into<f64>>(a: &[T], b: &[T]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0., 0., 0.);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x.into(), y.into());
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa * bb).sqrt()
}
fn open(cfg: Config) -> Result<Engine> {
    Engine::open_pair(cfg, Path::new(TARGET15), Some(Path::new(ASSISTANT)))
}
fn greedy(dflash: bool) -> Sampling {
    Sampling {
        dflash,
        ..Sampling::default()
    }
}
fn rate(g: &Generation) -> [f64; 2] {
    let n = g.tokens[0].len();
    let b = g.tokens.len();
    [
        (b * n) as f64 / (g.decode_s + g.prefill_s),
        (b * (n - 1)) as f64 / g.decode_s,
    ]
}
fn timing(g: &Generation) -> Value {
    let [total, decode] = rate(g);
    json!({"prefill_s":g.prefill_s,"decode_s":g.decode_s,"tok_s":total,"decode_tok_s":decode,"steps":g.accepted.len()})
}
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.
}
struct Record {
    prompt: Vec<u32>,
    off: Generation,
    on: Generation,
}
fn golden(engine: &mut Engine, report: &mut Value) -> Result<Vec<Record>> {
    let prompts = fixture("prompts")?;
    let target = fixture("golden_spec_off")?;
    let spec = fixture("golden_dflash2")?;
    let mut logs = json!({});
    let mut pairs = json!({});
    let mut matched = 0;
    let mut exact = 0;
    let mut top1 = 0;
    let mut means = 0.;
    let mut good = true;
    let mut same_acceptance = true;
    let mut matched_long = 0;
    let mut records = Vec::new();
    for key in KEYS {
        let prompt: Vec<u32> = serde_json::from_value(prompts[key]["input_token_ids"].clone())?;
        let ids: Vec<u32> = serde_json::from_value(target[key]["generated_token_ids"].clone())?;
        let speculative: Vec<u32> =
            serde_json::from_value(spec[key]["generated_token_ids"].clone())?;
        let scores: Vec<(usize, f64)> =
            serde_json::from_value(target[key]["next_token_top_logprobs"].clone())?;
        if ids.len() != 64
            || speculative.len() != 128
            || ids != speculative[..64]
            || scores.len() != 20
            || [&target, &spec]
                .iter()
                .any(|row| row[key]["input_token_ids"] != prompts[key]["input_token_ids"])
        {
            return Err(format!("inconsistent fixtures for {key}").into());
        }
        let off = engine.generate(&[&prompt], 64, greedy(false), true)?;
        let on = engine.generate(&[&prompt], 128, greedy(true), true)?;
        let logits = &off.first_logits[0];
        let top = top20(logits)?;
        let z = logsumexp(logits);
        let expected: Vec<_> = scores.iter().map(|x| x.1).collect();
        let actual: Vec<_> = scores.iter().map(|x| f64::from(logits[x.0]) - z).collect();
        let cos = cosine(&expected, &actual);
        let mae = expected
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
            / 20.;
        let matches = compare(&off.tokens[0], &ids);
        matched += matches;
        top1 += usize::from(top[0].0 as usize == scores[0].0 && off.tokens[0][0] == ids[0]);
        good &= matches >= 60 && mae < 0.05 && cos >= 0.9999;
        logs[key] = json!({"timing":timing(&off),"top20":top,"top20_logprob_cosine":cos,"mae":mae,
            "generated_token_ids":off.tokens[0],"matches_64":matches});
        let accepted: Vec<_> = on.accepted.iter().map(|v| v[0]).collect();
        let mean = 1. + accepted.iter().sum::<usize>() as f64 / accepted.len() as f64;
        let equal = compare(&off.tokens[0], &on.tokens[0]);
        exact += equal;
        means += mean;
        let reference = spec[key]["mean_acceptance_length"]
            .as_f64()
            .ok_or("missing reference acceptance")?;
        matched_long += compare(&on.tokens[0], &speculative);
        let trace_matches = json!(accepted) == spec[key]["accepted_per_step"];
        same_acceptance &= (mean - reference).abs() < 1e-6;
        pairs[key] = json!({"timing":timing(&on),"spec_off_matches_64":equal,
            "golden_matches_128":compare(&on.tokens[0],&speculative),"accepted_per_step":accepted,
            "golden_acceptance_length":reference,"mean_acceptance_length":mean,
            "identical_acceptance_trace":trace_matches,"generated_token_ids":on.tokens[0]});
        eprintln!(
            "{key} golden {matches}/64, internal {equal}/64, top20 MAE {mae:.7}, acceptance {mean:.4}"
        );
        records.push(Record { prompt, off, on });
    }
    report["gate1"] =
        json!({"passed":good&&top1==4,"top1":top1,"matches_256":matched,"prompts":logs});
    report["gate2"]["parity"] = json!({"passed":exact==256&&same_acceptance&&matched_long==512,
        "matches_256":exact, "golden_matches_512":matched_long, "tokens_match": exact==256 && matched_long==512,
        "acceptance_lengths_exact":same_acceptance,
        "mean_of_prompt_acceptance_lengths":means/4.,"prompts":pairs});
    write(report)?;
    Ok(records)
}

fn throughput(engine: &mut Engine, rows: &[Record]) -> Result<Value> {
    let meta = fixture("baseline_meta")?;
    let mut metrics = json!({});
    let mut passed = true;
    for (mode, enable, n, targets) in [
        ("spec_off", false, 64, [44., 150., 260.]),
        ("dflash2", true, 128, [130., 260., 360.]),
    ] {
        for (b, target) in [1, 4, 8].into_iter().zip(targets) {
            let mut trials = vec![];
            let mut rates = vec![];
            let mut consistent = true;
            if b == 1 {
                // The parity pass has warmed both graphs. Match the oracle's
                // median of per-prompt medians with three timed trials each.
                for (key, record) in KEYS.into_iter().zip(rows) {
                    let expected = if enable { &record.on } else { &record.off };
                    let mut runs = Vec::new();
                    let mut per_prompt = Vec::new();
                    for _ in 0..3 {
                        let g = engine.generate(&[&record.prompt], n, greedy(enable), false)?;
                        consistent &= g.tokens == expected.tokens;
                        runs.push(timing(&g));
                        per_prompt.push(rate(&g));
                    }
                    let total = median(per_prompt.iter().map(|v| v[0]).collect());
                    let decode = median(per_prompt.iter().map(|v| v[1]).collect());
                    rates.push([total, decode]);
                    trials.push(
                        json!({"prompt":key, "tok_s":total, "decode_tok_s":decode, "runs":runs}),
                    );
                }
            } else {
                let batch = rows
                    .iter()
                    .cycle()
                    .take(b)
                    .map(|r| r.prompt.as_slice())
                    .collect::<Vec<_>>();
                for _ in 0..3 {
                    let g = engine.generate(&batch, n, greedy(enable), false)?;
                    for (ids, r) in g.tokens.iter().zip(rows.iter().cycle()) {
                        consistent &= *ids == if enable { &r.on } else { &r.off }.tokens[0];
                    }
                    trials.push(timing(&g));
                    rates.push(rate(&g));
                }
            }
            let total = median(rates.iter().map(|x| x[0]).collect());
            let decode = median(rates.iter().map(|x| x[1]).collect());
            let reference = meta["throughput_tok_s"][mode][b.to_string()]
                .as_f64()
                .ok_or("missing reference throughput")?;
            let ok = consistent && total >= target && decode >= target;
            passed &= ok;
            metrics[mode][b.to_string()] = json!({"passed":ok,"tokens_per_sequence":n,"target":target,
                "reference_tok_s":reference,"speedup":total/reference,"matches_batch_one":consistent,
                "tok_s":total,"decode_tok_s":decode,"trials":trials});
            eprintln!("{mode} B={b} total {total:.2}, decode {decode:.2} tok/s, target {target}");
        }
    }
    Ok(json!({"passed":passed,"measurements":metrics,
        "method":"Median of four per-prompt medians (three runs each) at B=1 and three full-batch runs at B=4/8. Includes prefill, counts only published tokens. Decode excludes the first token. B=8 repeats the four prompts, sharing identical prefills. Requests decode independently until completion."}))
}

fn replay(engine: &mut Engine, rows: &[Record], allocation: Allocation) -> Result<Value> {
    let sleep = engine.sleep(1)?;
    let va_sleep = engine.allocation()?;
    let start = Instant::now();
    engine.wake_up()?;
    let wake = start.elapsed().as_secs_f64();
    let after = engine.allocation()?;
    let same = allocation == after && allocation == va_sleep;
    let mut matches = [0usize; 2];
    let mut bitwise = true;
    for r in rows {
        for (i, prior) in [&r.off, &r.on].iter().enumerate() {
            let g = engine.generate(&[&r.prompt], 64, greedy(i == 1), true)?;
            matches[i] += compare(&g.tokens[0], &prior.tokens[0]);
            bitwise &= g.first_logits[0]
                .iter()
                .zip(&prior.first_logits[0])
                .all(|(x, y)| x.to_bits() == y.to_bits());
        }
    }
    let ok = same
        && matches == [256, 256]
        && bitwise
        && sleep.cgroup_bytes <= 28 << 30
        && sleep.vram_mib.iter().all(|&v| v <= 1024);
    eprintln!("VMM sleep {sleep:?}, wake {wake:.3}s, replay {matches:?}");
    Ok(
        json!({"passed":ok,"before":allocation,"sleep":sleep,"after":after,"same_virtual_addresses":same,
        "wake_s":wake,"first_logits_bit_exact":bitwise,"spec_off_matches":matches[0],"dflash2_matches":matches[1]}),
    )
}

fn hybrid(rows: &[Record]) -> Result<Value> {
    let cfg = Config {
        max_model_len: 1048576,
        max_batch: 1,
        kv: KvCompressionConfig {
            k_dtype: KvDtype::Nvfp4,
            v_dtype: KvDtype::Nvfp4,
            swa_k_dtype: Some(KvDtype::Bf16),
            swa_v_dtype: Some(KvDtype::Bf16),
            ..Default::default()
        },
        graphs: true,
    };
    let mut engine = open(cfg)?;
    let allocation = engine.allocation()?;
    let live = Memory::read()?;
    let sliding = 39 * 2304 * 2 * 256;
    let global = allocation
        .kv_bytes
        .checked_sub(sliding)
        .ok_or("missing global pages")?;
    let expected = 13 * 1048576 * 2 * 72;
    let ratio = (13u64 * 1048576 * 2 * 256) as f64 / global as f64;
    let meta = fixture("baseline_meta")?;
    let mut cases = json!({});
    let mut matches = 0;
    let mut cos = 0.;
    let mut per_prompt = true;
    let mut hybrid_parity = 0;
    let mut hybrid_reference = 0;
    for (key, r) in KEYS.into_iter().zip(rows) {
        let (logits, ids) = engine.teacher_force(&r.prompt, &r.off.tokens[0])?;
        let c = cosine(&logits, &r.off.first_logits[0]);
        let count = compare(&ids, &r.off.tokens[0]);
        let plain = engine.generate(&[&r.prompt], 64, greedy(false), false)?;
        let draft = engine.generate(&[&r.prompt], 64, greedy(true), false)?;
        let expected: Vec<u32> =
            serde_json::from_value(meta["qat_kv"]["prompts"][key]["generated_token_ids"].clone())?;
        let parity = compare(&plain.tokens[0], &draft.tokens[0]);
        let reference = compare(&plain.tokens[0], &expected);
        hybrid_parity += parity;
        hybrid_reference += reference;
        per_prompt &= c >= 0.997 && count >= 61;
        cases[key] = json!({"first_logit_cosine":c, "reference_cosine":meta["qat_kv"]["prompts"][key]["first_logit_cosine"],
            "same_prefix_matches_64":count,"same_prefix_token_ids":ids,
            "spec_off_vs_dflash2_matches_64":parity, "qat_oracle_matches_64":reference,
            "generated_token_ids":plain.tokens[0]});
        matches += count;
        cos += c;
        eprintln!("Hybrid {key} cosine {c:.7}, same prefix {count}/64");
    }
    // Cross both the SWA ring and the dense global attention workspace.
    let long: Vec<_> = rows[0].prompt.iter().copied().cycle().take(8193).collect();
    let plain = engine.generate(&[&long], 4, greedy(false), false)?;
    let speculative = engine.generate(&[&long], 4, greedy(true), false)?;
    let paged = plain.tokens == speculative.tokens;
    let mean = cos / 4.;
    let ok = paged
        && hybrid_parity == 256
        && mean >= 0.997
        && matches as f64 / 256. >= 0.95
        && global == expected
        && live.vram_mib.iter().all(|&v| v <= 16384);
    Ok(
        json!({"passed":ok,"all_prompts_meet_thresholds":per_prompt,"allocation":allocation,
        "reference_mean_cosine":meta["verification_summary"]["qat_mean_first_logit_cosine"],
        "reference_same_prefix_rate":meta["verification_summary"]["qat_same_prefix_match_rate"],
        "loaded_memory":live,"tokens":cfg.max_model_len,"swa_bytes":sliding,"global_bytes":global,
        "global_reduction":ratio,"spec_off_vs_dflash2_matches_256":hybrid_parity,
        "qat_oracle_matches_256":hybrid_reference,"paged_8193_parity":paged,"mean_first_logit_cosine":mean,"same_prefix_matches_256":matches,
        "same_prefix_rate":matches as f64/256.,"prompts":cases}),
    )
}

fn inference() -> Result<()> {
    let mut report: Value = serde_json::from_slice(&fs::read(REPORT)?)?;
    let cfg = Config {
        max_model_len: 1024,
        max_batch: 8,
        ..Default::default()
    };
    let start = Instant::now();
    drop(open(cfg)?);
    let initial = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut engine = open(cfg)?;
    let warm = start.elapsed().as_secs_f64();
    eprintln!("Pair boot initial {initial:.3}, warm {warm:.3} s");
    let allocation = engine.allocation()?;
    report["gate2"]["initial_boot_s"] = json!(initial);
    report["gate2"]["warm_boot_s"] = json!(warm);
    let rows = golden(&mut engine, &mut report)?;
    report["gate2"]["throughput"] = throughput(&mut engine, &rows)?;
    write(&report)?;
    let params = Sampling {
        dflash: true,
        temperature: 0.8,
        seed: 375,
    };
    let sample = engine.generate(&[&rows[0].prompt], 24, params, false)?;
    let repeat = engine.generate(&[&rows[0].prompt], 24, params, false)?;
    let stable = sample.tokens == repeat.tokens && sample.accepted == repeat.accepted;
    report["gate2"]["seeded_sampling_replay"] = json!(stable);
    report["gate3"] = replay(&mut engine, &rows, allocation)?;
    write(&report)?;
    drop(engine);
    report["gate2"]["hybrid"] = hybrid(&rows)?;
    let gate = &report["gate2"];
    let passed = warm < 3.5
        && stable
        && ["plan", "parity", "throughput", "hybrid"]
            .iter()
            .all(|&k| gate[k]["passed"] == true);
    report["gate2"]["passed"] = json!(passed);
    write(&report)
}

fn cli_plan() -> Result<Value> {
    let out = Command::new(format!("{TARGET}/release/ptx-cli"))
        .args([
            "plan",
            "--engine",
            "auto",
            "--model-path",
            TARGET15,
            "--draft-path",
            ASSISTANT,
            "--kv-cache-dtype",
            "nvfp4",
            "--swa-k-cache-dtype",
            "bf16",
            "--max-model-len",
            "1048576",
        ])
        .output()?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned().into());
    }
    let p: Value = serde_json::from_slice(&out.stdout)?;
    let bytes = p["vram"]["configured_per_gpu_bytes"]
        .as_u64()
        .ok_or("invalid plan")?;
    let passed = bytes <= 16 << 30
        && p["kv"]["max_single_context"] == 1048576
        && p["kv"]["per_gpu"]["k_bytes_per_token"] == 936
        && p["config"]["num_speculative_tokens"] == 15;
    Ok(
        json!({"passed":passed,"gib_per_gpu":bytes as f64/(1u64<<30) as f64,
        "config":p["config"],"kv":p["kv"],"vram":p["vram"],"weights":p["weights"]}),
    )
}

fn sass() -> Result<Value> {
    let archive = concat!(env!("OUT_DIR"), "/libptx_kernels.a");
    let tool = "/data/barbatos-serve/bench-build/toolkit/usr/local/cuda-13.3/bin/cuobjdump";
    let mut process = Command::new(if Path::new(tool).exists() {
        tool
    } else {
        "cuobjdump"
    })
    .args(["--dump-sass", archive])
    .stdout(Stdio::piped())
    .spawn()?;
    let mut functions = 0;
    let mut current = String::new();
    let mut spills = json!({});
    let mut loads = 0;
    let mut stores = 0;
    for line in BufReader::new(process.stdout.take().unwrap()).lines() {
        let line = line?;
        if let Some((_, name)) = line.split_once("Function :") {
            current = name.trim().into();
            functions += 1;
        }
        for word in line.split_ascii_whitespace() {
            match word.split('.').next() {
                Some("LDL") => loads += 1,
                Some("STL") => stores += 1,
                _ => continue,
            }
            spills[&current] = json!(spills[&current].as_u64().unwrap_or(0) + 1);
        }
    }
    let ok = process.wait()?.success() && functions > 0 && loads + stores == 0;
    Ok(
        json!({"passed":ok,"archive":archive,"functions":functions,"STL":stores,"LDL":loads,"spills":spills}),
    )
}
fn cargo(key: &str, args: &[&str]) -> Result<Value> {
    eprintln!("cargo {}", args.join(" "));
    let log = format!("{TARGET}/muse15_{key}.log");
    let file = fs::File::create(&log)?;
    let status = Command::new("cargo")
        .current_dir(ROOT)
        .args(args)
        .env("CARGO_TARGET_DIR", TARGET)
        .env("TMPDIR", TARGET)
        .stdout(file.try_clone()?)
        .stderr(file)
        .status()?;
    let mut summary =
        json!({"passed":status.success(),"command":format!("cargo {}",args.join(" ")),"log":log});
    if key == "test" {
        let lines = fs::read_to_string(&log)?;
        let count: usize = lines
            .lines()
            .filter_map(|s| s.strip_prefix("test result: ok. "))
            .filter_map(|s| s.split_whitespace().next()?.parse::<usize>().ok())
            .sum();
        summary["tests_passed"] = json!(count);
    }
    Ok(summary)
}
fn smi(query: &str) -> Result<String> {
    let out = Command::new("nvidia-smi")
        .args([query, "--format=csv,noheader,nounits"])
        .output()?;
    if !out.status.success() {
        return Err("nvidia-smi failed".into());
    }
    Ok(String::from_utf8(out.stdout)?.trim().to_owned())
}
fn idle() -> Result<Value> {
    let start = Instant::now();
    loop {
        let processes = smi("--query-compute-apps=pid")?;
        let memory = smi("--query-gpu=memory.used")?
            .lines()
            .map(str::parse::<u32>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let passed = processes.is_empty() && memory == [2, 2];
        if passed || start.elapsed() >= Duration::from_secs(10) {
            return Ok(
                json!({"passed":passed,"vram_mib":memory,"compute_processes":processes.lines().collect::<Vec<_>>() }),
            );
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

fn main() -> Result<()> {
    if env::args().nth(1).as_deref() == Some("--inference") {
        return inference();
    }
    let mut report = json!({"passed":false,"model":TARGET15,"draft":ASSISTANT});
    write(&report)?;
    report["gate4"]["fmt"] = cargo("fmt", &["fmt", "--all", "--", "--check"])?;
    report["gate4"]["clippy"] = cargo(
        "clippy",
        &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
    )?;
    report["gate4"]["build"] = cargo("build", &["build", "--workspace", "--release"])?;
    report["gate4"]["sass"] = sass()?;
    report["gate2"]["plan"] = cli_plan()?;
    write(&report)?;
    let child = Command::new(env::current_exe()?)
        .arg("--inference")
        .status()?;
    report = serde_json::from_slice(&fs::read(REPORT)?)?;
    if !child.success() {
        report["inference_error"] = json!(child.to_string());
    }
    ptx_ffi::muse_glimmer::loader::release_pair_cache(
        Path::new(TARGET15),
        Some(Path::new(ASSISTANT)),
    )?;
    report["gate4"]["test"] = cargo("test", &["test", "--workspace", "--", "--test-threads=1"])?;
    report["gate4"]["idle"] = idle()?;
    let ok = ["fmt", "clippy", "build", "test", "sass", "idle"]
        .iter()
        .all(|&k| report["gate4"][k]["passed"] == true);
    report["gate4"]["passed"] = json!(ok);
    let passed = (1..=4).all(|i| report[format!("gate{i}")]["passed"] == true);
    report["passed"] = json!(passed);
    write(&report)?;
    eprintln!("Report {REPORT}");
    if !passed {
        return Err("one or more live gates failed".into());
    }
    Ok(())
}
