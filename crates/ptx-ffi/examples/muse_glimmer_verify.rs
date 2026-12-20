//! CT211 live acceptance. Run with cargo run -p ptx-ffi --release
//! --example muse_glimmer_verify. Only the child owns a CUDA context.
use ptx_ffi::muse_glimmer::{
    Config, Engine, KvCompressionConfig, KvDtype, Memory, Result, Sampling, VOCAB, loader,
    logsumexp,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    env, fs,
    io::{BufRead, BufReader},
    path::Path,
    process::{Command, Stdio},
    time::{Duration, Instant},
};

const TARGET: &str = "/data/barbatos-serve/target-wave4muse";
const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
const KEYS: [&str; 4] = ["p0_hello", "p1_code", "p2_ko", "p3_reason"];
const STEPS: usize = 64;
const ROW_BYTES: usize = VOCAB * 2;
const BYTES: usize = STEPS * ROW_BYTES;

#[derive(Deserialize)]
struct Golden {
    input_token_ids: Vec<u32>,
    generated_token_ids: Vec<u32>,
    next_token_top_logprobs: Vec<(usize, f64)>,
    top_logprobs: Vec<Vec<(u32, f64)>>,
}
fn fixture(key: &str) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(format!(
        "/data/barbatos-serve/fixtures/muse_glimmer_golden/{key}.json"
    ))?)?)
}
fn reference() -> Result<Vec<u8>> {
    // The JSON preserves top-k, but proving logit bit parity needs the
    // full vectors. Replay the original generator before loading the engine.
    let dir = Path::new(TARGET).join("tmp");
    fs::create_dir_all(&dir)?;
    let mut cmd = Command::new("/hdd/tools/vllm-qwen4/.venv/bin/python");
    for k in [
        "HOME",
        "TMPDIR",
        "HF_HOME",
        "XDG_CACHE_HOME",
        "VLLM_CACHE_ROOT",
        "CUTE_DSL_CACHE_DIR",
        "CUTE_EXPERIMENTAL_DSL_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
    ] {
        cmd.env(k, &dir);
    }
    let out = cmd
        .current_dir(ROOT)
        .args(["-B", "kernels/tests/muse_glimmer_reference.py"])
        .env("CUDA_CACHE_DISABLE", "1")
        .env("USE_PYTORCH_KERNEL_CACHE", "0")
        .env("HF_HUB_OFFLINE", "1")
        .env("HF_HUB_DISABLE_TELEMETRY", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("CUDA_VISIBLE_DEVICES", "0,1")
        .stderr(Stdio::inherit())
        .output()?;
    if !out.status.success() || out.stdout.len() != KEYS.len() * BYTES {
        return Err(format!("reference replay failed, {} bytes", out.stdout.len()).into());
    }
    Ok(out.stdout)
}
#[derive(Default)]
struct Trace {
    ids: Vec<u32>,
    first: Vec<f32>,
    bits: Vec<u8>,
}
fn trace(engine: &mut Engine, prompt: &[u32]) -> Result<Trace> {
    let mut t = Trace {
        bits: Vec::with_capacity(BYTES),
        ..Default::default()
    };
    engine.stream_logits(prompt, STEPS, false, |logits| {
        if t.ids.is_empty() {
            t.first = logits.to_vec();
        }
        let mut best = 0;
        for (i, &x) in logits.iter().enumerate() {
            if !x.is_finite() || x.to_bits() & 65535 != 0 {
                return Err("non-finite or non-BF16 Muse logit".into());
            }
            t.bits
                .extend_from_slice(&((x.to_bits() >> 16) as u16).to_le_bytes());
            if x > logits[best] {
                best = i;
            }
        }
        t.ids.push(best as u32);
        Ok(Some(best as u32))
    })?;
    Ok(t)
}
fn comparison(actual: &[u8], expected: &[u8]) -> Result<Value> {
    if actual.len() != BYTES || expected.len() != BYTES {
        return Err("invalid logit count".into());
    }
    let mut max = 0f32;
    let mut different = 0;
    let mut first = None;
    for (i, (a, b)) in actual
        .as_chunks::<2>()
        .0
        .iter()
        .zip(expected.as_chunks::<2>().0)
        .enumerate()
    {
        if a != b {
            let x = u16::from_le_bytes(*a) as u32;
            let y = u16::from_le_bytes(*b) as u32;
            different += 1;
            max = max.max((f32::from_bits(x << 16) - f32::from_bits(y << 16)).abs());
            if first.is_none() {
                first =
                    Some(json!({"step":i/VOCAB,"id":i%VOCAB,"actual_bits":x,"expected_bits":y}));
            }
        }
    }
    Ok(json!({"count":STEPS*VOCAB,"mismatches":different,"max_abs":max,"first":first}))
}
fn similarity(pairs: impl Iterator<Item = (f64, f64)>) -> (f64, f64) {
    let (mut aa, mut bb, mut ab, mut error, mut count) = (0., 0., 0., 0., 0.);
    for (x, y) in pairs {
        aa += x * x;
        bb += y * y;
        ab += x * y;
        error += (x - y).abs();
        count += 1.;
    }
    (ab / (aa * bb).sqrt(), error / count)
}
fn matches(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x == y).count()
}
fn parity(engine: &mut Engine, rows: &[Golden], oracle: &[u8]) -> Result<(Value, Vec<Trace>)> {
    let mut details = json!({});
    let mut traces = vec![];
    let mut first = 0;
    let mut total = 0;
    let mut passed = true;
    for (i, g) in rows.iter().enumerate() {
        let key = KEYS[i];
        let t = trace(engine, &g.input_token_ids)?;
        let logit = comparison(&t.bits, &oracle[i * BYTES..(i + 1) * BYTES])?;
        let z = logsumexp(&t.first);
        let (cos, mae) = similarity(
            g.next_token_top_logprobs
                .iter()
                .map(|&(id, y)| (f64::from(t.first[id]) - z, y)),
        );
        let mut session = engine.session(&g.input_token_ids, STEPS, Sampling::default())?;
        let mut ids = vec![];
        let mut max_diff = 0f64;
        let mut top_ids = 0;
        while let Some(group) = session.step(1)? {
            let id = group[0];
            let top = session.top_logprobs()?;
            if top[0].0 != id {
                return Err("sharded top-20 and argmax disagree".into());
            }
            for (&(x, a), &(y, b)) in top.iter().zip(&g.top_logprobs[ids.len()]) {
                top_ids += usize::from(x == y);
                max_diff = max_diff.max((a - b).abs());
            }
            ids.push(id);
        }
        let n = matches(&ids, &g.generated_token_ids);
        first += usize::from(ids[0] == g.generated_token_ids[0]);
        total += n;
        passed &= ids == t.ids
            && n >= 60
            && cos >= 0.999
            && mae < 0.05
            && logit["mismatches"] == 0
            && top_ids == 20 * STEPS
            && max_diff < 0.0001;
        eprintln!(
            "{key} matches {n}/{STEPS}, logit mismatches {}, cosine {cos:.9}, MAE {mae:.8}, top20 {top_ids}",
            logit["mismatches"]
        );
        details[key] = json!({"generated_token_ids":ids,"matches":n,"first_token":t.ids[0],
            "prefill_top20_cosine":cos,"prefill_top20_mae":mae,"bf16_logits":logit,
            "gpu_top20_ids_matched":top_ids,"gpu_top20_max_logprob_error":max_diff,
            "session_matches_full_logits":ids==t.ids,"decode_steps":session.decode_steps()});
        traces.push(t);
    }
    Ok((
        json!({"passed":passed && first==4,"prompts":details,"first_token_matches":first,
        "greedy_matches":total,"greedy_tokens":STEPS*4,"bf16_logits_checked":4*STEPS*VOCAB,
        "reference":"scripts/gen_muse_glimmer_golden.py replay plus golden_spec_off.json"}),
        traces,
    ))
}
fn measure(engine: &mut Engine, rows: &[Golden], baseline: &Value) -> Result<Value> {
    let mut result = json!({});
    let mut passed = true;
    for (b, target) in [(1, 32.), (4, 110.), (8, 190.)] {
        let prompts: Vec<_> = rows
            .iter()
            .cycle()
            .take(b)
            .map(|p| p.input_token_ids.as_slice())
            .collect();
        let warm = engine.generate(&prompts, STEPS, Sampling::default(), false)?;
        let mut runs = vec![];
        for _ in 0..3 {
            let g = engine.generate(&prompts, STEPS, Sampling::default(), false)?;
            if g.tokens != warm.tokens {
                return Err("non-deterministic decode".into());
            }
            let rate = (b * STEPS) as f64 / (g.prefill_s + g.decode_s);
            let decode = (b * (STEPS - 1)) as f64 / g.decode_s;
            runs.push((
                rate,
                decode,
                json!({"prefill_ms":g.prefill_s*1000.,"decode_ms":g.decode_s*1000.,
                "tok_s":rate,"decode_tok_s":decode}),
            ));
        }
        runs.sort_by(|x, y| x.0.total_cmp(&y.0));
        let (rate, decode, _) = runs[1];
        let reference = if b == 1 {
            fixture("golden_spec_off")?[KEYS[0]]["tok_s"].as_f64()
        } else {
            baseline["batch_throughput"][b.to_string()]["tok_s"].as_f64()
        }
        .ok_or("missing reference rate")?;
        eprintln!("B={b} total {rate:.2}, decode {decode:.2} tok/s");
        passed &= rate >= target && decode >= target;
        result[b.to_string()] = json!({"tok_s":rate,"decode_tok_s":decode,"target":target,
            "reference_tok_s":reference,"speedup":rate/reference,
            "trials":runs.iter().map(|x|&x.2).collect::<Vec<_>>()});
    }
    Ok(
        json!({"passed":passed,"batch":result,"warmup_requests":1,"generated_per_sequence":STEPS,
             "statistic":"median end-to-end throughput of three fresh requests"}),
    )
}
fn wake(engine: &mut Engine, rows: &[Golden], traces: &[Trace]) -> Result<Value> {
    let before = engine.allocation()?;
    let start = Instant::now();
    let sleeping = engine.sleep(1)?;
    let sleep_s = start.elapsed().as_secs_f64();
    let reserved = engine.allocation()?;
    eprintln!("VMM sleep {sleeping:?}");
    let start = Instant::now();
    engine.wake_up()?;
    let wake_s = start.elapsed().as_secs_f64();
    let restored = engine.allocation()?;
    let mut total = 0;
    let mut details = json!({});
    let mut passed = before == reserved
        && before == restored
        && sleeping.vram_mib.iter().all(|&v| v <= 1024)
        && sleeping.cgroup_bytes <= 28 << 30;
    for (i, g) in rows.iter().enumerate() {
        let t = trace(engine, &g.input_token_ids)?;
        let n = matches(&t.ids, &traces[i].ids);
        let logits = comparison(&t.bits, &traces[i].bits)?;
        let greedy = engine.generate(&[&g.input_token_ids], STEPS, Sampling::default(), false)?;
        passed &= n == STEPS && t.ids == greedy.tokens[0] && logits["mismatches"] == 0;
        total += n;
        details[KEYS[i]] =
            json!({"matches":n,"bf16_logits":logits,"gpu_greedy_matches":t.ids==greedy.tokens[0]});
    }
    Ok(
        json!({"passed":passed,"sleep_s":sleep_s,"wake_s":wake_s,"sleep_memory":sleeping,
        "before":before,"reserved":reserved,"restored":restored,"generation_matches":total,"prompts":details}),
    )
}
fn split(
    cfg: Config,
    rows: &[Golden],
    traces: &[Trace],
    bf_mem: Memory,
    bf_bytes: usize,
) -> Result<Value> {
    let mut e = Engine::new(Config {
        kv: KvCompressionConfig {
            k_dtype: KvDtype::Fp8E4M3,
            v_dtype: KvDtype::Int4,
            v_group_size: 32,
            ..cfg.kv
        },
        ..cfg
    })?;
    let mut details = json!({});
    let mut passed = e.kv_bytes_per_gpu() < bf_bytes;
    for (i, row) in rows.iter().enumerate() {
        let g = e.generate(&[&row.input_token_ids], STEPS, Sampling::default(), true)?;
        let (cos, mae) = similarity(
            g.first_logits[0]
                .iter()
                .zip(&traces[i].first)
                .map(|(&x, &y)| (f64::from(x), f64::from(y))),
        );
        passed &= cos >= 0.90 && g.tokens[0][0] == traces[i].ids[0];
        details[KEYS[i]] = json!({"prefill_full_logit_cosine":cos,"prefill_full_logit_mae":mae,
            "greedy_matches":matches(&g.tokens[0],&traces[i].ids),"generated_token_ids":g.tokens[0]});
    }
    let mem = Memory::read()?;
    for i in 0..2 {
        passed &= mem.vram_mib[i] < bf_mem.vram_mib[i];
    }
    eprintln!(
        "KV live memory {:?} -> {:?} MiB",
        bf_mem.vram_mib, mem.vram_mib
    );
    Ok(
        json!({"passed":passed,"k":"fp8_e4m3","v":"int4","v_group":32,
        "bf16_kv_bytes_per_gpu":bf_bytes,"split_kv_bytes_per_gpu":e.kv_bytes_per_gpu(),
        "bf16_vram_mib":bf_mem.vram_mib,"split_vram_mib":mem.vram_mib,"prompts":details}),
    )
}
fn resident_bytes() -> Result<u64> {
    let out =
        Command::new("fincore")
            .args(["--bytes", "--noheadings", "--output", "RES"])
            .args((1..=5).map(|i| {
                Path::new(loader::TARGET).join(format!("model-{i:05}-of-00005.safetensors"))
            }))
            .output()?;
    if !out.status.success() {
        return Err("fincore failed".into());
    }
    Ok(std::str::from_utf8(&out.stdout)?
        .split_whitespace()
        .map(str::parse::<u64>)
        .collect::<std::result::Result<Vec<_>, _>>()?
        .iter()
        .sum())
}

// Exercise a complete prefill chunk past the first SWA drop, then decode
// through the physical ring wrap. Reusing the slot must ignore old pages.
fn ring_check(row: &Golden) -> Result<Value> {
    let mut engine = Engine::new(Config {
        max_model_len: 2304,
        max_batch: 1,
        kv: KvCompressionConfig {
            k_dtype: KvDtype::Fp8E4M3,
            v_dtype: KvDtype::Fp8E4M3,
            ..Config::default().kv
        },
        ..Config::default()
    })?;
    let mut prompt: Vec<_> = row
        .input_token_ids
        .iter()
        .copied()
        .cycle()
        .take(2176)
        .collect();
    prompt[2047] = 101023;
    prompt[2048] = 101024;
    let first = engine.generate(&[&prompt], 4, Sampling::default(), true)?;
    let mut count = 0;
    engine.generate_stream(&[200000], 4, Sampling::default(), 1, |_| {
        count += 1;
        Ok(false)
    })?;
    let mut session = engine.session(&prompt, 4, Sampling::default())?;
    let mut replay = Vec::new();
    while let Some(ids) = session.step(1)? {
        replay.extend_from_slice(ids);
    }
    let passed = count == 1
        && first.tokens[0] == replay
        && session.decode_steps() == 3
        && first.first_logits[0].iter().all(|x| x.is_finite());
    Ok(
        json!({"passed":passed,"kv":"fp8_e4m3","prompt_tokens":prompt.len(),
              "stream_replay":replay,"cancelled_after_tokens":count}),
    )
}
fn worker() -> Result<Value> {
    let prompts = fixture("prompts")?;
    let golden = fixture("golden_spec_off")?;
    let baseline = fixture("baseline_meta")?;
    let mut rows = vec![];
    for key in KEYS {
        let g: Golden = serde_json::from_value(golden[key].clone())?;
        if prompts[key]["input_token_ids"] != golden[key]["input_token_ids"]
            || g.generated_token_ids.len() != STEPS
            || g.top_logprobs.len() != STEPS
            || g.top_logprobs.iter().any(|v| v.len() != 20)
            || g.next_token_top_logprobs.len() != 20
        {
            return Err(format!("invalid fixture {key}").into());
        }
        rows.push(g);
    }
    let cfg = Config {
        max_model_len: 1024,
        ..Config::default()
    };
    // Only evict this checkpoint. fincore measures Linux page residency,
    // which does not include storage-controller or filesystem caches.
    loader::release_checkpoint_cache(Path::new(loader::TARGET))?;
    let initial_resident = resident_bytes()?;
    eprintln!("Initial checkpoint residency {initial_resident} bytes");
    let start = Instant::now();
    let initial = Engine::new(cfg)?;
    let initial_s = start.elapsed().as_secs_f64();
    drop(initial);
    eprintln!("Initial engine load {initial_s:.3} s");
    let oracle = reference()?;
    let warm_resident = resident_bytes()?;
    let start = Instant::now();
    let mut e = Engine::new(cfg)?;
    let warm_s = start.elapsed().as_secs_f64();
    eprintln!("Initial boot {initial_s:.3}, warm boot {warm_s:.3} s");
    let (parity, traces) = parity(&mut e, &rows, &oracle)?;
    drop(oracle);
    let speed = measure(&mut e, &rows, &baseline)?;
    let lifecycle = wake(&mut e, &rows, &traces)?;
    let bf_mem = Memory::read()?;
    let bf_bytes = e.kv_bytes_per_gpu();
    drop(e);
    let kv = split(cfg, &rows, &traces, bf_mem, bf_bytes)?;
    let ring = ring_check(&rows[0])?;
    let passed =
        speed["passed"] == true && warm_s < 3.5 && kv["passed"] == true && ring["passed"] == true;
    Ok(
        json!({"model":"RadixArk/Muse-Glimmer-NVFP4","sm":"120a","tp":2,"spec":false,
        "max_model_len":cfg.max_model_len,"max_batch":cfg.max_batch,"graphs":cfg.graphs,
        "gate1":parity,"gate2":{"initial_boot_s":initial_s,"warm_boot_s":warm_s,"throughput":speed,
        "initial_resident_bytes":initial_resident,"warm_resident_bytes":warm_resident,
        "initial_payload_MB_s":19667.68378/initial_s,
        "split_kv":kv,"fp8_ring":ring,"passed":passed},"gate3":lifecycle}),
    )
}
fn audit() -> Result<Value> {
    let path = Path::new(env!("OUT_DIR")).join("libptx_kernels.a");
    let local =
        Path::new("/data/barbatos-serve/bench-build/toolkit/usr/local/cuda-13.3/bin/cuobjdump");
    let mut cmd = Command::new(if local.exists() {
        local
    } else {
        Path::new("cuobjdump")
    })
    .arg("--dump-sass")
    .arg(&path)
    .stdout(Stdio::piped())
    .spawn()?;
    let mut muse = false;
    let (mut functions, mut stl, mut ldl, mut omma, mut qmma, mut count) = (0, 0, 0, 0, 0, 0);
    for line in BufReader::new(cmd.stdout.take().ok_or("missing SASS")?).lines() {
        let line = line?;
        if line.contains("Function :") {
            functions += 1;
            muse = line.contains("4muse");
            count += usize::from(muse);
        }
        for op in line.split_whitespace() {
            match op.split('.').next() {
                Some("STL") => stl += 1,
                Some("LDL") => ldl += 1,
                _ if muse && op.starts_with("OMMA.SF.") => omma += 1,
                _ if muse && op.starts_with("QMMA.SF.") => qmma += 1,
                _ => {}
            }
        }
    }
    let passed = cmd.wait()?.success() && count > 0 && stl == 0 && ldl == 0 && omma > 0 && qmma > 0;
    Ok(
        json!({"passed":passed,"archive":path,"functions":functions,"muse_functions":count,
        "STL":stl,"LDL":ldl,"muse_OMMA.SF":omma,"muse_QMMA.SF":qmma}),
    )
}
fn gpu_exit() -> Result<Value> {
    for trial in 0..20 {
        let mem = Memory::read()?;
        let apps = Command::new("nvidia-smi")
            .args(["--query-compute-apps=pid", "--format=csv,noheader,nounits"])
            .output()?;
        let count = std::str::from_utf8(&apps.stdout)?.lines().count();
        let passed = apps.status.success() && count == 0 && mem.vram_mib == [2, 2];
        if passed || trial == 19 {
            return Ok(json!({"passed":passed,"processes":count,"vram_mib":mem.vram_mib}));
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    unreachable!()
}
fn save(report: &Value) -> Result<()> {
    fs::write(
        format!("{TARGET}/muse_glimmer_e2e_report.json"),
        serde_json::to_vec_pretty(report)?,
    )?;
    Ok(())
}
fn supervisor() -> Result<()> {
    if env::var("CARGO_TARGET_DIR").as_deref() != Ok(TARGET) {
        return Err(format!("set CARGO_TARGET_DIR={TARGET}").into());
    }
    let mut r = json!({"passed":false});
    save(&r)?;
    let measure = Command::new(env::current_exe()?)
        .arg("--measure")
        .stderr(Stdio::inherit())
        .output()?;
    if measure.status.success() {
        r = serde_json::from_slice(&measure.stdout)?;
        r["passed"] = json!(false);
    } else {
        r["measurement_error"] = json!(measure.status.to_string());
    }
    r["gate4"]["engine_exit"] = gpu_exit()?;
    save(&r)?;
    let sass = audit()?;
    eprintln!("SASS {sass}");
    let mut ok = sass["passed"] == true && r["gate4"]["engine_exit"]["passed"] == true;
    r["gate4"]["sass"] = sass;
    save(&r)?;
    loader::release_checkpoint_cache(Path::new(loader::TARGET))?;
    for args in [
        "fmt -p ptx-ffi -- --check",
        "clippy -p ptx-ffi --all-targets -- -D warnings",
        "test -p ptx-ffi -- --test-threads=1",
    ] {
        eprintln!("cargo {args}");
        let result = Command::new("cargo")
            .current_dir(ROOT)
            .args(args.split_whitespace())
            .env("CARGO_TARGET_DIR", TARGET)
            .output()?;
        let success = result.status.success();
        let log = format!(
            "{}{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        let summary: Vec<_> = log
            .lines()
            .filter(|s| s.starts_with("test result:"))
            .collect();
        if !success {
            eprintln!("{log}");
        }
        r["gate4"]["cargo"][args] =
            json!({"passed":success,"summary":summary,"error":(!success).then_some(&log)});
        save(&r)?;
        ok &= success;
    }
    r["gate4"]["exit"] = gpu_exit()?;
    r["gate4"]["passed"] = json!(ok && r["gate4"]["exit"]["passed"] == true);
    let passed = (1..=4).all(|i| r[format!("gate{i}")]["passed"] == true);
    r["passed"] = json!(passed);
    save(&r)?;
    eprintln!("{TARGET}/muse_glimmer_e2e_report.json");
    if !passed {
        return Err("Muse acceptance failed".into());
    }
    Ok(())
}
fn main() -> Result<()> {
    if env::args().nth(1).as_deref() == Some("--measure") {
        println!("{}", worker()?);
        Ok(())
    } else {
        supervisor()
    }
}
