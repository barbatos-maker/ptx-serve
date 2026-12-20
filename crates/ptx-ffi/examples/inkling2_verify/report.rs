use super::{Memory, NAMES, Result};
use serde_json::{Value, json};
use std::{
    env,
    fmt::Write,
    fs,
    path::Path,
    process::{Command, Stdio},
    time::Duration,
};

// On CT211 the disassembler and Rust components are staged separately
// from nvcc and cargo. Keep PATH changes local to the audit processes.
fn audit_command(program: &str) -> Result<Command> {
    let mut cmd = Command::new(program);
    let mut paths: Vec<_> = env::split_paths(&env::var_os("PATH").unwrap_or_default()).collect();
    paths.push("/data/barbatos-serve/target/tools/bin".into());
    paths.push("/data/barbatos-serve/bench-build/toolkit/usr/local/cuda-13.3/bin".into());
    cmd.env("PATH", env::join_paths(paths)?);
    Ok(cmd)
}

fn audit(dir: &Path) -> Result<Value> {
    let archive = Path::new(env!("OUT_DIR")).join("libptx_kernels.a");
    let sass = audit_command("cuobjdump")?
        .arg("--dump-sass")
        .arg(archive)
        .output()?;
    if !sass.status.success() {
        return Err(String::from_utf8_lossy(&sass.stderr).into_owned().into());
    }
    fs::write(dir.join("inkling2.sass"), &sass.stdout)?;
    let s = std::str::from_utf8(&sass.stdout)?;
    let (mut ldl, mut stl, mut functions) = (0, 0, 0);
    let mut kernels = Vec::new();
    let mut kernel = "";
    for line in s.lines() {
        if let Some((_, name)) = line.split_once("Function : ") {
            kernel = name;
            functions += 1;
        }
        for op in line.split_ascii_whitespace() {
            match op.split('.').next() {
                Some("LDL") => ldl += 1,
                Some("STL") => stl += 1,
                _ => continue,
            }
            if kernels.last() != Some(&kernel) {
                kernels.push(kernel);
            }
        }
    }
    let arch = s.contains("arch = sm_120a");
    Ok(
        json!({"pass":arch&&functions>0&&ldl+stl==0,"sm_120a":arch,"functions":functions,
        "LDL":ldl,"STL":stl,"functions_with_local_memory":kernels}),
    )
}

fn check_cargo(dir: &Path, args: &[&str]) -> Result<bool> {
    let mut cmd = audit_command("cargo")?;
    cmd.current_dir(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .unwrap(),
    );
    let output = cmd.args(args).output()?;
    let mut log = output.stdout;
    log.extend_from_slice(&output.stderr);
    fs::write(dir.join(format!("inkling2_{}.log", args[0])), &log)?;
    if !output.status.success() {
        eprintln!("{}", String::from_utf8_lossy(&log));
    }
    eprintln!("cargo {} {:?}", args.join(" "), output.status.code());
    Ok(output.status.success())
}

fn child(arg: &str) -> Result<Value> {
    let result = Command::new(env::current_exe()?)
        .arg(arg)
        .stderr(Stdio::inherit())
        .output()?;
    if !result.status.success() {
        return Err(format!("{arg} worker failed with {}", result.status).into());
    }
    Ok(serde_json::from_slice(&result.stdout)?)
}

fn idle() -> Result<Value> {
    for attempt in 0..25 {
        let out = Command::new("nvidia-smi")
            .args(["--query-compute-apps=pid", "--format=csv,noheader,nounits"])
            .output()?;
        if !out.status.success() {
            return Err("nvidia-smi process query failed".into());
        }
        let pids = std::str::from_utf8(&out.stdout)?.trim();
        let vram = Memory::read()?.vram_mib;
        let ok = pids.is_empty() && vram == [2, 2];
        if ok || attempt == 24 {
            return Ok(
                json!({"pass":ok,"vram_mib":vram,"compute_pids":pids.lines().collect::<Vec<_>>()}),
            );
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    unreachable!()
}

fn number(x: &Value) -> f64 {
    x.as_f64().unwrap()
}
fn label(b: &Value) -> &'static str {
    if b == true { "PASS" } else { "FAIL" }
}

fn markdown(r: &Value) -> Result<String> {
    let (g1, g2, g3, g4) = (&r["gate1"], &r["gate2"], &r["gate3"], &r["gate4"]);
    let mut s = String::from("# Inkling-2-Mini and DFlash2 · Round 3\n\n");
    writeln!(
        s,
        "**{}** overall on two RTX 5060 Ti GPUs with TP=2. Each rank holds {:.2} MiB of model payload. The engine allocated {} global token slots and captured decode and verification graphs for B=1, 4 and 8.\n",
        label(&r["pass"]),
        number(&r["boot"]["payload_mib_per_rank"]),
        r["boot"]["global_slots"]
    )?;
    writeln!(
        s,
        "## Gate 1 · {} · Spec OFF against vLLM\n",
        label(&g1["pass"])
    )?;
    writeln!(
        s,
        "Top-1 matched {}/4. At equal output positions, {}/256 token IDs matched. Mean absolute natural-log probability error was {:.6} over 80 golden token IDs. The minimum per-prompt cosine was {:.8}.\n",
        g1["top1_matches"],
        g1["token_matches"],
        number(&g1["mean_abs_error"]),
        number(&g1["minimum_cosine"])
    )?;
    s.push_str("| Prompt | Golden matches | First mismatch (zero-based) | Top-20 MAE | Cosine | Own OFF vs ON | Teacher forced |\n|---|---:|---:|---:|---:|---:|---:|\n");
    for name in NAMES {
        let p = &g1["prompts"][name];
        let c = &p["greedy"];
        let l = &p["prefill"];
        writeln!(
            s,
            "| {name} | {}/64 | {} | {:.6} | {:.8} | {}/64 | {}/64 |",
            c["matches"],
            c["first_mismatch"]
                .as_u64()
                .map_or("—".into(), |x| x.to_string()),
            number(&l["mae"]),
            number(&l["cosine"]),
            g2["prompts"][name]["off_vs_on"]["matches"],
            p["teacher_forced"]["matches"]
        )?;
    }
    s.push_str("\nThe gate requires four first tokens, MAE below 0.05, cosine at least 0.999 per prompt, and 64/64 tokens each. The JSON contains the two top-20 lists aligned by ID, output IDs and mismatch indices. Teacher forcing replays the one-token graph on the golden history at each step outside the timed runs. Only the free-running matches count toward the gate.\n");
    writeln!(
        s,
        "\n## Gate 2 · {} · Throughput and speculative decoding\n\nGreedy parity **{}**. Throughput **{}**. Round 3 performance including startup **{}**.\n",
        label(&g2["pass"]),
        label(&g2["parity_pass"]),
        label(&g2["throughput_pass"]),
        label(&g2["performance_pass"])
    )?;
    s.push_str("| Batch | Mode | tok/s | Decode tok/s | Accepted proposals per step | With replacement or bonus | vLLM reference tok/s |\n|---:|---|---:|---:|---:|---:|---:|\n");
    for b in ["1", "4", "8"] {
        for (mode, name) in [("spec_off", "OFF"), ("dflash2", "DFlash2")] {
            let m = &g2["timings"][b][mode];
            let reference = match (b, mode) {
                ("1", "spec_off") => "95–98",
                ("1", "dflash2") => "215–286",
                ("8", "dflash2") => "551.4",
                _ => "—",
            };
            let fmt = |key: &str| m[key].as_f64().map_or("—".into(), |x| format!("{x:.4}"));
            writeln!(
                s,
                "| {b} | {name} | {:.2} | {:.2} | {} | {} | {reference} |",
                number(&m["tok_s"]),
                number(&m["decode_tok_s"]),
                fmt("alpha"),
                fmt("mean_acceptance_length")
            )?;
        }
    }
    s.push_str("\nFixed-length greedy requests ignore EOS. OFF emits 64 IDs and ON emits 128. B=1 pools the four individual timings. B=4 uses one of each prompt and B=8 repeats that batch. The rates include prefill except in the decode column. Acceptance counts include all verified proposals before length clipping. The comparison uses supplied vLLM references.\n\n| Fresh process | Checkpoint MiB resident before open | Load s | Graph ready s |\n|---|---:|---:|---:|\n");
    for (k, name) in [
        ("boot", "Benchmark"),
        ("cold_boot", "After checkpoint cache release"),
    ] {
        let b = &r[k];
        writeln!(
            s,
            "| {name} | {:.1} | {:.3} | {:.3} |",
            number(&b["files_before_open"]["resident_bytes"]) / 1048576.,
            number(&b["load_s"]),
            number(&b["ready_s"])
        )?;
    }
    s.push_str("\nGraph readiness includes load and all captures. The supplied vLLM startup range is 60–90 s. The cold target is below 15 s.\n");
    let seq = &r["sequential"];
    writeln!(
        s,
        "\nA single sequential reader consumed {} bytes from 903 language tensors in {:.3} s ({:.2} MB/s), with {} bytes resident beforehand. The full cold start achieved {:.2} MB/s ({:.1}% of sequential). Reading those bytes within 15 s would require {:.2} MB/s before any GPU work. The original 15 s target scored **{}**. The disk-limited alternative scored **{}**. Round 3 accepts either. The alternative requires zero resident file bytes before both cold trials, a sequential read over 15 s, graph-ready throughput of at least 90% of sequential and a warm start below 2.5 s.\n",
        seq["bytes"],
        number(&seq["seconds"]),
        number(&seq["MB_s"]),
        seq["files_before_open"]["resident_bytes"],
        number(&seq["boot_MB_s"]),
        100. * number(&seq["boot_fraction_of_sequential"]),
        number(&seq["required_MB_s_for_15s"]),
        label(&g2["cold_under_15s"]),
        label(&g2["disk_limited_alternative_pass"])
    )?;
    writeln!(
        s,
        "\n## Gate 3 · {} · Level-1 sleep and wake\n",
        label(&g3["pass"])
    )?;
    s.push_str(
        "| State | GPU 0 MiB | GPU 1 MiB | RSS GiB | Cgroup GiB |\n|---|---:|---:|---:|---:|\n",
    );
    for state in ["before", "sleeping", "after"] {
        let m = &g3[state];
        writeln!(
            s,
            "| {state} | {} | {} | {:.3} | {:.3} |",
            m["vram_mib"][0],
            m["vram_mib"][1],
            number(&m["rss_bytes"]) / 1073741824.,
            number(&m["cgroup_bytes"]) / 1073741824.
        )?;
    }
    writeln!(
        s,
        "\nSleep took {:.3} s and wake took {:.3} s. L2 prefix replay scored **{}** before eviction. After wake, p0 matched {}/64 IDs. First-token logits were bit-exact = {}. The 128-token DFlash2 IDs and acceptance counts were identical = {}.\n",
        number(&g3["sleep_s"]),
        number(&g3["wake_s"]),
        label(&g3["l2_hit_matches"]),
        g3["spec_off_replay"]["matches"],
        g3["first_logits_bit_exact"],
        g3["dflash2_ids_and_acceptance_exact"]
    )?;
    writeln!(s, "## Gate 4 · {} · SASS and cleanup\n", label(&g4["pass"]))?;
    writeln!(
        s,
        "The release archive contained {} functions with {} STL and {} LDL instructions. Formatting **{}**, Clippy **{}**, tests **{}**. After worker exit the GPU memory readings were {} MiB and the compute PID list was {}.",
        g4["sass"]["functions"],
        g4["sass"]["STL"],
        g4["sass"]["LDL"],
        label(&g4["fmt"]),
        label(&g4["clippy"]),
        label(&g4["tests"]),
        g4["exit"]["vram_mib"],
        g4["exit"]["compute_pids"]
    )?;
    Ok(s)
}

pub(super) fn run() -> Result<()> {
    let root = env::var("CARGO_TARGET_DIR")?;
    let dir = Path::new(&root);
    let initial = idle()?;
    if initial["pass"] != true {
        return Err(format!("expected idle TP pair, found {initial}").into());
    }
    let sass = audit(dir)?;
    let fmt = check_cargo(dir, &["fmt", "-p", "ptx-ffi", "--", "--check"])?;
    let clippy = check_cargo(
        dir,
        &[
            "clippy",
            "-p",
            "ptx-ffi",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
    )?;
    let tests = check_cargo(
        dir,
        &["test", "-p", "ptx-ffi", "--", "--test-threads=1"],
    )?;
    let mut result = child("--live")?;
    // Level 1 released the checkpoint pages. Use a new process and measure
    // the actual remaining file residency instead of assuming a cold cache.
    fs::write(
        dir.join("inkling2_live.json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    let cold = child("--boot")?;
    let mut sequential = child("--seq")?;
    let bytes = number(&sequential["bytes"]);
    let cold_rate = bytes / 1e6 / number(&cold["ready_s"]);
    let fraction = cold_rate / number(&sequential["MB_s"]);
    sequential["boot_MB_s"] = json!(cold_rate);
    sequential["boot_fraction_of_sequential"] = json!(fraction);
    sequential["load_fraction_of_sequential"] =
        json!(number(&sequential["seconds"]) / number(&cold["load_s"]));
    result["sequential"] = sequential;
    let clean = idle()?;
    let pass4 = fmt && clippy && tests && sass["pass"] == true && clean["pass"] == true;
    result["gate4"] = json!({"pass":pass4,"fmt":fmt,"clippy":clippy,"tests":tests,"sass":sass,"exit":clean,"initial":initial});
    let t = &result["gate2"]["timings"];
    let throughput = number(&t["1"]["spec_off"]["tok_s"]) >= 95.
        && number(&t["1"]["dflash2"]["tok_s"]) >= 215.
        && number(&t["8"]["dflash2"]["tok_s"]) >= 551.4;
    let uncached = cold["files_before_open"]["resident_bytes"] == 0;
    let cold_target = uncached && number(&cold["ready_s"]) < 15.;
    let disk_limit = uncached
        && result["sequential"]["files_before_open"]["resident_bytes"] == 0
        && number(&result["sequential"]["seconds"]) > 15.
        && fraction >= 0.90
        && number(&result["boot"]["ready_s"]) < 2.5;
    let perf = throughput && (cold_target || disk_limit);
    result["gate2"]["throughput_pass"] = json!(throughput);
    result["gate2"]["cold_under_15s"] = json!(cold_target);
    result["gate2"]["disk_limited_alternative_pass"] = json!(disk_limit);
    result["gate2"]["review_criteria_pass"] = json!(perf && result["gate2"]["parity_pass"] == true);
    result["gate2"]["original_criteria_pass"] =
        json!(throughput && cold_target && result["gate2"]["parity_pass"] == true);
    result["cold_boot"] = cold;
    result["gate2"]["performance_pass"] = json!(perf);
    result["gate2"]["pass"] = json!(perf && result["gate2"]["parity_pass"] == true);
    let passed = (1..=4).all(|i| result[format!("gate{i}")]["pass"] == true);
    result["pass"] = json!(passed);
    result["pass_with_strict_cold_boot"] = json!(passed && cold_target);
    fs::write(
        dir.join("inkling2_e2e_report.json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    let text = markdown(&result)?;
    fs::write(dir.join("inkling2_e2e_report.md"), &text)?;
    println!("{text}");
    if !passed {
        return Err("one or more acceptance gates failed, see inkling2_e2e_report.json".into());
    }
    Ok(())
}
