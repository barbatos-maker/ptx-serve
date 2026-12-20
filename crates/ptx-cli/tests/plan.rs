use serde_json::{Value, json};
use std::{fs, path::PathBuf, process::Command};

const INKLING: &str = "/hdd/model/Inkling-2-Mini";
const QWEN: &str = "/data/model/Qwen4-35B-A3B-NVFP4-RadixArk-mlfix";
const NEMO: &str = "/hdd/model/NemoChonk-Nano-95B-A7B-Preview-GGUF-unsloth/UD-Q4_K_XL";

fn plan(args: &[&str]) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_ptx-cli"))
        .arg("plan")
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn config_file_precedence_toml_json_and_negative_flags() {
    let options = json!({"engine":"auto","model_path":"/unused","kv_cache_dtype":"fp16","k_cache_dtype":"int8","v_cache_dtype":"fp8_e5m2",
        "enable_prefix_caching":true,"enable_cudagraph":false,"max_model_len":65536,"host_l2_kv_gb":3,"served_model_name":"example",
        "spec_method":"off","num_speculative_tokens":0});
    for (ext, data) in [
        ("toml", toml::to_string(&options).unwrap()),
        ("json", options.to_string()),
    ] {
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("config-{}.{ext}", std::process::id()));
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, data).unwrap();
        let args = [
            "--config",
            path.to_str().unwrap(),
            "--model-path",
            INKLING,
            "--enable-cudagraph",
            "--no-enable-prefix-caching",
            "--v-cache-dtype",
            "int4",
        ];
        let p = plan(&args);
        let c = &p["config"];
        assert_eq!(c["engine"], "inkling2");
        assert_eq!(c["weight_dtype"], "nvfp4");
        assert_eq!(p["kv"]["host_l2_max_blocks"], 0);
        assert_eq!(c["kv"]["k_dtype"], "int8");
        assert_eq!(c["kv"]["v_dtype"], "int4");
        assert_eq!(c["max_model_len"], 65536);
        assert_eq!(c["host_l2_kv_gb"], 3);
        assert_eq!(c["served_model_name"], "example");
        assert_eq!(c["enable_cudagraph"], true);
        assert_eq!(c["enable_prefix_caching"], false);
        assert_eq!(c["spec_method"], "off");
        assert_eq!(c["num_speculative_tokens"], 0);
        let mut args = args.to_vec();
        args.extend([
            "--kv-cache-dtype",
            "fp8_e4m3",
            "--spec-mode",
            "dflash2",
            "--max-model-len",
            "1024",
        ]);
        let p = plan(&args);
        let c = &p["config"];
        assert_eq!(c["kv"]["k_dtype"], "fp8_e4m3");
        assert_eq!(c["kv"]["v_dtype"], "int4");
        assert_eq!(c["max_model_len"], 1024);
        assert_eq!(c["spec_method"], "dflash2");
        assert_eq!(c["num_speculative_tokens"], 8);
        fs::remove_file(path).unwrap();
    }
}

#[test]
fn spec_method_override_resets_only_incompatible_counts() {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("spec-{}.toml", std::process::id()));
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    for (file_method, file_count, flag, method, cli_count, expected) in [
        ("off", 0, "--spec-method", "dflash2", None, 8),
        ("off", 0, "--spec-mode", "mtp", None, 1),
        ("dflash2", 6, "--spec-method", "mtp", None, 1),
        ("mtp", 2, "--spec-mode", "dflash2", None, 8),
        ("dflash2", 6, "--spec-method", "off", None, 0),
        ("dflash2", 6, "--spec-method", "dflash2", None, 6),
        ("dflash2", 0, "--spec-method", "dflash2", None, 8),
        ("off", 0, "--spec-method", "dflash2", Some("3"), 3),
    ] {
        let data =
            format!("spec_method = \"{file_method}\"\nnum_speculative_tokens = {file_count}\n");
        fs::write(&path, data).unwrap();
        let mut args = vec![
            "--config",
            path.to_str().unwrap(),
            "--model-path",
            INKLING,
            flag,
            method,
        ];
        if let Some(count) = cli_count {
            args.extend(["--num-speculative-tokens", count]);
        }
        let report = plan(&args);
        assert_eq!(report["config"]["spec_method"], method);
        assert_eq!(
            report["config"]["num_speculative_tokens"], expected,
            "{args:?}"
        );
    }
    fs::remove_file(path).unwrap();
}

#[test]
fn all_real_plans_scale_and_replicate_mqa_heads() {
    for (path, family, key, value, rank_key) in [
        (INKLING, "Inkling2", 8192, 4480, 4096),
        (QWEN, "Qwen4", 5120, 2800, 2560),
        (NEMO, "NemoChonk", 2048, 1120, 2048),
    ] {
        let mut args = vec!["--model-path", path];
        if path == NEMO {
            let p = plan(&args);
            assert_eq!(p["kv"]["max_context_slots"], 0);
            assert_eq!(p["sleep"]["ram_feasible"], false);
            args.extend(["--cpu-offload-layers", "20"]);
        }
        if path == INKLING {
            let default = plan(&args);
            assert_eq!(default["config"]["kv"]["k_dtype"], "fp8_e4m3");
            assert_eq!(default["config"]["kv"]["v_dtype"], "fp8_e4m3");
        }
        args.extend(["--kv-cache-dtype", "bf16"]);
        let baseline = plan(&args);
        args.extend(["--k-cache-dtype", "fp8_e4m3", "--v-cache-dtype", "int4"]);
        let p = plan(&args);
        assert_eq!(p["family"], family);
        assert_eq!(p["kv"]["k_bytes_per_token"], key);
        assert_eq!(p["kv"]["v_bytes_per_token"], value);
        assert_eq!(p["kv"]["per_gpu"]["k_bytes_per_token"], rank_key);
        let slots = |plan: &Value| plan["kv"]["max_context_slots"].as_u64().unwrap();
        assert!(slots(&p) > slots(&baseline) * 5 / 2);
        assert_eq!(p["sleep"]["ram_feasible"], path != NEMO);
        assert!(p["precision_bytes"].as_object().unwrap().len() > 1);
    }
}

#[test]
fn invalid_settings_do_not_start_a_listener() {
    for args in [
        ["--tp-size", "0"],
        ["--gpu-memory-utilization", "NaN"],
        ["--gpu-memory-utilization", "1.1"],
        ["--k-cache-group-size", "48"],
        ["--kv-block-size", "0"],
        ["--v-cache-dtype", "float"],
        ["--max-sleep-ram-gb", "29"],
        ["--max-num-seqs", "0"],
        ["--max-num-batched-tokens", "0"],
        ["--cpu-offload-layers", "25"],
        ["--engine", "qwen4"],
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_ptx-cli"))
            .args(["plan", "--model-path", INKLING])
            .args(args)
            .output()
            .unwrap();
        assert!(!out.status.success(), "{args:?}");
    }
}

#[test]
fn muse_glimmer_native_weights_and_rounded_split_cache() {
    let target = ptx_ffi::muse_glimmer::loader::TARGET;
    for (engine, k, v, k_bytes, v_bytes) in [
        ("auto", "bf16", "bf16", 256, 256),
        ("muse-glimmer", "fp8_e4m3", "fp8_e4m3", 128, 128),
        ("muse_glimmer", "fp8_e4m3", "int4", 128, 64 + 4 * 3),
    ] {
        let report = plan(&[
            "--engine",
            engine,
            "--model-path",
            target,
            "--k-cache-dtype",
            k,
            "--v-cache-dtype",
            v,
        ]);
        let c = &report["config"];
        assert_eq!(c["engine"], "muse_glimmer");
        assert_eq!(c["max_model_len"], 131072);
        assert_eq!(c["spec_method"], "off");
        assert_eq!(c["enable_prefix_caching"], false);
        assert!(c["draft_path"].is_null());
        assert_eq!(c["kv"]["v_group_size"], 32);
        assert_eq!(report["weights"]["per_gpu_bytes"], 9_835_234_244_u64);
        let cache = &report["kv"]["configured_per_gpu"];
        let slots = 13 * 131072 + 39 * (2048 + 128);
        assert_eq!(cache["k_bytes"], slots * k_bytes);
        assert_eq!(cache["v_bytes"], slots * v_bytes);
        assert_eq!(cache["bytes"], slots * (k_bytes + v_bytes));
        assert_eq!(report["kv"]["full_length_sequences"], 1);
        assert_eq!(report["sleep"]["ram_feasible"], true);
    }
    let limited = plan(&[
        "--model-path",
        target,
        "--max-num-seqs",
        "2",
        "--kv-blocks",
        "33",
        "--k-cache-group-size",
        "128",
        "--v-cache-group-size",
        "16",
        "--max-sleep-ram-gb",
        "16",
    ]);
    assert_eq!(
        limited["kv"]["configured_per_gpu"]["tokens_per_sequence"],
        256
    );
    assert_eq!(
        limited["kv"]["configured_per_gpu"]["bytes"],
        2 * 52 * 256 * 512
    );
    assert_eq!(limited["config"]["kv"]["k_group_size"], 128);
    assert_eq!(limited["config"]["kv"]["v_group_size"], 16);
    assert_eq!(limited["sleep"]["ram_feasible"], false);
}
