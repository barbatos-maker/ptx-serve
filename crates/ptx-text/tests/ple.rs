use ptx_text::{
    Ple,
    ple::{DIM, HEADS, History},
};
use serde::Deserialize;
use std::{collections::HashSet, fs, process::Command};

const MODEL: &str = "/data/model/Qwen4-35B-A3B-NVFP4-RadixArk-mlfix";

// Separate system-wide observation. Other readers can keep these pages hot
// or fault them in at any time, so the hard assertion is on our own RSS.
fn file_pages() -> usize {
    let result = Command::new("fincore")
        .args(["--raw", "--noheadings", "--output", "PAGES"])
        .args((1..=5).map(|i| format!("{MODEL}/model-{i:05}-of-00011.safetensors")))
        .output()
        .unwrap();
    assert!(result.status.success());
    let counts = String::from_utf8(result.stdout).unwrap();
    assert_eq!(counts.lines().count(), 5);
    counts
        .split_whitespace()
        .map(|n| n.parse::<usize>().unwrap())
        .sum()
}

#[derive(Deserialize)]
struct Row {
    reset: bool,
    token: u32,
    rows: [usize; HEADS],
    fp32: Vec<u32>,
    bf16: Vec<u16>,
}

// Count just these file-backed VMAs. Process totals also include the JSON
// fixtures, allocator arenas and the test harness.
fn rss_kib() -> usize {
    let smaps = fs::read_to_string("/proc/self/smaps").unwrap();
    let mut selected = false;
    let mut count = 0;
    let mut total = 0;
    for line in smaps.lines() {
        if line.split_whitespace().next().unwrap().contains('-') {
            selected = line.contains(MODEL)
                && (1..=5).any(|i| line.ends_with(&format!("model-{i:05}-of-00011.safetensors")));
            count += usize::from(selected);
        } else if selected && let Some(rss) = line.strip_prefix("Rss:") {
            total += rss
                .split_whitespace()
                .next()
                .unwrap()
                .parse::<usize>()
                .unwrap();
        }
    }
    assert_eq!(count, 5);
    total
}

fn check(ple: &Ple, rows: &[Row]) {
    let mut history = History::default();
    let mut floats = [0.; DIM];
    let mut bf16 = [0; DIM];
    for row in rows {
        if row.reset {
            history = History::default();
        }
        assert_eq!(ple.row_ids(row.token, history).unwrap(), row.rows);
        let mut copy = history;
        ple.lookup_bf16(row.token, &mut copy, &mut bf16).unwrap();
        ple.lookup_f32(row.token, &mut history, &mut floats)
            .unwrap();
        assert_eq!(copy, history);
        assert_eq!(row.bf16.len(), DIM);
        assert_eq!(row.fp32.len(), DIM);
        for i in 0..DIM {
            assert_eq!(
                floats[i].to_bits(),
                row.fp32[i],
                "FP32 token {} element {i}",
                row.token
            );
            assert_eq!(bf16[i], row.bf16[i], "BF16 token {} element {i}", row.token);
        }
    }
}

fn check_prefill(ple: &Ple, rows: &[Row]) {
    let mut start = 0;
    while start < rows.len() {
        let end = start + 1 + rows[start + 1..].iter().take_while(|r| !r.reset).count();
        let seq = &rows[start..end];
        let ids: Vec<_> = seq.iter().map(|r| r.token).collect();
        let mut a = History::default();
        let mut b = a;
        let mut fp = vec![[0.; DIM]; ids.len()];
        let mut bf = vec![[0; DIM]; ids.len()];
        ple.lookup_batch_f32(&ids, &mut a, &mut fp).unwrap();
        // A different chunk size must preserve the same hash context.
        for (tokens, block) in ids.chunks(3).zip(bf.chunks_mut(3)) {
            ple.lookup_batch_bf16(tokens, &mut b, block).unwrap();
        }
        assert_eq!(a, b);
        for (i, r) in seq.iter().enumerate() {
            assert_eq!(fp[i].map(f32::to_bits).as_slice(), r.fp32);
            assert_eq!(bf[i].as_slice(), r.bf16);
        }
        start = end;
    }
    let mut history = History::default();
    let mut out = vec![[0; DIM]; 1025];
    assert!(
        ple.lookup_batch_bf16(&[42, 248320], &mut history, &mut out[..2])
            .is_err()
    );
    assert_eq!(history, History::default());
    ple.lookup_batch_bf16(&[42; 1025], &mut history, &mut out)
        .unwrap();
    assert!(out[2..].iter().all(|r| r == &out[2]));
    assert_ne!(out[0], out[2]);
    assert_eq!(history, History::new(42, 42).unwrap());
}

#[test]
#[ignore = "CT211 Qwen4 safetensors and Linux smaps"]
fn real_lookup_discard_and_refault() {
    let output = Command::new("/hdd/tools/vllm-qwen4/.venv/bin/python")
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("TMPDIR", env!("CARGO_TARGET_TMPDIR"))
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .args(["tests/ple_reference.py", MODEL])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let rows = output
        .stdout
        .split(|&b| b == b'\n')
        .filter(|l| !l.is_empty())
        .map(|l| serde_json::from_slice(l).unwrap())
        .collect::<Vec<Row>>();
    assert!(rows.len() >= 20);
    let parts: HashSet<_> = rows
        .iter()
        .flat_map(|r| r.rows)
        .map(|i| i / 1_250_028)
        .collect();
    assert_eq!(parts.len(), 128);
    let mut ple = Ple::load(MODEL).unwrap();
    assert_eq!(
        ple.metadata().layer_multipliers,
        [23703573157769, 20109073645365, 8052911324071]
    );
    assert_eq!(ple.metadata().weight_scale, 21.0 / 4096.);
    assert_eq!(
        ple.row_ids(42, History::new(11, 7).unwrap()).unwrap(),
        [
            1854005, 10761235, 24342686, 37035748, 49734768, 56701771, 64246244, 73929740,
            84057808, 91500473, 103832451, 111277930, 124539749, 133618587, 146683523, 151405069
        ]
    );
    let mut history = History::default();
    assert!(
        ple.lookup_f32(248320, &mut history, &mut [0.0; DIM])
            .is_err()
    );
    assert_eq!(history, History::default());
    check(&ple, &rows);
    check_prefill(&ple, &rows);
    let before = rss_kib();
    let hot_pages = file_pages();
    assert!(before > 0);
    ple.drop_pages().unwrap();
    let after = rss_kib();
    let cold_pages = file_pages();
    assert_eq!(after, 0);
    check(&ple, &rows);
    check_prefill(&ple, &rows);
    let wake = rss_kib();
    assert!(wake > 0);
    println!(
        "PLE file pages {hot_pages} -> {cold_pages} -> {}",
        file_pages()
    );
    println!(
        "PLE {} tokens, {} FP32 and BF16 elements bit exact before and after refault. PLE RSS KiB {before} -> {after} -> {wake}",
        rows.len(),
        rows.len() * DIM
    );
    ple.drop_pages().unwrap();
}
