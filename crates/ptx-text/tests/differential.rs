//! cargo test -p ptx-text --release --test differential -- --ignored --nocapture
use ptx_text::{
    Chat, InklingChatRenderer, InklingStreamParser, InklingTokenizer, count_reasoning_tokens,
    is_reasoning_end,
};
use serde_json::{Value, json};
use std::{collections::HashSet, process::Command};

fn compare(mut actual: Value, expected: &Value, ids: &mut HashSet<String>, case: &Value, i: usize) {
    if let Some(calls) = actual.get_mut("tool_calls").and_then(Value::as_array_mut) {
        for (j, call) in calls.iter_mut().enumerate() {
            // vLLM and Rust independently allocate a random UUID suffix.
            if let Some(id) = call["id"].as_str() {
                let hex = id.strip_prefix("chatcmpl-tool-").unwrap();
                assert!(hex.len() == 16 && u64::from_str_radix(hex, 16).is_ok());
                assert!(ids.insert(id.to_string()));
                assert!(expected["tool_calls"][j]["id"].is_string());
                call["id"] = expected["tool_calls"][j]["id"].clone();
            }
        }
    }
    assert_eq!(
        &actual, expected,
        "transcript {}, delta {i}, chunks {:?}",
        case["idx"], case["chunks"]
    );
}

#[test]
#[ignore = "CT211 live HF and vLLM oracle"]
fn python_parity() {
    let result = Command::new("/hdd/tools/vllm-inkling2/.venv/bin/python")
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("TMPDIR", env!("CARGO_TARGET_TMPDIR"))
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("HF_HUB_OFFLINE", "1")
        .arg("tests/reference.py")
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let tokenizer = InklingTokenizer::load("/hdd/model/Inkling-2-Mini").unwrap();
    let mut texts = 0;
    let renderer = InklingChatRenderer::new(&tokenizer);
    let mut chats = 0;
    let (mut streams, mut completed, mut deltas) = (0, 0, 0);
    let (mut grammars, mut counters) = (0, 0);
    let mut ids = HashSet::new();
    for line in String::from_utf8(result.stdout)
        .unwrap()
        .lines()
        .filter_map(|l| l.strip_prefix("oracle "))
    {
        let case: Value = serde_json::from_str(line).unwrap();
        match case["kind"].as_str().unwrap() {
            "text" => {
                let text = case["text"].as_str().unwrap();
                let ids = tokenizer.encode(text);
                assert_eq!(
                    ids,
                    serde_json::from_value::<Vec<u32>>(case["ids"].clone()).unwrap(),
                    "{text:?}"
                );
                let mut decoder = tokenizer.decoder(false);
                let mut decoded = String::new();
                for id in ids {
                    decoded.push_str(&decoder.push(id).unwrap());
                    assert!(text.starts_with(&decoded));
                }
                decoded.push_str(&decoder.finish());
                assert_eq!(decoded, text);
                texts += 1;
            }
            "chat" => {
                let chat: Chat = serde_json::from_value(case["request"].clone()).unwrap();
                let ids = renderer.render(&chat).unwrap();
                assert_eq!(
                    ids,
                    serde_json::from_value::<Vec<u32>>(case["ids"].clone()).unwrap(),
                    "{chat:?}"
                );
                chats += 1;
            }
            "stream" => {
                let chat: Chat = serde_json::from_value(case["request"].clone()).unwrap();
                let prompt = serde_json::from_value::<Vec<u32>>(case["prompt"].clone()).unwrap();
                let mut parser = InklingStreamParser::new(&chat, &prompt);
                let chunks = case["chunks"].as_array().unwrap();
                for (i, chunk) in chunks.iter().enumerate() {
                    compare(
                        json!(parser.push(chunk.as_str().unwrap())),
                        &case["expected"][i],
                        &mut ids,
                        &case,
                        i,
                    );
                }
                compare(
                    json!(parser.finish()),
                    &case["expected"][chunks.len()],
                    &mut ids,
                    &case,
                    chunks.len(),
                );
                streams += 1;
                deltas += chunks.len() + 1;
            }
            "complete" => {
                let chat: Chat = serde_json::from_value(case["request"].clone()).unwrap();
                let parser = InklingStreamParser::new(&chat, &[]);
                compare(
                    json!(parser.parse_complete(case["text"].as_str().unwrap())),
                    &case["expected"],
                    &mut ids,
                    &case,
                    0,
                );
                completed += 1;
            }
            "grammar" => {
                let chat: Chat = serde_json::from_value(case["request"].clone()).unwrap();
                assert_eq!(json!(chat.json_constraint().unwrap()), case["expected"]);
                grammars += 1;
            }
            "counters" => {
                let ids = serde_json::from_value::<Vec<u32>>(case["ids"].clone()).unwrap();
                assert_eq!(count_reasoning_tokens(&ids), case["count"]);
                assert_eq!(is_reasoning_end(&ids), case["end"]);
                counters += 1;
            }
            _ => panic!("unknown oracle case: {line}"),
        }
    }
    assert!(texts >= 25);
    println!("HF IDs and incremental UTF-8: {texts} matches");
    assert!(chats >= 12);
    println!("vLLM rendered chat IDs: {chats} matches");
    assert!(streams >= 40 && completed >= 10);
    println!("vLLM parser: {streams} streams ({deltas} deltas), {completed} complete matches");
    assert_eq!((grammars, counters), (6, 100));
    println!(
        "vLLM JSON grammars: {grammars} matches, reasoning counts and end state: {counters} matches"
    );
}
