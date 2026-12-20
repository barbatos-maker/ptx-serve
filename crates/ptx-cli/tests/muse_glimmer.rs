//! CT211 loopback acceptance using the deployment binary and ControlPlane.
//! Use the date, strength and prompt of the checked BF16 p0_hello fixture.
mod common;

use ptx_ffi::muse_glimmer::loader::TARGET;
use ptx_text::muse_glimmer::EOS;
use common::Server;
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Write},
    net::TcpStream,
    process::Command,
    time::{Duration, Instant},
};

const CHAT: &str = "/v1/chat/completions";

fn state(server: &Server) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_ptx-cli"))
        .args(["status", "--addr", server.addr()])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

fn stream(server: &Server, mut request: Value, finish: &str) -> Vec<Value> {
    request["stream"] = json!(true);
    let body = server.post(CHAT, &request);
    let mut data = body
        .lines()
        .filter_map(|s| s.strip_prefix("data: "))
        .collect::<Vec<_>>();
    assert_eq!(data.pop(), Some("[DONE]"));
    let choices = data
        .into_iter()
        .map(|line| {
            let event: Value = serde_json::from_str(line).unwrap();
            assert_eq!(event["object"], "chat.completion.chunk", "{event}");
            event["choices"][0].clone()
        })
        .collect::<Vec<_>>();
    assert_eq!(choices[0]["delta"]["role"], "assistant");
    assert_eq!(choices.last().unwrap()["finish_reason"], finish);
    choices
}

fn check_scores(choices: &[Value], expected: &str) {
    let mut content = String::new();
    let mut bytes = Vec::new();
    let mut reasoning = false;
    for choice in choices {
        let delta = &choice["delta"];
        if let Some(s) = delta["reasoning_content"].as_str() {
            assert!(choice["logprobs"].is_null());
            reasoning |= !s.is_empty();
        }
        if let Some(s) = delta["content"].as_str() {
            content.push_str(s);
        }
        if let Some(scores) = choice["logprobs"]["content"].as_array() {
            assert!(delta["content"].is_string());
            for score in scores {
                let top = score["top_logprobs"].as_array().unwrap();
                assert_eq!(top.len(), 3);
                assert_eq!(score["bytes"], top[0]["bytes"]);
                assert!(score["logprob"].as_f64().unwrap().is_finite());
                bytes.extend(serde_json::from_value::<Vec<u8>>(score["bytes"].clone()).unwrap());
            }
        }
    }
    assert!(reasoning);
    assert_eq!(content, expected);
    assert_eq!(bytes, expected.as_bytes());
}

// Drop the socket after the first generated body, not the initial role
// chunk. With EOS masked the job would otherwise fill thousands of slots.
fn cancel(server: &Server, mut req: Value) {
    req["stream"] = json!(true);
    req["ignore_eos"] = json!(true);
    req["max_tokens"] = json!(3900);
    let body = req.to_string();
    let mut socket = TcpStream::connect(server.addr()).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(20)))
        .unwrap();
    write!(socket, "POST {CHAT} HTTP/1.0\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    for line in BufReader::new(socket).lines() {
        let line = line.unwrap();
        if line.starts_with("data: ") && line.contains("reasoning_content") {
            assert_eq!(state(server)["active_requests"], 1);
            return;
        }
    }
    panic!("SSE ended before the first reasoning delta");
}

#[test]
fn native_atem_stream_sampling_cancel_sleep_and_split_cache() {
    let req = json!({
        "model":"Muse-Glimmer-NVFP4", "messages":[{"role":"user","content":"Hello, world!"}],
        "max_tokens":64, "temperature":0, "reasoning_effort":"none",
        "chat_template_kwargs":{"current_date":"2026-12-19"}
    });
    let server = Server::start(TARGET, "MuseGlimmer", &["--engine", "auto"]);
    assert_eq!(state(&server)["loaded_model"]["family"], "MuseGlimmer");
    let first = server.chat(&req);
    let answer = "Hello! 👋\n\nNice to meet you. How can I help you today?";
    assert_eq!(first["choices"][0]["message"]["content"], answer);
    assert_eq!(first["usage"]["prompt_tokens"], 60);
    assert_eq!(first["usage"]["completion_tokens"], 35);

    let mut scored = req.clone();
    // Asking for logprobs alone must retain the checkpoint's greedy default.
    scored.as_object_mut().unwrap().remove("temperature");
    scored["logprobs"] = json!(true);
    scored["top_logprobs"] = json!(3);
    check_scores(&stream(&server, scored.clone(), "stop"), answer);
    let buffered = server.chat(&scored);
    let scores = &buffered["choices"][0]["logprobs"]["content"];
    assert_eq!(scores.as_array().unwrap().len(), 16);
    // First user token, p0_hello golden_spec_off.json row 18.
    assert_eq!(scores[0]["token"], "Hello");
    assert!((scores[0]["logprob"].as_f64().unwrap() + 5.125986e-6).abs() < 1e-6);
    scored["stop"] = json!(["! 👋", "unused"]);
    check_scores(&stream(&server, scored, "stop"), "Hello");

    let mut structured = req.clone();
    structured["response_format"] = json!({
        "type": "json_schema", "json_schema": {"name":"example","strict":true,
            "schema":{"type":"object","properties":{"x":{"const":1}},
                      "required":["x"],"additionalProperties":false}}
    });
    let response = server.chat(&structured);
    let msg = &response["choices"][0]["message"];
    assert!(msg["reasoning_content"].is_string());
    assert_eq!(
        serde_json::from_str::<Value>(msg["content"].as_str().unwrap()).unwrap(),
        json!({"x":1})
    );

    let mut tools = req.clone();
    tools["max_tokens"] = json!(192);
    tools["messages"][0]["content"] = json!("Call weather for Seoul. Use the tool now.");
    tools["tools"] = json!([{"type":"function","function":{
        "name":"weather","description":"Get current weather for a city",
        "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}
    }}]);
    let events = stream(&server, tools.clone(), "tool_calls");
    let calls = events
        .iter()
        .filter_map(|c| c["delta"]["tool_calls"].as_array())
        .flatten()
        .collect::<Vec<_>>();
    assert_eq!(calls.len(), 1);
    let function = &calls[0]["function"];
    assert_eq!(function["name"], "weather");
    let args: Value = serde_json::from_str(function["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"city":"Seoul"}));
    assert_eq!(
        server.chat(&tools)["choices"][0]["message"]["tool_calls"][0]["function"],
        *function
    );

    for id in EOS {
        let mut forced = req.clone();
        forced["logit_bias"] = json!({id.to_string():100});
        forced["max_tokens"] = json!(3);
        let one = server.chat(&forced);
        assert_eq!(one["usage"]["completion_tokens"], 1);
        assert_eq!(one["choices"][0]["finish_reason"], "stop");
        forced["ignore_eos"] = json!(true);
        let three = server.chat(&forced);
        assert_eq!(three["usage"]["completion_tokens"], 3);
        assert_eq!(three["choices"][0]["finish_reason"], "length");
    }
    let mut sampled = req.clone();
    sampled["temperature"] = json!(0.65);
    sampled["top_p"] = json!(0.95);
    sampled["top_k"] = json!(20);
    sampled["min_p"] = json!(0.01);
    sampled["presence_penalty"] = json!(0.1);
    sampled["frequency_penalty"] = json!(0.1);
    sampled["repetition_penalty"] = json!(1.05);
    sampled["seed"] = json!(7);
    sampled["include_reasoning"] = json!(false);
    let replay = server.chat(&sampled);
    assert!(replay["choices"][0]["message"]["reasoning_content"].is_null());
    assert_eq!(replay["choices"], server.chat(&sampled)["choices"]);

    cancel(&server, req.clone());
    let start = Instant::now();
    assert!(
        server
            .post("/sleep?level=1", &json!({}))
            .contains("Sleeping")
    );
    assert!(
        start.elapsed() < Duration::from_secs(15),
        "cancelled generation did not drain promptly"
    );
    let sleeping = state(&server);
    assert_eq!(sleeping["phase"], "Sleeping");
    assert_eq!(sleeping["active_requests"], 0);
    assert!(sleeping["telemetry_error"].is_null());
    let gpus = sleeping["vram_mib_per_gpu"].as_array().unwrap();
    let ram = sleeping["ct211_ram_mib"].as_u64().unwrap();
    eprintln!(
        "Muse sleep after cancellation {:?}, VRAM {gpus:?} MiB, CT211 {ram} MiB",
        start.elapsed()
    );
    assert_eq!(gpus.len(), 2);
    assert!(gpus.iter().all(|n| n.as_u64().unwrap() <= 1024));
    assert!(ram <= 28 * 1024);
    assert!(server.post("/wake_up", &json!({})).contains("Ready"));
    assert_eq!(server.chat(&req)["choices"], first["choices"]);
    drop(server);

    let split = Server::start(
        TARGET,
        "MuseGlimmer",
        &[
            "--engine",
            "muse_glimmer",
            "--k-cache-dtype",
            "fp8_e4m3",
            "--v-cache-dtype",
            "int4",
            "--k-cache-group-size",
            "64",
            "--v-cache-group-size",
            "32",
        ],
    );
    let response = split.chat(&req);
    assert!(
        response["choices"][0]["message"]["content"]
            .as_str()
            .is_some_and(|s| !s.is_empty())
    );
    let mut long = req;
    long["messages"][0]["content"] = json!("Hello ".repeat(2180));
    long["max_tokens"] = json!(2);
    let response = split.chat(&long);
    assert!(response["usage"]["prompt_tokens"].as_u64().unwrap() > 2176);
    assert_eq!(response["usage"]["completion_tokens"], 2);
    drop(split);
    ptx_ffi::muse_glimmer::loader::release_pair_cache(TARGET.as_ref(), None).unwrap();
}

#[test]
fn muse15_pair_hybrid_plan_stream_and_cancel() {
    use ptx_ffi::muse_glimmer::loader::{ASSISTANT, TARGET15};
    let options = [
        "--engine",
        "auto",
        "--draft-path",
        ASSISTANT,
        "--kv-cache-dtype",
        "nvfp4",
        "--swa-k-cache-dtype",
        "bf16",
    ];
    let plan = Command::new(env!("CARGO_BIN_EXE_ptx-cli"))
        .args([
            "plan",
            "--model-path",
            TARGET15,
            "--max-model-len",
            "1048576",
        ])
        .args(options)
        .output()
        .unwrap();
    assert!(
        plan.status.success(),
        "{}",
        String::from_utf8_lossy(&plan.stderr)
    );
    let p: Value = serde_json::from_slice(&plan.stdout).unwrap();
    assert_eq!(p["config"]["num_speculative_tokens"], 15);
    assert_eq!(p["kv"]["per_gpu"]["k_bytes_per_token"], 13 * 72);
    assert_eq!(p["kv"]["max_single_context"], 1048576);
    assert!(p["vram"]["configured_per_gpu_bytes"].as_u64().unwrap() < 16 << 30);
    let server = Server::start(TARGET15, "MuseGlimmer", &options);
    let req = json!({"model":"Muse-Glimmer-1.5-30B-NVFP4","messages":[{"role":"user","content":"Hello, world!"}],
        "max_tokens":128,"temperature":0,"reasoning_effort":"low","chat_template_kwargs":{"current_date":"2026-12-20"}});
    let first = server.chat(&req);
    let msg = &first["choices"][0]["message"];
    let events = stream(&server, req.clone(), "stop");
    for name in ["reasoning_content", "content"] {
        let text: String = events
            .iter()
            .filter_map(|c| c["delta"][name].as_str())
            .collect();
        assert!(!text.is_empty(), "{first}");
        assert_eq!(msg[name], text);
    }
    // generation_config.json supplies the defaults on 1.5. A fixed seed
    // should produce the same answer when the client spells them out.
    let mut implicit = req.clone();
    implicit.as_object_mut().unwrap().remove("temperature");
    implicit["seed"] = json!(314);
    implicit["max_tokens"] = json!(32);
    let mut explicit = implicit.clone();
    explicit["temperature"] = json!(1.0);
    explicit["top_k"] = json!(64);
    explicit["top_p"] = json!(0.95);
    let sampled = server.chat(&implicit);
    assert!(sampled["usage"]["completion_tokens"].as_u64().unwrap() > 0);
    assert_eq!(sampled["choices"], server.chat(&explicit)["choices"]);

    let mut tools = req.clone();
    tools["messages"][0]["content"] = json!("Call weather for Seoul. Use the tool now.");
    tools["max_tokens"] = json!(256);
    tools["tools"] = json!([{"type":"function","function":{
        "name":"weather","description":"Get current weather for a city",
        "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}
    }}]);
    let response = server.chat(&tools);
    let call = &response["choices"][0]["message"]["tool_calls"][0]["function"];
    assert_eq!(call["name"], "weather", "{response}");
    assert_eq!(
        serde_json::from_str::<Value>(call["arguments"].as_str().unwrap()).unwrap(),
        json!({"city":"Seoul"})
    );
    cancel(&server, req.clone());
    assert!(
        server
            .post("/sleep?level=1", &json!({}))
            .contains("Sleeping")
    );
    let asleep = state(&server);
    assert_eq!(asleep["active_requests"], 0);
    assert!(
        asleep["vram_mib_per_gpu"]
            .as_array()
            .unwrap()
            .iter()
            .all(|v| v.as_u64().unwrap() <= 1024)
    );
    assert!(server.post("/wake_up", &json!({})).contains("Ready"));
    assert_eq!(first["choices"], server.chat(&req)["choices"]);
    drop(server);
    ptx_ffi::muse_glimmer::loader::release_pair_cache(
        TARGET15.as_ref(),
        Some(ASSISTANT.as_ref()),
    )
    .unwrap();
}
