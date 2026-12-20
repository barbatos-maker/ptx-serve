//! CT211 integration. Exercise the same binary used for deployment, over
//! loopback, and wait for the CUDA owner to exit even on assertion failure.
use ptx_ffi::qwen4::loader::{DRAFT, TARGET, release_checkpoint_cache};
mod common;
use common::Server;
use serde_json::json;

#[test]
fn native_chat_stream_sampling_stop_and_sleep() {
    let req = json!({"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Hello, world!"}],
        "max_tokens":8,"temperature":0,"reasoning_effort":"off","logprobs":true,"top_logprobs":3});
    let server = Server::start(TARGET, "Qwen4", &["--engine", "auto"]);
    let first = server.chat(&req);
    let choice = &first["choices"][0];
    assert_eq!(
        choice["logprobs"]["content"][0]["top_logprobs"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    let answer = choice["message"]["content"].as_str().unwrap();
    assert!(!answer.is_empty());
    let mut stopped = req.clone();
    stopped["stop"] = json!(answer.chars().take(3).collect::<String>());
    let short = server.chat(&stopped);
    assert_eq!(short["choices"][0]["finish_reason"], "stop");
    assert!(
        short["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or_default()
            .is_empty()
    );
    let mut streaming = req.clone();
    streaming["stream"] = json!(true);
    streaming["temperature"] = json!(0.55);
    streaming["top_k"] = json!(20);
    streaming["seed"] = json!(7);
    let s = server.post("/v1/chat/completions", &streaming);
    assert!(s.contains("[DONE]") && s.contains("top_logprobs"));
    // Exercise the first compressed group eviction plus a partial group
    // in the long-context FP8 and asymmetric K/V kernels.
    let mut long = req.clone();
    long["messages"][0]["content"] = json!("Hello ".repeat(2053));
    long["max_tokens"] = json!(2);
    let response = server.chat(&long);
    assert!(response["usage"]["prompt_tokens"].as_u64().unwrap() > 2052);
    assert_eq!(response["usage"]["completion_tokens"], 2);
    assert!(
        server
            .post("/sleep?level=1", &json!({}))
            .contains("Sleeping")
    );
    assert!(server.post("/wake_up", &json!({})).contains("Ready"));
    assert_eq!(server.chat(&req)["choices"], first["choices"]);
    drop(server);
    // Explicit selection, no draft checkpoint, asymmetric packed cache.
    let server = Server::start(
        TARGET,
        "Qwen4",
        &[
            "--engine",
            "qwen4",
            "--spec-method",
            "off",
            "--k-cache-dtype",
            "int8",
            "--v-cache-dtype",
            "int4",
        ],
    );
    let response = server.chat(&long);
    assert!(response["usage"]["prompt_tokens"].as_u64().unwrap() > 2052);
    assert_eq!(response["usage"]["completion_tokens"], 2);
    drop(server);
    release_checkpoint_cache(TARGET.as_ref(), Some(DRAFT.as_ref())).unwrap();
}
