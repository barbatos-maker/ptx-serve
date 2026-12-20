//! HTTP over loopback, real checkpoint tokenizer, no Engine or GPU telemetry.
use super::*;
use ptx_ffi::inkling2::loader;
use ptx_http::{ControlPlane, EnginePhase, MemoryUsage, Telemetry, bind};
use ptx_text::tokens::*;
use serde_json::{Value, json};
use std::{
    net::SocketAddr,
    sync::{LazyLock, Mutex, mpsc as sync},
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    task::JoinHandle,
    time::timeout,
};

static TOKENIZER: LazyLock<Arc<InklingTokenizer>> =
    LazyLock::new(|| Arc::new(InklingTokenizer::load(loader::TARGET).unwrap()));
const CHAT: &str = "/v1/chat/completions";
const SLEEP: &str = "/sleep?level=1";
const LIMIT: Duration = Duration::from_secs(5);

#[derive(Default)]
struct Trace {
    calls: Vec<(Vec<i32>, usize, Sampling)>,
    steps: usize,
    selected: Vec<i32>,
    lifecycle: Vec<&'static str>,
    pause: Option<sync::Receiver<()>>,
    unsafe_memory: bool,
}

struct Fake {
    trace: Arc<Mutex<Trace>>,
    script: Arc<[u32]>,
    offset: usize,
    owner: thread::ThreadId,
}

impl Fake {
    fn begin(&mut self, prompt: &[i32], count: usize, params: Sampling) {
        assert_eq!(thread::current().id(), self.owner);
        self.trace
            .lock()
            .unwrap()
            .calls
            .push((prompt.to_vec(), count, params));
        self.offset = 0;
    }
    fn step(&mut self) -> u32 {
        let pause = {
            let mut trace = self.trace.lock().unwrap();
            trace.steps += 1;
            // Block a synchronous submission after the first visible text.
            if trace.steps == 4 {
                trace.pause.take()
            } else {
                None
            }
        };
        if let Some(gate) = pause {
            gate.recv_timeout(LIMIT).expect("native call stalled");
        }
        let id = self.script.get(self.offset).copied().unwrap_or(EOS);
        self.offset += 1;
        id
    }
}
impl Generator for Fake {
    fn stream(
        &mut self,
        prompt: &[i32],
        count: usize,
        params: Sampling,
        max_step_tokens: usize,
        mut emit: impl FnMut(i32) -> BackendResult<bool>,
    ) -> BackendResult<()> {
        self.begin(prompt, count, params);
        assert!((1..=8).contains(&max_step_tokens));
        for _ in 0..count {
            let token = self.step();
            if !emit(token as i32)? {
                break;
            }
            assert_ne!(token, EOS);
        }
        Ok(())
    }
    fn stream_logits(
        &mut self,
        prompt: &[i32],
        count: usize,
        mut select: impl FnMut(&mut [f32]) -> BackendResult<Option<i32>>,
    ) -> BackendResult<()> {
        self.begin(prompt, count, Sampling::default());
        for _ in 0..count {
            let id = self.step();
            let mut logits = vec![-100.; VOCAB_SIZE as usize];
            logits[4896] = -1.;
            logits[id as usize] = 10.;
            let Some(id) = select(&mut logits)? else {
                break;
            };
            self.trace.lock().unwrap().selected.push(id);
        }
        Ok(())
    }

    fn sleep(&mut self) -> BackendResult<()> {
        assert_eq!(thread::current().id(), self.owner);
        self.trace.lock().unwrap().lifecycle.push("sleep");
        self.offset = 0;
        Ok(())
    }
    fn wake_up(&mut self) -> BackendResult<()> {
        assert_eq!(thread::current().id(), self.owner);
        self.trace.lock().unwrap().lifecycle.push("wake");
        Ok(())
    }
}

struct Samples(Arc<Mutex<Trace>>);
impl Telemetry for Samples {
    fn measure(&self) -> BoxFuture<'_, BackendResult<MemoryUsage>> {
        Box::pin(async {
            let mut trace = self.0.lock().unwrap();
            trace.lifecycle.push("sample");
            Ok(MemoryUsage {
                vram_mib_per_gpu: [1024, if trace.unsafe_memory { 1025 } else { 1024 }],
                ct211_ram_mib: 28672,
            })
        })
    }
}

fn model() -> LoadedModelInfo {
    LoadedModelInfo {
        id: "mini".into(),
        path: loader::TARGET.into(),
        family: ModelFamily::Inkling2,
        quant: "NVFP4".into(),
        revision_sha256: "a".repeat(64),
    }
}

fn request() -> Value {
    json!({"model":"mini","messages":[{"role":"user","content":"Hi"}]})
}

struct Server {
    app: ControlPlane,
    addr: SocketAddr,
    task: JoinHandle<io::Result<()>>,
    trace: Arc<Mutex<Trace>>,
}
impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}
impl Server {
    async fn start(script: Vec<u32>, dflash: bool) -> Self {
        let trace = Arc::new(Mutex::new(Trace::default()));
        let log = trace.clone();
        let owner = thread::current().id();
        let script: Arc<[u32]> = script.into();
        let config = Config {
            kv_blocks: 32,
            host_l2_bytes: 16 << 20,
            ..Default::default()
        };
        let backend = InklingBackend::spawn(config, dflash, move |info| {
            assert_ne!(thread::current().id(), owner);
            if info.id == "broken" {
                return Err("failed to open checkpoint".into());
            }
            assert_eq!(info.path, model().path);
            log.lock().unwrap().lifecycle.push("load");
            Ok(Model {
                tokenizer: TOKENIZER.clone(),
                engine: Fake {
                    trace: log.clone(),
                    script: script.clone(),
                    offset: 0,
                    owner: thread::current().id(),
                },
            })
        })
        .unwrap();
        let app = ControlPlane::new(backend, Samples(trace.clone()));
        app.load_model(model()).await.unwrap();
        let listener = bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(app.clone().serve(listener));
        Self {
            app,
            addr,
            task,
            trace,
        }
    }

    async fn send(&self, method: &str, path: &str, payload: Value) -> TcpStream {
        let mut socket = TcpStream::connect(self.addr).await.unwrap();
        let body = if payload.is_null() {
            String::new()
        } else {
            payload.to_string()
        };
        let request = format!(
            "{method} {path} HTTP/1.0\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        socket.write_all(request.as_bytes()).await.unwrap();
        socket
    }

    async fn wait_for(&self, phase: EnginePhase, active: usize) {
        timeout(LIMIT, async {
            loop {
                let snapshot = self.app.snapshot();
                if (snapshot.phase, snapshot.active_requests) == (phase, active) {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap()
    }

    async fn json(&self, path: &str, payload: Value, status: u16) -> Value {
        let method = if matches!(path, "/health" | "/is_sleeping" | "/v1/models") {
            "GET"
        } else {
            "POST"
        };
        let body = read(self.send(method, path, payload).await, status).await;
        serde_json::from_str(&body).unwrap()
    }

    async fn sse(&self, mut req: Value) -> Vec<Value> {
        req["stream"] = json!(true);
        let body = read(self.send("POST", CHAT, req).await, 200).await;
        assert!(!body.contains("<|"));
        let body = body.strip_suffix("data: [DONE]\n\n").unwrap();
        let mut events = Vec::new();
        for frame in body.split_terminator("\n\n") {
            let chunk: Value = serde_json::from_str(frame.strip_prefix("data: ").unwrap()).unwrap();
            assert_eq!(chunk["object"], "chat.completion.chunk");
            assert_eq!(chunk["model"], "mini");
            events.push(chunk["choices"][0].clone());
        }
        assert_eq!(events[0]["delta"], json!({"role":"assistant"}));
        events
    }
}

async fn read(mut socket: TcpStream, status: u16) -> String {
    let mut raw = String::new();
    timeout(LIMIT, socket.read_to_string(&mut raw))
        .await
        .unwrap()
        .unwrap();
    let (headers, body) = raw.split_once("\r\n\r\n").unwrap();
    assert_eq!(
        headers
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse::<u16>()
            .unwrap(),
        status,
        "{raw}"
    );
    if body.starts_with("data:") {
        assert!(headers.contains("text/event-stream"));
    }
    body.into()
}

fn concat(events: &[Value], pointer: &str) -> String {
    events
        .iter()
        .filter_map(|e| e["delta"].pointer(pointer)?.as_str())
        .collect()
}

#[tokio::test]
async fn single_prefill_sampling_eos_and_structured_output() {
    let mut script = vec![MSG_MODEL, THINK_START];
    script.extend(TOKENIZER.encode("plan now  "));
    script.extend([END_MESSAGE, MSG_MODEL]);
    script.extend(TOKENIZER.encode("weather"));
    script.push(TOOL_START);
    script.extend(TOKENIZER.encode(r#"{"name":"weather","args":{"city":"Seoul"}}"#));
    script.extend([END_MESSAGE, MSG_MODEL, TEXT_START]);
    script.extend(TOKENIZER.encode("Done!"));
    script.extend([END_MESSAGE, EOS]);
    let s = Server::start(script.clone(), true).await;
    let mut req = json!({
        "model":"mini","messages":[
            {"role":"system","content":"tools"},
            {"role":"user","content":"weather?"},
            {"role":"assistant","reasoning_content":"previous","tool_calls":[
                {"id":"old","function":{"name":"weather","arguments":"{}"}}
            ]},
            {"role":"tool","tool_call_id":"old","content":"retry"}
        ],
        "tools":[{"type":"function","function":{"name":"weather","parameters":
            {"type":"object","properties":{"city":{"type":"string"}}}}}],
        "parallel_tool_calls":false, "tool_choice":{"type":"function","function":{"name":"weather"}},
        "reasoning_effort":"xhigh","include_reasoning":true,
        "temperature":0.75,"seed":18446744073709551614u64,"max_tokens":128
    });
    let chat = serde_json::from_value(req.clone()).unwrap();
    let prompt = InklingChatRenderer::new(&TOKENIZER).render(&chat).unwrap();
    let response = s.json(CHAT, req.clone(), 200).await;
    let choice = &response["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    let message = &choice["message"];
    assert_eq!(message["reasoning_content"], "plan now");
    assert_eq!(message["content"], "Done!");
    let call = &message["tool_calls"][0];
    assert!(call.get("index").is_none());
    assert_eq!(
        call["function"],
        json!({"name":"weather","arguments":r#"{"city":"Seoul"}"#})
    );
    assert_eq!(
        response["usage"],
        json!({"prompt_tokens":prompt.len(),"completion_tokens":script.len(),"total_tokens":prompt.len()+script.len()})
    );
    {
        let trace = s.trace.lock().unwrap();
        assert_eq!(trace.calls.len(), 1);
        assert_eq!(trace.steps, script.len());
        let (prefix, count, params) = &trace.calls[0];
        assert_eq!(
            prefix,
            &prompt.iter().map(|&id| id as i32).collect::<Vec<_>>()
        );
        assert_eq!(*count, 128);
        assert!(params.dflash);
        assert_eq!(params.temperature, 0.75);
        assert_eq!(params.seed, u64::MAX - 1);
    }
    let events = s.sse(req.clone()).await;
    assert_eq!(events.last().unwrap()["finish_reason"], "tool_calls");
    assert_eq!(concat(&events, "/reasoning_content"), "plan now");
    assert_eq!(concat(&events, "/content"), "Done!");
    let calls: Vec<_> = events
        .iter()
        .filter_map(|e| e["delta"].pointer("/tool_calls/0"))
        .collect();
    assert!(calls.len() > 2);
    assert_eq!(calls[0]["function"]["name"], "weather");
    assert_eq!(calls[0]["type"], "function");
    assert!(calls[0]["id"].is_string());
    assert!(calls.iter().all(|c| c["index"] == 0));
    assert_eq!(
        concat(&events, "/tool_calls/0/function/arguments"),
        r#"{"city":"Seoul"}"#
    );
    req["include_reasoning"] = json!(false);
    req["tool_choice"] = json!("none");
    let events = s.sse(req.clone()).await;
    assert!(
        events
            .iter()
            .all(|e| e["delta"].get("reasoning_content").is_none()
                && e["delta"].get("tool_calls").is_none())
    );
    assert_eq!(events.last().unwrap()["finish_reason"], "stop");
    let response = s.json(CHAT, req, 200).await;
    assert_eq!(
        response["choices"][0]["message"],
        json!({"role":"assistant","content":"Done!"})
    );
}

#[tokio::test]
async fn continuation_split_utf8_length_and_eos_at_the_limit() {
    let mut req = request();
    req["messages"]
        .as_array_mut()
        .unwrap()
        .push(json!({"role":"assistant","content":"answer: "}));
    req["continue_final_message"] = json!(true);
    let mut script: Vec<u32> = "💡"
        .bytes()
        .map(|b| {
            (0..256)
                .find(|&id| TOKENIZER.token_bytes(id).unwrap() == [b])
                .unwrap()
        })
        .collect();
    script.push(EOS);
    for (limit, text, finish) in [(3, "�", "length"), (4, "💡", "length"), (5, "💡", "stop")]
    {
        req["max_completion_tokens"] = json!(limit);
        let s = Server::start(script.clone(), false).await;
        let events = s.sse(req.clone()).await;
        assert_eq!(concat(&events, "/content"), text);
        assert_eq!(events.last().unwrap()["finish_reason"], finish);
        s.app.load_model(model()).await.unwrap();
        let response = s.json(CHAT, req.clone(), 200).await;
        assert_eq!(response["choices"][0]["message"]["content"], text);
        assert_eq!(response["choices"][0]["finish_reason"], finish);
        assert_eq!(response["usage"]["completion_tokens"], limit);
        let trace = s.trace.lock().unwrap();
        assert_eq!(trace.lifecycle, ["load", "load"]);
        assert_eq!(trace.calls.len(), 2);
        for (prefix, count, params) in &trace.calls {
            assert_eq!(*count, limit);
            assert!(!params.dflash);
            let decoded = TOKENIZER
                .decode(&prefix.iter().map(|&i| i as u32).collect::<Vec<_>>(), false)
                .unwrap();
            assert!(decoded.ends_with("<|message_model|><|content_text|>answer: "));
        }
    }
}

#[tokio::test]
async fn invalid_requests_fail_before_headers_or_native_generation() {
    let s = Server::start(vec![EOS], true).await;
    for (field, value) in [
        ("max_tokens", json!(497)), // 16 prompt tokens + 497 > 32 KV pages
        ("max_tokens", json!(0)),
        ("temperature", json!(-0.5)),
        ("tool_choice", json!("bad")),
        ("reasoning_effort", json!(1.0)),
    ] {
        let mut req = request();
        req["stream"] = json!(true);
        req[field] = value;
        assert_eq!(
            s.json(CHAT, req, 400).await["error"]["type"],
            "invalid_request_error"
        );
        assert_eq!(s.app.snapshot().active_requests, 0);
    }
    assert!(s.trace.lock().unwrap().calls.is_empty());
    let mut req = request();
    req["max_tokens"] = json!(496);
    let response = s.json(CHAT, req, 200).await;
    assert_eq!(response["usage"]["completion_tokens"], 1);
    assert_eq!(response["choices"][0]["finish_reason"], "stop");
    let metrics = read(s.send("GET", "/metrics", Value::Null).await, 200).await;
    assert!(metrics.contains("ptx_completed_requests_total 1\n"));
    assert!(metrics.contains("ptx_prompt_tokens_total 16\n"));
    assert!(metrics.contains("ptx_completion_tokens_total 1\n"));
    assert_eq!(
        s.trace.lock().unwrap().calls[0].0,
        [
            200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010, 200000,
            200004, 4896, 200010
        ]
    );
}

#[tokio::test]
async fn disconnect_during_native_call_unblocks_drain_then_sleep_and_wake() {
    let mut script = vec![MSG_MODEL, TEXT_START];
    script.extend(vec![4896; 200]); // "Hi"
    let s = Server::start(script, true).await;
    let (release, gate) = sync::channel();
    s.trace.lock().unwrap().pause = Some(gate);
    assert_eq!(
        s.json("/v1/models", Value::Null, 200).await["data"][0]["id"],
        "mini"
    );
    let mut req = request();
    req["stream"] = json!(true);
    let mut stream = s.send("POST", CHAT, req.clone()).await;
    let mut first = Vec::new();
    timeout(LIMIT, async {
        let mut buf = [0; 512];
        while !String::from_utf8_lossy(&first).contains(r#""content":"Hi""#) {
            let n = stream.read(&mut buf).await.unwrap();
            assert!(n > 0);
            first.extend_from_slice(&buf[..n]);
        }
        while s.trace.lock().unwrap().steps != 4 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    // Also cancel a job queued behind the blocked call, before SSE headers.
    let queued = s.send("POST", CHAT, req).await;
    s.wait_for(EnginePhase::Ready, 2).await;
    drop(queued);
    s.wait_for(EnginePhase::Ready, 1).await;
    let sleep = s.send("POST", SLEEP, Value::Null).await;
    s.wait_for(EnginePhase::Draining, 1).await;
    assert_eq!(
        s.json("/health", Value::Null, 503).await["phase"],
        "Draining"
    );
    assert_eq!(s.app.snapshot().active_requests, 1);
    let metrics = read(s.send("GET", "/metrics", Value::Null).await, 200).await;
    assert!(metrics.contains("ptx_active_requests 1\n"));
    s.json(CHAT, request(), 503).await;
    s.json("/wake_up", Value::Null, 409).await;
    drop(stream);
    s.wait_for(EnginePhase::Draining, 0).await;
    assert_eq!(s.trace.lock().unwrap().lifecycle, ["load"]);
    release.send(()).unwrap();
    assert!(read(sleep, 200).await.contains("Sleeping"));
    assert_eq!(s.trace.lock().unwrap().calls.len(), 1);
    assert_eq!(s.trace.lock().unwrap().steps, 4);
    assert_eq!(
        s.json("/is_sleeping", Value::Null, 200).await["is_sleeping"],
        true
    );
    s.json(CHAT, request(), 503).await;
    assert_eq!(s.json("/wake_up", Value::Null, 200).await["phase"], "Ready");
    assert_eq!(
        s.trace.lock().unwrap().lifecycle,
        ["load", "sleep", "sample", "wake"]
    );
    let mut req = request();
    req["max_tokens"] = json!(3);
    assert_eq!(
        s.json(CHAT, req, 200).await["choices"][0]["message"]["content"],
        "Hi"
    );
}

#[tokio::test]
async fn unsafe_fresh_sample_faults_after_worker_offload() {
    let s = Server::start(vec![EOS], false).await;
    s.trace.lock().unwrap().unsafe_memory = true;
    s.json(SLEEP, Value::Null, 503).await;
    assert_eq!(s.app.snapshot().phase, EnginePhase::Faulted);
    assert_eq!(
        s.json("/is_sleeping", Value::Null, 200).await["is_sleeping"],
        false
    );
    assert_eq!(
        s.trace.lock().unwrap().lifecycle,
        ["load", "sleep", "sample"]
    );
}

#[tokio::test]
async fn reload_validates_family_before_drain_and_recovers_from_open_failure() {
    let s = Server::start(vec![EOS], true).await;
    let mut replacement = json!(model());
    replacement["family"] = json!("Qwen4");
    s.json("/v1/engine/load", replacement, 400).await;
    let snapshot = s.app.snapshot();
    assert_eq!(snapshot.phase, EnginePhase::Ready);
    assert_eq!(snapshot.epoch, 2);
    let mut broken = json!(model());
    broken["id"] = json!("broken");
    s.json("/v1/engine/load", broken, 503).await;
    let snapshot = s.app.snapshot();
    assert_eq!(snapshot.phase, EnginePhase::Faulted);
    assert!(snapshot.loaded_model.is_none());
    assert_eq!(
        snapshot.last_error.as_deref(),
        Some("failed to open checkpoint")
    );
    s.json("/v1/engine/load", json!(model()), 200).await;
    s.json(CHAT, request(), 200).await;
    assert_eq!(s.trace.lock().unwrap().lifecycle, ["load", "load"]);
}

#[tokio::test]
async fn decoder_failure_terminates_stream_without_a_successful_finish() {
    let s = Server::start(vec![MSG_MODEL, TEXT_START, 4896, VOCAB_SIZE, EOS], false).await;
    let mut req = request();
    req["stream"] = json!(true);
    let body = read(s.send("POST", CHAT, req).await, 200).await;
    assert!(body.contains(r#""content":"Hi""#));
    assert!(body.contains(r#""type":"engine_error""#));
    assert!(!body.contains(r#""finish_reason":""#));
    assert!(body.ends_with("data: [DONE]\n\n"));
    assert_eq!(s.app.snapshot().active_requests, 0);
    assert_eq!(
        s.json("/health", Value::Null, 503).await["phase"],
        "Faulted"
    );
    s.app.load_model(model()).await.unwrap();
    assert_eq!(s.json("/health", Value::Null, 200).await["phase"], "Ready");
    let response = s.json(CHAT, request(), 503).await;
    assert_eq!(response["error"]["type"], "engine_error");
    assert_eq!(s.app.snapshot().active_requests, 0);
    assert_eq!(s.app.snapshot().phase, EnginePhase::Faulted);
}

#[tokio::test]
async fn streaming_stop_holds_back_tokens_and_their_scores() {
    let mut script = vec![MSG_MODEL, TEXT_START, 4896];
    script.extend(TOKENIZER.encode("<<END>>trailing"));
    script.push(EOS);
    let mut req = request();
    req["stop"] = json!(["<<END>>", "other"]);
    req["logprobs"] = json!(true);
    req["top_logprobs"] = json!(2);
    req["max_tokens"] = json!(16);
    req["temperature"] = json!(0.);
    for stream in [true, false] {
        let s = Server::start(script.clone(), true).await;
        let choices = if stream {
            let choices = s.sse(req.clone()).await;
            assert_eq!(concat(&choices, "/content"), "Hi");
            choices
        } else {
            let body = s.json(CHAT, req.clone(), 200).await;
            assert_eq!(body["choices"][0]["message"]["content"], "Hi");
            body["choices"].as_array().unwrap().clone()
        };
        assert_eq!(choices.last().unwrap()["finish_reason"], "stop");
        let scores = choices
            .iter()
            .filter_map(|c| c["logprobs"]["content"].as_array())
            .flatten()
            .collect::<Vec<_>>();
        assert_eq!(scores.len(), 1);
        assert_eq!(scores[0]["token"], "Hi");
        assert_eq!(scores[0]["bytes"], json!([72, 105]));
        assert_eq!(scores[0]["top_logprobs"].as_array().unwrap().len(), 2);
        assert!(s.trace.lock().unwrap().steps < script.len());
    }
}

#[tokio::test]
async fn logits_bias_and_ignore_eos_are_applied_before_selection() {
    let s = Server::start(vec![MSG_MODEL, TEXT_START, EOS], false).await;
    let mut req = request();
    req["temperature"] = json!(0.);
    req["top_k"] = json!(1);
    req["ignore_eos"] = json!(true);
    req["max_tokens"] = json!(3);
    req["logit_bias"] = json!({"4896":1.});
    let body = s.json(CHAT, req.clone(), 200).await;
    assert_eq!(body["choices"][0]["message"]["content"], "Hi");
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    req["logit_bias"] = json!({"200058":1.});
    s.json(CHAT, req, 400).await;
}

fn schema_request() -> Value {
    let mut req = request();
    req["max_tokens"] = json!(20);
    req["temperature"] = json!(0.);
    req["response_format"] = json!({"type":"json_schema","json_schema":{"name":"test","strict":true,
       "schema":{"type":"object","properties":{"x":{"const":1}},"required":["x"],"additionalProperties":false}}});
    req
}

#[tokio::test]
async fn schema_masks_invalid_logits_with_checkpoint_vocabulary() {
    let mut script = vec![MSG_MODEL, TEXT_START];
    script.extend(TOKENIZER.encode(r#"{"x":1}"#));
    script.extend([END_MESSAGE, EOS]);
    let s = Server::start(script, false).await;
    let mut req = schema_request();
    // The bias would select "Hi" for every token without a grammar.
    req["logit_bias"] = json!({"4896":90.});
    let body = s.json(CHAT, req, 200).await;
    assert_eq!(body["choices"][0]["message"]["content"], r#"{"x":1}"#);
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn schema_framing_follows_the_rendered_continuation() {
    let text = r#"{"x":1}"#;
    let ids = TOKENIZER.encode(text);
    for empty_assistant in [false, true] {
        let mut req = schema_request();
        req["continue_final_message"] = json!(true);
        req["logprobs"] = json!(true);
        let mut script = Vec::new();
        if empty_assistant {
            req["messages"]
                .as_array_mut()
                .unwrap()
                .push(json!({"role":"assistant","content":""}));
        } else {
            script.extend([MSG_MODEL, TEXT_START]);
        }
        let generated_header = script.len();
        script.extend_from_slice(&ids);
        script.extend([END_MESSAGE, EOS]);
        for (format, stream) in [
            ("json_schema", false),
            ("json_schema", true),
            ("json_object", false),
            ("json_object", true),
        ] {
            let mut payload = req.clone();
            if format == "json_object" {
                payload["response_format"] = json!({"type":"json_object"});
            }
            let s = Server::start(script.clone(), false).await;
            let choices = if stream {
                let choices = s.sse(payload).await;
                assert_eq!(concat(&choices, "/content"), text);
                choices
            } else {
                let body = s.json(CHAT, payload, 200).await;
                assert_eq!(body["choices"][0]["message"]["content"], text);
                body["choices"].as_array().unwrap().clone()
            };
            assert_eq!(choices.last().unwrap()["finish_reason"], "stop");
            let scored_text: String = choices
                .iter()
                .filter_map(|choice| choice["logprobs"]["content"].as_array())
                .flatten()
                .map(|score| score["token"].as_str().unwrap())
                .collect();
            assert_eq!(
                scored_text, text,
                "{format}, empty_assistant={empty_assistant}, stream={stream}, {choices:?}"
            );
            // The prompt or the decoder supplies exactly one text header.
            let trace = s.trace.lock().unwrap();
            let header = [MSG_MODEL as i32, TEXT_START as i32];
            assert_eq!(trace.calls[0].0.ends_with(&header), empty_assistant);
            assert_eq!(trace.calls.len(), 1);
            let mut actual = trace.calls[0].0.clone();
            actual.extend_from_slice(&trace.selected[..generated_header + 1]);
            assert!(actual.ends_with(&[header[0], header[1], ids[0] as i32]));
        }
    }
}
