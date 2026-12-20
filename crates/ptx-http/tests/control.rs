use ptx_http::*;
use ptx_kv::{HostL2Cache, L2Entry};
use futures_util::future::BoxFuture;
use serde_json::{Value, json};
use std::{
    net::SocketAddr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    sync::Semaphore,
    task::JoinHandle,
    time::timeout,
};

const SAFE: MemoryUsage = MemoryUsage {
    vram_mib_per_gpu: [1024, 1024],
    ct211_ram_mib: 28672,
};
const LIMIT: Duration = Duration::from_secs(5);
const CHAT: &str = "/v1/chat/completions";
const LOAD: &str = "/v1/engine/load";
const SLEEP: &str = "/sleep?level=1";

fn model() -> Value {
    json!({"id":"test","family":"Inkling2","path":"/model","quant":"NVFP4","revision_sha256":"a".repeat(64)})
}
fn chat(stream: bool) -> Value {
    json!({"model":"test","messages":[{"role":"user","content":"one two"}],"stream":stream})
}

#[derive(Clone)]
struct Samples(Arc<Mutex<Result<MemoryUsage, String>>>);
impl Telemetry for Samples {
    fn measure(&self) -> BoxFuture<'_, Result<MemoryUsage, String>> {
        Box::pin(async { self.0.lock().unwrap().clone() })
    }
}

#[derive(Clone)]
struct Gate {
    tokens: Arc<Semaphore>,
    offloaded: Arc<AtomicBool>,
    fail: bool,
}
impl Gate {
    fn new() -> Self {
        Self {
            tokens: Arc::new(Semaphore::new(0)),
            offloaded: Arc::new(AtomicBool::new(false)),
            fail: false,
        }
    }
}
impl InferenceBackend for Gate {
    fn load(&self, _: LoadedModelInfo) -> BoxFuture<'_, BackendResult<()>> {
        Box::pin(async { Ok(()) })
    }
    fn wake_up(&self) -> BoxFuture<'_, BackendResult<()>> {
        Box::pin(async { Ok(()) })
    }
    fn sleep(&self) -> BoxFuture<'_, BackendResult<()>> {
        Box::pin(async {
            if self.fail {
                return Err("VMM offload failed".into());
            }
            self.offloaded.store(true, Ordering::Release);
            Ok(())
        })
    }
    fn generate(&self, _: ChatRequest) -> BackendResult<BackendOutput> {
        let tokens = self.tokens.clone();
        Ok(BackendOutput::Text(Box::pin(async_stream::stream! {
            tokens.acquire().await.unwrap().forget();
            yield Ok("released".to_string());
        })))
    }
}

struct Server {
    address: SocketAddr,
    app: ControlPlane,
    samples: Samples,
    l2: Arc<Mutex<HostL2Cache>>,
    task: JoinHandle<()>,
}
impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}
impl Server {
    async fn start(backend: impl InferenceBackend) -> Self {
        let listener = bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.local_addr().unwrap();
        let samples = Samples(Arc::new(Mutex::new(Ok(SAFE))));
        let l2 = Arc::new(Mutex::new(HostL2Cache::new(1024)));
        let app = ControlPlane::new(backend, samples.clone()).with_l2(l2.clone());
        let router = app.clone().router();
        let task = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        Self {
            address,
            app,
            samples,
            l2,
            task,
        }
    }
    async fn wait_for(&self, phase: EnginePhase, n: usize) {
        timeout(LIMIT, async {
            loop {
                let s = self.app.snapshot();
                if s.phase == phase && s.active_requests == n {
                    return;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    }
    async fn get(&self, path: &str, status: u16) -> Value {
        let body = read(send(self.address, "GET", path, Value::Null).await, status).await;
        serde_json::from_str(&body).unwrap()
    }
    async fn post(&self, path: &str, data: Value, status: u16) -> Value {
        let (actual, body) = self.post_response(path, data).await;
        assert_eq!(actual, status, "{path}: {body}");
        body
    }
    async fn post_response(&self, path: &str, data: Value) -> (u16, Value) {
        let (status, body) = read_response(send(self.address, "POST", path, data).await).await;
        (status, serde_json::from_str(&body).unwrap())
    }
    async fn load(&self) {
        assert_eq!(self.post(LOAD, model(), 200).await["phase"], "Ready");
    }
}

// HTTP/1.0 with close framing lets the same reader inspect SSE event boundaries.
async fn send(addr: SocketAddr, method: &str, path: &str, data: Value) -> TcpStream {
    let mut socket = TcpStream::connect(addr).await.unwrap();
    let body = if data.is_null() {
        String::new()
    } else {
        data.to_string()
    };
    let request = format!(
        "{method} {path} HTTP/1.0\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    socket.write_all(request.as_bytes()).await.unwrap();
    socket
}
async fn read(socket: TcpStream, status: u16) -> String {
    let (actual, body) = read_response(socket).await;
    assert_eq!(actual, status, "{body}");
    body
}
async fn read_response(mut socket: TcpStream) -> (u16, String) {
    let mut raw = String::new();
    timeout(LIMIT, socket.read_to_string(&mut raw))
        .await
        .unwrap()
        .unwrap();
    let (headers, body) = raw.split_once("\r\n\r\n").unwrap();
    let status = headers.split_whitespace().nth(1).unwrap().parse().unwrap();
    if body.starts_with("data:") {
        assert!(headers.to_lowercase().contains("text/event-stream"));
    }
    (status, body.to_owned())
}

#[tokio::test]
async fn health_state_models_and_json_completion() {
    let s = Server::start(MockBackend).await;
    assert_eq!(s.get("/health", 503).await["phase"], "Idle");
    assert_eq!(s.get("/v1/models", 200).await["data"], json!([]));
    s.post(CHAT, chat(false), 503).await;
    let mut invalid = model();
    invalid["revision_sha256"] = json!("bad");
    s.post(LOAD, invalid, 400).await;
    assert_eq!(s.app.snapshot().epoch, 0);
    s.load().await;
    assert_eq!(s.get("/health", 200).await["ready"], true);
    let state = s.get("/v1/engine/state", 200).await;
    assert_eq!(state["loaded_model"], model());
    assert_eq!(state["epoch"], 2);
    assert_eq!(state["ct211_ram_mib"], 28672);
    assert!(state["process_rss_mib"].as_u64().unwrap() > 0);
    assert_eq!(s.get("/v1/models", 200).await["data"][0]["id"], "test");
    let mut wrong = chat(false);
    wrong["model"] = json!("other");
    s.post(CHAT, wrong, 404).await;
    let body = s.post(CHAT, chat(false), 200).await;
    assert_eq!(body["choices"][0]["message"]["content"], "one two");
    assert_eq!(s.app.snapshot().active_requests, 0);
    s.post("/sleep?level=2", Value::Null, 400).await;
    s.post("/wake_up", Value::Null, 409).await;
}

#[tokio::test]
async fn sse_wire_frames_end_in_double_lf_including_done() {
    let s = Server::start(MockBackend).await;
    s.load().await;
    let events = read(send(s.address, "POST", CHAT, chat(true)).await, 200).await;
    assert!(events.ends_with("data: [DONE]\n\n"), "{events:?}");
    let mut frames = events.split_terminator("\n\n");
    let chunks = frames
        .by_ref()
        .take(4)
        .map(|frame| {
            assert!(!frame.contains(['\r', '\n']), "{frame:?}");
            let payload = frame.strip_prefix("data: ").unwrap();
            serde_json::from_str::<Value>(payload).unwrap()
        })
        .collect::<Vec<_>>();
    assert_eq!(chunks.len(), 4);
    assert_eq!(frames.next(), Some("data: [DONE]"));
    assert_eq!(frames.next(), None);
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(chunks[1]["choices"][0]["delta"]["content"], "one ");
    assert_eq!(chunks[2]["choices"][0]["delta"]["content"], "two");
    assert_eq!(chunks[3]["choices"][0]["finish_reason"], "stop");
    assert!(chunks.iter().all(|v| v["id"] == chunks[0]["id"]));
    assert_eq!(s.app.snapshot().active_requests, 0);
}

#[tokio::test]
async fn draining_waits_for_both_response_types_before_sleep_and_wake() {
    let gate = Gate::new();
    let s = Server::start(gate.clone()).await;
    s.load().await;
    s.l2.lock()
        .unwrap()
        .insert(
            vec![8; 16],
            L2Entry {
                offset: 0,
                bytes: 512,
            },
        )
        .unwrap();
    let a = send(s.address, "POST", CHAT, chat(true)).await;
    let b = send(s.address, "POST", CHAT, chat(false)).await;
    s.wait_for(EnginePhase::Ready, 2).await;
    let sleep = send(s.address, "POST", SLEEP, Value::Null).await;
    s.wait_for(EnginePhase::Draining, 2).await;
    assert_eq!(s.get("/health", 503).await["phase"], "Draining");
    assert_eq!(
        s.get("/is_sleeping", 200).await,
        json!({"is_sleeping":false})
    );
    s.post(CHAT, chat(true), 503).await;
    s.post(LOAD, model(), 409).await;
    s.post(SLEEP, Value::Null, 409).await;
    let draining = json!(s.app.snapshot());
    assert_eq!(draining["epoch"], 3);
    s.post("/wake_up", Value::Null, 409).await;
    assert_eq!(json!(s.app.snapshot()), draining);
    gate.tokens.add_permits(1);
    s.wait_for(EnginePhase::Draining, 1).await;
    assert_eq!(s.l2.lock().unwrap().bytes(), 512);
    assert!(!gate.offloaded.load(Ordering::Acquire));
    gate.tokens.add_permits(1);
    assert!(read(a, 200).await.contains("[DONE]"));
    assert!(read(b, 200).await.contains("released"));
    assert!(read(sleep, 200).await.contains("Sleeping"));
    assert!(gate.offloaded.load(Ordering::Acquire));
    assert_eq!(s.l2.lock().unwrap().bytes(), 0);
    assert_eq!(
        s.get("/is_sleeping", 200).await,
        json!({"is_sleeping":true})
    );
    assert_eq!(s.get("/health", 503).await["phase"], "Sleeping");
    assert_eq!(s.post("/wake_up", Value::Null, 200).await["epoch"], 6);
    assert_eq!(s.get("/health", 200).await["ready"], true);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn simultaneous_sleep_and_wake_preserve_phase_and_epoch() {
    use EnginePhase::{Ready, Sleeping};

    for initial in [Ready, Sleeping] {
        let s = Server::start(MockBackend).await;
        s.load().await;
        if initial == Sleeping {
            s.post(SLEEP, Value::Null, 200).await;
        }
        let before = s.app.snapshot();
        assert_eq!(before.phase, initial);
        let (sleep, wake) = tokio::join!(
            s.post_response(SLEEP, Value::Null),
            s.post_response("/wake_up", Value::Null),
        );

        // Only one order can succeed from each initial phase. A conflicting
        // request may return 409 even while the other is checking its phase.
        let mut operations = [(sleep, Sleeping), (wake, Ready)];
        if initial == Sleeping {
            operations.reverse();
        }
        let mut expected = json!(&before);
        let mut epoch = before.epoch;
        for ((status, body), target) in operations {
            match status {
                409 => assert_eq!(body["error"]["code"], 409),
                200 => {
                    assert_ne!(expected["phase"], json!(target));
                    epoch += 2;
                    assert_eq!(body["phase"], json!(target));
                    assert_eq!(body["epoch"], epoch);
                    assert_eq!(body["loaded_model"], model());
                    assert_eq!(body["active_requests"], 0);
                    assert!(body["last_error"].is_null());
                    expected = body;
                }
                _ => panic!("unexpected {target:?} response {status}: {body}"),
            }
        }
        assert_eq!(json!(s.app.snapshot()), expected);
        let next = match s.app.snapshot().phase {
            Ready => SLEEP,
            Sleeping => "/wake_up",
            other => panic!("race stranded the engine in {other:?}"),
        };
        assert_eq!(s.post(next, Value::Null, 200).await["epoch"], epoch + 2);
    }
}

#[tokio::test]
async fn faulted_and_unsafe_or_missing_samples_fail_closed() {
    for sample in [
        Ok(MemoryUsage {
            vram_mib_per_gpu: [1025, 0],
            ..SAFE
        }),
        Ok(MemoryUsage {
            vram_mib_per_gpu: [0, 1025],
            ..SAFE
        }),
        Ok(MemoryUsage {
            ct211_ram_mib: 28673,
            ..SAFE
        }),
        Err("missing GPU".into()),
    ] {
        let s = Server::start(MockBackend).await;
        s.load().await;
        assert_eq!(
            s.get("/v1/engine/state", 200).await["vram_mib_per_gpu"],
            json!([1024, 1024])
        );
        *s.samples.0.lock().unwrap() = sample;
        s.post(SLEEP, Value::Null, 503).await;
        let health = s.get("/health", 503).await;
        assert_eq!(health["phase"], "Faulted");
        assert!(health["last_error"].is_string());
        assert_eq!(
            s.get("/is_sleeping", 200).await,
            json!({"is_sleeping":false})
        );
        s.post(SLEEP, Value::Null, 503).await;
        s.post("/wake_up", Value::Null, 503).await;
        s.post(CHAT, chat(false), 503).await;
        s.load().await;
        assert!(s.app.snapshot().last_error.is_none());
    }
    let s = Server::start(Gate {
        fail: true,
        ..Gate::new()
    })
    .await;
    s.load().await;
    s.post(SLEEP, Value::Null, 503).await;
    assert_eq!(s.app.snapshot().phase, EnginePhase::Faulted);
    assert_eq!(
        s.app.snapshot().last_error.as_deref(),
        Some("VMM offload failed")
    );
}

#[tokio::test]
async fn disconnected_sleep_client_cannot_strand_draining() {
    let gate = Gate::new();
    let s = Server::start(gate.clone()).await;
    s.load().await;
    let stream = send(s.address, "POST", CHAT, chat(true)).await;
    s.wait_for(EnginePhase::Ready, 1).await;
    let admin = send(s.address, "POST", SLEEP, Value::Null).await;
    s.wait_for(EnginePhase::Draining, 1).await;
    drop(admin);
    gate.tokens.add_permits(1);
    read(stream, 200).await;
    s.wait_for(EnginePhase::Sleeping, 0).await;
}

#[tokio::test]
async fn freebind_allows_nonlocal_ipv4() {
    let socket = bind("192.0.2.123:0".parse().unwrap()).unwrap();
    assert_eq!(socket.local_addr().unwrap().ip().to_string(), "192.0.2.123");
}

struct InklingOutput;

impl InferenceBackend for InklingOutput {
    fn load(&self, _: LoadedModelInfo) -> BoxFuture<'_, BackendResult<()>> {
        Box::pin(async { Ok(()) })
    }
    fn wake_up(&self) -> BoxFuture<'_, BackendResult<()>> {
        Box::pin(async { Ok(()) })
    }
    fn sleep(&self) -> BoxFuture<'_, BackendResult<()>> {
        Box::pin(async { Ok(()) })
    }
    fn generate(&self, request: ChatRequest) -> BackendResult<BackendOutput> {
        assert_eq!(request.reasoning_effort, "xhigh");
        assert_eq!(request.parallel_tool_calls, Some(false));
        assert_eq!(request.tools.as_ref().unwrap()[0].function.name, "weather");
        assert_eq!(
            request.messages[1].reasoning_content.as_deref(),
            Some("history")
        );
        assert_eq!(
            request.messages[1].tool_calls.as_ref().unwrap()[0]
                .id
                .as_deref(),
            Some("old")
        );
        assert_eq!(request.messages[2].tool_call_id.as_deref(), Some("old"));
        let pieces = [
            "<|message_model|><|content_think",
            "ing|>plan ",
            "now \n<|end_message|><|message_model|>author<|content_invoke_",
            "tool_json|>{\"name\":\"weather\"",
            ",\"args\":{\"city\":\"Se",
            "oul\"}}",
            "<|end_message|><|message_model|><|content_text|>OK<|end_message|><|content_model_end_sampling|>",
        ];
        Ok(BackendOutput::Text(Box::pin(futures_util::stream::iter(
            pieces.into_iter().map(|s| Ok(s.to_owned())),
        ))))
    }
}

fn inkling_chat(stream: bool) -> Value {
    json!({
        "model":"test","stream":stream,
        "messages":[
            {"role":"user","content":"weather"},
            {"role":"assistant","content":null,"reasoning_content":"history",
             "tool_calls":[{"type":"function","id":"old","function":{"name":"weather","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"old","content":[{"type":"tool_error","text":"retry"}]}
        ],
        "tools":[{"type":"function","function":{"name":"weather","parameters":
            {"type":"object","properties":{"city":{"type":"string"}}}}}],
        "tool_choice":{"type":"function","function":{"name":"weather"}},
        "parallel_tool_calls":false, "include_reasoning":true, "reasoning_effort":"xhigh"
    })
}

#[tokio::test]
async fn inkling_json_reasoning_tools_trailing_content_and_suppression() {
    let s = Server::start(InklingOutput).await;
    s.load().await;
    let mut req = inkling_chat(false);
    let response = s.post(CHAT, req.clone(), 200).await;
    let choice = &response["choices"][0];
    let msg = &choice["message"];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(msg["role"], "assistant");
    assert_eq!(msg["reasoning_content"], "plan now");
    assert_eq!(msg["content"], "OK");
    let call = &msg["tool_calls"][0];
    assert_eq!(call["type"], "function");
    assert!(call.get("index").is_none());
    assert!(call["id"].as_str().unwrap().starts_with("chatcmpl-tool-"));
    assert_eq!(
        call["function"],
        json!({"name":"weather","arguments":r#"{"city":"Seoul"}"#})
    );

    req["include_reasoning"] = json!(false);
    req["tool_choice"] = json!("none");
    let hidden = s.post(CHAT, req, 200).await;
    assert_eq!(
        hidden["choices"][0]["message"],
        json!({"role":"assistant","content":"OK"})
    );
    assert_eq!(hidden["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn inkling_sse_emits_only_stable_argument_suffixes_and_drains_after_tools() {
    let s = Server::start(InklingOutput).await;
    s.load().await;
    let mut req = inkling_chat(true);
    let body = read(send(s.address, "POST", CHAT, req.clone()).await, 200).await;
    assert!(body.ends_with("data: [DONE]\n\n"));
    assert!(!body.contains("<|") && !body.contains("author"));
    let choices: Vec<_> = body
        .split_terminator("\n\n")
        .take_while(|frame| *frame != "data: [DONE]")
        .map(|frame| {
            let data: Value = serde_json::from_str(frame.strip_prefix("data: ").unwrap()).unwrap();
            data["choices"][0].clone()
        })
        .collect();
    assert_eq!(choices.len(), 9, "{body}");
    assert_eq!(choices[0]["delta"], json!({"role":"assistant"}));
    assert_eq!(choices[1]["delta"], json!({"reasoning_content":"plan"}));
    assert_eq!(choices[2]["delta"], json!({"reasoning_content":" now"}));
    let call = &choices[3]["delta"]["tool_calls"][0];
    assert_eq!(call["index"], 0);
    assert_eq!(call["type"], "function");
    assert!(call["id"].is_string());
    assert_eq!(call["function"], json!({"name":"weather"}));
    for (chunk, part) in choices[4..7].iter().zip([r#"{"city":"Se"#, "oul", "\"}"]) {
        assert_eq!(
            chunk["delta"],
            json!({"tool_calls":[{"index":0,"function":{"arguments":part}}]})
        );
    }
    assert_eq!(choices[7]["delta"], json!({"content":"OK"}));
    assert_eq!(choices[8]["finish_reason"], "tool_calls");
    req["include_reasoning"] = json!(false);
    req["tool_choice"] = json!("none");
    let hidden = read(send(s.address, "POST", CHAT, req).await, 200).await;
    assert!(
        !hidden.contains("plan") && !hidden.contains("weather") && !hidden.contains("tool_calls")
    );
    assert!(hidden.contains(r#""content":"OK""#) && hidden.contains(r#""finish_reason":"stop""#));
}

#[tokio::test]
async fn invalid_inkling_fields_fail_before_generation() {
    let s = Server::start(InklingOutput).await;
    s.load().await;
    for (key, bad) in [
        ("reasoning_effort", json!(true)),
        ("reasoning_effort", json!(1.0)),
        ("tool_choice", json!("invalid")),
        ("tools", json!([{"function":{"name":"f","parameters":[]}}])),
        (
            "messages",
            json!([{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":"[1]"}}]}]),
        ),
    ] {
        let mut req = chat(false);
        req[key] = bad;
        s.post(CHAT, req, 400).await;
        assert_eq!(s.app.snapshot().active_requests, 0);
    }
}

#[tokio::test]
async fn sampling_errors_are_openai_400s_before_stream_headers() {
    let s = Server::start(MockBackend).await;
    s.load().await;
    for (key, value) in [
        ("temperature", json!(2.1)),
        ("top_p", json!(0)),
        ("top_p", json!(1.1)),
        ("top_k", json!(-2)),
        ("top_k", json!(1.5)),
        ("min_p", json!(-0.1)),
        ("min_p", json!(1.2)),
        ("repetition_penalty", json!(0)),
        ("frequency_penalty", json!(-2.01)),
        ("presence_penalty", json!(2.01)),
        ("seed", json!(-1)),
        ("stop", json!(["ok", ""])),
        ("stop", json!([])),
        ("stop", json!([1])),
        ("stop", json!("")),
        ("logprobs", json!("yes")),
        ("top_logprobs", json!(0)),
        ("top_logprobs", json!(21)),
        ("logit_bias", json!({"1":101})),
        ("logit_bias", json!({"abc":1})),
        ("ignore_eos", json!(3)),
        ("response_format", json!({"type":"yaml"})),
        ("response_format", json!({"type":"json_schema"})),
        (
            "response_format",
            json!({"type":"json_schema","json_schema":{"schema":{"type":"bad"}}}),
        ),
    ] {
        let mut req = chat(true);
        if value == 21 {
            req["logprobs"] = json!(true)
        }
        req[key] = value;
        assert_eq!(
            s.post(CHAT, req, 400).await["error"]["type"],
            "invalid_request_error",
            "{key}"
        );
    }
    assert_eq!(s.app.snapshot().active_requests, 0);
}

#[tokio::test]
async fn mock_stop_and_scores_agree_across_sse_and_batch() {
    let s = Server::start(MockBackend).await;
    s.load().await;
    for (stop, expected) in [
        (json!("e t"), "on"),
        (json!(["wo", "xx", "yy", "zz", "aa"]), "one t"),
        (json!("two!"), "one two"),
    ] {
        let mut req = chat(false);
        req["stop"] = stop;
        req["logprobs"] = json!(true);
        req["top_logprobs"] = json!(1);
        req["logit_bias"] = json!({"0":-20.5});
        req["response_format"] = json!({"type":"text"});
        let body = s.post(CHAT, req.clone(), 200).await;
        let choice = &body["choices"][0];
        assert_eq!(choice["message"]["content"], expected);
        assert_eq!(choice["finish_reason"], "stop");
        let tokens = choice["logprobs"]["content"].as_array().unwrap();
        assert_eq!(
            tokens
                .iter()
                .map(|v| v["token"].as_str().unwrap())
                .collect::<String>(),
            expected
        );
        req["stream"] = json!(true);
        let sse = read(send(s.address, "POST", CHAT, req).await, 200).await;
        let choices = sse
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|s| *s != "[DONE]")
            .map(|s| serde_json::from_str::<Value>(s).unwrap()["choices"][0].clone())
            .collect::<Vec<_>>();
        assert_eq!(
            choices
                .iter()
                .filter_map(|v| v["delta"]["content"].as_str())
                .collect::<String>(),
            expected
        );
        assert_eq!(
            choices
                .iter()
                .filter_map(|v| v["logprobs"]["content"].as_array())
                .flatten()
                .cloned()
                .collect::<Vec<_>>(),
            *tokens
        );
        assert_eq!(choices.last().unwrap()["finish_reason"], "stop");
    }
}

#[tokio::test]
async fn custom_sleep_limits_only_tighten_hardware_guards() {
    for (enabled, limit, status) in [(false, 28672, 400), (true, 20480, 503), (true, 28672, 200)] {
        let samples = Samples(Arc::new(Mutex::new(Ok(SAFE))));
        let app = ControlPlane::new(MockBackend, samples).with_sleep_policy(enabled, limit);
        app.load_model(serde_json::from_value(model()).unwrap())
            .await
            .unwrap();
        let listener = bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let addr = listener.local_addr().unwrap();
        let service = app.clone();
        let task = tokio::spawn(service.serve(listener));
        read(send(addr, "POST", SLEEP, Value::Null).await, status).await;
        let phase = match status {
            400 => EnginePhase::Ready,
            503 => EnginePhase::Faulted,
            _ => EnginePhase::Sleeping,
        };
        assert_eq!(app.snapshot().phase, phase);
        task.abort();
    }
}

#[tokio::test]
async fn matched_stop_wins_after_a_tool_call() {
    let s = Server::start(InklingOutput).await;
    s.load().await;
    let mut req = inkling_chat(false);
    req["stop"] = json!("OK");
    let body = s.post(CHAT, req.clone(), 200).await;
    assert!(body["choices"][0]["message"]["tool_calls"].is_array());
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    req["stream"] = json!(true);
    let sse = read(send(s.address, "POST", CHAT, req).await, 200).await;
    assert!(!sse.contains("OK"));
    assert!(sse.contains(r#""finish_reason":"stop""#));
}
