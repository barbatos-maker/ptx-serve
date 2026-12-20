use super::*;
use axum::response::sse::{Event, KeepAlive, Sse};
use ptx_text::InklingStreamParser;
use futures_util::StreamExt;
use std::{
    convert::Infallible,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

// Field order matters on cancellation. Release backend resources before the
// final request guard notifies the draining lifecycle task.
struct Generation {
    events: ChatStream,
    guard: ptx_fsm::RequestGuard,
    app: ControlPlane,
    plain: bool,
    logprobs: Option<Vec<TokenLogprob>>,
    id: String,
    created: u64,
}
impl Generation {
    fn chunk(&mut self, delta: Value, finish: Option<&str>) -> Result<Event, Infallible> {
        let mut choice = json!({"index":0,"delta":delta,"finish_reason":finish});
        if let Some(scores) = &mut self.logprobs
            && !scores.is_empty()
        {
            choice["logprobs"] = json!({"content":std::mem::take(scores)});
        }
        Ok(Event::default().data(
            json!({
                "id":self.id,"object":"chat.completion.chunk","created":self.created,
                "model":self.guard.model_id,"choices":[choice]
            })
            .to_string(),
        ))
    }

    async fn next(&mut self) -> BackendResult<ChatEvent> {
        let event = self
            .events
            .next()
            .await
            .unwrap_or_else(|| Err("generation ended without a finish event".into()));
        match &event {
            Ok(ChatEvent::Finish { usage, .. } | ChatEvent::StopSequence(usage)) => {
                self.app.counters.record(usage.as_ref())
            }
            Err(message) if self.app.backend.native_family().is_some() => {
                // A failed native run can invalidate the engine's sequence
                // state. Stop admissions until a successful replacement.
                let _ = self.app.engine.fault(message);
            }
            _ => {}
        }
        event
    }

    fn streaming(mut self) -> Response {
        let events = async_stream::stream! {
            yield self.chunk(json!({"role":"assistant"}), None);
            let mut tools = false;
            loop {
                match self.next().await {
                    Ok(ChatEvent::Logprobs(scores)) => {
                        if let Some(logprobs) = &mut self.logprobs {
                            logprobs.extend(scores)
                        }
                    }
                    Ok(ChatEvent::Delta(delta)) => {
                        tools |= !delta.tool_calls.is_empty();
                        yield self.chunk(json!(delta), None);
                    }
                    Ok(ChatEvent::StopSequence(_)) => {
                        yield self.chunk(json!({}), Some("stop"));
                        break;
                    }
                    Ok(ChatEvent::Finish { length, .. }) => {
                        yield self.chunk(json!({}), Some(finish_reason(length, tools)));
                        break;
                    }
                    Err(message) => {
                        let error = json!({"error":{"message":message,"type":"engine_error"}});
                        yield Ok(Event::default().data(error.to_string()));
                        break;
                    }
                }
            }
            yield Ok(Event::default().data("[DONE]"));
        };
        Sse::new(events)
            .keep_alive(KeepAlive::default())
            .into_response()
    }

    async fn complete(mut self) -> ApiResult<Response> {
        let mut parsed = None;
        let (finish, usage) = loop {
            match self.next().await.map_err(ApiError::unavailable)? {
                ChatEvent::Logprobs(scores) => {
                    if let Some(logprobs) = &mut self.logprobs {
                        logprobs.extend(scores)
                    }
                }
                ChatEvent::Delta(delta) if parsed.is_none() => parsed = Some(delta),
                ChatEvent::Delta(_) => {
                    return Err(ApiError::unavailable("multiple buffered messages"));
                }
                ChatEvent::StopSequence(usage) => break ("stop", usage),
                ChatEvent::Finish { length, usage } => {
                    let tools = parsed
                        .as_ref()
                        .is_some_and(|delta| !delta.tool_calls.is_empty());
                    break (finish_reason(length, tools), usage);
                }
            }
        };
        let delta = parsed.unwrap_or_default();
        let message = assistant_message(delta, self.plain);
        let mut body = json!({
            "id":self.id,"object":"chat.completion","created":self.created,
            "model":self.guard.model_id,
            "choices":[{"index":0,"message":message,"finish_reason":finish}]
        });
        if let Some(logprobs) = self.logprobs {
            body["choices"][0]["logprobs"] = json!({"content":logprobs});
        }
        if let Some(TokenUsage {
            prompt_tokens,
            completion_tokens,
        }) = usage
        {
            body["usage"] = json!({
                "prompt_tokens":prompt_tokens, "completion_tokens":completion_tokens,
                "total_tokens":prompt_tokens + completion_tokens,
            });
        }
        Ok(Json(body).into_response())
    }
}

fn finish_reason(length: bool, tools: bool) -> &'static str {
    if length {
        "length"
    } else if tools {
        "tool_calls"
    } else {
        "stop"
    }
}

// Preserve the raw-text backend interface for the CPU mock and text producers.
// Model workers that already emitted parsed deltas bypass this adapter entirely.
fn text_events(
    mut tokens: TokenStream,
    mut parser: Option<InklingStreamParser>,
    stream: bool,
    mut matcher: StopSequenceMatcher,
    echo_scores: Option<usize>,
) -> ChatStream {
    Box::pin(async_stream::try_stream! {
        let mut content = String::new();
        loop {
            // Stop polling the generator as soon as a complete match arrives.
            let (text, done) = match tokens.next().await {
                Some(token) => {
                    let text = matcher.push(&token?);
                    (text, matcher.matched())
                }
                None => (matcher.finish(), true),
            };
            if !text.is_empty() {
                if let Some(n) = echo_scores {
                    let chosen = TopLogprob {
                        bytes: text.as_bytes().to_vec(),
                        token: text.clone(),
                        logprob: 0.,
                    };
                    let top_logprobs = if n > 0 { vec![chosen.clone()] } else { vec![] };
                    yield ChatEvent::Logprobs(vec![TokenLogprob { chosen, top_logprobs }]);
                }
                if stream {
                    let delta = match &mut parser {
                        Some(p) => p.push(&text),
                        None => StreamDelta { content: text, ..Default::default() },
                    };
                    if !delta.is_empty() {
                        yield ChatEvent::Delta(delta);
                    }
                } else {
                    content.push_str(&text)
                }
            }
            if done { break }
        }
        if !stream {
            let delta = match parser {
                Some(parser) => parser.parse_complete(&content),
                None => StreamDelta { content, ..Default::default() },
            };
            yield ChatEvent::Delta(delta);
        } else if let Some(mut parser) = parser {
            let tail = parser.finish();
            if !tail.is_empty() {
                yield ChatEvent::Delta(tail);
            }
        }
        if matcher.matched() {
            yield ChatEvent::StopSequence(None);
        } else {
            yield ChatEvent::Finish { length: false, usage: None };
        }
    })
}

fn assistant_message(delta: StreamDelta, plain: bool) -> Value {
    let mut message = json!({"role":"assistant","content":null});
    if plain || !delta.content.is_empty() {
        message["content"] = delta.content.into();
    }
    if !delta.reasoning_content.is_empty() {
        message["reasoning_content"] = delta.reasoning_content.into();
    }
    if delta.tool_calls.is_empty() {
        return message;
    }
    // Only streaming deltas have an index. A complete call always includes
    // the function name and a JSON string in arguments.
    message["tool_calls"] = Value::Array(
        delta
            .tool_calls
            .into_iter()
            .map(|call| {
                json!({
                    "type":"function", "id":call.id,
                    "function":{"name":call.function.name, "arguments":call.function.arguments}
                })
            })
            .collect(),
    );
    message
}

pub(super) async fn chat_handler(
    state: State<ControlPlane>,
    payload: Result<Json<ChatRequest>, axum::extract::rejection::JsonRejection>,
) -> ApiResult<Response> {
    completions(
        state,
        payload.map_err(|e| ApiError::invalid(e.body_text()))?,
    )
    .await
}

async fn completions(
    State(app): State<ControlPlane>,
    Json(req): Json<ChatRequest>,
) -> ApiResult<Response> {
    req.validate_sampling().map_err(ApiError::invalid)?;
    if req.messages.is_empty()
        || req.messages.iter().any(|m| m.role.trim().is_empty())
        || req.max_tokens == Some(0)
    {
        return Err(ApiError::invalid("invalid messages or max_tokens"));
    }
    let guard = app.engine.admit()?;
    if guard.model_id != req.model {
        return Err(ApiError(
            StatusCode::NOT_FOUND,
            "requested model is not loaded".into(),
        ));
    }
    let mut parser = None;
    if app.backend.native_family().is_none()
        && app
            .snapshot()
            .loaded_model
            .is_some_and(|m| m.family == ModelFamily::Inkling2)
    {
        req.validate()
            .map_err(|err| ApiError::invalid(err.to_string()))?;
        if !app.backend.plain_text_output() {
            // Normal rendering ends between blocks. The sole open prompt
            // form is an assistant text continuation, including an empty one.
            parser = Some(InklingStreamParser::new(&req, &[]));
        }
    }
    let stream = req.stream;
    let stops = req.stop.clone();
    let matcher = || {
        stops
            .as_ref()
            .map_or_else(StopSequenceMatcher::default, |s| {
                StopSequenceMatcher::new(s.as_slice())
            })
    };
    let logprobs = (req.logprobs == Some(true)).then(Vec::new);
    let top = req.top_logprobs.unwrap_or_default();
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let (events, plain) = match app.backend.generate(req).map_err(ApiError::unavailable)? {
        BackendOutput::Text(tokens) => {
            let plain = parser.is_none();
            if logprobs.is_some() {
                return Err(ApiError::invalid("text backend provides no logprobs"));
            }
            (text_events(tokens, parser, stream, matcher(), None), plain)
        }
        BackendOutput::DeterministicText(tokens) => (
            text_events(
                tokens,
                None,
                stream,
                matcher(),
                logprobs.as_ref().map(|_| top),
            ),
            true,
        ),
        BackendOutput::Chat(start) => {
            let events = start.await.map_err(|err| match err {
                StartError::Invalid(message) => ApiError::invalid(message),
                StartError::Unavailable(message) => app.fault(message),
            })?;
            (events, false)
        }
    };
    let generation = Generation {
        events,
        logprobs,
        app,
        plain,
        guard,
        created,
        id: format!(
            "chatcmpl-{created}-{}",
            NEXT_ID.fetch_add(1, Ordering::Relaxed)
        ),
    };
    if stream {
        Ok(generation.streaming())
    } else {
        generation.complete().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn dropping_an_unfinished_sse_body_releases_the_drain() {
        let app = ControlPlane::new(MockBackend, Ct211Telemetry);
        app.engine.begin_load("test").unwrap();
        app.engine
            .finish_load(LoadedModelInfo {
                id: "mock".into(),
                family: ModelFamily::Qwen4,
                path: "/model".into(),
                quant: "NVFP4".into(),
                revision_sha256: "a".repeat(64),
            })
            .unwrap();
        let request = ChatRequest {
            model: "mock".into(),
            chat: Chat {
                messages: vec![Message {
                    role: "user".into(),
                    content: "one two".into(),
                    ..Message::default()
                }],
                ..Chat::default()
            },
            stream: true,
            max_tokens: None,
            temperature: None,
            ..ChatRequest::default()
        };
        let Ok(response) = completions(State(app.clone()), Json(request)).await else {
            panic!("chat rejected")
        };
        let mut body = response.into_body().into_data_stream();
        assert!(body.next().await.unwrap().is_ok());
        app.engine.begin_drain("cancel").unwrap();
        assert_eq!(app.snapshot().active_requests, 1);
        drop(body);
        assert_eq!(app.snapshot().active_requests, 0);
        app.engine.wait_drained().await;
    }
}
