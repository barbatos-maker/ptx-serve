//! Bounded, thread-affine native inference. The queue serializes transitions
//! with the tail of a cancelled generation, including an in-flight CUDA call.
use ptx_ffi::inkling2::Result as NativeResult;
use ptx_http::{
    BackendOutput, BackendResult, ChatEvent, ChatRequest, ChatStream, StartError,
    StopSequenceMatcher, StreamDelta, TokenLogprob, TokenUsage,
};
use futures_util::future::BoxFuture;
use serde_json::{Value, json};
use std::{collections::VecDeque, io, thread};
use tokio::sync::{mpsc, oneshot};

pub(crate) type Events = mpsc::Sender<BackendResult<ChatEvent>>;
type Job<M> = Box<dyn FnOnce(&mut Option<M>) + Send>;

pub(crate) trait NativeModel: Sized + 'static {
    type Prepared;
    fn prepare(&mut self, req: &ChatRequest) -> BackendResult<Self::Prepared>;
    fn run(&mut self, req: &ChatRequest, p: Self::Prepared, events: &Events) -> NativeResult<()>;
}

pub(crate) struct Worker<M> {
    queue: mpsc::Sender<Job<M>>,
    name: &'static str,
}

impl<M: NativeModel> Worker<M> {
    pub fn new(name: &'static str) -> io::Result<Self> {
        let (queue, mut rx) = mpsc::channel::<Job<M>>(32);
        thread::Builder::new().name(name.into()).spawn(move || {
            let mut model = None;
            while let Some(job) = rx.blocking_recv() {
                job(&mut model);
            }
        })?;
        Ok(Self { queue, name })
    }

    pub fn transition(
        &self,
        op: impl FnOnce(&mut Option<M>) -> NativeResult<()> + Send + 'static,
    ) -> BoxFuture<'_, BackendResult<()>> {
        Box::pin(async move {
            let (tx, rx) = oneshot::channel();
            self.queue
                .send(Box::new(move |slot| {
                    let _ = tx.send(op(slot).map_err(|e| e.to_string()));
                }))
                .await
                .map_err(|_| format!("{} worker stopped", self.name))?;
            rx.await
                .map_err(|_| format!("{} worker stopped", self.name))?
        })
    }

    pub fn generate(&self, req: ChatRequest) -> BackendResult<BackendOutput> {
        let name = self.name;
        let (ready, start) = oneshot::channel();
        let (events, mut rx) = mpsc::channel(8);
        self.queue
            .try_send(Box::new(move |slot| {
                if events.is_closed() {
                    return;
                }
                let Some(model) = slot.as_mut() else {
                    let _ = ready.send(Err(StartError::Unavailable(format!(
                        "{name} worker stopped"
                    ))));
                    return;
                };
                let prepared = match model.prepare(&req) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = ready.send(Err(StartError::Invalid(e)));
                        return;
                    }
                };
                if ready.send(Ok(())).is_ok()
                    && !events.is_closed()
                    && let Err(e) = model.run(&req, prepared, &events)
                {
                    let _ = events.blocking_send(Err(e.to_string()));
                }
            }))
            .map_err(|e| match e {
                mpsc::error::TrySendError::Full(_) => format!("{name} request queue full"),
                _ => format!("{name} worker stopped"),
            })?;
        Ok(BackendOutput::Chat(Box::pin(async move {
            start
                .await
                .map_err(|_| StartError::Unavailable(format!("{name} worker stopped")))??;
            let stream: ChatStream = Box::pin(async_stream::stream! {
                while let Some(event) = rx.recv().await {
                    yield event;
                }
            });
            Ok(stream)
        })))
    }
}

// Preserve ordered parameter objects. Omit absent optional keys in tool
// signatures since the renderer serializes the declaration into the prompt.
pub(crate) fn template(req: &ChatRequest) -> Value {
    let messages = req
        .messages
        .iter()
        .map(|m| {
            let calls = m.tool_calls.as_ref().map(|calls| {
                calls
                    .iter()
                    .map(|call| {
                        json!({
                            "id": call.id, "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments
                            }
                        })
                    })
                    .collect::<Vec<_>>()
            });
            json!({
                "role": m.role, "name": m.name, "content": m.content,
                "reasoning_content": m.reasoning_content.as_ref().or(m.reasoning.as_ref()),
                "tool_calls": calls, "tool_call_id": m.tool_call_id
            })
        })
        .collect::<Vec<_>>();
    let tools = req.tools.as_ref().map(|ts| {
        ts.iter()
            .map(|t| {
                let mut f = json!({"name":t.function.name});
                if let Some(s) = &t.function.description {
                    f["description"] = json!(s);
                }
                if let Some(p) = &t.function.parameters {
                    f["parameters"] = p.clone();
                }
                json!({"type":t.kind.as_deref().unwrap_or("function"),"function":f})
            })
            .collect::<Vec<_>>()
    });
    json!({
        "messages": messages, "tools": tools, "tool_choice": req.tool_choice,
        "reasoning_effort": req.reasoning_effort, "include_reasoning": req.include_reasoning,
        "continue_final_message": req.continue_final_message
    })
}

/// Stop matching and logprobs apply to visible answer bytes only. Delay
/// scores until the parser, UTF-8 decoder and stop matcher release the
/// entire token. This also discards tokens straddling a matched stop.
pub(crate) struct Output<'a> {
    events: &'a Events,
    matcher: StopSequenceMatcher,
    pending: VecDeque<TokenLogprob>,
    released: usize,
    buffered: Option<StreamDelta>,
}

impl<'a> Output<'a> {
    pub fn new(req: &ChatRequest, events: &'a Events) -> Self {
        Self {
            events,
            matcher: req.stop_matcher(),
            pending: VecDeque::new(),
            released: 0,
            buffered: (!req.stream).then(StreamDelta::default),
        }
    }

    pub fn emit(&mut self, mut delta: StreamDelta, score: Option<TokenLogprob>, end: bool) -> bool {
        if let Some(score) = score {
            self.pending.push_back(score);
        }
        delta.content = self.matcher.push(&delta.content);
        if end {
            delta.content.push_str(&self.matcher.finish());
        }
        self.released += delta.content.len();
        let mut scores = vec![];
        while self
            .pending
            .front()
            .is_some_and(|s| s.chosen.bytes.len() <= self.released)
        {
            let item = self.pending.pop_front().unwrap();
            self.released -= item.chosen.bytes.len();
            scores.push(item);
        }
        if !scores.is_empty() {
            let _ = self.events.blocking_send(Ok(ChatEvent::Logprobs(scores)));
        }
        if let Some(buffered) = &mut self.buffered {
            buffered.content.push_str(&delta.content);
            buffered
                .reasoning_content
                .push_str(&delta.reasoning_content);
        } else if !delta.is_empty() {
            let _ = self.events.blocking_send(Ok(ChatEvent::Delta(delta)));
        }
        !self.matcher.matched() && !self.events.is_closed()
    }

    pub fn finish(self, complete: Option<StreamDelta>, eos: bool, usage: TokenUsage) {
        if let Some(mut buffered) = self.buffered {
            if let Some(mut parsed) = complete {
                if self.matcher.matched() {
                    parsed.content = buffered.content;
                }
                buffered = parsed;
            }
            let _ = self.events.blocking_send(Ok(ChatEvent::Delta(buffered)));
        }
        let finish = if self.matcher.matched() {
            ChatEvent::StopSequence(Some(usage))
        } else {
            ChatEvent::Finish {
                length: !eos,
                usage: Some(usage),
            }
        };
        let _ = self.events.blocking_send(Ok(finish));
    }
}
