use crate::{StopSequences, TokenLogprob};
use ptx_fsm::{LoadedModelInfo, ModelFamily};
pub use ptx_text::{
    Chat, Delta as StreamDelta, Function, FunctionCall, Message, Tool, ToolCall,
};
use futures_util::{
    future::BoxFuture,
    stream::{self, BoxStream},
};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    /// Messages, tools and response_format (including JSON schemas) are top-level fields.
    #[serde(flatten)]
    pub chat: Chat,
    /// Native template options, including Muse's pinned date and ATEM recipients.
    #[serde(default)]
    pub chat_template_kwargs: serde_json::Value,
    pub reasoning_strength: Option<String>,
    pub deferred_render_mode: Option<String>,
    #[serde(default)]
    pub stream: bool,
    #[serde(alias = "max_completion_tokens")]
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub seed: Option<u64>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub stop: Option<StopSequences>,
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<usize>,
    pub logit_bias: Option<BTreeMap<u32, f32>>,
    #[serde(default)]
    pub ignore_eos: bool,
}

// Keep request.messages and the other chat fields accessible to backends.
// An Inkling backend can pass &request directly to InklingChatRenderer.
impl std::ops::Deref for ChatRequest {
    type Target = Chat;
    fn deref(&self) -> &Self::Target {
        &self.chat
    }
}

pub type BackendResult<T> = Result<T, String>;
pub type TokenStream = BoxStream<'static, BackendResult<String>>;

/// The worker emits incremental deltas for SSE and one complete, schema-coerced
/// message for buffered requests. An explicit end distinguishes truncation
/// from EOS and from an unexpectedly closed worker channel.
pub enum ChatEvent {
    Delta(StreamDelta),
    /// Scores for the next visible content delta or buffered message.
    Logprobs(Vec<TokenLogprob>),
    /// An explicit user stop wins even if earlier deltas included tool calls.
    StopSequence(Option<TokenUsage>),
    Finish {
        length: bool,
        usage: Option<TokenUsage>,
    },
}

pub struct TokenUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}
pub type ChatStream = BoxStream<'static, BackendResult<ChatEvent>>;

pub enum BackendOutput {
    Text(TokenStream),
    /// An echo has exactly one possible outcome per chunk.
    DeterministicText(TokenStream),
    /// Await prompt rendering and context validation before committing HTTP
    /// headers. Dropping this future or its stream cancels the request.
    Chat(BoxFuture<'static, Result<ChatStream, StartError>>),
}

pub enum StartError {
    Invalid(String),
    Unavailable(String),
}

/// Lifecycle calls are serialized. generate must return without blocking.
/// A stream owns the request's backend resources and cancels on drop.
pub trait InferenceBackend: Send + Sync + 'static {
    /// Native chat backends own rendering, validation and parsing for this
    /// family. Text backends use the control plane's framing adapter.
    fn native_family(&self) -> Option<ModelFamily> {
        None
    }
    fn load(&self, model: LoadedModelInfo) -> BoxFuture<'_, BackendResult<()>>;
    fn sleep(&self) -> BoxFuture<'_, BackendResult<()>>;
    fn wake_up(&self) -> BoxFuture<'_, BackendResult<()>>;
    fn generate(&self, request: ChatRequest) -> BackendResult<BackendOutput>;
    /// Raw Inkling streams must retain special token spellings. A plain
    /// text backend can opt out of parsing model-specific framing.
    fn plain_text_output(&self) -> bool {
        false
    }
}

/// Deterministic CPU-only echo. It does not open model paths or allocate VRAM.
#[derive(Default)]
pub struct MockBackend;
impl InferenceBackend for MockBackend {
    fn plain_text_output(&self) -> bool {
        true
    }
    fn load(&self, _model: LoadedModelInfo) -> BoxFuture<'_, BackendResult<()>> {
        Box::pin(async { Ok(()) })
    }
    fn sleep(&self) -> BoxFuture<'_, BackendResult<()>> {
        Box::pin(async { Ok(()) })
    }
    fn wake_up(&self) -> BoxFuture<'_, BackendResult<()>> {
        Box::pin(async { Ok(()) })
    }
    fn generate(&self, request: ChatRequest) -> BackendResult<BackendOutput> {
        let last = request.messages.last().ok_or("empty messages")?;
        let tokens = last
            .visible_text()
            .map_err(|err| err.to_string())?
            .split_inclusive(char::is_whitespace)
            .take(request.max_tokens.unwrap_or(usize::MAX))
            .map(|word| Ok(word.to_owned()))
            .collect::<Vec<_>>();
        Ok(BackendOutput::DeterministicText(Box::pin(stream::iter(
            tokens,
        ))))
    }
}
