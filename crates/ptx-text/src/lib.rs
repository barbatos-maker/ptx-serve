//! Native byte BPE, chat framing and streamed output for Inkling-2-Mini,
//! [Qwen4](qwen4), [NemoChonk](nemochonk) and [Muse Glimmer](muse_glimmer).
//! See [ple] for Qwen4 Engram.
//!
//! ## Muse Glimmer
//!
//! Use [`MuseGlimmerChatRenderer`] with a [`MuseGlimmerTokenizer`] to
//! render an ordered JSON request. [`MuseGlimmerStreamParser::push_token`]
//! consumes generated IDs including ATEM controls. Call `finish` to drain.
//!
//! ## Qwen4 and NemoChonk
//!
//! Pass the same ordered OpenAI JSON request (a [`serde_json::Value`]) to
//! the renderer and parser. [`Qwen4ChatRenderer`] borrows a [`Qwen4Tokenizer`].
//! [`NemoChonkChatRenderer`] borrows a [`TekkenTokenizer`]. Both return prompt
//! IDs with model-specific framing already included. For each new completion
//! feed accepted IDs to [`Qwen4StreamParser::push_token`] or
//! [`Ministral3StreamParser::push_token`], then drain with `finish`. The
//! alternative `push` API accepts decoded UTF-8 including control spellings.
//! Each [`Delta`] appends text and indexed function fragments.
//!
//! ## Inkling-2-Mini
//!
//! Load one [`InklingTokenizer`] per checkpoint. An [`InklingChatRenderer`]
//! borrows it and renders a [`Chat`] directly to prompt IDs. For constrained
//! generation, [`Chat::json_constraint`] supplies the optional structural tag.
//!
//! For each generation, initialize [`InklingStreamParser::new`] with the
//! chat and prompt IDs. Decode with [`InklingTokenizer::decoder`] using
//! `skip_special_tokens = false`. Feed decoded text and the decoder's final
//! UTF-8 flush to [`InklingStreamParser::push`], then drain the parser with
//! [`InklingStreamParser::finish`]. For a buffered response use
//! [`InklingStreamParser::parse_complete`] on a fresh parser.
#![deny(unsafe_code)]

pub mod muse_glimmer;
pub mod nemochonk;
pub mod ple;
pub mod qwen4;
mod stream;

mod chat;
mod json;
mod parser;
mod tokenizer;
pub mod tokens;

pub use chat::{Chat, Function, FunctionCall, InklingChatRenderer, Message, Tool, ToolCall};
pub use muse_glimmer::{MuseGlimmerChatRenderer, MuseGlimmerStreamParser, MuseGlimmerTokenizer};
pub use nemochonk::{Ministral3StreamParser, NemoChonkChatRenderer, TekkenTokenizer};
pub use parser::{
    Delta, FunctionDelta, InklingStreamParser, ParserState, ToolCallDelta, count_reasoning_tokens,
    is_reasoning_end,
};
pub use ple::Ple;
pub use qwen4::{Qwen4ChatRenderer, Qwen4StreamParser, Qwen4Tokenizer};
pub use tokenizer::{InklingTokenizer, StreamDecoder};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("checkpoint I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid tokenizer: {0}")]
    Tokenizer(String),
    #[error("invalid token ID {0}")]
    TokenId(u32),
    #[error("invalid chat: {0}")]
    Chat(&'static str),
    #[error(transparent)]
    Weights(#[from] ptx_weights::WeightError),
    #[error("invalid PLE checkpoint: {0}")]
    Ple(String),
    #[error("invalid model output: {0}")]
    Output(&'static str),
}

pub type Result<T> = std::result::Result<T, Error>;
