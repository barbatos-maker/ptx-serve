//! Muse Glimmer ByteLevel BPE and ATEM. Render the ordered OpenAI request
//! once, then feed only newly generated tokens to a fresh stream parser.
//! Generation stops on either EOS ID. EOM separates channels within a turn.
mod chat;
mod chat15;
pub use chat15::render as render_text_15;
pub const MAX_LENGTH_15: usize = 1_048_576;
mod parser;
mod tokenizer;

pub use chat::MuseGlimmerChatRenderer;
pub use parser::{MuseGlimmerStreamParser, is_reasoning_end};
pub use tokenizer::MuseGlimmerTokenizer;

pub const TEXT_VOCAB_SIZE: u32 = 200_000;
pub const VOCAB_SIZE: u32 = 202_048;
pub const BOS: u32 = 200_000;
pub const END_OF_TEXT: u32 = 200_001;
pub const EOM: u32 = 200_007;
pub const EOT: u32 = 200_008;
pub const EOS: [u32; 2] = [END_OF_TEXT, EOT];
pub const PAD: u32 = 200_018;
pub const START: u32 = 200_022;
pub const MESSAGE: u32 = 200_023;
pub const MAX_LENGTH: usize = 131_072;
