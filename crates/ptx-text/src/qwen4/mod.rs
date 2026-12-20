//! Qwen4 native tiktoken ranks and segmented ChatML. Requests are ordered
//! OpenAI JSON objects so absent fields and explicit nulls stay distinct.
mod chat;
mod parser;
pub use chat::Qwen4ChatRenderer;
pub use parser::{Qwen4StreamParser, parse_assistant_response_ids};

use crate::{
    Result, StreamDecoder,
    tokenizer::{Bpe, invalid},
};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::Value;
use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
    sync::Arc,
};

pub const VOCAB_SIZE: u32 = 248320;
pub const END_OF_TEXT: u32 = 248044;
pub const IM_START: u32 = 248045;
pub const IM_END: u32 = 248046;
pub const TOOL_START: u32 = 248058;
pub const TOOL_END: u32 = 248059;
pub const THINK_START: u32 = 248068;
pub const THINK_END: u32 = 248069;
pub const DFLASH2_MASK: u32 = 248077;

const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+";

pub struct Qwen4Tokenizer(Bpe);

impl Qwen4Tokenizer {
    /// Load tiktoken.model and the adjacent tokenizer_config.json.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let model = if path.is_dir() {
            path.join("tiktoken.model")
        } else {
            path.to_owned()
        };
        let config: Value =
            serde_json::from_reader(File::open(model.with_file_name("tokenizer_config.json"))?)?;
        let mut pieces = Vec::with_capacity(VOCAB_SIZE as usize);
        for (i, line) in BufReader::new(File::open(model)?).lines().enumerate() {
            let line = line?;
            let bad = || invalid(format!("invalid Qwen4 rank {i}"));
            let (data, rank) = line.split_once(' ').ok_or_else(bad)?;
            if rank.parse::<usize>().ok() != Some(i) || i >= END_OF_TEXT as usize {
                return Err(bad());
            }
            pieces.push(Arc::<[u8]>::from(STANDARD.decode(data).map_err(|_| bad())?));
        }
        if pieces.len() != END_OF_TEXT as usize {
            return Err(invalid("Qwen4 base vocabulary size"));
        }
        for id in END_OF_TEXT..VOCAB_SIZE {
            let spelling = match config["added_tokens_decoder"][id.to_string()]["content"].as_str()
            {
                Some(s) => s.to_owned(),
                None if id >= DFLASH2_MASK => format!("<|reserved_token_{id}|>"),
                None => return Err(invalid(format!("missing special token {id}"))),
            };
            pieces.push(Arc::from(spelling.as_bytes()));
        }
        for (id, tag) in [
            (END_OF_TEXT, "<|endoftext|>"),
            (IM_START, "<|im_start|>"),
            (IM_END, "<|im_end|>"),
            (THINK_START, "<think>"),
            (THINK_END, "</think>"),
            (TOOL_START, "<tool_call>"),
            (TOOL_END, "</tool_call>"),
        ] {
            if pieces[id as usize].as_ref() != tag.as_bytes() {
                return Err(invalid(format!("expected {tag} at {id}")));
            }
        }
        Ok(Self(Bpe::new(
            PATTERN,
            pieces,
            END_OF_TEXT..VOCAB_SIZE,
            None,
            false,
        )?))
    }

    /// Like the checkpoint's encode(), recognize all 276 control spellings.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_segment(text, true)
    }

    pub fn encode_segment(&self, text: &str, allow_special: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        self.0.encode_into(text, allow_special, &mut ids);
        ids
    }
    pub fn token_bytes(&self, id: u32) -> Result<&[u8]> {
        self.0.token_bytes(id)
    }
    pub fn decoder(&self, skip_special_tokens: bool) -> StreamDecoder<'_> {
        self.0.decoder(skip_special_tokens)
    }
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.0.decode(ids, skip_special_tokens)
    }
}
