//! NemoChonk Tekken-num3, v15 prompts and Ministral 3 generation.
//! Render a request to IDs with a single BOS. For raw text `encode`
//! recognizes special tokens without inserting BOS.
mod chat;
mod parser;
pub use chat::NemoChonkChatRenderer;
pub use parser::Ministral3StreamParser;

use crate::{
    Result, StreamDecoder,
    tokenizer::{Bpe, byte_map, invalid},
};
use ptx_weights::{Checkpoint, Metadata};
use std::{collections::HashMap, path::Path, sync::Arc};

pub const BOS: u32 = 1;
pub const EOS: u32 = 2;
pub const TOOL_CALLS: u32 = 9;
pub const ARGS: u32 = 32;
pub const THINK_START: u32 = 34;
pub const THINK_END: u32 = 35;
pub const SPECIAL_COUNT: u32 = 1000;
pub const VOCAB_SIZE: u32 = 262144;

// Each lookahead (?=[\p{L}\p{M}]) intersects the following negated
// ASCII class. Non-ASCII letters satisfy both sides, as in llama.cpp.
const PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{L}\p{M}&&[^a-z]]*[\p{L}\p{M}&&[^A-Z]]+",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}&&[^a-z]]+[\p{L}\p{M}&&[^A-Z]]*",
    r"|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+"
);

fn array<'a>(ckpt: &'a Checkpoint, key: &str, ty: u32, n: usize) -> Result<&'a [u8]> {
    if let Some(Metadata::Array {
        element_type,
        count,
        ..
    }) = ckpt.metadata().get(key)
        && *element_type == ty
        && *count == n
        && let Some(bytes) = ckpt.metadata_array_bytes(key)
    {
        return Ok(bytes);
    }
    Err(invalid(format!("invalid GGUF array {key}")))
}

// ptx-weights has already checked every string's length and UTF-8.
fn strings(bytes: &[u8]) -> impl Iterator<Item = &str> {
    let mut rest = bytes;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let n = u64::from_le_bytes(rest[..8].try_into().unwrap()) as usize;
        let (s, tail) = rest[8..].split_at(n);
        rest = tail;
        Some(str::from_utf8(s).expect("validated GGUF string"))
    })
}

pub struct TekkenTokenizer(Bpe);

impl TekkenTokenizer {
    /// Read only GGUF headers. No tensor mapping survives construction.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_checkpoint(&Checkpoint::open(path)?)
    }

    pub fn from_checkpoint(ckpt: &Checkpoint) -> Result<Self> {
        for (key, expected) in [
            ("tokenizer.ggml.model", "gpt2"),
            ("tokenizer.ggml.pre", "tekken-num3"),
        ] {
            if !matches!(ckpt.metadata().get(key), Some(Metadata::Text(t)) if t == expected) {
                return Err(invalid(format!("expected {key}={expected}")));
            }
        }
        for (key, expected) in [
            (
                "tokenizer.ggml.bos_token_id",
                Metadata::Unsigned(BOS.into()),
            ),
            (
                "tokenizer.ggml.eos_token_id",
                Metadata::Unsigned(EOS.into()),
            ),
            ("tokenizer.ggml.add_bos_token", Metadata::Bool(true)),
            ("tokenizer.ggml.add_eos_token", Metadata::Bool(false)),
        ] {
            if ckpt.metadata().get(key) != Some(&expected) {
                return Err(invalid(format!("unexpected {key}")));
            }
        }
        let n = VOCAB_SIZE as usize;
        let types = array(ckpt, "tokenizer.ggml.token_type", 5, n)?;
        let mut symbols = HashMap::with_capacity(n);
        let mut pieces: Vec<Arc<[u8]>> = Vec::with_capacity(n);
        let table = byte_map();
        for (i, s) in strings(array(ckpt, "tokenizer.ggml.tokens", 8, n)?).enumerate() {
            let special = i < SPECIAL_COUNT as usize;
            let expected = if special { 3 } else { 1 };
            if u32::from_le_bytes(types[4 * i..4 * i + 4].try_into().unwrap()) != expected {
                return Err(invalid(format!("wrong GGUF token type at {i}")));
            }
            if special {
                pieces.push(Arc::from(s.as_bytes()));
            } else {
                symbols.insert(s, i as u32);
                pieces.push(
                    s.chars()
                        .map(|c| {
                            table
                                .get(c as usize)
                                .copied()
                                .flatten()
                                .ok_or_else(|| invalid("non-GPT2 byte symbol"))
                        })
                        .collect::<Result<_>>()?,
                );
            }
        }
        for (id, tag) in [
            (BOS, "<s>"),
            (EOS, "</s>"),
            (TOOL_CALLS, "[TOOL_CALLS]"),
            (ARGS, "[ARGS]"),
            (THINK_START, "[THINK]"),
            (THINK_END, "[/THINK]"),
        ] {
            if pieces[id as usize].as_ref() != tag.as_bytes() {
                return Err(invalid(format!("expected {tag} at {id}")));
            }
        }
        let lookup = |s: &str| {
            symbols
                .get(s)
                .copied()
                .ok_or_else(|| invalid(format!("missing Tekken symbol {s:?}")))
        };
        let mut merges = HashMap::with_capacity(532391);
        let mut joined = String::new();
        for (rank, m) in strings(array(ckpt, "tokenizer.ggml.merges", 8, 532391)?).enumerate() {
            let (l, r) = m
                .split_once(' ')
                .ok_or_else(|| invalid("bad Tekken merge"))?;
            joined.clear();
            joined.push_str(l);
            joined.push_str(r);
            let pair = (lookup(l)?, lookup(r)?);
            if merges.insert(pair, (rank, lookup(&joined)?)).is_some() {
                return Err(invalid("duplicate Tekken merge"));
            }
        }
        drop(symbols);
        Ok(Self(Bpe::new(
            PATTERN,
            pieces,
            0..SPECIAL_COUNT,
            Some(merges),
            true,
        )?))
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.tokenize(text, false, true)
    }
    pub fn tokenize(&self, text: &str, add_bos: bool, parse_special: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        if add_bos {
            ids.push(BOS);
        }
        self.0.encode_into(text, parse_special, &mut ids);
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
