use super::{BOS, END_OF_TEXT, EOM, EOT, MESSAGE, PAD, START, TEXT_VOCAB_SIZE, VOCAB_SIZE};
use crate::{Result, StreamDecoder, tokenizer::Bpe};
use std::path::Path;

fn special(id: u32) -> (u32, String) {
    let text = match id {
        BOS => "<|begin_of_text|>",
        END_OF_TEXT => "<|end_of_text|>",
        EOM => "<|eom|>",
        EOT => "<|eot|>",
        PAD => "<|finetune_right_pad|>",
        START => "<|start|>",
        MESSAGE => "<|message|>",
        200080 => "<|image_start|>",
        200081 => "<|image_end|>",
        200082 => "<|vid_start|>",
        200083 => "<|vid_end|>",
        200087 => "<|vid_frame_separator|>",
        200090 => "<|image|>",
        200091 => "<|video|>",
        200092 => "<|patch|>",
        _ => {
            return (
                id,
                format!("<|reserved_special_token_{}|>", id - TEXT_VOCAB_SIZE),
            );
        }
    };
    (id, text.to_owned())
}

pub struct MuseGlimmerTokenizer(Bpe, bool);

impl MuseGlimmerTokenizer {
    /// Accept either the checkpoint directory or its tokenizer.json.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let dir = if p.is_file() {
            p.parent().unwrap_or(p)
        } else {
            p
        };
        let qat = dir.join("qat_quantization_spec.json").is_file();
        Bpe::load_byte_level(
            path.as_ref(),
            TEXT_VOCAB_SIZE,
            439_802,
            (TEXT_VOCAB_SIZE..VOCAB_SIZE).map(special),
        )
        .map(|bpe| Self(bpe, qat))
    }

    pub fn is_v15(&self) -> bool {
        self.1
    }

    /// Match HF encode's default single-sequence BOS post-processor.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with_special_tokens(text, true)
    }

    /// Added-token spellings are recognized even with post-processing off.
    /// Use false for rendered prompts, which already contain the BOS.
    pub fn encode_with_special_tokens(&self, text: &str, add_special_tokens: bool) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 1);
        if add_special_tokens {
            ids.push(BOS);
        }
        self.0.encode_into(text, true, &mut ids);
        ids
    }

    /// Each sequence in a pair gets its own BOS when post-processing is on.
    pub fn encode_pair(&self, a: &str, b: &str, add_special_tokens: bool) -> Vec<u32> {
        let mut ids = self.encode_with_special_tokens(a, add_special_tokens);
        if add_special_tokens {
            ids.push(BOS);
        }
        self.0.encode_into(b, true, &mut ids);
        ids
    }

    pub fn token_bytes(&self, id: u32) -> Result<&[u8]> {
        self.0.token_bytes(id)
    }

    pub fn decoder(&self, skip_special_tokens: bool) -> StreamDecoder<'_> {
        self.0.decoder(skip_special_tokens).whole_tokens()
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.0.decode(ids, skip_special_tokens)
    }
}
