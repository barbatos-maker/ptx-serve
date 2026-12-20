//! Decode JSON inside the Inkling text block. Build the vocabulary trie
//! lazily, once per loaded tokenizer. Each request gets its own grammar.
use super::*;
use ptx_text::tokens::{
    END_MESSAGE, MSG_MODEL, TEXT_START, TEXT_VOCAB_SIZE, VOCAB_SIZE, spelling,
};
use llguidance::{
    Matcher, ParserFactory,
    api::TopLevelGrammar,
    toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie},
};

pub(crate) struct JsonConstraint {
    text_limit: u32,
    end: u32,
    matcher: Matcher,
    framing: Option<u32>,
}

impl JsonConstraint {
    pub fn new(
        request: &ChatRequest,
        tokenizer: &InklingTokenizer,
        factory: &mut Option<ParserFactory>,
    ) -> BackendResult<Option<Self>> {
        Self::with_tokens(
            request,
            factory,
            (VOCAB_SIZE, TEXT_VOCAB_SIZE, END_MESSAGE),
            request.continuation_prefix().is_none().then_some(MSG_MODEL),
            |id| {
                if let Some(tag) = spelling(id) {
                    Ok([&[TokTrie::SPECIAL_TOKEN_MARKER], tag.as_bytes()].concat())
                } else {
                    tokenizer
                        .token_bytes(id)
                        .map(|b| b.to_vec())
                        .map_err(|e| e.to_string())
                }
            },
        )
    }
    pub(crate) fn with_tokens(
        request: &ChatRequest,
        factory: &mut Option<ParserFactory>,
        (vocab, text_limit, end): (u32, u32, u32),
        framing: Option<u32>,
        bytes: impl Fn(u32) -> BackendResult<Vec<u8>>,
    ) -> BackendResult<Option<Self>> {
        if request
            .json_constraint()
            .map_err(|e| e.to_string())?
            .is_none()
        {
            return Ok(None);
        }
        if factory.is_none() {
            let words = (0..vocab).map(bytes).collect::<BackendResult<Vec<_>>>()?;
            let info = TokRxInfo::new(vocab, end);
            let env: TokEnv = Arc::new(ApproximateTokEnv::new(TokTrie::from(&info, &words)));
            *factory =
                Some(ParserFactory::new(&env, Default::default(), &[]).map_err(|e| e.to_string())?);
        }
        let format = &request.response_format;
        let schema = if format["type"] == "json_object" {
            serde_json::json!({"type":"object"})
        } else {
            format["json_schema"]["schema"].clone()
        };
        let grammar = TopLevelGrammar::from_json_schema(schema);
        let matcher = Matcher::new(factory.as_mut().unwrap().quiet().create_parser(grammar));
        if let Some(e) = matcher.get_error() {
            return Err(format!("invalid JSON constraint: {e}"));
        }
        Ok(Some(Self {
            matcher,
            framing,
            text_limit,
            end,
        }))
    }

    pub fn mask(&mut self, logits: &mut [f32]) -> BackendResult<()> {
        if let Some(id) = self.framing {
            logits.fill(f32::NEG_INFINITY);
            logits[id as usize] = 0.;
        } else {
            let mask = self
                .matcher
                .compute_mask_or_eos()
                .map_err(|e| e.to_string())?;
            for (i, x) in logits.iter_mut().enumerate() {
                let id = i as u32;
                if (id >= self.text_limit && id != self.end) || !mask.is_allowed(id) {
                    *x = f32::NEG_INFINITY
                }
            }
        }
        Ok(())
    }

    pub fn accept(&mut self, id: u32) -> BackendResult<bool> {
        if self.framing.is_some() {
            self.framing = (id == MSG_MODEL).then_some(TEXT_START);
            return Ok(false);
        }
        if id == self.end {
            return Ok(true);
        }
        self.matcher.consume_token(id).map_err(|e| e.to_string())?;
        Ok(self.matcher.is_stopped())
    }
}
