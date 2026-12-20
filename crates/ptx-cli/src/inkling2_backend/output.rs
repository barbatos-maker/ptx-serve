//! Stop matching operates on visible assistant content, after framing.
//! Score records follow released bytes, including UTF-8 split across IDs.
use super::*;
use ptx_http::{Sample, StopSequenceMatcher, StreamDelta, TokenLogprob};
use ptx_text::{ParserState, tokens::TEXT_VOCAB_SIZE};
use std::collections::VecDeque;

pub(super) struct Output<'a> {
    parser: InklingStreamParser,
    batch: Option<InklingStreamParser>,
    events: &'a mpsc::Sender<BackendResult<ChatEvent>>,
    raw: String,
    visible: String,
    matcher: StopSequenceMatcher,
    score: bool,
    scores: VecDeque<TokenLogprob>,
    released: usize,
}
impl<'a> Output<'a> {
    pub fn new(
        req: &ChatRequest,
        ids: &[u32],
        events: &'a mpsc::Sender<BackendResult<ChatEvent>>,
    ) -> Self {
        Self {
            parser: InklingStreamParser::new(req, ids),
            batch: (!req.stream).then(|| InklingStreamParser::new(req, ids)),
            events,
            raw: String::new(),
            visible: String::new(),
            matcher: req.stop_matcher(),
            score: req.logprobs == Some(true),
            scores: VecDeque::new(),
            released: 0,
        }
    }
    pub fn stopped(&self) -> bool {
        self.matcher.matched()
    }
    pub fn closed(&self) -> bool {
        self.events.is_closed()
    }
    pub fn record(&mut self, sample: &Sample, tokenizer: &InklingTokenizer) -> BackendResult<()> {
        if self.score
            && sample.token < TEXT_VOCAB_SIZE
            && self.parser.state() == ParserState::Content
        {
            self.scores.push_back(
                sample.describe(|id| tokenizer.token_bytes(id).map_err(|e| e.to_string()))?,
            );
        }
        Ok(())
    }
    pub fn push(&mut self, text: &str) {
        if self.batch.is_some() {
            self.raw.push_str(text)
        }
        let delta = self.parser.push(text);
        self.emit(delta, false)
    }

    fn emit(&mut self, mut delta: StreamDelta, eof: bool) {
        delta.content = self.matcher.push(&delta.content);
        if eof {
            delta.content.push_str(&self.matcher.finish())
        }
        if self.score && !delta.content.is_empty() {
            self.released += delta.content.len();
            let mut ready = Vec::new();
            while self
                .scores
                .front()
                .is_some_and(|s| s.chosen.bytes.len() <= self.released)
            {
                let record = self.scores.pop_front().unwrap();
                self.released -= record.chosen.bytes.len();
                ready.push(record);
            }
            // A token which straddles the stop is never serialized whole.
            if !ready.is_empty() {
                let _ = self.events.blocking_send(Ok(ChatEvent::Logprobs(ready)));
            }
        }
        if self.batch.is_some() {
            self.visible.push_str(&delta.content)
        } else if !delta.is_empty() {
            let _ = self.events.blocking_send(Ok(ChatEvent::Delta(delta)));
        }
    }

    pub fn finish(mut self, eos: bool, usage: TokenUsage) {
        let tail = self.parser.finish();
        self.emit(tail, true);
        let matched = self.stopped();
        if let Some(batch) = self.batch {
            // Batch parser retains complete tool argument coercion.
            let mut delta = batch.parse_complete(&self.raw);
            if matched {
                delta.content = self.visible
            }
            if !delta.is_empty() {
                let _ = self.events.blocking_send(Ok(ChatEvent::Delta(delta)));
            }
        }
        let finish = if matched {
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
