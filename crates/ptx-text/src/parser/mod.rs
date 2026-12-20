//! Unified Inkling text lexer and output state machine. Input includes the
//! decoded control spellings (use StreamDecoder with skip_special_tokens=false).
mod arguments;
pub(crate) mod schema;

use crate::{Chat, Tool, json::whitespace, tokens::*};
use arguments::Arguments;
use serde::Serialize;
use std::mem;
use uuid::Uuid;

const MARKERS: [u32; 8] = [
    MSG_MODEL,
    TEXT_START,
    THINK_START,
    TOOL_START,
    TOOL_TEXT,
    TOOL_ERROR,
    EOS,
    END_MESSAGE,
];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ParserState {
    #[default]
    Header,
    Content,
    Reasoning,
    ToolArgs,
}

impl ParserState {
    pub fn from_prompt(ids: &[u32]) -> Self {
        match ids.iter().rev().copied().find(|id| MARKERS.contains(id)) {
            Some(THINK_START) => Self::Reasoning,
            Some(TEXT_START) => Self::Content,
            _ => Self::Header,
        }
    }
}

pub fn count_reasoning_tokens(ids: &[u32]) -> usize {
    let mut inside = false;
    let mut count = 0;
    for &id in ids {
        match id {
            THINK_START => inside = true,
            END_MESSAGE | EOS => inside = false,
            _ if inside => count += 1,
            _ => {}
        }
    }
    count
}

pub fn is_reasoning_end(ids: &[u32]) -> bool {
    let mut block = None;
    for &id in ids.iter().rev() {
        match id {
            MSG_MODEL | MSG_USER | MSG_SYSTEM | MSG_TOOL => {
                return id == MSG_MODEL && block == Some(TEXT_START);
            }
            TEXT_START | THINK_START | EOS if block.is_none() => block = Some(id),
            _ => {}
        }
    }
    block == Some(TEXT_START)
}

#[derive(Debug, Default, Serialize)]
pub struct Delta {
    #[serde(skip_serializing_if = "String::is_empty")]
    pub content: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub reasoning_content: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallDelta>,
}

impl Delta {
    pub fn is_empty(&self) -> bool {
        self.content.is_empty() && self.reasoning_content.is_empty() && self.tool_calls.is_empty()
    }
}

#[derive(Debug, Serialize)]
pub struct ToolCallDelta {
    pub index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<&'static str>,
    pub function: FunctionDelta,
}

#[derive(Debug, Default, Serialize)]
pub struct FunctionDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub arguments: String,
}

#[derive(Default)]
struct Batch {
    delta: Delta,
    tool_event: bool,
    complete: bool,
}

/// One instance per generation. Call push for each decoded chunk, then finish
/// once, including when the sampler stopped without an explicit end marker.
#[derive(Default)]
pub struct InklingStreamParser {
    state: ParserState,
    pending: String,
    header: String,
    reasoning_ended: bool,
    hide_reasoning: bool,
    reasoning_space: String,
    deferred_content: String,
    visible_nonspace: bool,
    tools: Vec<Tool>,
    suppress_tools: bool,
    tool_count: usize,
    history_count: usize,
    calls_emitted: usize,
    arguments: Arguments,
}

impl InklingStreamParser {
    pub fn new(chat: &Chat, prompt_ids: &[u32]) -> Self {
        let state = if prompt_ids.is_empty() && chat.continuation_prefix().is_some() {
            ParserState::Content
        } else {
            ParserState::from_prompt(prompt_ids)
        };
        Self {
            state,
            hide_reasoning: chat.include_reasoning == Some(false),
            suppress_tools: chat.tool_choice == "none"
                && chat.tools.as_ref().is_some_and(|t| !t.is_empty()),
            tools: chat.tools.clone().unwrap_or_default(),
            history_count: chat
                .messages
                .iter()
                .filter(|m| m.role == "assistant")
                .filter_map(|m| m.tool_calls.as_ref())
                .map(Vec::len)
                .sum(),
            ..Self::default()
        }
    }

    pub fn state(&self) -> ParserState {
        self.state
    }
    pub fn reasoning_ended(&self) -> bool {
        self.reasoning_ended
    }
    pub fn has_tool_calls(&self) -> bool {
        self.calls_emitted > 0
    }
    pub fn history_tool_call_count(&self) -> usize {
        self.history_count + self.calls_emitted
    }

    pub fn push(&mut self, chunk: &str) -> Delta {
        self.process(chunk, false, false)
    }

    pub fn finish(&mut self) -> Delta {
        self.process("", true, false)
    }

    /// Batch extraction never commits partial arguments. This permits full
    /// schema coercion even if the corrected JSON would change an early prefix.
    pub fn parse_complete(mut self, text: &str) -> Delta {
        self.process(text, true, true)
    }

    fn process(&mut self, chunk: &str, eof: bool, complete: bool) -> Delta {
        let mut batch = Batch {
            complete,
            ..Batch::default()
        };
        let carried = self.deferred_content.len();
        if self.pending.is_empty() {
            self.lex(chunk, eof, &mut batch);
        } else {
            let mut joined = mem::take(&mut self.pending);
            joined.push_str(chunk);
            self.lex(&joined, eof, &mut batch);
        }
        if eof {
            self.end_block(true, &mut batch);
        }
        self.drain(batch, carried, eof)
    }

    fn lex(&mut self, mut text: &str, eof: bool, batch: &mut Batch) {
        while let Some(pos) = text.find('<') {
            self.plain(&text[..pos], batch);
            text = &text[pos..];
            let mut matched = false;
            for id in MARKERS {
                let literal = spelling(id).unwrap();
                if let Some(tail) = text.strip_prefix(literal) {
                    self.terminal(id, batch);
                    text = tail;
                    matched = true;
                    break;
                }
                if !eof && literal.starts_with(text) {
                    self.pending.push_str(text);
                    return;
                }
            }
            if !matched {
                self.plain("<", batch);
                text = &text[1..];
            }
        }
        self.plain(text, batch);
    }

    fn plain(&mut self, text: &str, batch: &mut Batch) {
        if text.is_empty() {
            return;
        }
        match self.state {
            ParserState::Header => self.header.push_str(text),
            ParserState::Reasoning => {
                if !self.hide_reasoning {
                    batch.delta.reasoning_content.push_str(text);
                }
            }
            ParserState::Content => {
                if batch.tool_event {
                    self.deferred_content.push_str(text);
                } else {
                    batch.delta.content.push_str(text);
                }
            }
            ParserState::ToolArgs => {
                if !self.suppress_tools {
                    let function = self.arguments.push(text, &self.tools, batch.complete);
                    self.tool_event(function, batch);
                }
            }
        }
    }

    fn terminal(&mut self, id: u32, batch: &mut Batch) {
        use ParserState::*;
        match (self.state, id) {
            (_, END_MESSAGE | EOS) => self.end_block(id == EOS, batch),
            (Header | Content, MSG_MODEL) => {
                self.header.clear();
                self.state = Header;
            }
            (Header | Content, TEXT_START | TOOL_ERROR | TOOL_TEXT) => {
                self.header.clear();
                self.reasoning_ended = true;
                self.state = Content;
            }
            (Header | Content | Reasoning, THINK_START) => {
                self.header.clear();
                self.state = Reasoning;
            }
            (Header | Content | Reasoning, TOOL_START) => {
                self.header.clear();
                self.reasoning_ended = true;
                self.state = ToolArgs;
                if !self.suppress_tools {
                    self.tool_count += 1;
                    batch.tool_event = true;
                }
            }
            _ => self.plain(spelling(id).unwrap(), batch),
        }
    }

    fn end_block(&mut self, sampling_or_eof: bool, batch: &mut Batch) {
        let previous = mem::replace(&mut self.state, ParserState::Content);
        match previous {
            ParserState::Header => {
                let header = mem::take(&mut self.header);
                self.plain(&header, batch);
            }
            ParserState::Reasoning if sampling_or_eof => self.reasoning_ended = true,
            ParserState::ToolArgs if !self.suppress_tools => {
                let function = mem::take(&mut self.arguments).finish(&self.tools, batch.complete);
                self.tool_event(function, batch);
            }
            _ => {}
        }
    }

    fn tool_event(&mut self, function: FunctionDelta, batch: &mut Batch) {
        batch.tool_event = true;
        if function.name.is_none() && function.arguments.is_empty() {
            return;
        }
        let calls = &mut batch.delta.tool_calls;
        // Streaming indices refer to model blocks. Batch extraction returns
        // a dense list after dropping calls without an accepted name.
        let index = if batch.complete {
            calls.len()
        } else {
            self.tool_count - 1
        };
        if let Some(last) = calls.last_mut().filter(|call| call.index == index) {
            last.function.arguments.push_str(&function.arguments);
            return;
        }
        let id = function.name.as_ref().map(|_| {
            self.calls_emitted += 1;
            format!("chatcmpl-tool-{:016x}", Uuid::new_v4().as_u64_pair().1)
        });
        calls.push(ToolCallDelta {
            index,
            kind: id.as_ref().map(|_| "function"),
            id,
            function,
        });
    }

    fn drain(&mut self, batch: Batch, carried: usize, eof: bool) -> Delta {
        let mut delta = batch.delta;
        // In a single-pass parse the leading content is filtered before
        // the text following a tool call is drained.
        if batch.complete
            && !delta.tool_calls.is_empty()
            && delta.content.trim_matches(whitespace).is_empty()
        {
            delta.content.clear();
        }
        if !self.deferred_content.is_empty()
            && (eof || !batch.tool_event || delta.tool_calls.is_empty())
        {
            let mut deferred = mem::take(&mut self.deferred_content);
            deferred.insert_str(carried, &delta.content);
            delta.content = deferred;
        }
        if !self.visible_nonspace && !delta.content.is_empty() {
            if !delta.content.trim_matches(whitespace).is_empty() {
                self.visible_nonspace = true;
            } else if self.tool_count > 0 {
                delta.content.clear();
            } else if !eof {
                self.deferred_content = mem::take(&mut delta.content);
            }
        }

        let reasoning = &mut delta.reasoning_content;
        if !reasoning.is_empty() {
            let end = reasoning.trim_end_matches(whitespace).len();
            if end == 0 {
                self.reasoning_space.push_str(reasoning);
                reasoning.clear();
            } else {
                let tail = reasoning.split_off(end);
                reasoning.insert_str(0, &self.reasoning_space);
                self.reasoning_space = tail;
            }
        } else if self.reasoning_ended {
            self.reasoning_space.clear();
        }
        if eof {
            self.reasoning_space.clear();
        }
        delta
    }
}
