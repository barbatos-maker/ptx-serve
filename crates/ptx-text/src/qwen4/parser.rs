use super::{
    END_OF_TEXT, IM_END, Qwen4Tokenizer, THINK_END, THINK_START, TOOL_END, TOOL_START, chat::effort,
};
use crate::{
    Delta,
    Error::Output,
    Result,
    json::{quote, whitespace},
    parser::schema,
    stream::call_delta,
    tokenizer::Utf8,
};
use regex::Regex;
use serde_json::{Map, Value, json};
use std::{borrow::Cow, mem, sync::LazyLock};

const CONTROLS: [(u32, &str); 4] = [
    (THINK_START, "<think>"),
    (THINK_END, "</think>"),
    (TOOL_START, "<tool_call>"),
    (TOOL_END, "</tool_call>"),
];
const XML: [&str; 5] = [
    "<function=",
    "</function>",
    "<parameter=",
    "</parameter>",
    ">",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Reasoning,
    Content,
    Preamble,
    Name,
    Args,
    Between,
}

#[derive(Default)]
struct Param {
    key: String,
    value: String,
    streamed: usize,
    stream: bool,
}

#[derive(Default)]
struct Call {
    name: String,
    sent: bool,
    tag: String,
    open: Option<Param>,
    fields: Map<String, Value>,
    emitted: String,
}

type Props = Map<String, Value>;

impl Call {
    fn commit(&mut self, props: Option<&Props>, complete: bool) {
        if let Some(p) = self.open.take() {
            let s = p.value.strip_prefix('\n').unwrap_or(&p.value);
            let s = s.strip_suffix('\n').unwrap_or(s);
            // _PARTIAL_PARAM_RE requires a nonempty name. The full match
            // accepts "" once the value has a closing tag or a new opener.
            if p.key.is_empty() && !complete {
                self.emit_field("", s, props);
            }
            self.fields.insert(p.key, Value::String(s.to_owned()));
        }
    }

    // Hold the final value's closing quote (or the whole value when its
    // type may change). A new key commits the previous value.
    fn converted(&self, props: Option<&Props>, end: bool) -> String {
        let mut s = String::from("{");
        for (i, (key, v)) in self.fields.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            s.push_str(&quote(key));
            s.push_str(": ");
            let value = v.as_str().unwrap();
            let field = props.and_then(|p| p.get(key));
            if let Some(f) = field {
                s.push_str(&schema::coerce_scalar(value, f));
            } else {
                s.push_str(&quote(value));
            }
        }
        if end {
            s.push('}');
        }
        s
    }

    fn emit_field(&mut self, key: &str, value: &str, props: Option<&Props>) -> bool {
        if self.fields.contains_key(key) {
            return false;
        }
        let stream = schema::can_stream(props, key);
        let mut prefix = self.converted(props, false);
        if !self.fields.is_empty() {
            prefix.push_str(", ");
        }
        prefix.push_str(&quote(key));
        prefix.push_str(": ");
        if stream {
            prefix.push('"');
            if !value.is_empty() {
                let escaped = quote(value);
                prefix.push_str(&escaped[1..escaped.len() - 1]);
            }
        }
        if !prefix.starts_with(&self.emitted) {
            return false;
        }
        self.emitted = prefix;
        stream
    }

    fn start_param(&mut self, key: &str, props: Option<&Props>, complete: bool) {
        self.commit(props, complete);
        let stream = !complete && !key.is_empty() && self.emit_field(key, "", props);
        self.open = Some(Param {
            key: key.to_owned(),
            stream,
            ..Param::default()
        });
    }

    fn value(&mut self, part: &str) {
        let Some(p) = &mut self.open else {
            return;
        };
        p.value.push_str(part);
        if p.stream {
            let s = p.value.strip_prefix('\n').unwrap_or(&p.value);
            let s = s.strip_suffix('\n').unwrap_or(s);
            if s.len() > p.streamed {
                let escaped = quote(&s[p.streamed..]);
                let diff = &escaped[1..escaped.len() - 1];
                self.emitted.push_str(diff);
                p.streamed = s.len();
            }
        }
    }

    // The prefix of either <\s*/\s*parameter\s*> or <\s*parameter\s*=.
    // Once '=' arrives the previous value is closed even before the new
    // parameter name is complete. Never publish a speculative tag as JSON.
    fn pending_tag(&mut self, props: Option<&Props>, complete: bool) {
        let body = self.tag[1..].trim_start();
        let closing = body.strip_prefix('/');
        let name = closing.unwrap_or(body).trim_start();
        if "parameter".starts_with(name) {
            return;
        }
        if let Some(rest) = name.strip_prefix("parameter") {
            let rest = rest.trim_start();
            if rest.is_empty() {
                return;
            }
            if closing.is_none() && rest.starts_with('=') {
                self.commit(props, complete);
                return;
            }
        }
        let literal = mem::take(&mut self.tag);
        self.value(&literal);
    }

    fn arguments(&mut self, mut s: &str, props: Option<&Props>, complete: bool) {
        static TAG: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"^<\s*(?:parameter\s*=\s*([^>]*)|/\s*parameter\s*)>$").unwrap()
        });
        while !s.is_empty() {
            if self.tag.is_empty() {
                let i = s.find('<').unwrap_or(s.len());
                self.value(&s[..i]);
                if i == s.len() {
                    return;
                }
                self.tag.push('<');
                s = &s[i + 1..];
            }
            let i = s.find(['<', '>']).unwrap_or(s.len());
            self.tag.push_str(&s[..i]);
            s = &s[i..];
            if s.is_empty() {
                self.pending_tag(props, complete);
                return;
            }
            let mut tag = mem::take(&mut self.tag);
            if s.starts_with('>') {
                tag.push('>');
                s = &s[1..];
                if let Some(cap) = TAG.captures(&tag) {
                    if let Some(name) = cap.get(1) {
                        self.start_param(name.as_str(), props, complete);
                    } else {
                        self.commit(props, complete);
                    }
                    continue;
                }
            }
            self.value(&tag);
        }
    }

    // Diagnostic view of vLLM's speculative wire prefix. Keep it separate
    // from both the parsed value and the stable JSON prefix. A value-end
    // candidate may already have been sent by _param_value_extender, in
    // which case vLLM cannot send a correction in a later delta.
    fn wire_prefix(&self) -> Cow<'_, str> {
        let Some(p) = self.open.as_ref().filter(|p| p.stream) else {
            return Cow::Borrowed(&self.emitted);
        };
        if self.tag.len() <= 1 {
            return Cow::Borrowed(&self.emitted);
        }
        let value = p.value.strip_prefix('\n').unwrap_or(&p.value);
        let pending = [&value[p.streamed..], &self.tag].concat();
        let escaped = quote(pending.strip_suffix('\n').unwrap_or(&pending));
        let mut prefix = self.emitted.clone();
        prefix.push_str(&escaped[1..escaped.len() - 1]);
        Cow::Owned(prefix)
    }

    fn replay_arguments(&mut self, text: &str, props: Option<&Props>, sent: &mut String) {
        let mut event = |piece: &str| {
            self.arguments(piece, props, false);
            if let Some(diff) = self.wire_prefix().strip_prefix(sent.as_str()) {
                sent.push_str(diff);
            }
        };
        // In the deployed lexer a canonical PARAM_END is atomic. A spaced
        // closing tag reaches the extender before its final CLOSE_ANGLE.
        if text == "</parameter>" {
            event(text);
        } else {
            for (i, part) in text.split('>').enumerate() {
                if i != 0 {
                    event(">");
                }
                if !part.is_empty() {
                    event(part);
                }
            }
        }
    }
}

#[derive(Default)]
struct Batch {
    delta: Delta,
    tool_event: bool,
}

/// One vLLM-style generation. Use either decoded chunks (`push`) or token
/// IDs (`push_token`). Only the latter distinguishes literal control text.
pub struct Qwen4StreamParser {
    state: State,
    tools: Value,
    suppress: bool,
    hide_reasoning: bool,
    utf8: Utf8,
    pending: String,
    deferred: String,
    visible: bool,
    count: usize,
    emitted: usize,
    call: Call,
    wire: Option<String>,
    complete: bool,
    done: bool,
}

impl Qwen4StreamParser {
    pub fn new(req: &Value) -> Result<Self> {
        Ok(Self {
            state: if effort(req)? == "off" {
                State::Content
            } else {
                State::Reasoning
            },
            tools: req["tools"].clone(),
            suppress: req["tool_choice"] == "none"
                && req["tools"].as_array().is_some_and(|a| !a.is_empty()),
            hide_reasoning: req["include_reasoning"] == false,
            utf8: Utf8::default(),
            pending: String::new(),
            deferred: String::new(),
            visible: false,
            count: 0,
            emitted: 0,
            call: Call::default(),
            wire: None,
            complete: false,
            done: false,
        })
    }

    /// Replay raw vLLM deltas for differential diagnostics. Its string
    /// extender can emit ambiguous XML bytes that it cannot retract, leaving
    /// invalid argument JSON. Use `new` for the serving path (§6.4).
    pub fn for_vllm_replay(req: &Value) -> Result<Self> {
        let mut parser = Self::new(req)?;
        parser.wire = Some(String::new());
        Ok(parser)
    }

    pub fn reasoning_ended(&self) -> bool {
        self.state != State::Reasoning
    }
    pub fn has_tool_calls(&self) -> bool {
        self.emitted > 0
    }

    pub fn push(&mut self, chunk: &str) -> Delta {
        self.process(chunk, None, false, false)
    }

    /// Feed accepted tokens, before any special-token filtering.
    pub fn push_token(&mut self, tok: &Qwen4Tokenizer, id: u32) -> Result<Delta> {
        if matches!(id, END_OF_TEXT | IM_END) {
            return Ok(self.finish());
        }
        if let Some((_, marker)) = CONTROLS.iter().find(|(i, _)| *i == id) {
            let tail = self.utf8.finish();
            return Ok(self.process(&tail, Some(marker), true, false));
        }
        let mut s = String::new();
        self.utf8.push_into(tok.token_bytes(id)?, &mut s);
        Ok(self.process(&s, None, true, false))
    }
    pub fn finish(&mut self) -> Delta {
        let tail = self.utf8.finish();
        self.process(&tail, None, false, true)
    }
    /// Buffered extraction can replace duplicate parameter values before
    /// committing any JSON bytes to a client.
    pub fn parse_complete(mut self, text: &str) -> Delta {
        self.complete = true;
        self.wire = None;
        let mut d = self.process(text, None, false, true);
        // Buffered extraction drops empty slots before numbering calls.
        for (i, c) in d.tool_calls.iter_mut().enumerate() {
            c.index = i;
        }
        if !d.tool_calls.is_empty() {
            d.content = d.content.trim_matches(whitespace).to_owned();
        }
        d
    }

    fn props<'a>(tools: &'a Value, name: &str) -> Option<&'a Props> {
        let f = tools
            .as_array()?
            .iter()
            .map(|t| t.get("function").unwrap_or(t))
            .find(|f| f["name"] == name)?;
        f["parameters"]["properties"].as_object()
    }

    fn plain(&mut self, text: &str, b: &mut Batch) {
        if text.is_empty() {
            return;
        }
        match self.state {
            State::Reasoning if !self.hide_reasoning => b.delta.reasoning_content.push_str(text),
            State::Content if b.tool_event => self.deferred.push_str(text),
            State::Content => b.delta.content.push_str(text),
            State::Name if !self.suppress => {
                self.call.name.push_str(text);
                b.tool_event = true;
            }
            State::Args if !self.suppress => {
                b.tool_event = true;
                self.send_name(b);
                let props = Self::props(&self.tools, &self.call.name);
                let diff = if let Some(sent) = &mut self.wire {
                    let start = sent.len();
                    self.call.replay_arguments(text, props, sent);
                    &sent[start..]
                } else {
                    let start = self.call.emitted.len();
                    self.call.arguments(text, props, self.complete);
                    &self.call.emitted[start..]
                };
                if !diff.is_empty() && self.call.sent {
                    call_delta(&mut b.delta, self.count - 1, None).push_str(diff);
                }
            }
            _ => {}
        }
    }

    fn send_name(&mut self, b: &mut Batch) {
        if self.complete && !self.call.sent {
            self.call.name = self.call.name.trim_matches(whitespace).to_owned();
        }
        if !self.call.name.is_empty() && !self.call.sent {
            self.call.sent = true;
            self.emitted += 1;
            call_delta(&mut b.delta, self.count - 1, Some(&self.call.name));
        }
    }
    fn end(&mut self, b: &mut Batch) {
        if self.suppress {
            return;
        }
        b.tool_event = true;
        self.send_name(b);
        let call = mem::take(&mut self.call);
        let wire = self.wire.as_mut().map(mem::take);
        if !call.sent {
            return;
        }
        let sent = wire.as_deref().unwrap_or(&call.emitted);
        let json = call.converted(Self::props(&self.tools, &call.name), true);
        if let Some(diff) = json.strip_prefix(sent).filter(|s| !s.is_empty()) {
            call_delta(&mut b.delta, self.count - 1, None).push_str(diff);
        }
    }

    fn terminal(&mut self, s: &str, b: &mut Batch) {
        use State::*;
        self.state = match (self.state, s) {
            (Reasoning, "<think>") => Reasoning,
            (Reasoning | Content, "</think>") | (Between, "</tool_call>") => Content,
            (Reasoning | Content | Between | Name, "<tool_call>") => {
                if self.state == Name {
                    self.end(b);
                }
                self.count += 1;
                b.tool_event |= !self.suppress;
                Preamble
            }
            (Preamble, "<function=") => Name,
            (Args | Name | Between, "<function=") => {
                if self.state != Between {
                    self.end(b);
                }
                self.count += 1;
                b.tool_event |= !self.suppress;
                Name
            }
            (Name, ">") => Args,
            (Preamble | Name, "</tool_call>") => {
                self.end(b);
                Content
            }
            (Name | Args, "</function>") => {
                self.end(b);
                Between
            }
            _ => {
                self.plain(s, b);
                self.state
            }
        };
    }

    fn process(&mut self, chunk: &str, control: Option<&str>, strict: bool, eof: bool) -> Delta {
        if self.done {
            return Delta::default();
        }
        let mut b = Batch::default();
        let carried = self.deferred.len();
        let mut joined = mem::take(&mut self.pending);
        let mut s = if joined.is_empty() {
            chunk
        } else {
            joined.push_str(chunk);
            &joined
        };
        while let Some(i) = s.find(|c| c == '<' || (c == '>' && self.state == State::Name)) {
            self.plain(&s[..i], &mut b);
            s = &s[i..];
            let mut tags = XML.into_iter().chain(CONTROLS.iter().map(|(_, t)| *t));
            if let Some(t) = tags.clone().find(|t| s.starts_with(t)) {
                if strict && !XML.contains(&t) {
                    self.plain(t, &mut b);
                } else {
                    self.terminal(t, &mut b);
                }
                s = &s[t.len()..];
            } else if !eof && control.is_none() && tags.any(|t| t.starts_with(s)) {
                self.pending.push_str(s);
                s = "";
                break;
            } else {
                self.plain(&s[..1], &mut b);
                s = &s[1..];
            }
        }
        self.plain(s, &mut b);
        if let Some(t) = control {
            self.terminal(t, &mut b);
        }
        if eof {
            if matches!(self.state, State::Args | State::Name | State::Preamble) {
                self.end(&mut b);
            }
            self.state = State::Content;
            self.done = true;
        }
        let mut d = b.delta;
        if !self.deferred.is_empty() && (!b.tool_event || d.tool_calls.is_empty()) {
            let mut deferred = mem::take(&mut self.deferred);
            deferred.insert_str(carried, &d.content);
            d.content = deferred;
        }
        if !self.visible && !d.content.is_empty() {
            if !d.content.trim_matches(whitespace).is_empty() {
                self.visible = true;
            } else if self.count > 0 && !self.suppress {
                d.content.clear();
            } else if !eof {
                self.deferred = mem::take(&mut d.content);
            }
        }
        d
    }
}

/// Strict checkpoint diagnostic, distinct from the serving parser. Include
/// the prefilled think IDs and omit the ChatML assistant header.
pub fn parse_assistant_response_ids(tok: &Qwen4Tokenizer, ids: &[u32]) -> Result<Value> {
    static CALL: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?s)^\r?\n<function=(.*?)>\r?\n(.*?)</function>\r?\n$").unwrap()
    });
    static PARAM: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?s)(?:^|\r?\n)<parameter=(.*?)>\r?\n(.*?)\r?\n</parameter>").unwrap()
    });
    let mut ids = ids.split(|&id| id == IM_END).next().unwrap();
    let mut reasoning = None;
    if let Some(rest) = ids.strip_prefix(&[THINK_START]) {
        let end = rest
            .iter()
            .position(|&id| id == THINK_END)
            .ok_or(Output("missing </think>"))?;
        reasoning = Some(tok.decode(&rest[..end], false)?);
        ids = &rest[end + 1..];
    }
    let prefix = ids
        .iter()
        .position(|&id| id == TOOL_START)
        .unwrap_or(ids.len());
    let content = tok.decode(&ids[..prefix], false)?;
    let mut calls = Vec::new();
    while let Some(pos) = ids.iter().position(|&id| id == TOOL_START) {
        let rest = &ids[pos + 1..];
        let end = rest
            .iter()
            .position(|&id| id == TOOL_END)
            .ok_or(Output("missing </tool_call>"))?;
        let inner = tok.decode(&rest[..end], false)?;
        let c = CALL
            .captures(&inner)
            .ok_or(Output("invalid function markup"))?;
        let mut args = Map::new();
        for p in PARAM.captures_iter(&c[2]) {
            args.insert(
                p[1].into(),
                serde_json::from_str(&p[2]).unwrap_or_else(|_| Value::String(p[2].into())),
            );
        }
        calls.push(json!({"name":&c[1],"arguments":args}));
        ids = &rest[end + 1..];
    }
    Ok(
        json!({"reasoning_content":reasoning,"content":(!content.is_empty()).then_some(content),"tool_calls":calls}),
    )
}
