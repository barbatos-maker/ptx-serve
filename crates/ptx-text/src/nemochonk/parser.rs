use super::{ARGS, EOS, THINK_END, THINK_START, TOOL_CALLS, TekkenTokenizer, chat};
use crate::{
    Delta,
    Error::{Chat as Invalid, Output},
    Result,
    stream::call_delta,
    tokenizer::Utf8,
};
use jsonschema::Validator;
use serde_json::{Value, json};
use std::{collections::HashMap, mem};

const THINK: &str = "[THINK]";
const END: &str = "[/THINK]";
const CALL: &str = "[TOOL_CALLS]";
const ARG: &str = "[ARGS]";
const OPEN: &str = "```json";
const CLOSE: &str = "```";

#[derive(PartialEq, Eq, Clone, Copy)]
enum State {
    Start,
    Reasoning,
    Content,
    Name,
    Arguments,
    Between,
    EndCalls,
    Fence,
    Response,
    Close,
    Closed,
}

fn space(c: char) -> bool {
    matches!(c, ' ' | '\n' | '\r' | '\t')
}

#[derive(Default)]
struct JsonValue {
    raw: String,
    depth: usize,
    quoted: bool,
    escape: bool,
    hex_left: u8,
    sent: usize,
}

impl JsonValue {
    fn scalar(&self) -> bool {
        !self.raw.is_empty() && !self.raw.starts_with(['{', '[', '"'])
    }

    // A scalar needs a delimiter or EOF. Strings and containers have a
    // definite closing byte. serde_json verifies syntax once at the end.
    fn push(&mut self, c: char) -> Result<bool> {
        self.raw.push(c);
        if self.quoted {
            if self.hex_left > 0 {
                if !c.is_ascii_hexdigit() {
                    return Err(Output("bad JSON Unicode escape"));
                }
                self.hex_left -= 1;
            } else if self.escape {
                self.escape = false;
                if c == 'u' {
                    self.hex_left = 4;
                }
            } else if c == '\\' {
                self.escape = true;
            } else if c == '"' {
                self.quoted = false;
                return Ok(self.depth == 0);
            }
        } else {
            match c {
                '"' => self.quoted = true,
                '{' | '[' => self.depth += 1,
                '}' | ']' => {
                    self.depth = self
                        .depth
                        .checked_sub(1)
                        .ok_or(Output("unmatched JSON delimiter"))?;
                    return Ok(self.depth == 0);
                }
                _ => {}
            }
        }
        Ok(false)
    }
}

fn validator(schema: &Value) -> Result<Validator> {
    jsonschema::validator_for(schema).map_err(|_| Invalid("invalid or unresolvable JSON schema"))
}

struct Tool {
    validator: Validator,
    object: bool,
}

/// A per-generation Ministral 3 parser. Partial tool deltas are for display.
/// Dispatch only after `finish` succeeds with `finish_reason() == Some("tool_calls")`.
/// Use `finish_length` for a truncated generation.
pub struct Ministral3StreamParser {
    state: State,
    tools: HashMap<String, Tool>,
    response: Option<Validator>,
    parallel: bool,
    required: bool,
    pending: String,
    name: String,
    value: JsonValue,
    completed: usize,
    utf8: Utf8,
    leading: bool,
    spaces: String,
    reasoning_visible: bool,
    finish_reason: Option<&'static str>,
    failed: bool,
}

impl Ministral3StreamParser {
    pub fn new(req: &Value) -> Result<Self> {
        let response = chat::schema(req)
            .filter(|s| s.as_object().is_some_and(|o| !o.is_empty()))
            .as_ref()
            .map(validator)
            .transpose()?;
        let mut tools = HashMap::new();
        if response.is_none() && req["tool_choice"] != "none" {
            for t in req["tools"].as_array().into_iter().flatten() {
                if !t["type"].is_null() && t["type"] != "function" {
                    continue;
                }
                let f = &t["function"];
                let name = f["name"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or(Invalid("missing tool name"))?;
                let mut schema = &f["parameters"];
                let default = json!({"type":"object","properties":{}});
                if schema.is_null() || schema.as_object().is_some_and(|o| o.is_empty()) {
                    schema = &default;
                }
                tools.insert(
                    name.into(),
                    Tool {
                        validator: validator(schema)?,
                        object: schema["type"] == "object" || schema["properties"].is_object(),
                    },
                );
            }
        }
        let extract = req["extract_reasoning"] != false && req["reasoning_format"] != "none";
        let mut state = if extract {
            State::Start
        } else {
            State::Content
        };
        let mut leading = true;
        let mut reasoning_visible = false;
        if let Some(prefill) = chat::continuation(req)? {
            if let Some(content) = prefill.content {
                state = State::Content;
                leading = content.is_empty();
            } else if extract {
                state = State::Reasoning;
                reasoning_visible = true;
            }
        }
        if state == State::Content && response.is_some() {
            state = State::Fence;
        }
        Ok(Self {
            state,
            required: !tools.is_empty() && req["tool_choice"] == "required",
            tools,
            response,
            parallel: req["parallel_tool_calls"] != false,
            pending: String::new(),
            name: String::new(),
            value: JsonValue::default(),
            completed: 0,
            utf8: Utf8::default(),
            leading,
            spaces: String::new(),
            reasoning_visible,
            finish_reason: None,
            failed: false,
        })
    }

    pub fn finish_reason(&self) -> Option<&'static str> {
        self.finish_reason
    }

    /// The PEG partial parse can show a name and a synthetic opening brace
    /// immediately after `[ARGS]`, then retract them on a space. This preview
    /// is for display only. Append-only deltas start with the first JSON byte.
    pub fn pending_tool_call(&self) -> Option<(&str, &'static str)> {
        if self.state != State::Arguments
            || !self.value.raw.is_empty()
            || self.failed
            || self.finish_reason.is_some()
        {
            return None;
        }
        let prefix = if self.tools[&self.name].object {
            "{"
        } else {
            ""
        };
        Some((&self.name, prefix))
    }

    pub fn push(&mut self, chunk: &str) -> Result<Delta> {
        self.feed(chunk, true, false)
    }

    /// In ID mode ordinary bytes spelling a control stay ordinary bytes.
    pub fn push_token(&mut self, tok: &TekkenTokenizer, id: u32) -> Result<Delta> {
        if id == EOS {
            return self.finish();
        }
        let mut text = String::new();
        self.utf8.push_into(tok.token_bytes(id)?, &mut text);
        self.feed(
            &text,
            matches!(id, THINK_START | THINK_END | TOOL_CALLS | ARGS),
            false,
        )
    }

    pub fn finish(&mut self) -> Result<Delta> {
        let tail = self.utf8.finish();
        self.feed(&tail, true, true)
    }

    pub fn finish_length(&mut self) -> Result<Delta> {
        let tail = self.utf8.finish();
        let d = self.feed(&tail, true, false)?;
        if self.finish_reason.is_none() {
            self.finish_reason = Some("length");
        }
        Ok(d)
    }

    fn after_reasoning(&mut self) {
        self.state = if self.response.is_some() {
            State::Fence
        } else {
            State::Content
        };
        self.leading = true;
        self.spaces.clear();
    }

    fn open_call(&mut self) -> Result<()> {
        if self.completed > 0 && !self.parallel {
            return Err(Output("parallel calls disabled"));
        }
        self.name.clear();
        self.state = State::Name;
        Ok(())
    }

    fn marker(&mut self, tag: &str, d: &mut Delta) -> Result<()> {
        match tag {
            THINK => self.state = State::Reasoning,
            END => self.after_reasoning(),
            CALL => {
                if self.state == State::Reasoning {
                    self.after_reasoning();
                }
                if self.response.is_some() {
                    return Err(Output("expected JSON response fence"));
                }
                if self.tools.is_empty() {
                    d.content.push_str(CALL);
                    self.leading = false;
                } else {
                    self.open_call()?;
                }
            }
            ARG => {
                if !self.tools.contains_key(&self.name) {
                    return Err(Output("unregistered tool"));
                }
                self.state = State::Arguments;
            }
            OPEN => self.state = State::Response,
            CLOSE => self.state = State::Closed,
            _ => unreachable!(),
        }
        Ok(())
    }

    fn markers(&self, controls: bool) -> &'static [&'static str] {
        match self.state {
            State::Fence => &[OPEN],
            State::Close => &[CLOSE],
            _ if !controls => &[],
            State::Start => &[THINK],
            State::Reasoning => &[END, CALL],
            State::Content | State::Between if !self.tools.is_empty() => &[CALL],
            State::Name => &[ARG],
            _ => &[],
        }
    }

    fn finish_value(&mut self) -> Result<()> {
        let v: Value = serde_json::from_str(&self.value.raw)?;
        if self.state == State::Response {
            if !self.response.as_ref().unwrap().is_valid(&v) {
                return Err(Output("response schema mismatch"));
            }
            self.state = State::Close;
        } else {
            if !self.tools[&self.name].validator.is_valid(&v) {
                return Err(Output("tool argument schema mismatch"));
            }
            self.completed += 1;
            self.state = State::Between;
        }
        self.value = JsonValue::default();
        Ok(())
    }

    fn scalar(&mut self, c: char, d: &mut Delta) -> Result<()> {
        match self.state {
            State::Reasoning => {
                if !self.reasoning_visible && space(c) {
                    self.spaces.push(c);
                } else {
                    self.reasoning_visible = true;
                    d.reasoning_content.push_str(&self.spaces);
                    self.spaces.clear();
                    d.reasoning_content.push(c);
                }
            }
            State::Content => {
                if self.leading && space(c) {
                    return Ok(());
                }
                self.leading = false;
                d.content.push(c);
            }
            State::Name => self.name.push(c),
            State::Arguments | State::Response => {
                if self.value.raw.is_empty() {
                    if space(c) {
                        if self.state == State::Arguments {
                            // tool_open + tool_args is strict. The PEG repeat
                            // stops at the last successfully parsed call.
                            self.state = State::EndCalls;
                        }
                        return Ok(());
                    }
                    if !matches!(c, '{' | '[' | '"' | '-' | '0'..='9' | 't' | 'f' | 'n') {
                        return Err(Output("expected a JSON value"));
                    }
                    if self.state == State::Arguments {
                        if self.tools[&self.name].object && c != '{' {
                            return Err(Output("expected object arguments"));
                        }
                        call_delta(d, self.completed, Some(&self.name));
                    }
                }
                let done = self.value.push(c)?;
                // A partial JSON escape is absent from the PEG node. The
                // tool mapper also trims trailing space even inside strings.
                let safe = !self.value.escape
                    && self.value.hex_left == 0
                    && (self.state == State::Response || !space(c));
                if safe && self.value.raw.len() > self.value.sent {
                    let out = if self.state == State::Response {
                        &mut d.content
                    } else {
                        call_delta(d, self.completed, None)
                    };
                    out.push_str(&self.value.raw[self.value.sent..]);
                    self.value.sent = self.value.raw.len();
                }
                if done {
                    self.finish_value()?;
                }
            }
            State::Between => self.state = State::EndCalls,
            State::Fence | State::Close | State::Closed if space(c) => {}
            _ => return Err(Output("unexpected text outside Ministral 3 payload")),
        }
        Ok(())
    }

    fn consume(&mut self, chunk: &str, controls: bool, eof: bool, d: &mut Delta) -> Result<()> {
        let mut joined = mem::take(&mut self.pending);
        let mut s = if joined.is_empty() {
            chunk
        } else {
            joined.push_str(chunk);
            &joined
        };
        while !s.is_empty() && self.state != State::EndCalls {
            let c = s.chars().next().unwrap();
            if matches!(self.state, State::Response | State::Arguments)
                && self.value.scalar()
                && (space(c) || c == '[' || c == '`')
            {
                self.finish_value()?;
                continue;
            }
            if matches!(c, '[' | '`') {
                let tags = self.markers(controls);
                if let Some(t) = tags.iter().find(|t| s.starts_with(**t)) {
                    self.marker(t, d)?;
                    s = &s[t.len()..];
                    continue;
                }
                if !eof && tags.iter().any(|t| t.starts_with(s)) {
                    self.pending.push_str(s);
                    return Ok(());
                }
            }
            if self.state == State::Start {
                self.after_reasoning();
                continue;
            }
            self.scalar(c, d)?;
            s = &s[c.len_utf8()..];
        }
        Ok(())
    }

    fn feed(&mut self, s: &str, controls: bool, eof: bool) -> Result<Delta> {
        if self.failed {
            return Err(Output("parser already failed"));
        }
        let mut d = Delta::default();
        if self.finish_reason.is_some() {
            return Ok(d);
        }
        self.failed = true;
        self.consume(s, controls, eof, &mut d)?;
        if eof {
            if self.state == State::Start {
                self.after_reasoning();
            }
            if self.value.scalar() {
                self.finish_value()?;
            }
            if matches!(
                self.state,
                State::Name | State::Arguments | State::Fence | State::Response | State::Close
            ) || (self.response.is_some() && self.state != State::Closed)
            {
                return Err(Output("incomplete Ministral 3 output"));
            }
            if self.required && self.completed == 0 {
                return Err(Output("tool call required"));
            }
            self.finish_reason = Some(if self.completed > 0 {
                "tool_calls"
            } else {
                "stop"
            });
        }
        self.failed = false;
        Ok(d)
    }
}
