//! ATEM channels are framed by strings, including when decoding token IDs.
//! Keep the ambiguous suffix and the current uncommitted invocation.
use super::MuseGlimmerTokenizer;
use crate::{
    Delta,
    Error::Chat as Invalid,
    Result,
    json::{Style, dumps, quote},
    stream::call_delta,
    tokenizer::Utf8,
};
use regex::Regex;
use serde_json::{Map, Value};
use std::{collections::HashSet, mem, sync::LazyLock};

const MESSAGE: &str = "<|message|>";
const SELF: &str = "to=self<|message|>";
const END: &str = "<|end_of_text|>";
const CALLS: &str = "<atem:function_calls>";
const INVOKE: &str = "<atem:invoke";
const CLOSE: &str = "</atem:invoke>";

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Channel {
    #[default]
    Unframed,
    Between,
    Reasoning,
    User,
    Commentary,
    Bare,
    Tool,
    // A recipient recognized by the reasoning parser but outside the
    // tool parser's ASCII grammar (e.g. "foo/bar"). Never dispatch it.
    OtherRecipient,
    End,
}

// A generated answer usually starts with " to=..." because the prompt
// already includes <|start|>assistant. A new header also closes an
// unterminated body, e.g. a missing EOM between self and a tool.
fn frames(text: &str) -> impl Iterator<Item = (usize, usize, Channel)> + '_ {
    static FRAME: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?:to=([^\s<]+))?<\|message\|>|<\|(?:start|eom|eot|end_of_text)\|>").unwrap()
    });
    FRAME.captures_iter(text).map(|cap| {
        let marker = cap.get(0).unwrap();
        let channel = match marker.as_str() {
            "<|eot|>" | END => Channel::End,
            "<|start|>" | "<|eom|>" => Channel::Between,
            _ => match cap.get(1).map(|s| s.as_str()) {
                Some("self") => Channel::Reasoning,
                Some("user") => Channel::User,
                Some("commentary") => Channel::Commentary,
                None => Channel::Bare,
                Some(s)
                    if s.bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b)) =>
                {
                    Channel::Tool
                }
                Some(_) => Channel::OtherRecipient,
            },
        };
        (marker.start(), marker.end(), channel)
    })
}

// The tool parser owns horizontal whitespace before a message header.
// With a non-ASCII or otherwise invalid name, only <|message|> matches,
// so the preceding literal "to=..." still belongs to the previous body.
fn tool_frame(text: &str, frame: (usize, usize, Channel)) -> (usize, usize, Channel) {
    let (start, end, next) = frame;
    if !text[start..end].ends_with(MESSAGE) {
        return frame;
    }
    let (start, next) = if next == Channel::OtherRecipient {
        (end - MESSAGE.len(), Channel::Bare)
    } else {
        (start, next)
    };
    let prefix = text[..start].trim_end_matches(|c: char| c != '\n' && c.is_whitespace());
    (prefix.len(), end, next)
}

fn atem_start(s: &str) -> Option<usize> {
    [CALLS, INVOKE].iter().filter_map(|tag| s.find(tag)).min()
}

fn has_atem(s: &str) -> bool {
    atem_start(s).is_some()
}

// The buffered compatibility parser collapses *every* EOM-to-self gap
// before extracting the closed span. In particular, a self message after
// a tool EOM loses its opener here. Streaming classifies it independently.
fn buffered_reasoning(text: &str) -> String {
    const EOM: &str = "<|eom|>";
    static GAP: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?s)<\|eom\|>.*?to=self<\|message\|>").unwrap());
    static HEADER: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"to=[^\s<]+<\|message\|>").unwrap());
    let collapsed = GAP.replace_all(text, "\n");
    let mut reasoning = collapsed
        .split_once(SELF)
        .and_then(|(_, tail)| tail.split_once(EOM))
        .map_or_else(String::new, |(s, _)| s.to_owned());
    // The truncation fallback runs on the original, uncollapsed output.
    for (i, _) in text.match_indices(SELF) {
        let rest = &text[i + SELF.len()..];
        let body = &rest[..HEADER.find(rest).map_or(rest.len(), |m| m.start())];
        if !body.contains(EOM) {
            if !body.is_empty() && !reasoning.is_empty() {
                reasoning.push('\n');
            }
            reasoning.push_str(body);
            break;
        }
    }
    reasoning
}

/// Check the vLLM tool handoff on decoded text, including a possible
/// prompt. The latest assistant prefix excludes examples and prior turns.
/// A user channel alone does not hand off to the tool parser.
pub fn is_reasoning_end(text: &str) -> bool {
    let turn = text.rsplit("<|start|>assistant").next().unwrap();
    let mut tool = None;
    for (start, end, next) in frames(turn) {
        if let Some(i) = tool
            && has_atem(&turn[i..start])
        {
            return true;
        }
        // This compatibility helper follows the 1.0 vLLM oracle, which
        // treats commentary as a tool recipient. The tokenizer-aware
        // parser keeps 1.5 commentary on the visible text channel.
        tool = matches!(
            next,
            Channel::Tool | Channel::OtherRecipient | Channel::Commentary
        )
        .then_some(end);
    }
    tool.is_some_and(|i| has_atem(&turn[i..]))
}

fn trim_marker(body: &str, echo: bool) -> &str {
    // All markers are ASCII. Bound the backwards scan even when the
    // reasoning parser needs to strip many adjacent partial markers.
    let start = body.floor_char_boundary(body.len().saturating_sub(CALLS.len()));
    if let Some(i) = body[start..].rfind('<') {
        let (prefix, tail) = body.split_at(start + i);
        let partial = |s: &str| tail.len() < s.len() && s.starts_with(tail);
        if [MESSAGE, "<|eom|>", "<|eot|>", "<|start|>", END]
            .into_iter()
            .any(partial)
            || echo && (partial(CALLS) || partial(INVOKE))
        {
            return prefix;
        }
    }
    body
}

// The two Glimmer parsers apply different holdbacks to an open body.
fn visible_end(mut body: &str, tool_phase: bool, protect_echo: bool) -> usize {
    static TOOL_TAIL: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"[^\S\n]+to=[A-Za-z0-9_.-]*\n?\z").unwrap());
    if tool_phase {
        // _safe_open_body checks a complete " to=" first, otherwise it
        // trims one marker. " t", " to" and "\nto=" are ordinary text.
        return TOOL_TAIL
            .find(body)
            .map_or_else(|| trim_marker(body, false).len(), |m| m.start());
    }
    // _trim_open_body alternates partial markers and whitespace-prefixed
    // recipients until neither rule can shorten the suffix any further.
    static HEADER_TAIL: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\s(?:t|to|to=[^\s<]*)\n?\z").unwrap());
    loop {
        let before = body.len();
        body = trim_marker(body, protect_echo);
        if let Some(m) = HEADER_TAIL.find(body) {
            body = &body[..m.start()];
        }
        if before == body.len() {
            return before;
        }
    }
}

// Retain enough lexical context to recognize a split header, independently
// of which characters were already visible. In particular, " ", "t", "o"
// can all have been emitted by the time the tool parser sees "=".
fn rescan_start(body: &str, echo: bool) -> usize {
    static RECIPIENT: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"t(?:o(?:=[^\s<]*)?)?\z").unwrap());
    let prefix = trim_marker(body, echo);
    let end = RECIPIENT.find(prefix).map_or(prefix.len(), |m| m.start());
    match prefix[..end].char_indices().next_back() {
        Some((i, c)) if c.is_whitespace() => i,
        _ => end,
    }
}

fn normalize<'a>(name: &'a str, registered: &HashSet<String>) -> &'a str {
    if !registered.contains(name)
        && let Some((head, tail)) = name.split_once('.')
        && registered.contains(head)
        && (head == tail
            || !registered
                .iter()
                .any(|s| s.split_once('.').is_some_and(|(h, _)| h == head)))
    {
        return head;
    }
    name
}

// Python json.loads keeps decimal integers exact, including values wider
// than u64. Other JSON values use the same ordered json.dumps as the prompt.
fn argument(raw: &str) -> String {
    let number = raw.trim_matches([' ', '\n', '\t', '\r']);
    let digits = number.strip_prefix('-').unwrap_or(number);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        if digits == "0" {
            return "0".into();
        }
        if digits.starts_with('0') || digits.len() > 4300 {
            return quote(raw);
        }
        return number.to_owned();
    }
    match serde_json::from_str(raw) {
        Ok(value) => dumps(&value, Style::Python),
        Err(_) => quote(raw),
    }
}

/// Per-generation parser. Use push for UTF-8 or push_token for IDs, then
/// finish. Each tool call is one atomic delta at the closing invoke tag.
#[derive(Default)]
pub struct MuseGlimmerStreamParser {
    registered: HashSet<String>,
    hide_reasoning: bool,
    suppress_tools: bool,
    utf8: Utf8,
    channel: Channel,
    pending: String,
    // Byte count already emitted from the beginning of pending.
    sent: usize,
    buffer: String,
    tool_phase: bool,
    calls: usize,
    replay_echo: bool,
    v15: bool,
}

impl MuseGlimmerStreamParser {
    pub fn new(req: &Value) -> Result<Self> {
        let mut parser = Self {
            utf8: Utf8::whole_tokens(),
            hide_reasoning: req["include_reasoning"] == false,
            suppress_tools: req["tool_choice"] == "none",
            ..Self::default()
        };
        if !req["tools"].is_null() {
            for tool in req["tools"]
                .as_array()
                .ok_or(Invalid("expected tools array"))?
            {
                let f = tool.get("function").unwrap_or(tool);
                if let Some(name) = f["name"].as_str() {
                    parser.registered.insert(name.to_owned());
                }
            }
        }
        Ok(parser)
    }

    pub fn for_tokenizer(tok: &MuseGlimmerTokenizer, req: &Value) -> Result<Self> {
        let mut parser = Self::new(req)?;
        parser.v15 = tok.is_v15();
        if parser.v15 {
            for group in req["tools"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|t| t["type"] == "namespace")
            {
                if let Some(ns) = group["name"].as_str() {
                    parser.registered.remove(ns);
                    for member in group["tools"].as_array().into_iter().flatten() {
                        let f = member.get("function").unwrap_or(member);
                        if let Some(n) = f["name"].as_str() {
                            parser.registered.insert(format!("{ns}.{n}"));
                        }
                    }
                }
            }
        }
        Ok(parser)
    }
    fn channel(&self, c: Channel) -> Channel {
        if c == Channel::Commentary && !self.v15 {
            Channel::Tool
        } else {
            c
        }
    }

    /// Diagnostic replay of vLLM's speculative user-channel deltas. Its
    /// classifier can emit part of an echoed ATEM tag, or drop the text
    /// preceding it. Use new for chunk-independent echo suppression.
    pub fn for_vllm_replay(req: &Value) -> Result<Self> {
        Ok(Self {
            replay_echo: true,
            ..Self::new(req)?
        })
    }

    pub fn reasoning_ended(&self) -> bool {
        self.tool_phase
    }

    pub fn has_tool_calls(&self) -> bool {
        self.calls != 0
    }

    pub fn push_token(&mut self, tok: &MuseGlimmerTokenizer, id: u32) -> Result<Delta> {
        let mut s = String::new();
        self.utf8.push_into(tok.token_bytes(id)?, &mut s);
        Ok(self.push(&s))
    }

    pub fn push(&mut self, chunk: &str) -> Delta {
        self.feed(chunk, false)
    }

    pub fn finish(&mut self) -> Delta {
        let tail = self.utf8.finish();
        self.feed(&tail, true)
    }

    /// Buffered Glimmer responses join consecutive self spans with LF.
    /// Streaming concatenates their deltas without inserting separators.
    pub fn parse_complete(mut self, text: &str) -> Delta {
        let mut d = Delta::default();
        if !self.hide_reasoning {
            d.reasoning_content = buffered_reasoning(text);
        }
        let mut channel = Channel::Unframed;
        let mut pos = 0;
        let mut first_user = None;
        let mut atem = false;
        let end = (text.len(), text.len(), Channel::End);
        for (start, end, next) in frames(text).map(|f| tool_frame(text, f)).chain([end]) {
            let body = &text[pos..start];
            match self.channel(channel) {
                Channel::Commentary => d.content.push_str(body),
                Channel::User | Channel::Bare => {
                    if channel == Channel::User {
                        first_user.get_or_insert(body);
                    }
                    d.content.push_str(body);
                    atem |= has_atem(body);
                }
                Channel::Tool => {
                    atem |= has_atem(body);
                    self.extract(body, &mut d);
                }
                Channel::Unframed if next == Channel::End => {
                    d.content = body.to_owned();
                    if has_atem(body) {
                        self.extract(body, &mut d);
                    }
                }
                _ => {}
            }
            if next == Channel::End {
                break;
            }
            channel = next;
            pos = end;
        }
        // With ATEM the tool parser owns all user messages. Otherwise
        // extract_reasoning returns just the first user span.
        if !atem && !self.v15 {
            if let Some(body) = first_user {
                body.clone_into(&mut d.content);
            } else if text.contains(SELF) {
                d.content.clear();
            }
        }
        d
    }

    fn feed(&mut self, chunk: &str, eof: bool) -> Delta {
        let mut d = Delta::default();
        if self.channel == Channel::End || chunk.is_empty() && !eof {
            return d;
        }
        let mut joined = mem::take(&mut self.pending);
        let mut sent = mem::take(&mut self.sent);
        let text = if joined.is_empty() {
            chunk
        } else {
            joined.push_str(chunk);
            &joined
        };
        let mut pos = 0;
        for frame in frames(text) {
            let (start, end, next) = if self.tool_phase {
                tool_frame(text, frame)
            } else {
                frame
            };
            self.body(&text[pos..start], sent, &mut d);
            sent = 0;
            if next == Channel::End {
                self.end(&mut d);
                return d;
            }
            self.buffer.clear();
            // The reasoning parser only sees explicit recipients. Once
            // ATEM takes over, bare messages belong to the user channel.
            self.channel =
                if matches!(next, Channel::Bare | Channel::OtherRecipient) && self.tool_phase {
                    Channel::User
                } else {
                    self.channel(next)
                };
            pos = end;
        }
        let rest = &text[pos..];
        let echo = self.channel == Channel::User && !self.tool_phase;
        let rescan = if eof {
            rest.len()
        } else {
            rescan_start(rest, echo)
        };
        // A length stop leaves the final message open. Apply the same
        // channel-specific holdback even if UTF-8 decoding flushed a tail.
        let safe = if matches!(
            self.channel,
            Channel::Reasoning | Channel::User | Channel::Commentary
        ) {
            // A possible echo that never formed a complete ATEM opener
            // is literal text, so release it when the stream ends.
            visible_end(rest, self.tool_phase, echo && !self.replay_echo && !eof)
        } else {
            rescan
        };
        self.body(&rest[..safe], sent, &mut d);
        if eof {
            self.end(&mut d);
        } else {
            let keep = safe.min(rescan);
            self.pending.push_str(&rest[keep..]);
            self.sent = sent.max(safe) - keep;
        }
        d
    }

    fn end(&mut self, d: &mut Delta) {
        // Headerless fallback is only safe after seeing the entire answer.
        if self.channel == Channel::Unframed {
            let plain = mem::take(&mut self.buffer);
            if has_atem(&plain) {
                self.extract(&plain, d);
            } else {
                d.content = plain;
            }
        }
        self.channel = Channel::End;
        self.buffer.clear();
    }

    fn body(&mut self, text: &str, sent: usize, d: &mut Delta) {
        if text.len() <= sent {
            return;
        }
        let fresh = &text[sent..];
        match self.channel {
            Channel::Unframed => self.buffer.push_str(fresh),
            Channel::Reasoning if !self.hide_reasoning => d.reasoning_content.push_str(fresh),
            Channel::Commentary => d.content.push_str(fresh),
            Channel::User => {
                if !self.tool_phase
                    && let Some(i) = atem_start(text)
                {
                    if !self.replay_echo && sent < i {
                        d.content.push_str(&text[sent..i]);
                    }
                    self.channel = Channel::Between;
                } else {
                    d.content.push_str(fresh);
                }
            }
            Channel::Tool | Channel::OtherRecipient => {
                // Inspect only the new bytes plus a marker's overlap. Scan
                // arguments once, when the complete closing tag arrives.
                let start = self.buffer.len().saturating_sub(CALLS.len() - 1);
                self.buffer.push_str(fresh);
                let tail = &self.buffer[self.buffer.floor_char_boundary(start)..];
                self.tool_phase |= has_atem(tail);
                if self.channel == Channel::OtherRecipient {
                    if self.tool_phase {
                        self.channel = Channel::User;
                        d.content.push_str(&self.buffer);
                        self.buffer.clear();
                    }
                    return;
                }
                if let Some(i) = tail.rfind(CLOSE) {
                    let end = self.buffer.len() - tail.len() + i + CLOSE.len();
                    let rest = self.buffer.split_off(end);
                    let closed = mem::replace(&mut self.buffer, rest);
                    self.extract(&closed, d);
                }
            }
            _ => {}
        }
    }

    fn extract(&mut self, text: &str, d: &mut Delta) {
        // ATEM is deliberately not XML. '<', '&', whitespace and nested
        // JSON are literal, and duplicate parameters overwrite in place.
        static BLOCK: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"(?s)<atem:invoke\b.*?</atem:invoke>").unwrap());
        static NAME: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r#"<atem:invoke\b[^<>]*?\bname="([^"]+)""#).unwrap());
        static PARAM: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(
                r#"(?s)<atem:parameter\b[^<>]*?\bname="([^"]+)"[^<>]*?>(.*?)</atem:parameter>"#,
            )
            .unwrap()
        });
        if self.suppress_tools {
            return;
        }
        for block in BLOCK.find_iter(text) {
            let Some(cap) = NAME.captures(block.as_str()) else {
                continue;
            };
            let name = normalize(&cap[1], &self.registered);
            let mut args = Map::new();
            for param in PARAM.captures_iter(block.as_str()) {
                args.insert(param[1].to_owned(), Value::String(argument(&param[2])));
            }
            let out = call_delta(d, self.calls, Some(name));
            out.push('{');
            for (i, (key, value)) in args.iter().enumerate() {
                if i != 0 {
                    out.push_str(", ");
                }
                out.push_str(&quote(key));
                out.push_str(": ");
                out.push_str(value.as_str().unwrap());
            }
            out.push('}');
            self.calls += 1;
        }
    }
}
