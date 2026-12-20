//! Incremental scanning of {"name": ..., "args": {...}}. Byte offsets always
//! point at UTF-8 boundaries. A long open string costs O(new bytes) per push.
use super::{FunctionDelta, schema};
use crate::{
    Tool,
    json::{Style, dumps, whitespace},
};
use serde_json::{Map, Value};
use std::ops::Range;

type Properties = Map<String, Value>;

fn properties<'a>(tools: &'a [Tool], name: &str) -> Option<&'a Properties> {
    let tool = tools.iter().find(|t| t.function.name == name)?;
    tool.function.parameters.as_ref()?["properties"].as_object()
}

#[derive(Default)]
struct Cursor {
    depth: usize,
    quote: Option<usize>,
    escape: bool,
    last_string: Range<usize>,
}

#[derive(PartialEq)]
enum Step {
    Open,
    Close,
    Colon,
    Space,
    StringStart,
    StringBody,
    Other,
}

impl Cursor {
    /// Consume the last scalar just appended to the buffer.
    fn step(&mut self, s: &str, c: char) -> Step {
        if let Some(start) = self.quote {
            if self.escape {
                self.escape = false;
            } else if c == '\\' {
                self.escape = true;
            } else if c == '"' {
                self.last_string = start..s.len() - 1;
                self.quote = None;
                return Step::Other;
            }
            return Step::StringBody;
        }
        match c {
            '"' => {
                self.quote = Some(s.len());
                Step::StringStart
            }
            '{' | '[' => {
                self.depth += 1;
                Step::Open
            }
            '}' | ']' => {
                self.depth = self.depth.saturating_sub(1);
                Step::Close
            }
            ':' => Step::Colon,
            ' ' | '\n' | '\t' | '\r' => Step::Space,
            _ => Step::Other,
        }
    }
}

#[derive(Default)]
struct Prefix {
    end: usize,
    after_colon: bool,
    stream_string: bool,
}

impl Prefix {
    // Hold the final value back up to its colon (and spaces). A subsequent
    // top-level colon commits everything before it. Only a string with a
    // stable type can advance through its contents before its closing quote.
    fn advance(
        &mut self,
        s: &str,
        step: Step,
        cursor: &Cursor,
        depth: usize,
        props: Option<&Properties>,
    ) {
        if step == Step::Colon && cursor.depth == depth {
            self.end = s.len();
            self.after_colon = true;
            self.stream_string = schema::can_stream(props, &s[cursor.last_string.clone()]);
        } else if self.after_colon && step == Step::Space {
            self.end = s.len();
        } else {
            if self.after_colon {
                self.stream_string &= step == Step::StringStart;
                self.after_colon = false;
            } else {
                self.stream_string &= step == Step::StringBody;
            }
            if self.stream_string {
                self.end = s.len();
            }
        }
    }

    fn scan(s: &str, props: Option<&Properties>) -> Self {
        let mut prefix = Self::default();
        let mut cursor = Cursor::default();
        for (pos, c) in s.char_indices() {
            let text = &s[..pos + c.len_utf8()];
            let step = cursor.step(text, c);
            prefix.advance(text, step, &cursor, 1, props);
        }
        prefix
    }
}

#[derive(Default)]
enum Span {
    #[default]
    Seeking,
    AwaitValue,
    Invalid,
    Open {
        start: usize,
        braces: usize,
    },
    Closed(Range<usize>),
}

impl Span {
    fn range(&self, raw_len: usize) -> Option<Range<usize>> {
        match self {
            Self::Open { start, .. } => Some(*start..raw_len),
            Self::Closed(range) => Some(range.clone()),
            _ => None,
        }
    }
}

#[derive(Default)]
pub(super) struct Arguments {
    raw: String,
    cursor: Cursor,
    // Three preceding quotes suffice to recognize the reference name regex.
    quotes: [usize; 3],
    name: Option<String>,
    span: Span,
    prefix: Prefix,
    corrected: Option<String>,
    checked_closed: bool,
    sent: String,
}

impl Arguments {
    fn detect_name(&mut self) {
        let [a, b, c] = self.quotes;
        let pos = self.raw.len() - 1;
        self.quotes = [b, c, pos];
        // Exact "name"\s*:\s*"([^"]*)" semantics, including for headers
        // that disagree with the JSON payload. Quotes are literal here.
        if b == a + 5 && &self.raw[a..=b] == "\"name\"" && self.raw[b + 1..c].trim() == ":" {
            self.name = Some(self.raw[c + 1..pos].to_owned());
        }
    }

    fn advance_span(&mut self, c: char, step: Step, props: Option<&Properties>) {
        match &mut self.span {
            Span::Seeking
                if step == Step::Colon
                    && self.cursor.depth == 1
                    && &self.raw[self.cursor.last_string.clone()] == "args" =>
            {
                self.span = Span::AwaitValue;
            }
            Span::AwaitValue if step != Step::Space => {
                self.span = if c == '{' {
                    Span::Open {
                        start: self.raw.len() - 1,
                        braces: 1,
                    }
                } else {
                    Span::Invalid
                };
            }
            Span::Open { start, braces } => {
                // scan_json_object_end counts only unquoted braces. The
                // wrapper and safe-prefix scanners also count brackets.
                if step == Step::Open && c == '{' {
                    *braces += 1;
                } else if step == Step::Close && c == '}' {
                    *braces -= 1;
                    if *braces == 0 {
                        self.span = Span::Closed(*start..self.raw.len());
                        return;
                    }
                }
                self.prefix.advance(&self.raw, step, &self.cursor, 2, props);
            }
            _ => {}
        }
    }

    fn partial(&mut self, out: &mut String, props: Option<&Properties>) {
        let start = match &self.span {
            Span::Open { start, .. } => *start,
            Span::Closed(range) if !self.checked_closed => {
                // Once the args object has closed, later fields of the
                // wrapper cannot change it. Coerce and diff at most once.
                self.checked_closed = true;
                let args = &self.raw[range.clone()];
                self.corrected = schema::corrected(args, props);
                if let Some(corrected) = &self.corrected {
                    let end = Prefix::scan(corrected, props).end;
                    if let Some(suffix) = corrected[..end].strip_prefix(&self.sent) {
                        out.push_str(suffix);
                        self.sent.push_str(suffix);
                    }
                    return;
                }
                range.start
            }
            _ => return,
        };
        let prev = start + self.sent.len();
        if self.prefix.end > prev {
            let suffix = &self.raw[prev..self.prefix.end];
            out.push_str(suffix);
            self.sent.push_str(suffix);
        }
    }

    pub(super) fn push(&mut self, text: &str, tools: &[Tool], complete: bool) -> FunctionDelta {
        let mut result = FunctionDelta::default();
        let mut props = self.name.as_deref().and_then(|n| properties(tools, n));
        for c in text.chars() {
            self.raw.push(c);
            let step = self.cursor.step(&self.raw, c);
            let outer_close = step == Step::Close && self.cursor.depth == 0;
            self.advance_span(c, step, props);
            if self.name.is_none() {
                if c == '"' {
                    self.detect_name();
                    if !complete && let Some(name) = self.name.as_deref().filter(|s| !s.is_empty())
                    {
                        result.name = Some(name.to_owned());
                        props = properties(tools, name);
                        // Name detection can land inside an open args object.
                        // Recheck it with the resolved schema before emitting.
                        if let Some(range) = self.span.range(self.raw.len()) {
                            self.prefix = Prefix::scan(&self.raw[range.clone()], props);
                            self.prefix.end += range.start;
                        }
                    }
                }
            } else if !complete && !outer_close && self.name.as_ref().is_some_and(|s| !s.is_empty())
            {
                self.partial(&mut result.arguments, props);
            }
        }
        result
    }

    pub(super) fn finish(self, tools: &[Tool], complete: bool) -> FunctionDelta {
        let mut name = self.name.as_deref().unwrap_or("");
        if complete {
            name = name.trim_matches(whitespace);
        }
        let mut result = FunctionDelta::default();
        if name.is_empty() {
            if complete
                && let Some((name, args)) = fallback(&self.raw)
                && !name.is_empty()
            {
                result.arguments =
                    schema::corrected(&args, properties(tools, &name)).unwrap_or(args);
                result.name = Some(name);
            }
            return result;
        }
        if complete {
            result.name = Some(name.to_owned());
        }
        let args = match &self.span {
            Span::Open { start, .. } => &self.raw[*start..],
            Span::Closed(range) => &self.raw[range.clone()],
            Span::Seeking | Span::AwaitValue => "{}",
            Span::Invalid => {
                // A non-object fails the incremental converter. The batch
                // extractor has one final chance to decode a complete body.
                if complete && let Some((_, args)) = fallback(&self.raw) {
                    result.arguments =
                        schema::corrected(&args, properties(tools, name)).unwrap_or(args);
                }
                return result;
            }
        };
        let corrected = if self.checked_closed {
            self.corrected
        } else {
            schema::corrected(args, properties(tools, name))
        };
        if let Some(suffix) = corrected
            .as_deref()
            .unwrap_or(args)
            .strip_prefix(&self.sent)
        {
            result.arguments = suffix.to_owned();
        }
        result
    }
}

fn fallback(raw: &str) -> Option<(String, String)> {
    let mut body: Value = serde_json::from_str(raw).ok()?;
    let name = body
        .as_object_mut()?
        .shift_remove("name")?
        .as_str()?
        .to_owned();
    let args = ["args", "arguments", "parameters"]
        .into_iter()
        .find_map(|k| body.get(k))
        .unwrap_or(&body);
    let args = args
        .as_str()
        .map(str::to_owned)
        .unwrap_or_else(|| dumps(args, Style::Python));
    Some((name, args))
}
