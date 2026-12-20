//! Native expansion of the checkpoint's v15 Jinja template.
use super::TekkenTokenizer;
use crate::{
    Error::Chat as Invalid,
    Result,
    json::{Style, dumps},
};
use serde_json::{Value, json};
use std::borrow::Cow;

fn truth(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

pub(super) fn schema(req: &Value) -> Option<Value> {
    if !req["json_schema"].is_null() {
        return Some(req["json_schema"].clone());
    }
    let fmt = &req["response_format"];
    match fmt["type"].as_str() {
        Some("json_schema") => fmt["json_schema"].get("schema").cloned(),
        Some("json_object") => Some(json!({"anyOf":[{"type":"object"},{"type":"array"}]})),
        _ => None,
    }
}

fn list(v: &Value) -> Result<&[Value]> {
    match v {
        Value::Array(a) => Ok(a),
        Value::Null => Ok(&[]),
        _ => Err(Invalid("expected an array")),
    }
}

fn thought(m: &Value) -> Option<&str> {
    ["reasoning_content", "reasoning"]
        .into_iter()
        .filter_map(|key| m[key].as_str())
        .find(|s| !s.is_empty())
}

// Preserve which prompt spans originate in the request for
// chat_input_special=false. In the default mode tokenize the entire string.
#[derive(Default)]
struct Prompt {
    text: String,
    data: Vec<std::ops::Range<usize>>,
}

impl Prompt {
    fn tag(&mut self, s: &str) {
        self.text.push_str(s);
    }
    fn input(&mut self, s: &str) {
        if !s.is_empty() {
            let start = self.text.len();
            self.text.push_str(s);
            self.data.push(start..self.text.len());
        }
    }

    fn settings(&mut self, req: &Value) -> Result<()> {
        let tools = list(&req["tools"])?;
        if !tools.is_empty() {
            let mut specs = Vec::new();
            for t in tools {
                let f = &t["function"];
                let name = f["name"]
                    .as_str()
                    .ok_or(Invalid("expected tool function name"))?;
                let description = f["description"].as_str().unwrap_or("");
                let parameters = if truth(&f["parameters"]) {
                    f["parameters"].clone()
                } else {
                    json!({})
                };
                specs.push(json!({
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": description,
                        "parameters": parameters
                    }
                }));
            }
            self.tag("[AVAILABLE_TOOLS]");
            self.input(&dumps(&Value::Array(specs), Style::Python));
            self.tag("[/AVAILABLE_TOOLS]");
        }
        let level = &req["reasoning_effort"];
        let level = if !truth(level) {
            "high"
        } else {
            match level.as_str() {
                Some(e @ ("low" | "high" | "max")) => e,
                _ => {
                    return Err(Invalid(
                        "NemoChonk reasoning_effort must be low, high or max",
                    ));
                }
            }
        };
        let settings = match schema(req) {
            Some(s) => json!({"json_schema":s,"reasoning_effort":level}),
            None => json!({"reasoning_effort":level}),
        };
        self.tag("[MODEL_SETTINGS]");
        self.input(&dumps(&settings, Style::Python));
        self.tag("[/MODEL_SETTINGS]");
        Ok(())
    }

    fn think(&mut self, s: &str, closed: bool) {
        self.tag("[THINK]");
        self.input(s);
        if closed {
            self.tag("[/THINK]");
        }
    }

    fn content(
        &mut self,
        m: &Value,
        previous_text: &mut bool,
        strip: bool,
        moved_image: bool,
    ) -> Result<()> {
        let media = m["role"] == "user" || m["role"] == "tool";
        let mut separator = *previous_text;
        if let Some(mut s) = m["content"].as_str() {
            if s.is_empty() {
                return Ok(());
            }
            if media && s.contains("<__media_") {
                if moved_image && s.ends_with("__>") {
                    s = s.split_once("<__media_").unwrap().0;
                }
                if s.is_empty() {
                    return Ok(());
                }
                separator &= !s.starts_with("<__media_");
                *previous_text = !s.ends_with("__>");
            } else {
                *previous_text = true;
            }
            if separator {
                self.tag("\n\n");
            }
            self.input(if strip { s.trim_end_matches(' ') } else { s });
            return Ok(());
        }

        let parts = list(&m["content"])?;
        let last = parts
            .iter()
            .rposition(|p| p["type"] == "text" && truth(&p["text"]));
        for (i, p) in parts.iter().enumerate() {
            match p["type"].as_str() {
                Some("text") => {
                    if !truth(&p["text"]) {
                        continue;
                    }
                    let s = p["text"].as_str().ok_or(Invalid("invalid text part"))?;
                    if separator {
                        self.tag("\n\n");
                    }
                    self.input(if strip && last == Some(i) {
                        s.trim_end_matches(' ')
                    } else {
                        s
                    });
                    *previous_text = true;
                }
                Some("image" | "image_url" | "media_marker") if media => {
                    if moved_image {
                        continue;
                    }
                    self.tag(image(p)?);
                    *previous_text = false;
                }
                Some("thinking") if m["role"] == "assistant" => {
                    self.think(
                        p["thinking"]
                            .as_str()
                            .ok_or(Invalid("invalid thinking part"))?,
                        p.get("closed").is_none_or(truth),
                    );
                    *previous_text = false;
                }
                _ => return Err(Invalid("unsupported NemoChonk content part")),
            }
            separator = false;
        }
        Ok(())
    }

    fn assistant(&mut self, run: &[Value]) -> Result<()> {
        let mut thinking = false;
        let mut last = None;
        for (i, m) in run.iter().enumerate() {
            thinking |= thought(m).is_some();
            if let Some(parts) = m["content"].as_array() {
                for p in parts {
                    thinking |= p["type"] == "thinking";
                    if p["type"] == "text" && truth(&p["text"]) {
                        last = Some(i);
                    }
                }
            } else if truth(&m["content"]) {
                last = Some(i);
            }
        }
        let mut previous = false;
        for (i, m) in run.iter().enumerate() {
            if let Some(s) = thought(m) {
                self.think(s, true);
                previous = false;
            }
            self.content(m, &mut previous, !thinking && last == Some(i), false)?;
        }
        for m in run {
            for call in list(&m["tool_calls"])? {
                let f = &call["function"];
                self.tag("[TOOL_CALLS]");
                self.input(f["name"].as_str().ok_or(Invalid("missing call name"))?);
                self.tag("[ARGS]");
                let args = &f["arguments"];
                if !truth(args) {
                    self.tag("{}");
                } else if let Some(s) = args.as_str() {
                    self.input(s);
                } else {
                    self.input(&dumps(args, Style::Python));
                }
            }
        }
        if !truth(&run.last().unwrap()["prefix"]) {
            self.tag("</s>");
        }
        Ok(())
    }

    fn result(&mut self, m: &Value) -> Result<()> {
        self.tag("[TOOL_RESULTS]");
        self.content(m, &mut false, false, false)?;
        self.tag("[/TOOL_RESULTS]");
        Ok(())
    }

    fn render(req: &Value) -> Result<Self> {
        let mut messages = req["messages"]
            .as_array()
            .ok_or(Invalid("expected messages"))?
            .as_slice();
        let continuation = continuation(req)?;
        if continuation.is_some() {
            messages = &messages[..messages.len() - 1];
        }
        let mut out = Self::default();
        out.tag("<s>");
        let mut first_user = true;
        let mut ids = Vec::new();
        for run in messages.chunk_by(|a, b| a["role"] == b["role"]) {
            match run[0]["role"].as_str() {
                Some("system") => {
                    for m in run {
                        if thought(m).is_some() {
                            return Err(Invalid("system thinking is unsupported"));
                        }
                        out.tag("[SYSTEM_PROMPT]");
                        out.content(m, &mut false, false, false)?;
                        out.tag("[/SYSTEM_PROMPT]");
                    }
                }
                Some("user") => {
                    if first_user {
                        out.settings(req)?;
                        first_user = false;
                    }
                    out.tag("[INST]");
                    let moved = trailing_image(run)?;
                    if let Some(s) = moved {
                        out.tag(s);
                    }
                    let mut previous = false;
                    for m in run {
                        out.content(m, &mut previous, false, moved.is_some())?;
                    }
                    out.tag("[/INST]");
                }
                Some("assistant") => {
                    ids.clear();
                    out.assistant(run)?;
                    for m in run {
                        for call in list(&m["tool_calls"])? {
                            if truth(&call["id"]) {
                                ids.push(&call["id"]);
                            }
                        }
                    }
                }
                Some("tool") => {
                    for id in &ids {
                        for m in run.iter().filter(|m| m["tool_call_id"] == **id) {
                            out.result(m)?;
                        }
                    }
                    for m in run.iter().filter(|m| !ids.contains(&&m["tool_call_id"])) {
                        out.result(m)?;
                    }
                    ids.clear();
                }
                _ => return Err(Invalid("unsupported NemoChonk role")),
            }
        }
        if let Some(prefill) = continuation {
            out.think(prefill.reasoning, prefill.content.is_some());
            if let Some(content) = prefill.content {
                out.input(&content);
            }
        }
        Ok(out)
    }
}

pub(super) struct Continuation<'a> {
    reasoning: &'a str,
    pub content: Option<Cow<'a, str>>,
}

// The generation prompt uses common_chat_msg::render_content, including its
// separator between text parts. The parser must start from that same prefix.
fn continuation_text(content: &Value) -> Result<Cow<'_, str>> {
    if let Some(text) = content.as_str() {
        return Ok(Cow::Borrowed(text));
    }
    let mut text = String::new();
    for part in list(content)? {
        match part["type"].as_str() {
            Some("text") => {
                if !text.is_empty() {
                    text.push_str("\n\n");
                }
                text.push_str(part["text"].as_str().ok_or(Invalid("invalid text part"))?);
            }
            Some("media_marker" | "tool_reference") => {}
            _ => return Err(Invalid("unsupported continuation part")),
        }
    }
    Ok(Cow::Owned(text))
}

pub(super) fn continuation(req: &Value) -> Result<Option<Continuation<'_>>> {
    let value = &req["continue_final_message"];
    if value.is_null() || value == false {
        return Ok(None);
    }
    let m = req["messages"]
        .as_array()
        .and_then(|a| a.last())
        .filter(|m| m["role"] == "assistant")
        .ok_or(Invalid("continuation requires an assistant turn"))?;
    let content = if value == true {
        thought(m).is_none() || truth(&m["content"])
    } else if value == "content" {
        true
    } else if value == "reasoning_content" {
        false
    } else {
        return Err(Invalid("invalid continuation mode"));
    };
    Ok(Some(Continuation {
        reasoning: thought(m).unwrap_or(""),
        content: content
            .then(|| continuation_text(&m["content"]))
            .transpose()?,
    }))
}

fn image(p: &Value) -> Result<&str> {
    if p["type"] == "media_marker" {
        p["text"].as_str().ok_or(Invalid("missing media marker"))
    } else {
        Ok("[IMG]")
    }
}

// Move only the sole image at the very end of a nonempty user text run.
fn trailing_image(run: &[Value]) -> Result<Option<&str>> {
    let mut count = 0;
    let mut text = false;
    let mut last = None;
    for m in run {
        if let Some(s) = m["content"].as_str() {
            if s.is_empty() {
                continue;
            }
            if let Some(i) = s.find("<__media_") {
                count += s.matches("<__media_").count();
                last = s.ends_with("__>").then_some(&s[i..]);
                text |= i > 0 || last.is_none();
            } else {
                text = true;
                last = None;
            }
        } else {
            for p in list(&m["content"])? {
                if p["type"] == "text" && truth(&p["text"]) {
                    text = true;
                    last = None;
                } else if matches!(
                    p["type"].as_str(),
                    Some("image" | "image_url" | "media_marker")
                ) {
                    count += 1;
                    last = Some(image(p)?);
                }
            }
        }
    }
    Ok(last.filter(|_| count == 1 && text))
}

pub struct NemoChonkChatRenderer<'a> {
    tokenizer: &'a TekkenTokenizer,
}
impl<'a> NemoChonkChatRenderer<'a> {
    pub fn new(tokenizer: &'a TekkenTokenizer) -> Self {
        Self { tokenizer }
    }
    /// The v15 prompt, including the template's initial BOS spelling.
    pub fn render_text(req: &Value) -> Result<String> {
        Ok(Prompt::render(req)?.text)
    }
    /// Set `chat_input_special` to false to encode input spans as literal data.
    pub fn render(&self, req: &Value) -> Result<Vec<u32>> {
        let prompt = Prompt::render(req)?;
        if req["chat_input_special"] != false {
            return Ok(self.tokenizer.encode(&prompt.text));
        }
        let bpe = &self.tokenizer.0;
        let mut ids = Vec::new();
        let mut start = 0;
        for range in prompt.data {
            bpe.encode_into(&prompt.text[start..range.start], true, &mut ids);
            start = range.end;
            bpe.encode_into(&prompt.text[range], false, &mut ids);
        }
        bpe.encode_into(&prompt.text[start..], true, &mut ids);
        Ok(ids)
    }
}
