//! Native expansion of the checkpoint's ATEM template. Whitespace inside
//! the tool instructions and parameter values is part of the prompt.
use super::MuseGlimmerTokenizer;
use crate::{
    Error::Chat as Invalid,
    Result,
    json::{Style, dumps},
};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    fmt::Write,
    time::{SystemTime, UNIX_EPOCH},
};

const ASSISTANT: &str = "<|start|>assistant";
const EOT: &str = "<|eot|>";
const EOM: &str = "<|eom|>";

pub(super) const INSTRUCTIONS: &str = r#"In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
"#;

const EXAMPLE: &str = r#"Here's an example of how to call a function in the tool set:
(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than `example_tool_name.example_function_name`)

to=example_tool_name.example_function_name

<atem:function_calls>
<atem:invoke name="example_tool_name.example_function_name">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
</atem:invoke>
</atem:function_calls>"#;

fn option<'a>(req: &'a Value, key: &str) -> &'a Value {
    req["chat_template_kwargs"].get(key).unwrap_or(&req[key])
}

fn nonempty(value: &Value) -> Option<&str> {
    value.as_str().filter(|s| !s.is_empty())
}

fn array(value: &Value) -> Result<&[Value]> {
    match value {
        Value::Array(items) => Ok(items),
        Value::Null => Ok(&[]),
        _ => Err(Invalid("expected array")),
    }
}

// CT211 uses UTC. Callers can pin current_date for deterministic replay.
pub(super) fn today() -> String {
    let mut days = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
        / 86400;
    let mut year = 1970u64;
    loop {
        let leap =
            year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
        let length = 365 + u64::from(leap);
        if days < length {
            let february = 28 + u64::from(leap);
            let months = [31, february, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
            for (i, n) in months.into_iter().enumerate() {
                if days < n {
                    return format!("{year:04}-{:02}-{:02}", i + 1, days + 1);
                }
                days -= n;
            }
        }
        days -= length;
        year += 1;
    }
}

fn content(out: &mut String, value: &Value) -> Result<()> {
    if let Some(s) = value.as_str() {
        out.push_str(s);
    } else {
        for part in array(value)? {
            if part["type"] == "text" {
                out.push_str(part["text"].as_str().ok_or(Invalid("invalid text part"))?);
            }
        }
    }
    Ok(())
}

fn system_suffix(req: &Value) -> Result<String> {
    let mut suffix = String::new();
    let tools = array(&req["tools"])?;
    let mut namespaces = Vec::new();
    if !tools.is_empty() {
        let mut schemas = String::new();
        for tool in tools {
            let f = tool.get("function").unwrap_or(tool);
            let name = f["name"].as_str().ok_or(Invalid("missing function name"))?;
            let ns = name.split('.').next().unwrap();
            if !namespaces.contains(&ns) {
                namespaces.push(ns);
            }
            let schema = json!({
                "name": name,
                "description": f.get("description").ok_or(Invalid("missing function description"))?,
                "parameters": f.get("parameters").ok_or(Invalid("missing function parameters"))?,
            });
            write!(schemas, "\n{}", dumps(&schema, Style::Python)).unwrap();
        }
        write!(suffix, "\n\n{INSTRUCTIONS}").unwrap();
        let descriptions = option(req, "tool_namespace_descriptions");
        for ns in &namespaces {
            let description = descriptions.get(*ns).cloned().unwrap_or_else(|| json!(""));
            let metadata = json!({"name": ns, "description": description});
            writeln!(suffix, "{}", dumps(&metadata, Style::Python)).unwrap();
        }
        write!(suffix, "// Function schemas{schemas}\n\n{EXAMPLE}").unwrap();
    }
    suffix.push_str("\n\n# Valid recipients: \"self\"");
    for ns in namespaces {
        write!(suffix, ", \"{ns}.*\"").unwrap();
    }
    write!(suffix, ", \"user\".{EOT}").unwrap();
    Ok(suffix)
}

fn invoke(out: &mut String, function: &Value) -> Result<()> {
    let name = function["name"]
        .as_str()
        .ok_or(Invalid("missing tool call name"))?;
    // OpenAI history carries a JSON string. The template's args.items()
    // must see the decoded mapping, in its original insertion order.
    let parsed;
    let args = match &function["arguments"] {
        Value::String(s) => {
            parsed = serde_json::from_str::<Value>(s)?;
            &parsed
        }
        v => v,
    };
    let args = args
        .as_object()
        .ok_or(Invalid("expected tool call arguments object"))?;
    writeln!(
        out,
        "{ASSISTANT} to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">"
    )
    .unwrap();
    for (key, value) in args {
        write!(out, "<atem:parameter name=\"{key}\">").unwrap();
        if let Some(s) = value.as_str() {
            out.push_str(s);
        } else {
            out.push_str(&dumps(value, Style::Python));
        }
        out.push_str("</atem:parameter>\n");
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    Ok(())
}

fn assistant(out: &mut String, m: &Value, next_assistant: bool) -> Result<()> {
    if let Some(reasoning) = nonempty(&m["reasoning_content"]) {
        write!(out, "{ASSISTANT} to=self<|message|>{reasoning}{EOM}").unwrap();
    }
    let calls = array(&m["tool_calls"])?;
    if calls.is_empty() {
        let recipient = nonempty(&m["recipient"]).unwrap_or("user");
        let end = m["end_turn"].as_bool().unwrap_or(recipient == "user");
        write!(out, "{ASSISTANT} to={recipient}<|message|>").unwrap();
        content(out, &m["content"])?;
        out.push_str(if end { EOT } else { EOM });
    } else {
        for (i, call) in calls.iter().enumerate() {
            invoke(out, &call["function"])?;
            out.push_str(if i + 1 == calls.len() && !next_assistant {
                EOT
            } else {
                EOM
            });
        }
    }
    Ok(())
}

pub struct MuseGlimmerChatRenderer<'a>(&'a MuseGlimmerTokenizer);

impl<'a> MuseGlimmerChatRenderer<'a> {
    pub fn new(tokenizer: &'a MuseGlimmerTokenizer) -> Self {
        Self(tokenizer)
    }

    /// Template options may be top-level or in chat_template_kwargs.
    /// Generation defaults to on, ending at the bare assistant prefix.
    pub fn render_text(req: &Value) -> Result<String> {
        let messages = req["messages"]
            .as_array()
            .ok_or(Invalid("expected messages"))?;
        // Check even content the template would omit, e.g. an assistant
        // message with calls. This checkpoint has no vision tower.
        let mut names = HashMap::new();
        for m in messages {
            if let Some(parts) = m["content"].as_array()
                && parts.iter().any(|part| {
                    matches!(
                        part["type"].as_str(),
                        Some(
                            "image"
                                | "image_url"
                                | "video"
                                | "video_url"
                                | "input_image"
                                | "input_video"
                        )
                    )
                })
            {
                return Err(Invalid("Muse Glimmer is text-only"));
            }
            // A result can refer to any call in the history. Last match wins.
            for c in array(&m["tool_calls"])? {
                if let (Some(id), Some(name)) = (c["id"].as_str(), c["function"]["name"].as_str()) {
                    names.insert(id, name);
                }
            }
        }
        let strength = nonempty(option(req, "reasoning_strength")).unwrap_or("high");
        let suffix = system_suffix(req)?;
        let mut out = String::from("<|begin_of_text|>");
        if !messages.iter().any(|m| m["role"] == "system") {
            let cutoff = nonempty(option(req, "knowledge_cutoff")).unwrap_or("2026-01-04");
            let date = nonempty(option(req, "current_date")).map_or_else(today, str::to_owned);
            out.push_str("<|start|>system<|message|>You are a helpful AI assistant.");
            write!(out, "\nKnowledge cutoff: {cutoff}.\nCurrent date: {date}.").unwrap();
            write!(out, "\n\nReasoning strength: {strength}.{suffix}").unwrap();
        }
        for (i, m) in messages.iter().enumerate() {
            match m["role"].as_str() {
                Some("system") => {
                    let mut system = String::new();
                    content(&mut system, &m["content"])?;
                    let system = system
                        .replace("Reasoning effort", "Reasoning strength")
                        .replace("Reasoning Effort", "Reasoning Strength")
                        .replace("reasoning effort", "reasoning strength")
                        .replace("REASONING EFFORT", "REASONING STRENGTH");
                    write!(out, "<|start|>system<|message|>{system}").unwrap();
                    if !system.to_lowercase().contains("reasoning strength") {
                        write!(out, "\n\nReasoning strength: {strength}.").unwrap();
                    }
                    out.push_str(&suffix);
                }
                Some("user") => {
                    out.push_str("<|start|>user<|message|>");
                    content(&mut out, &m["content"])?;
                    out.push_str(EOT);
                }
                Some("assistant") => {
                    let next = messages
                        .get(i + 1)
                        .is_some_and(|m| m["role"] == "assistant");
                    assistant(&mut out, m, next)?;
                }
                Some("tool") => {
                    let name = nonempty(&m["name"])
                        .or_else(|| {
                            let id = m["tool_call_id"].as_str()?;
                            Some(names.get(id).copied().unwrap_or(id))
                        })
                        .unwrap_or("");
                    writeln!(
                        out,
                        "<|start|>tool {name}<|message|><tool_output name=\"{name}\">"
                    )
                    .unwrap();
                    content(&mut out, &m["content"])?;
                    write!(out, "\n</tool_output>{EOT}").unwrap();
                }
                _ => {}
            }
        }
        if option(req, "add_generation_prompt") != false {
            out.push_str(ASSISTANT);
        }
        Ok(out)
    }

    pub fn render(&self, req: &Value) -> Result<Vec<u32>> {
        let text = if self.0.is_v15() {
            super::chat15::render(req)?
        } else {
            Self::render_text(req)?
        };
        Ok(self.0.encode_with_special_tokens(&text, false))
    }
}
