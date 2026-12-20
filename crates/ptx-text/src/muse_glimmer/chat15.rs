//! Muse 1.5 ATEM. Keep caller-controlled content separate from the
//! structural tokens emitted by the renderer.
use super::chat::{INSTRUCTIONS, today};
use crate::{
    Error::Chat as Invalid,
    Result,
    json::{Style, dumps},
};
use serde_json::{Value, json};
use std::{collections::BTreeSet, fmt::Write};

const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";
const ASSISTANT: &str = "<|start|>assistant to=";

fn esc(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}
fn header(s: &str) -> String {
    esc(s).replace(['\r', '\n'], " ")
}
fn attr(s: &str) -> String {
    header(s)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}
fn content(v: &Value) -> String {
    if let Some(s) = v.as_str() {
        return esc(s);
    }
    let mut body = String::new();
    for part in v.as_array().into_iter().flatten() {
        match part["type"].as_str() {
            Some("text" | "input_text" | "output_text") => {
                body.push_str(&esc(part["text"].as_str().unwrap_or("")))
            }
            Some("image" | "image_url" | "input_image") => body.push_str("<|patch|>"),
            Some("video" | "video_url" | "input_video") => body.push_str("<|video|>"),
            _ => {}
        }
    }
    body
}

fn function(t: &Value) -> &Value {
    t.get("function").unwrap_or(t)
}
fn name(f: &Value) -> Result<&str> {
    f["name"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or(Invalid("missing tool name"))
}
fn serialized(v: &Value) -> String {
    esc(&dumps(v, Style::Python))
}
fn schema(out: &mut String, n: &str, f: &Value, defer: bool, names_only: bool) {
    let desc = f["description"].as_str().unwrap_or("");
    let line = if defer {
        let prefix = if names_only {
            String::new()
        } else {
            format!("{desc} ")
        };
        json!({"name":n,"description":format!("{prefix}[deferred: use tool_search to load full schema]"),"defer_loading":true})
    } else {
        let mut p = f["parameters"].clone();
        if p.is_null() || p.as_object().is_some_and(|o| o.is_empty()) {
            p = json!({"type":"object","properties":{}});
        }
        if let Some(map) = p.as_object_mut() {
            map.entry("additionalProperties").or_insert(json!(false));
        }
        json!({"name":n,"description":desc,"parameters":p})
    };
    write!(out, "\n{}", serialized(&line)).unwrap();
}

fn definitions(tools: &[Value], names_only: bool) -> Result<(String, BTreeSet<String>)> {
    let mut meta = INSTRUCTIONS.trim_end().to_owned();
    let mut fns = String::from("\n// Function schemas");
    let mut recipients = BTreeSet::new();
    let mut loose = false;
    for tool in tools {
        if tool["type"] != "namespace" {
            let f = function(tool);
            let n = name(f)?;
            if !loose {
                loose = true;
                meta.push_str("\n{\"name\": \"\", \"description\": \"\"}");
                recipients.insert(format!("[func_name] (e.g., {n})"));
            }
            schema(&mut fns, n, f, f["defer_loading"] == true, names_only);
            continue;
        }
        let ns = name(tool)?;
        recipients.insert(format!("{ns}.*"));
        let deferred = tool["defer_loading"] == true;
        let mut desc = tool["description"].as_str().unwrap_or("").to_owned();
        if deferred {
            if names_only {
                desc = "[deferred: use tool_search to load descriptions and schemas]".into();
            } else {
                if !desc.is_empty() {
                    desc.push(' ');
                }
                desc.push_str("[deferred: use tool_search to discover functions]");
            }
        }
        let mut info = json!({"name":ns,"description":desc});
        if deferred {
            info["has_deferred_functions"] = json!(true);
        }
        write!(meta, "\n{}", serialized(&info)).unwrap();
        let members = tool["tools"].as_array().map_or(&[][..], Vec::as_slice);
        let inherits = members
            .iter()
            .any(|m| function(m)["defer_loading"] != false);
        for member in members {
            let f = function(member);
            let eager = inherits && f["defer_loading"] == false;
            if !deferred || eager || names_only {
                schema(
                    &mut fns,
                    &format!("{ns}.{}", name(f)?),
                    f,
                    if deferred {
                        !eager
                    } else {
                        f["defer_loading"] == true
                    },
                    names_only,
                );
            }
        }
    }
    Ok((format!("{meta}{fns}\n\n{EXAMPLES}"), recipients))
}

fn invoke(out: &mut String, f: &Value) -> Result<()> {
    let n = name(f)?;
    let parsed;
    let args = if let Some(s) = f["arguments"].as_str() {
        parsed = serde_json::from_str::<Value>(s)?;
        &parsed
    } else {
        &f["arguments"]
    };
    let args = args
        .as_object()
        .ok_or(Invalid("ATEM arguments must decode to an object"))?;
    writeln!(
        out,
        "{ASSISTANT}{}<|message|><atem:function_calls>\n<atem:invoke name=\"{}\">",
        header(n),
        attr(n)
    )
    .unwrap();
    for (key, value) in args {
        let body = value.as_str().map_or_else(|| serialized(value), esc);
        writeln!(
            out,
            "<atem:parameter name=\"{}\">{body}</atem:parameter>",
            attr(key)
        )
        .unwrap();
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    Ok(())
}

fn assistant(out: &mut String, m: &Value, next: bool, body: &str) -> Result<()> {
    let reasoning = m["reasoning_content"]
        .as_str()
        .filter(|s| !s.is_empty())
        .or_else(|| m["reasoning"].as_str())
        .filter(|s| !s.is_empty());
    if let Some(s) = reasoning {
        write!(out, "{ASSISTANT}self<|message|>{}{EOM}", esc(s)).unwrap();
    }
    if let Some(calls) = m["tool_calls"].as_array().filter(|v| !v.is_empty()) {
        if !body.is_empty() {
            write!(out, "{ASSISTANT}commentary<|message|>{body}{EOM}").unwrap();
        }
        for (j, c) in calls.iter().enumerate() {
            invoke(out, function(c))?;
            out.push_str(if next || j + 1 < calls.len() {
                EOM
            } else {
                EOT
            });
        }
    } else if !body.is_empty() || reasoning.is_none() {
        let recipient = m["recipient"]
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or("user");
        let end = match recipient {
            "user" => true,
            "self" | "commentary" => false,
            _ => m["end_turn"] == true,
        };
        write!(
            out,
            "{ASSISTANT}{}<|message|>{body}{}",
            header(recipient),
            if end { EOT } else { EOM }
        )
        .unwrap();
    }
    Ok(())
}

/// Inference requests default to adding the assistant generation prefix.
pub fn render(req: &Value) -> Result<String> {
    let opt = |key: &str| {
        req["chat_template_kwargs"]
            .get(key)
            .or_else(|| req.get(key))
    };
    let effort = opt("reasoning_effort").unwrap_or(&Value::Null);
    let strength = match effort.as_str() {
        Some("low") => 8,
        Some("medium") => 32,
        Some("high") => 256,
        Some("xhigh" | "") => 512,
        _ if effort.is_null() || effort == false || effort == 0 => 512,
        _ => {
            return Err(Invalid(
                "unsupported reasoning_effort, expected low, medium, high or xhigh",
            ));
        }
    };
    let cutoff = opt("cutoff_date")
        .and_then(Value::as_str)
        .unwrap_or("2026-02-28");
    let date = opt("current_date").map_or_else(today, |v| v.as_str().unwrap_or("").to_owned());
    let mut parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_owned(),
        format!("Knowledge cutoff: {cutoff}."),
    ];
    if !date.is_empty() {
        parts.push(format!("Current date: {date}."));
    }
    let messages = req["messages"]
        .as_array()
        .ok_or(Invalid("expected messages array"))?;
    let skip = usize::from(
        messages
            .first()
            .is_some_and(|m| matches!(m["role"].as_str(), Some("system" | "developer"))),
    );
    let mut auto_strength = true;
    if skip == 1 {
        let instructions = content(&messages[0]["content"])
            .replace("Reasoning effort", "Reasoning strength")
            .replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH");
        auto_strength = !instructions.to_lowercase().contains("reasoning strength:");
        if !instructions.is_empty() {
            parts.push(instructions);
        }
    }
    let mut recipients = vec!["\"self\"".to_owned(), "\"commentary\"".to_owned()];
    let mut guide = GUIDE.to_owned();
    if let Some(tools) = req["tools"].as_array().filter(|a| !a.is_empty()) {
        let (defs, names) = definitions(
            tools,
            opt("deferred_render_mode").is_some_and(|v| v == "tool_name_only"),
        )?;
        parts.push(defs);
        recipients.extend(names.into_iter().map(|s| format!("\"{}\"", header(&s))));
        guide.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    let format = opt("response_format").unwrap_or(&Value::Null);
    if format["type"] == "json_schema" && format["json_schema"]["schema"].is_object() {
        parts.push(format!("In your final response to the user's latest message the output must adhere to the following json schema: {}",serialized(&format["json_schema"]["schema"])));
    }
    if auto_strength {
        parts.push(format!("Reasoning strength: {strength}."));
    }
    recipients.push("\"user\"".into());
    write!(
        guide,
        "{USER}\n# Valid recipients: {}.",
        recipients.join(", ")
    )
    .unwrap();
    parts.push(guide);
    let mut out = format!(
        "<|begin_of_text|><|start|>system<|message|>{}{EOT}",
        parts.join("\n\n")
    );
    for (i, m) in messages.iter().enumerate().skip(skip) {
        let body = content(&m["content"]);
        match m["role"].as_str() {
            Some(role @ ("system" | "developer" | "user")) => {
                write!(out, "<|start|>{role}<|message|>").unwrap();
                if role == "user"
                    && m["render_timestamp"] == true
                    && let Some(s) = m["timestamp"].as_str().filter(|s| !s.is_empty())
                {
                    write!(out, "[{}] ", header(s)).unwrap();
                }
                write!(out, "{body}{EOT}").unwrap();
            }
            Some("assistant") => assistant(
                &mut out,
                m,
                messages
                    .get(i + 1)
                    .is_some_and(|n| n["role"] == "assistant"),
                &body,
            )?,
            Some("tool") => {
                let n = m["name"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        let id = m["tool_call_id"].as_str()?;
                        messages
                            .iter()
                            .rev()
                            .flat_map(|a| a["tool_calls"].as_array().into_iter().flatten().rev())
                            .find(|c| c["id"] == id)
                            .and_then(|c| c["function"]["name"].as_str())
                            .or(Some(id))
                    })
                    .filter(|s| !s.is_empty())
                    .ok_or(Invalid("tool message has no name or tool_call_id"))?;
                write!(out,"<|start|>tool {}<|message|><tool_output name=\"{}\">\n{body}\n</tool_output>{EOT}",header(n),attr(n)).unwrap();
            }
            _ => {}
        }
    }
    if opt("add_generation_prompt") != Some(&Value::Bool(false)) {
        out.push_str("<|start|>assistant");
    }
    Ok(out)
}
const EXAMPLES: &str = r##"Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."##;
const GUIDE: &str = r##"Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
"##;
const USER: &str = r##"- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.
"##;
