use super::Qwen4Tokenizer;
use crate::{
    Error::Chat as Invalid,
    Result,
    json::{Style, dumps, whitespace},
};
use serde_json::{Value, json};
use std::{borrow::Cow, collections::HashMap, fmt::Write};

fn option<'a>(req: &'a Value, key: &str) -> &'a Value {
    req["chat_template_kwargs"].get(key).unwrap_or(&req[key])
}

fn boolean(v: &Value) -> Result<Option<bool>> {
    match v {
        Value::Null => Ok(None),
        Value::Bool(b) => Ok(Some(*b)),
        _ => Err(Invalid("expected boolean thinking or generation flag")),
    }
}

pub(super) fn effort(req: &Value) -> Result<&str> {
    let toggle = req["chat_template_kwargs"]
        .get("thinking")
        .or_else(|| req.get("thinking"))
        .unwrap_or_else(|| option(req, "enable_thinking"));
    let enabled = boolean(toggle)?;
    let level = option(req, "reasoning_effort");
    let value = match level.as_str() {
        None if level.is_null() => {
            if enabled == Some(false) {
                "off"
            } else {
                "high"
            }
        }
        Some("none" | "off") => "off",
        Some(v @ ("low" | "high" | "xhigh")) => v,
        _ => return Err(Invalid("unsupported Qwen4 reasoning_effort")),
    };
    if matches!(
        (enabled, value),
        (Some(true), "off") | (Some(false), "low" | "high" | "xhigh")
    ) {
        return Err(Invalid("conflicting Qwen4 thinking settings"));
    }
    Ok(value)
}

fn text(value: &Value) -> Cow<'_, str> {
    match value.as_str() {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Owned(dumps(value, Style::Python)),
    }
}

fn reasoning(value: &Value) -> Result<String> {
    match value {
        Value::Null => Ok(String::new()),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                if p.is_object() && (p["type"].is_null() || p["type"] == "text") {
                    out.push_str(part_text(p)?);
                } else {
                    out.push_str(&text(p));
                }
            }
            Ok(out)
        }
        _ => Ok(text(value).into_owned()),
    }
}

fn part_text(p: &Value) -> Result<&str> {
    p.get("text")
        .map_or(Ok(""), |t| t.as_str().ok_or(Invalid("expected text part")))
}

fn call_body(call: &Value) -> Result<String> {
    if !call.is_object() {
        return Err(Invalid("expected tool call object"));
    }
    let f = call
        .get("function")
        .filter(|v| v.is_object())
        .unwrap_or(call);
    let name = f
        .get("name")
        .map_or(Ok(""), |n| n.as_str().ok_or(Invalid("invalid tool name")))?;
    let mut body = format!("<function={name}>\n");
    let parsed;
    let args = match &f["arguments"] {
        Value::Null => None,
        Value::String(s) if s.trim_matches(whitespace).is_empty() => None,
        Value::String(s) => {
            parsed = serde_json::from_str::<Value>(s.trim_matches(whitespace))?;
            Some(&parsed)
        }
        v => Some(v),
    };
    if let Some(args) = args {
        let items = args
            .as_array()
            .map_or(std::slice::from_ref(args), Vec::as_slice);
        for obj in items {
            for (key, val) in obj
                .as_object()
                .ok_or(Invalid("expected object or list of tool arguments"))?
            {
                writeln!(body, "<parameter={key}>\n{}\n</parameter>", text(val)).unwrap();
            }
        }
    }
    body.push_str("</function>\n");
    Ok(body)
}

struct Prompt<'a> {
    tok: &'a Qwen4Tokenizer,
    ids: Vec<u32>,
}

impl Prompt<'_> {
    fn control(&mut self, s: &str) {
        self.tok.0.encode_into(s, true, &mut self.ids);
    }
    fn data(&mut self, s: &str) {
        self.tok.0.encode_into(s, false, &mut self.ids);
    }

    fn content(&mut self, value: &Value, trim: bool) -> Result<()> {
        let mut parts = Vec::new();
        let scalar;
        match value {
            Value::Null => return Ok(()),
            Value::Array(list) => {
                for p in list {
                    parts.push(if let Some(s) = p.as_str() {
                        s
                    } else if p["type"] == "text" {
                        part_text(p)?
                    } else {
                        return Err(Invalid("Qwen4 supports only text parts"));
                    });
                }
            }
            _ => {
                scalar = text(value);
                parts.push(&scalar);
            }
        }
        if trim {
            for s in &mut parts {
                *s = s.trim_start_matches(whitespace);
                if !s.is_empty() {
                    break;
                }
            }
            for s in parts.iter_mut().rev() {
                *s = s.trim_end_matches(whitespace);
                if !s.is_empty() {
                    break;
                }
            }
        }
        for s in parts {
            self.data(s);
        }
        Ok(())
    }

    fn tools(&mut self, tools: &[Value]) -> Result<()> {
        self.control("\n\n");
        self.control(concat!(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n",
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        ));
        for t in tools {
            if !t.is_object() {
                return Err(Invalid("invalid Qwen4 tool"));
            }
            let wrapped;
            let declaration = if t["type"] == "function" && t.get("function").is_some() {
                t
            } else {
                wrapped = json!({"type":"function","function":t.get("function").unwrap_or(t)});
                &wrapped
            };
            self.data(&dumps(declaration, Style::Python));
            self.control("\n");
        }
        self.control("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        self.call("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        Ok(())
    }

    fn call(&mut self, body: &str) {
        self.control("<tool_call>\n");
        self.data(body);
        self.control("</tool_call>");
    }
}

pub struct Qwen4ChatRenderer<'a>(&'a Qwen4Tokenizer);

impl<'a> Qwen4ChatRenderer<'a> {
    pub fn new(tokenizer: &'a Qwen4Tokenizer) -> Self {
        Self(tokenizer)
    }

    /// Render independently encoded control and data segments. Generation
    /// defaults to on. User text and historical arguments cannot inject IDs.
    pub fn render(&self, req: &Value) -> Result<Vec<u32>> {
        let level = effort(req)?;
        let preserve = boolean(option(req, "preserve_thinking"))?.unwrap_or(true);
        if !option(req, "chat_template").is_null()
            || boolean(option(req, "continue_final_message"))? == Some(true)
        {
            return Err(Invalid(
                "Qwen4 does not support external templates or continuation",
            ));
        }
        let messages = req["messages"]
            .as_array()
            .ok_or(Invalid("expected messages"))?;
        let last_user = messages.iter().rposition(|m| m["role"] == "user");
        let mut out = Prompt {
            tok: self.0,
            ids: Vec::new(),
        };
        out.control("<|im_start|>system\n");
        out.data(&format!("Reasoning effort is set to {level}."));
        if !req["tools"].is_null() {
            let tools = req["tools"]
                .as_array()
                .ok_or(Invalid("expected tools array"))?;
            if !tools.is_empty() {
                out.tools(tools)?;
            }
        }
        out.control("<|im_end|>\n");
        let mut order = HashMap::new();
        let mut i = 0;
        while i < messages.len() {
            let m = &messages[i];
            match m["role"].as_str() {
                Some("system" | "developer" | "user") => {
                    out.control(if m["role"] == "user" {
                        "<|im_start|>user\n"
                    } else {
                        "<|im_start|>system\n"
                    });
                    out.content(&m["content"], false)?;
                    out.control("<|im_end|>\n");
                }
                Some("assistant") => {
                    out.control("<|im_start|>assistant\n");
                    out.control("<think>");
                    if preserve || last_user.is_none_or(|u| i >= u) {
                        let r = reasoning(m.get("reasoning_content").unwrap_or(&m["reasoning"]))?;
                        out.data(r.trim_matches(whitespace));
                    }
                    out.control("</think>");
                    out.content(&m["content"], true)?;
                    order.clear();
                    if !m["tool_calls"].is_null() {
                        let calls = m["tool_calls"]
                            .as_array()
                            .ok_or(Invalid("expected tool_calls array"))?;
                        for (j, c) in calls.iter().enumerate() {
                            if !c["id"].is_null() {
                                order.entry(text(&c["id"])).or_insert(j);
                            }
                            out.call(&call_body(c)?);
                        }
                    }
                    out.control("<|im_end|>");
                    out.control("\n");
                }
                Some("tool") => {
                    let mut run = Vec::new();
                    while let Some(tool) = messages.get(i).filter(|t| t["role"] == "tool") {
                        let id = tool.get("tool_call_id").unwrap_or(&tool["id"]);
                        let position = if id.is_null() {
                            None
                        } else {
                            order.get(&text(id)).copied()
                        };
                        run.push((position, tool));
                        i += 1;
                    }
                    if run.iter().all(|(p, _)| p.is_some()) {
                        run.sort_by_key(|(p, _)| *p);
                    }
                    for (_, t) in run {
                        out.control("<|im_start|>tool\n");
                        out.content(&t["content"], false)?;
                        out.control("\n<|im_end|>\n");
                    }
                    continue;
                }
                _ => return Err(Invalid("unsupported Qwen4 role")),
            }
            i += 1;
        }
        if boolean(option(req, "add_generation_prompt"))?.unwrap_or(true) {
            out.control("<|im_start|>assistant\n");
            out.control("<think>");
            if level == "off" {
                out.control("</think>");
            }
        }
        Ok(out.ids)
    }
}
