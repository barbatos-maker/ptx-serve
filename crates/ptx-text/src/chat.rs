use crate::{
    Error::Chat as Invalid,
    InklingTokenizer, Result,
    json::{Style, ascii_quote, dumps, numeric_text, quote, whitespace},
    tokens::*,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{borrow::Cow, collections::HashMap};

/// OpenAI input, shared with the HTTP adapter. Values containing arbitrary
/// JSON retain insertion order (including nested tool arguments).
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Chat {
    pub messages: Vec<Message>,
    pub tools: Option<Vec<Tool>>,
    #[serde(default)]
    pub tool_choice: Value,
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Value,
    pub include_reasoning: Option<bool>,
    #[serde(default)]
    pub continue_final_message: bool,
    #[serde(default)]
    pub response_format: Value,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Message {
    pub role: String,
    #[serde(default)]
    pub content: Value,
    pub name: Option<String>,
    pub reasoning: Option<String>,
    pub reasoning_content: Option<String>,
    pub tools: Option<Vec<Tool>>,
    pub tool_calls: Option<Vec<ToolCall>>,
    pub tool_call_id: Option<String>,
    pub recipient: Option<String>,
    pub end_turn: Option<bool>,
    pub timestamp: Option<String>,
    pub render_timestamp: Option<bool>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(try_from = "ToolInput")]
pub struct Tool {
    pub kind: Option<String>,
    pub function: Function,
    pub name: Option<String>,
    pub description: Option<String>,
    pub tools: Option<Vec<Value>>,
    pub defer_loading: Option<bool>,
}

#[derive(Deserialize)]
struct ToolInput {
    #[serde(rename = "type")]
    kind: Option<String>,
    function: Option<Function>,
    name: Option<String>,
    description: Option<String>,
    tools: Option<Vec<Value>>,
    defer_loading: Option<bool>,
}
impl TryFrom<ToolInput> for Tool {
    type Error = &'static str;
    fn try_from(t: ToolInput) -> std::result::Result<Self, Self::Error> {
        let function = if t.kind.as_deref() == Some("namespace") {
            Function {
                name: t
                    .name
                    .clone()
                    .filter(|n| !n.is_empty())
                    .ok_or("missing namespace name")?,
                description: t.description.clone(),
                parameters: None,
                defer_loading: t.defer_loading,
            }
        } else {
            t.function.ok_or("missing tool function")?
        };
        Ok(Self {
            kind: t.kind,
            function,
            name: t.name,
            description: t.description,
            tools: t.tools,
            defer_loading: t.defer_loading,
        })
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Function {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Option<Value>,
    pub defer_loading: Option<bool>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ToolCall {
    pub id: Option<String>,
    pub function: FunctionCall,
}

#[derive(Clone, Debug, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

impl FunctionCall {
    fn json(&self) -> Result<String> {
        let args = match &self.arguments {
            Value::String(s) if s.trim_matches(whitespace).is_empty() => Cow::Owned(json!({})),
            Value::Null => Cow::Owned(json!({})),
            Value::String(s) => Cow::Owned(serde_json::from_str(s)?),
            other => Cow::Borrowed(other),
        };
        if !args.is_object() {
            return Err(Invalid("function arguments must decode to an object"));
        }
        Ok(format!(
            r#"{{"name":{},"args":{}}}"#,
            quote(&self.name),
            dumps(&args, Style::Arguments)
        ))
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Choice<'a> {
    Auto,
    None,
    Required,
    Named(&'a str),
}

impl Choice<'_> {
    fn instruction(self, parallel: bool) -> Option<String> {
        match self {
            Self::Named(name) => {
                let once = if parallel { "" } else { " exactly once" };
                Some(format!(
                    "Call the function named {}{once} in your next response.",
                    ascii_quote(name)
                ))
            }
            Self::Required => {
                let quantity = if parallel {
                    "at least one"
                } else {
                    "exactly one"
                };
                Some(format!(
                    "Call {quantity} of the provided functions in your next response."
                ))
            }
            Self::Auto if !parallel => Some(
                "If you call a function, call at most one function in your next response.".into(),
            ),
            _ => None,
        }
    }
}

fn effort(value: &Value) -> Result<String> {
    let invalid = Invalid("reasoning_effort must be a supported level or a number in [0, 0.99]");
    let x = match value {
        Value::Null => Some(0.9),
        Value::String(s) => match s.as_str() {
            "none" => Some(0.0),
            "minimal" => Some(0.1),
            "low" => Some(0.2),
            "medium" => Some(0.7),
            "high" => Some(0.9),
            "xhigh" | "max" => Some(0.99),
            _ => numeric_text(s).parse().ok(),
        },
        _ => value.as_f64(),
    }
    .filter(|x| (0.0..=0.99).contains(x))
    .ok_or(invalid)?;
    let milli = (x * 1000.0).round_ties_even();
    let hundredths = ((milli / 1000.0) * 100.0).round_ties_even() as u32;
    Ok(format!(
        "Thinking effort level: {}",
        f64::from(hundredths) / 100.0
    ))
}

fn part(value: &Value) -> Result<(u32, &str)> {
    if let Some(text) = value.as_str() {
        return Ok((TEXT_START, text));
    }
    if !value.is_object() {
        return Err(Invalid("content part must be a string or object"));
    }
    let (kind, key) = match value.get("type") {
        None | Some(Value::Null) => (TEXT_START, "text"),
        Some(t) => match t.as_str() {
            Some("text" | "input_text") => (TEXT_START, "text"),
            Some("thinking") => (THINK_START, "thinking"),
            Some("tool_error") => (TOOL_ERROR, "text"),
            Some("image" | "input_image" | "image_url" | "image_pil") => return Ok((IMAGE, "")),
            _ => return Err(Invalid("unsupported content part type")),
        },
    };
    let text = match &value[key] {
        Value::Null => "",
        Value::String(s) => s,
        _ => return Err(Invalid("content part text must be a string")),
    };
    Ok((kind, text))
}

impl Message {
    fn reasoning(&self) -> Option<&str> {
        self.reasoning
            .as_deref()
            .or(self.reasoning_content.as_deref())
            .filter(|s| !s.is_empty())
    }

    fn calls(&self) -> &[ToolCall] {
        self.tool_calls.as_deref().unwrap_or_default()
    }

    /// Visible text for plain-text backends. Never echo reasoning or calls.
    pub fn visible_text(&self) -> Result<Cow<'_, str>> {
        match &self.content {
            Value::String(s) => Ok(Cow::Borrowed(s)),
            Value::Null => Ok(Cow::Borrowed("")),
            Value::Array(parts) => {
                let mut text = String::new();
                for p in parts {
                    let (kind, s) = part(p)?;
                    if matches!(kind, TEXT_START | TOOL_ERROR) {
                        text.push_str(s);
                    }
                }
                Ok(Cow::Owned(text))
            }
            _ => Err(Invalid("message content must be a string, null or array")),
        }
    }
}

impl Chat {
    pub fn continuation_prefix(&self) -> Option<&str> {
        let last = self.messages.last()?;
        if self.continue_final_message
            && last.role == "assistant"
            && last.calls().is_empty()
            && last.reasoning().is_none()
        {
            last.content.as_str()
        } else {
            None
        }
    }

    fn choice(&self) -> Result<Choice<'_>> {
        let value = &self.tool_choice;
        match value.as_str() {
            Some("auto") => Ok(Choice::Auto),
            Some("none") => Ok(Choice::None),
            Some("required") => Ok(Choice::Required),
            _ if value.is_null() => Ok(Choice::Auto),
            _ if value["type"] == "function" => value["function"]["name"]
                .as_str()
                .or_else(|| value["name"].as_str())
                .map(Choice::Named)
                .ok_or(Invalid("missing function name")),
            _ => Err(Invalid("unsupported tool_choice")),
        }
    }

    fn declarations(&self, choice: Choice<'_>) -> Result<Option<String>> {
        let request = self
            .tools
            .iter()
            .flatten()
            .filter(|_| choice != Choice::None);
        let developer = self
            .messages
            .iter()
            .filter(|m| m.role == "developer")
            .flat_map(|m| m.tools.iter().flatten());
        let mut specs = Vec::new();
        for tool in request.chain(developer) {
            let f = &tool.function;
            if matches!(choice, Choice::Named(name) if name != f.name) {
                continue;
            }
            if f.parameters.as_ref().is_some_and(|p| !p.is_object()) {
                return Err(Invalid("tool parameters must be an object"));
            }
            specs.push(json!({
                "name": f.name,
                "description": f.description.as_deref().unwrap_or_default(),
                "parameters": f.parameters.as_ref().unwrap_or(&json!({})),
                "type": tool.kind.as_deref().filter(|s| !s.is_empty()).unwrap_or("function"),
            }));
        }
        Ok((!specs.is_empty()).then(|| dumps(&Value::Array(specs), Style::Declaration)))
    }

    /// Check the same branches the renderer would take without loading a model.
    pub fn validate(&self) -> Result<()> {
        self.json_constraint()?;
        self.visit(|_, _| {})
    }

    // Each visit emits a structural ID followed by an independent T(text).
    // No concatenation across field boundaries, even for empty fields.
    fn visit(&self, mut emit: impl FnMut(u32, &str)) -> Result<()> {
        let prefix = self.continuation_prefix();
        let messages = &self.messages[..self.messages.len() - usize::from(prefix.is_some())];
        let choice = self.choice()?;
        let mut instruction = None;
        if let Some(declarations) = self.declarations(choice)? {
            emit(MSG_SYSTEM, "tool_declare");
            emit(XML, &declarations);
            emit(END_MESSAGE, "");
            instruction = choice.instruction(self.parallel_tool_calls.unwrap_or(true));
        }
        let mut effort = effort(&self.reasoning_effort)?;
        let at = messages
            .iter()
            .take_while(|m| matches!(m.role.as_str(), "system" | "developer"))
            .count();
        if at == 0
            && let Some(s) = instruction.take()
        {
            effort.push_str("\n\n");
            effort.push_str(&s);
        }
        let mut names = HashMap::new();
        for (i, m) in messages.iter().enumerate() {
            if i == at {
                emit(MSG_SYSTEM, "");
                emit(TEXT_START, &effort);
                emit(END_MESSAGE, "");
            }
            let role = match m.role.as_str() {
                "system" | "developer" => MSG_SYSTEM,
                "tool" => MSG_TOOL,
                "user" => MSG_USER,
                "assistant" => MSG_MODEL,
                _ => return Err(Invalid("unsupported role")),
            };
            let author = if role == MSG_TOOL {
                m.name
                    .as_deref()
                    .filter(|n| !n.is_empty())
                    .or_else(|| names.get(m.tool_call_id.as_deref()?).copied())
                    .unwrap_or("")
            } else {
                ""
            };
            let mut emitted = false;
            let mut block = |kind, text: &str, author: &str| {
                emit(role, author);
                emit(kind, text);
                emit(END_MESSAGE, "");
                emitted = true;
            };
            let assistant = role == MSG_MODEL;
            if assistant && let Some(r) = m.reasoning() {
                block(THINK_START, r, "");
            }
            let append = instruction.take();
            match &m.content {
                Value::String(s)
                    if s.is_empty()
                        && assistant
                        && (m.reasoning().is_some() || !m.calls().is_empty()) => {}
                Value::String(s) => match append {
                    Some(extra) if !s.is_empty() => {
                        block(TEXT_START, &format!("{s}\n\n{extra}"), author)
                    }
                    Some(extra) => block(TEXT_START, &extra, author),
                    None => block(TEXT_START, s, author),
                },
                Value::Null | Value::Array(_) => {
                    if let Some(parts) = m.content.as_array() {
                        for p in parts {
                            let (kind, text) = part(p)?;
                            block(kind, text, author);
                        }
                    }
                    if let Some(extra) = append {
                        block(TEXT_START, &extra, author);
                    }
                }
                _ => return Err(Invalid("message content must be a string, null or array")),
            }
            if assistant {
                for call in m.calls() {
                    let name = call.function.name.as_str();
                    if let Some(id) = call.id.as_deref().filter(|s| !s.is_empty()) {
                        names.insert(id, name);
                    }
                    block(TOOL_START, &call.function.json()?, name);
                }
                if emitted {
                    emit(EOS, "");
                }
            }
        }
        if at == messages.len() {
            emit(MSG_SYSTEM, "");
            emit(TEXT_START, &effort);
            emit(END_MESSAGE, "");
        }
        if let Some(s) = prefix {
            emit(MSG_MODEL, "");
            emit(TEXT_START, s);
        }
        Ok(())
    }

    /// Structural tag for a constrained decoding backend. Required/named
    /// tools do not force a JSON response or an invocation grammar.
    pub fn json_constraint(&self) -> Result<Option<Value>> {
        let schema = match self.response_format["type"].as_str() {
            Some("json_object") => json!({"type":"object"}),
            Some("json_schema") => self.response_format["json_schema"]["schema"].clone(),
            _ => return Ok(None),
        };
        if self.tools.as_ref().is_some_and(|t| !t.is_empty())
            && matches!(self.choice()?, Choice::Named(_) | Choice::Required)
        {
            return Ok(None);
        }
        if !schema.is_object() {
            return Err(Invalid("expected response JSON schema"));
        }
        let token = |id: u32| json!({"type":"token","token":id});
        let mut elements = Vec::new();
        match self.continuation_prefix() {
            Some("") => {}
            Some(_) => {
                return Err(Invalid(
                    "JSON responses cannot continue a nonempty assistant message",
                ));
            }
            None => {
                let excludes = [
                    PAD,
                    MSG_USER,
                    MSG_SYSTEM,
                    MSG_TOOL,
                    IMAGE,
                    XML,
                    MSG_MODEL,
                    TEXT_START,
                    THINK_START,
                    TOOL_START,
                    TOOL_TEXT,
                    TOOL_ERROR,
                    EOS,
                    END_MESSAGE,
                ]
                .map(|id| spelling(id).unwrap());
                let free_text = json!({
                    "type": "any_text", "excludes": excludes, "max_tokens": null, "max_chars": null
                });
                elements.push(json!({
                    "type": "star",
                    "content": {
                        "type": "sequence",
                        "elements": [token(MSG_MODEL), token(THINK_START), free_text, token(END_MESSAGE)]
                    }
                }));
                elements.extend([token(MSG_MODEL), token(TEXT_START)]);
            }
        }
        elements.push(json!({
            "type": "json_schema", "json_schema": schema, "style": "json",
            "any_order": false, "max_whitespace_cnt": null, "excludes": []
        }));
        elements.push(token(END_MESSAGE));
        Ok(Some(
            json!({"type":"structural_tag","format":{"type":"sequence","elements":elements}}),
        ))
    }
}

pub struct InklingChatRenderer<'a> {
    tokenizer: &'a InklingTokenizer,
}

impl<'a> InklingChatRenderer<'a> {
    pub fn new(tokenizer: &'a InklingTokenizer) -> Self {
        Self { tokenizer }
    }

    pub fn render(&self, chat: &Chat) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        chat.visit(|id, text| {
            ids.push(id);
            if !text.is_empty() {
                self.tokenizer.encode_into(text, &mut ids);
            }
        })?;
        Ok(ids)
    }
}
