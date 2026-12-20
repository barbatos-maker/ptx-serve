//! The streaming converter uses the *declared* string keys. Type coercion
//! only applies once a complete arguments object is available.
use crate::json::{Style, dumps, numeric_text, quote, whitespace};
use serde_json::{Map, Value};

type Object = Map<String, Value>;

fn types(schema: &Value) -> Vec<&str> {
    let mut out = Vec::new();
    match &schema["type"] {
        Value::String(s) => out.push(s.as_str()),
        Value::Array(list) => out.extend(list.iter().filter_map(Value::as_str)),
        _ => {}
    }
    if let Some(choices) = schema["enum"].as_array() {
        for choice in choices {
            out.push(match choice {
                Value::String(_) => "string",
                Value::Bool(_) => "boolean",
                Value::Number(n) if n.is_f64() => "number",
                Value::Number(_) => "integer",
                Value::Null => "null",
                Value::Array(_) => "array",
                Value::Object(_) => "object",
            });
        }
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        if let Some(choices) = schema[key].as_array() {
            out.extend(choices.iter().flat_map(types));
        }
    }
    if out.is_empty() {
        out.push("string");
    }
    out
}

pub(crate) fn can_stream(properties: Option<&Object>, key: &str) -> bool {
    properties.is_none_or(|props| {
        props.is_empty()
            || props
                .get(key)
                .is_some_and(|s| types(s).iter().all(|&t| t == "string"))
    })
}

fn normalize(t: &str) -> &str {
    match t {
        "str" | "text" | "varchar" | "char" | "enum" => "string",
        "int" | "int32" | "int64" | "uint" | "uint32" | "uint64" | "long" | "short"
        | "unsigned" => "integer",
        "float" | "float32" | "float64" | "double" => "number",
        "bool" => "boolean",
        "dict" => "object",
        "arr" | "list" | "sequence" => "array",
        _ => t,
    }
}

// sys.get_int_max_str_digits() in the CT211 Python 3.12 reference.
const PYTHON_INT_MAX_DIGITS: usize = 4300;

// Keep signed decimal strings as validated JSON digits. Passing a wide
// integer through serde_json::Value would round it to a binary64.
fn decimal_integer(text: &str) -> Option<String> {
    let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
    if !(1..=PYTHON_INT_MAX_DIGITS).contains(&digits.len())
        || !digits.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let digits = digits.trim_start_matches('0');
    Some(if digits.is_empty() {
        "0".into()
    } else if text.starts_with('-') {
        format!("-{digits}")
    } else {
        digits.to_owned()
    })
}

/// Return a JSON fragment so even a coerced integer inside an array can
/// reach the output without a fixed-width numeric intermediate.
pub(crate) fn coerce_scalar(s: &str, schema: &Value) -> String {
    let allowed = types(schema)
        .into_iter()
        .map(|t| t.trim().to_ascii_lowercase())
        .collect::<Vec<_>>();
    let has = |kind| allowed.iter().any(|t| normalize(t) == kind);
    if has("null") && s.eq_ignore_ascii_case("null") {
        return "null".into();
    }
    if has("integer") || has("number") {
        let trimmed = numeric_text(s);
        if let Some(integer) = decimal_integer(&trimmed) {
            return integer;
        }
        if has("number")
            && let Ok(n) = trimmed.parse::<f64>()
            && n.is_finite()
        {
            if n.fract() == 0.0 {
                return if n == 0.0 {
                    "0".into()
                } else {
                    format!("{n:.0}")
                };
            }
            return dumps(&Value::from(n), Style::Python);
        }
    }
    if has("boolean") {
        let trimmed = s.trim_matches(whitespace);
        if trimmed.eq_ignore_ascii_case("true") || trimmed == "1" {
            return "true".into();
        }
        if trimmed.eq_ignore_ascii_case("false") || trimmed == "0" {
            return "false".into();
        }
    }
    if (has("object") || has("array") || !has("string"))
        && let Ok(value) = serde_json::from_str(s)
    {
        return dumps(&value, Style::Python);
    }
    quote(s)
}

fn write_value(out: &mut String, value: &Value, schema: &Value) -> bool {
    match value {
        Value::Object(obj) if let Some(props) = schema["properties"].as_object() => {
            write_object(out, obj, props)
        }
        Value::Array(arr) if schema["items"].is_object() => {
            let mut changed = false;
            out.push('[');
            for (i, v) in arr.iter().enumerate() {
                if i != 0 {
                    out.push_str(", ");
                }
                changed |= write_value(out, v, &schema["items"]);
            }
            out.push(']');
            changed
        }
        Value::Object(_) | Value::Array(_) => {
            out.push_str(&dumps(value, Style::Python));
            false
        }
        _ => {
            let original = dumps(value, Style::Python);
            let fixed = coerce_scalar(value.as_str().unwrap_or(&original), schema);
            out.push_str(&fixed);
            fixed != original
        }
    }
}

fn write_object(out: &mut String, obj: &Object, props: &Object) -> bool {
    let mut changed = false;
    out.push('{');
    for (i, (key, v)) in obj.iter().enumerate() {
        if i != 0 {
            out.push_str(", ");
        }
        out.push_str(&quote(key));
        out.push_str(": ");
        if let Some(schema @ Value::Object(_)) = props.get(key) {
            changed |= write_value(out, v, schema);
        } else {
            out.push_str(&dumps(v, Style::Python));
        }
    }
    out.push('}');
    changed
}

pub(super) fn corrected(args: &str, props: Option<&Object>) -> Option<String> {
    let props = props.filter(|p| !p.is_empty())?;
    let parsed: Value = serde_json::from_str(args).ok()?;
    let mut out = String::with_capacity(args.len());
    // If nothing changed, retain the model's original whitespace verbatim.
    write_object(&mut out, parsed.as_object()?, props).then_some(out)
}
