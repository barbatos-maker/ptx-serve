//! Inkling's two compact JSON dialects, plus Python json.dumps for
//! reserialized (schema-corrected) output arguments.
use serde_json::Value;
use std::{borrow::Cow, fmt::Write};

/// str.strip / str.rstrip include the four ASCII information separators.
pub(crate) fn whitespace(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\x1c'..='\x1f')
}

/// Python int() and float() also accept decimal digits from other scripts
/// and underscores *between* digits. Leave syntax checking to FromStr.
pub(crate) fn numeric_text(s: &str) -> Cow<'_, str> {
    let s = s.trim();
    if s.is_ascii() && !s.contains('_') {
        return Cow::Borrowed(s);
    }
    // Unicode 15 decimal zeroes in the reference Python 3.12 unicodedata.
    // Every Nd block enumerates ten consecutive code points in order.
    const ZEROES: &[u32] = &[
        0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66, 0xde6,
        0xe50, 0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90,
        0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0,
        0xff10, 0x104a0, 0x10d30, 0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0,
        0x11650, 0x116c0, 0x11730, 0x118e0, 0x11950, 0x11c50, 0x11d50, 0x11da0, 0x11f50, 0x16a60,
        0x16ac0, 0x16b50, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e4f0,
        0x1e950, 0x1fbf0,
    ];
    let mut result = String::with_capacity(s.len());
    let mut separator = false;
    for c in s.chars() {
        let c = if c.is_ascii() {
            c
        } else {
            let n = c as u32;
            let i = ZEROES.partition_point(|&z| z <= n);
            if i == 0 || n - ZEROES[i - 1] >= 10 {
                return Cow::Borrowed(s);
            }
            char::from(b'0' + (n - ZEROES[i - 1]) as u8)
        };
        if separator && !c.is_ascii_digit() {
            return Cow::Borrowed(s);
        }
        separator = c == '_';
        if !separator {
            result.push(c);
        } else if !result.as_bytes().last().is_some_and(u8::is_ascii_digit) {
            return Cow::Borrowed(s);
        }
    }
    if separator {
        Cow::Borrowed(s)
    } else {
        Cow::Owned(result)
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Style {
    Declaration,
    Arguments,
    Python,
}

pub(crate) fn dumps(value: &Value, style: Style) -> String {
    let mut result = String::new();
    append(&mut result, value, style, style != Style::Python);
    result
}

fn append(out: &mut String, value: &Value, style: Style, sort: bool) {
    let (comma, colon) = if style == Style::Python {
        (", ", ": ")
    } else {
        (",", ":")
    };
    let recurse = style == Style::Declaration;
    match value {
        Value::Object(fields) => {
            let mut entries: Vec<_> = fields.iter().collect();
            if sort {
                entries.sort_unstable_by_key(|(k, _)| *k);
            }
            out.push('{');
            for (i, (key, field)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(comma);
                }
                out.push_str(&quote(key));
                out.push_str(colon);
                append(out, field, style, recurse);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(comma);
                }
                append(out, item, style, recurse);
            }
            out.push(']');
        }
        Value::Number(n) if n.is_f64() => {
            // serde_json with float_roundtrip promotes -0 and integers
            // outside i64::MIN..=u64::MAX to a finite binary64.
            let mut buffer = ryu::Buffer::new();
            let repr = buffer.format_finite(n.as_f64().unwrap());
            // Ryu uses decimal form exactly for -5 <= exponent < 16.
            if let Some((mantissa, exponent)) = repr.split_once('e') {
                out.push_str(mantissa);
                out.push('e');
                if style == Style::Python {
                    write!(out, "{:+03}", exponent.parse::<i32>().unwrap()).unwrap();
                } else {
                    if style == Style::Declaration && !exponent.starts_with('-') {
                        out.push('+');
                    }
                    out.push_str(exponent);
                }
            } else if style == Style::Python
                && let Some(digits) = repr.trim_start_matches('-').strip_prefix("0.0000")
            {
                if repr.starts_with('-') {
                    out.push('-');
                }
                out.push_str(&digits[..1]);
                if digits.len() > 1 {
                    out.push('.');
                    out.push_str(&digits[1..]);
                }
                out.push_str("e-05");
            } else {
                out.push_str(repr);
            }
        }
        _ => out.push_str(&value.to_string()),
    }
}

pub(crate) fn quote(s: &str) -> String {
    serde_json::to_string(s).expect("strings always serialize")
}

/// json.dumps(name) in the named-choice instruction uses ensure_ascii=True.
pub(crate) fn ascii_quote(s: &str) -> String {
    let mut out = String::new();
    for c in quote(s).encode_utf16() {
        if c < 127 {
            out.push(c as u8 as char);
        } else {
            write!(&mut out, r"\u{c:04x}").unwrap();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_order_and_float_dialects() {
        let v: Value = serde_json::from_str(concat!(
            r#"{"z":{"z":1e16,"a":1e-5},"a":[-0,1e-6,1e15,"#,
            "-9223372036854775808,18446744073709551615,18446744073709551616]}",
        ))
        .unwrap();
        assert_eq!(
            dumps(&v, Style::Declaration),
            concat!(
                r#"{"a":[-0.0,1e-6,1000000000000000.0,-9223372036854775808,"#,
                r#"18446744073709551615,1.8446744073709552e+19],"z":{"a":0.00001,"z":1e+16}}"#,
            )
        );
        assert_eq!(dumps(&v["z"], Style::Python), r#"{"z": 1e+16, "a": 1e-05}"#);
        assert!(dumps(&v, Style::Arguments).ends_with(r#""z":{"z":1e16,"a":0.00001}}"#));
        assert_eq!(ascii_quote("😃\"\x7f"), r#""\ud83d\ude03\"\u007f""#);
    }
}
