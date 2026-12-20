use ptx_text::{
    Chat, InklingStreamParser, ParserState, count_reasoning_tokens, is_reasoning_end, tokens::*,
};
use serde_json::{Value, json};

fn request(value: Value) -> Chat {
    serde_json::from_value(value).unwrap()
}

fn typed_tool() -> Chat {
    request(
        json!({"messages":[], "tools":[{"type":"function","function":{
            "name":"f","parameters":{"type":"object","properties":{
                "n":{"type":"integer"}, "s":{"type":"string"},
                "seq":{"type":"array","items":{"type":"integer"}}
            }}
        }}]}),
    )
}

#[test]
fn stringified_arguments_use_schema_on_complete_fallback() {
    let chat = typed_tool();
    let text = r#"<|content_invoke_tool_json|>{"name":"f","args":"{\"n\":\"42\"}"}<|end_message|>"#;
    let complete = InklingStreamParser::new(&chat, &[]).parse_complete(text);
    assert_eq!(complete.tool_calls[0].function.arguments, r#"{"n": 42}"#);
    // The incremental converter cannot publish an object span for a string.
    let mut parser = InklingStreamParser::new(&chat, &[]);
    let streamed = parser.push(text);
    assert_eq!(streamed.tool_calls[0].function.name.as_deref(), Some("f"));
    assert!(streamed.tool_calls[0].function.arguments.is_empty());
    assert!(parser.finish().is_empty());
}

#[test]
fn only_unquoted_braces_close_the_arguments_object() {
    for args in [
        r#"{"a":1]]}"#,
        r#"{"a":[1}"#,
        r#"{"nested":{"a":"}\"{", "b":1]]}}"#,
    ] {
        let text =
            format!(r#"<|content_invoke_tool_json|>{{"name":"f","args":{args}<|end_message|>"#);
        let batch = InklingStreamParser::default().parse_complete(&text);
        assert_eq!(batch.tool_calls[0].function.arguments, args);
        let mut parser = InklingStreamParser::default();
        let mut actual = String::new();
        for c in text.chars() {
            for call in parser.push(c.encode_utf8(&mut [0; 4])).tool_calls {
                actual.push_str(&call.function.arguments);
            }
        }
        assert!(parser.finish().is_empty());
        assert_eq!(actual, args);
    }
}

#[test]
fn late_name_rechecks_the_open_prefix_with_the_tool_schema() {
    let chat = typed_tool();
    let mut parser = InklingStreamParser::new(&chat, &[]);
    let start = parser.push(r#"<|content_invoke_tool_json|>{"args":{"name":"f""#);
    assert_eq!(start.tool_calls[0].function.name.as_deref(), Some("f"));
    assert!(start.tool_calls[0].function.arguments.is_empty());
    assert_eq!(
        parser.push(",").tool_calls[0].function.arguments,
        r#"{"name":"#
    );
    assert_eq!(
        parser.push(r#""n":"42","s":"hello"#).tool_calls[0]
            .function
            .arguments,
        r#""f","n":"42","s":"hello"#
    );
    assert!(parser.push(r#""}}<|end_message|>"#).is_empty());
    let batch = InklingStreamParser::new(&chat, &[]).parse_complete(
        r#"<|content_invoke_tool_json|>{"args":{"name":"f","n":"42","s":"hello"}}<|end_message|>"#,
    );
    assert_eq!(
        batch.tool_calls[0].function.arguments,
        r#"{"name": "f", "n": 42, "s": "hello"}"#
    );
}

#[test]
fn complete_indices_count_accepted_calls_and_stream_indices_count_blocks() {
    let text = concat!(
        r#"<|content_invoke_tool_json|>{"bad":1}<|end_message|>"#,
        r#"<|content_invoke_tool_json|>{"name":"f","args":{"b":"ok"}}<|end_message|>"#,
        r#"<|content_invoke_tool_json|>{"name":""}<|end_message|>"#,
        r#"<|content_invoke_tool_json|>{"name":"g"}<|end_message|>"#,
    );
    let batch = InklingStreamParser::default().parse_complete(text);
    let mut parser = InklingStreamParser::default();
    let stream = parser.push(text);
    for (result, indices) in [(batch, [0, 1]), (stream, [1, 3])] {
        assert_eq!(result.tool_calls.len(), 2);
        for (call, (name, index)) in result
            .tool_calls
            .iter()
            .zip(["f", "g"].into_iter().zip(indices))
        {
            assert_eq!(call.function.name.as_deref(), Some(name));
            assert_eq!(call.index, index);
        }
    }
    assert_eq!(parser.history_tool_call_count(), 2);
}

#[test]
fn integer_coercion_preserves_all_decimal_digits() {
    let chat = typed_tool();
    for digits in [
        "10000000000000000000000",
        "10000000000000000000001",
        "18446744073709551616",
        "-9223372036854775809",
        "-12345678901234567890123456789012345678901234567890",
    ] {
        let text = format!(
            r#"<|content_invoke_tool_json|>{{"name":"f","args":{{"n":"{digits}"}}}}<|end_message|>"#
        );
        let expected = format!(r#"{{"n": {digits}}}"#);
        let batch = InklingStreamParser::new(&chat, &[]).parse_complete(&text);
        assert_eq!(batch.tool_calls[0].function.arguments, expected);
        let mut parser = InklingStreamParser::new(&chat, &[]);
        assert_eq!(
            parser.push(&text).tool_calls[0].function.arguments,
            expected
        );
        assert!(parser.finish().is_empty());
    }
    let text = r#"<|content_invoke_tool_json|>{"name":"f","args":{"seq":[" +00010000000000000000000_001 ", "-000"],"s":"10000000000000000000001"}}<|end_message|>"#;
    let batch = InklingStreamParser::new(&chat, &[]).parse_complete(text);
    assert_eq!(
        batch.tool_calls[0].function.arguments,
        r#"{"seq": [10000000000000000000001, 0], "s": "10000000000000000000001"}"#
    );
}

#[test]
fn decimal_conversion_obeys_the_reference_digit_limit() {
    let chat = typed_tool();
    for length in [4300, 4301] {
        let digits = "9".repeat(length);
        let raw = format!(r#"{{"n":"{digits}"}}"#);
        let text =
            format!(r#"<|content_invoke_tool_json|>{{"name":"f","args":{raw}}}<|end_message|>"#);
        let expected = if length == 4300 {
            format!(r#"{{"n": {digits}}}"#)
        } else {
            raw
        };
        let parsed = InklingStreamParser::new(&chat, &[]).parse_complete(&text);
        assert_eq!(parsed.tool_calls[0].function.arguments, expected);
    }
}

#[test]
fn prompt_scanning_counts_only_payload_and_respects_turn_boundaries() {
    use ParserState::*;
    assert_eq!(ParserState::from_prompt(&[]), Header);
    assert_eq!(
        ParserState::from_prompt(&[MSG_MODEL, THINK_START, 42]),
        Reasoning
    );
    assert_eq!(ParserState::from_prompt(&[TEXT_START, 42]), Content);
    for boundary in [
        MSG_MODEL,
        END_MESSAGE,
        EOS,
        TOOL_START,
        TOOL_TEXT,
        TOOL_ERROR,
    ] {
        assert_eq!(
            ParserState::from_prompt(&[THINK_START, 123, boundary, 456]),
            Header
        );
    }
    assert_eq!(
        count_reasoning_tokens(&[
            THINK_START,
            1,
            THINK_START,
            2,
            END_MESSAGE,
            3,
            THINK_START,
            4,
            EOS,
            5
        ]),
        3
    );
    assert!(is_reasoning_end(&[TEXT_START, 3, END_MESSAGE]));
    assert!(is_reasoning_end(&[
        MSG_MODEL,
        THINK_START,
        42,
        END_MESSAGE,
        TEXT_START,
        3
    ]));
    assert!(!is_reasoning_end(&[MSG_MODEL, TEXT_START, 3, EOS]));
    assert!(!is_reasoning_end(&[
        MSG_MODEL, TEXT_START, MSG_USER, TEXT_START
    ]));
    assert!(!is_reasoning_end(&[MSG_MODEL, THINK_START, 3, END_MESSAGE]));
}

#[test]
fn split_markers_at_every_character_boundary() {
    let text = concat!(
        "<|message_model|><|content_thinking|>분석 \n<|end_message|>",
        "<|message_model|>ignored<|content_invoke_tool_json|>",
        r#"{"name":"f","args":{"q":"💡\"}","n":2}}"#,
        "<|end_message|><|message_model|><|content_text|>ok<|end_message|><|content_model_end_sampling|>"
    );
    for i in text.char_indices().map(|(i, _)| i).chain([text.len()]) {
        let mut parser = InklingStreamParser::default();
        let (left, right) = text.split_at(i);
        let (mut content, mut reasoning, mut args) = (String::new(), String::new(), String::new());
        let mut named = 0;
        for delta in [parser.push(left), parser.push(right), parser.finish()] {
            content.push_str(&delta.content);
            reasoning.push_str(&delta.reasoning_content);
            for call in delta.tool_calls {
                assert_eq!(call.index, 0);
                if let Some(name) = call.function.name {
                    named += 1;
                    assert_eq!(name, "f");
                    assert!(call.id.is_some());
                    assert_eq!(call.kind, Some("function"));
                } else {
                    assert!(call.id.is_none() && call.kind.is_none());
                }
                args.push_str(&call.function.arguments);
            }
        }
        assert_eq!(content, "ok", "split {i}");
        assert_eq!(reasoning, "분석");
        assert_eq!(args, r#"{"q":"💡\"}","n":2}"#);
        assert_eq!(named, 1);
        assert_eq!(parser.state(), ParserState::Content);
        assert!(parser.finish().is_empty());
    }
}

#[test]
fn headers_reasoning_and_literal_prefix_at_eof() {
    let mut p = InklingStreamParser::default();
    assert!(p.push("<|message_model|>a<|message_model|>b").is_empty());
    assert_eq!(p.push("<|end_message|>").content, "b");
    assert_eq!(p.push("<|content_thinking|>a \t").reasoning_content, "a");
    assert!(p.push("<|end_message|>").is_empty());
    assert!(!p.reasoning_ended());
    assert_eq!(p.push("<|content_thinking|>b\n").reasoning_content, " \tb");
    assert_eq!(
        p.push("<|end_message|><|content_tool_error|>oops<|cont")
            .content,
        "oops"
    );
    assert!(p.reasoning_ended());
    assert_eq!(p.finish().content, "<|cont");
    let mut header = InklingStreamParser::default();
    assert!(header.push("raw<|mess").is_empty());
    assert_eq!(header.finish().content, "raw<|mess");
}

#[test]
fn arguments_are_incremental_and_indexed_independently_of_history() {
    let chat = request(
        json!({"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"old"}}]}]}),
    );
    let mut p = InklingStreamParser::new(&chat, &[]);
    assert!(p.push("<|content_text|>  <|content_invoke_").is_empty());
    let first = p.push(r#"tool_json|>{"name":"one","args":{"x": 123"#);
    assert!(first.content.is_empty());
    assert_eq!(first.tool_calls[0].index, 0);
    assert_eq!(first.tool_calls[0].function.arguments, r#"{"x": "#);
    assert!(p.push("45, \"s\"").is_empty());
    let next = p.push(": \"hello");
    assert_eq!(
        next.tool_calls[0].function.arguments,
        "12345, \"s\": \"hello"
    );
    assert!(p.push("\"}}").is_empty());
    let last =
        p.push(r#"<|end_message|><|content_invoke_tool_json|>{"name":"two"}<|end_message|>tail"#);
    assert_eq!(last.tool_calls.len(), 2);
    assert_eq!(last.tool_calls[0].function.arguments, "\"}");
    assert_eq!(last.tool_calls[1].index, 1);
    assert_ne!(first.tool_calls[0].id, last.tool_calls[1].id);
    assert_eq!(last.tool_calls[1].function.arguments, "{}");
    assert!(last.content.is_empty());
    assert_eq!(p.finish().content, "tail");
    assert_eq!(p.history_tool_call_count(), 3);
}

#[test]
fn typed_arguments_hold_strings_and_recurse_in_batch() {
    let chat = request(
        json!({"messages":[], "tools":[{"function":{"name":"f","parameters":{"properties":{
            "n":{"anyOf":[{"type":"string"},{"type":"integer"}]},
            "flag":{"type":"boolean"}, "missing":{"type":["null","string"]},
            "list":{"type":"array","items":{"type":"number"}},
            "nested":{"properties":{"v":{"type":"object"}}}
        }}}}]}),
    );
    let mut p = InklingStreamParser::new(&chat, &[]);
    let open = p.push(r#"<|content_invoke_tool_json|>{"name":"f","args":{"n":"4"#);
    assert_eq!(open.tool_calls[0].function.arguments, r#"{"n":"#);
    assert!(p.push("2\"").is_empty());
    assert_eq!(
        p.push("}}<|end_message|>").tool_calls[0].function.arguments,
        " 42}"
    );
    let batch = InklingStreamParser::new(&chat, &[]).parse_complete(
        r#"<|content_invoke_tool_json|>{"name":"f","args":{"n":"42","flag":"TRUE","missing":"null","list":["1.5","2"],"nested":{"v":"{\"k\":3}"}}}"#
    );
    assert_eq!(
        batch.tool_calls[0].function.arguments,
        r#"{"n": 42, "flag": true, "missing": null, "list": [1.5, 2], "nested": {"v": {"k": 3}}}"#
    );
}

#[test]
fn incomplete_calls_and_json_name_recovery() {
    let mut p = InklingStreamParser::default();
    let d = p.push(r#"<|content_invoke_tool_json|>{"name":"f","args":{"a":[1,2"#);
    assert_eq!(d.tool_calls[0].function.arguments, r#"{"a":"#);
    assert_eq!(p.finish().tool_calls[0].function.arguments, "[1,2");
    for (fields, expected) in [
        (
            json!({"args":{"a":1},"arguments":{},"parameters":{}}),
            r#"{"a": 1}"#,
        ),
        (
            json!({"arguments":"{}","parameters":{"ignored":true}}),
            "{}",
        ),
        (json!({"parameters":{"b":2}}), r#"{"b": 2}"#),
    ] {
        let text = format!(
            r#"<|content_invoke_tool_json|>{{"n\u0061me":"f",{}"#,
            &fields.to_string()[1..]
        );
        let d = InklingStreamParser::default().parse_complete(&text);
        assert_eq!(d.tool_calls[0].function.name.as_deref(), Some("f"));
        assert_eq!(d.tool_calls[0].function.arguments, expected);
    }
}

#[test]
fn json_response_grammar_and_continuation() {
    let mut chat = request(json!({
        "messages":[{"role":"assistant","content":""}],
        "response_format":{"type":"json_object"}
    }));
    let tag = chat.json_constraint().unwrap().unwrap();
    let seq = &tag["format"]["elements"];
    assert_eq!(seq[0]["type"], "star");
    assert_eq!(seq[0]["content"]["elements"][1]["token"], THINK_START);
    assert_eq!(
        seq[0]["content"]["elements"][2]["excludes"]
            .as_array()
            .unwrap()
            .len(),
        14
    );
    assert_eq!(seq[1]["token"], MSG_MODEL);
    assert_eq!(seq[2]["token"], TEXT_START);
    assert_eq!(seq[3]["json_schema"], json!({"type":"object"}));
    assert_eq!(seq[4]["token"], END_MESSAGE);
    chat.continue_final_message = true;
    let tag = chat.json_constraint().unwrap().unwrap();
    assert_eq!(tag["format"]["elements"].as_array().unwrap().len(), 2);
    assert_eq!(
        InklingStreamParser::new(&chat, &[]).state(),
        ParserState::Content
    );
    chat.messages[0].content = json!("prefix");
    assert!(chat.json_constraint().is_err());
    chat.tools = Some(serde_json::from_value(json!([{"function":{"name":"f"}}])).unwrap());
    chat.tool_choice = json!("required");
    assert!(chat.json_constraint().unwrap().is_none());
}
