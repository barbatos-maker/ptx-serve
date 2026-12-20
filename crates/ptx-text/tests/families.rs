//! Protocol invariants that need neither a checkpoint nor an external runtime.
use ptx_text::{Ministral3StreamParser, NemoChonkChatRenderer, Qwen4StreamParser};
use serde_json::{Value, json};

fn tools() -> Value {
    json!({"tools":[{"type":"function","function":{"name":"f","parameters":{
        "type":"object","properties":{"s":{"type":"string"},"n":{"type":"integer","minimum":1}},
        "required":["n"],"additionalProperties":false
    }}}]})
}

#[test]
fn qwen_effort_and_reasoning_boundaries() {
    for invalid in [
        json!({"reasoning_effort":"max"}),
        json!({"enable_thinking":"false"}),
        json!({"thinking":false,"reasoning_effort":"low"}),
        json!({"enable_thinking":true,"reasoning_effort":"none"}),
    ] {
        assert!(Qwen4StreamParser::new(&invalid).is_err());
    }
    let mut p = Qwen4StreamParser::new(&json!({"chat_template_kwargs":{
        "thinking":false,"enable_thinking":true
    }}))
    .unwrap();
    assert!(p.reasoning_ended());
    assert_eq!(
        p.push("a</think></think><function=x>").content,
        "a<function=x>"
    );
    assert!(p.finish().is_empty());

    let mut p = Qwen4StreamParser::new(&json!({})).unwrap();
    assert_eq!(p.push("<think>x  \n</th").reasoning_content, "x  \n");
    assert!(!p.reasoning_ended());
    assert_eq!(p.push("ink>💡<tool").content, "💡");
    assert!(p.reasoning_ended());
    assert_eq!(p.finish().content, "<tool");
    assert!(p.finish().is_empty());
}

#[test]
fn qwen_argument_types_and_repeated_keys() {
    let request = json!({"tools":[{"function":{"name":"f","parameters":{"properties":{
        "s":{"type":"string"},"n":{"type":"int64"},"b":{"enum":[true,false]},
        "nullable":{"anyOf":[{"type":"null"},{"type":"string"}]},
        "a":{"type":"list"},"o":{"type":"object"},"f":{"oneOf":[{"type":"float32"}]}
    }}}}]});
    let body = concat!(
        "<tool_call>\n<function=f>\n",
        "<parameter=s>old</parameter><parameter=n>４_２</parameter>",
        "<parameter=s>\n75001\n</parameter><parameter=b> 1 </parameter>",
        "<parameter=nullable>NULL</parameter><parameter=a>[1, \"x\"]</parameter>",
        "<parameter=o>{\"a\":1}</parameter><parameter=f>1.25</parameter>",
        "<parameter=other>001</parameter></function>\n</tool_call>"
    );
    let d = Qwen4StreamParser::new(&request)
        .unwrap()
        .parse_complete(body);
    assert_eq!(
        d.tool_calls[0].function.arguments,
        r#"{"s": "75001", "n": 42, "b": true, "nullable": null, "a": [1, "x"], "o": {"a": 1}, "f": 1.25, "other": "001"}"#
    );
}

#[test]
fn qwen_split_at_every_utf8_boundary() {
    let text = concat!(
        "reason<tool_call><function=f>\n<parameter=s>\na < b, 🐙\n</parameter>",
        "<parameter=n>42</parameter></function></tool_call>ok"
    );
    let request = tools();
    for (i, _) in text.char_indices() {
        let mut p = Qwen4StreamParser::new(&request).unwrap();
        let mut args = String::new();
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut names = Vec::new();
        for d in [p.push(&text[..i]), p.push(&text[i..]), p.finish()] {
            content += &d.content;
            reasoning += &d.reasoning_content;
            for call in d.tool_calls {
                assert_eq!(call.index, 0);
                assert_eq!(call.id.is_some(), call.function.name.is_some());
                names.extend(call.function.name);
                args += &call.function.arguments;
            }
        }
        assert_eq!(content, "ok", "split {i}");
        assert_eq!(reasoning, "reason");
        assert_eq!(names, ["f"]);
        assert_eq!(args, r#"{"s": "a < b, 🐙", "n": 42}"#);
    }
}

#[test]
fn qwen_parameter_delimiters_do_not_leak_into_arguments() {
    for (body, expected) in [
        (
            "<parameter=s>hello< parameter = n >42</parameter>",
            r#"{"s": "hello", "n ": "42"}"#,
        ),
        ("<parameter=>abc</parameter>", r#"{"": "abc"}"#),
        ("< parameter = s >ok< / parameter >", r#"{"s ": "ok"}"#),
        (
            "<parameter=>first<\tparameter\n= next>둘째< /\tparameter >",
            r#"{"": "first", "next": "둘째"}"#,
        ),
        (
            "<parameter=s>a < b > c < paramX < / param </parameter>",
            r#"{"s": "a < b > c < paramX < / param "}"#,
        ),
    ] {
        let text = format!("<tool_call><function=f>{body}</function></tool_call>");
        for (split, _) in text.char_indices() {
            let mut p = Qwen4StreamParser::new(&json!({})).unwrap();
            let mut args = String::new();
            for d in [p.push(&text[..split]), p.push(&text[split..]), p.finish()] {
                for c in d.tool_calls {
                    args += &c.function.arguments;
                    assert!(
                        expected.starts_with(&args),
                        "{body} split {split} leaked {args:?}"
                    );
                }
            }
            assert_eq!(args, expected, "{body} split {split}");
        }
    }
}

#[test]
fn qwen_empty_parameter_waits_for_its_close() {
    for (req, prefix, rest) in [
        (json!({}), r#"{"": "abc"#, r#""}"#),
        (tools(), r#"{"": "#, r#""abc"}"#),
    ] {
        let mut p = Qwen4StreamParser::new(&req).unwrap();
        let start = p.push("<tool_call><function=f><parameter=");
        assert_eq!(start.tool_calls[0].function.name.as_deref(), Some("f"));
        assert!(p.push(">abc</param").is_empty());
        assert_eq!(p.push("eter>").tool_calls[0].function.arguments, prefix);
        assert_eq!(
            p.push("</function></tool_call>").tool_calls[0]
                .function
                .arguments,
            rest
        );
        assert!(p.finish().is_empty());
    }
}

#[test]
fn qwen_vllm_replay_keeps_speculation_out_of_serving() {
    let a = "<tool_call><function=f><parameter=s>hello< ";
    let b = "parameter = n >42</parameter></function></tool_call>";
    let mut serving = Qwen4StreamParser::new(&json!({})).unwrap();
    let mut replay = Qwen4StreamParser::for_vllm_replay(&json!({})).unwrap();
    let first = serving.push(a);
    let second = serving.push(b);
    assert_eq!(first.tool_calls[0].function.arguments, r#"{"s": "hello"#);
    assert_eq!(second.tool_calls[0].function.arguments, r#"", "n ": "42"}"#);
    assert_eq!(
        replay.push(a).tool_calls[0].function.arguments,
        r#"{"s": "hello< "#
    );
    assert!(replay.push(b).is_empty());

    // Only the current call can be affected by a speculative prefix.
    let next = "<tool_call><function=f><parameter=s>ok</parameter></function></tool_call>";
    for p in [&mut serving, &mut replay] {
        let d = p.push(next);
        assert_eq!(d.tool_calls[0].index, 1);
        assert_eq!(d.tool_calls[0].function.arguments, r#"{"s": "ok"}"#);
        assert!(p.finish().is_empty());
    }
}

#[test]
fn v15_first_user_settings_and_turns() {
    let req = json!({"messages":[
        {"role":"system","content":"S"},
        {"role":"user","content":"hello"},
        {"role":"user","content":[{"type":"text","text":"A"},{"type":"text","text":"B"}]},
        {"role":"assistant","content":"one  "},{"role":"assistant","content":"two   "},
        {"role":"user","content":"again"}
    ]});
    assert_eq!(
        NemoChonkChatRenderer::render_text(&req).unwrap(),
        concat!(
            "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]",
            "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]",
            "[INST]hello\n\nAB[/INST]one  \n\ntwo</s>[INST]again[/INST]"
        )
    );
    for req in [
        json!({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"off"}),
        json!({"messages":[{"role":"developer","content":"S"}]}),
        json!({"messages":[{"role":"system","content":[{"type":"thinking","thinking":"x"}]}]}),
        json!({"messages":[{"role":"user","content":[{"type":"audio"}]}]}),
    ] {
        assert!(NemoChonkChatRenderer::render_text(&req).is_err());
    }
}

#[test]
fn ministral_continuations_exclude_the_prefill_from_deltas() {
    for (content, prefix, generated, expected) in [
        ("", "[THINK]why", " more[/THINK]ok", "ok"),
        ("yes", "[THINK]why[/THINK]yes", " please", " please"),
    ] {
        let req = json!({"continue_final_message":true,"messages":[{"role":"user","content":"Hi"},
            {"role":"assistant","reasoning_content":"why","content":content}]});
        assert!(
            NemoChonkChatRenderer::render_text(&req)
                .unwrap()
                .ends_with(prefix)
        );
        let mut p = Ministral3StreamParser::new(&req).unwrap();
        let d = p.push(generated).unwrap();
        assert_eq!(d.content, expected);
        assert_eq!(
            d.reasoning_content,
            if content.is_empty() { " more" } else { "" }
        );
        p.finish().unwrap();
        assert_eq!(p.finish_reason(), Some("stop"));
    }
}

#[test]
fn ministral_continuation_uses_rendered_assistant_parts() {
    for mode in [json!(true), json!("content")] {
        for (text, suffix) in [("yes", " please"), ("", "please")] {
            let req = json!({
                "continue_final_message": mode,
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "reasoning_content": "why",
                     "content": [{"type": "text", "text": text}]}
                ]
            });
            let prompt = NemoChonkChatRenderer::render_text(&req).unwrap();
            assert!(prompt.ends_with(&format!("[THINK]why[/THINK]{text}")));
            let mut p = Ministral3StreamParser::new(&req).unwrap();
            assert_eq!(p.push(" please").unwrap().content, suffix);
            assert!(p.finish().unwrap().is_empty());
            assert_eq!(p.finish_reason(), Some("stop"));
        }
    }
}

#[test]
fn ministral_tool_grammar_requires_adjacency() {
    let req = json!({"tools": [{"function": {"name": "f"}}, {"function": {"name": "g"}}]});
    let first = r#"[TOOL_CALLS]f[ARGS]{"n":1}"#;
    for (text, names) in [
        (r#"[TOOL_CALLS]f[ARGS]  {"n":1}"#.to_owned(), vec![]),
        (format!("{first}  \n  [TOOL_CALLS]g[ARGS]{{}}"), vec!["f"]),
        (format!("{first}[TOOL_CALLS]g[ARGS]\t{{}}"), vec!["f"]),
        (format!("{first}[TOOL_CALLS]g[ARGS]{{}}"), vec!["f", "g"]),
    ] {
        for (split, _) in text.char_indices() {
            let mut p = Ministral3StreamParser::new(&req).unwrap();
            let mut calls = Vec::new();
            for chunk in [&text[..split], &text[split..]] {
                let d = p.push(chunk).unwrap();
                assert!(d.content.is_empty() && d.reasoning_content.is_empty());
                calls.extend(d.tool_calls.into_iter().filter_map(|c| c.function.name));
            }
            assert!(p.finish().unwrap().is_empty());
            assert_eq!(calls, names, "{text} split {split}");
            let reason = if names.is_empty() {
                "stop"
            } else {
                "tool_calls"
            };
            assert_eq!(p.finish_reason(), Some(reason));
        }
    }
}

#[test]
fn ministral_tool_preview_is_retractable() {
    let mut req = tools();
    req["tool_choice"] = json!("required");
    let mut p = Ministral3StreamParser::new(&req).unwrap();
    assert!(p.push("[TOOL_CALLS]f[ARGS]").unwrap().is_empty());
    assert_eq!(p.pending_tool_call(), Some(("f", "{")));
    assert!(p.push(" ").unwrap().is_empty());
    assert_eq!(p.pending_tool_call(), None);
    assert!(p.push(r#"{"n":1}"#).unwrap().is_empty());
    assert!(p.finish().is_err());
    assert_eq!(p.finish_reason(), None);
}

#[test]
fn ministral_schema_precedes_required_tools() {
    let mut req = tools();
    req["tool_choice"] = json!("required");
    req["json_schema"] =
        json!({"type":"object","required":["k"],"properties":{"k":{"type":"string"}}});
    let mut p = Ministral3StreamParser::new(&req).unwrap();
    let mut content = String::new();
    for s in [
        "[THI",
        "NK]r[/THINK]`",
        "``js",
        "on\n{\"k\":\"[TOOL_CALLS]```\"}",
        "\n``",
        "`",
    ] {
        let d = p.push(s).unwrap();
        content += &d.content;
        assert!(d.tool_calls.is_empty());
    }
    assert_eq!(content, r#"{"k":"[TOOL_CALLS]```"}"#);
    p.finish().unwrap();
    assert_eq!(p.finish_reason(), Some("stop"));
    for bad in [
        "```json\n{}\n```",
        "```js\n{\"k\":\"x\"}```",
        "[TOOL_CALLS]f[ARGS]{\"n\":1}",
    ] {
        assert!(
            Ministral3StreamParser::new(&req)
                .unwrap()
                .push(bad)
                .is_err()
        );
    }
}

#[test]
fn ministral_calls_must_be_registered_complete_and_valid() {
    let mut req = tools();
    req["parallel_tool_calls"] = json!(false);
    req["tool_choice"] = json!("required");
    for bad in [
        "plain",
        "[TOOL_CALLS]unregistered[ARGS]{}",
        "[TOOL_CALLS]f[ARGS]💡",
        "[TOOL_CALLS]f[ARGS]{}",
        "[TOOL_CALLS]f[ARGS]{\"n\":\"1\"}",
        "[TOOL_CALLS]f[ARGS]{\"n\":0}",
        "[TOOL_CALLS]f[ARGS]{\"n\":2,\"bad\":3}",
        "[TOOL_CALLS]f[ARGS]{\"n\":1}[TOOL_CALLS]f[ARGS]{\"n\":2}",
        "[TOOL_CALLS]f[ARGS]{\"n\":1",
    ] {
        let mut p = Ministral3StreamParser::new(&req).unwrap();
        assert!(p.push(bad).and_then(|_| p.finish()).is_err(), "{bad}");
        assert!(p.finish_reason().is_none());
    }
    let mut p = Ministral3StreamParser::new(&req).unwrap();
    let d = p
        .push("[THINK]query[TOOL_CALLS]f[ARGS]{\"n\":4,\"s\":\"[TOOL_CALLS]\"}")
        .unwrap();
    assert_eq!(d.reasoning_content, "query");
    assert_eq!(d.tool_calls.len(), 1);
    assert_eq!(
        d.tool_calls[0].function.arguments,
        r#"{"n":4,"s":"[TOOL_CALLS]"}"#
    );
    p.finish().unwrap();
    assert_eq!(p.finish_reason(), Some("tool_calls"));
}

#[test]
fn length_stop_cannot_authorize_a_partial_call_or_leak_reasoning() {
    for s in [
        "[THINK]why[/THI",
        "[TOOL_CALLS]f[ARGS]{\"n\":42",
        "[TOOL_CALLS]f[ARGS]{\"s\":\"\\u0",
    ] {
        let mut p = Ministral3StreamParser::new(&tools()).unwrap();
        assert!(p.push(s).unwrap().content.is_empty());
        assert!(p.finish_length().unwrap().content.is_empty());
        assert_eq!(p.finish_reason(), Some("length"));
        assert!(p.finish().unwrap().is_empty());
        assert_eq!(p.finish_reason(), Some("length"));
    }
}
