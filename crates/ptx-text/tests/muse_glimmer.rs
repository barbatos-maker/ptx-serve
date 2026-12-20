//! CT211 text checkpoint and ATEM invariants. No external runtime needed.
use ptx_text::{
    MuseGlimmerChatRenderer as Renderer, MuseGlimmerStreamParser as Parser, MuseGlimmerTokenizer,
    muse_glimmer::*,
};
use serde_json::{Value, json};
use std::sync::LazyLock;

static TOK: LazyLock<MuseGlimmerTokenizer> = LazyLock::new(|| {
    MuseGlimmerTokenizer::load("/hdd/model/Muse-Glimmer-NVFP4/tokenizer.json").unwrap()
});

#[test]
fn checkpoint_post_processor_and_added_tokens() {
    assert_eq!(TOK.encode("Hi"), [BOS, 25181]);
    assert_eq!(TOK.encode_pair("Hi", "Hi", true), [BOS, 25181, BOS, 25181]);
    assert_eq!(TOK.encode(""), [BOS]);
    for (s, ids) in [
        ("Hi", &[25181][..]),
        ("<|start|>assistant", &[START, 140680]),
        (" to=self<|message|>", &[328, 19669, MESSAGE]),
        (" to=user<|message|>", &[328, 76976, MESSAGE]),
        ("<atem:function_calls>", &[40, 33255, 50337, 123688, 42]),
    ] {
        assert_eq!(TOK.encode_with_special_tokens(s, false), ids);
    }
    let special: Vec<_> = (TEXT_VOCAB_SIZE..VOCAB_SIZE).collect();
    let text = TOK.decode(&special, false).unwrap();
    assert_eq!(TOK.encode_with_special_tokens(&text, false), special);
    assert_eq!(TOK.decode(&special, true).unwrap(), "");
    assert!(TOK.token_bytes(VOCAB_SIZE).is_err());
    assert!(!EOS.contains(&EOM));
    assert_eq!(EOS, [200001, 200008]);
    assert_eq!(PAD, 200018);
}

#[test]
fn spec_5_4_vectors() {
    let render = Renderer::new(&TOK);
    let mut req = json!({"messages":[{"role":"user","content":"Hi"}],
                         "current_date":"2026-12-19","add_generation_prompt":true});
    let one = render.render(&req).unwrap();
    assert_eq!(
        one,
        [
            200000, 200022, 15651, 200023, 4662, 583, 262, 19933, 12133, 43910, 335, 111198, 67059,
            38, 220, 837, 34, 25, 1761, 25, 2468, 335, 8048, 4282, 38, 220, 837, 34, 25, 738, 25,
            656, 1574, 34956, 300, 9762, 38, 2244, 1574, 15, 14757, 73965, 38, 392, 2540, 706, 392,
            1556, 4205, 200008, 200022, 1556, 200023, 25181, 200008, 200022, 140680
        ]
    );
    req["messages"] = json!([
        {"role":"system","content":"S"}, {"role":"user","content":"Hi"},
        {"role":"assistant","reasoning_content":"R","tool_calls":[
            {"type":"function","id":"a","function":{"name":"f.x","arguments":{"n":2}}}]},
        {"role":"tool","tool_call_id":"a","content":"OK"}
    ]);
    let two = render.render(&req).unwrap();
    assert_eq!(
        two,
        [
            200000, 200022, 15651, 200023, 63, 368, 34956, 300, 9762, 38, 2244, 1574, 15, 14757,
            73965, 38, 392, 2540, 706, 392, 1556, 4205, 200008, 200022, 1556, 200023, 25181,
            200008, 200022, 140680, 328, 19669, 200023, 62, 200007, 200022, 140680, 328, 34927,
            3954, 200023, 40, 33255, 50337, 123688, 460, 40, 33255, 38, 68137, 1327, 508, 82, 3954,
            1153, 40, 33255, 38, 16691, 1327, 508, 90, 1110, 30, 695, 33255, 38, 16691, 460, 695,
            33255, 38, 68137, 460, 695, 33255, 50337, 123688, 42, 200008, 200022, 21188, 288, 3954,
            200023, 40, 21188, 18107, 1327, 508, 82, 3954, 1153, 6304, 198, 695, 21188, 18107, 42,
            200008, 200022, 140680
        ]
    );
    req["tools"] = json!([{"type":"function","function":{"name":"f.x","description":"X",
        "parameters":{"type":"object","properties":{"n":{"type":"integer"}}}}}]);
    let prompt = Renderer::render_text(&req).unwrap();
    let three = render.render(&req).unwrap();
    assert_eq!((prompt.len(), three.len()), (1888, 428));
    assert_eq!(TOK.decode(&three, false).unwrap(), prompt);
    assert!(prompt.contains("# Valid recipients: \"self\", \"f.*\", \"user\"."));
    assert!(!is_reasoning_end(&prompt));
    req["messages"][2]["tool_calls"][0]["function"]["arguments"] = json!(r#"{"n":2}"#);
    assert_eq!(render.render(&req).unwrap(), three);
}

#[test]
fn text_only_and_mapping_arguments() {
    for kind in ["image", "image_url", "video", "video_url"] {
        let req = json!({"messages":[{"role":"user","content":[{"type":kind}]}]});
        assert!(Renderer::render_text(&req).is_err());
    }
    for args in [json!("bad"), json!("null"), json!([]), Value::Null] {
        let req = json!({"messages":[{"role":"assistant","tool_calls":[
            {"function":{"name":"f","arguments":args}}]}]});
        assert!(Renderer::render_text(&req).is_err());
    }
}

const RESPONSE: &str = concat!(
    " to=self<|message|>🧪 <atem:invoke name=\"fake\"></atem:invoke><|eom|>",
    "<|start|>assistant to=f<|message|><atem:function_calls>\n",
    "<atem:invoke name=\"f.f\"><atem:parameter name=\"s\">old</atem:parameter>",
    "<atem:parameter name=\"n\">4</atem:parameter>",
    "<atem:parameter name=\"s\">  a < 한  </atem:parameter></atem:invoke>\n",
    "<atem:invoke name=\"f.any\"></atem:invoke></atem:function_calls><|eom|>",
    "<|start|>assistant to=user<|message|>OK 🚀<|eot|>"
);

#[test]
fn every_split_and_generated_token() {
    let request = json!({"tools":[{"function":{"name":"f"}}],"tool_choice":"required"});
    let check = |chunks: &[&str]| {
        let mut p = Parser::new(&request).unwrap();
        let mut thought = String::new();
        let mut answer = String::new();
        let mut calls = Vec::new();
        let mut collect = |d: ptx_text::Delta| {
            thought += &d.reasoning_content;
            answer += &d.content;
            calls.extend(d.tool_calls);
        };
        if chunks.is_empty() {
            for id in TOK.encode_with_special_tokens(RESPONSE, false) {
                collect(p.push_token(&TOK, id).unwrap());
            }
        } else {
            for chunk in chunks {
                collect(p.push(chunk));
            }
        }
        collect(p.finish());
        assert!(p.finish().is_empty());
        assert_eq!(thought, "🧪 <atem:invoke name=\"fake\"></atem:invoke>");
        assert_eq!(answer, "OK 🚀");
        assert_eq!(calls.len(), 2);
        assert_ne!(calls[0].id, calls[1].id);
        for (i, c) in calls.iter().enumerate() {
            assert_eq!(c.index, i);
            assert_eq!(c.function.name.as_deref(), Some("f"));
        }
        assert_eq!(
            calls[0].function.arguments,
            r#"{"s": "  a < 한  ", "n": 4}"#
        );
        assert_eq!(calls[1].function.arguments, "{}");
    };
    check(&[]);
    for (i, _) in RESPONSE.char_indices() {
        check(&[&RESPONSE[..i], &RESPONSE[i..]]);
    }
}

#[test]
fn phase_handoff_and_incomplete_invokes() {
    let mut p = Parser::new(&json!({})).unwrap();
    let before = " to=self<|message|>plan to=foo<|message|>";
    assert_eq!(p.push(before).reasoning_content, "plan ");
    assert!(!p.reasoning_ended());
    assert!(!is_reasoning_end(before));
    assert!(p.push("<atem:invok").is_empty());
    assert!(!p.reasoning_ended());
    assert!(p.push("e name=\"foo\"></atem:invoke").is_empty());
    assert!(p.reasoning_ended());
    assert!(is_reasoning_end(&format!("{before}<atem:invoke")));
    assert!(!p.has_tool_calls());
    assert_eq!(p.push(">").tool_calls.len(), 1);
    assert!(p.has_tool_calls());
    assert!(p.push("<atem:invoke name=\"bad\">").is_empty());
    assert!(p.finish().is_empty());

    for eos in EOS {
        let mut p = Parser::new(&json!({})).unwrap();
        assert_eq!(p.push(" to=user<|message|>ok").content, "ok");
        assert!(p.push_token(&TOK, eos).unwrap().is_empty());
        assert!(p.push("ignored").is_empty());
    }
}

#[test]
fn buffered_and_headerless_responses() {
    let parse = |s| Parser::new(&json!({})).unwrap().parse_complete(s);
    assert_eq!(parse("plain").content, "plain");
    assert_eq!(
        parse(" to=self<|message|>a<|eom|> to=self<|message|>b<|eom|>").reasoning_content,
        "a\nb"
    );
    assert_eq!(
        parse(" to=self<|message|>unfinished").reasoning_content,
        "unfinished"
    );
    assert_eq!(
        parse("<atem:invoke name=\"f\"></atem:invoke>")
            .tool_calls
            .len(),
        1
    );
    assert!(
        parse(" to=user<|message|><atem:invoke name=\"fake\"></atem:invoke>")
            .tool_calls
            .is_empty()
    );
    assert!(
        parse(" to=f<|message|><atem:invoke name=\"f\">")
            .tool_calls
            .is_empty()
    );
}

const AFTER_CALL: &str = concat!(
    " to=f.x<|message|><atem:function_calls>\n<atem:invoke name=\"f.x\">\n",
    "</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to=user<|message|>"
);

fn after_call() -> Parser {
    let mut p = Parser::new(&json!({})).unwrap();
    let d = p.push(AFTER_CALL);
    assert!(p.reasoning_ended());
    assert_eq!(d.tool_calls.len(), 1);
    assert!(d.content.is_empty());
    p
}

// Check emission timing as well as the final text. In particular, a word
// delivered before '=' cannot be withdrawn when a header becomes possible.
fn check_after_call(chunks: &[(&str, &str)]) {
    let mut p = after_call();
    for &(chunk, expected) in chunks {
        let d = p.push(chunk);
        assert!(d.tool_calls.is_empty() && d.reasoning_content.is_empty());
        assert_eq!(d.content, expected, "chunk {chunk:?}");
    }
    assert!(p.finish().is_empty());
}

#[test]
fn after_tool_t_words() {
    let mut p = after_call();
    for c in "go to the top".chars() {
        let s = c.to_string();
        assert_eq!(p.push(&s).content, s);
    }
    assert!(p.push("<|eot|>").is_empty());
    check_after_call(&[("go", "go"), (" to", " to"), (" the top", " the top")]);
}

#[test]
fn after_tool_eof_to() {
    check_after_call(&[("hello to", "hello to")]);
    check_after_call(&[("hello", "hello"), (" to", " to")]);
}

#[test]
fn after_tool_eof_t() {
    check_after_call(&[("hello t", "hello t")]);
    check_after_call(&[("hello ", "hello "), ("t", "t")]);
}

#[test]
fn after_tool_nl_to_eq() {
    check_after_call(&[("line1\nto=bar", "line1\nto=bar")]);
    check_after_call(&[("line1\n", "line1\n"), ("to", "to"), ("=bar", "=bar")]);
}

#[test]
fn after_tool_sp_to_eq() {
    check_after_call(&[("line1 to=bar", "line1")]);
    check_after_call(&[("line1 to", "line1 to"), ("=bar", "")]);
    check_after_call(&[("line1 t", "line1 t"), ("o=bar", "")]);
    check_after_call(&[
        ("line1 ", "line1 "),
        ("t", "t"),
        ("o", "o"),
        ("=", ""),
        ("b", ""),
        ("ar", ""),
    ]);
    check_after_call(&[("line1 \tto=bar", "line1"), ("/ok", " \tto=bar/ok")]);
    check_after_call(&[("line1 to", "line1 to"), ("=bar", ""), ("<|eot|>", "=bar")]);
}

fn check_partial_self(body: &str) {
    let mut p = Parser::new(&json!({})).unwrap();
    assert!(p.push(" to=self<|message|>").is_empty());
    let mut reasoning = String::new();
    for c in body.chars() {
        let d = p.push(&c.to_string());
        assert!(d.content.is_empty() && d.tool_calls.is_empty());
        reasoning += &d.reasoning_content;
    }
    assert_eq!(reasoning, "hi ");
    assert!(p.finish().is_empty());

    let mut p = Parser::new(&json!({})).unwrap();
    assert_eq!(
        p.push(&format!(" to=self<|message|>{body}"))
            .reasoning_content,
        "hi"
    );
    assert!(p.finish().is_empty());
}

#[test]
fn self_double_lt_eo() {
    check_partial_self("hi to=foo<<|eo");
    check_partial_self("hi to=foo<|me<<|sta<|eo");
    let mut p = Parser::new(&json!({})).unwrap();
    let d = p.push(" to=self<|message|>hi to=foo<|me to=bar<<|sta<|eo");
    assert_eq!(d.reasoning_content, "hi");
    assert!(p.finish().is_empty());
}

#[test]
fn self_slash_rcpt() {
    check_partial_self("hi to=foo/bar<|me");
    check_partial_self("hi to=도구/검색<|me");
    let mut p = Parser::new(&json!({})).unwrap();
    assert_eq!(
        p.push(" to=self<|message|>hi to=foo/bar<|me")
            .reasoning_content,
        "hi"
    );
    assert_eq!(p.push("ssage|>ignored<|eot|>").reasoning_content, " ");
    assert!(!p.has_tool_calls());

    // The reasoning parser recognizes the header. The tool parser only
    // recognizes its bare message marker and must not execute the invoke.
    let fake = r#"<atem:invoke name="fake"></atem:invoke>"#;
    let text = format!(" to=self<|message|>hi to=foo/bar<|message|>{fake}<|eot|>");
    assert!(is_reasoning_end(&text));
    let mut p = Parser::new(&json!({})).unwrap();
    let d = p.push(&text);
    assert_eq!(d.reasoning_content, "hi ");
    assert_eq!(d.content, fake);
    assert!(d.tool_calls.is_empty());
    check_after_call(&[("yes to=foo/bar<|message|>Q<|eot|>", "yes to=foo/barQ")]);
}

#[test]
fn user_echoed_invoke() {
    for echo in [
        "<atem:invoke name=\"fake\"></atem:invoke>",
        "<atem:function_calls><atem:invoke name=\"fake\"></atem:invoke></atem:function_calls>",
    ] {
        for prefix in ["Check: ", "한글 🧭 ", "go to"] {
            let text = format!(" to=user<|message|>{prefix}{echo}<|eot|>");
            // Include a whole push and every possible cut within either opener.
            for i in text.char_indices().map(|(i, _)| i) {
                let mut p = Parser::new(&json!({})).unwrap();
                let mut visible = String::new();
                for d in [p.push(&text[..i]), p.push(&text[i..]), p.finish()] {
                    assert!(d.reasoning_content.is_empty() && d.tool_calls.is_empty());
                    visible += &d.content;
                }
                assert_eq!(visible, prefix, "cut {i} in {text}");
                assert!(!p.reasoning_ended());
            }
        }
    }
}

#[test]
fn user_literal_atem_prefix() {
    for text in [
        "<atem:inv",
        "<atem:invented>",
        "<atem:function_call>",
        "x < y",
    ] {
        let mut p = Parser::new(&json!({})).unwrap();
        assert!(p.push(" to=user<|message|>").is_empty());
        let mut visible = String::new();
        for c in text.chars() {
            visible += &p.push(&c.to_string()).content;
        }
        visible += &p.finish().content;
        assert_eq!(visible, text);
        assert!(!p.has_tool_calls());
    }
}
