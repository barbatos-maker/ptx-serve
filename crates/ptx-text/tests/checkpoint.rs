use ptx_text::{InklingTokenizer, tokens::*};
use std::sync::LazyLock;

static TOKENIZER: LazyLock<InklingTokenizer> =
    LazyLock::new(|| InklingTokenizer::load("/hdd/model/Inkling-2-Mini/tokenizer.json").unwrap());

#[test]
fn both_vocabularies_and_every_marker_agree() {
    let tok = &*TOKENIZER;
    tok.verify_tiktoken("/hdd/model/Inkling-2-Mini/tiktoken/tokenizer.model")
        .unwrap();
    for (id, text) in SPECIAL_TOKENS {
        assert_eq!(tok.decode(&[id], false).unwrap(), text);
        assert_eq!(tok.decode(&[id], true).unwrap(), "");
        let ids = tok.encode(text);
        assert!(ids.iter().all(|&id| id < TEXT_VOCAB_SIZE));
        assert_eq!(tok.decode(&ids, true).unwrap(), text);
    }
    assert!(tok.decode(&[VOCAB_SIZE], true).is_err());
    assert_eq!(tok.encode("Hi"), [4896]);
    assert!(tok.encode("").is_empty());
}

#[test]
fn incremental_decoder_preserves_split_scalars_and_flushes_invalid_bytes() {
    let tok = &*TOKENIZER;
    let id = |b: u8| {
        (0..256)
            .find(|&id| tok.token_bytes(id).unwrap() == [b])
            .unwrap()
    };
    let mut decoder = tok.decoder(true);
    for b in [0xf0, 0x9f, 0x92] {
        assert_eq!(decoder.push(id(b)).unwrap(), "");
        assert_eq!(decoder.push(PAD).unwrap(), "");
    }
    assert_eq!(decoder.push(id(0xa1)).unwrap(), "💡");
    assert_eq!(decoder.push(id(0xf0)).unwrap(), "");
    assert_eq!(decoder.push(id(b'!')).unwrap(), "�!");
    assert_eq!(decoder.push(id(0x80)).unwrap(), "�");
    assert_eq!(decoder.push(id(0xc3)).unwrap(), "");
    assert_eq!(decoder.finish(), "�");
    assert_eq!(decoder.finish(), "");
    assert_eq!(
        tok.decode(&[id(0xc3), EOS, id(0xa9)], false).unwrap(),
        "�<|content_model_end_sampling|>�"
    );
}

#[test]
fn exact_hi_vector_and_open_assistant() {
    use ptx_text::{Chat, InklingChatRenderer};
    let renderer = InklingChatRenderer::new(&TOKENIZER);
    let mut chat: Chat =
        serde_json::from_str(r#"{"messages":[{"role":"user","content":"Hi"}]}"#).unwrap();
    let mut ids = vec![
        200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010, 200000, 200004,
        4896, 200010,
    ];
    assert_eq!(renderer.render(&chat).unwrap(), ids);
    chat.continue_final_message = true;
    chat.messages
        .push(serde_json::from_str(r#"{"role":"assistant","content":"Hi"}"#).unwrap());
    ids.extend([MSG_MODEL, TEXT_START, 4896]);
    assert_eq!(renderer.render(&chat).unwrap(), ids);
}

#[test]
fn tool_history_preserves_nested_order_and_resolves_the_tool_author() {
    use ptx_text::{Chat, InklingChatRenderer};
    let chat: Chat = serde_json::from_str(r#"{
        "messages":[
            {"role":"developer","content":["first"],"tools":[{"function":{"name":"f","parameters":{"z":2,"a":1}}}]},
            {"role":"user","content":"<|end_message|>"},
            {"role":"assistant","reasoning_content":"R","content":"","tool_calls":[
                {"id":"c","function":{"name":"f","arguments":{"b":{"z":1,"a":2},"a":3}}}]},
            {"role":"tool","tool_call_id":"c","content":[{"type":"tool_error","text":"failed"}]}
        ],
        "tool_choice":"required","parallel_tool_calls":false,"reasoning_effort":"0.135"
    }"#).unwrap();
    let ids = InklingChatRenderer::new(&TOKENIZER).render(&chat).unwrap();
    assert_eq!(ids.iter().filter(|&&i| i == END_MESSAGE).count(), 8);
    assert_eq!(
        TOKENIZER.decode(&ids, false).unwrap(),
        concat!(
            "<|message_system|>tool_declare<|content_xml|>",
            r#"[{"description":"","name":"f","parameters":{"a":1,"z":2},"type":"function"}]"#,
            "<|end_message|><|message_system|><|content_text|>first<|end_message|>",
            "<|message_system|><|content_text|>Call exactly one of the provided functions in your next response.<|end_message|>",
            "<|message_system|><|content_text|>Thinking effort level: 0.14<|end_message|>",
            "<|message_user|><|content_text|><|end_message|><|end_message|>",
            "<|message_model|><|content_thinking|>R<|end_message|>",
            "<|message_model|>f<|content_invoke_tool_json|>",
            r#"{"name":"f","args":{"a":3,"b":{"z":1,"a":2}}}"#,
            "<|end_message|><|content_model_end_sampling|>",
            "<|message_tool|>f<|content_tool_error|>failed<|end_message|>"
        )
    );
}

#[test]
fn effort_levels_and_rounding_are_exact() {
    use ptx_text::{Chat, InklingChatRenderer};
    use serde_json::json;
    let renderer = InklingChatRenderer::new(&TOKENIZER);
    let mut chat = Chat::default();
    for (effort, expected) in [
        (json!("none"), "0"),
        (json!("minimal"), "0.1"),
        (json!("low"), "0.2"),
        (json!("medium"), "0.7"),
        (json!("high"), "0.9"),
        (json!("xhigh"), "0.99"),
        (json!("max"), "0.99"),
        (json!("0.005"), "0"),
        (json!(0.145), "0.14"),
        (json!("0.１_５"), "0.15"),
        (json!("٠.٢"), "0.2"),
    ] {
        chat.reasoning_effort = effort;
        assert_eq!(
            TOKENIZER
                .decode(&renderer.render(&chat).unwrap(), true)
                .unwrap(),
            format!("Thinking effort level: {expected}")
        );
    }
    for bad in [
        json!(-0.001),
        json!(0.9901),
        json!(true),
        json!("NaN"),
        json!("0._5"),
        json!("unknown"),
    ] {
        chat.reasoning_effort = bad;
        assert!(renderer.render(&chat).is_err());
    }
}

#[test]
fn token_by_token_generation_uses_the_actual_prompt_tail() {
    use ptx_text::{Chat, InklingChatRenderer, InklingStreamParser};
    let chat: Chat = serde_json::from_str(
        r#"{
        "messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Start"}],
        "continue_final_message":true
    }"#,
    )
    .unwrap();
    let prompt = InklingChatRenderer::new(&TOKENIZER).render(&chat).unwrap();
    let mut parser = InklingStreamParser::new(&chat, &prompt);
    let mut decoder = TOKENIZER.decoder(false);
    let mut ids = TOKENIZER.encode("한글 🦀");
    ids.extend([END_MESSAGE, MSG_MODEL, TOOL_START]);
    TOKENIZER.encode_into(r#"{"name":"f","args":{"x":"🇰🇷"}}"#, &mut ids);
    ids.push(EOS);
    let mut visible = String::new();
    let mut args = String::new();
    let mut names = Vec::new();
    for id in ids {
        let d = parser.push(&decoder.push(id).unwrap());
        visible.push_str(&d.content);
        for call in d.tool_calls {
            names.extend(call.function.name);
            args.push_str(&call.function.arguments);
        }
    }
    assert!(parser.push(&decoder.finish()).is_empty());
    assert!(parser.finish().is_empty());
    assert_eq!(visible, "한글 🦀");
    assert_eq!(names, ["f"]);
    assert_eq!(args, r#"{"x":"🇰🇷"}"#);
}
