//! CT211, CPU only. Run with cargo test -p ptx-text --test live -- --ignored --nocapture
use ptx_text::{
    Delta, Ministral3StreamParser, NemoChonkChatRenderer, Qwen4ChatRenderer, Qwen4StreamParser,
    Qwen4Tokenizer, StreamDecoder, TekkenTokenizer, qwen4::parse_assistant_response_ids,
};
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    fs,
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

const QWEN: &str = "/data/model/Qwen4-35B-A3B-NVFP4-RadixArk-mlfix";
const NEMO: &str = "/hdd/model/NemoChonk-Nano-95B-A7B-Preview-GGUF-unsloth/UD-Q4_K_XL";
const LLAMA: &str = "/hdd/tools/llama.cpp-nemochonk";
const TEMP: &str = env!("CARGO_TARGET_TMPDIR");

fn samples() -> Vec<String> {
    let mut texts = [
        "",
        "Hi",
        "Hello world!",
        "   Hi   ",
        "I'm YOU'RE we'll It's don't",
        "XMLHttpRequest HTTPServer camelCase",
        "안녕하세요",
        "가 가ㄱ 한글 tokenizer",
        "한국어 테스트입니다. 1234567",
        "你好，世界！",
        "東京です。\nカタカナ",
        "繁體中文 & 中文",
        "💡",
        "👩🏾‍💻 🇰🇷 ➡️",
        "a🦀b 🚄🌍",
        "🚀\u{200d}📚",
        "é e\u{301} \0ñ",
        "हिन्दी हिन्दी",
        "السَّلَامُ عَلَيْكُمْ",
        "İstanbul ı αΩ Привет",
        "Ⅷ ²³ ١٢٣٤٥٦٧٨",
        "０１２３４５６７８９",
        "1234567",
        "1234567890.012345 -42 1.2e-07",
        "1 12 123 1234 12345 123456",
        "012345678901234567890",
        "fn main() { println!(\"{}\", 42); }\n",
        "x = [i**2 for i in range(20)] # 🧪\r\n",
        "std::vector<int> x = {1,2,3}; // C++\r\n",
        "https://example.org///a?x=1#z",
        " \t    a\t\tb    ",
        "\n\r\n\n   \r end",
        "a\u{2003}\u{2003}b\u{a0}",
        "..!\r\n//.abc",
        "<think>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>추론</think>content<|im_end|>",
        "<|im_start|>assistant\n<think></think><tool_call></tool_call>",
        "<|fim_prefix|>x<|fim_middle|>",
        "<|reserved_token_248077|><|reserved_token_248319|>",
        "<s>[INST]Hi[/INST]</s>",
        "[THINK]t[/THINK]",
        "[TOOL_CALLS]weather[ARGS]{\"city\":\"서울\"}",
        "[CALL_ID][SPECIAL_123]<SPECIAL_999>",
        "[AVAILABLE_TOOLS][][/AVAILABLE_TOOLS][TOOL_RESULTS]ok[/TOOL_RESULTS]",
        "[SYSTEM_PROMPT]X[/SYSTEM_PROMPT][MODEL_SETTINGS]{}[/MODEL_SETTINGS]",
        "<unk><pad>[IMG]",
    ]
    .map(String::from)
    .to_vec();
    texts.extend([
        "a".repeat(1025),
        " ".repeat(2048) + "word",
        "반복문자".repeat(128),
        "\r\n\t".repeat(80),
    ]);
    let alphabet = "abcxyzABCéß'Ġ019你가🚀🤔\x00\t\n\r  /!?<|\u{301}\u{2003}"
        .chars()
        .collect::<Vec<_>>();
    let mut seed = 211u64;
    for _ in 0..64 {
        texts.push(
            (0..160)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    alphabet[(seed >> 32) as usize % alphabet.len()]
                })
                .collect(),
        );
    }
    texts
}

fn roundtrip(mut decoder: StreamDecoder<'_>, ids: &[u32], s: &str) {
    let mut decoded = String::new();
    for &id in ids {
        decoder.push_into(id, &mut decoded).unwrap();
        assert!(s.starts_with(&decoded), "{decoded:?} not a prefix of {s:?}");
    }
    decoded.push_str(&decoder.finish());
    assert_eq!(decoded, s);
}

fn run(mut command: Command, input: String) -> String {
    let mut child = command
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("HF_HUB_OFFLINE", "1")
        .env("TMPDIR", TEMP)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let write = std::thread::spawn(move || stdin.write_all(input.as_bytes()));
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    write.join().unwrap().unwrap();
    String::from_utf8(output.stdout).unwrap()
}

fn ids(value: &Value) -> Vec<u32> {
    serde_json::from_value(value.clone()).unwrap()
}

// Compare tool identity and all non-argument events independently when a
// speculative argument fragment is withheld. An argument-only delta then
// becomes an empty event.
fn without_arguments(mut event: Value) -> Value {
    let Some(calls) = event.get_mut("tool_calls") else {
        return event;
    };
    assert_eq!(calls.as_array().unwrap().len(), 1);
    let call = &mut calls[0];
    assert_eq!(call["index"], 0);
    call["function"]
        .as_object_mut()
        .unwrap()
        .shift_remove("arguments");
    if call["function"] == json!({}) {
        assert_eq!(*call, json!({"index": 0, "function": {}}));
        event.as_object_mut().unwrap().shift_remove("tool_calls");
    }
    event
}

fn compare_delta(
    mut d: Delta,
    expected: &Value,
    seen: &mut HashSet<String>,
    case: &Value,
    i: usize,
    serving: bool,
) -> bool {
    for (j, c) in d.tool_calls.iter_mut().enumerate() {
        if let Some(id) = &mut c.id {
            assert!(seen.insert(id.clone()));
            assert_eq!(id.strip_prefix("chatcmpl-tool-").unwrap().len(), 16);
            *id = expected["tool_calls"][j]["id"].as_str().unwrap().to_owned();
        }
    }
    let actual = json!(d);
    let same = actual == *expected;
    let context = || format!("case {} width {} delta {i}", case["idx"], case["width"]);
    if serving && let Some(prefixes) = case["prefixes"].as_array() {
        let previous = if i == 0 {
            ""
        } else {
            prefixes[i - 1].as_str().unwrap()
        };
        let fragment = prefixes[i]
            .as_str()
            .unwrap()
            .strip_prefix(previous)
            .unwrap();
        let actual_fragment = d
            .tool_calls
            .first()
            .map_or("", |c| c.function.arguments.as_str());
        assert_eq!(actual_fragment, fragment, "{}", context());
        assert_eq!(
            without_arguments(actual),
            without_arguments(expected.clone()),
            "{}",
            context()
        );
    } else {
        assert_eq!(actual, *expected, "{}", context());
    }
    same
}

#[test]
#[ignore = "CT211 Qwen4 vLLM parser and native checkpoint"]
fn qwen4_vllm() {
    let mut cmd = Command::new("/hdd/tools/vllm-qwen4/.venv/bin/python");
    cmd.args(["tests/qwen4_reference.py", QWEN]);
    let samples = samples();
    let output = run(cmd, json!(samples).to_string());
    let tok = Qwen4Tokenizer::load(QWEN).unwrap();
    let renderer = Qwen4ChatRenderer::new(&tok);
    check_qwen_boundaries(&tok);
    let (mut texts, mut chats, mut streams, mut deltas, mut strict) = (0, 0, 0, 0, 0);
    let mut seen = HashSet::new();
    let mut transcripts = HashSet::new();
    let mut complete = 0;
    let mut serving_exact = 0;
    let mut replay_exact = 0;
    let mut checked_prefixes = 0;
    let mut truncated = 0;
    let mut partitions = 0;
    for line in output.lines().filter_map(|l| l.strip_prefix("oracle ")) {
        let case: Value = serde_json::from_str(line).unwrap();
        let req = &case["request"];
        match case["kind"].as_str().unwrap() {
            "text" => {
                let s = case["text"].as_str().unwrap();
                let actual = tok.encode(s);
                assert_eq!(actual, ids(&case["ids"]), "{s:?}");
                assert_eq!(tok.encode_segment(s, false), ids(&case["literal"]), "{s:?}");
                roundtrip(tok.decoder(false), &actual, s);
                texts += 1;
            }
            "chat" => {
                assert_eq!(renderer.render(req).unwrap(), ids(&case["ids"]), "{req}");
                chats += 1;
            }
            "split_probe" => {
                println!(
                    "Qwen4 split after hello< SPACE, vLLM first {:?}, aggregate {:?}, buffered {:?}",
                    case["first"]["tool_calls"][0]["function"]["arguments"].as_str(),
                    case["raw"].as_str().unwrap(),
                    case["buffered"].as_str().unwrap()
                );
            }
            "stream" => {
                let mut parser = Qwen4StreamParser::new(req).unwrap();
                let mut replay = Qwen4StreamParser::for_vllm_replay(req).unwrap();
                let chunks = case["chunks"].as_array().unwrap();
                for i in 0..=chunks.len() {
                    let step = |p: &mut Qwen4StreamParser| {
                        if i == chunks.len() {
                            p.finish()
                        } else if case["ids"].is_array() {
                            p.push_token(&tok, case["ids"][i][0].as_u64().unwrap() as u32)
                                .unwrap()
                        } else {
                            p.push(chunks[i].as_str().unwrap())
                        }
                    };
                    let raw = &case["expected"][i];
                    replay_exact += usize::from(compare_delta(
                        step(&mut replay),
                        raw,
                        &mut seen,
                        &case,
                        i,
                        false,
                    ));
                    serving_exact += usize::from(compare_delta(
                        step(&mut parser),
                        raw,
                        &mut seen,
                        &case,
                        i,
                        true,
                    ));
                }
                if let Some(prefixes) = case["prefixes"].as_array() {
                    assert_eq!(prefixes.len(), chunks.len() + 1);
                    checked_prefixes += prefixes.len();
                }
                truncated += usize::from(case["truncated"] == true);
                partitions += usize::from(case["width"].is_string());
                streams += 1;
                deltas += chunks.len() + 1;
                transcripts.insert(case["idx"].as_u64().unwrap());
            }
            "complete" => {
                let d = Qwen4StreamParser::new(req)
                    .unwrap()
                    .parse_complete(case["text"].as_str().unwrap());
                assert!(compare_delta(
                    d,
                    &case["expected"],
                    &mut seen,
                    &case,
                    0,
                    false
                ));
                complete += 1;
            }
            "strict" => {
                assert_eq!(
                    parse_assistant_response_ids(&tok, &ids(&case["ids"])).unwrap(),
                    case["expected"]
                );
                strict += 1;
            }
            _ => panic!("{line}"),
        }
    }
    assert_eq!(texts, samples.len());
    assert_eq!(complete, transcripts.len());
    assert_eq!(replay_exact, deltas);
    assert!(partitions >= 321 && checked_prefixes > 0);
    assert!(texts >= 25 && chats >= 12 && transcripts.len() >= 35 && strict >= 5);
    println!(
        "Qwen4 {texts} strings in both modes, {chats} chats, {} transcripts, {streams} streams, \
         {replay_exact}/{deltas} vLLM replay deltas identical, {serving_exact}/{deltas} serving deltas identical, \
         {checked_prefixes} stable argument prefixes verified, {partitions} two-chunk cuts, \
         {truncated} truncated vLLM streams with complete serving JSON, \
         {complete} buffered parses and {strict} checkpoint parses",
        transcripts.len()
    );
}

fn check_qwen_boundaries(tok: &Qwen4Tokenizer) {
    use ptx_text::qwen4::*;
    assert_eq!(
        tok.encode_segment("안녕하세요", false),
        [148924, 154982, 88005]
    );
    assert_eq!(tok.encode_segment("<think>", false), [13314, 741, 29]);
    assert_eq!(
        tok.encode_segment("<|im_end|>", false),
        [27, 91, 316, 6018, 91, 29]
    );
    for id in END_OF_TEXT..VOCAB_SIZE {
        let literal = tok.decode(&[id], false).unwrap();
        assert_eq!(tok.encode(&literal), [id]);
        assert!(
            tok.encode_segment(&literal, false)
                .iter()
                .all(|&i| i < END_OF_TEXT)
        );
        assert_eq!(tok.decode(&[id], true).unwrap(), "");
    }
    let render = Qwen4ChatRenderer::new(tok);
    let mut req = json!({"messages":[{"role":"user","content":"Hi"}]});
    let mut high = vec![
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846,
        198, 12675, 248046, 198, 248045, 74455, 198, 248068,
    ];
    assert_eq!(render.render(&req).unwrap(), high);
    req["reasoning_effort"] = json!("off");
    high[9] = 974;
    high.push(THINK_END);
    assert_eq!(render.render(&req).unwrap(), high);
    for bad in [
        json!({"messages":[{"role":"user","content":[{"type":"image_url"}]}]}),
        json!({"messages":[{"role":"assistant","tool_calls":[{"name":"f","arguments":"!"}]}]}),
        json!({"messages":[],"continue_final_message":true}),
        json!({"messages":[],"chat_template":"{{messages}}"}),
    ] {
        assert!(render.render(&bad).is_err());
    }
    let raw = "<think>literal</think><tool_call><function=f></function></tool_call>";
    let mut parser = Qwen4StreamParser::new(&req).unwrap();
    let mut text = String::new();
    for id in tok
        .encode_segment(raw, false)
        .into_iter()
        .chain([IM_END, THINK_START, 42])
    {
        let d = parser.push_token(tok, id).unwrap();
        assert!(d.tool_calls.is_empty() && d.reasoning_content.is_empty());
        text += &d.content;
    }
    assert_eq!(text, raw);
    assert!(parse_assistant_response_ids(tok, &[THINK_START]).is_err());
    assert!(parse_assistant_response_ids(tok, &[TOOL_START, TOOL_END]).is_err());
}

fn llama_reference(inputs: &[Value]) -> Vec<Value> {
    // The installed fork ships libllama and libllama-common, but no
    // llama-tokenize. Keep the adapter and compiler scratch files in target/tmp.
    let path = Path::new(TEMP).join(format!(".llama-oracle-{}", std::process::id()));
    let mut compile = Command::new("g++");
    compile
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("TMPDIR", TEMP)
        .args(["-std=c++17", "tests/llama_reference.cpp"]);
    for dir in ["common", "include", "ggml/include", "vendor"] {
        compile.arg(format!("-I{LLAMA}/{dir}"));
    }
    let status = compile
        .arg(format!("-L{LLAMA}/build/bin"))
        .arg(format!("-Wl,-rpath,{LLAMA}/build/bin"))
        .args(["-lllama-common", "-lllama", "-o"])
        .arg(&path)
        .status()
        .unwrap();
    assert!(status.success());
    let mut cmd = Command::new(&path);
    cmd.arg(format!(
        "{NEMO}/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"
    ));
    let data = inputs.iter().map(|v| format!("{v}\n")).collect();
    let result = run(cmd, data);
    fs::remove_file(path).unwrap();
    let lines = result
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(inputs.len(), lines.len());
    lines
}

fn nemo_inputs() -> Vec<Value> {
    let hi = json!({"role": "user", "content": "Hello"});
    let tools = json!([
        {"type": "function", "function": {
            "name": "f",
            "description": "검색",
            "parameters": {
                "type": "object",
                "properties": {
                    "s": {"type": "string"},
                    "n": {"type": "integer"},
                    "arr": {"type": "array", "items": {"type": "object"}}
                }
            }
        }},
        {"type": "function", "function": {"name": "g"}}
    ]);
    let sys = json!({"role": "system", "content": "help"});
    let calls = json!({"role": "assistant", "content": "", "tool_calls": [
        {"id": "1", "function": {"name": "g", "arguments": "{}"}},
        {"id": "2", "function": {"name": "f", "arguments": {"s": "뉴욕", "n": 2}}}
    ]});
    let mut inputs = samples().into_iter().map(Value::String).collect::<Vec<_>>();
    inputs.extend([
        json!({"messages": [hi]}),
        json!({"messages": [sys, sys, hi, hi], "reasoning_effort": "low"}),
        json!({"messages": [sys, hi], "tools": tools, "reasoning_effort": "max"}),
        json!({"messages": [hi, {"role": "assistant", "content": "answer  "}, hi]}),
        json!({"messages": [
            hi, {"role": "assistant", "reasoning_content": "  r\n", "content": "answer  "}, hi
        ]}),
        json!({"messages": [
            hi, {"role": "assistant", "reasoning": "r", "content": "answer  "}, hi
        ]}),
        json!({"messages": [
            hi,
            {"role": "assistant", "content": "first  "},
            {"role": "assistant", "content": "second  ", "prefix": true}
        ]}),
        json!({"messages": [hi, {
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": "x", "closed": false}],
            "prefix": true
        }]}),
        json!({"messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "가"}, {"type": "text", "text": "나"}
            ]},
            hi
        ]}),
        json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "what"}, {"type": "image_url"}
        ]}]}),
        json!({"messages": [hi, {"role": "user", "content": "image <__media_0__>"}]}),
        json!({"messages": [
            hi, calls,
            {"role": "tool", "tool_call_id": "2", "content": "🌞"},
            {"role": "tool", "content": "missing"},
            {"role": "tool", "tool_call_id": "1", "content": "hi"}
        ], "tools": tools}),
        json!({"messages": [
            hi,
            {"role": "assistant", "content": "A", "tool_calls": [
                {"id": "1", "function": {"name": "f", "arguments": "{ \"n\": 2 }"}}
            ]},
            calls
        ]}),
        json!({"messages": [hi], "response_format": {"type": "json_object"}}),
        json!({"messages": [hi], "response_format": {
            "type": "json_schema", "json_schema": {"schema": {"type": "object"}}
        }}),
        json!({
            "messages": [hi],
            "json_schema": {"type": "object", "properties": {"text": {"type": "string"}}},
            "response_format": {"type": "json_object"}
        }),
        json!({"messages": [sys, {"role": "user", "content": "[THINK]literal[/THINK]"}]}),
        json!({
            "messages": [hi, {"role": "user", "content": "[THINK]literal[/THINK]"}],
            "chat_input_special": false
        }),
        json!({
            "messages": [hi, {"role": "assistant", "content": "[THINK]", "reasoning_content": "t"}],
            "tools": tools,
            "chat_input_special": false
        }),
        json!({
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Hel"}, {"type": "text", "text": "lo"}
            ]}],
            "chat_input_special": false
        }),
    ]);
    for (s, mut req) in [
        ("Hello 世界!", json!({})),
        ("  leading space \n", json!({})),
        ("[THINK]분석 💡[/THINK]답변", json!({})),
        ("[THINK] foo \n[/THINK]\n  answer  ", json!({})),
        ("[THINK][/THINK]ready", json!({})),
        ("[THINK]unfinished", json!({})),
        ("[THINK] \n [/THINK]out", json!({})),
        ("[THINK]unfinished[TOOL_CALLS]literal", json!({})),
        (
            r#"[TOOL_CALLS]f[ARGS]{"s":"\uabcd\n \\"}"#,
            json!({"tools":tools}),
        ),
        (
            "[THINK]visible[/THINK]text",
            json!({"extract_reasoning":false}),
        ),
        (
            "[THINK]t[/THINK][TOOL_CALLS]f[ARGS]{}",
            json!({"tools":tools,"tool_choice":"none"}),
        ),
        ("[TOOL_CALLS]f[ARGS]{}", json!({})),
        ("abc[THINK]late[/THINK]xyz", json!({"tools":tools})),
        (
            "[TOOL_CALLS]f[ARGS]{\"n\":42}",
            json!({"tools":tools,"tool_choice":"required"}),
        ),
        (
            "text[TOOL_CALLS]f[ARGS]{\"s\": \"한글\"}",
            json!({"tools":tools}),
        ),
        (r#"[TOOL_CALLS]f[ARGS]  {"n":1}"#, json!({"tools": tools})),
        (
            "[TOOL_CALLS]f[ARGS]{\"n\":1}  \n  [TOOL_CALLS]g[ARGS]{}",
            json!({"tools": tools}),
        ),
        (
            r#"[TOOL_CALLS]f[ARGS]{"n":1}[TOOL_CALLS]g[ARGS] {}"#,
            json!({"tools": tools}),
        ),
        (
            "[THINK]why[TOOL_CALLS]g[ARGS]{}",
            json!({"tools":tools,"parallel_tool_calls":false}),
        ),
        (
            "[THINK]why[/THINK]pre[TOOL_CALLS]f[ARGS]{\"s\":\"[TOOL_CALLS] \\\"} hi\",\"arr\":[{}]}[TOOL_CALLS]g[ARGS]{}",
            json!({"tools":tools,"parallel_tool_calls":true}),
        ),
        (
            "```json\n{\"n\":1}\n```",
            json!({"json_schema":{"type":"object","properties":{"n":{"type":"integer"}}}}),
        ),
        (
            "[THINK]r[/THINK]\n```json\n{\"s\":\"[TOOL_CALLS]\"}\n```",
            json!({"tools":tools,"json_schema":{"type":"object","properties":{"s":{"type":"string"}}}}),
        ),
    ] {
        req["messages"] = json!([hi]);
        req["transcript"] = json!(s);
        inputs.push(req);
    }
    for content in [
        json!([{"type": "text", "text": "yes"}]),
        json!([{"type": "text", "text": "yes"}, {"type": "text", "text": "indeed"}]),
        json!([{"type": "text", "text": ""}]),
        json!("yes"),
    ] {
        inputs.push(json!({
            "messages": [
                hi, {"role": "assistant", "reasoning_content": "why", "content": content}
            ],
            "continue_final_message": "content",
            "transcript": " please"
        }));
    }
    inputs
}

#[derive(Default)]
struct Transcript {
    content: String,
    reasoning: String,
    calls: Vec<Value>,
    ids: HashSet<String>,
}

impl Transcript {
    fn add(&mut self, d: Delta) {
        self.content.push_str(&d.content);
        self.reasoning.push_str(&d.reasoning_content);
        for c in d.tool_calls {
            if let Some(name) = c.function.name {
                assert!(self.ids.insert(c.id.unwrap()));
                assert_eq!(c.index, self.calls.len());
                self.calls.push(json!({"name":name,"arguments":""}));
            } else {
                assert!(c.id.is_none() && c.kind.is_none());
            }
            let field = &mut self.calls[c.index]["arguments"];
            *field = json!(field.as_str().unwrap().to_string() + &c.function.arguments);
        }
    }
    fn view(&self) -> Value {
        json!({"content":self.content,"reasoning_content":self.reasoning,"calls":self.calls})
    }
    fn partial_view(&self, parser: &Ministral3StreamParser) -> Value {
        let mut view = self.view();
        if let Some((name, arguments)) = parser.pending_tool_call() {
            view["calls"].as_array_mut().unwrap().push(json!({
                "name": name, "arguments": arguments
            }));
        }
        view
    }
}

#[test]
#[ignore = "CT211 NemoChonk GGUF and llama.cpp Jinja/PEG"]
fn nemochonk_llama() {
    let inputs = nemo_inputs();
    let results = llama_reference(&inputs);
    let tok = TekkenTokenizer::load(NEMO).unwrap();
    assert_eq!(tok.encode("Hello world!"), [21424, 7451, 1033]);
    assert_eq!(tok.tokenize("1234567", true, true), [1, 1049, 16557, 28299]);
    for id in 0..1000 {
        let s = tok.decode(&[id], false).unwrap();
        assert_eq!(tok.encode(&s), [id]);
        assert!(tok.tokenize(&s, false, false).iter().all(|&i| i >= 1000));
        assert_eq!(tok.decode(&[id], true).unwrap(), "");
    }
    let mut parser =
        Ministral3StreamParser::new(&json!({"tools":[{"function":{"name":"f"}}]})).unwrap();
    let s = "[THINK]literal[/THINK][TOOL_CALLS]f[ARGS]{}";
    let mut text = String::new();
    for id in tok.tokenize(s, false, false).into_iter().chain([2, 34, 42]) {
        text += &parser.push_token(&tok, id).unwrap().content;
    }
    assert_eq!(text, s);
    assert_eq!(parser.finish_reason(), Some("stop"));
    let renderer = NemoChonkChatRenderer::new(&tok);
    let (mut texts, mut chats, mut transcripts, mut prefixes) = (0, 0, 0, 0);
    for (req, mut expected) in inputs.into_iter().zip(results) {
        if let Some(s) = req.as_str() {
            let actual = tok.encode(s);
            assert_eq!(actual, ids(&expected["ids"]), "{s:?}");
            assert_eq!(
                tok.tokenize(s, false, false),
                ids(&expected["literal"]),
                "{s:?}"
            );
            roundtrip(tok.decoder(false), &actual, s);
            texts += 1;
        } else if let Some(s) = req["transcript"].as_str() {
            if req["continue_final_message"] == "content" {
                let prompt = expected
                    .as_object_mut()
                    .unwrap()
                    .shift_remove("prompt")
                    .unwrap();
                assert_eq!(NemoChonkChatRenderer::render_text(&req).unwrap(), prompt);
            }
            let steps = expected
                .as_object_mut()
                .unwrap()
                .shift_remove("prefixes")
                .unwrap();
            let mut parser = Ministral3StreamParser::new(&req).unwrap();
            let mut out = Transcript::default();
            for (i, c) in s.chars().enumerate() {
                out.add(parser.push(c.encode_utf8(&mut [0; 4])).unwrap());
                assert_eq!(
                    out.partial_view(&parser),
                    steps[i],
                    "{s:?} prefix {i} {c:?}"
                );
                prefixes += 1;
            }
            out.add(parser.finish().unwrap());
            assert_eq!(out.view(), expected, "{s:?}");
            assert_eq!(
                parser.finish_reason(),
                Some(if out.calls.is_empty() {
                    "stop"
                } else {
                    "tool_calls"
                })
            );
            let mut tokens = Ministral3StreamParser::new(&req).unwrap();
            let mut out = Transcript::default();
            for id in tok.encode(s) {
                out.add(tokens.push_token(&tok, id).unwrap());
            }
            out.add(tokens.finish().unwrap());
            assert_eq!(out.view(), expected, "token mode {s:?}");
            let mut whole = Ministral3StreamParser::new(&req).unwrap();
            let mut out = Transcript::default();
            out.add(whole.push(s).unwrap());
            out.add(whole.finish().unwrap());
            assert_eq!(out.view(), expected, "one chunk {s:?}");
            transcripts += 1;
        } else {
            assert_eq!(
                NemoChonkChatRenderer::render_text(&req).unwrap(),
                expected["text"],
                "{req}"
            );
            assert_eq!(
                renderer.render(&req).unwrap(),
                ids(&expected["ids"]),
                "{req}"
            );
            chats += 1;
        }
    }
    assert!(texts >= 25 && chats >= 10 && transcripts >= 26);
    println!(
        "NemoChonk {texts} strings in both modes, {chats} chats, {transcripts} transcripts, \
         {prefixes} individual PEG prefixes, {transcripts} token streams and \
         {transcripts} single-chunk parses"
    );
}

#[test]
#[ignore = "CT211 Muse Glimmer HF tokenizer, ATEM template and vLLM parsers"]
fn muse_glimmer_vllm() {
    use ptx_text::{
        MuseGlimmerChatRenderer as Renderer, MuseGlimmerStreamParser as Parser,
        MuseGlimmerTokenizer,
        muse_glimmer::{TEXT_VOCAB_SIZE, VOCAB_SIZE, is_reasoning_end},
    };
    const MUSE: &str = "/hdd/model/Muse-Glimmer-NVFP4";
    let tok = MuseGlimmerTokenizer::load(MUSE).unwrap();
    let mut texts = samples();
    texts.extend([
        "I'm can't Haven't I'm I'LL we'd".into(),
        "one<|eom|>둘<|eot|>三<|end_of_text|>".into(),
        "<|start|>assistant to=self<|message|>thought<|eom|>".into(),
        "<atem:function_calls>\n<atem:invoke name=\"f.x\">".into(),
        "<|begin_of_text|><|finetune_right_pad|><|reserved_special_token_2|>".into(),
        tok.decode(&(TEXT_VOCAB_SIZE..VOCAB_SIZE).collect::<Vec<_>>(), false)
            .unwrap(),
    ]);
    let mut cmd = Command::new("/hdd/tools/vllm-qwen4/.venv/bin/python");
    cmd.args(["tests/muse_glimmer_reference.py", MUSE]);
    let output = run(cmd, json!(texts).to_string());
    let renderer = Renderer::new(&tok);
    let (mut strings, mut chats, mut buffered, mut streams, mut deltas) = (0, 0, 0, 0, 0);
    let (mut replay_exact, mut serving_exact, mut echo_streams) = (0, 0, 0);
    let mut seen = HashSet::new();
    for line in output
        .lines()
        .filter_map(|line| line.strip_prefix("oracle "))
    {
        let case: Value = serde_json::from_str(line).unwrap();
        let req = &case["request"];
        let idx = &case["idx"];
        match case["kind"].as_str().unwrap() {
            "text" => {
                let s = case["text"].as_str().unwrap();
                let raw = tok.encode_with_special_tokens(s, false);
                assert_eq!(raw, ids(&case["ids"]), "{s:?}");
                assert_eq!(tok.encode(s), ids(&case["default"]), "{s:?}");
                assert_eq!(tok.encode_pair(s, "Hi", true), ids(&case["pair"]), "{s:?}");
                assert_eq!(tok.decode(&raw, true).unwrap(), case["stripped"]);
                let mut decoder = tok.decoder(false);
                let steps = case["steps"].as_array().unwrap();
                assert_eq!(raw.len(), steps.len());
                for (&id, step) in raw.iter().zip(steps) {
                    assert_eq!(decoder.push(id).unwrap(), *step, "{id} in {s:?}");
                }
                assert_eq!(decoder.finish(), "");
                assert_eq!(tok.decode(&raw, false).unwrap(), s);
                roundtrip(tok.decoder(true), &raw, case["stripped"].as_str().unwrap());
                strings += 1;
            }
            "chat" => {
                assert_eq!(Renderer::render_text(req).unwrap(), case["text"], "{req}");
                let prompt = renderer.render(req).unwrap();
                assert_eq!(prompt, ids(&case["ids"]), "{req}");
                assert_eq!(tok.decode(&prompt, false).unwrap(), case["text"]);
                chats += 1;
            }
            "buffered" => {
                let text = case["text"].as_str().unwrap();
                assert_eq!(is_reasoning_end(text), case["handoff"], "handoff {idx}");
                let d = Parser::new(req).unwrap().parse_complete(text);
                assert_eq!(d.reasoning_content, case["reasoning"], "buffered {idx}");
                assert_eq!(d.content, case["content"], "buffered {idx}");
                let calls: Vec<_> = d.tool_calls.iter().map(|c| &c.function).collect();
                assert_eq!(json!(calls), case["calls"], "buffered {idx}");
                buffered += 1;
            }
            "stream" => {
                let mut p = Parser::new(req).unwrap();
                let mut replay = Parser::for_vllm_replay(req).unwrap();
                let expected = case["expected"].as_array().unwrap();
                let chunks = case["chunks"].as_array().unwrap();
                assert_eq!(expected.len(), chunks.len() + 1);
                let tokens = case["ids"].as_array();
                let echo = case["echo_prefix"].as_str();
                let (mut received, mut visible) = (String::new(), String::new());
                for (i, event) in expected.iter().enumerate() {
                    let step = |p: &mut Parser| {
                        if i == chunks.len() {
                            p.finish()
                        } else if let Some(tokens) = tokens {
                            p.push_token(&tok, tokens[i].as_u64().unwrap() as u32)
                                .unwrap()
                        } else {
                            p.push(chunks[i].as_str().unwrap())
                        }
                    };
                    replay_exact += usize::from(compare_delta(
                        step(&mut replay),
                        event,
                        &mut seen,
                        &case,
                        i,
                        false,
                    ));
                    let d = step(&mut p);
                    if let Some(prefix) = echo {
                        // vLLM can leak a partial tag or discard its preceding
                        // text. Check the serving invariant at every step too.
                        if let Some(chunk) = chunks.get(i) {
                            received += chunk.as_str().unwrap();
                        }
                        let body = received.split_once("<|message|>").map_or("", |(_, s)| s);
                        visible += &d.content;
                        assert!(d.tool_calls.is_empty() && d.reasoning_content.is_empty());
                        assert_eq!(
                            visible,
                            &body[..body.len().min(prefix.len())],
                            "{idx} width {} delta {i}",
                            case["width"]
                        );
                    } else {
                        serving_exact +=
                            usize::from(compare_delta(d, event, &mut seen, &case, i, false));
                    }
                    deltas += 1;
                }
                if let Some(prefix) = echo {
                    assert_eq!(visible, prefix);
                    echo_streams += 1;
                    if idx == "user_echoed_invoke" {
                        let raw: String = expected
                            .iter()
                            .filter_map(|v| v["content"].as_str())
                            .collect();
                        println!(
                            "{idx} width {} vLLM {raw:?}, serving {visible:?}",
                            case["width"]
                        );
                    }
                }
                streams += 1;
            }
            _ => panic!("unexpected oracle record"),
        }
    }
    assert_eq!(strings, texts.len());
    assert!(strings >= 50 && chats >= 12 && buffered >= 52 && streams == buffered * 5 + 2);
    assert_eq!(replay_exact, deltas);
    assert_eq!(echo_streams, 12);
    println!(
        "Muse Glimmer matched {strings} strings, {chats} prompts, {buffered} buffered responses, \
         {streams} streams, {replay_exact}/{deltas} vLLM replay deltas, \
         {serving_exact} non-echo serving deltas and {echo_streams} stable echo prefixes"
    );
}
