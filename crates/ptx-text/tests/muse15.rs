use ptx_text::muse_glimmer::*;
use serde_json::{Value, json};
use std::process::Command;

const PATH: &str = "/hdd/model/Muse-Glimmer-1.5-30B-NVFP4";

#[test]
fn atem_matches_cpu_auto_tokenizer() {
    let tok = MuseGlimmerTokenizer::load(PATH).unwrap();
    assert!(tok.is_v15());
    assert_eq!(
        tok.encode_with_special_tokens("<|reserved_special_token_1818|>", false),
        [201818]
    );
    let u = json!({"role":"user","content":"Hi"});
    let requests = json!([
        {"messages":[u]},
        {"messages":[{"role":"developer","content":"S"},{"role":"user","render_timestamp":true,"timestamp":"t\n0","content":[
            {"type":"input_text","text":"<|eot|> <image> <video>"},{"type":"input_image"},{"type":"video_url"}]}],"reasoning_effort":"low"},
        {"messages":[u,{"role":"assistant","reasoning":"R","content":"C","tool_calls":[
            {"id":"a","type":"function","function":{"name":"f.x","arguments":{"n":2,"s":" X "}}}]},
            {"role":"tool","tool_call_id":"a","content":"OK"}],
            "tools":[{"type":"function","function":{"name":"f.x","description":"X","parameters":{
            "type":"object","properties":{"n":{"type":"integer"},"s":{"type":"string"}}}}}],"reasoning_effort":"medium"},
        {"messages":[u,{"role":"assistant","recipient":"commentary","content":"update"},
            {"role":"assistant","recipient":"a.b","content":"result","end_turn":true}],
            "tools":[{"type":"namespace","name":"a","description":"tools","defer_loading":true,
            "tools":[{"type":"function","function":{"name":"b","description":"example"}}]}],
            "deferred_render_mode":"tool_name_only","response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object"}}}}
    ]);
    let reference=Command::new("/hdd/tools/vllm-qwen4/.venv/bin/python")
        .args(["-B","-c",r#"
import json,sys
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(sys.argv[1],local_files_only=True,trust_remote_code=False)
rows=[]
for req in json.loads(sys.argv[2]):
    s=tok.apply_chat_template(req.pop("messages"),tokenize=False,add_generation_prompt=True,current_date="2026-12-20",**req)
    rows.append([s,tok.encode(s,add_special_tokens=False)])
print(json.dumps(rows))
"#,PATH,&requests.to_string()])
        .envs([("CUDA_VISIBLE_DEVICES",""),("HF_HUB_OFFLINE","1"),("USE_TORCH","0"),("USE_TF","0"),("USE_FLAX","0"),("TOKENIZERS_PARALLELISM","false")])
        .output().unwrap();
    assert!(
        reference.status.success(),
        "{}",
        String::from_utf8_lossy(&reference.stderr)
    );
    let rows: Vec<(String, Vec<u32>)> = serde_json::from_slice(&reference.stdout).unwrap();
    for (i, (expected, ids)) in rows.iter().enumerate() {
        let mut req: Value = requests[i].clone();
        req["current_date"] = json!("2026-12-20");
        let rendered = render_text_15(&req).unwrap();
        assert_eq!(&rendered, expected, "vector {i}");
        assert_eq!(
            &MuseGlimmerChatRenderer::new(&tok).render(&req).unwrap(),
            ids
        );
        if i < 3 {
            assert_eq!(
                (rendered.len(), ids.len()),
                [(764, 153), (813, 171), (3297, 754)][i]
            );
        }
    }
}

#[test]
fn commentary_is_visible_and_reasoning_is_private() {
    let tok = MuseGlimmerTokenizer::load(PATH).unwrap();
    let req = json!({"include_reasoning":false});
    let echo = r#" to=commentary<|message|><atem:invoke name="f"></atem:invoke><|eot|>"#;
    assert!(is_reasoning_end(echo));
    let mut visible = MuseGlimmerStreamParser::for_tokenizer(&tok, &req).unwrap();
    let comment = visible.push(echo);
    assert!(!visible.reasoning_ended() && comment.tool_calls.is_empty());
    assert!(comment.content.contains("<atem:invoke"));
    let input = " to=self<|message|>private<|eom|><|start|>assistant to=commentary<|message|>checking<|eom|><|start|>assistant to=user<|message|> done<|eot|>";
    let full = MuseGlimmerStreamParser::for_tokenizer(&tok, &req)
        .unwrap()
        .parse_complete(input);
    assert_eq!(full.content, "checking done");
    assert!(full.reasoning_content.is_empty());
    let mut stream = MuseGlimmerStreamParser::for_tokenizer(&tok, &req).unwrap();
    let mut text = String::new();
    for i in tok.encode_with_special_tokens(input, false) {
        let delta = stream.push_token(&tok, i).unwrap();
        assert!(delta.reasoning_content.is_empty());
        text.push_str(&delta.content);
    }
    text.push_str(&stream.finish().content);
    assert_eq!(text, full.content);
    assert!(render_text_15(&json!({"messages":[],"reasoning_effort":"none"})).is_err());
}
