"""Live CPU oracle for differential.rs. No generated fixtures on disk."""
import json
import os
import random

assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("/hdd/model/Inkling-2-Mini", local_files_only=True)


def emit(kind, **case):
    print("oracle " + json.dumps(dict(kind=kind, **case)))


texts = [
    "", "Hi", " Hello world!", "I'm HERE. don't we'll I've he'd isn't",
    "LET'S YOU'RE IT'S I'D I'LL I'M THEY'VE", "12345678901234567890", " -0.123 1e+32",
    "안녕하세요, 반갑습니다! 한국어 토크나이저", "한글과English 2026년", "가 vs 가",
    "東京です。你好世界！", "繁體中文，简体字", "💡", "👩🏾‍💻🚄🌍🦀", "🇰🇷 👍🏽 ➡️",
    "fn main() { println!(\"{}\", 42); }\n", "std::vector<int> x = {1,2,3}; // C++\r\n",
    " \t    a\t\tb    ", "\n\r\n\n   \r end", "a\u2003\u2003b\u00a0", "   12  /abc",
    "<|content_thinking|>", "<|end_message|>", "<|message_model|><|content_text|>X",
    "literal <|content_invoke_tool_json|> <|unused_200056|>", "é e\u0301 \x00 ñ",
    "السَّلَامُ عَلَيْكُمْ", "מִלָּה שלום", "हिन्दी हिन्दी", "İstanbul ı αΩ Привет",
    "０１２３４５６ VII Ⅸ ²³", "https://example.org///a?x=1#z", "a" * 1025,
    " " * 2048 + "word", "반복문자" * 128, "\r\n\t" * 80, "!!!///\r\n...!?",
]
rng = random.Random(211)
alphabet = "abcxyzABCéß'Ġ019你가🚀🤔\x00\t\n\r  /!?<|\u0301\u2003"
texts.extend("".join(rng.choices(alphabet, k=160)) for _ in range(64))
for text in texts:
    ids = tokenizer.encode(text, add_special_tokens=False, split_special_tokens=True)
    assert tokenizer.decode(ids, skip_special_tokens=False) == text
    emit("text", text=text, ids=ids)

from vllm.renderers.inkling import (
    _HfBackedTmlTokenizer, _resolve_inkling2_reasoning_effort, render_inkling2_messages,
)

adapter = _HfBackedTmlTokenizer(tokenizer, split_special_tokens=True)
hi = dict(role="user", content="Hi")
numbers = [0, -0.0, -2**63, 2**64 - 1, 2**64, -(2**63) - 1, 1e-6, 1e-5,
           1.2345678901234567e-5, 1e15, 1e16, 1e20, 5e-324, 1.7976931348623157e308]
ordered = {"z": {"z": 1, "가": "😎", "a": "\x00\n"}, "a": numbers}
name = '날씨"⛄🌍'
tools = [
    {"type": "function", "function": {"name": name, "description": None,
                                      "parameters": {"type": "object", "example": ordered}}},
    {"function": {"name": "g", "description": "weather\t\"today\""}},
]


def render(messages, **kwargs):
    request = dict(messages=messages, **kwargs)
    kwargs["reasoning_effort"] = _resolve_inkling2_reasoning_effort(kwargs.get("reasoning_effort"))
    ids = render_inkling2_messages(messages, adapter, **kwargs)
    emit("chat", request=request, ids=ids)


render([hi])
for level in ("none", "minimal", "low", "medium", "high", "xhigh", "max",
              "0.005", " 0.1245 ", "0.１_５", "٠.٢", 0.135, 0.145, 0.5555, 0.985, -0.0):
    render([hi], reasoning_effort=level)
for parallel in (True, False):
    for choice in ("auto", "none", "required", {"type": "function", "function": {"name": name}}):
        render([hi], tools=tools, tool_choice=choice, parallel_tool_calls=parallel)
render([dict(role="system", content="system"), dict(role="developer", content="dev", tools=tools), hi],
       tool_choice="required", parallel_tool_calls=False)
render([dict(role="developer", content=["a", dict(type="input_text", text="b")], tools=tools)],
       tool_choice={"type": "function", "name": name})
render([dict(role="system", content=""), dict(role="developer", content=None, tools=tools)],
       tools=tools, tool_choice="none")
render([hi, dict(role="assistant", reasoning="R", reasoning_content="ignore", content="visible",
                 tool_calls=[dict(id="call1", function=dict(name=name, arguments=ordered)),
                             dict(id="call2", function=dict(name="g", arguments=json.dumps(ordered)))]),
        dict(role="tool", tool_call_id="call1", content="sunny"),
        dict(role="tool", name="explicit", tool_call_id="call2",
             content=[dict(type="tool_error", text="error"), "x"]),
        dict(role="assistant", reasoning_content="again", content=""), hi], tools=tools)
render([dict(role="user", content=["one", {"type": "input_text", "text": "two"},
                                  {"text": "<|content_thinking|>"}, {"type": "image_url"}]),
        dict(role="assistant", content=[dict(type="thinking", thinking="plan"),
                                       dict(type="text", text="ok")]), hi])
for prefix in ("", "Here: <|end_message|>", None, ["part"]):
    render([hi, dict(role="assistant", content=prefix)], continue_final_message=True)
render([hi, dict(role="assistant", reasoning=None, reasoning_content="think", content="done")],
       continue_final_message=True)
render([hi, dict(role="assistant", content="", tool_calls=[
    dict(function=dict(name="f", arguments="")), dict(function=dict(name="f", arguments="   "))])],
    continue_final_message=True)


from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.inkling import InklingParser

M, C, R, J, E, S, T, X = (
    "<|message_model|>", "<|content_text|>", "<|content_thinking|>",
    "<|content_invoke_tool_json|>", "<|end_message|>", "<|content_model_end_sampling|>",
    "<|content_invoke_tool_text|>", "<|content_tool_error|>",
)
props = dict(k=dict(type="string"), s=dict(type="string"), n=dict(type="integer"), b=dict(type="boolean"),
             seq=dict(type="array", items=dict(type="integer")),
             obj=dict(type="object", properties=dict(v=dict(type="number"))))
f = dict(type="function", function=dict(name="f", parameters=dict(type="object", properties=props)))
tool = M + "header" + J + '{"name":"f","args":{"k":"v"}}' + E
complex_args = json.dumps(dict(name="f", args=dict(k='a: "쿼리" }\\x', n=19, obj=dict(v=4.5))),
                          ensure_ascii=False)
transcripts = [
    (M + R + "R " + E + tool + M + C + "ok" + E + S, {}, []),
    (M + "hidden" + C + "hello 한글 🚀" + S, {}, []),
    (R + " a \n " + E + M + R + "b\n\n" + E + M + C + " done " + E, {}, []),
    (M + "unfinished header<|conte", {}, []),
    (M + "recovered" + E + "tail<|content_invoke_", {}, []),
    (J + '{"name":"open","args":{"msg":"미완료', {}, []),
    (R + "thinking... \n", {}, []),
    (M + "header" + J + complex_args + E + tool + M + C + "yes", {"tools": [f]}, []),
    (tool + M + T + "plain" + E + X + "error" + S, {"tools": [f], "tool_choice": "none"}, []),
    (R + "secret" + E + M + C + "public" + E + tool, {"include_reasoning": False}, []),
    ("continued" + E + T + "raw", {}, [200001, 200004, 4896]),
    ("inside " + E + M + C + "out", {}, [200008, 4896]),
    ("header" + C + "visible", {}, [200008, 200010, 200001]),
    (M + C + "  \n" + E + tool + tool, {}, []),
    (M + R + "x" + R + "y" + J + '{"name":"unknown","args":{}}' + S, {"tools": [f]}, []),
    (R + C + M + "x" + S + M + C + "<|unused|>" + E, {}, []),
    (J + '{"args": {"x": "y"}, "name": "g"}' + E, {}, []),
    (J + '{"name":"f"}' + S, {}, []),
    (J + '{"name":"f","args":{"n":"32"}}' + S, {"tools": [f]}, []),
    (J + '{"name":"f","args":{"seq":["2","4"],"obj":{"v":"1.2"}}}' + E, {"tools": [f]}, []),
    (J + '{"name":"f","args":{"k":"a\\\"b","n":42,"b":true}}' + E, {"tools": [f]}, []),
    (J + '{"name":"x","args":[12]}' + E, {}, []),
    (J + '{"na\\u006de":"g","arguments":{"answer":5}}' + E, {}, []),
    (J + '{"na\\u006de":"p","parameters":"{\\"answer\\":7}"}' + E, {}, []),
    (J + '{"name":"f","meta":{"args":{"wrong":1}},"args":{"ok":"}{"}}' + E, {}, []),
    (J + '{"name":"incomplete","args":' + E, {}, []),
    ("", {}, []),
    ("raw text", {}, []),
    (C + "  \t" + E + tool + C + "tail" + E, {}, []),
    (C + "   " + E + tool + C + "  " + E, {}, []),
    (C + "pre " + E + tool + C + "  " + E + tool + C + " post", {}, []),
    (tool + C + "  " + E + tool + "end", {}, []),
    (J + '{"name": "f", "args": {"b": "1", "n": "23"}}' + E, {"tools":[f]}, []),
    (J + '{"name":"f","args":{"k":"hello world","n":"42"}}' + S, {"tools":[f]}, []),
    (J + '{"name":"f","args":{"n":"1_024"}}' + S, {"tools":[f]}, []),
    (J + '{"name":"f","args":{"n":"１２"}}' + S, {"tools":[f]}, []),
    (J + '{"name":"x","args":{"a":"  \\\\n\\\\","b":[["a:"],2],"c":{"x":2}}}' + E, {}, []),
    (M + "hidden" + J + '{"name":"x","args":{"a":1,"b":' + S, {}, []),
    (M + C + "answer" + E + M + R + "again \n" + E + M + R + "next" + S, {}, []),
    (R + "why\x1c" + E + C + "answer", {}, []),
    (J + r'{"name":"f","args":"{\"n\":\"42\"}"}' + E, {"tools": [f]}, []),
    (J + '{"name":"f","args":{"a":1]]}' + E, {}, []),
    (J + '{"name":"f","args":{"a":[1}' + E, {}, []),
    (J + r'{"name":"f","args":{"nested":{"a":"}\"{", "b":1]]}}' + E, {}, []),
    (J + '{"args":{"name":"f","n":"42","s":"hello"}}' + E, {"tools": [f]}, []),
    (J + '{"args":{"n":"42"},"name":"f"}' + E, {"tools": [f]}, []),
    (J + '{"bad":1}' + E + J + '{"name":"f","args":{"b":"ok"}}' + E, {}, []),
    (J + '{"name":"f"}' + E + J + '{"name":""}' + E + J + '{"name":"g"}' + E, {}, []),
    (J + '{"name":"f","args":{"seq":[" +00010000000000000000000_001 ", "-000"],"s":"10000000000000000000001"}}' + E,
     {"tools": [f]}, []),
]
for digits in ("10000000000000000000000", "10000000000000000000001", "18446744073709551616",
               "-9223372036854775809", "-12345678901234567890123456789012345678901234567890",
               "9" * 4300, "9" * 4301):
    transcripts.append((J + '{"name":"f","args":{"n":"' + digits + '"}}' + E, {"tools": [f]}, []))


def delta(d):
    if not d:
        return {}
    data = d.model_dump(exclude_none=True)
    if "reasoning" in data:
        data["reasoning_content"] = data.pop("reasoning")
    return data


for idx, (text, opts, prompt) in enumerate(transcripts):
    req = dict(model="inkling", messages=[hi], **opts)
    request = ChatCompletionRequest(**req)
    for chunks in [[text], list(text), [text[i:i + 3] for i in range(0, len(text), 3)],
                   [text[i:i + 7] for i in range(0, len(text), 7)],
                   text.replace("<|content_invoke_", "<|content_invoke_\0").split("\0")]:
        parser = InklingParser(tokenizer)
        expected = [delta(parser.parse_delta(chunk, [], request, prompt, finished=False)) for chunk in chunks]
        expected.append(delta(parser.parse_delta("", [], request, prompt, finished=True)))
        emit("stream", idx=idx, prompt=prompt, request=req, chunks=chunks, expected=expected)
    if not prompt:
        parser = InklingParser(tokenizer)
        thinking, content, calls = parser.parse(text, request)
        expected = {}
        if thinking and request.include_reasoning:
            expected["reasoning_content"] = thinking
        if content:
            expected["content"] = content
        if calls:
            expected["tool_calls"] = [
                dict(index=i, id=c.id, type="function", function=dict(name=c.name, arguments=c.arguments))
                for i, c in enumerate(calls)]
        emit("complete", idx=idx, request=req, text=text, expected=expected)

parser = InklingParser(tokenizer)
for fmt in [dict(type="json_object"), dict(type="json_schema", json_schema=dict(
        name="demo", schema=dict(type="object", properties=props)))]:
    for opts in [{}, dict(continue_final_message=True, add_generation_prompt=False),
                 dict(tools=[f], tool_choice="required")]:
        messages = [hi]
        if opts.get("continue_final_message"):
            messages.append(dict(role="assistant", content=""))
        req = dict(model="inkling", messages=messages, response_format=fmt, **opts)
        adjusted = parser.adjust_request(ChatCompletionRequest(**req))
        config = adjusted.structured_outputs
        tag = json.loads(config.structural_tag) if config and config.structural_tag else None
        emit("grammar", request=req, expected=tag)

for _ in range(100):
    ids = rng.choices([200000, 200001, 200002, 200003, 200004, 200006, 200008, 200010,
                       200049, 200057, 4896, 22, 0, 7], k=rng.randrange(25))
    emit("counters", ids=ids, count=parser.count_reasoning_tokens(ids), end=parser.is_reasoning_end(ids))

