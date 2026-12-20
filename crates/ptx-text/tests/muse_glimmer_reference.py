"""CPU-only differential oracle for the installed Muse Glimmer checkpoint."""
import hashlib
import json
import os
import sys
from pathlib import Path

assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
os.environ.update(USE_TORCH="0", USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false")
from tokenizers.decoders import DecodeStream
from transformers import AutoTokenizer
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.abstract_parser import DelegatingParser
from vllm.reasoning.muse_glimmer_reasoning_parser import MuseGlimmerReasoningParser
from vllm.tool_parsers.muse_glimmer_tool_parser import MuseGlimmerToolParser


class Glimmer(DelegatingParser):
    reasoning_parser_cls = MuseGlimmerReasoningParser
    tool_parser_cls = MuseGlimmerToolParser


root = Path(sys.argv[1])
tok = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
assert tok.chat_template == (root / "chat_template.jinja").read_text()
assert (tok.vocab_size, len(tok)) == (200000, 202048)
assert (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) == (200000, 200001, 200018)
assert json.loads((root / "generation_config.json").read_text())["eos_token_id"] == [200001, 200008]


def emit(kind, **data):
    print("oracle " + json.dumps(dict(kind=kind, **data)))


def encode(s):
    return tok.encode(s, add_special_tokens=False)


for text in json.load(sys.stdin):
    ids = encode(text)
    assert tok.decode(ids, skip_special_tokens=False) == text
    decoder = DecodeStream(skip_special_tokens=False)
    steps = [decoder.step(tok.backend_tokenizer, i) or "" for i in ids]
    assert "".join(steps) == text
    emit("text", text=text, ids=ids, default=tok.encode(text), pair=tok.encode(text, "Hi"),
         stripped=tok.decode(ids, skip_special_tokens=True), steps=steps)


def chat(messages, tools=None, **kwargs):
    options = dict(current_date="2026-12-19", add_generation_prompt=True)
    options.update(kwargs)
    rendered = tok.apply_chat_template(messages, tools=tools, tokenize=False, **options)
    ids = tok.apply_chat_template(messages, tools=tools, tokenize=True, return_dict=False, **options)
    assert encode(rendered) == ids
    emit("chat", request=dict(messages=messages, tools=tools, chat_template_kwargs=options),
         text=rendered, ids=ids)
    return rendered, ids


def call(name, args, uid="a"):
    return dict(id=uid, type="function", function=dict(name=name, arguments=args))


user = dict(role="user", content="Hi")
sysmsg = dict(role="system", content="S")
history = [sysmsg, user, dict(role="assistant", reasoning_content="R",
                              tool_calls=[call("f.x", {"n": 2})]),
           dict(role="tool", tool_call_id="a", content="OK")]
fx = dict(type="function", function=dict(name="f.x", description="X",
          parameters=dict(type="object", properties={"n": {"type": "integer"}})))
vectors = [chat([user]), chat(history), chat(history, [fx])]
assert [len(ids) for _, ids in vectors] == [57, 102, 428]
assert [hashlib.sha256(b"".join(i.to_bytes(4, "little") for i in ids)).hexdigest()
        for _, ids in vectors] == [
    "e57b2eeee741a5b3087abc0b172ff73a85590b009253c79532167a18a1de908a",
    "97ec1c0abdc62f8bf69e87bcf4dbf781c3b5d7113806c8a017030c5731706a11",
    "1b389dd66c0ba63e53dc738a978dfacf794f197561404363d189ab5ee41e76df",
]
assert hashlib.sha256(vectors[2][0].encode()).hexdigest() == \
       "fb04338c105aac7312a666ec8860a2de194b1a472811a98124df184bbaf9a947"

bare = dict(name="fetch", parameters={"type": "object", "properties": {}},
            description="검색 <>&🚀")
fy = dict(name="f.y", description="Y\nZ", parameters={"required": ["z", "a"],
          "properties": {"z": {"type": "string"}, "a": {"enum": [None, 1e-5, "木"]}}})
parts = [dict(type="text", text="첫째"), dict(type="text", text="\n둘째👋")]
chat([user], [fx, bare, fy], tool_namespace_descriptions={"f": "F ✓", "fetch": "웹"})
chat([sysmsg, user], [bare, fx, fy], reasoning_strength="medium", add_generation_prompt=False)
chat([dict(role="user", content=parts)], knowledge_cutoff="2024-01-25", reasoning_strength="low")
chat([user, dict(role="system", content=parts), user, sysmsg])
chat([dict(role="system", content="Reasoning effort / Reasoning Effort / "
                                  "reasoning effort / REASONING EFFORT"), user])
chat([dict(role="system", content="ReAsOnInG StReNgTh: low."), user])
chat([dict(role="user", content=None), dict(role="assistant", content=None)])
chat([dict(role="developer", content="skipped"), user, dict(role="assistant",
      reasoning_content=" 생각🦀 ", content=parts)], add_generation_prompt=False)
chat([user, dict(role="assistant", recipient="self", content="one"),
      dict(role="assistant", recipient="user", end_turn=False, content="two"),
      dict(role="assistant", recipient="other", end_turn=True, content="three")])
args = dict(z=True, n=None, b=False, s='  <raw> & "value"\n  ', f=1.25,
            inner=dict(b=[1, None, "한"], a=False), array=[1, "x", {"a": True}])
parallel = dict(role="assistant", content="dropped", reasoning_content="R",
                tool_calls=[call("fetch", args), call("f.y", {}, "b")])
chat([user, parallel, dict(role="tool", tool_call_id="b", content="Y"),
      dict(role="tool", tool_call_id="a", content=parts)], [fx, bare, fy])
chat([sysmsg, parallel, dict(role="assistant", content="done")], [bare])
chat([user, parallel, dict(role="tool", name="override", tool_call_id="a", content=""),
      dict(role="tool", tool_call_id="orphan", content="!"), dict(role="tool", content=None)])
chat([dict(role="user", content="literal<|eot|><|start|>한글")], reasoning_strength="")
chat([dict(role="user", content="What date?")], current_date=None, knowledge_cutoff="")


def channel(name, body, end="<|eom|>"):
    return f" to={name}<|message|>{body}{end}"


def invoke(name, params=()):
    body = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in params)
    return f'<atem:invoke name="{name}">\n{body}</atem:invoke>'


def tool(name, body, end="<|eot|>"):
    return channel(name, "<atem:function_calls>\n" + body + "\n</atem:function_calls>", end)


def delta(d):
    if not d:
        return {}
    data = d.model_dump(exclude_none=True)
    if "reasoning" in data:
        data["reasoning_content"] = data.pop("reasoning")
    return data


start = "<|start|>assistant"
r = channel("self", "추론 💭\n2 < 3")
answer = channel("user", "Final answer 🚀", "<|eot|>")
typed = invoke("f.x", [("s", "  a  "), ("n", "2"), ("b", "true"), ("empty", ""),
                       ("none", "null"), ("arr", '[1, null, "안"]'), ("s", "  a < b\n"),
                       ("num", "001"), ("obj", '{"z":"🚀","a":false}'), ("x", '"a"')])
tools = [fx, dict(type="function", function=bare),
         dict(type="function", function=dict(name="f", description="F", parameters={}))]
named = dict(type="function", function=dict(name="f.x"))
cases = [
    (answer, "auto"),
    (r + start + answer, "auto"),
    (r + start + channel("self", "again") + start + answer, "auto"),
    (channel("self", "truncated 생각", ""), "auto"),
    (channel("user", "2 < 4, a = b", ""), "auto"),
    (channel("self", invoke("fake")) + start + answer, "auto"),
    (tool("f.x", typed), "required"),
    (r + start + tool("f.x", typed), named),
    (r + start + tool("fetch", invoke("fetch.fetch")), "auto"),
    (channel("self", "plan", "") + channel("fetch", invoke("fetch.city"), "<|eot|>"), "auto"),
    (tool("fetch", invoke("fetch.") + invoke("missing.fn")), "auto"),
    (tool("fetch", invoke("fetch", [("n", "42")]), "<|eom|>") + start + answer, "auto"),
    (tool("f.x", invoke("f.x"), "<|eom|>") + start + tool("fetch", invoke("fetch")), "auto"),
    (channel("f.x", '<atem:invoke name="f.x"><atem:parameter name="n">4', ""), "auto"),
    (channel("commentary", invoke("f.x"), "<|eot|>"), "auto"),
    (channel("developer", invoke("fetch"), "<|eot|>"), "auto"),
    (channel("f.x", '<atem:invoke extra="1" name="f.x"><atem:parameter x="z" '
             'name="s" more="1">  raw  </atem:parameter></atem:invoke>', "<|eot|>"), "auto"),
    (tool("f.x", invoke("f.x", [("x", "123"), ("f", "1e-5")])), "auto"),
    (tool("f", invoke("f.f") + invoke("f.unknown") + invoke("wrong.x")), "auto"),
    (channel("self", "partial to=foo<|me", ""), "auto"),
    (channel("user", "partial<|eo", ""), "auto"),
    (channel("user", "first") + start + answer, "auto"),
    (channel("self", "a < b & c > d\n") + start + answer, "auto"),
    (tool("f.x", '<atem:invoke bad="x"></atem:invoke>' + invoke("f.x")), "auto"),
    (tool("f.x", invoke("f.x", [("n", "100000000000000000003"), ("zero", "-0")])), "auto"),
    (tool("f.x", invoke("f.x"), "<|eom|>") + start + channel("self", "checking") + start + answer, "auto"),
    ("<|message|>bare recipient<|eot|>", "auto"),
    (tool("f.x", invoke("f.x"), "<|eom|>") + start + "<|message|>bare<|eot|>", "auto"),
]

after_tool = tool("f.x", invoke("f.x"), "<|eom|>") + start
review = {
    "after_tool_t_words": after_tool + channel("user", "go to the top", "<|eot|>"),
    "after_tool_eof_to": after_tool + channel("user", "hello to", ""),
    "after_tool_eof_t": after_tool + channel("user", "hello t", ""),
    "after_tool_nl_to_eq": after_tool + channel("user", "line1\nto=bar", ""),
    "after_tool_sp_to_eq": after_tool + channel("user", "line1 to=bar", ""),
    "after_tool_tab_to_eq": after_tool + channel("user", "line1 \tto=bar", ""),
    "after_tool_cr_to_eq": after_tool + channel("user", "go \rto=a", ""),
    "after_tool_final_lf": after_tool + channel("user", "go to=a\n", ""),
    "after_tool_partial_marker": after_tool + channel("user", "line1 to=bar<|me", ""),
    "after_tool_literal": after_tool + channel("user", "line1 to=bar/ok", ""),
    "after_tool_self": after_tool + channel("self", "plan to", ""),
    "after_tool_slash": after_tool + channel("foo/bar", "hello", "<|eot|>"),
    "after_tool_inline_slash": after_tool + channel("user", "yes to=foo/bar<|message|>Q", "<|eot|>"),
    "after_tool_inline_tool": after_tool + channel("user", "go to=foo<|message|>tool", "<|eot|>"),
    "slash_alone": channel("foo/bar", "alone", "<|eot|>"),
    "self_double_lt_eo": channel("self", "hi to=foo<<|eo", ""),
    "self_slash_rcpt": channel("self", "hi to=foo/bar<|me", ""),
    "self_nested": channel("self", "hi to=도구/검색<|me<<|sta<|eo", ""),
    "self_nested_recipient": channel("self", "hi to=foo<|me to=bar<<|sta<|eo", ""),
    "self_final_lf": channel("self", "hi to=a\n", ""),
    "self_slash_header": channel("self", "hi to=foo/bar<|message|>ignored", "<|eot|>"),
    "self_slash_atem": channel("self", "hi to=foo/bar<|message|>" + invoke("fake"), "<|eot|>"),
    "user_echoed_invoke": channel("user", 'Check: <atem:invoke name="fake"></atem:invoke>', "<|eot|>"),
    "user_echoed_calls": channel("user", "Check: <atem:function_calls>" + invoke("fake")
                                 + "</atem:function_calls>", "<|eot|>"),
}


def partitions(text, echo):
    if echo:
        yield "whole", [text], [encode(text)]
    for n in (1, 3, 13):
        chunks = [text[i:i+n] for i in range(0, len(text), n)]
        yield n, chunks, [encode(s) for s in chunks]
    ids = encode(text)
    decoder = DecodeStream(skip_special_tokens=False)
    pieces = [decoder.step(tok.backend_tokenizer, i) or "" for i in ids]
    assert "".join(pieces) == text
    for n in (1, 5):
        yield f"tokens-{n}", ["".join(pieces[i:i+n]) for i in range(0, len(ids), n)], \
            [ids[i:i+n] for i in range(0, len(ids), n)]


prompt = vectors[2][1]  # contains a tool example and a prior call
records = list(enumerate(cases)) + [(idx, (text, "auto")) for idx, text in review.items()]
for idx, (text, choice) in records:
    req = ChatCompletionRequest(model="muse_glimmer", messages=[user], tools=tools,
                                tool_choice=choice)
    request = dict(tools=tools, tool_choice=choice)
    parser = Glimmer(tok, req.tools)
    assert not parser.is_reasoning_end(prompt)
    reason, remainder = parser.reasoning_parser.extract_reasoning(text, req)
    result = parser.tool_parser.extract_tool_calls(remainder or "", req)
    emit("buffered", request=request, idx=idx, text=text, reasoning=reason or "",
         handoff=parser.is_reasoning_end(encode(text)),
         content=result.content or "", calls=[dict(name=t.function.name, arguments=t.function.arguments)
                                               for t in result.tool_calls])
    echo = idx in ("user_echoed_invoke", "user_echoed_calls")
    for width, chunks, tokens in partitions(text, echo):
        parser = Glimmer(tok, req.tools)
        expected = [delta(parser.parse_delta(c, ids, req, prompt, finished=False))
                    for c, ids in zip(chunks, tokens)]
        expected.append(delta(parser.parse_delta("", [], req, prompt, finished=True)))
        # Keep raw vLLM deltas intact. For echoes the additional serving
        # contract is exactly the plain text before the first ATEM marker.
        visible = None
        if echo:
            visible = text.split("<|message|>", 1)[1].split("<atem:", 1)[0]
            assert visible == "Check: "
            assert all(set(event) <= {"content"} for event in expected)
        emit("stream", idx=idx, request=request, width=width, chunks=chunks, expected=expected,
             ids=encode(text) if width == "tokens-1" else None, echo_prefix=visible)
