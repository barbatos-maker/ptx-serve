"""Use the deployed checkpoint code and vLLM without a model or device."""
import codecs
import json
import os
import sys
import types
from pathlib import Path

assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
os.environ["TIKTOKEN_CACHE_DIR"] = ""
from tokenizers import AddedToken
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.qwen3 import _param_value_end_window, _qwen3_arg_converter
from vllm.parser.qwen4 import Qwen4Parser
from vllm.renderers.params import ChatParams
from vllm.renderers.qwen4 import Qwen4Renderer
from vllm.tool_parsers.utils import find_tool_properties

# Import the local checkpoint as a package without writing an HF modules cache.
root = Path(sys.argv[1])
package = types.ModuleType("checkpoint")
package.__path__ = [str(root)]
sys.modules["checkpoint"] = package
from checkpoint.tokenization_qwen4 import Qwen4Tokenizer
from checkpoint.encoding_qwen4 import parse_assistant_response_ids

config = json.loads((root / "tokenizer_config.json").read_text())
tokens = {int(k): AddedToken(**v) for k, v in config["added_tokens_decoder"].items()}
tok = Qwen4Tokenizer(str(root / "tiktoken.model"), added_tokens_decoder=tokens,
                     additional_special_tokens=config["additional_special_tokens"])
renderer = types.SimpleNamespace(get_tokenizer=lambda: tok)


def emit(kind, **data):
    print("oracle " + json.dumps(dict(kind=kind, **data)))


for s in json.load(sys.stdin):
    ids = tok.encode(s)
    assert tok.decode(ids) == s
    emit("text", text=s, ids=ids, literal=tok.encode(s, allow_special_tokens=False))


def chat(messages, **kwargs):
    prompt = Qwen4Renderer._apply_chat_template(
        renderer, messages, ChatParams(chat_template_kwargs=kwargs))
    emit("chat", request=dict(messages=messages, **kwargs), ids=prompt)


hi = dict(role="user", content="Hi")
props = dict(s=dict(type="string"), n=dict(type="integer"), b=dict(type="boolean"),
             obj=dict(type="object"), arr=dict(type="array"), x=dict(type=["null", "string"]),
             fl=dict(anyOf=[dict(type="number"), dict(type="string")]))
f = dict(type="function", function=dict(name="f", description="검색 🚀",
         parameters=dict(type="object", properties=props)))
g = dict(type="function", function=dict(name="bash", parameters={"type": "object"}))
tools = [f, g]
history = [hi, dict(role="assistant", reasoning="  맞아!\n", content="  hello ",
                    tool_calls=[dict(id="1", function=dict(name="f", arguments='{"n":2,"s":"</think>"}')),
                                dict(id="2", function=dict(name="bash", arguments={"cmd": "ls"}))]),
           dict(role="tool", tool_call_id="2", content=" second "),
           dict(role="tool", tool_call_id="1", content=["fi", "rst"])]
chat([hi])
for level in ["high", "off", "low", "xhigh", "none"]:
    chat([hi], reasoning_effort=level)
chat([hi], enable_thinking=True, thinking=False)
chat([hi], add_generation_prompt=False)
chat([dict(role="developer", content="system1"), dict(role="system", content="system2"),
      dict(role="user", content=["안", "녕하세요", dict(type="text", text="<think><|im_end|>")])])
chat([hi], tools=tools)
chat([hi], tools=[dict(name="f", description="A"), dict(function=dict(name="g"))])
chat(history, tools=tools)
chat(history + [dict(role="tool", content="orphan")], tools=tools)
chat(history + [hi], preserve_thinking=False)
chat(history + [hi], preserve_thinking=True, reasoning_effort="off")
chat([hi, dict(role="assistant", content=["  ", " ok", dict(type="text", text="ay  "), "\n"],
               reasoning_content=[dict(type="text", text=" α"), "β ", 3])])
chat([dict(role="assistant", content=None, tool_calls=[
    dict(name="bash", arguments=[{"a": True}, {"a": "dup", "b": [1, "x"]}]),
    dict(function=dict(name="f", arguments=""))])], preserve_thinking=False)
chat([hi, dict(role="assistant", content="<think>", reasoning="ignored", reasoning_content=None)])
chat([hi, dict(role="assistant", content="tail", reasoning_content="R")], add_generation_prompt=False)


def delta(d):
    if not d:
        return {}
    data = d.model_dump(exclude_none=True)
    if "reasoning" in data:
        data["reasoning_content"] = data.pop("reasoning")
    return data


def call(name, **args):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def argument_prefixes(chunks, parser, req):
    """Independent §6.4 oracle for a single call to f.

    parse_delta can send '< ' before it knows whether a delimiter follows.
    Its result is recorded separately, unchanged. Use vLLM's value-end
    window and converter on each prefix to check the append-only stream.
    """
    keys = parser._streamable_string_keys(find_tool_properties(req.tools, "f"))
    text = ""
    for part in chunks + [""]:
        text += part
        raw, closed, _ = text.partition("<function=f>")[2].partition("</function>")
        if closed:
            yield parser._fix_arg_types(_qwen3_arg_converter(raw, False), "f")
            continue
        # An incomplete outer terminal can itself follow an undecided '<\n'.
        while (window := _param_value_end_window(raw)) and not window.endswith((">", "=")):
            raw = raw[:-len(window)]
        converted = parser._fix_arg_types(_qwen3_arg_converter(raw, True), "f")
        yield parser._safe_arg_prefix(converted, keys)[0]


r = "<think>😃 생각\n</think>"
typed = call("f", n="٤_٢", b="true", s=' "π" }\\n\nline', arr="[1,2]", obj='{"x": 3}', x="null", fl="2.75")
spaced = "<tool_call><function=f><parameter=s>hello< parameter = n >42</parameter></function></tool_call>"
empty = "<tool_call><function=f><parameter=>abc</parameter></function></tool_call>"
spaced_close = "<tool_call>\n<function=f>\n< parameter = s >ok< / parameter >\n</function>\n</tool_call>"
comparison = r + call("f", s="if a < b && c > d")
trailing_angle = "<think>ab</think>" + call("f", s="a<", b="False")
cases = [
    ("reasoning</think>hello", {}, {}),
    (r + "Answer 🚀", {}, {}),
    ("<think><think>more</think></think>ok", {}, {}),
    ("no reasoning", {"reasoning_effort": "off"}, {}),
    ("<function=f>plain</function>", {"thinking": False}, {}),
    ("</think>visible </think>tail", {"reasoning_effort": "none"}, {}),
    ("unfinished<thi", {}, {}),
    ("<think>xxx</think>abc", {}, dict(include_reasoning=False)),
    (r + call("f", s="75001"), {}, dict(tools=tools)),
    ("implicit" + call("f", s="바람"), {}, dict(tools=tools)),
    (typed, {"enable_thinking": False}, dict(tools=tools)),
    (r + " before " + call("f", n=42) + call("bash", cmd="date") + "end", {}, dict(tools=tools)),
    ("  " + call("f"), {"reasoning_effort": "off"}, dict(tools=tools)),
    ("<tool_call><function=f><parameter=n>42<parameter=s>abc</parameter></function></tool_call>", {}, dict(tools=tools)),
    ("<tool_call><function=f></function><function=bash></function></tool_call>", {}, {}),
    (r + call("unregistered", n="123"), {}, dict(tools=tools)),
    (r + call("f", s="suppress") + "done", {}, dict(tools=tools, tool_choice="none")),
    (r + call("bash", cmd="한글 🦀"), {}, {}),
    ("<think>plan</think>pre<tool_call><function=f>\n<parameter=s>\npartial", {}, dict(tools=tools)),
    ("<think>unfinished reasoning  ", {}, {}),
    (r + call("f", s="x\n\ny\n"), {}, dict(tools=tools)),
    (comparison, {}, dict(tools=tools)),
    (r + call("f", s="a<xml>text</xml>"), {}, dict(tools=tools)),
    (r + call("f", s="  \n\n"), {}, dict(tools=tools)),
    ("<tool_call><function=f><parameter=s>abc</parameter><parameter=s>def</parameter></function></tool_call>", {}, {}),
    (spaced_close, {}, {}),
    ("<tool_call><function=oops<function=bash></function></tool_call>", {}, {}),
    ("<tool_call><function=early</tool_call>content", {}, {}),
    ("<tool_call></tool_call>" + call("f", n="001"), {}, dict(tools=tools)),
    (r + "   " + call("f", s="1") + "   ", {}, dict(tools=tools)),
    (r + "Here is <function=f> text.", {}, {}),
    (trailing_angle, {}, dict(tools=tools)),
    (spaced, {}, {}),
    (empty, {}, {}),
    (empty, {}, dict(tools=tools)),
]
for index, (s, settings, extra) in enumerate(cases):
    req = ChatCompletionRequest(model="qwen4", messages=[hi], **extra)
    parser = Qwen4Parser(tok, chat_template_kwargs=settings)
    thinking, content, calls = parser.parse(s, req)
    partitions = [(width, None) for width in (1, 3, 7, len(s), 0)]
    if s in (spaced, spaced_close, empty):
        partitions.extend((f"split-{i}", i) for i in range(1, len(s)))
    for width, split in partitions:
        parser = Qwen4Parser(tok, chat_template_kwargs=settings)
        if split is not None:
            chunks = [s[:split], s[split:]]
            ids = [[], []]
        elif width:
            chunks = [s[i:i+width] for i in range(0, len(s), width)]
            ids = [[]] * len(chunks)
        else:
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            ids = [[i] for i in tok.encode(s)]
            chunks = [decoder.decode(tok.model.decode_single_token_bytes(i)) for i, in ids]
        expected = [delta(parser.parse_delta(c, t, req, [], finished=False))
                    for c, t in zip(chunks, ids)]
        expected.append(delta(parser.parse_delta("", [], req, [], finished=True)))
        prefixes = None
        truncated = False
        if s in (comparison, trailing_angle, spaced, spaced_close):
            prefixes = list(argument_prefixes(chunks, parser, req))
            assert len(calls) == 1 and calls[0].arguments == prefixes[-1]
            json.loads(prefixes[-1])
            streamed = "".join(tc["function"].get("arguments", "")
                               for d in expected for tc in d.get("tool_calls", []))
            if streamed != prefixes[-1]:
                assert s == spaced_close or (s == spaced and len(chunks) > 1)
                # Distinguish an incomplete wire document from a disagreement
                # between two valid JSON objects. Both streams are checked.
                try:
                    json.loads(streamed)
                except json.JSONDecodeError:
                    truncated = True
                else:
                    raise AssertionError((streamed, prefixes[-1]))
            if s == spaced and split == spaced.index("parameter = n"):
                emit("split_probe", raw=streamed, first=expected[0], buffered=calls[0].arguments)
        emit("stream", idx=index, chunks=chunks, ids=ids if not width else None,
             request=dict(**settings, **extra), expected=expected, width=width,
             prefixes=prefixes, truncated=truncated)
    expected = {}
    if thinking and req.include_reasoning:
        expected["reasoning_content"] = thinking
    if content:
        expected["content"] = content
    if calls:
        expected["tool_calls"] = [
            dict(index=i, id=c.id, type="function", function=dict(name=c.name, arguments=c.arguments))
            for i, c in enumerate(calls)]
    emit("complete", idx=index, request=dict(**settings, **extra), text=s, expected=expected)

for s in [r + "ok", "plain", r + call("f", s="75001"), call("f", n="42") + call("bash"),
          r + call("f", n="21").replace("\n", "\r\n") + "<|im_end|>ignored"]:
    ids = tok.encode(s)
    emit("strict", ids=ids, expected=parse_assistant_response_ids(ids, tok))

