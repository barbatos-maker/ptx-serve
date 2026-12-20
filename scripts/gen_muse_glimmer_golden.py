#!/hdd/tools/vllm-qwen4/.venv/bin/python -B
"""Muse Glimmer Spec OFF reference on CT211. Requires exclusive use of both GPUs.

    source /etc/profile.d/barbatos-rust-cuda.sh
    ./scripts/gen_muse_glimmer_golden.py
    ./scripts/gen_muse_glimmer_golden.py --verify
    ./scripts/gen_muse_glimmer_golden.py --verify-weights  # also rehash the five payloads

One in-process TP2 worker per boot. The installed vLLM Muse loader assumes
dense embeddings and uniform QKV precision. Load the checkpoint directly,
using the installed vLLM kernels and Muse logit transform. No server, public
listener, generated modules, weight conversions on disk or edited packages.
"""

import csv
import ctypes
import fcntl
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import psutil

OUT = Path("/data/barbatos-serve/fixtures/muse_glimmer_golden")
MODEL = Path("/hdd/model/Muse-Glimmer-NVFP4")
VENV = Path("/hdd/tools/vllm-qwen4/.venv")
SITE = VENV / "lib/python3.12/site-packages"
PROFILE = Path("/etc/profile.d/barbatos-rust-cuda.sh")
SCRIPT = Path(__file__).resolve()
PROMPTS = {
    "p0_hello": "Hello, world!",
    "p1_code": "Write a CUDA C++ kernel for vector addition and show how to launch it from Rust.",
    "p2_ko": "PCIe Gen5 P2P 통신이 멀티 GPU LLM 추론에 유리한 이유를 세 문장으로 설명해줘.",
    "p3_reason": "What is 17 * 23 + 19? Show brief reasoning.",
}
CHAT = dict(add_generation_prompt=True, current_date="2026-12-19", reasoning_strength="none")
N, K, REPEATS = 64, 20, 3
PARAMS = dict(temperature=0.0, seed=0, max_tokens=N, ignore_eos=True,
              logprobs=K, logprobs_mode="raw_logprobs", skip_special_tokens=False)
PROBE = dict(PARAMS, max_tokens=1, prompt_logprobs=K)
RANKS = (0, 1)
H, VOCAB, LAYERS = 6656, 202048, 52
BASE = "model.language_model."
BOS_SHA = "c4c098910a1fa51626c96ca3e812a0bc4a0d19a168b01e3b7b39ca274d6eaf6f"


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def log(*args):
    print(utc(), *args, file=sys.stderr, flush=True)


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def render():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True, trust_remote_code=False)
    check(len(tok) == VOCAB and tok.chat_template == (MODEL / "chat_template.jinja").read_text(),
          "Unexpected tokenizer or ATEM template")
    prompts = {}
    for key, text in PROMPTS.items():
        messages = [dict(role="user", content=text)]
        rendered = tok.apply_chat_template(messages, tokenize=False, **CHAT)
        ids = tok.apply_chat_template(messages, tokenize=True, return_dict=False, **CHAT)
        check(ids == tok.encode(rendered, add_special_tokens=False) and decode(tok, ids) == rendered
              and ids[0] == 200000 and ids.count(200000) == 1 and ids[-3:] == [200008, 200022, 140680]
              and text in rendered and CHAT["current_date"] in rendered
              and "Reasoning strength: none." in rendered, f"{key}: ATEM round trip")
        prompts[key] = dict(prompt=text, messages=messages, rendered_text=rendered, input_token_ids=ids)
    return prompts, tok


def layout():
    """Per-module storage contract and TP split axis, independent of the index."""
    specs = {"embed_tokens": ("NVFP4", VOCAB, H, 0), "lm_head": ("MXFP8", VOCAB, H, 0),
             "norm": ("BF16", H, None, None)}
    for i in range(LAYERS):
        prefix = f"layers.{i}."
        for name, n in (("q", 4096), ("k", 256), ("gate", 4096), ("v", 256)):
            specs[prefix + f"self_attn.{name}_proj"] = ("BF16" if name == "v" else "NVFP4", n, H, 0)
        specs[prefix + "self_attn.o_proj"] = ("NVFP4", H, 4096, 1)
        for name in ("gate", "up"):
            specs[prefix + f"mlp.{name}_proj"] = ("NVFP4", 19968, H, 0)
        specs[prefix + "mlp.down_proj"] = ("MXFP8", H, 19968, 1)
        for name in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
            specs[prefix + name + "_layernorm"] = ("BF16", H, None, None)

    expected, recipes = {}, {}
    for name, (algo, n, k, axis) in specs.items():
        prefix = name if name == "lm_head" else BASE + name
        if algo == "BF16":
            expected[prefix + ".weight"] = ("BF16", [n, k] if k else [n], axis)
            continue
        alias = prefix.replace(BASE, "model.").replace("self_attn.gate_proj", "self_attn.output_gate_proj")
        recipes[alias] = dict(quant_algo=algo)
        if algo == "NVFP4":
            recipes[alias]["group_size"] = 16
            expected[prefix + ".weight"] = ("U8", [n, k // 2], axis)
            expected[prefix + ".weight_scale"] = ("F8_E4M3", [n, k // 16], axis)
            expected[prefix + ".weight_scale_2"] = ("F32", [], None)
            if name != "embed_tokens":
                expected[prefix + ".input_scale"] = ("F32", [], None)
        else:
            expected[prefix + ".weight"] = ("F8_E4M3", [n, k], axis)
            expected[prefix + ".weight_scale_inv"] = ("U8", [n, k // 32], axis)
    cfg = read(MODEL / "config.json")
    tc = cfg["text_config"]
    qc = read(MODEL / "hf_quant_config.json")["quantization"]
    check(qc == cfg["quantization_config"] and qc["quant_algo"] == "MIXED_PRECISION"
          and qc["quantized_layers"] == recipes and not qc["ignore"] and not qc["exclude_modules"],
          "Mixed-precision map mismatch")
    check(tc["layer_rope_theta"] == [500000.0, 500000.0, 500000.0, 0] * 13
          and tc["layer_types"] == (["sliding_attention"] * 3 + ["full_attention"]) * 13
          and [tc[k] for k in ("hidden_size", "vocab_size", "num_hidden_layers", "num_attention_heads",
                               "num_key_value_heads", "head_dim", "rms_norm_eps", "post_norm_eps",
                               "qk_scale_factor", "sliding_window", "output_multiplier",
                               "final_logit_softcapping", "tie_word_embeddings")]
          == [H, VOCAB, LAYERS, 32, 2, 128, 1e-5, 1e-8, 3.87, 2048, 0.19611613513818404, 20., False],
          "Unexpected Muse architecture")
    return expected, tc


def loader_probe():
    """Exercise the unmodified loader on shape-only tensors, without initializing distributed."""
    from vllm.model_executor.layers.quantization.modelopt import ModelOptMixedPrecisionConfig
    from vllm.model_executor.models.muse_glimmer import VocabParallelEmbedding

    quant = ModelOptMixedPrecisionConfig.from_config(read(MODEL / "hf_quant_config.json"))
    with torch.device("meta"):
        layer = VocabParallelEmbedding(VOCAB, H, params_dtype=torch.bfloat16,
                                       parallel_group=SimpleNamespace(rank_in_group=0, world_size=2))
        packed = torch.empty(VOCAB, H // 2, dtype=torch.uint8)
        try:
            layer.weight_loader(layer.weight, packed)
        except RuntimeError as exc:
            check("3328" in str(exc) and "6656" in str(exc), str(exc))
            failure = str(exc)
        else:
            raise RuntimeError("Recheck native Muse embedding support")
    return dict(quantization=quant.get_name(), embedding_method=type(layer.quant_method).__name__,
                embedding_tp0_shape=list(layer.weight.shape), checkpoint_shape=list(packed.shape),
                meta_device_weight_loader_error=failure,
                fused_qkv=quant._resolve_quant_algo("model.layers.0.self_attn.qkv_proj"),
                v_proj=quant._resolve_quant_algo("model.layers.0.self_attn.v_proj"))


def load_weights(expected):
    """Stream in physical order, hash the exact bytes consumed, slice before scale swizzling."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import swizzle_mxfp8_scale
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import swizzle_blockscale

    types = dict(U8=torch.uint8, F8_E4M3=torch.float8_e4m3fn, BF16=torch.bfloat16, F32=torch.float32)
    index = read(MODEL / "model.safetensors.index.json")
    locations = index["weight_map"]
    check(expected.keys() == locations.keys() and len(expected) == 1618, "Unexpected checkpoint keys")
    weights = [{}, {}]
    digests, seen = {}, set()
    total = 0
    for path in sorted(MODEL.glob("*.safetensors")):
        log("loading", path.name)
        with path.open("rb") as f:
            prefix = f.read(8)
            header = f.read(int.from_bytes(prefix, "little"))
            digest = hashlib.sha256(prefix + header)
            tensors = json.loads(header)
            tensors.pop("__metadata__")
            pos = 0
            for key, spec in sorted(tensors.items(), key=lambda pair: pair[1]["data_offsets"][0]):
                dtype, shape, axis = expected[key]
                start, end = spec["data_offsets"]
                check(key not in seen and path.name == locations[key] and spec["shape"] == shape
                      and spec["dtype"] == dtype and start == pos
                      and end - start == math.prod(shape) * types[dtype].itemsize, f"Bad tensor {key}")
                seen.add(key)
                pos = end
                buf = bytearray(end - start)
                check(f.readinto(buf) == len(buf), f"Truncated {key}")
                digest.update(buf)
                t = torch.frombuffer(buf, dtype=types[dtype]).view(shape)
                if not shape:
                    check(math.isfinite(t.item()) and t.item() > 0, f"Invalid scale {key}")
                    if key.endswith(".input_scale"):
                        check(t.item() == 1., f"Unexpected input scale {key}")
                shards = [t, t] if axis is None else t.chunk(2, dim=axis)
                name = key.removeprefix(BASE)
                for r in RANKS:
                    with torch.cuda.device(r):
                        x = shards[r].contiguous().cuda()
                        if name.endswith("weight_scale_inv"):
                            check(not (x == 255).any().item(), f"Invalid UE8M0 in {key}")
                            x = swizzle_mxfp8_scale(x, x.size(0), x.size(1) * 32).view(torch.float8_e8m0fnu)
                        elif dtype == "F8_E4M3":
                            check(not ((x.view(torch.uint8) & 127) == 127).any().item(), f"NaN in {key}")
                            if name.endswith("weight_scale") and not name.startswith("embed_tokens."):
                                x = swizzle_blockscale(x)
                        elif dtype == "BF16":
                            check(torch.isfinite(x).all().item(), f"Invalid BF16 in {key}")
                        weights[r][name] = x
                del shards, t, buf
            check(f.tell() == path.stat().st_size, f"Unexpected trailing bytes in {path.name}")
            digests[str(path)] = digest.hexdigest()
            total += pos
    check(len(digests) == 5 and seen == expected.keys() and total == index["metadata"]["total_size"]
          == 19667683780, "Incomplete model")
    return weights, digests


def rms(x, weight=None, *, centered=False, eps=1e-5):
    y = x.float()
    v = y.square().mean(-1, keepdim=True) + eps
    y = y * (v.rsqrt() if centered else v.pow(-0.5))
    if weight is not None:
        y = y * (weight.float() + 1 if centered else weight.float())
    return y.bfloat16()


def nv4(w, name, packed):
    data, scales = packed
    return ops.cutlass_scaled_fp4_mm(data, w[name + ".weight"], scales,
                                     w[name + ".weight_scale"], w[name + ".weight_scale_2"],
                                     torch.bfloat16)


def mx8(w, name, x):
    # Native vLLM torch quantizer and TorchMxFp8LinearKernel cuBLASLt dispatch.
    a, scale = quantize_mx8(x.contiguous(), is_sf_swizzled_layout=True)
    return torch._scaled_mm(a, w[name + ".weight"].t(),
                            scale_a=scale.view(torch.float8_e8m0fnu), scale_b=w[name + ".weight_scale_inv"],
                            out_dtype=torch.bfloat16, use_fast_accum=False)


class Model:
    """TP2 with BF16 peer copies. Rank zero owns the common residual and applies each norm once."""

    def __init__(self):
        from vllm.config import set_current_vllm_config
        from vllm.model_executor.models.muse_glimmer import LogitsProcessor, MuseGlimmerForCausalLM

        expected, tc = layout()
        self.diagnosis = loader_probe()
        self.output_multiplier = tc["output_multiplier"]
        self.final_logit_softcapping = tc["final_logit_softcapping"]
        self.lm_head = None  # already projected and gathered before compute_logits
        self.compute_logits = MuseGlimmerForCausalLM.compute_logits.__get__(self)
        with set_current_vllm_config(SimpleNamespace(model_config=None)):
            self.logits_processor = LogitsProcessor(VOCAB, logits_as_input=True)
            generic = LogitsProcessor(VOCAB, logits_as_input=True, scale=self.output_multiplier,
                                      soft_cap=self.final_logit_softcapping)
        test = torch.tensor([100.], device=0, dtype=torch.bfloat16)
        actual, reverse = self.compute_logits(test).item(), generic(None, test).item()
        check(actual == 15.0625 and reverse == 3.921875, "Unexpected Muse logit order")
        self.order = dict(order="scale -> cap", implementation="MuseGlimmerForCausalLM.compute_logits",
                          output_multiplier=self.output_multiplier, final_logit_softcapping=20.,
                          processor_scale=self.logits_processor.scale, processor_soft_cap=self.logits_processor.soft_cap,
                          raw_bf16=100., muse_result=actual, generic_cap_then_scale_result=reverse)
        self.w, self.shards = load_weights(expected)
        self.one = [torch.ones(1, device=r) for r in RANKS]
        lut = [0., .5, 1., 1.5, 2., 3., 4., 6.]
        self.lookup = [torch.tensor(lut + [-x for x in lut], device=r) for r in RANKS]
        bos = self.embedding(torch.tensor([200000], device=0))
        check(hashlib.sha256(bos.view(torch.uint8).cpu().numpy().tobytes()).hexdigest() == BOS_SHA,
              "BF16 BOS embedding mismatch")
        self.layers = []
        for i in range(LAYERS):
            prefix = f"layers.{i}."
            self.layers.append([{k[len(prefix):]: v for k, v in rank.items() if k.startswith(prefix)}
                                for rank in self.w])
        self.rope = tc["layer_rope_theta"]

    def embedding(self, ids):
        parts = []
        for r, w in enumerate(self.w):
            local = ids.to(r) - r * (VOCAB // 2)
            index = local.clamp(0, VOCAB // 2 - 1)
            data = w["embed_tokens.weight"].index_select(0, index)
            scale = w["embed_tokens.weight_scale"].view(torch.uint8).index_select(0, index)
            scale = scale.view(torch.float8_e4m3fn).float() * w["embed_tokens.weight_scale_2"]
            codes = torch.stack([data & 15, data >> 4], -1).view(len(ids), -1, 16)
            emb = (self.lookup[r][codes.long()] * scale.unsqueeze(-1)).reshape(-1, H).bfloat16()
            parts.append(emb)
        # Select the owning row to preserve the sign of quantized negative zeros.
        return torch.where((ids < VOCAB // 2).unsqueeze(-1), parts[0], parts[1].to(0))

    def head(self, hidden):
        parts = []
        inputs = (hidden, hidden.to(1))
        for r, w in enumerate(self.w):
            with torch.cuda.device(r):
                parts.append(mx8(w, "lm_head", inputs[r]))
        raw = torch.cat([parts[0], parts[1].to(0)], dim=-1)
        return self.compute_logits(raw), raw


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


class Batch:
    """Right-padded prefill. Each decode row appends at its true length. All windows exceed the run."""

    def __init__(self, model, prompts):
        self.model = model
        self.b = len(prompts)
        self.width = max(map(len, prompts))
        self.capacity = self.width + (512 if self.b == 1 else N)
        check(self.capacity <= 2048, "Long context requires an explicit sliding window")
        self.ids = torch.tensor([ids + [200018] * (self.width - len(ids)) for ids in prompts], device=0)
        self.lengths = torch.tensor(list(map(len, prompts)), device=0)
        self.offsets = torch.arange(self.b, device=0) * self.width + self.lengths - 1
        self.kv = [torch.zeros(LAYERS, 2, self.b, self.capacity, 128, dtype=torch.bfloat16, device=r)
                   for r in RANKS]
        self.rows = [torch.arange(self.b, device=r) for r in RANKS]
        self.slots = [torch.arange(self.capacity, device=r) for r in RANKS]
        freq = 1. / (500000. ** (torch.arange(64, device=0).float() / 64))
        phase = torch.outer(self.slots[0].float(), freq).repeat(1, 2)
        self.trig = [(phase.cos().bfloat16().to(r), phase.sin().bfloat16().to(r)) for r in RANKS]

    def attention(self, r, i, w, x, pos, mask, trig, prefill):
        packed = ops.scaled_fp4_quant(x, self.model.one[r])
        q = nv4(w, "self_attn.q_proj", packed).view(-1, 16, 128)
        k = nv4(w, "self_attn.k_proj", packed).view(-1, 1, 128)
        v = torch.nn.functional.linear(x, w["self_attn.v_proj.weight"])
        gate = nv4(w, "self_attn.gate_proj", packed)
        q, k = rms(q) * 3.87, rms(k)
        if self.model.rope[i]:
            q, k = rotate(q, *trig), rotate(k, *trig)

        keys, values = self.kv[r][i].unbind()
        if prefill:
            keys = keys[:, :self.width]
            values = values[:, :self.width]
            keys.copy_(k.view_as(keys))
            values.copy_(v.view_as(values))
        else:
            keys[self.rows[r], pos] = k[:, 0]
            values[self.rows[r], pos] = v
        scores = torch.bmm(q.view(self.b, -1, 128), keys.transpose(1, 2)) * (128 ** -0.5)
        scores.masked_fill_(mask, -math.inf)
        prob = scores.softmax(-1, dtype=torch.float32).bfloat16()
        output = torch.bmm(prob, values).view(-1, 2048) * gate.sigmoid()
        return nv4(w, "self_attn.o_proj", ops.scaled_fp4_quant(output, self.model.one[r]))

    def forward(self, ids, positions, prefill=False):
        x = rms(self.model.embedding(ids.reshape(-1)))
        args = []
        for r in RANKS:
            pos = positions.to(r)
            trig = [t.index_select(0, pos).unsqueeze(1) for t in self.trig[r]]
            if prefill:
                mask = self.slots[r][:self.width] > pos.view(self.b, -1, 1)
                mask = mask.repeat_interleave(16, dim=1)
            else:
                mask = self.slots[r] > pos.view(self.b, 1, 1)
            args.append((pos, mask, trig, prefill))
        for i, weights in enumerate(self.model.layers):
            norms = weights[0]
            u = rms(x, norms["input_layernorm.weight"], centered=True)
            inputs = (u, u.to(1))
            a = []
            for r, w in enumerate(weights):
                with torch.cuda.device(r):
                    a.append(self.attention(r, i, w, inputs[r], *args[r]))
            x = x + rms(a[0] + a[1].to(0), norms["post_attention_layernorm.weight"],
                        centered=True, eps=1e-8)
            u = rms(x, norms["pre_feedforward_layernorm.weight"], centered=True)
            inputs = (u, u.to(1))
            m = []
            for r, w in enumerate(weights):
                with torch.cuda.device(r):
                    packed = ops.scaled_fp4_quant(inputs[r], self.model.one[r])
                    gate = nv4(w, "mlp.gate_proj", packed)
                    up = nv4(w, "mlp.up_proj", packed)
                    m.append(mx8(w, "mlp.down_proj", torch.nn.functional.silu(gate) * up))
            x = x + rms(m[0] + m[1].to(0), norms["post_feedforward_layernorm.weight"],
                        centered=True, eps=1e-8)
        return rms(x, self.model.w[0]["norm.weight"])

    def prefill(self):
        positions = self.slots[0][:self.width].repeat(self.b)
        hidden = self.forward(self.ids, positions, prefill=True)
        return self.model.head(hidden.index_select(0, self.offsets)), hidden


def score(output):
    logits, raw = output
    lp = logits.log_softmax(-1, dtype=torch.float32)
    # Stable over ALL vocabulary columns, including ties at the top-k boundary.
    ids = lp.argsort(dim=-1, descending=True, stable=True)[:, :K].contiguous()
    top = lp.gather(1, ids)
    valid = torch.isfinite(raw).all() & torch.isfinite(logits).all() & torch.isfinite(lp).all()
    return logits.argmax(-1), ids, top, valid, lp


def pairs(ids, values):
    return [[i, v] for i, v in zip(ids, values, strict=True)]


def probe(batch):
    output, hidden = batch.prefill()
    token, ids, lp, finite, _ = score(output)
    logits, raw = output
    scale, cap = batch.model.output_multiplier, batch.model.final_logit_softcapping
    expected = cap * torch.tanh((raw * scale) / cap)
    reversed_order = (cap * torch.tanh(raw / cap)) * scale
    check(torch.equal(logits, expected) and torch.isfinite(raw).all().item(), "Scale/cap mismatch")
    different = (logits != reversed_order).sum().item()
    check(different > 0, "Inconclusive cap-order test")

    # Row j predicts input j+1. The last prefill row was projected separately
    # with the very same head shape as a normal one-token completion.
    _, prompt_ids, prompt_top, ok, full = score(batch.model.head(hidden[:-1]))
    observed = batch.ids[0, 1:]
    actual = full.gather(1, observed[:, None]).flatten()
    check((ok & finite).item(), "Nonfinite prompt distribution")
    prompt_lp = [None] + [
        dict(token_id=i, logprob=p, top_logprobs=pairs(top_ids, top_values))
        for i, p, top_ids, top_values in zip(observed.tolist(), actual.tolist(), prompt_ids.tolist(),
                                            prompt_top.tolist(), strict=True)
    ]
    return dict(prompt_logprobs=prompt_lp,
                last_prompt_token_top_logprobs=prompt_lp[-1]["top_logprobs"],
                last_prompt_token_logprob=prompt_lp[-1]["logprob"],
                next_token_top_logprobs=pairs(ids[0].tolist(), lp[0].tolist()),
                probe_token_id=token.item(), cap_then_scale_different_logits=different)


def sync():
    for r in RANKS:
        torch.cuda.synchronize(r)


def generate(batch):
    history, times = [], []
    for cache in batch.kv:
        cache.zero_()
    sync()
    start = time.perf_counter_ns()
    for step in range(N):
        if step == 0:
            output, _ = batch.prefill()
        else:
            x = batch.forward(selected, batch.lengths + (step - 1))
            output = batch.model.head(x)
        selected, indices, values, valid, _ = score(output)
        history.append((selected, indices, values, valid))
        sync()
        times.append(time.perf_counter_ns())
    prefill = (times[0] - start) / 1e6
    decode_ms = (times[-1] - times[0]) / 1e6
    sampled, top_ids, top_lp, finite = (torch.stack(column) for column in zip(*history, strict=True))
    check(finite.all().item(), "Nonfinite head, logits or raw logprobs")
    check(torch.equal(sampled, top_ids[:, :, 0]), "Greedy argmax disagrees with sorted logprobs")
    timing = dict(prefill_ms=prefill, decode_ms=decode_ms, tok_s=1000 * N * batch.b / (prefill + decode_ms),
                  decode_tok_s=1000 * (N - 1) * batch.b / decode_ms, decode_steps=N - 1,
                  ms_per_step=decode_ms / (N - 1))
    result = dict(timing=timing, generated_token_ids=sampled.T.tolist(),
                  stream_steps=[[batch.b, (t - prev) / 1e6] for prev, t in zip([start] + times[:-1], times)])
    if batch.b == 1:
        result["top_logprobs"] = [pairs(ids, values) for ids, values in
                                  zip(top_ids[:, 0].tolist(), top_lp[:, 0].tolist(), strict=True)]
    else:
        result["distribution_sha256"] = hashlib.sha256(
            top_ids.cpu().numpy().tobytes() + top_lp.cpu().numpy().tobytes()).hexdigest()
    return result


def medians(trials):
    return {field: median(t[field] for t in trials) for field in trials[0]}


def measure(batch, name):
    log(name, "warmup", batch.b, "x", batch.width)
    warmup = generate(batch)
    trials = [generate(batch) for _ in range(REPEATS)]
    field = "top_logprobs" if batch.b == 1 else "distribution_sha256"
    for n, run in enumerate(trials):
        check(warmup["generated_token_ids"] == run["generated_token_ids"], f"{name} trial {n}: ID drift")
        check(warmup[field] == run[field], f"{name} trial {n}: score drift")
    timings = [r["timing"] for r in trials]
    summary = medians(timings)
    chosen = next(r for r in trials if r["timing"]["tok_s"] == summary["tok_s"])
    log(name, f"{summary['tok_s']:.3f} tok/s")
    return dict(**chosen["timing"], stream_steps=chosen["stream_steps"], trial_timings=timings,
                median_metrics=summary, warmup_timing=warmup["timing"], identical_token_ids=True,
                identical_top_logprobs=True, generated_token_ids=chosen["generated_token_ids"],
                **{field: chosen[field]})


def worker_env():
    env = {
        "PATH": f"{VENV}/bin:/usr/local/bin:/usr/bin:/bin", "LC_ALL": "C.UTF-8",
        "CUDA_HOME": "/usr/local/cuda-13.3", "LD_LIBRARY_PATH": "/usr/local/cuda-13.3/lib64",
        "CUDA_VISIBLE_DEVICES": "0,1", "CUDA_CACHE_DISABLE": "1", "USE_PYTORCH_KERNEL_CACHE": "0",
        "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
        "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "TORCHINDUCTOR_FORCE_DISABLE_CACHES": "1",
    }
    for name in ("HOME", "TMPDIR", "XDG_CACHE_HOME", "HF_HOME", "TORCHINDUCTOR_CACHE_DIR",
                 "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT", "CUTE_DSL_CACHE_DIR", "CUTE_EXPERIMENTAL_DSL_CACHE_DIR"):
        env[name] = str(OUT)
    raw = subprocess.check_output(["bash", "-ec", f"source {PROFILE} && exec env -0"],
                                  cwd=OUT, env=env, text=True)
    return dict(pair.split("=", 1) for pair in raw.split("\0") if pair)


def argv(mode):
    return [str(VENV / "bin/python"), "-B", "-u", str(SCRIPT), "--worker", mode]


def gpu_state():
    def smi(*args):
        return subprocess.check_output(["nvidia-smi", *args], text=True, timeout=15)

    def query(kind, fields):
        output = smi(f"--query-{kind}={fields}", "--format=csv,noheader,nounits")
        return list(csv.reader(output.splitlines(), skipinitialspace=True))

    cards = [
        dict(index=int(i), name=name, uuid=uuid, driver=driver, pci_bus_id=pci,
             total_mib=int(total), used_mib=int(used))
        for i, name, uuid, driver, pci, total, used in
        query("gpu", "index,name,uuid,driver_version,pci.bus_id,memory.total,memory.used")
    ]
    processes = query("compute-apps", "gpu_uuid,pid,process_name,used_memory")
    return dict(timestamp_utc=utc(), gpus=cards, compute_processes=processes,
                process_count=len(processes), nvidia_smi=smi())


def idle(state):
    return (state["process_count"] == 0 and state["compute_processes"] == []
            and "No running processes found" in state["nvidia_smi"]
            and [(c["index"], c["used_mib"], c["total_mib"]) for c in state["gpus"]]
            == [(0, 2, 16311), (1, 2, 16311)])


def require_idle(wait=0):
    deadline = time.monotonic() + wait
    while True:
        state = gpu_state()
        if idle(state):
            log("0 compute processes, both GPUs 2 MiB / 16311 MiB")
            return state
        check(time.monotonic() < deadline, state["nvidia_smi"])
        time.sleep(1)


def stop_tree(proc):
    # Our dedicated process is a Linux child subreaper. Also reap workers
    # which might have created another session during an interrupted boot.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        children = psutil.Process().children(recursive=True)
        if not children:
            return
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass
        for child in children:
            try:
                child.send_signal(sig)
            except psutil.NoSuchProcess:
                pass
        if proc is not None:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                continue
        psutil.wait_procs(children, timeout=10)
    check(not psutil.Process().children(recursive=True), "Surviving worker processes")


def boot(mode, env):
    proc = None
    record = dict(argv=argv(mode), started_utc=utc())
    log("starting", mode)
    try:
        start = time.perf_counter_ns()
        proc = subprocess.Popen(record["argv"], cwd=OUT, env=env, start_new_session=True,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
        data, _ = proc.communicate(timeout=1800)
        check(proc.returncode == 0, f"{mode} exited {proc.returncode}: {data[-1000:]!r}")
        result = json.loads(data.splitlines()[-1])
        record.update(result.pop("runtime"))
        record["boot_s"] = (record.pop("ready_ns") - start) / 1e9
        record["first_prefill_ready_s"] = (record.pop("prefill_ns") - start) / 1e9
        record["finished_utc"] = utc()
    finally:
        saved = {s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        try:
            try:
                stop_tree(proc)
            finally:
                record["after_shutdown"] = require_idle(wait=45)
        finally:
            for sig, handler in saved.items():
                signal.signal(sig, handler)
    return record, result


def trajectory_digest(row):
    data = [row["generated_token_ids"], row["top_logprobs"]]
    return hashlib.sha256(json.dumps(data, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def first_answer(batch, prefix, tokenizer):
    """Continue the cold KV state only for an untimed ATEM quality check."""
    ids = prefix.copy()
    header = [328, 76976, 200023]  # " to=user<|message|>"
    while True:
        start = next((i + len(header) for i in range(len(ids)) if ids[i:i+3] == header), None)
        if start is not None:
            stop = next((i for i in range(start, len(ids)) if ids[i] in (200008, 200001, 200007)), None)
            if stop is not None or len(ids) - start >= 192:
                return dict(first_user_token_index=start, answer=decode(tokenizer, ids[start:stop]),
                            end_token_id=ids[stop] if stop is not None else None,
                            continuation_token_ids=ids[N:])
        check(len(ids) < 512, "No substantive ATEM user channel within the quality check budget")
        x = batch.forward(torch.tensor([ids[-1]], device=0), batch.lengths + (len(ids) - 1))
        logits, raw = batch.model.head(x)
        check((torch.isfinite(raw).all() & torch.isfinite(logits).all()).item(), "Nonfinite continuation")
        ids.append(logits.argmax(-1).item())


def run_worker(mode):
    global torch, ops, quantize_mx8
    tempfile.tempdir = str(OUT)
    import torch
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        _mxfp8_e4m3_quantize_torch as quantize_mx8,
    )

    check(torch.cuda.device_count() == 2 and all(torch.cuda.can_device_access_peer(r, 1-r)
          and torch.cuda.get_device_capability(r) == (12, 0) for r in RANKS), "Expected SM120 peer access")
    torch.manual_seed(PARAMS["seed"])
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    prompts, tokenizer = render()
    with torch.inference_mode():
        load_start = time.perf_counter()
        model = Model()
        sync()
        runtime = dict(ready_ns=time.perf_counter_ns(), weight_load_s=time.perf_counter() - load_start,
                       ready_utc=utc(), loader_probe=model.diagnosis, logit_transform=model.order,
                       weights_sha256=model.shards, bos_bf16_sha256=BOS_SHA, torch_cuda=torch.version.cuda,
                       python=sys.version, capability=[list(torch.cuda.get_device_capability(r)) for r in RANKS])
        # Both boots exercise a real prefill to initialize lazy CUDA libraries.
        first = Batch(model, [prompts["p0_hello"]["input_token_ids"]])
        first_output, _ = first.prefill()
        score(first_output)
        sync()
        runtime.update(prefill_ns=time.perf_counter_ns(), ready_gpus=gpu_state()["gpus"])
        results = dict(runtime=runtime, prompts=prompts, trajectories={}, quality={})
        rows = {}
        for key, prompt in prompts.items():
            ids = prompt["input_token_ids"]
            batch = Batch(model, [ids])
            row = generate(batch) if mode == "cold" else measure(batch, key)
            row["generated_token_ids"], = row["generated_token_ids"]
            row["input_token_ids"] = ids
            row["text"] = decode(tokenizer, row["generated_token_ids"])
            log(mode, key, repr(row["text"]))
            results["trajectories"][key] = trajectory_digest(row)
            if mode == "cold":
                answer = first_answer(batch, row["generated_token_ids"], tokenizer)
                log(key, "first user answer", repr(answer["answer"]))
                results["quality"][key] = answer
            else:
                row.update(probe(batch))
                check(row["next_token_top_logprobs"] == row["top_logprobs"][0], f"{key}: probe mismatch")
                rows[key] = row
        if mode == "warm":
            results.update(golden=rows, batches={})
            for size in (4, 8):
                keys = list(prompts) * (size // 4)
                batch = Batch(model, [prompts[k]["input_token_ids"] for k in keys])
                result = measure(batch, f"B={size}")
                results["batches"][str(size)] = dict(prompt_keys=keys, **result)
        runtime["peak_allocated_mib"] = [torch.cuda.max_memory_allocated(r) / 2**20 for r in RANKS]
    print(json.dumps(results, ensure_ascii=False, allow_nan=False, separators=(",", ":")), flush=True)


def versions():
    return {p: version(p) for p in ("vllm", "torch", "transformers", "tokenizers", "psutil",
                                     "nvidia-cublas", "nvidia-cuda-runtime")}


def hashes():
    model_files = ("config.json", "hf_quant_config.json", "generation_config.json",
                   "model.safetensors.index.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja")
    sources = ("models/muse_glimmer.py", "layers/logits_processor.py", "layers/vocab_parallel_embedding.py",
               "layers/quantization/modelopt.py", "layers/quantization/utils/mxfp8_utils.py",
               "layers/quantization/utils/nvfp4_utils.py")
    vllm = SITE / "vllm"
    inputs = [MODEL / name for name in model_files] + [PROFILE, vllm / "_custom_ops.py",
              vllm / "_C_stable_libtorch.abi3.so", *(vllm / "model_executor" / n for n in sources)]
    return {str(path): sha256(path) for path in inputs}


def check_top(top, label):
    check(len(top) == len({i for i, _ in top}) == K
          and all(type(i) is int and 0 <= i < VOCAB and math.isfinite(v) and -100 < v <= 0 for i, v in top)
          and top == sorted(top, key=lambda pair: (-pair[1], pair[0]))
          and math.fsum(math.exp(v) for _, v in top) <= 1.0001, f"{label}: invalid top-{K}")


def check_timing(row, b):
    trials = row["trial_timings"]
    check(len(trials) == REPEATS and row["median_metrics"] == medians(trials), "Median mismatch")
    for t in [*trials, row["warmup_timing"]]:
        p, d = t["prefill_ms"], t["decode_ms"]
        check(p > 0 and d > 0 and t["decode_steps"] == N - 1 and math.isclose(t["ms_per_step"], d / (N-1))
              and math.isclose(t["tok_s"], N * b * 1000 / (p + d))
              and math.isclose(t["decode_tok_s"], (N-1) * b * 1000 / d), "Rate mismatch")
    trial = next(t for t in trials if t["tok_s"] == row["median_metrics"]["tok_s"])
    steps = row["stream_steps"]
    check(all(row[k] == v for k, v in trial.items()) and len(steps) == N
          and all(n == b and ms > 0 for n, ms in steps) and steps[0][1] == row["prefill_ms"]
          and math.isclose(math.fsum(ms for _, ms in steps[1:]), row["decode_ms"]), "Mixed timing trials")
    check(row["identical_token_ids"] and row["identical_top_logprobs"], "Repeatability failure")


def check_answer(key, ids, quality, tokenizer):
    full = ids + quality["continuation_token_ids"]
    start = quality["first_user_token_index"]
    check(3 <= start < len(full) <= 512 and full[start-3:start] == [328, 76976, 200023],
          f"{key}: missing user answer")
    end = next((j for j in range(start, len(full)) if full[j] in (200001, 200007, 200008)), len(full))
    text = decode(tokenizer, full[start:end])
    check(text == quality["answer"] and "\ufffd" not in text
          and quality["end_token_id"] == (full[end] if end < len(full) else None),
          f"{key}: invalid answer decode")
    # Domain checks on the first real answer, ignoring anything forced past EOS.
    good = {
        "p0_hello": "hello" in text.lower() or "hi" in text.lower(),
        "p1_code": "__global__" in text and "threadIdx" in text,
        "p2_ko": sum("가" <= c <= "힣" for c in text) >= 20 and "GPU" in text,
        "p3_reason": "410" in text,
    }
    check(good[key], f"{key}: inspect ATEM answer {text!r}")


def summarize(prompts, rows, meta, tokenizer):
    check(prompts.keys() == rows.keys() == PROMPTS.keys(), "Prompt set mismatch")
    steps = scores = 0
    verification = {}
    for key, row in rows.items():
        ids = row["input_token_ids"]
        out = row["generated_token_ids"]
        check(ids == prompts[key]["input_token_ids"] and len(out) == N
              and row["text"] == decode(tokenizer, out), f"{key}: wrong input or output")
        check_timing(row, 1)
        for tid, top in zip(out, row["top_logprobs"], strict=True):
            check_top(top, key)
            check(top[0][0] == tid, f"{key}: top-1 mismatch")
            steps += 1
            scores += len(top)
        probe_rows = row["prompt_logprobs"]
        check(len(probe_rows) == len(ids) and probe_rows[0] is None, f"{key}: probe length")
        for tid, p in zip(ids[1:], probe_rows[1:], strict=True):
            check_top(p["top_logprobs"], key)
            observed = p["logprob"]
            candidates = dict(p["top_logprobs"])
            check(p["token_id"] == tid and -100 < observed <= 0
                  and (candidates[tid] == observed if tid in candidates else observed <= min(candidates.values())),
                  f"{key}: misaligned input token {tid}")
        check(row["last_prompt_token_top_logprobs"] == probe_rows[-1]["top_logprobs"]
              and row["last_prompt_token_logprob"] == probe_rows[-1]["logprob"]
              and row["probe_token_id"] == out[0] and row["next_token_top_logprobs"] == row["top_logprobs"][0],
              f"{key}: probe mismatch")
        check(0 < row["cap_then_scale_different_logits"] <= VOCAB, f"{key}: inconclusive logit order")
        check_answer(key, out, meta["quality"][key], tokenizer)
        digest = trajectory_digest(row)
        check(all(boot["trajectories"][key] == digest for boot in meta["boots"].values()),
              f"{key}: cold/warm mismatch")
        verification[key] = dict(probe_matches_first_top20=True, identical_token_ids=True,
                                 identical_top_logprobs=True, trajectory_sha256=digest,
                                 prompt_tokens_scored=len(ids)-1, top1_matches=len(out),
                                 scale_then_cap_matches=VOCAB,
                                 cap_then_scale_differences=row["cap_then_scale_different_logits"])
    check(set(meta["batch_throughput"]) == {"4", "8"}, "Missing batch result")
    for size, result in meta["batch_throughput"].items():
        b = int(size)
        check_timing(result, b)
        check(result["prompt_keys"] == list(prompts) * (b // 4) and len(result["generated_token_ids"]) == b
              and all(len(seq) == N and all(0 <= i < VOCAB for i in seq)
                      for seq in result["generated_token_ids"]), f"B={b}: invalid batch")
    throughput = {k: {f: r["median_metrics"][f] for f in ("prefill_ms", "decode_ms", "tok_s", "decode_tok_s")}
                  for k, r in rows.items()}
    return dict(verification=verification, throughput=dict(spec_off=throughput),
                verification_summary=dict(generated_steps=steps, top1_matches=steps,
                                          finite_generated_logprobs=scores, nonfinite_count=0,
                                          median_trial_and_rate_identities=True, probe_matches_first_top20=True,
                                          cold_warm_identical=True, warmup_and_three_trials_identical=True,
                                          tokenizer_round_trip=True, answer_content_checks=True))


def check_inputs(meta):
    check(meta["generator_sha256"] == sha256(SCRIPT) and meta["config_sha256"] == hashes(),
          "Generator, model configuration or runtime source mismatch")
    check(meta["versions"] == versions() and meta["vllm_version"] == version("vllm")
          and meta["sampling"] == {"spec_off": PARAMS, "probe": PROBE} and meta["chat_template_kwargs"] == CHAT
          and meta["warmups_per_prompt"] == 1 and meta["measured_trials_per_prompt"] == REPEATS,
          "Runtime version, sampling or template mismatch")
    check(idle(meta["before_start"]) and idle(meta["after_shutdown"]), "Invalid idle GPU proof")
    check(set(meta["weights_sha256"]) == {str(p) for p in MODEL.glob("*.safetensors")}
          and len(meta["weights_sha256"]) == 5, "Missing weight digests")
    check(set(meta["boots"]) == {"cold", "warm"}, "Missing boot")
    for mode, boot_data in meta["boots"].items():
        check(idle(boot_data["after_shutdown"]) and boot_data["argv"] == argv(mode)
              and 0 < boot_data["weight_load_s"] < boot_data["boot_s"] < boot_data["first_prefill_ready_s"]
              and boot_data["weights_sha256"] == meta["weights_sha256"]
              and boot_data["bos_bf16_sha256"] == BOS_SHA
              and boot_data["logit_transform"] == meta["logit_transform"]
              and boot_data["logit_transform"]["order"] == "scale -> cap"
              and boot_data["logit_transform"]["muse_result"] == 15.0625,
              f"{mode}: invalid runtime evidence")


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def validate(prompts, rows, meta):
    check_inputs(meta)
    # No GPU context in the controller or read-only verifier.
    os.environ.update(worker_env())
    os.environ.update(USE_TORCH="0", USE_TF="0", USE_FLAX="0", CUDA_VISIBLE_DEVICES="")
    tempfile.tempdir = str(OUT)
    canonical, tok = render()
    check(prompts == canonical, "ATEM rendering changed")
    return summarize(prompts, rows, meta, tok)


def verify(weights=False):
    meta_path = OUT / "baseline_meta.json"
    meta = read(meta_path)
    check(set(meta["sha256"]) == {"prompts.json", "golden_spec_off.json"}, "Bad fixture manifest")
    for path, digest in meta["sha256"].items():
        check(sha256(OUT / path) == digest, f"SHA-256 mismatch: {path}")
        print(digest, path)
    if weights:
        for path, digest in meta["weights_sha256"].items():
            check(sha256(Path(path)) == digest, f"Weight checksum failed: {path}")
            print(digest, path)
    prompts, rows = read(OUT / "prompts.json"), read(OUT / "golden_spec_off.json")
    json.dumps([prompts, rows, meta], allow_nan=False)
    expected = validate(prompts, rows, meta)
    check(all(meta[k] == v for k, v in expected.items()), "Verification summary mismatch")
    print(sha256(meta_path), meta_path.name)
    print("Verified", expected["verification_summary"])


def publish(prompts, rows, meta):
    meta.update(validate(prompts, rows, meta))
    files = {"prompts.json": encode(prompts), "golden_spec_off.json": encode(rows)}
    meta["sha256"] = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    # Validate everything in memory first. Write only the three authorized paths, manifest last.
    files["baseline_meta.json"] = encode(meta)
    for name, payload in files.items():
        path = OUT / name
        check(not path.is_symlink(), f"Unexpected symlink at {path}")
        path.write_bytes(payload)
        check(sha256(path) == hashlib.sha256(payload).hexdigest(), f"Write failed: {path}")
    verify()


def main():
    check(Path(sys.prefix) == VENV, f"Use {VENV}/bin/python -B")
    args = sys.argv[1:]
    if args in (["--verify"], ["--verify-weights"]):
        return verify(weights=args == ["--verify-weights"])
    if args in (["--worker", "cold"], ["--worker", "warm"]):
        return run_worker(args[1])
    check(not args, f"Usage: {SCRIPT.name} [--verify | --verify-weights]")
    OUT.mkdir(parents=True, exist_ok=True)
    lock = os.open(OUT, os.O_RDONLY | os.O_DIRECTORY)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check(ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) == 0, "Cannot adopt orphaned workers")

    def interrupt(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    env = worker_env()
    meta = dict(
        started_utc=utc(), before_start=require_idle(), model=str(MODEL), venv=str(VENV),
        generator_sha256=sha256(SCRIPT), config_sha256=hashes(), vllm_version=version("vllm"),
        versions=versions(), argv=sys.orig_argv, env=env, worker_cwd=str(OUT), server=None, boots={},
        flags=dict(tensor_parallel_size=2, pipeline_parallel_size=1, language_model_only=True,
                   kv_cache_dtype="bfloat16", speculative_decoding=False, prefix_caching=False,
                   allow_bf16_reduced_precision_reduction=False),
        sampling=dict(spec_off=PARAMS, probe=PROBE), chat_template_kwargs=CHAT,
        warmups_per_prompt=1, measured_trials_per_prompt=REPEATS,
        method={
            "runtime": "Single-process eager PyTorch + vLLM on CUDA 0,1. No HTTP server. "
                       "The two installed environments had identical Muse, ModelOpt and logits processor source. "
                       "Both lack a packed embedding loader in MuseGlimmerModel. The meta-device test uses the "
                       "installed TP rank-zero VocabParallelEmbedding.weight_loader and checkpoint shapes.",
            "loader": "Read all 1618 tensors by safetensors offset. Validate both quantization maps. "
                      "Select packed NVFP4 embedding rows by vocab owner, low nibble first, FP32 scales to BF16. "
                      "Use vLLM scaled_fp4_quant (input_scale=1) and cutlass_scaled_fp4_mm with distinct Q/K "
                      "global scales, BF16 V, NVFP4 attention gate from self_attn.gate_proj. "
                      "MXFP8 down/head use weight_scale_inv as UE8M0, vLLM _mxfp8_e4m3_quantize_torch "
                      "and torch._scaled_mm with swizzled scales and BF16 output.",
            "forward": "One KV and 16 Q heads per rank, BF16 peer copies, norm and residual on GPU 0. "
                       "Sum BF16 row-parallel partials before post-norm. FP32 RMS reductions, BF16 RoPE and "
                       "eager attention with FP32 softmax. All lengths are below the 2048-token window. "
                       "Pass gathered BF16 MXFP8 head output through vLLM LogitsProcessor(logits_as_input=True) "
                       "with default scale and cap inside the installed Muse compute_logits method.",
            "boot_s": "Parent Popen to synchronized weights and checked BOS. Cold and warm are consecutive "
                      "fresh workers, without OS cache eviction. first_prefill_ready_s includes a p0 prefill.",
            "timing": "Synchronized wall time through greedy selection and raw top-20 on GPU. Start with empty "
                      "KV. Excludes tokenization, data export, probe and quality continuation. "
                      "Flat fields and stream_steps use the median tok_s trial. median_metrics gives individual "
                      "field medians. stream_steps contains [tokens, ms] per forward step.",
            "prefill_ms": "Start to first generated ID. decode_ms spans the remaining 63 IDs.",
            "tok_s": "1000*B*64/(prefill_ms+decode_ms). decode_tok_s = 1000*B*63/decode_ms.",
            "batch_throughput": "Synchronous concurrent sequences, four prompts in order, twice for B=8. "
                                "Right-padded prefill with true end positions. Throughput is aggregate. "
                                "Verify repetitions within each shape, independent of B=1 trajectories.",
            "top_logprobs": "FP32 log_softmax over all 202048 final logits. Sort by (-logprob, token_id) "
                            "before truncating. Independently compare greedy argmax. No stopping at EOS.",
            "probe": "Fresh one-token prefill. prompt_logprobs[j] predicts input j from positions <j. "
                     "next_token_top_logprobs predicts after the last input. Check both orders of scale/cap "
                     "on the entire last-position vector.",
            "chat": "Pair 3A user messages, native ATEM with frozen date and reasoning_strength=none to "
                    "encourage short replies. Muse can still begin with to=self. All 64 raw tokens retained.",
            "quality": "Untimed continuation of the identical cold B=1 KV state for answer inspection. "
                       "Stop at the first user channel terminator or 192 answer tokens. "
                       "first_user_token_index counts from the first generated ID, starting at zero.",
            "repeatability": "Cold vs warm hash of compact JSON [generated_token_ids,top_logprobs]. "
                             "Warmup and three trials compared exactly. Batch hashes concatenate int64 top IDs "
                             "and FP32 logprobs in [step,batch,rank] order.",
        },
    )
    cold, reference = boot("cold", env)
    warm, result = boot("warm", env)
    check(reference["prompts"] == result["prompts"], "Chat changed between boots")
    for record, data in [(cold, reference), (warm, result)]:
        record["trajectories"] = data["trajectories"]
    meta.update(boots=dict(cold=cold, warm=warm), weights_sha256=warm["weights_sha256"],
                logit_transform=warm["logit_transform"], quality=reference["quality"],
                batch_throughput=result["batches"], after_shutdown=require_idle(), completed_utc=utc())
    publish(result["prompts"], result["golden"], meta)
    log("published", OUT)


if __name__ == "__main__":
    main()
