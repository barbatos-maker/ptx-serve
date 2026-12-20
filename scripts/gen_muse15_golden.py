#!/hdd/tools/vllm-qwen4/.venv/bin/python -B
"""CT211 TP2 Muse Glimmer 1.5 NVFP4 + DFlash2-16 reference.

    source /etc/profile.d/barbatos-rust-cuda.sh
    ./scripts/gen_muse15_golden.py
    ./scripts/gen_muse15_golden.py --verify
    ./scripts/gen_muse15_golden.py --verify-weights

One isolated eager CUDA worker at a time. Render, load, run both independent
greedy paths and check the traces before publishing. No server or JIT kernels.
Verification only needs the CPU and the installed tokenizer.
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

OUT = Path("/data/barbatos-serve/fixtures/muse15_golden")
MODEL = Path("/hdd/model/Muse-Glimmer-1.5-30B-NVFP4")
DRAFT = MODEL.with_name(MODEL.name + "-assistant")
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
CHAT = dict(add_generation_prompt=True, current_date="2026-12-20", reasoning_effort="low")
N, K, REPEATS = 64, 20, 3
PARAMS = dict(temperature=0.0, seed=0, max_tokens=N, ignore_eos=True,
              logprobs=K, logprobs_mode="raw_logprobs", skip_special_tokens=False)
PROBE = dict(PARAMS, max_tokens=1, prompt_logprobs=K)
MODES = dict(spec_off=PARAMS, dflash2=dict(PARAMS, max_tokens=128, logprobs=10))
BLOCK, MASK, TAPS = 16, 201818, [1, 13, 25, 37, 49]
DRAFT_CONFIG = dict(block_size=BLOCK, mask_token_id=MASK, target_layer_ids=TAPS,
                    conv_kernel_size=2, conv_group_size=16, selector_rank=256, selector_top_k=16)
GLOBAL = list(range(3, 52, 4))
RANKS = (0, 1)
H, VOCAB, LAYERS = 6656, 202048, 52
BASE = "model.language_model."
BOS_SHA = "ad5a1c768d9f608e16c5c37b3ee060c0f16448693b609d362df04f212db13fb4"
MASK_SHA = "ad56d9031086233c6ab735c31e315a88030d5294f477baf292320d15ab45990e"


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
              and "Reasoning strength: 8." in rendered, f"{key}: ATEM round trip")
        prompts[key] = dict(prompt=text, messages=messages, rendered_text=rendered, input_token_ids=ids)
    return prompts, tok


def layout(root):
    """Construct text tensor contracts independently of the index and headers."""
    draft = root == DRAFT
    cfg = read(root / "config.json")
    qc = read(root / "hf_quant_config.json")["quantization"]
    check(cfg["quantization_config"] == dict(quant_method="modelopt", **qc)
          and qc["kv_cache_quant_algo"] is None, f"{root}: quantization contract")
    tc = cfg if draft else cfg["text_config"]
    check([tc[k] for k in ("hidden_size", "intermediate_size", "vocab_size", "num_hidden_layers",
                           "num_attention_heads", "num_key_value_heads", "head_dim", "rms_norm_eps",
                           "sliding_window", "tie_word_embeddings", "attention_bias")]
          == [H, 19968, VOCAB, 5 if draft else LAYERS, 32, 8 if draft else 2, 128, 1e-5, 2048, False, False]
          and tc["rope_parameters"] == dict(rope_theta=500000., rope_type="default"),
          f"{root}: unexpected model architecture")
    if draft:
        check(cfg["architectures"] == ["DFlash2DraftModel"] and cfg["dflash_config"] == DRAFT_CONFIG
              and cfg["num_target_layers"] == LAYERS and not cfg["is_causal"] and cfg["use_sliding_window"]
              and cfg["layer_types"] == ["sliding_attention"] * 5 and cfg["hidden_act"] == "silu"
              and qc["quant_algo"] == "W4A16_NVFP4" and qc["group_size"] == 16
              and qc["exclude_modules"] == ["candidate_selector*", "*attention_conv*", "*mlp_conv*",
                                             "*embed_tokens*", "*lm_head*"], "Unexpected draft config")
    else:
        qat = read(root / "qat_quantization_spec.json")
        kv = qat["kv_cache"]
        check(qat["global_nope_layer_indices"] == GLOBAL
              and qat["sliding_window_layer_indices"] == [i for i in range(LAYERS) if i not in GLOBAL]
              and kv["format"] == "nvfp4" and kv["global_scale"].startswith("unit (1.0 fixed")
              and kv["block_size"] == 16 and kv["block_scale_format"] == "fp8_e4m3fn", "QAT KV contract")
        check(tc["layer_rope_theta"] == [500000., 500000., 500000., 0] * 13
              and tc["layer_types"] == (["sliding_attention"] * 3 + ["full_attention"]) * 13
              and [tc[k] for k in ("post_norm_eps", "qk_scale_factor", "output_multiplier",
                                    "final_logit_softcapping", "hidden_activation")]
              == [1e-8, 3.87, 0.19611613513818404, 20., "silu"], "Unexpected Muse architecture")
    expected, recipes = {}, {}
    base = "" if draft else BASE

    def bf(name, *shape):
        expected[base + name] = ("BF16", list(shape), None)

    def linear(name, n, k, axis=0):
        key = name if name == "lm_head" else base + name
        a4 = not draft and ".mlp." in key
        recipes[key] = dict(quant_algo="NVFP4" if a4 else "W4A16_NVFP4", group_size=16)
        expected[key + ".weight"] = ("U8", [n, k // 2], axis)
        expected[key + ".weight_scale"] = ("F8_E4M3", [n, k // 16], axis)
        expected[key + ".weight_scale_2"] = ("F32", [] if a4 or draft else [1], None)
        if a4:
            expected[key + ".input_scale"] = ("F32", [], None)

    bf("norm.weight", H)
    if draft:
        linear("fc", H, len(TAPS) * H)
        bf("hidden_norm.weight", H)
        bf("candidate_selector.hidden_projection.weight", 256, H)
        for side in ("predecessor", "successor"):
            bf(f"candidate_selector.{side}_codebook", VOCAB, 256)
    else:
        for name in ("lm_head", "embed_tokens"):
            linear(name, VOCAB, H, 0)
    for i in range(tc["num_hidden_layers"]):
        p = f"layers.{i}."
        for name in ("input", "post_attention"):
            bf(p + name + "_layernorm.weight", H)
        if draft:
            for name in ("attention_conv", "mlp_conv"):
                bf(p + name + ".base_kernel", 2, 2, H)
                bf(p + name + ".kernel_projection.weight", 4 * (H // 16), H)
            for name in ("q", "k"):
                bf(p + f"self_attn.{name}_norm.weight", 128)
        else:
            for name in ("pre_feedforward", "post_feedforward"):
                bf(p + name + "_layernorm.weight", H)
            linear(p + "self_attn.gate_proj", 4096, H)
        linear(p + "self_attn.q_proj", 4096, H)
        for name in ("k", "v"):
            linear(p + f"self_attn.{name}_proj", 1024 if draft else 256, H)
        linear(p + "self_attn.o_proj", H, 4096, 1)
        for name in ("gate", "up"):
            linear(p + f"mlp.{name}_proj", 19968, H)
        linear(p + "mlp.down_proj", H, 19968, 1)
    if not draft:
        text_map = {k: v for k, v in qc["quantized_layers"].items() if not k.startswith("model.vision")}
        check(qc["quant_algo"] == "MIXED_PRECISION" and recipes == text_map, "Language recipe mismatch")
    return expected


def load_weights(root):
    """Read and hash each shard once, including the skipped vision payload."""
    types = dict(U8=torch.uint8, F8_E4M3=torch.float8_e4m3fn, BF16=torch.bfloat16, F32=torch.float32)
    index = read(root / "model.safetensors.index.json")
    locations = index["weight_map"]
    expected = layout(root)
    draft = root == DRAFT
    ranks = (0,) if draft else RANKS
    weights = [{} for _ in ranks]
    digests, seen, scalars = {}, set(), {}
    total = 0
    check({k for k in locations if not k.startswith("model.vision")} == expected.keys()
          and len(expected) == (153 if draft else 1619)
          and set(locations.values()) == {p.name for p in root.glob("*.safetensors")}, "Checkpoint map")
    for filename in sorted(set(locations.values())):
        path = root / filename
        log("loading", path)
        with path.open("rb") as f:
            prefix = f.read(8)
            header = f.read(int.from_bytes(prefix, "little"))
            digest = hashlib.sha256(prefix + header)
            tensors = json.loads(header)
            tensors.pop("__metadata__", None)
            pos = 0
            for key, spec in sorted(tensors.items(), key=lambda item: item[1]["data_offsets"][0]):
                start, end = spec["data_offsets"]
                check(key not in seen and filename == locations[key] and start == pos and end > start, key)
                seen.add(key)
                pos = end
                buf = bytearray(end - start)
                check(f.readinto(buf) == len(buf), f"Truncated {key}")
                digest.update(buf)
                if key not in expected:
                    check(not draft and key.startswith("model.vision"), key)
                    continue
                dtype, shape, axis = expected[key]
                check(spec["shape"] == shape and spec["dtype"] == dtype
                      and len(buf) == math.prod(shape) * types[dtype].itemsize, key)
                t = torch.frombuffer(buf, dtype=types[dtype]).view(shape)
                name = key.removeprefix(BASE)
                if dtype == "F32":
                    value = t.item()
                    check(math.isfinite(value) and value > 0, f"Invalid scale {key}")
                    scalars[name] = value
                shards = [t] * len(ranks) if axis is None or draft else t.chunk(2, dim=axis)
                for r in ranks:
                    x = shards[r].contiguous().to(r)
                    if dtype == "F8_E4M3":
                        check(x.view(torch.uint8).max().item() < 127, f"Bad E4M3 scale {key}")
                    elif dtype == "BF16":
                        check(torch.isfinite(x).all().item(), f"Invalid BF16 {key}")
                    weights[r][name] = x
                del shards, buf, t
            check(f.tell() == path.stat().st_size, f"Unexpected trailing bytes in {filename}")
            digests[str(path)] = digest.hexdigest()
            # The target index counts whole files, the draft counts tensor payloads.
            total += pos if draft else f.tell()
    check(len(digests) == (1 if draft else 5) and seen == locations.keys()
          and total == index["metadata"]["total_size"] == (1870207632 if draft else 17401429896),
          f"Incomplete {root}")
    return weights, digests, scalars


def prepare(w, draft):
    """Fuse only groups with identical calibration. Repack after the TP split."""
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import prepare_fp4_layer_for_marlin
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import swizzle_blockscale

    def group(label, names, a4=False):
        def merged(suffix):
            parts = [w.pop(n + "." + suffix) for n in names]
            if suffix in ("input_scale", "weight_scale_2"):
                check(all(torch.equal(parts[0], x) for x in parts), f"Unshared {names} {suffix}")
                return parts[0].reshape(1)
            if len(parts) == 1:
                return parts[0]
            return torch.cat([x.view(torch.uint8) for x in parts]).view(parts[0].dtype)

        data, scales, global_scale = merged("weight"), merged("weight_scale"), merged("weight_scale_2")
        if a4:
            s = merged("input_scale")
            w[label] = (data, swizzle_blockscale(scales), global_scale * s, 1.0 / s)
        else:
            layer = torch.nn.Module()
            layer.output_size_per_partition, k2 = data.shape
            layer.input_size_per_partition = k2 * 2
            layer.params_dtype = torch.bfloat16
            layer.weight = torch.nn.Parameter(data, False)
            layer.weight_scale = torch.nn.Parameter(scales, False)
            layer.weight_global_scale = torch.nn.Parameter(global_scale, False)
            prepare_fp4_layer_for_marlin(layer)
            w[label] = layer

    head = "fc" if draft else "lm_head"
    group(head, [head])
    for i in range(5 if draft else LAYERS):
        p = f"layers.{i}."
        names = ["q", "k", "v"] if draft else ["q", "k", "v", "gate"]
        group(p + "qkv", [p + f"self_attn.{n}_proj" for n in names])
        group(p + "out", [p + "self_attn.o_proj"])
        group(p + "gate_up", [p + "mlp.gate_proj", p + "mlp.up_proj"], not draft)
        group(p + "down", [p + "mlp.down_proj"], not draft)
    return [{k[len(p):]: v for k, v in w.items() if k.startswith(p)}
            for p in (f"layers.{i}." for i in range(5 if draft else LAYERS))]


def w4a16(x, layer):
    return marlin(input=x, weight=layer.weight, weight_scale=layer.weight_scale,
                  weight_global_scale=layer.weight_global_scale, workspace=None,
                  size_n=layer.output_size_per_partition, size_k=layer.input_size_per_partition,
                  use_fp32_reduce=True)


def w4a4(x, params):
    weight, scales, alpha, inverse = params
    data, blocks = ops.scaled_fp4_quant(x, inverse)
    return ops.cutlass_scaled_fp4_mm(data, weight, blocks, scales, alpha, torch.bfloat16)


def mlp(x, w, linear):
    gate, up = linear(x, w["gate_up"]).chunk(2, -1)
    return linear(torch.nn.functional.silu(gate) * up, w["down"])


def unpack(data, scales, lut):
    codes = torch.stack([data & 15, data >> 4], -1).view(-1, scales.shape[-1], 16)
    return (lut[codes.int()] * scales.float().reshape(*codes.shape[:2], 1)).flatten(1).bfloat16()


def rms(x, weight=None, *, centered=False, eps=1e-5):
    # PyTorch changes its FP32 reduction tree for a single hidden row.
    # Match the 16-row verification kernel on the variance reduction alone.
    y = x.float()
    rows = y.expand(BLOCK, -1) if x.shape == (1, H) else y
    v = rows.square().mean(-1, keepdim=True)[:len(y)] + eps
    y = y * (v.rsqrt() if centered else v.pow(-0.5))
    if weight is not None:
        y = y * (weight.float() + 1 if centered else weight.float())
    return y.bfloat16()


class Model:
    """TP2 with BF16 peer copies. Rank zero owns the common residual and applies each norm once."""

    def __init__(self):
        from vllm.config import set_current_vllm_config
        from vllm.model_executor.models.muse_glimmer import LogitsProcessor, MuseGlimmerForCausalLM

        tc = read(MODEL / "config.json")["text_config"]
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
        self.w, self.shards, self.scales = load_weights(MODEL)
        parts = []
        for r in RANKS:
            with torch.cuda.device(r):
                parts.append(prepare(self.w[r], False))
        self.layers = list(zip(*parts, strict=True))
        self.one = [torch.ones(1, device=r) for r in RANKS]
        lut = [0., .5, 1., 1.5, 2., 3., 4., 6.]
        self.lookup = [torch.tensor(lut + [-x for x in lut], device=r) for r in RANKS]
        # Independent scalar decoding of packed rows (E2M1 + E4M3, nearest-even BF16).
        for tid, expected in [(200000, BOS_SHA), (MASK, MASK_SHA)]:
            row = self.embedding(torch.tensor([tid], device=0))
            check(hashlib.sha256(row.view(torch.uint8).cpu().numpy().tobytes()).hexdigest() == expected,
                  f"Embedding checksum mismatch {tid}")

    def embedding(self, ids):
        parts = []
        for r, w in enumerate(self.w):
            local = ids.to(r) - r * (VOCAB // 2)
            index = local.clamp(0, VOCAB // 2 - 1)
            data = w["embed_tokens.weight"].index_select(0, index)
            scale = w["embed_tokens.weight_scale"].view(torch.uint8).index_select(0, index)
            scale = scale.view(torch.float8_e4m3fn).float() * w["embed_tokens.weight_scale_2"]
            parts.append(unpack(data, scale, self.lookup[r]))
        return torch.where((ids < VOCAB // 2).unsqueeze(-1), parts[0], parts[1].to(0))

    def raw_head(self, hidden):
        parts = []
        inputs = (hidden, hidden.to(1))
        for r, w in enumerate(self.w):
            with torch.cuda.device(r):
                parts.append(w4a16(inputs[r], w["lm_head"]))
        return torch.cat([parts[0], parts[1].to(0)], dim=-1)

    def head(self, hidden):
        raw = self.raw_head(hidden)
        return self.compute_logits(raw), raw


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


def worker_env():
    env = {
        "PATH": f"{VENV}/bin:/usr/local/bin:/usr/bin:/bin", "LC_ALL": "C.UTF-8",
        "CUDA_HOME": "/usr/local/cuda-13.3", "LD_LIBRARY_PATH": "/usr/local/cuda-13.3/lib64",
        "CUDA_VISIBLE_DEVICES": "0,1", "CUDA_CACHE_DISABLE": "1", "USE_PYTORCH_KERNEL_CACHE": "0",
        "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
        "VLLM_MARLIN_USE_ATOMIC_ADD": "0", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "PYTHONDONTWRITEBYTECODE": "1",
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


def init_cuda():
    global torch, ops, marlin
    tempfile.tempdir = str(OUT)
    import torch
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import apply_fp4_marlin_linear as marlin

    check(torch.cuda.device_count() == 2 and all(torch.cuda.can_device_access_peer(r, 1-r)
          and torch.cuda.get_device_capability(r) == (12, 0) for r in RANKS), "Expected SM120 peer access")
    torch.manual_seed(PARAMS["seed"])
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


class Batch:
    """Right-padded prefill, fixed cache extent, per-sequence causal verification."""

    def __init__(self, model, prompts, qat=False):
        self.model = model
        self.b = len(prompts)
        self.width = max(map(len, prompts))
        # Keep both QK and PV GEMMs on aligned K dimensions even for odd prompt lengths.
        needed = self.width + (512 if self.b == 1 else 128) + BLOCK
        self.capacity = (needed + 31) // 32 * 32
        check(self.capacity <= 2048, "Prompt plus continuation exceeds the sliding window")
        self.ids = torch.tensor([ids + [200018] * (self.width - len(ids)) for ids in prompts], device=0)
        self.lengths = torch.tensor(list(map(len, prompts)), device=0)
        self.offsets = torch.arange(self.b, device=0) * self.width + self.lengths - 1
        self.rows = [torch.arange(self.b, device=r)[:, None] for r in RANKS]
        self.slots = [torch.arange(self.capacity, device=r) for r in RANKS]
        self.initial_pos = self.slots[0][:self.width].expand(self.b, -1)
        freq = 1. / (500000. ** (torch.arange(64, device=0).float() / 64))
        phase = torch.outer(self.slots[0].float(), freq).repeat(1, 2)
        self.trig = [(phase.cos().bfloat16().to(r), phase.sin().bfloat16().to(r)) for r in RANKS]
        self.kv = []
        for r in RANKS:
            def cache(width, dtype):
                return torch.zeros(2, self.b, self.capacity, width, dtype=dtype, device=r)
            self.kv.append([(cache(64, torch.uint8), cache(8, torch.uint8)) if qat and i in GLOBAL
                            else cache(128, torch.bfloat16) for i in range(LAYERS)])

    def clear(self):
        for rank in self.kv:
            for cache in rank:
                if isinstance(cache, tuple):
                    cache[0].zero_()
                    cache[1].zero_()
                else:
                    cache.zero_()

    def append(self, r, i, pos, k, v, extent):
        # All speculative suffixes are overwritten before they become visible.
        cache = self.kv[r][i]
        idx = self.rows[r], pos
        if isinstance(cache, tuple):
            packed, blocks = cache
            kv = torch.cat([k, v], dim=0)
            codes, scales = ops.scaled_fp4_quant(kv, self.model.one[r], is_sf_swizzled_layout=False)
            packed[:, idx[0], idx[1]] = codes.view(2, self.b, -1, 64)
            blocks[:, idx[0], idx[1]] = scales.view(torch.uint8).view(2, self.b, -1, 8)
            data = packed[:, :, :extent]
            sf = blocks[:, :, :extent].view(torch.float8_e4m3fn)
            return unpack(data, sf, self.model.lookup[r]).view(2, self.b, extent, 128).unbind()
        keys, values = cache.unbind()
        keys[idx] = k.view(self.b, -1, 128)
        values[idx] = v.view(self.b, -1, 128)
        return keys[:, :extent], values[:, :extent]

    def attention(self, r, i, w, x, pos, mask, trig, extent):
        q, k, v, gate = w4a16(x, w["qkv"]).split([2048, 128, 128, 2048], -1)
        q, k = rms(q.view(-1, 16, 128)) * 3.87, rms(k)
        if i not in GLOBAL:
            q = rotate(q, *(t[:, None] for t in trig))
            k = rotate(k, *trig)
        keys, values = self.append(r, i, pos, k, v, extent)
        scores = torch.bmm(q.view(self.b, -1, 128), keys.transpose(1, 2)) * (128 ** -0.5)
        scores.masked_fill_(mask, -math.inf)
        prob = scores.softmax(-1, dtype=torch.float32).bfloat16()
        output = torch.bmm(prob, values).view(-1, 2048) * gate.sigmoid()
        return w4a16(output, w["out"])

    def forward(self, ids, positions, capture=False, prefill=False):
        x = rms(self.model.embedding(ids.reshape(-1)))
        args, features = [], []
        extent = self.width if prefill else self.capacity
        for r in RANKS:
            pos = positions.to(r)
            trig = [t.index_select(0, pos.flatten()) for t in self.trig[r]]
            mask = self.slots[r][:extent] > pos.unsqueeze(-1)
            if pos.shape[1] > 1:
                mask = mask.repeat_interleave(16, dim=1)
            args.append((pos, mask, trig, extent))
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
                    m.append(mlp(inputs[r], w, w4a4))
            x = x + rms(m[0] + m[1].to(0), norms["post_feedforward_layernorm.weight"],
                        centered=True, eps=1e-8)
            if capture and i in TAPS:
                features.append(x)
        return rms(x, self.model.w[0]["norm.weight"]), torch.cat(features, -1) if capture else None

    def prefill(self, capture=False):
        hidden, features = self.forward(self.ids, self.initial_pos, capture, prefill=True)
        return self.model.head(hidden.index_select(0, self.offsets)), hidden, features


def score(output, k=K):
    logits, raw = output
    lp = logits.log_softmax(-1, dtype=torch.float32)
    # Stable over ALL vocabulary columns, including ties at the top-k boundary.
    ids = lp.argsort(dim=-1, descending=True, stable=True)[:, :k].clone(memory_format=torch.contiguous_format)
    top = lp.gather(1, ids)
    valid = torch.isfinite(raw).all() & torch.isfinite(logits).all() & torch.isfinite(lp).all()
    return logits.argmax(-1), ids, top, valid, lp


def pairs(ids, values):
    return [[i, v] for i, v in zip(ids, values, strict=True)]


def probe(batch):
    output, hidden, _ = batch.prefill()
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
    # Bound the temporary storage required to sort the full vocabulary.
    check(finite.item(), "Nonfinite next-token probe")
    prompt_lp = [None]
    for start in range(0, len(hidden)-1, 32):
        chunk = hidden[start:min(start+32, len(hidden)-1)]
        _, prompt_ids, prompt_top, ok, full = score(batch.model.head(chunk))
        observed = batch.ids[0, start+1:start+1+len(chunk)]
        actual = full.gather(1, observed[:, None]).flatten()
        check(ok.item(), "Nonfinite prompt distribution")
        prompt_lp.extend(
            dict(token_id=i, logprob=p, top_logprobs=pairs(top_ids, top_values))
            for i, p, top_ids, top_values in zip(observed.tolist(), actual.tolist(), prompt_ids.tolist(),
                                                prompt_top.tolist(), strict=True))
    return dict(prompt_logprobs=prompt_lp,
                last_prompt_token_top_logprobs=prompt_lp[-1]["top_logprobs"],
                last_prompt_token_logprob=prompt_lp[-1]["logprob"],
                next_token_top_logprobs=pairs(ids[0].tolist(), lp[0].tolist()),
                probe_token_id=token.item(), cap_then_scale_different_logits=different)


def sync():
    for r in RANKS:
        torch.cuda.synchronize(r)


def conv(x, delta, base):
    """Two-tap grouped convolution. Each request has its own left zero boundary."""
    b = x.shape[0] // BLOCK
    values = x.float().view(b, BLOCK, H // 16, 16)
    coeff = base.float().view(1, 1, 2, H // 16, 16) + delta.float().view(b, BLOCK, 2, H // 16, 1)
    output = coeff[:, :, 0] * values
    output[:, 1:].addcmul_(coeff[:, 1:, 1], values[:, :-1])
    return output.view(-1, H).bfloat16()


def prepare_conv(x, w, name):
    coeff = torch.nn.functional.linear(x, w[name + ".kernel_projection.weight"]).view(-1, 2, 2, H // 16)
    base = w[name + ".base_kernel"]
    return conv(x, coeff[:, 0], base[0]), (coeff[:, 1], base[1])


class Assistant:
    """DFlash2DraftModel on rank zero, sharing the target's TP embedding and head."""

    def __init__(self, model):
        self.model = model
        (self.w,), self.shards, self.scales = load_weights(DRAFT)
        self.layers = prepare(self.w, True)

    def select(self, hidden, anchor):
        # Top 16 per masked slot. The drafter has no output_multiplier or softcap override.
        b = anchor.numel()
        raw = self.model.raw_head(hidden)
        ids = raw.argsort(dim=-1, descending=True, stable=True)[:, :16].contiguous()
        unary = raw.gather(1, ids).float().view(b, BLOCK - 1, 16)
        ids = ids.view_as(unary)
        w = self.w
        proj = torch.nn.functional.linear(hidden, w["candidate_selector.hidden_projection.weight"])
        prev = torch.cat([anchor[:, None, None].expand(-1, 1, 16), ids[:, :-1]], 1)
        pred = w["candidate_selector.predecessor_codebook"][prev]
        succ = w["candidate_selector.successor_codebook"][ids]
        weighted = pred * proj.view(b, BLOCK - 1, 1, 256)
        edges = torch.bmm(weighted.flatten(0, 1), succ.flatten(0, 1).transpose(1, 2), out_dtype=torch.float32)
        scores = edges.view(b, BLOCK - 1, 16, 16) + unary.unsqueeze(2)
        # The predecessor index is the winner from the previous position.
        rows = torch.arange(b, device=0)
        index = torch.zeros_like(anchor)
        proposal = []
        for j in range(BLOCK - 1):
            index = scores[rows, j, index].argmax(-1)
            proposal.append(ids[rows, j, index])
        return torch.stack(proposal, dim=1), torch.isfinite(scores).all() & torch.isfinite(raw).all()

    def propose(self, batch, cache, features, ctx_pos, anchor, pos):
        b = batch.b
        ctx = rms(w4a16(features, self.w["fc"]), self.w["hidden_norm.weight"])
        query = torch.full((b, BLOCK), MASK, device=0, dtype=torch.long)
        query[:, 0] = anchor
        x = self.model.embedding(query.flatten())
        ct = [t.index_select(0, ctx_pos.flatten())[:, None] for t in batch.trig[0]]
        qt = [t.index_select(0, pos.flatten())[:, None] for t in batch.trig[0]]
        slots = batch.slots[0]
        # Rejected context and right padding are outside the valid prefix.
        # Include the complete query block in both directions within SWA-2048.
        invalid = (slots >= pos[:, :1])[:, None, :] | ((pos[:, :, None] - slots).abs() >= 2048)
        mask = torch.cat([invalid, (pos[:, :, None] - pos[:, None, :]).abs() >= 2048], -1)
        mask = mask[:, None, :, None, :]
        for i, w in enumerate(self.layers):
            _, ck, cv = w4a16(ctx, w["qkv"]).split([4096, 1024, 1024], -1)
            ck = rotate(rms(ck.view(-1, 8, 128), w["self_attn.k_norm.weight"]), *ct)
            keys, values = cache[i].unbind()
            keys[batch.rows[0], ctx_pos] = ck.view(b, -1, 8, 128)
            values[batch.rows[0], ctx_pos] = cv.view(b, -1, 8, 128)
            u, finish = prepare_conv(rms(x, w["input_layernorm.weight"]), w, "attention_conv")
            q, k, v = w4a16(u, w["qkv"]).split([4096, 1024, 1024], -1)
            q = rotate(rms(q.view(-1, 32, 128), w["self_attn.q_norm.weight"]), *qt)
            k = rotate(rms(k.view(-1, 8, 128), w["self_attn.k_norm.weight"]), *qt)
            q = q.view(b, BLOCK, 8, 4, 128).transpose(1, 2).reshape(b * 8, BLOCK * 4, 128)
            k = torch.cat([keys, k.view(b, BLOCK, 8, 128)], 1).transpose(1, 2).flatten(0, 1)
            v = torch.cat([values, v.view(b, BLOCK, 8, 128)], 1).transpose(1, 2).flatten(0, 1)
            logits = torch.bmm(q, k.transpose(1, 2)) * (128 ** -0.5)
            logits.view(b, 8, BLOCK, 4, -1).masked_fill_(mask, -math.inf)
            prob = logits.softmax(-1, dtype=torch.float32).bfloat16()
            a = torch.bmm(prob, v).view(b, 8, BLOCK, 4, 128).transpose(1, 2).reshape(-1, 4096)
            x = x + conv(w4a16(a, w["out"]), *finish)
            u, finish = prepare_conv(rms(x, w["post_attention_layernorm.weight"]), w, "mlp_conv")
            x = x + conv(mlp(u, w, w4a16), *finish)
        hidden = rms(x, self.w["norm.weight"]).view(b, BLOCK, H)
        proposal, valid = self.select(hidden[:, 1:].reshape(-1, H), anchor)
        return torch.cat([anchor[:, None], proposal], dim=1), valid


def spec_metrics(accepted):
    count = len(accepted)
    return dict(num_spec_steps=count, num_spec_tokens=BLOCK - 1, num_draft_tokens=count * (BLOCK - 1),
                num_accepted_draft_tokens=sum(accepted), per_step_accepted=accepted,
                acceptance_histogram=[accepted.count(i) for i in range(BLOCK)],
                mean_acceptance_length=1 + sum(accepted) / count)


def generate(batch, assistant=None):
    """The only source of emitted IDs and scores is the target in this run."""
    spec = assistant is not None
    params = MODES["dflash2" if spec else "spec_off"]
    b, n, k = batch.b, params["max_tokens"], params["logprobs"]
    batch.clear()
    if spec:
        cache = torch.zeros(5, 2, b, batch.capacity, 8, 128, dtype=torch.bfloat16, device=0)
    traces, emitted, times = [], [], []
    accepted = [[] for _ in range(b)]
    pos = batch.initial_pos
    sync()
    start = time.perf_counter_ns()
    output, _, features = batch.prefill(spec)
    anchor, ids, lp, valid, _ = score(output, k)
    history = [(anchor[:, None], ids[:, None], lp[:, None], valid)]
    emitted.append([1] * b)
    lengths = [1] * b
    sync()
    times.append(time.perf_counter_ns())
    while min(lengths) < n:
        if spec:
            starts = batch.lengths + torch.tensor(lengths, device=0) - 1
            next_pos = starts[:, None] + batch.slots[0][:BLOCK]
            block, ok = assistant.propose(batch, cache, features, pos, anchor, next_pos)
            pos = next_pos
        else:
            block = anchor[:, None]
            pos = batch.lengths[:, None] + (lengths[0] - 1)
        x, features = batch.forward(block, pos, spec)
        selected, ids, lp, valid, _ = score(batch.model.head(x), k)
        selected = selected.view(b, -1)
        if spec:
            valid = valid & ok
            matches = (block[:, 1:] == selected[:, :-1]).long().cumprod(1).sum(1)
            anchor = selected.gather(1, matches[:, None]).flatten()
            counts = matches.tolist()
            step = [min(c + 1, n - lengths[j]) for j, c in enumerate(counts)]
            for j, count in enumerate(counts):
                if step[j]:
                    accepted[j].append(count)
            if b == 1:
                traces.append(torch.stack([block[0], selected[0]]))
        else:
            anchor = selected[:, 0]
            step = [1] * b
        history.append((selected, ids.view(b, -1, k), lp.view(b, -1, k), valid))
        emitted.append(step)
        lengths = [length + delta for length, delta in zip(lengths, step, strict=True)]
        sync()
        times.append(time.perf_counter_ns())
    p = (times[0] - start) / 1e6
    d = (times[-1] - times[0]) / 1e6
    timing = dict(prefill_ms=p, decode_ms=d, tok_s=1000 * b * n / (p + d),
                  decode_tok_s=1000 * b * (n - 1) / d, decode_steps=len(times) - 1,
                  ms_per_step=d / (len(times) - 1))
    check(torch.stack([h[3] for h in history]).all().item(), "Nonfinite draft, target or logprobs")
    check(all(torch.equal(h[0], h[1][:, :, 0]) for h in history), "Top-1 disagrees with greedy target")

    def collect(field):
        return torch.stack([torch.cat([h[field][r, :take[r]] for h, take in zip(history, emitted, strict=True)])
                            for r in range(b)])

    chosen, top_ids, top_lp = (collect(i) for i in range(3))
    result = dict(timing=timing, generated_token_ids=chosen.tolist(),
                  stream_steps=[[sum(take), (end - begin) / 1e6] for take, begin, end in
                                zip(emitted, [start] + times[:-1], times, strict=True)])
    if b == 1:
        result["top_logprobs"] = [pairs(i, v) for i, v in zip(top_ids[0].tolist(), top_lp[0].tolist(), strict=True)]
        if spec:
            metrics = spec_metrics(accepted[0])
            result.update(speculative_decoding=metrics, accepted_per_step=accepted[0],
                          mean_acceptance_length=metrics["mean_acceptance_length"],
                          verification_blocks=[dict(anchor=block[0], draft_token_ids=block[1:], target_token_ids=target)
                                               for block, target in torch.stack(traces).tolist()])
    else:
        result["distribution_sha256"] = hashlib.sha256(
            top_ids.cpu().numpy().tobytes() + top_lp.cpu().numpy().tobytes()).hexdigest()
        if spec:
            result["speculative_decoding"] = [spec_metrics(seq) for seq in accepted]
    return result


def medians(trials):
    return {key: median(t[key] for t in trials) for key in trials[0]}


def measure(batch, name, assistant=None):
    log(name, "warmup", batch.b, "x", batch.width)
    warmup = generate(batch, assistant)
    runs = [generate(batch, assistant) for _ in range(REPEATS)]
    for i, run in enumerate(runs):
        for field, value in warmup.items():
            if field not in ("timing", "stream_steps"):
                check(run[field] == value, f"{name} trial {i}: {field} drift")
    timings = [r["timing"] for r in runs]
    summary = medians(timings)
    chosen = next(r for r in runs if r["timing"]["tok_s"] == summary["tok_s"])
    log(name, f"{summary['tok_s']:.3f} tok/s", "mean acceptance", chosen.get("mean_acceptance_length"))
    chosen.update(chosen.pop("timing"))
    return dict(**chosen, trial_timings=timings, median_metrics=summary, warmup_timing=warmup["timing"],
                identical_token_ids=True, identical_top_logprobs=True)


def first_answer(batch, prefix, tokenizer):
    """Untimed continuation of the cold target through the first answer or code sample."""
    ids = prefix.copy()
    header = [328, 76976, 200023]
    while True:
        start = next((i + 3 for i in range(len(ids)) if ids[i:i+3] == header), None)
        if start is not None:
            stop = next((i for i in range(start, len(ids)) if ids[i] in (200008, 200001, 200007)), None)
            # Preserve complete short answers. For a long code example stop at a
            # closed code fence, so the sample does not end inside a function.
            text = decode(tokenizer, ids[start:stop])
            if stop is not None or (len(ids) - start >= 192 and text.rstrip().endswith("```")
                                    and text.count("```") % 2 == 0) or len(ids) >= 512:
                return dict(first_user_token_index=start, answer=text,
                            end_token_id=ids[stop] if stop is not None else None,
                            continuation_token_ids=ids[N:])
        check(len(ids) < 512, "Missing ATEM user answer")
        x, _ = batch.forward(torch.tensor([[ids[-1]]], device=0), batch.lengths[:, None] + (len(ids) - 1))
        logits, raw = batch.model.head(x)
        check((torch.isfinite(raw).all() & torch.isfinite(logits).all()).item(), "Nonfinite continuation")
        ids.append(logits.argmax(-1).item())


def compare_ids(base, candidate):
    wrong = [i for i, (a, b) in enumerate(zip(base, candidate[:N], strict=True)) if a != b]
    return dict(match_count_64=N - len(wrong), match_rate_64=(N - len(wrong)) / N, mismatch_indices_64=wrong)


def check_parity(key, off, on):
    comparison = compare_ids(off["generated_token_ids"], on["generated_token_ids"])
    for i, (a, b) in enumerate(zip(off["top_logprobs"], on["top_logprobs"][:N], strict=True)):
        check(a[:10] == b, f"{key}: top-10 mismatch at step {i}: {a[:10]} vs {b}")
    check(comparison["match_count_64"] == N, f"{key}: ID mismatch {comparison}")
    check(on["mean_acceptance_length"] > 1.2, f"{key}: low draft acceptance")
    return comparison


def qat_comparison(model, ids, off, tokenizer):
    """Report both trajectory agreement and local agreement under the same prefix."""
    reference = Batch(model, [ids])
    quant = Batch(model, [ids], qat=True)
    bf, _, _ = reference.prefill()
    fp, _, _ = quant.prefill()
    cos = torch.nn.functional.cosine_similarity(bf[0].float(), fp[0].float()).item()
    check(bf[0].argmax(-1).item() == off["generated_token_ids"][0], "BF16 reference changed")
    free = generate(quant)
    out, = free["generated_token_ids"]
    check(fp[0].argmax(-1).item() == out[0], "QAT prefill changed")
    cmp = compare_ids(off["generated_token_ids"], out)
    # The cache is still valid through the common prefix. Overwrite the first
    # differing input and continue with teacher forcing, masking all later slots.
    divergent = next(iter(cmp["mismatch_indices_64"]), N)
    teacher = out[:divergent + 1]
    forced = torch.tensor(off["generated_token_ids"], device=0)
    for j in range(divergent, N - 1):
        x, _ = quant.forward(forced[j:j+1, None], quant.lengths[:, None] + j)
        logits, raw = model.head(x)
        check((torch.isfinite(raw).all() & torch.isfinite(logits).all()).item(), "Nonfinite forced QAT")
        teacher.append(logits.argmax(-1).item())
    forced_cmp = compare_ids(off["generated_token_ids"], teacher)
    return dict(first_logit_cosine=cos, greedy_match_rate=cmp["match_rate_64"], **cmp,
                generated_token_ids=out, first_top_logprobs=free["top_logprobs"][0], text=decode(tokenizer, out),
                same_prefix=dict(greedy_token_ids=teacher, **forced_cmp))


def run_worker(mode):
    init_cuda()
    prompts, tokenizer = render()
    with torch.inference_mode():
        load_start = time.perf_counter()
        model = Model()
        draft = Assistant(model)
        sync()
        runtime = dict(ready_ns=time.perf_counter_ns(), weight_load_s=time.perf_counter() - load_start,
                       ready_utc=utc(), logit_transform=model.order, weights_sha256=model.shards | draft.shards,
                       bos_bf16_sha256=BOS_SHA, mask_bf16_sha256=MASK_SHA, torch_cuda=torch.version.cuda,
                       python=sys.version, capability=[list(torch.cuda.get_device_capability(r)) for r in RANKS])
        first = Batch(model, [prompts["p0_hello"]["input_token_ids"]])
        score(first.prefill()[0])
        sync()
        runtime.update(prefill_ns=time.perf_counter_ns(), ready_gpus=gpu_state()["gpus"])
        results = dict(runtime=runtime, prompts=prompts, trajectories={name: {} for name in MODES},
                       quality={}, qat={}, golden={name: {} for name in MODES}, batches={name: {} for name in MODES},
                       scales=dict(target=model.scales, assistant=draft.scales))
        for key, prompt in prompts.items():
            ids = prompt["input_token_ids"]
            batch = Batch(model, [ids])
            for name, drafter in (("spec_off", None), ("dflash2", draft)):
                row = generate(batch, drafter) if mode == "cold" else measure(batch, f"{name}/{key}", drafter)
                row["generated_token_ids"], = row["generated_token_ids"]
                row["input_token_ids"] = ids
                row["text"] = decode(tokenizer, row["generated_token_ids"])
                results["trajectories"][name][key] = trajectory_digest(row)
                if drafter is None:
                    off = row
                    if mode == "cold":
                        answer = first_answer(batch, row["generated_token_ids"], tokenizer)
                        log(key, "first answer", repr(answer["answer"]))
                        results["quality"][key] = answer
                        results["qat"][key] = qat_comparison(model, ids, off, tokenizer)
                        log(key, "QAT cosine", results["qat"][key]["first_logit_cosine"])
                    else:
                        row.update(probe(batch))
                        check(row["next_token_top_logprobs"] == row["top_logprobs"][0], f"{key}: probe mismatch")
                else:
                    row.update(check_parity(key, off, row))
                    log(mode, key, "64/64 IDs and top-10", "mean acceptance", row["mean_acceptance_length"])
                if mode == "warm":
                    results["golden"][name][key] = row
        if mode == "warm":
            for size in (4, 8):
                keys = list(prompts) * (size // 4)
                batch = Batch(model, [prompts[k]["input_token_ids"] for k in keys])
                for name, drafter in (("spec_off", None), ("dflash2", draft)):
                    result = measure(batch, f"{name}/B={size}", drafter)
                    results["batches"][name][str(size)] = dict(prompt_keys=keys, **result)
        runtime["peak_allocated_mib"] = [torch.cuda.max_memory_allocated(r) / 2**20 for r in RANKS]
    print(json.dumps(results, ensure_ascii=False, allow_nan=False, separators=(",", ":")), flush=True)


def versions():
    return {p: version(p) for p in ("vllm", "torch", "transformers", "tokenizers", "psutil",
                                     "nvidia-cublas", "nvidia-cuda-runtime")}


def hashes():
    names = ("config.json", "hf_quant_config.json", "model.safetensors.index.json")
    extras = ("tokenizer.json", "generation_config.json", "tokenizer_config.json", "processor_config.json",
              "chat_template.jinja", "qat_quantization_spec.json")
    sources = ("_custom_ops.py", "_C_stable_libtorch.abi3.so", "model_executor/models/muse_glimmer.py",
               "model_executor/models/qwen3_dflash.py", "model_executor/models/qwen3_dflash2.py",
               "model_executor/layers/logits_processor.py", "model_executor/layers/quantization/modelopt.py",
               "model_executor/layers/quantization/utils/nvfp4_utils.py",
               "model_executor/layers/quantization/utils/marlin_utils.py",
               "model_executor/layers/quantization/utils/marlin_utils_fp4.py",
               "v1/worker/gpu/spec_decode/dflash/speculator.py", "v1/worker/gpu/spec_decode/dflash2/speculator.py",
               "v1/worker/gpu/spec_decode/eagle/eagle3_utils.py")
    paths = [PROFILE, *(root / n for root in (MODEL, DRAFT) for n in names), *(MODEL / n for n in extras),
             *(SITE / "vllm" / n for n in sources)]
    return {str(path): sha256(path) for path in paths}


def check_top(top, label, k=K):
    check(len(top) == len({i for i, _ in top}) == k
          and all(type(i) is int and 0 <= i < VOCAB and math.isfinite(v) and -100 < v <= 0 for i, v in top)
          and top == sorted(top, key=lambda pair: (-pair[1], pair[0]))
          and math.fsum(math.exp(v) for _, v in top) <= 1.0001, f"{label}: invalid top-{k}")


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


def spec_stream(metrics, n):
    accepted = metrics["per_step_accepted"]
    check(accepted and all(type(a) is int and 0 <= a < BLOCK for a in accepted)
          and metrics == spec_metrics(accepted), "Invalid DFlash2 counters")
    stream = [1] + [a + 1 for a in accepted]
    check(sum(stream[:-1]) < n <= sum(stream), "DFlash2 length cap")
    stream[-1] = n - sum(stream[:-1])
    return stream


def check_timing(mode, row, b):
    n = MODES[mode]["max_tokens"]
    if mode == "spec_off":
        expected = [b] * n
        check("speculative_decoding" not in row, "Unexpected speculation")
    else:
        data = row["speculative_decoding"]
        metrics = [data] if b == 1 else data
        check(len(metrics) == b, "Speculative batch size")
        streams = [spec_stream(item, n) for item in metrics]
        expected = [sum(s[j] for s in streams if j < len(s)) for j in range(max(map(len, streams)))]
    trials = row["trial_timings"]
    steps = row["stream_steps"]
    check(len(trials) == REPEATS and row["median_metrics"] == medians(trials), "Median mismatch")
    for t in [*trials, row["warmup_timing"]]:
        p, d = t["prefill_ms"], t["decode_ms"]
        check(p > 0 and d > 0 and t["decode_steps"] == len(expected) - 1
              and math.isclose(t["ms_per_step"], d / t["decode_steps"])
              and math.isclose(t["tok_s"], n * b * 1000 / (p + d))
              and math.isclose(t["decode_tok_s"], (n-1) * b * 1000 / d), f"{mode}: rate mismatch")
    trial = next(t for t in trials if t["tok_s"] == row["median_metrics"]["tok_s"])
    check(all(row[k] == v for k, v in trial.items()) and [c for c, _ in steps] == expected
          and all(ms > 0 for _, ms in steps) and steps[0][1] == row["prefill_ms"]
          and math.isclose(math.fsum(ms for _, ms in steps[1:]), row["decode_ms"]), "Mixed timing trials")
    check(row["identical_token_ids"] and row["identical_top_logprobs"], "Repeatability failure")


def check_blocks(row):
    spec = row["speculative_decoding"]
    check(row["mean_acceptance_length"] == spec["mean_acceptance_length"]
          and row["accepted_per_step"] == spec["per_step_accepted"], "Inconsistent acceptance fields")
    out = row["generated_token_ids"]
    rebuilt = [out[0]]
    for trace, accepted in zip(row["verification_blocks"], row["accepted_per_step"], strict=True):
        proposal, target = trace["draft_token_ids"], trace["target_token_ids"]
        check(len(proposal) == BLOCK-1 and len(target) == BLOCK and trace["anchor"] == rebuilt[-1]
              and all(type(i) is int and 0 <= i < VOCAB for i in proposal + target)
              and proposal[:accepted] == target[:accepted]
              and (accepted == BLOCK-1 or proposal[accepted] != target[accepted]), "Invalid verified prefix")
        rebuilt.extend(target[:accepted+1])
    check(rebuilt[:len(out)] == out, "Emitted IDs disagree with target verification")
    return len(rebuilt) - len(out)


def check_probe(row, key):
    prompt = row["input_token_ids"]
    probe_rows = row["prompt_logprobs"]
    check(len(probe_rows) == len(prompt) and probe_rows[0] is None, f"{key}: probe length")
    for tid, p in zip(prompt[1:], probe_rows[1:], strict=True):
        check_top(p["top_logprobs"], key)
        observed = p["logprob"]
        candidates = dict(p["top_logprobs"])
        check(p["token_id"] == tid and -100 < observed <= 0
              and (candidates[tid] == observed if tid in candidates else observed <= min(candidates.values())),
              f"{key}: misaligned input token {tid}")
    check(row["last_prompt_token_top_logprobs"] == probe_rows[-1]["top_logprobs"]
          and row["last_prompt_token_logprob"] == probe_rows[-1]["logprob"]
          and row["probe_token_id"] == row["generated_token_ids"][0]
          and row["next_token_top_logprobs"] == row["top_logprobs"][0]
          and 0 < row["cap_then_scale_different_logits"] <= VOCAB, f"{key}: probe mismatch")


def check_qat(key, off, result, tokenizer):
    base = off["generated_token_ids"]
    generated = result["generated_token_ids"]
    check_top(result["first_top_logprobs"], key)
    for row, ids in [(result, generated), (result["same_prefix"], result["same_prefix"]["greedy_token_ids"])]:
        check(len(ids) == N and all(type(i) is int and 0 <= i < VOCAB for i in ids)
              and all(row[k] == v for k, v in compare_ids(base, ids).items()), f"{key}: QAT greedy agreement")
    stop = next(iter(result["mismatch_indices_64"]), N) + 1
    check(result["text"] == decode(tokenizer, generated)
          and 0 < result["first_logit_cosine"] <= 1.000001
          and result["first_top_logprobs"][0][0] == generated[0]
          and result["greedy_match_rate"] == result["match_rate_64"]
          and result["same_prefix"]["greedy_token_ids"][:stop] == generated[:stop], f"{key}: QAT comparison")


def summarize(prompts, golden, meta, tokenizer):
    verification, throughput, table = {}, {}, {}
    steps = scores = 0
    for mode, params in MODES.items():
        rows = golden[mode]
        check(prompts.keys() == rows.keys() == PROMPTS.keys(), "Prompt set mismatch")
        for key, row in rows.items():
            out = row["generated_token_ids"]
            check(row["input_token_ids"] == prompts[key]["input_token_ids"] and len(out) == params["max_tokens"]
                  and row["text"] == decode(tokenizer, out), f"{key}: wrong input or output")
            check_timing(mode, row, 1)
            for tid, top in zip(out, row["top_logprobs"], strict=True):
                check_top(top, key, params["logprobs"])
                check(top[0][0] == tid, f"{key}: top-1 mismatch")
                steps += 1
                scores += len(top)
            digest = trajectory_digest(row)
            check(all(boot["trajectories"][mode][key] == digest for boot in meta["boots"].values()),
                  f"{mode}/{key}: cold/warm mismatch")
        throughput[mode] = {k: {f: r["median_metrics"][f] for f in ("tok_s", "decode_tok_s",
                            "prefill_ms", "decode_ms")} for k, r in rows.items()}
        batches = meta["batch_throughput"][mode]
        check(set(batches) == {"4", "8"}, "Missing batch result")
        for size, row in batches.items():
            b = int(size)
            check_timing(mode, row, b)
            check(row["prompt_keys"] == list(prompts) * (b // 4)
                  and len(row["generated_token_ids"]) == b and len(row["distribution_sha256"]) == 64
                  and all(len(seq) == params["max_tokens"] and all(0 <= i < VOCAB for i in seq)
                          for seq in row["generated_token_ids"]), f"B={b}: invalid batch")
        table[mode] = {"1": median(r["tok_s"] for r in rows.values()),
                       **{k: row["tok_s"] for k, row in batches.items()}}
    for key in prompts:
        off, on = golden["spec_off"][key], golden["dflash2"][key]
        check_probe(off, key)
        parity = check_parity(key, off, on)
        check(all(on[k] == v for k, v in parity.items()), f"{key}: parity fields")
        clipped = check_blocks(on)
        check_answer(key, off["generated_token_ids"], meta["quality"][key], tokenizer)
        full = off["generated_token_ids"] + meta["quality"][key]["continuation_token_ids"]
        check(full[:128] == on["generated_token_ids"][:len(full)], f"{key}: continuation mismatch")
        check_qat(key, off, meta["qat_kv"]["prompts"][key], tokenizer)
        verification[key] = dict(**parity, probe_matches_first_top20=True, identical_top10_steps_first_64=N,
                                 prompt_tokens_scored=len(off["input_token_ids"])-1,
                                 mean_acceptance_length=on["mean_acceptance_length"],
                                 tokens_clipped_from_last_dflash2_step=clipped,
                                 same_prefix_scores=dict(same_prefix_steps=N, identical_top10_steps=N,
                                                         max_abs_logprob_diff=0.0),
                                 scale_then_cap_matches=VOCAB,
                                 cap_then_scale_differences=off["cap_then_scale_different_logits"])
    compared = len(prompts) * N
    spec = golden["dflash2"].values()
    accepted = [a for r in spec for a in r["accepted_per_step"]]
    qat = meta["qat_kv"]["prompts"].values()
    return dict(verification=verification, throughput=throughput, throughput_tok_s=table, verification_summary=dict(
        generated_steps=steps, top1_matches=steps, finite_generated_logprobs=scores, nonfinite_count=0,
        first_64_positions=compared, first_64_equal_ids=compared, first_64_match_rate=1.0, exact_parity=True,
        first_64_identical_top10=compared, max_same_prefix_logprob_diff=0.0,
        median_trial_and_rate_identities=True, probe_matches_first_top20=True, cold_warm_identical=True,
        warmup_and_three_trials_identical=True, tokenizer_round_trip=True, answer_content_checks=True,
        verification_steps=len(accepted), mean_acceptance_length=1 + sum(accepted) / len(accepted),
        mean_of_prompt_acceptance_lengths=sum(r["mean_acceptance_length"] for r in spec) / len(spec),
        qat_mean_first_logit_cosine=sum(r["first_logit_cosine"] for r in qat) / len(qat),
        qat_greedy_match_rate=sum(r["match_count_64"] for r in qat) / compared,
        qat_same_prefix_match_rate=sum(r["same_prefix"]["match_count_64"] for r in qat) / compared))


def expected_weights():
    # Pinned in a separate preflight pass over all safetensors bytes on CT211.
    target = [
        "577b775ce43d7b3d25bc5e4ee0e7d816ec7ad5c0c9228e1381c6c8bb4c426ebc",
        "902df414111bb503977d1f9b37543d4bd4e97790344dfe4729e61f0952cb383d",
        "e7f1b594a42bf44e5777fd34736b5825ce87b7625dbc70d1577d95623d8dfddd",
        "8d18a0b35eaf0d2d4a0cb6d1bc4a5b5642e4659ae7e1e5b275006110d1aa8b4b",
        "331a47e37b049a1bc10e1c37bcc30ae8558046618ec048a491d5fac7f3fad32b",
    ]
    result = {str(MODEL / f"model-{i:05}-of-00005.safetensors"): v for i, v in enumerate(target, 1)}
    result[str(DRAFT / "model.safetensors")] = "afc273ea55477d3a64e32082ad3b06f4b55004146d4f7e96e4f990eef0a07cfe"
    return result


FLAGS = dict(tensor_parallel_size=2, pipeline_parallel_size=1, language_model_only=True,
             kv_cache_dtype="bfloat16", draft_kv_cache_dtype="bfloat16", draft_device=0,
             prefix_caching=False, allow_bf16_reduced_precision_reduction=False, marlin_atomic_add=False,
             num_speculative_tokens=BLOCK-1, draft_sample_method="greedy")
QAT_KV = dict(format="NVFP4", global_scale=1.0, block_size=16, block_scale="float8_e4m3fn",
              global_nope_layer_indices=GLOBAL, sliding_attention="bfloat16", axis="head_dim",
              placement="K after RMSNorm and V after v_proj")
QUANT = dict(attention="W4A16_NVFP4", embed_tokens="W4A16_NVFP4", lm_head="W4A16_NVFP4",
             mlp="NVFP4 W4A4", mlp_scale="static input_scale", draft="W4A16_NVFP4", block_size=16,
             activation_multiplier="1 / input_scale", gemm_alpha="input_scale * weight_scale_2",
             logit_order="scale -> cap(20)", output_multiplier=0.19611613513818404, cap=20.0)


def check_inputs(meta):
    check(meta["generator_sha256"] == sha256(SCRIPT) and meta["config_sha256"] == hashes(),
          "Generator, model configuration or runtime source mismatch")
    check(meta["model"] == str(MODEL) and meta["drafter"] == str(DRAFT)
          and meta["versions"] == versions() and meta["vllm_version"] == version("vllm")
          and meta["sampling"] == dict(**MODES, probe=PROBE) and meta["chat_template_kwargs"] == CHAT
          and meta["flags"] == FLAGS and meta["quantization"] == QUANT and meta["dflash_config"] == DRAFT_CONFIG
          and meta["warmups_per_prompt"] == 1 and meta["measured_trials_per_prompt"] == REPEATS
          and meta["qat_kv"]["config"] == QAT_KV and meta["qat_kv"]["prompts"].keys() == PROMPTS.keys(),
          "Runtime, sampling, quantization or template mismatch")
    check(idle(meta["before_start"]) and idle(meta["after_shutdown"]), "Invalid idle GPU proof")
    check(meta["weights_sha256"] == expected_weights() and set(meta["boots"]) == {"cold", "warm"},
          "Missing or changed weights or boot")
    for mode, record in meta["boots"].items():
        check(idle(record["after_shutdown"]) and record["argv"] == argv(mode)
              and 0 < record["weight_load_s"] < record["boot_s"] < record["first_prefill_ready_s"]
              and record["weights_sha256"] == meta["weights_sha256"]
              and record["bos_bf16_sha256"] == BOS_SHA and record["mask_bf16_sha256"] == MASK_SHA
              and record["logit_transform"] == meta["logit_transform"]
              and record["logit_transform"]["order"] == "scale -> cap"
              and record["logit_transform"]["muse_result"] == 15.0625
              and record["capability"] == [[12, 0], [12, 0]], f"{mode}: invalid runtime evidence")
    for name, root in (("target", MODEL), ("assistant", DRAFT)):
        scalars = meta["checkpoint_scales"][name]
        check(scalars.keys() == {k.removeprefix(BASE) for k, spec in layout(root).items() if spec[0] == "F32"}
              and all(0 < v < 1 for v in scalars.values()), f"{name}: incomplete calibration")


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def validate(prompts, golden, meta):
    check_inputs(meta)
    os.environ.update(worker_env())
    os.environ.update(USE_TORCH="0", USE_TF="0", USE_FLAX="0", CUDA_VISIBLE_DEVICES="")
    tempfile.tempdir = str(OUT)
    canonical, tokenizer = render()
    check(prompts == canonical, "ATEM rendering changed")
    return summarize(prompts, golden, meta, tokenizer)


def verify(weights=False):
    meta_path = OUT / "baseline_meta.json"
    meta = read(meta_path)
    check(set(meta["sha256"]) == {"prompts.json", "golden_spec_off.json", "golden_dflash2.json"},
          "Invalid fixture manifest")
    for name, digest in meta["sha256"].items():
        check(sha256(OUT / name) == digest, f"SHA-256 mismatch: {name}")
        print(digest, name, flush=True)
    prompts = read(OUT / "prompts.json")
    golden = {name: read(OUT / f"golden_{name}.json") for name in MODES}
    json.dumps([prompts, golden, meta], allow_nan=False)
    expected = validate(prompts, golden, meta)
    check(all(meta[k] == v for k, v in expected.items()), "Verification summary mismatch")
    if weights:
        for path, digest in expected_weights().items():
            check(sha256(Path(path)) == digest, f"Weight checksum failed: {path}")
            print(digest, path, flush=True)
    print(sha256(meta_path), meta_path.name)
    print("Verified", meta["verification_summary"])
    print("Median tok/s", meta["throughput_tok_s"])


def publish(prompts, golden, meta):
    meta.update(validate(prompts, golden, meta))
    files = {"prompts.json": encode(prompts)}
    files.update({f"golden_{mode}.json": encode(rows) for mode, rows in golden.items()})
    meta["sha256"] = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    files["baseline_meta.json"] = encode(meta)
    # Verify in memory first, write only the authorized paths and put the manifest last.
    for name in files:
        path = OUT / name
        check(not path.is_symlink() and (not path.exists() or path.stat().st_nlink == 1),
              f"Unexpected link at {path}")
    for name, payload in files.items():
        path = OUT / name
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
    check(OUT.resolve() == OUT, "Unexpected fixture directory symlink")
    lock = os.open(OUT, os.O_RDONLY | os.O_DIRECTORY)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check(ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) == 0, "Cannot adopt orphaned workers")

    def interrupt(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    env = worker_env()
    meta = dict(
        started_utc=utc(), before_start=require_idle(), model=str(MODEL), drafter=str(DRAFT), venv=str(VENV),
        generator_sha256=sha256(SCRIPT), config_sha256=hashes(), vllm_version=version("vllm"),
        versions=versions(), argv=sys.orig_argv, env=env, worker_cwd=str(OUT), server=None,
        flags=FLAGS, dflash_config=DRAFT_CONFIG, quantization=QUANT,
        sampling=dict(**MODES, probe=PROBE), chat_template_kwargs=CHAT,
        warmups_per_prompt=1, measured_trials_per_prompt=REPEATS,
        method={
            "runtime": "Single-process eager PyTorch with prebuilt vLLM ops. TP2 target. The assistant "
                       "runs on GPU 0 and shares the TP embedding and head. No prefix reuse across requests.",
            "loader": "Check both ModelOpt maps and every indexed range. Load 1619 text tensors including "
                      "lm_head and 153 assistant tensors. Hash all five target shards including the unused "
                      "vision payload and the assistant shard. Target index counts file bytes, draft counts "
                      "payload bytes. All F32 scales are recorded by relative module name.",
            "w4a16": "Packed E2M1 low nibble first, E4M3FN per 16 weights, FP32 weight_scale_2. "
                     "Gather embedding rows by owner and reconstruct in FP32 then cast to BF16. "
                     "vLLM prepare_fp4_layer_for_marlin and apply_fp4_marlin_linear for attention and head "
                     "and all quantized draft linears. BF16 activations and outputs, FP32 reduction. "
                     "Fuse Q/K/V/gate in that order on the target, Q/K/V on the assistant.",
            "w4a4": "TP split before swizzle_blockscale. For every target layer check shared gate/up "
                    "scales, use their static input_scale on the pre-FFN norm output and down_proj.input_scale "
                    "on BF16 SiLU(gate)*up. vLLM scaled_fp4_quant(x, 1/input_scale) then "
                    "cutlass_scaled_fp4_mm with alpha = weight_scale_2 * input_scale.",
            "forward": "Weightless embedding RMS, four unit-offset sandwich norms per layer, unshifted "
                       "final norm. 16 Q and 1 KV head per rank. QK RMS then Q * 3.87 before half-split RoPE "
                       "on SWA layers. BF16 KV, BF16 batched attention products, FP32 softmax, sigmoid gate. "
                       "BF16 peer sum before each post norm on rank 0. Installed Muse compute_logits applies "
                       "output_multiplier then cap * tanh(scaled / cap) with cap=20.",
            "parity": "Independent single-token target and 16-token causal target verification. A 32-aligned "
                      "cache extent and the same hidden RMS variance reduction shape avoid dispatch drift. "
                      "Only the variance calculation expands a single row. No extra tokens enter Spec OFF KV. "
                      "Require exact equality of IDs and ordered top-10 pairs over each first 64.",
            "draft": "Post-layer residuals from zero-based target layers 1,13,25,37,49 feed fc and hidden_norm. "
                     "Project per-layer context K/V. Mask rejected suffixes and padding. Each query contains "
                     "the shared raw anchor embedding and 15 mask embeddings. Learned per-head Q/K RMS and "
                     "half-split RoPE theta 500000. Symmetric noncausal SWA 2048 over context and query. "
                     "Grouped two-tap dynamic convolution before and after attention and MLP with FP32 "
                     "accumulation, group size 16 and zero left boundary at each anchor.",
            "selector": "Use the 15 mask states after final RMS. Stable top-16 by raw shared LM head, "
                        "no draft scale or cap in config. Add rank-256 predecessor * projected hidden dot "
                        "successor edges to unary scores. Greedy walk from the anchor through all 15 slots.",
            "speculative_decoding": "Compare proposals to the independent causal target argmax vector. "
                                    "accepted_per_step counts the consecutive matching drafts before clipping. "
                                    "The next target ID is the correction or bonus. mean_acceptance_length "
                                    "includes that ID and excludes prefill. stream_steps counts emitted IDs "
                                    "only. verification_blocks stores all 15 proposals and 16 target predictions.",
            "chat": "Native ATEM from AutoTokenizer, single user message, fixed date and low effort. "
                    "Keep all special tokens and forced output beyond EOS. An incomplete final UTF-8 sequence "
                    "can decode as a replacement character at a fixed token boundary.",
            "quality": "Untimed extension of Spec OFF from the cold KV through the first to=user response, "
                       "a closed code example after 192 answer tokens, or 512 total generated IDs. "
                       "first_user_token_index is zero-based within the output. Check overlap with DFlash2.",
            "qat_kv": "Only global NoPE K after normalization and V after projection use scaled_fp4_quant "
                      "with unit global scale, linear E4M3 block scales and packed E2M1 data, decoded to BF16 "
                      "when read. Compare the first full post-cap logit vectors by FP32 cosine, then greedy IDs "
                      "at 64 positions. same_prefix feeds the BF16 baseline IDs after the first divergence.",
            "top_logprobs": "FP32 log_softmax over all 202048 target logits. Sort by (-logprob, token_id) "
                            "before truncation. Check independent greedy argmax, finiteness and normalization.",
            "probe": "Fresh target prefill and single next-token score. prompt_logprobs[j] conditions on "
                     "inputs before j. Project those hidden states in chunks of 32. Check scale/cap order "
                     "on all final-position logits and match next_token_top_logprobs to step zero.",
            "timing": "Synchronized wall time from empty KV through greedy selection and top-k on GPU. "
                      "Exclude tokenization, KV allocation/reset, data export, probes, QA and QAT. "
                      "prefill_ms ends at the first token. stream_steps contains [emitted_count, elapsed_ms]. "
                      "All flat metrics and steps belong to the median tok_s trial. median_metrics contains "
                      "separate medians across the three trials following one warmup.",
            "tok_s": "1000 * B * N / (prefill_ms + decode_ms). decode_tok_s = 1000 * B * (N-1) / decode_ms. "
                     "N=64 for Spec OFF and 128 for DFlash2. B=1 table entry is the median across the four "
                     "per-prompt median rates. B=4 and B=8 report aggregate concurrent throughput.",
            "batch_throughput": "Synchronous right-padded batches of the four prompts in order, twice at B=8. "
                                "Each row has its own KV positions and acceptance boundary. Completed rows "
                                "remain in the fixed batch with zero further emissions. Batch distribution "
                                "hashes cover int64 top IDs then FP32 logprobs in [batch,token,rank] order. "
                                "Check repeatability per shape. Batched kernels can differ from B=1.",
            "repeatability": "Two fresh worker processes without OS cache eviction. boot_s is launch to "
                             "synchronized weights. Compare SHA-256 of compact JSON [generated_token_ids,"
                             "top_logprobs] across boots. Check warmup and all three trials exactly.",
        },
    )
    cold, reference = boot("cold", env)
    check(cold["weights_sha256"] == expected_weights(), "Checkpoint differs from preflight")
    warm, result = boot("warm", env)
    check(reference["prompts"] == result["prompts"] and reference["scales"] == result["scales"]
          and reference["trajectories"] == result["trajectories"], "Cold/warm mismatch")
    cold["trajectories"] = reference["trajectories"]
    warm["trajectories"] = result["trajectories"]
    meta.update(boots=dict(cold=cold, warm=warm), weights_sha256=warm["weights_sha256"],
                logit_transform=warm["logit_transform"], quality=reference["quality"],
                checkpoint_scales=result["scales"], qat_kv=dict(config=QAT_KV, prompts=reference["qat"]),
                batch_throughput=result["batches"], after_shutdown=require_idle(), completed_utc=utc())
    publish(result["prompts"], result["golden"], meta)
    log("published", OUT)


if __name__ == "__main__":
    main()
