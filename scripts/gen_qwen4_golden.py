#!/hdd/tools/vllm-qwen4/.venv/bin/python -B
"""Generate Qwen4-35B-A3B + Layer-2 PLE reference data on CT211, exclusive TP2.

    source /etc/profile.d/barbatos-rust-cuda.sh
    ./scripts/gen_qwen4_golden.py
    ./scripts/gen_qwen4_golden.py --ablation  # also measure graph and GDN controls
    ./scripts/gen_qwen4_golden.py --verify  # read-only, no vLLM server

Use the installed server's native chat renderer, then submit identical integer
prompts through Completions so byte fragments and special IDs survive intact.
All temporary files, including compiler caches, stay under the fixture directory.
"""

import csv
import ctypes
import fcntl
import hashlib
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import distribution, version
from itertools import accumulate
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import psutil

OUT = Path("/data/barbatos-serve/fixtures/qwen4_golden")
VENV = Path("/hdd/tools/vllm-qwen4/.venv")
MODEL = Path("/data/model/Qwen4-35B-A3B-NVFP4-RadixArk-mlfix")
DRAFT = Path("/data/model/dflash2_block_input")
PROFILE = "/etc/profile.d/barbatos-rust-cuda.sh"
FIX = "/hdd/tools/worker-eval/results/vllm_qwen4_tp2/env_fix.sh"
SERVED = "qwen4-35b-a3b"
HOST, PORT = "127.0.0.1", 18092
URL = f"http://{HOST}:{PORT}"
HTTP = build_opener(ProxyHandler({}))
PROMPTS = {
    "p0_hello": "Hello, world!",
    "p1_code": "Write a CUDA C++ kernel for vector addition and show how to launch it from Rust.",
    "p2_ko": "PCIe Gen5 P2P 통신이 멀티 GPU LLM 추론에 유리한 이유를 세 문장으로 설명해줘.",
    "p3_reason": "What is 17 * 23 + 19? Show brief reasoning.",
}
FLAGS = {
    "KV_OFFLOAD_GB": 0, "MAX_LEN": 4096, "MAX_SEQS": 2, "MAX_BATCHED": 512,
    "GPU_UTIL": 0.80, "LANG_ONLY": 1, "PCIE_IPC": 1, "SLEEP_MODE": 0,
    "TP": 2, "KV": "fp8", "DRAFT_KV": "bfloat16", "DRAFT_QUANT": "fp8_per_channel",
    "SPEC_TOKENS": 7, "DRAFT_SAMPLE": "greedy", "LOCAL_ARGMAX": 1, "V2_RUNNER": 1,
    "MOE_BACKEND": "cutlass",
}
ENGRAM = {"cpu_offload": True}
QUANT = {"targets": {
    "*linear_attn*": "fp8_per_channel", "*self_attn*": "fp8_per_channel",
    "*shared_expert*": "fp8_per_channel", "*lm_head*": {"weight": "fp8_per_channel_static"},
}}
ATTENTION = {"indexer_kv_dtype": "fp8"}
SPEC = {
    "method": "dflash", "model": str(DRAFT), "num_speculative_tokens": FLAGS["SPEC_TOKENS"],
    "kv_cache_dtype": FLAGS["DRAFT_KV"], "draft_sample_method": FLAGS["DRAFT_SAMPLE"],
    "quantization": FLAGS["DRAFT_QUANT"], "use_local_argmax_reduction": True,
}
# The target sees one anchor + seven draft tokens during verification.
# Match its row count for shape-dependent math in the non-speculative model.
# PIECEWISE pads the graph only. Attention still sees one real decode token,
# and no padding is added to the request, the KV history or emitted IDs.
GRAPH = {
    "spec_off": {
        "cudagraph_mode": "PIECEWISE",
        "decode_cudagraph_capture_request_sizes": [1],
        "prefill_cudagraph_capture_token_sizes": [1 + FLAGS["SPEC_TOKENS"], 32, 64],
    },
    "dflash2": {
        "decode_cudagraph_capture_request_sizes": [1],
        "prefill_cudagraph_capture_token_sizes": [32, 64],
    },
}
PARAMS = {
    "model": SERVED, "seed": 0, "temperature": 0.0, "ignore_eos": True,
    "skip_special_tokens": False, "spaces_between_special_tokens": False,
    "add_special_tokens": False, "return_token_ids": True, "return_tokens_as_token_ids": True,
    "stream": True, "stream_options": {"include_usage": True},
}
MODES = {
    "spec_off": dict(PARAMS, max_tokens=64, logprobs=20),
    "dflash2": dict(PARAMS, max_tokens=128, logprobs=10),
}
REPEATS = 3


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def command(mode, graph=None):
    args = [
        str(VENV / "bin/vllm"), "serve", str(MODEL), "--served-model-name", SERVED,
        "--host", HOST, "--port", str(PORT), "--tensor-parallel-size", str(FLAGS["TP"]),
        "--max-model-len", str(FLAGS["MAX_LEN"]), "--max-num-seqs", str(FLAGS["MAX_SEQS"]),
        "--max-num-batched-tokens", str(FLAGS["MAX_BATCHED"]),
        "--gpu-memory-utilization", f"{FLAGS['GPU_UTIL']:.2f}",
        "--kv-cache-dtype", FLAGS["KV"], "--disable-extensible-kv-cache",
        "--language-model-only", "--enable-prefix-caching", "--safetensors-load-strategy", "lazy",
        "--engram-config", json.dumps(ENGRAM), "--trust-remote-code",
        "--moe-backend", FLAGS["MOE_BACKEND"],
        "--quantization-config", json.dumps(QUANT), "--attention-config", json.dumps(ATTENTION),
        "--reasoning-parser", "qwen4", "--enable-auto-tool-choice", "--tool-call-parser", "qwen4",
        "--compilation-config", json.dumps(graph or GRAPH[mode]), "--seed", "0", "--max-logprobs", "20",
        "--logprobs-mode", "raw_logprobs", "--enable-per-request-metrics",
        "--enable-prompt-tokens-details", "--stream-interval", "1",
    ]
    if mode == "dflash2":
        args += ["--speculative-config", json.dumps(SPEC), "--per-request-spec-decode-metrics", "detailed"]
    return args


def stage_flashinfer(work):
    # Reuse CT211's matching sm120 binaries without letting ninja write to
    # the shared cache. FlashInfer resolves data/aot relative to its package.
    # Avoid compiler memory spikes while 19 GiB of PLE are pinned.
    package = distribution("flashinfer-python")
    cache = Path("/hdd/cache/flashinfer/.cache/flashinfer") / package.version / "120f/cached_ops"
    private = work / "flashinfer"
    # Only env.py needs a private real path to find the local AOT directory.
    installed = package.locate_file("flashinfer")
    for directory in ("", "jit", "data"):
        target = private / directory
        target.mkdir()
        for path in (installed / directory).iterdir():
            if path.name in ("jit", "data", "__pycache__", "aot"):
                continue
            if path == installed / "jit/env.py":
                shutil.copyfile(path, target / path.name)
            else:
                (target / path.name).symlink_to(path)
    digests = {}
    for name in ("pcie_ipc_comm", "sampling", "topk", "trtllm_utils"):
        src = cache / name / f"{name}.so"
        dst = private / "data/aot" / name / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        digests[str(src)] = sha256(dst)
    return digests


def server_env(work):
    # The standard launcher forces speculation and shared cache paths. Reuse
    # its CT211 CUDA fixes but give each server a private writable environment.
    env = {
        "PATH": f"{VENV}/bin:/usr/local/cuda-13.3/bin:/usr/local/bin:/usr/bin:/bin", "LC_ALL": "C.UTF-8",
        "CUDA_HOME": "/usr/local/cuda-13.3", "LD_LIBRARY_PATH": "/usr/local/cuda-13.3/lib64",
        "PYTHONPATH": str(work), "TIKTOKEN_CACHE_DIR": "",
        "HOME": str(work), "TMPDIR": str(work), "XDG_CACHE_HOME": str(work / "cache"),
        "HF_HOME": str(work / "hf"), "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "TORCH_EXTENSIONS_DIR": str(work / "extensions"), "TRITON_CACHE_DIR": str(work / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(work / "inductor"), "CUDA_CACHE_PATH": str(work / "nv"),
        "VLLM_CACHE_ROOT": str(work / "vllm"), "FLASHINFER_WORKSPACE_BASE": str(work),
        "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC": "1", "VLLM_ENGINE_READY_TIMEOUT_S": "1800",
        "VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_HOST_IP": HOST,
        # Select the same fused_sigmoid_gating_delta_rule_update for both
        # paths. The CUDA MTP kernel and the packed single-token shortcut
        # are independent switches in qwen_gdn_linear_attn.py.
        "VLLM_GDN_DECODE_KERNEL": "triton", "VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE": "0",
        "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "CUDA_VISIBLE_DEVICES": "0,1",
        "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "TORCHINDUCTOR_COMPILE_THREADS": "1", "TOKENIZERS_PARALLELISM": "false",
    }
    # Capture the actual environment after sourcing both scripts. Do not
    # inherit unrelated caller variables or record credentials in metadata.
    shell = f"source {PROFILE} && source {FIX} && export MAX_JOBS=1 && exec env -0"
    raw = subprocess.check_output(["bash", "-ec", shell], env=env, cwd=work, text=True)
    effective = dict(pair.split("=", 1) for pair in raw.split("\0") if pair)
    check(effective["VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"] == "64"
          and effective["PYTORCH_CUDA_ALLOC_CONF"] == "pinned_max_round_threshold_mb:512",
          "CT211 memory safeguards missing")
    return effective


def gpu_state():
    def smi(*args):
        return subprocess.check_output(["nvidia-smi", *args], text=True, timeout=15)

    def query(kind, fields):
        output = smi(f"--query-{kind}={fields}", "--format=csv,noheader,nounits")
        return list(csv.reader(output.splitlines(), skipinitialspace=True))

    cards = [
        dict(index=int(i), name=name, uuid=uuid, driver=driver,
             total_mib=int(total), used_mib=int(used))
        for i, name, uuid, driver, total, used in
        query("gpu", "index,name,uuid,driver_version,memory.total,memory.used")
    ]
    processes = query("compute-apps", "gpu_uuid,pid,process_name,used_memory")
    return {
        "timestamp_utc": utc(), "gpus": cards, "compute_processes": processes,
        "process_count": len(processes), "nvidia_smi": smi(),
    }


def require_idle(wait=0):
    deadline = time.monotonic() + wait
    while True:
        state = gpu_state()
        if (not state["compute_processes"] and "No running processes found" in state["nvidia_smi"]
                and [(g["index"], g["used_mib"], g["total_mib"]) for g in state["gpus"]]
                == [(0, 2, 16311), (1, 2, 16311)]):
            print(utc(), "GPU processes 0, VRAM 2 + 2 MiB", flush=True)
            return state
        check(time.monotonic() < deadline, f"GPUs are not idle\n{state['nvidia_smi']}")
        time.sleep(1)


def stop_tree(proc):
    # The API server runs in its own session. PR_SET_CHILD_SUBREAPER also
    # catches orphaned workers even if multiprocessing gave them a new PGID.
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            pass
    for sig, timeout in ((signal.SIGTERM, 5), (signal.SIGKILL, 15)):
        if proc is not None:
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass
        children = psutil.Process().children(recursive=True)
        for child in children:
            try:
                child.send_signal(sig)
            except psutil.NoSuchProcess:
                pass
        if proc is not None and proc.poll() is None:
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                continue
        psutil.wait_procs(children, timeout=timeout)
        if not psutil.Process().children(recursive=True):
            return
    raise RuntimeError(f"Surviving descendants: {psutil.Process().children(recursive=True)}")


def api(endpoint, body=None, timeout=240):
    data = None if body is None else json.dumps(body).encode()
    req = Request(URL + endpoint, data, {"Content-Type": "application/json"})
    try:
        return HTTP.open(req, timeout=timeout)
    except HTTPError as error:
        raise RuntimeError(f"{endpoint} HTTP {error.code}: {error.read().decode()}") from error


def request_json(endpoint, body=None):
    with api(endpoint, body) as response:
        return json.load(response)


@contextmanager
def serve(work, mode, record, env, graph=None):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((HOST, PORT))
    path = work / f"{mode}.log"
    args = command(mode, graph)
    record.update(argv=args, started_utc=utc())
    print(utc(), mode, "starting", path, flush=True)
    proc = None
    try:
        with path.open("wb") as log:
            proc = subprocess.Popen(
                args, cwd=work, env=env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        deadline = time.monotonic() + 1800
        while True:
            check(proc.poll() is None, f"{mode} server exited with {proc.returncode}")
            check(time.monotonic() < deadline, "vLLM startup timed out")
            try:
                with api("/health", timeout=3):
                    break
            except (URLError, TimeoutError, ConnectionError):
                time.sleep(2)
        record["version"] = request_json("/version")["version"]
        check(record["version"] == version("vllm"), "Unexpected vLLM server version")
        lines = path.read_text(errors="replace").splitlines()
        ple = [line for line in lines
               if "Initialized PLE embedding" in line and "layers.1.ple." in line
               and "weight_device=cpu, pinned=True" in line]
        check(all(any(f"Worker_TP{rank}" in line for line in ple) for rank in (0, 1)),
              f"Expected Layer-2 PLE on both ranks: {ple}")
        record["ple"] = ple
        record["engine"] = [line for line in lines if any(marker in line for marker in (
            "CutlassExpertsFp4", "GDN spec decode kernel", "Using Eagle3 auxiliary layers", "kv_cache=bfloat16",
            "Available KV cache memory", "GPU KV cache size", "CUDA graph pool memory"))]
        record["ready_gpus"] = gpu_state()["gpus"]
        record["ready_utc"] = utc()
        print(utc(), mode, "ready", flush=True)
        yield
    except BaseException:
        if path.exists():
            print(path.read_text(errors="replace")[-8000:], file=sys.stderr)
        raise
    finally:
        saved = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        try:
            try:
                # Also reap a child if interrupted during Popen itself.
                stop_tree(proc)
            finally:
                record["after_shutdown"] = require_idle(wait=45)
        finally:
            for sig, handler in saved.items():
                signal.signal(sig, handler)


def render():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)
    prompts = {}
    for key, text in PROMPTS.items():
        messages = [{"role": "user", "content": text}]
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        check(ids and tokenizer.decode(ids) == rendered and tokenizer.encode(rendered) == ids,
              f"{key}: native tokenizer round-trip failed")
        check(text in rendered and ids[0] == 248045 and ids[-1] == 248068
              and "Reasoning effort is set to high." in rendered, f"{key}: invalid chat template")
        prompts[key] = dict(prompt=text, rendered_text=rendered, input_token_ids=ids)
    return prompts, tokenizer.model


def verify_renderer(prompts):
    for key, prompt in prompts.items():
        data = request_json("/tokenize", {
            "model": SERVED, "messages": [{"role": "user", "content": prompt["prompt"]}],
            "add_generation_prompt": True, "add_special_tokens": False,
        })
        ids = prompt["input_token_ids"]
        check(data["tokens"] == ids and data["count"] == len(ids), f"{key}: vLLM renderer mismatch")


def topk(items, k, selected=None):
    pairs = sorted(items, key=lambda pair: (-pair[1], pair[0]))
    check(len(pairs) >= k and len({i for i, _ in pairs}) == len(pairs) and all(
        0 <= i < 248320 and math.isfinite(lp) and -9999 < lp <= 1e-5 for i, lp in pairs
    ) and math.fsum(math.exp(lp) for _, lp in pairs) <= 1.001, f"Invalid top-{k}: {pairs}")
    if selected is not None:
        # A sampled maximum may be tied. Only move it ahead of exact peers.
        winner = next((j for j, (tid, lp) in enumerate(pairs)
                       if tid == selected and lp == pairs[0][1]), None)
        check(winner is not None, f"Greedy ID {selected} disagrees with top-{k}: {pairs}")
        if winner:
            pairs.insert(0, pairs.pop(winner))
    return pairs[:k]


def parse_logprobs(choice, k):
    scores = choice["logprobs"]
    rows = []
    for tid, name, lp, candidates in zip(
        choice["token_ids"], scores["tokens"], scores["token_logprobs"], scores["top_logprobs"],
        strict=True,
    ):
        check(name == f"token_id:{tid}" and candidates[name] == lp, f"Invalid sampled logprob for {tid}")
        rows.append(topk(((int(key.removeprefix("token_id:")), v) for key, v in candidates.items()), k, tid))
    return rows


def prompt_probe(key, ids):
    # prompt_logprobs[-1] predicts the last *input* from the preceding prefix.
    # The separate one-token completion predicts the next ID after all inputs.
    params = dict(MODES["spec_off"], prompt=ids, stream=False, max_tokens=1,
                  prompt_logprobs=20, cache_salt="probe-" + key)
    del params["stream_options"]
    choice, = request_json("/v1/completions", params)["choices"]
    check(choice["prompt_token_ids"] == ids and len(choice["token_ids"]) == 1, "Invalid probe")
    last = choice["prompt_logprobs"]
    check(len(last) == len(ids) and last[0] is None, "Prompt logprobs misaligned")
    for tid, scores in zip(ids[1:], last[1:], strict=True):
        check(str(tid) in scores, f"{key}: missing input token {tid}")
        candidates = topk(((int(i), entry["logprob"]) for i, entry in scores.items()), 20)
    return {
        "last_prompt_token_top_logprobs": candidates,
        "last_prompt_token_logprob": last[-1][str(ids[-1])]["logprob"],
        "next_token_top_logprobs": parse_logprobs(choice, 20)[0],
    }


def check_steps(mode, n, steps, spec, label):
    """Validate SSE token counts and the server's untruncated verification counters."""
    emitted = [count for count, _ in steps]
    check(sum(emitted) == n and all(c > 0 for c in emitted), f"{label}: invalid stream length")
    if mode == "spec_off":
        # An SSE event may coalesce consecutive token IDs. Check the engine's
        # speculation counters separately from the shape of the transport.
        check(not spec, f"{label}: unexpected speculative counters: {spec}")
        return n - 1
    width = FLAGS["SPEC_TOKENS"]
    check(spec and spec["num_spec_tokens"] == width, f"{label}: missing DFlash2 counters")
    accepted = spec["per_step_accepted"]
    count = len(accepted)
    check(count == spec["num_spec_steps"] > 0 and all(0 <= a <= width for a in accepted)
          and [accepted.count(i) for i in range(width + 1)] == spec["acceptance_histogram"]
          and sum(accepted) == spec["num_accepted_draft_tokens"]
          and math.isclose(spec["mean_acceptance_length"], 1 + sum(accepted) / count),
          f"{label}: inconsistent DFlash2 metrics: {spec}")
    # RequestOutputCollector can combine whole DELTAs (vLLM
    # v1/engine/output_processor.py). Every observed boundary before the
    # length cap must still land on an engine step. Only the last may clip.
    ends = list(accumulate([1] + [a + 1 for a in accepted]))
    check(ends[-2] < n <= ends[-1] and set(accumulate(emitted[:-1])).issubset(ends[:-1]),
          f"{label}: stream and verification steps disagree")
    return count


def generate(mode, ids, salt):
    params = dict(MODES[mode], prompt=ids, cache_salt=salt)
    n = params["max_tokens"]
    # Timestamp raw SSE lines on arrival. Parse them outside the timed interval.
    start = time.perf_counter_ns()
    with api("/v1/completions", params) as response:
        events = [(time.perf_counter_ns(), line[5:].strip()) for line in response if line.startswith(b"data:")]
    check(events and events[-1][1] == b"[DONE]", "Incomplete SSE response")
    generated, rows, steps = [], [], []
    previous = start
    usage = metrics = finish = prompt = None
    for now, raw in events[:-1]:
        event = json.loads(raw)
        if "error" in event:
            raise RuntimeError(event["error"])
        if event.get("usage"):
            usage, metrics = event["usage"], event["metrics"]
        for choice in event["choices"]:
            if choice.get("prompt_token_ids") is not None:
                prompt = choice["prompt_token_ids"]
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
            delta = choice.get("token_ids")
            if delta:
                steps.append([len(delta), (now - previous) / 1e6])
                previous = now
                generated.extend(delta)
                rows.extend(parse_logprobs(choice, params["logprobs"]))
    check(prompt == ids and finish == "length" and len(rows) == len(generated) == n,
          f"{salt}: incorrect prompt, finish reason or length ({finish}, {len(rows)}, {len(generated)})")
    check(usage["prompt_tokens"] == len(ids) and usage["completion_tokens"] == n
          and usage["prompt_tokens_details"]["cached_tokens"] == 0, f"{salt}: unexpected usage {usage}")
    prefill, decode = metrics["time_to_first_token_ms"], metrics["generation_time_ms"]
    rate = metrics["tokens_per_second"]
    check(prefill > 0 and decode > 0 and math.isclose(rate, 1000 * n / (prefill + decode)),
          f"Invalid server timings: {metrics}")
    spec = metrics.get("speculative_decoding")
    count = check_steps(mode, n, steps, spec, salt)
    timing = dict(
        prefill_ms=prefill, decode_ms=decode, tok_s=rate, decode_tok_s=1000 * (n - 1) / decode,
        decode_steps=count, ms_per_step=decode / count, mean_itl_ms=metrics["mean_itl_ms"],
        client_ttft_ms=steps[0][1], client_total_ms=(events[-1][0] - start) / 1e6,
    )
    return dict(generated_token_ids=generated, top_logprobs=rows, timing=timing,
                stream_steps=steps, speculative_decoding=spec)


def measure(mode, prompts, tokenizer):
    result = {}
    for key, prompt in prompts.items():
        ids = prompt["input_token_ids"]
        print(utc(), mode, key, f"input={len(ids)} warming up", flush=True)
        warmup = generate(mode, ids, f"{mode}-{key}-warmup")
        runs = [generate(mode, ids, f"{mode}-{key}-{i}") for i in range(REPEATS)]
        rate = median(run["timing"]["tok_s"] for run in runs)
        chosen = next(run for run in runs if run["timing"]["tok_s"] == rate)
        generated = chosen["generated_token_ids"]
        for i, trial in enumerate([warmup, *runs]):
            for j, (a, b) in enumerate(zip(generated, trial["generated_token_ids"], strict=True)):
                if a != b:
                    raise RuntimeError(
                        f"{mode}/{key}: trial {i} (0=warmup) diverged at token {j}: "
                        f"{chosen['top_logprobs'][j][:3]} vs {trial['top_logprobs'][j][:3]}")
        timings = [r["timing"] for r in runs]
        row = {
            "input_token_ids": ids, "generated_token_ids": generated,
            "text": tokenizer.decode(generated),
            "top_logprobs": chosen["top_logprobs"],
            **chosen["timing"],
            "stream_steps": chosen["stream_steps"], "trial_timings": timings,
            "identical_token_ids": True,
            "identical_top_logprobs": all(
                r["top_logprobs"] == chosen["top_logprobs"] for r in [warmup, *runs]),
        }
        if mode == "spec_off":
            row.update(prompt_probe(key, ids))
            check(row["next_token_top_logprobs"][0][0] == generated[0], "Probe ID mismatch")
        else:
            row["speculative_decoding"] = chosen["speculative_decoding"]
        print(utc(), mode, key, f"{rate:.3f} tok/s, top-k repeat={row['identical_top_logprobs']}",
              flush=True)
        result[key] = row
    return result


def first_difference(off, on, index):
    # At this step both models have consumed exactly the same token prefix.
    result = {"index": index}
    for mode, row in (("spec_off", off), ("dflash2", on)):
        best, second = row["top_logprobs"][index][:2]
        result[mode] = {"token_id": best[0], "logprob": best[1], "top1_minus_top2": best[1] - second[1]}
    return result


def check_timing(mode, key, row):
    label = f"{mode}/{key}"
    n = len(row["generated_token_ids"])
    trials = row["trial_timings"]
    check(len(trials) == REPEATS, f"{label}: trial count")
    rate = median(t["tok_s"] for t in trials)
    chosen = next(t for t in trials if t["tok_s"] == rate)
    check(all(row[k] == v for k, v in chosen.items()), f"{label}: mixed timing trials")
    for t in [row, *trials]:
        prefill, decode = t["prefill_ms"], t["decode_ms"]
        check(prefill > 0 and decode > 0 and t["decode_steps"] > 0
              and math.isclose(t["tok_s"], 1000 * n / (prefill + decode))
              and math.isclose(t["decode_tok_s"], 1000 * (n - 1) / decode)
              and math.isclose(t["ms_per_step"], decode / t["decode_steps"]),
              f"{label}: inconsistent throughput")
    stream = row["stream_steps"]
    count = check_steps(mode, n, stream, row.get("speculative_decoding"), label)
    check(row["decode_steps"] == count and row["client_ttft_ms"] == stream[0][1],
          f"{label}: inconsistent stream")


def compare_scores(off, on, length):
    # Scores condition on the preceding IDs. Stop *after* the first divergence.
    deltas = []
    exact = equal_values = 0
    for a, b in zip(off["top_logprobs"][:length], on["top_logprobs"][:length], strict=True):
        x, y = dict(a), dict(b)
        common = x.keys() & y.keys()
        check(common, "Disjoint top-k distributions at the same prefix")
        deltas.append(max(abs(x[i] - y[i]) for i in common))
        exact += a[:10] == b
        equal_values += [lp for _, lp in a[:10]] == [lp for _, lp in b]
    return {
        "same_prefix_steps": length,
        "step_0_max_abs_logprob_diff": deltas[0],
        "step_1_max_abs_logprob_diff": deltas[1] if length > 1 else None,
        "max_abs_logprob_diff": max(deltas),
        "identical_top10_steps": exact,
        "identical_top10_score_vectors": equal_values,
    }


def run_case(work, mode, record, env, prompts, tokenizer, graph=None):
    record["env"] = env.copy()
    if mode == "dflash2":
        record["env"]["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = "0"
    with serve(work, mode, record, record["env"], graph):
        verify_renderer(prompts)
        rows = measure(mode, prompts, tokenizer)
        record["finished_utc"] = utc()
    return rows


def ablation(work, env, prompts, tokenizer, files):
    """Run the original decode configuration and change one dispatch at a time."""
    report = {
        "design": "Compare single_off (FULL, one row), piecewise_off (PIECEWISE, one row), "
                  "padded_off (PIECEWISE, eight rows), and matched_off (PIECEWISE, eight rows, "
                  "packed decode disabled) against DFlash2 kernels "
                  "(cuda_on or triton_on). matched_off and triton_on are the published runs. "
                  "The same four prompts, warmup and three-trial protocol apply throughout. "
                  "Changing the row count tests all shape-dependent operations together, so it "
                  "does not attribute a change to one individual GEMM.",
        "controls": {}, "comparisons": {},
    }
    rows = {"matched_off": files["golden_spec_off.json"], "triton_on": files["golden_dflash2.json"]}
    # OFF ignores the speculative GDN switch. ON ignores packed single-token
    # decode. Use the original values for both switches in each control.
    original = dict(env, VLLM_GDN_DECODE_KERNEL="cuda", VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE="1")
    for name, mode, graph in [
        ("cuda_on", "dflash2", GRAPH["dflash2"]),
        ("single_off", "spec_off", GRAPH["dflash2"]),  # full decode at one request
        ("piecewise_off", "spec_off", dict(GRAPH["spec_off"],
                                           prefill_cudagraph_capture_token_sizes=[1, 32, 64])),
        ("padded_off", "spec_off", GRAPH["spec_off"]),
    ]:
        record = report["controls"][name] = {}
        rows[name] = run_case(work, mode, record, original, prompts, tokenizer, graph)
        for key, row in rows[name].items():
            check_timing(mode, key, row)
        record["throughput"] = {k: {m: r[m] for m in ("tok_s", "decode_tok_s", "trial_timings")}
                                for k, r in rows[name].items()}
        record["identical_top_logprobs"] = all(r["identical_top_logprobs"] for r in rows[name].values())
    report["full_vs_piecewise_one_row"] = {
        key: {
            "identical_ids": rows["single_off"][key]["generated_token_ids"]
            == rows["piecewise_off"][key]["generated_token_ids"],
            "identical_top20": rows["single_off"][key]["top_logprobs"]
            == rows["piecewise_off"][key]["top_logprobs"],
        } for key in prompts
    }
    for left in ("single_off", "piecewise_off", "padded_off", "matched_off"):
        for right in ("cuda_on", "triton_on"):
            comparison = report["comparisons"][f"{left}_vs_{right}"] = {}
            for key in prompts:
                a, b = rows[left][key], rows[right][key]
                eq = [x == y for x, y in zip(a["generated_token_ids"],
                                              b["generated_token_ids"][:64], strict=True)]
                count = eq.index(False) + 1 if False in eq else len(eq)
                comparison[key] = dict(match_count_64=sum(eq), **compare_scores(a, b, count))
            print(utc(), left, right, sum(v["match_count_64"] for v in comparison.values()),
                  "of 256, step 1", [v["step_1_max_abs_logprob_diff"] for v in comparison.values()], flush=True)
    return report


def summarize(files, meta):
    # The scheduler records acceptance before truncating the last verification
    # block. Throughput and concordance always use the IDs actually returned.
    meta["method"]["speculative_decoding"] = (
        "Raw vLLM acceptance counters precede max_tokens truncation. "
        "stream_steps counts only emitted IDs, including the first prefill token. "
        "A client event can merge several engine steps. decode_steps uses the engine count."
    )
    meta["method"]["parity"] = (
        "Compare each mode's independent greedy trajectory. At the first differing ID the prefix "
        "is still identical. Later positions may have different context. Top-10 equality requires "
        "identical order and scores, including ties. For same-prefix steps, compare logprobs "
        "by ID on the intersection of the two returned sets. Also compare the top ten sorted "
        "scores alone because a tie at rank ten can change the last returned ID. Indices are zero-based."
    )
    meta["verification"] = {}
    meta["throughput"] = {}
    steps = scores = matches_total = compared = 0
    for mode, params in MODES.items():
        results = files[f"golden_{mode}.json"]
        check(results.keys() == files["prompts.json"].keys() == PROMPTS.keys(), "Prompt set mismatch")
        for key, row in results.items():
            check(row["input_token_ids"] == files["prompts.json"][key]["input_token_ids"],
                  f"{mode}/{key}: input mismatch")
            check(row["identical_token_ids"] and row["identical_top_logprobs"],
                  f"{mode}/{key}: repeated IDs or logprobs differ")
            check(len(row["generated_token_ids"]) == params["max_tokens"], f"{mode}/{key}: short output")
            for tid, pairs in zip(row["generated_token_ids"], row["top_logprobs"], strict=True):
                check(topk(pairs, params["logprobs"], tid) == pairs, f"{mode}/{key}: unsorted scores")
                steps += 1
                scores += len(pairs)
            check_timing(mode, key, row)
        meta["throughput"][mode] = {
            key: {field: row[field] for field in ("tok_s", "decode_tok_s")}
            for key, row in results.items()
        }
    for key in PROMPTS:
        off = files["golden_spec_off.json"][key]
        on = files["golden_dflash2.json"][key]
        base = off["generated_token_ids"]
        mismatches = [i for i, tid in enumerate(base) if tid != on["generated_token_ids"][i]]
        matches = len(base) - len(mismatches)
        compared += len(base)
        matches_total += matches
        on.update(match_count_64=matches, match_rate_64=matches / len(base), mismatch_indices_64=mismatches)
        comparison = compare_scores(off, on, mismatches[0] + 1 if mismatches else len(base))
        print(utc(), key, f"match={matches}/64", comparison, flush=True)
        check(off["next_token_top_logprobs"] == off["top_logprobs"][0]
              and topk(off["last_prompt_token_top_logprobs"], 20) == off["last_prompt_token_top_logprobs"]
              and math.isfinite(off["last_prompt_token_logprob"]), f"{key}: prompt probe failed")
        accepted = on["speculative_decoding"]["per_step_accepted"]
        meta["verification"][key] = {
            "match_count_64": on["match_count_64"],
            "mismatch_indices_64": on["mismatch_indices_64"],
            "first_difference_64": first_difference(off, on, mismatches[0]) if mismatches else None,
            "same_prefix_scores": comparison,
            "identical_top_logprobs": {mode: files[f"golden_{mode}.json"][key]["identical_top_logprobs"]
                                       for mode in MODES},
            "probe_matches_first_top20": off["next_token_top_logprobs"] == off["top_logprobs"][0],
            "identical_top10_steps_first_64": sum(
                a[:10] == b for a, b in zip(off["top_logprobs"], on["top_logprobs"][:64], strict=True)
            ),
            "tokens_clipped_from_last_dflash2_step": (
                1 + len(accepted) + sum(accepted) - len(on["generated_token_ids"])
            ),
        }
    meta["verification_summary"] = {
        "median_trial_and_rate_identities": True, "probe_matches_first_top20": True,
        "generated_steps": steps, "top1_matches": steps, "finite_generated_logprobs": scores,
        "first_64_positions": compared, "first_64_equal_ids": matches_total,
        "first_64_match_rate": matches_total / compared, "exact_parity": matches_total == compared,
        "first_64_identical_top10": sum(v["identical_top10_steps_first_64"] for v in meta["verification"].values()),
        "max_same_prefix_logprob_diff": max(
            v["same_prefix_scores"]["max_abs_logprob_diff"] for v in meta["verification"].values()),
    }
    check(matches_total == compared and meta["verification_summary"]["first_64_identical_top10"] == compared,
          f"Cross-mode ID or top-10 mismatch: {meta['verification']}")


def check_inputs(meta):
    check(sha256(Path(__file__)) == meta["generator_sha256"], "Generator checksum mismatch")
    check(meta["sampling"] == MODES and meta["flags"] == FLAGS, "Sampling or model flags changed")
    for mode in MODES:
        record = meta["modes"][mode]
        check(record["argv"] == command(mode), f"{mode}: unexpected vLLM arguments")
        check(record["version"] == meta["vllm_version"], f"{mode}: version mismatch")
        check(record["env"]["VLLM_GDN_DECODE_KERNEL"] == "triton"
              and record["env"]["VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE"] == "0",
              f"{mode}: GDN configuration mismatch")
    controls = meta.get("ablation", {}).get("controls", {})
    servers = [*meta["modes"].values(), *controls.values()]
    for proof in (meta["before_start"], meta["after_shutdown"], *(m["after_shutdown"] for m in servers)):
        check(proof["process_count"] == 0 and proof["compute_processes"] == []
              and "No running processes found" in proof["nvidia_smi"]
              and [(gpu["index"], gpu["used_mib"], gpu["total_mib"]) for gpu in proof["gpus"]]
              == [(0, 2, 16311), (1, 2, 16311)], "Invalid GPU idle proof")
    for path, digest in {**meta["config_sha256"], **meta["flashinfer_sha256"]}.items():
        check(sha256(Path(path)) == digest, f"Input changed: {path}")


def verify():
    path = OUT / "baseline_meta.json"
    meta = json.loads(path.read_text())
    check_inputs(meta)
    check(set(meta["sha256"]) == {"prompts.json", "golden_spec_off.json", "golden_dflash2.json"},
          "Incomplete fixture manifest")
    files = {}
    for name, digest in meta["sha256"].items():
        check(sha256(OUT / name) == digest, f"Checksum failed: {name}")
        files[name] = json.loads((OUT / name).read_text())
    json.dumps([files, meta], allow_nan=False)
    expected = meta.copy()
    expected["method"] = meta["method"].copy()
    comparisons = {k: row.copy() for k, row in files["golden_dflash2.json"].items()}
    summarize(files, expected)
    check(expected == meta and comparisons == files["golden_dflash2.json"], "Verification data mismatch")
    print("Verified", meta["verification_summary"])
    print(sha256(path), path.name)


def publish(files, meta):
    summarize(files, meta)
    check_inputs(meta)
    with TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp)
        for name, data in files.items():
            (stage / name).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        meta["sha256"] = {name: sha256(stage / name) for name in files}
        (stage / "baseline_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        digests = {**meta["sha256"], "baseline_meta.json": sha256(stage / "baseline_meta.json")}
        for name in digests:
            (stage / name).replace(OUT / name)
        for name, digest in digests.items():
            check(sha256(OUT / name) == digest, f"Checksum failed: {name}")
            print(digest, name, flush=True)


def main():
    check(Path(sys.prefix) == VENV, f"Use {VENV}/bin/python")
    if sys.argv[1:] == ["--verify"]:
        return verify()
    check(sys.argv[1:] in ([], ["--ablation"]), f"Usage: {sys.argv[0]} [--verify | --ablation]")
    OUT.mkdir(parents=True, exist_ok=True)
    lock = os.open(OUT, os.O_RDONLY | os.O_DIRECTORY)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Linux PR_SET_CHILD_SUBREAPER. Run as a dedicated process.
    check(ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) == 0, "Cannot adopt orphaned workers")

    def interrupt(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)

    meta = {
        "started_utc": utc(), "before_start": require_idle(), "server": URL, "venv": str(VENV),
        "vllm_version": version("vllm"), "model": str(MODEL), "drafter": str(DRAFT),
        "generator_sha256": sha256(Path(__file__)),
        "versions": {p: version(p) for p in ("torch", "transformers", "tokenizers", "tiktoken", "flashinfer-python")},
        "config_sha256": {str(p): sha256(p) for p in (
            MODEL / "config.json", MODEL / "generation_config.json", MODEL / "tokenizer_config.json",
            MODEL / "tiktoken.model", MODEL / "tokenization_qwen4.py", MODEL / "encoding_qwen4.py",
            MODEL / "hf_quant_config.json", DRAFT / "config.json", Path(PROFILE), Path(FIX))},
        "flags": FLAGS, "cuda_fix": FIX, "max_jobs": 1, "modes": {},
        "chat": "Native Qwen4 apply_chat_template with one user message, default high effort, no BOS. "
                "Verified against /tokenize in each mode and checkpoint decode/encode.",
        "sampling": MODES, "warmups_per_prompt": 1, "measured_trials_per_prompt": REPEATS,
        "method": {
            "moe": "Both modes use vLLM CutlassExpertsFp4 NVFP4 W4A4, with an explicit weighted sum "
                   "after grouped GEMM (cutlass_moe.py:675-700). The four FlashInfer AOT libraries "
                   "supply PCIe IPC, sampling, topk and trtllm_utils. fused_moe_120.so is only "
                   "needed by the alternative FlashInferExperts backend. Its vLLM caller leaves "
                   "use_fused_finalize unset (flashinfer_cutlass_moe.py:402-426). FlashInfer "
                   "fused_moe/core.py:1738-1745,1813-1814 documents the default's non-associative "
                   "atomic reduction. Disabling autotuning does not force deterministic finalization.",
            "moe_preflight": "Separate CT211 experiment on 2026-12-19, vLLM 0.35.0rc1.dev528+gfce098680. "
                             "Default FlashInfer had diverged between p0_hello repeats. Retested with "
                             "--moe-backend flashinfer_cutlass --no-enable-flashinfer-autotune on the "
                             "original single-row Spec OFF graph. Both workers mapped fused_moe_120.so "
                             "(SHA-256 fcca2af3144fc932e301f65b33fe797009f63b79f23e7f7458867c88f83e06e8), "
                             "40 FlashInferExperts layers. All three trials matched warmup IDs 64/64 "
                             "(median 120.8161 tok/s). Against the original CUTLASS p0_hello control "
                             "(110.5856 tok/s) only 4/64 positions matched, with first divergence at "
                             "index 2 and max common-ID step-0 logprob delta 2.183816. Keep CUTLASS "
                             "for continuity and validated two-mode parity. This single-prompt test "
                             "does not establish FlashInfer parity across modes.",
            "graphs": "DFlash2 uses full decode with one anchor and seven proposals. Spec OFF uses "
                      "a PIECEWISE graph bucket of eight rows for one real token. Both use 32/64 "
                      "for prefill. This aligns shape-dependent HC and router dispatch, including "
                      "the FMA/MMA boundary at four rows (ops/cute_dsl/hc_down_silu.py:66-69). "
                      "Skip DFlash2's throwaway graph estimate. Keep KV profiling at utilization 0.80.",
            "gdn": "Use Triton and disable the separate packed one-token kernel. Both branches then "
                   "use fused_sigmoid_gating_delta_rule_update (qwen_gdn_linear_attn.py:2538,2734). "
                   "Global VLLM_BATCH_INVARIANT=1 failed on both ranks in CT211 preflight. The "
                   "selector test with triton also raised 'VLLM batch_invariant mode is not supported "
                   "for GDN_ATTN.' (v1/attention/selector.py:250-254).",
            "requests": "Serial, distinct cache_salt per request, zero cached tokens. "
                        "All timing fields, stream, scores and counters come from the same median tok_s "
                        "trial. trial_timings preserves all three measured trials in request order.",
            "tok_s": "vLLM tokens_per_second = N * 1000 / (prefill_ms + decode_ms), excludes queue.",
            "prefill_ms": "vLLM scheduled to first generated token.",
            "decode_ms": "vLLM first to last generated token. decode_tok_s = (N - 1) * 1000 / decode_ms.",
            "ms_per_step": "decode_ms / decode_steps, where DFlash2 steps are server verification iterations.",
            "stream_steps": "Client SSE [token_count, elapsed_ms] from request start or previous nonempty event.",
            "top_logprobs": "Raw [token_id, natural log probability] sorted by decreasing score then "
                            "increasing ID. A selected token tied for the maximum comes first.",
            "probe": "Separate Spec OFF max_tokens=1, prompt_logprobs=20, logprobs=20, non-streaming. "
                     "last_prompt_token_top_logprobs excludes the final input from the conditioning prefix. "
                     "next_token_top_logprobs conditions on the entire prompt.",
            "match_rate_64": "Fraction of equal IDs at the same first 64 positions, zero-based mismatch indices.",
            "repeat_checks": "Compare all measured trials and warmup against the median trial, including EOS.",
            "text": "Native Qwen4 decode with special tokens retained, including all IDs after EOS.",
        },
    }
    with TemporaryDirectory(dir=OUT, prefix=".run-") as tmp:
        work = Path(tmp)
        env = meta["env"] = server_env(work)
        os.environ.update(env)
        # Transformers touches CUDA even for tokenizer initialization. Release
        # its driver handles before starting TP2, retaining just the BPE codec.
        with ProcessPoolExecutor(max_workers=1) as pool:
            prompts, tokenizer = pool.submit(render).result()
        require_idle(wait=10)
        files = {"prompts.json": prompts}
        meta["flashinfer_sha256"] = stage_flashinfer(work)
        # Validate the tighter DFlash2 memory budget first. Compare IDs only
        # after both engines have exited, always using Spec OFF as the baseline.
        for mode in ("dflash2", "spec_off"):
            record = meta["modes"][mode] = {}
            files[f"golden_{mode}.json"] = run_case(work, mode, record, env, prompts, tokenizer)
        if sys.argv[1:]:
            meta["ablation"] = ablation(work, env, prompts, tokenizer, files)
    meta["after_shutdown"] = require_idle()
    meta["completed_utc"] = utc()
    publish(files, meta)
    print(utc(), "published", OUT, flush=True)


if __name__ == "__main__":
    main()
