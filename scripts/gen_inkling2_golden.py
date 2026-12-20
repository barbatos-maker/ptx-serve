#!/hdd/tools/vllm-inkling2/.venv/bin/python -B
"""Generate Inkling-2-Mini reference data on CT211, with exclusive access to TP2.

    source /etc/profile.d/barbatos-rust-cuda.sh
    ./scripts/gen_inkling2_golden.py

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
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import psutil
from tokenizers import Tokenizer

OUT = Path("/data/barbatos-serve/fixtures/inkling2_golden")
VENV = Path("/hdd/tools/vllm-inkling2/.venv")
MODEL = Path("/hdd/model/Inkling-2-Mini")
DRAFT = Path("/hdd/model/Inkling-2-Mini-DFlash2")
FIX = "/hdd/tools/worker-eval/results/vllm_qwen4_tp2/env_fix.sh"
SERVED = "inkling-2-mini"
HOST, PORT = "127.0.0.1", 18091
URL = f"http://{HOST}:{PORT}"
HTTP = build_opener(ProxyHandler({}))
PROMPTS = {
    "p0_hello": "Hello, world!",
    "p1_code": "Write a Python function to compute the nth Fibonacci number iteratively with type hints.",
    "p2_ko": "PCIe Gen5 P2P 통신이 멀티 GPU LLM 추론에 유리한 이유를 세 문장으로 설명해줘.",
    "p3_reason": "What is 17 * 23 + 19? Show brief reasoning.",
}
FLAGS = {
    "KV_OFFLOAD_GB": 0, "MAX_LEN": 4096, "MAX_SEQS": 2, "MAX_BATCHED": 512,
    "GPU_UTIL": 0.80, "LANG_ONLY": 1, "PCIE_IPC": 1, "SLEEP_MODE": 0,
    "TP": 2, "KV": "fp8", "DRAFT_KV": "bfloat16", "DRAFT_QUANT": "fp8_per_channel",
    "SPEC_TOKENS": 7, "DRAFT_SAMPLE": "probabilistic",
}
SPEC = {
    "method": "dflash", "model": str(DRAFT), "num_speculative_tokens": FLAGS["SPEC_TOKENS"],
    "kv_cache_dtype": FLAGS["DRAFT_KV"], "draft_sample_method": FLAGS["DRAFT_SAMPLE"],
    "quantization": FLAGS["DRAFT_QUANT"],
}
GRAPH = {
    "decode_cudagraph_capture_request_sizes": [1, 2],
    "prefill_cudagraph_capture_token_sizes": [1, 2, 4, 8, 16, 24, 32],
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


def command(mode):
    args = [
        str(VENV / "bin/vllm"), "serve", str(MODEL), "--served-model-name", SERVED,
        "--host", HOST, "--port", str(PORT), "--tensor-parallel-size", str(FLAGS["TP"]),
        "--max-model-len", str(FLAGS["MAX_LEN"]), "--max-num-seqs", str(FLAGS["MAX_SEQS"]),
        "--max-num-batched-tokens", str(FLAGS["MAX_BATCHED"]),
        "--gpu-memory-utilization", f"{FLAGS['GPU_UTIL']:.2f}",
        "--kv-cache-dtype", FLAGS["KV"], "--disable-extensible-kv-cache",
        "--language-model-only", "--enable-prefix-caching", "--safetensors-load-strategy", "lazy",
        "--reasoning-parser", "inkling", "--enable-auto-tool-choice", "--tool-call-parser", "inkling",
        "--compilation-config", json.dumps(GRAPH), "--seed", "0", "--max-logprobs", "20",
        "--logprobs-mode", "raw_logprobs", "--enable-per-request-metrics",
        "--enable-prompt-tokens-details", "--stream-interval", "1",
    ]
    if mode == "dflash2":
        args += ["--speculative-config", json.dumps(SPEC), "--per-request-spec-decode-metrics", "detailed"]
    return args


def server_env(work):
    # The standard launcher forces speculation and shared cache paths. Reuse
    # its CT211 CUDA fixes but give each server a private writable environment.
    env = {
        "PATH": f"{VENV}/bin:{os.environ['PATH']}", "LC_ALL": "C.UTF-8",
        "HOME": str(work), "TMPDIR": str(work), "XDG_CACHE_HOME": str(work / "cache"),
        "HF_HOME": str(work / "hf"), "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "TORCH_EXTENSIONS_DIR": str(work / "extensions"), "TRITON_CACHE_DIR": str(work / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(work / "inductor"), "CUDA_CACHE_PATH": str(work / "nv"),
        "VLLM_CACHE_ROOT": str(work / "vllm"), "FLASHINFER_WORKSPACE_BASE": str(work),
        "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC": "1", "VLLM_ENGINE_READY_TIMEOUT_S": "1800",
        "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "CUDA_VISIBLE_DEVICES": "0,1",
        "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "TORCHINDUCTOR_COMPILE_THREADS": "1", "TOKENIZERS_PARALLELISM": "false",
    }
    env.update({k: str(v) for k, v in FLAGS.items()})
    return env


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
                and [card["used_mib"] for card in state["gpus"]] == [2, 2]):
            print(utc(), "GPU processes 0, VRAM 2 + 2 MiB", flush=True)
            return state
        check(time.monotonic() < deadline, f"GPUs are not idle\n{state['nvidia_smi']}")
        time.sleep(1)


def stop_tree(proc):
    # The API server runs in its own session. PR_SET_CHILD_SUBREAPER also
    # catches orphaned workers even if multiprocessing gave them a new PGID.
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            pass
    for sig, timeout in ((signal.SIGTERM, 5), (signal.SIGKILL, 15)):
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
        if proc.poll() is None:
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
def serve(work, mode, record):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((HOST, PORT))
    path = work / f"{mode}.log"
    args = command(mode)
    record.update(argv=args, started_utc=utc())
    print(utc(), mode, "starting", path, flush=True)
    shell = f'source /etc/profile.d/barbatos-rust-cuda.sh && source {FIX} && export MAX_JOBS=1 && exec "$@"'
    proc = None
    try:
        with path.open("wb") as log:
            proc = subprocess.Popen(
                ["bash", "-ec", shell, "vllm", *args], cwd=work, env=server_env(work),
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
        record["ready_utc"] = utc()
        print(utc(), mode, "ready", flush=True)
        yield
    except BaseException:
        if path.exists():
            print(path.read_text(errors="replace")[-4000:], file=sys.stderr)
        raise
    finally:
        saved = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        try:
            try:
                if proc is not None:
                    stop_tree(proc)
            finally:
                record["after_shutdown"] = require_idle(wait=45)
        finally:
            for sig, handler in saved.items():
                signal.signal(sig, handler)


def render(tokenizer):
    prompts = {}
    for key, text in PROMPTS.items():
        data = request_json("/tokenize", {
            "model": SERVED, "messages": [{"role": "user", "content": text}],
            "add_generation_prompt": True, "add_special_tokens": False,
        })
        ids = data["tokens"]
        rendered = tokenizer.decode(ids, skip_special_tokens=False)
        check(ids and len(ids) == data["count"] and tokenizer.encode(
            rendered, add_special_tokens=False).ids == ids, f"{key}: tokenizer round-trip failed")
        check(text in rendered and ids[-1] == 200010, f"{key}: invalid chat template")
        prompts[key] = dict(prompt=text, rendered_text=rendered, input_token_ids=ids)
    return prompts


def topk(items, k, selected=None):
    pairs = sorted(items, key=lambda pair: -pair[1])[:k]
    check(len({i for i, _ in pairs}) == k and all(
        0 <= i < 200058 and math.isfinite(lp) and -9999 < lp <= 1e-5 for i, lp in pairs
    ), f"Invalid top-{k}: {pairs}")
    if selected is not None:
        check(pairs[0][0] == selected, f"Greedy ID {selected} disagrees with top-{k}: {pairs}")
    return pairs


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


def prompt_probe(ids):
    # prompt_logprobs[-1] predicts the last *input* from the preceding prefix.
    # The separate one-token completion predicts the next ID after all inputs.
    params = dict(MODES["spec_off"], prompt=ids, stream=False, max_tokens=1,
                  prompt_logprobs=20, cache_salt="probe-" + str(len(ids)))
    del params["stream_options"]
    choice, = request_json("/v1/completions", params)["choices"]
    check(choice["prompt_token_ids"] == ids and len(choice["token_ids"]) == 1, "Invalid probe")
    last = choice["prompt_logprobs"]
    check(len(last) == len(ids) and last[0] is None, "Prompt logprobs misaligned")
    return {
        "last_prompt_token_top_logprobs": topk(
            ((int(i), entry["logprob"]) for i, entry in last[-1].items()), 20),
        "last_prompt_token_logprob": last[-1][str(ids[-1])]["logprob"],
        "next_token_top_logprobs": parse_logprobs(choice, 20)[0],
    }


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
    if mode == "dflash2":
        check(spec and spec["num_spec_steps"] > 0 and spec["num_spec_tokens"] == FLAGS["SPEC_TOKENS"],
              f"DFlash2 metrics missing: {metrics}")
    else:
        check(not spec, f"Unexpected speculation: {spec}")
    count = spec["num_spec_steps"] if spec else n - 1
    timing = dict(
        prefill_ms=prefill, decode_ms=decode, tok_s=rate, decode_tok_s=1000 * (n - 1) / decode,
        decode_steps=count, ms_per_step=decode / count, mean_itl_ms=metrics["mean_itl_ms"],
        client_ttft_ms=steps[0][1], client_total_ms=(events[-1][0] - start) / 1e6,
    )
    return dict(generated_token_ids=generated, top_logprobs=rows, timing=timing,
                stream_steps=steps, speculative_decoding=spec)


def measure(mode, prompts, tokenizer, reference):
    result = {}
    for key, prompt in prompts.items():
        ids = prompt["input_token_ids"]
        print(utc(), mode, key, f"input={len(ids)} warming up", flush=True)
        warmup = generate(mode, ids, f"{mode}-{key}-warmup")
        runs = [generate(mode, ids, f"{mode}-{key}-{i}") for i in range(REPEATS)]
        rate = median(run["timing"]["tok_s"] for run in runs)
        chosen = next(run for run in runs if run["timing"]["tok_s"] == rate)
        generated = chosen["generated_token_ids"]
        check(all(r["generated_token_ids"] == generated for r in [warmup, *runs]),
              f"{mode}/{key}: token IDs changed between repetitions")
        row = {
            "input_token_ids": ids, "generated_token_ids": generated,
            "text": tokenizer.decode(generated, skip_special_tokens=False),
            "top_logprobs": chosen["top_logprobs"], **chosen["timing"],
            "stream_steps": chosen["stream_steps"], "trial_timings": [r["timing"] for r in runs],
            "identical_token_ids": True,
            "identical_top_logprobs": all(
                r["top_logprobs"] == chosen["top_logprobs"] for r in [warmup, *runs]),
        }
        if mode == "spec_off":
            row.update(prompt_probe(ids))
            check(row["next_token_top_logprobs"][0][0] == generated[0], "Probe ID mismatch")
        else:
            base = reference[key]["generated_token_ids"]
            mismatches = [i for i, tid in enumerate(base) if tid != generated[i]]
            matches = len(base) - len(mismatches)
            row.update(
                speculative_decoding=chosen["speculative_decoding"], match_count_64=matches,
                match_rate_64=matches / len(base), mismatch_indices_64=mismatches,
            )
        print(utc(), mode, key, f"{rate:.3f} tok/s, top-k repeat={row['identical_top_logprobs']}",
              f"match={row.get('match_count_64', '-')}/64", flush=True)
        result[key] = row
    return result


def publish(files, meta):
    # The scheduler records acceptance before truncating the last verification
    # block. Throughput and concordance always use the IDs actually returned.
    meta["method"]["speculative_decoding"] = (
        "Raw vLLM acceptance counters precede max_tokens truncation. "
        "stream_steps counts only emitted IDs, including the first prefill token."
    )
    meta["verification"] = {}
    for key in PROMPTS:
        off = files["golden_spec_off.json"][key]
        on = files["golden_dflash2.json"][key]
        accepted = on["speculative_decoding"]["per_step_accepted"]
        emitted = [count for count, _ in on["stream_steps"]]
        before_limit = [1] + [n + 1 for n in accepted]
        check(emitted[:-1] == before_limit[:-1] and emitted[-1] <= before_limit[-1],
              f"{key}: stream and verification steps disagree")
        meta["verification"][key] = {
            "probe_matches_first_top20": off["next_token_top_logprobs"] == off["top_logprobs"][0],
            "identical_top10_steps_first_64": sum(
                a[:10] == b for a, b in zip(off["top_logprobs"], on["top_logprobs"][:64], strict=True)
            ),
            "tokens_clipped_from_last_dflash2_step": before_limit[-1] - emitted[-1],
        }
    with TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp)
        for name, data in files.items():
            (stage / name).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        meta["sha256"] = {name: sha256(stage / name) for name in files}
        (stage / "baseline_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        for name in [*files, "baseline_meta.json"]:
            (stage / name).replace(OUT / name)


def main():
    check(Path(sys.prefix) == VENV, f"Use {VENV}/bin/python")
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
        "versions": {p: version(p) for p in ("torch", "transformers", "tokenizers", "flashinfer-python")},
        "config_sha256": {str(p): sha256(p) for p in (
            MODEL / "config.json", MODEL / "generation_config.json", MODEL / "tokenizer.json",
            MODEL / "chat_template.jinja", DRAFT / "config.json")},
        "flags": FLAGS, "cuda_fix": FIX, "max_jobs": 1, "modes": {},
        "chat": "vLLM /tokenize, one user message, default Inkling effort 0.9, no BOS",
        "sampling": MODES, "warmups_per_prompt": 1, "measured_trials_per_prompt": REPEATS,
        "method": {
            "requests": "Serial, distinct cache_salt per request, zero cached tokens. Median trial by tok_s.",
            "tok_s": "vLLM tokens_per_second = N * 1000 / (prefill_ms + decode_ms), excludes queue.",
            "prefill_ms": "vLLM scheduled to first generated token.",
            "decode_ms": "vLLM first to last generated token. decode_tok_s = (N - 1) * 1000 / decode_ms.",
            "ms_per_step": "decode_ms / decode_steps, where DFlash2 steps are server verification iterations.",
            "stream_steps": "Client SSE [token_count, elapsed_ms] from request start or previous nonempty event.",
            "top_logprobs": "Per generated ID, descending [token_id, natural log probability] from raw_logprobs.",
            "probe": "Separate Spec OFF max_tokens=1, prompt_logprobs=20, logprobs=20, non-streaming. "
                     "last_prompt_token_top_logprobs excludes the final input from the conditioning prefix. "
                     "next_token_top_logprobs conditions on the entire prompt.",
            "match_rate_64": "Fraction of equal IDs at the same first 64 positions, zero-based mismatch indices.",
            "repeat_checks": "Compare all measured trials and warmup against the median trial, including EOS.",
            "text": "tokenizer.json decode with special tokens retained, including all IDs after EOS.",
        },
    }
    work = OUT / ".work"
    fresh = not work.exists()
    work.mkdir(exist_ok=True)
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    files = {}
    for mode in MODES:
        record = meta["modes"][mode] = {}
        with serve(work, mode, record):
            prompts = render(tokenizer)
            check(files.setdefault("prompts.json", prompts) == prompts, "Chat rendering differs across modes")
            files[f"golden_{mode}.json"] = measure(
                mode, prompts, tokenizer, files.get("golden_spec_off.json"))
            record["finished_utc"] = utc()
    meta["after_shutdown"] = meta["modes"]["dflash2"]["after_shutdown"]
    meta["completed_utc"] = utc()
    publish(files, meta)
    if fresh:
        shutil.rmtree(work)
    print(utc(), "published", OUT, flush=True)


if __name__ == "__main__":
    main()
