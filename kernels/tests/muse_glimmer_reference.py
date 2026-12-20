"""Stream the independent oracle's BF16 logits to the verifier, without writing fixtures."""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import gen_muse_glimmer_golden as ref

import torch
from vllm import _custom_ops
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    _mxfp8_e4m3_quantize_torch,
)


def main():
    ref.torch = torch
    ref.ops = _custom_ops
    ref.quantize_mx8 = _mxfp8_e4m3_quantize_torch
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(0)
    baseline = json.loads((ref.OUT / "baseline_meta.json").read_bytes())
    if hashlib.sha256(ref.SCRIPT.read_bytes()).hexdigest() != baseline["generator_sha256"]:
        raise ValueError("Reference generator changed")
    for name in ("prompts.json", "golden_spec_off.json"):
        if hashlib.sha256((ref.OUT / name).read_bytes()).hexdigest() != baseline["sha256"][name]:
            raise ValueError(f"Oracle fixture changed: {name}")
    prompts = ref.read(ref.OUT / "prompts.json")
    golden = ref.read(ref.OUT / "golden_spec_off.json")
    model = ref.Model()
    if model.shards != baseline["weights_sha256"]:
        raise ValueError("Checkpoint differs from the oracle")
    for key in sorted(prompts):
        batch = ref.Batch(model, [prompts[key]["input_token_ids"]])
        for step, token in enumerate(golden[key]["generated_token_ids"]):
            if step == 0:
                output, _ = batch.prefill()
            else:
                x = batch.forward(ids, batch.lengths + (step - 1))
                output = model.head(x)
            logits, _ = output
            ids = logits.argmax(-1)
            if ids.item() != token or logits.dtype != torch.bfloat16 or not logits.isfinite().all():
                raise ValueError(f"Oracle replay mismatch at {key} step {step}")
            sys.stdout.buffer.write(logits.view(torch.uint8).cpu().numpy().tobytes())


if __name__ == "__main__":
    with torch.inference_mode():
        main()
