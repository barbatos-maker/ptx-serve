"""Independent CPU oracle. Only touch the selected rows of each safetensors file."""
import json
import mmap
import os
import struct
import sys
from pathlib import Path

assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
root = Path(sys.argv[1])
prefix = "model.language_model.layers.1.ple.ple_embedding."
tensors = {}
maps = []
for i in range(1, 7):
    with (root / f"model-{i:05d}-of-00011.safetensors").open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
        mapping = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        mapping.madvise(mmap.MADV_RANDOM)
        maps.append(mapping)
        for key, spec in header.items():
            if key.startswith(prefix):
                tensors[key[len(prefix):]] = (mapping, 8 + size + spec["data_offsets"][0])

mul = struct.unpack_from("<3q", *tensors["layer_multipliers"])
offsets = struct.unpack_from("<16q", *tensors["ngram_heads_offsets"])
sizes = struct.unpack_from("<16q", *tensors["ngram_heads_vocab_sizes"])
scale, = struct.unpack_from("<f", *tensors["ngram_embedding.weight_scale"])
assert scale == 21 / 4096


def convert(b):
    e, m = divmod(b & 127, 8)
    assert (e, m) != (15, 7)
    x = ((-1.0 if b >= 128 else 1.0) * scale * (m + (8 if e else 0))
         * 2 ** (max(1, e) - 10))
    bits, = struct.unpack("<I", struct.pack("<f", x))
    return bits, round(bits / 65536)


eos = 248044
for seq in [[7, 11, 42, eos, 42, 99, 248046, 42],
            [eos, eos, 248319, 0, 1, 248068, 42, eos, 11, 42],
            [148924, 154982, 88005, 248045, 74455, 198, 248068],
            [i * 7919 % 248320 for i in range(80)]]:
    for j, token in enumerate(seq):
        history = seq[max(0, j-2):j][::-1] + [eos, eos]
        if history[0] == eos:
            history[1] = eos
        h = token * mul[0] ^ history[0] * mul[1]
        hashes = [h] * 8 + [h ^ history[1] * mul[2]] * 8
        rows = []
        raw = bytearray()
        for word, size, offset in zip(hashes, sizes, offsets):
            signed = (word + 2**63) % 2**64 - 2**63
            row = offset + signed % size
            rows.append(row)
            part, within = divmod(row, 1250028)
            mm, start = tensors[f"ngram_embedding.shard_{part}.weight"]
            pos = start + within * 128
            raw.extend(mm[pos:pos+128])
        fp32, bf16 = zip(*(convert(b) for b in raw))
        print(json.dumps(dict(reset=j == 0, token=token, rows=rows, fp32=fp32, bf16=bf16)))

