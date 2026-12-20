"""Run cuobjdump on a built archive and fail on any local load or store."""

import re
import subprocess
import sys

if len(sys.argv) != 2:
    sys.exit("usage: python3 audit_sass.py path/to/libptx_kernels.a")
sass = subprocess.check_output(["cuobjdump", "--dump-sass", sys.argv[1]], text=True)
parts = re.split(r"^\s*Function\s*:\s*(\S+)", sass, flags=re.MULTILINE)
symbols = parts[1::2]
names = subprocess.check_output(
    ["c++filt"], input="\n".join(symbols), text=True
).splitlines()
if not names:
    sys.exit("No device functions found")
ops = ("OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X", "OMMA.SF.16864.F32.E2M1.E2M1.E8",
       "QMMA.16832.F32.E4M3.E4M3", "HMMA.16816.F32.BF16",
       "IDP.4A.S8.S8", "LDG.E.STRONG.SYS", "STG.E.STRONG.SYS")
missing = [op for op in ops if op not in sass]
# CUDA 13.3 prints FP16 as the unsuffixed HMMA.16816.F32.
if not re.search(r"\bHMMA\.16816\.F32(?:\.F16)?\s", sass):
    missing.append("FP16 HMMA")
if missing:
    sys.exit(f"Missing device instructions {missing}")
rows = []
for name, body in zip(names, parts[2::2], strict=True):
    name = name.replace("(anonymous namespace)::", "").replace("(Mode)", "")
    short = name.removeprefix("void ").split("(")[0]
    counts = [len(re.findall(r"\b" + op + r"\b", body)) for op in ("STL", "LDL")]
    rows.append((short, *counts))
print("| Kernel | STL | LDL |")
print("|---|---:|---:|")
for name, stores, loads in sorted(rows):
    print(f"| `{name}` | {stores} | {loads} |")
if any(stores or loads for _, stores, loads in rows):
    sys.exit("Local memory traffic detected")
print(f"\nAll {len(rows)} functions passed.")
