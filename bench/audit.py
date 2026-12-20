"""Inspect the instructions actually used by one bench/run.sh target."""
import re
import subprocess
import sys
from pathlib import Path

build = Path("/data/barbatos-serve/bench-build")


def require(condition, detail):
    if not condition:
        raise SystemExit(detail)


def functions(sass):
    result = {}
    parts = re.split(r"\bFunction\s*:\s*(\S+)\n", sass)
    for name, body in zip(parts[1::2], parts[2::2]):
        require(re.search(r"/\*[0-9a-f]+\*/\s+\S+.*;", body), f"Empty SASS for {name}")
        require(name not in result, f"Duplicate kernel {name}")
        result[name] = body
    return result


def library_kernels(wanted):
    directory = Path((build / "03.modules").read_text().strip())
    found = {}
    with (build / "03.lt.sass").open("w") as dest:
        for cubin in sorted(directory.glob("*.cubin")):
            data = cubin.read_bytes()
            names = [s for s in sorted(wanted) if s.encode() + b"\0" in data]
            if not names:
                continue
            dump = subprocess.check_output(
                ["cuobjdump", "--dump-sass", "--function", ",".join(names), cubin], text=True
            )
            dest.write(dump)
            parsed = functions(dump)
            for name in names:
                require(name in parsed, f"Missing {name} in {cubin}")
                require(name not in found or found[name] == parsed[name], f"Ambiguous {name}")
                found[name] = parsed[name]
    require(wanted == found.keys(), f"Unresolved cuBLASLt functions {wanted - found.keys()}")
    return found


def gpu(num):
    text = (build / f"{num}.sass").read_text()
    require("code for sm_120a" in text, "Expected sm_120a")
    kernels = functions(text)
    require(kernels, "No device code found")
    log = (build / f"{num}.compile").read_text()
    stats = re.findall(r"Function properties for (\S+)\s+\d+ bytes stack frame, (\d+) bytes spill stores, "
                       r"(\d+) bytes spill loads\s+ptxas info\s+: Used (\d+) registers", log)
    require({s[0] for s in stats} == kernels.keys(), "ptxas and SASS kernel sets differ")
    regs = {name: int(r) for name, _, _, r in stats}
    require(all(st == ld == "0" for _, st, ld, _ in stats), "ptxas reported spills")
    if num == "01":
        for op in ("LDG.E.128", "STG.E.128"):
            require(op in text, f"Missing {op}")
    if num == "02":
        for body in kernels.values():
            for op in ("LDG.E.128", "STG.E.128", "LDG.E.STRONG.SYS", "STG.E.STRONG.SYS"):
                require(op in body, f"Missing {op}")
    if num == "03":
        for op in ("F2FP.F16.E2M1", "F2FP.F16.E4M3", "OMMA.SF.16864.F32.E2M1.E2M1.E8",
                   "OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X", "QMMA.16832.F32.E4M3.E4M3"):
            require(op in text, f"Missing {op}")
        run = (build / "03.log").read_text()
        require("MATMUL PASS" in run and run.count("\nMAT ") == 91, "Incomplete shape sweep")
        executed = {}
        for r, local, name in re.findall(r"^KERNEL (\d+) (\d+) (\S+)", run, re.M):
            require(int(local) == 0, f"Local memory used by {name}")
            executed[name] = int(r)
        require(kernels.keys() <= executed.keys(), "Untested custom kernel")
        library = library_kernels(executed.keys() - kernels.keys())
        require(library, "No library kernels found")
        kernels.update(library)
        regs.update(executed)
    st = ld = 0
    for name, body in sorted(kernels.items()):
        stores = len(re.findall(r"\bSTL\b", body))
        loads = len(re.findall(r"\bLDL\b", body))
        print(f"SASS {num} registers={regs[name]} STL={stores} LDL={loads} {name}")
        st += stores
        ld += loads
    print(f"TOTAL {num} kernels={len(kernels)} STL={st} LDL={ld}")
    require(st + ld == 0, "Detected local-memory instructions")


def cpu():
    text = (build / "05.asm").read_text()
    for name, op in [("dot_bf16", "vdpbf16ps"), ("dot_vnni", "vpdpwssd")]:
        body = text.split(f"<{name}>:\n", 1)[-1].split("\n\n", 1)[0]
        zmm = [s for s in body.splitlines() if re.search(r"\bzmm\d+\b", s)]
        regs = sorted(set(re.findall(r"\bzmm\d+\b", body)))
        stack = [s for s in body.splitlines() if re.search(r"\[[^\]]*\b(rsp|rbp)\b", s)]
        require(zmm and op in body, f"Missing {op}")
        print(f"ASM {name} ZMM_insns={len(zmm)} regs={','.join(regs)} {op}={body.count(op)} stack_refs={len(stack)}")
        require(not stack, f"Inspect possible spills in {name}: {stack}")


if __name__ == "__main__":
    if sys.argv[1] == "05":
        cpu()
    else:
        gpu(sys.argv[1])
