#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
if ! (( $# )); then set -- 01 02 03 04 05; fi
{
    date -u
    nvcc --version
    g++ --version
    nvidia-smi --query-gpu=index,name,driver_version,pci.bus_id,compute_cap,pcie.link.gen.max,pcie.link.width.max,memory.total --format=csv
    nvidia-smi topo -m
    lscpu -e=CPU,CORE,ONLINE,CACHE
    cat /sys/fs/cgroup/cpuset.cpus.effective
    sha256sum *.cu *.cpp *.cuh *.h *.sh audit.py
} > "$B/environment.log"
for num; do
    case "$num" in
        0[1-4])
            if ! command -v cuobjdump >/dev/null || ! command -v nvdisasm >/dev/null ||
               [[ $num == 03 && ( ! -f "$CUPTI/include/cupti_callbacks.h" || ! -f "$CUPTI/lib/libcupti.so" ) ]]; then
                bash toolkit.sh "$num"
            fi
            args=()
            case "$num" in
                03)
                    args=(-lcublasLt -lcuda -I"$CUPTI/include" -L"$CUPTI/lib" -lcupti -Xcompiler=-fopenmp,-march=native)
                    BENCH_CUBINS=$(mktemp -d "$B/modules.XXXXXX")
                    export BENCH_CUBINS
                    echo "$BENCH_CUBINS" > "$B/03.modules"
                    ;;
                04) args=(-lcuda) ;;
            esac
            nvcc -std=c++20 -O3 -gencode=arch=compute_120a,code=sm_120a -lineinfo -Xptxas=-v -Xcompiler=-pthread \
                 "$num"_*.cu -o "$B/$num" "${args[@]}" 2>&1 | tee "$B/$num.compile"
            cuobjdump --dump-sass "$B/$num" > "$B/$num.sass"
            ;;
        05)
            g++ -std=c++20 -O3 -march=native -mavx512f -mavx512bw -mavx512vl -mavx512vnni \
                -mavx512bf16 -fopenmp 05_avx512_mxfp4.cpp -o "$B/05"
            objdump -d -Mintel --no-show-raw-insn "$B/05" > "$B/05.asm"
            ;;
        *) echo "Unknown test $num" >&2; exit 1 ;;
    esac
    "$B/$num" 2>&1 | tee "$B/$num.log"
    python3 audit.py "$num" | tee "$B/$num.audit"
done
nvidia-smi | tee "$B/after.log"
apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader)
if [[ -n "$apps" ]]; then
    printf 'GPU processes still present\n%s\n' "$apps" >&2
    exit 1
fi
