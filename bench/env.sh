# Sourced by both entry points. Never build on the VM or use /tmp on CT211.
set -euo pipefail
source /etc/profile.d/barbatos-rust-cuda.sh
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ $(findmnt -n -o SOURCE -T /) != */subvol-211-disk-* || $(stat -c %d /data) == "$(stat -c %d /)" ]]; then
    echo "Expected CT211 with separate /data" >&2
    exit 1
fi
B=/data/barbatos-serve/bench-build
mkdir -p "$B"/{tmp,cuda-cache,cache,home,toolkit}
export LC_ALL=C TMPDIR="$B/tmp" TEMP="$B/tmp" TMP="$B/tmp" CUDA_CACHE_PATH="$B/cuda-cache"
export HOME="$B/home" XDG_CACHE_HOME="$B/cache" CUDA_DEVICE_ORDER=PCI_BUS_ID
export PATH="$B/toolkit/usr/local/cuda-13.3/bin:$PATH"
export OMP_NUM_THREADS=12 OMP_PLACES=threads OMP_PROC_BIND=spread OMP_DYNAMIC=false
ulimit -c 0
CUPTI="$B/toolkit/usr/local/cuda-13.3/targets/x86_64-linux"
export LD_LIBRARY_PATH="$CUPTI/lib:$LD_LIBRARY_PATH"
