#!/bin/bash
# Extract optional CUDA packages on /data, without installing them on /.
set -euo pipefail
source "$(dirname "$0")/env.sh"
for tool in cuobjdump nvdisasm cupti cupti-dev; do
    if [[ $tool == cupti* && ${1:-03} != 03 ]]; then continue; fi
    case "$tool" in
        cupti)
            [[ ! -f "$CUPTI/lib/libcupti.so.13" ]] || continue
            version=13.3.75-1 ;;
        cupti-dev)
            [[ ! -f "$CUPTI/include/cupti_callbacks.h" || ! -f "$CUPTI/lib/libcupti.so" ]] || continue
            version=13.3.75-1 ;;
        *)
            if command -v "$tool" >/dev/null; then continue; fi
            version=13.3.73-1 ;;
    esac
    info=$(apt-cache -o Dir::Cache::pkgcache="" -o Dir::Cache::srcpkgcache="" show "cuda-$tool-13-3=$version")
    deb=$(awk '/^Filename:/ {print $2; exit}' <<< "$info")
    sha=$(awk '/^SHA256:/ {print $2; exit}' <<< "$info")
    if ! echo "$sha  $B/$tool.deb" | sha256sum -c --status - 2>/dev/null; then
        curl -fsSL --retry 2 "https://developer.download.nvidia.com/compute/cuda/repos/debian13/x86_64/$deb" -o "$B/$tool.deb"
    fi
    echo "$sha  $B/$tool.deb" | sha256sum -c -
    dpkg-deb -x "$B/$tool.deb" "$B/toolkit"
done
cuobjdump --version
