set shell := ["bash", "-euo", "pipefail", "-c"]
set positional-arguments := true

# The VM is a source checkout only. Run Cargo inside CT211 in both cases.
on_ct := `if [[ $(hostname) != barbatos-f1 && -f /etc/profile.d/barbatos-rust-cuda.sh ]] && grep -q 'subvol-211-disk-' /proc/self/mountinfo; then echo yes; else echo no; fi`

default:
    @"{{just_executable()}}" --list --unsorted

# Sync only the engine. Other waves share this directory.
sync:
    @if [[ '{{on_ct}}' != yes ]]; then \
        rsync -rlt --mkpath --rsync-path='pct exec 211 -- rsync' -e 'ssh -T -o BatchMode=yes' Cargo.toml crates kernels justfile barbatos:/data/barbatos-serve/workspace/; \
    fi

# Quote each argument before transporting it to the CT shell.
_cargo +args: sync
    @{ \
        printf '%s\n' 'set -eo pipefail' 'source /etc/profile.d/barbatos-rust-cuda.sh' \
            'cd /data/barbatos-serve/workspace' \
            'export CARGO_TARGET_DIR=/data/barbatos-serve/target CARGO_BUILD_JOBS=4 CUDA_VISIBLE_DEVICES=""' \
            'export PATH="$CARGO_TARGET_DIR/tools/bin:$PATH" TMPDIR="$CARGO_TARGET_DIR/wave1c-tmp" XDG_CACHE_HOME="$CARGO_TARGET_DIR/wave1c-cache"' \
            'export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"' 'mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"'; \
        if revision=$(git rev-parse HEAD 2>/dev/null); then printf 'export PTX_SERVE_GIT_REVISION=%q\n' "$revision"; fi; \
        printf 'exec cargo'; printf ' %q' "$@"; printf '\n'; \
    } | if [[ '{{on_ct}}' == yes ]]; then bash -se; else ssh -T -o BatchMode=yes barbatos 'pct exec 211 -- bash -se'; fi

setup:
    @"{{just_executable()}}" _cargo fetch

build *args:
    @"{{just_executable()}}" _cargo build --workspace "$@"

test *args:
    @"{{just_executable()}}" _cargo test --workspace "$@"

fmt:
    @"{{just_executable()}}" _cargo fmt --all -- --check

clippy:
    @"{{just_executable()}}" _cargo clippy --workspace --all-targets -- -D warnings

lint: fmt clippy

# Mandatory read-only checks for all four CT211 checkpoints.
checkpoints:
    @"{{just_executable()}}" _cargo test -p ptx-weights --test ct211

run +args:
    @"{{just_executable()}}" _cargo run --quiet -p ptx-cli -- "$@"

inspect path:
    @"{{just_executable()}}" run inspect "$1"

# Run the two CLI acceptance checks.
inspect-models:
    @"{{just_executable()}}" inspect /hdd/model/Inkling-2-Mini/model-00001-of-00001.safetensors
    @"{{just_executable()}}" inspect /hdd/model/NemoChonk-Nano-95B-A7B-Preview-GGUF-unsloth/UD-Q4_K_XL

check: lint test inspect-models
