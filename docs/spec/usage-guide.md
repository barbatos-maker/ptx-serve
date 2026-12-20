# ptx-serve 사용·운영 가이드

`ptx-cli plan`으로 체크포인트와 메모리 예산을 확인한 뒤 **같은 옵션으로 `ptx-serve serve`**를 실행한다. `GET /health`가 200을 반환하고 `GET /v1/models`에 의도한 ID가 보이면 채팅 요청을 보낸다. 아래 경로는 저장소 루트 기준이다. 모델 디렉터리는 운영자가 준비한 로컬 경로를 쓴다.

| 목적 | 찾아갈 곳 |
|---|---|
| 설치부터 첫 응답까지 | [1. 빌드](#build) → [2. 용량 확인](#plan) → [4. 실행 레시피](#recipes) → [5. API](#api) |
| 설정 검토 | [3. 전체 옵션과 설정 파일](#config) |
| 점검·절전·복구 | [6. Sleep/Wake](#sleep) · [7. 문제 해결](#faq) |
| 구현 수정 | [아키텍처와 확장 가이드](architecture-and-extension-guide.md) |

<a id="build"></a>
## 1. 사전 요구 사항과 빌드

기준 장비는 Linux, RTX 5060 Ti 16GB 두 장(각 16,311 MiB), Blackwell `sm_120a`, PCIe Gen5 ×8 양방향 P2P, cgroup RAM 32 GiB다. CUDA Toolkit 13.3과 호환 드라이버, `nvcc`, CUDA Driver/Runtime, cuBLASLt, C++17 호스트 컴파일러, `ar`, Rust 2024 edition을 지원하는 최신 stable Rust/Cargo, `sha256sum`을 준비한다. Qwen4는 로컬 NVMe를 권장한다. 별도 CPU 라이브러리는 Zen 4와 AVX-512 VNNI/BF16 등을 대상으로 한다. 다른 GPU 세대·토폴로지·메모리 크기에서 호환성과 처리량은 검증하지 않았다.

빌드와 실기 검증은 전용 장비의 여유 있는 작업 볼륨에서 한다. `crates/ptx-ffi/build.rs`는 `CUDA_HOME`(기본 `/usr/local/cuda`) 아래 `bin/nvcc`와 `lib64`를 사용한다. 워크스페이스 빌드에는 CUDA가 필요하다. 완성된 바이너리의 `plan`과 `inspect`는 CUDA 컨텍스트를 초기화하지 않는다.

```bash
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi topo -m
rustc --version
cargo --version
# 선택 사항. 빌드 시점의 커밋을 상태 API에 표시한다.
export PTX_SERVE_GIT_REVISION="$(git rev-parse HEAD)"
cargo build --workspace --release
export PATH="$PWD/target/release:$PATH"
ptx-serve --help
ptx-serve serve --help
```

`CARGO_TARGET_DIR`을 지정했다면 그 디렉터리의 `release`를 PATH에 넣는다. `topo -m`은 연결 구조 확인용이다. 실제 두 GPU 사이의 peer access는 양방향으로 가능해야 한다. `/usr/bin/nvidia-smi`에서 인덱스 0과 1만 보이고 `/sys/fs/cgroup/memory.current`를 읽을 수 있어야 절전 검사가 동작한다.

### 저장소 전용 단축 명령

`justfile`은 특정 실행 환경에 맞춰져 있다. `just`로 목록을 보고 환경을 먼저 확인한다. 외부에서 실행하면 `sync`가 원격 작업 공간을 동기화하고 `_cargo`가 그곳에서 실행된다. `_cargo`는 `CUDA_VISIBLE_DEVICES=""`도 지정한다. 독립 설치 및 실제 GPU 노출이 필요한 검증은 위 직접 빌드와 아래 바이너리 명령을 사용한다.

| 명령 | 수행 내용 |
|---|---|
| `just setup`, `just build --release` | Cargo 의존성 fetch, 워크스페이스 release 빌드 |
| `just fmt`, `just clippy`, `just lint` | 포맷 검사, 모든 타깃 경고를 오류 처리, 두 검사 묶음 |
| `just test`, `just checkpoints` | 워크스페이스 테스트, 고정 체크포인트용 `ptx-weights`의 `ct211` 테스트 |
| `just run plan --model-path "$MODEL"`, `just inspect "$MODEL"` | 기본 바이너리 `ptx-cli`에 인자 전달. 경로는 실행 환경에서 보여야 한다. |
| `just inspect-models`, `just check` | 고정된 두 모델 검사, 또는 lint·test·inspect-models 묶음 |

### 모델 없이 HTTP 배선 확인

```bash
ptx-serve serve --engine mock --served-model-name demo --bind 127.0.0.1:8000
```

다른 터미널에서 아래 요청을 보낸다. `MockBackend`는 마지막 메시지를 공백 단위로 되돌린다. GPU 생성, 모델별 문법이나 절전 성공을 검증하지 않는다. 실제 모델을 띄우기 전에 같은 포트의 예제 프로세스를 종료한다.

```bash
curl -sS --json '{"model":"demo","messages":[{"role":"user","content":"연결 확인"}]}' \
  http://127.0.0.1:8000/v1/chat/completions
```

<a id="plan"></a>
## 2. `ptx-cli plan`으로 용량 확인

`crates/ptx-cli/src/main.rs`와 `crates/ptx-cli/src/bin/ptx-serve.rs` 모두 `ptx_cli::run()`을 호출한다. 두 이름 모두 아래 네 하위 명령을 받는다. 최상위 `-h/--help`, `-V/--version`과 각 하위 명령의 `-h/--help`를 사용할 수 있다.

| 형식 | 동작 |
|---|---|
| `ptx-cli inspect MODEL_PATH` | 필수 위치 인자 `PathBuf`. 파일·인덱스·디렉터리에서 검증한 `format`, `tensor_count`, `tensor_bytes`, `dtypes`, `metadata`, `shard_count`, `shards`를 출력한다. |
| `ptx-cli plan [OPTIONS]` | `model_path` 필수. 헤더와 구성으로 예산 JSON을 출력한다. 조사 전용 패밀리도 가능하다. |
| `ptx-serve serve [OPTIONS]` | 소켓 바인딩 후 초기 모델 로드가 끝나면 HTTP를 서비스한다. `serve`를 생략할 수 없다. |
| `ptx-cli status [--addr IP:PORT]` | `SocketAddr`, 기본 `127.0.0.1:8000`, 별칭 `--bind`. `GET /v1/engine/state`를 조회한다. 제한은 6초와 4 MiB이며 HTTP 200과 JSON을 요구한다. |

아래 두 예시 경로를 준비한 Muse 1.5 타깃과 assistant의 실제 디렉터리로 교체한다. 이후 명령은 Bash 기준이다.

```bash
MODEL=/path/to/Muse-Glimmer-1.5-30B-NVFP4
DRAFT=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant
ptx-cli inspect "$MODEL"
ptx-cli plan --engine auto --model-path "$MODEL" --draft-path "$DRAFT" \
  --tp-size 2 --max-model-len 1048576 --max-num-seqs 1 \
  --kv-cache-dtype nvfp4 --swa-k-cache-dtype bf16 --swa-v-cache-dtype bf16 \
  --spec-method dflash2 --num-speculative-tokens 15
```

### 출력 판정 순서

1. **실물 확인** — `family`, `architecture`, `format`, `quantization`, `dominant_precision`, `features`, `tensor_bytes`, `config`를 본다. `config.json`만 있어도 일부 모델은 판별된다. `tensor_bytes=0`이면 유효 용량은 0이다. 실행하려면 가중치·인덱스·토크나이저도 필요하다.
2. **고정 비용** — `weights.checkpoint_bytes`는 원본 전체, `ple_host_bytes`와 `cpu_offload_bytes`는 호스트 몫, `per_gpu_bytes`는 GPU 한 장의 가중치다. `weights.native_inkling_arena` 또는 `weights.native_muse_arena`가 참이면 실제 TP 배치 상수를 반영한다. 다른 경우에는 주로 GPU 가중치를 TP로 나눈 추정치다.
3. **GPU 예산** — `vram.budget_per_gpu_bytes = floor(16 × 2^30 × gpu_memory_utilization)`. 여기서 가중치, hot expert 몫, 계산된 draft KV와 SWA를 빼면 `available_for_global_kv_per_gpu_bytes`다. `shortfall_per_gpu_bytes > 0`이면 먼저 길이·배치를 낮춘다. 네이티브 Muse 외에는 `configured_per_gpu_bytes`에 전역 KV가 빠지므로 부족분 0만으로 통과시키지 않는다.
4. **실제 길이** — `kv.bytes_per_token`과 `k_bytes_per_block`, `v_bytes_per_block`은 전체 논리 Global KV 기준이다. GPU별 계산은 `kv.per_gpu`, 별도 비용은 `sliding_bytes_per_gpu`, `draft_bytes_per_gpu`를 본다. `max_blocks × block_tokens = max_context_slots`는 총 슬롯이다. `max_single_context`가 목표 길이에 이르고 `full_length_sequences`가 필요한 시퀀스 수를 충족하는지 본다. `host_l2_max_blocks`는 별도 호스트 캐시 추정치다.
5. **Muse 실례** — 네이티브 Muse는 `kv.configured_per_gpu`에 `tokens_per_sequence`, `k_bytes`, `v_bytes`, `bytes`를 추가한다. 위 1M 예에서는 `config.num_speculative_tokens=15`, `kv.per_gpu.k_bytes_per_token=936`, `kv.max_single_context=1048576`을 확인한다. K와 V 합계로 Global은 `13 × 72 × 2 × 1048576 = 1,962,934,272 B`, SWA는 `39 × 512 × (2048 + 256) = 46,006,272 B`다. [실기 보고서 4절](../2026-12-20-ptx-serve-report.md)에서 런타임까지 할당한 총량은 GPU당 11,261 MiB였다. 이 값은 1M 토큰을 모두 생성한 시간 측정치와 구별한다.
6. **절전** — `sleep.ram_bytes`, `max_ram_bytes`, `ram_feasible`, `max_vram_mib_per_gpu`를 확인한다. KV와 Host L2를 버리고 가중치를 보수적으로 잡은 계산이다. `assumptions`에 명시된 작업 공간, 일부 draft, 순환 상태, 프로세스 비용은 빠진다. 실제 부팅과 절전에서 다시 측정한다.

[`crates/ptx-cli/src/plan.rs`](../../crates/ptx-cli/src/plan.rs)의 `capacity`와 [`crates/ptx-cli/src/lib.rs`](../../crates/ptx-cli/src/lib.rs)의 `Serve::serve`를 함께 읽어야 한다. Inkling은 계산한 블록 수로 요청치를 잘라내고 0이면 거부한다. Muse는 전체 길이 시퀀스가 모자라면 기동을 거부한다. Qwen4는 기동 시 이 용량 검사를 호출하지 않는다. `--gpu-memory-utilization`은 CUDA 할당을 강제 제한하지 않는다.

<a id="config"></a>
## 3. 전체 CLI 옵션과 TOML/JSON

[`crates/ptx-cli/src/config.rs`](../../crates/ptx-cli/src/config.rs)의 `Serve`, `EngineConfig`, `ResolvedConfig`가 `plan`과 `serve`에 공통이다. 파일은 **최상위 단일 객체**이며 확장자는 소문자 `.toml` 또는 `.json`이다. 알 수 없는 키는 오류다. `plan`이 출력한 `config.kv` 중첩 구조를 입력 파일로 그대로 복사할 수 없다.

- 우선순위는 **명시한 CLI 값 > 파일 값 > 감지 결과와 기본값**이다. 명시한 `false`, `0`, `auto`도 덮어쓴다. 경로는 자동 환경변수 치환 없이 전달되므로 파일에는 실제 경로를 쓴다.
- K/V 각각에 대해 CLI 개별값 → CLI 공통값 → 파일 개별값 → 파일 공통값 → 기본값 순이다. SWA 개별값은 따로 유지한다. 예를 들어 파일에 `v_cache_dtype="int4"`가 있어도 CLI `--kv-cache-dtype bf16`이면 양쪽 BF16이다.
- CLI에서 토큰 수 없이 `spec_method`를 지정하면 `off`로 전환하거나 파일에서 0을 물려받거나 기존 명시 방식이 달라지는 경우 이전 개수를 지운다. 나머지는 기존 개수를 유지한다. 방식과 개수를 함께 명시하면 결과가 분명하다.
- 불리언 CLI는 옵션만 쓰면 참이다. 값을 붙일 때는 `--enable-cudagraph=false`처럼 등호를 쓴다. 파일에서는 따옴표 없는 `true`, `false`다.

### CLI에만 있는 옵션

| CLI | 타입·기본값 | 의미 |
|---|---|---|
| `--config` | PathBuf, 없음 | 읽을 파일 하나 |
| `--bind`, 별칭 `--addr` | SocketAddr, 없음 | host와 port를 함께 지정한다. 같은 명령의 `--host` 또는 `--port`와 충돌한다. |
| `--no-enable-prefix-caching` | 스위치, 미지정 | CLI에서 `enable_prefix_caching=false`로 설정한다. 양의 옵션과 동시 사용 금지 |
| `--no-enable-cudagraph` | 스위치, 미지정 | `enable_cudagraph=false`로 설정한다. 양의 옵션과 동시 사용 금지 |

### 모델과 자원

| CLI | 파일 키 | 타입·기본값 | 의미·제약 |
|---|---|---|---|
| `--engine` | `engine` | EngineKind, `auto` | `auto`, `mock`, `inkling2`, `qwen4`, `muse_glimmer`(별칭 `muse-glimmer`), `nemochonk`(별칭 `nemo-chonk`). 명시한 네이티브 패밀리와 감지 결과가 다르면 오류 |
| `--model-path` | `model_path` | PathBuf, 없음 | 네이티브 타깃 디렉터리 권장. 경로와 이름이 모두 없는 auto는 mock의 `Idle`로 시작 |
| `--draft-path` | `draft_path` | PathBuf, 모델별 | Inkling·Qwen4는 각 `ptx_ffi` 모듈의 `loader::DRAFT`, Muse는 없음. 이식 시 경로를 명시한다. |
| `--served-model-name` | `served_model_name` | String, 모델별 | API의 정확한 `model` ID. 기본값은 `Inkling-2-Mini`, `Qwen4-35B-A3B`, `Muse-Glimmer-NVFP4`, `Muse-Glimmer-1.5-30B-NVFP4`. 경로만 지정한 mock은 `mock` |
| `--host` | `host` | IpAddr, `127.0.0.1` | 리슨 IP. DNS 이름 대신 IP를 쓴다. |
| `--port` | `port` | u16, `8000` | 0이면 OS가 선택한다. 표준 오류의 listening 주소 확인 |
| `--tp-size` | `tp_size` | usize, `2` | 계획 1 또는 2, 네이티브 실행은 2 |
| `--gpu-memory-utilization` | `gpu_memory_utilization` | f64, `0.90` | GPU당 계획 비율 `0 < x ≤ 1` |
| `--max-model-len` | `max_model_len` | u32, 아래 길이 규칙 | 렌더링한 입력과 생성량 합산. 최소 1, 일반 최대 500000, Muse 1.0 최대 131072, Muse QAT 최대 1048576 |
| `--max-num-seqs` | `max_num_seqs` | u32, `1` | 양수, 네이티브 최대 8. 시퀀스 용량과 그래프 준비에 사용 |
| `--max-num-batched-tokens` | `max_num_batched_tokens` | u32, 결정된 `max_model_len` | 양수. 현재 HTTP 어댑터는 렌더링된 프롬프트가 상한을 넘으면 거부한다. |
| `--weight-dtype` | `weight_dtype` | WeightDtype, `auto` | 저장 정밀도에서 결정한다. 원본 자동 재양자화 기능은 없다. 네이티브 설정은 auto/nvfp4 계열 |
| `--cpu-offload-layers` | `cpu_offload_layers` | usize, `0` | 앞에서부터 물리 층 수만큼 호스트로 계산한다. 총 물리 층 수 이하, 네이티브는 0 |
| `--hot-expert-cache-mb` | `hot_expert_cache_mb` | u32, `0` | 계획용 MiB를 TP로 나눠 예약한다. 네이티브는 0 |
| `--ple-mmap-drop` | `ple_mmap_drop` | bool, `features.ple` 또는 false | 절전 시 PLE 회수 가정. Qwen4는 true 필수, Muse는 false 필수 |
| `--enable-cudagraph` | `enable_cudagraph` | bool, `true` | 네이티브 캡처·워밍 설정. 장애 분리 시 끈다. |
| `--enable-sleep-mode` | `enable_sleep_mode` | bool, `true` | false이면 절전 요청을 400으로 거부한다. |
| `--max-sleep-ram-gb` | `max_sleep_ram_gb` | u32, `28` | cgroup 전체 RAM 상한 1~28 GiB. GPU당 상한은 독립적으로 고정된다. |

`WeightDtype` 값은 `auto`, `bf16`, `fp16`, `fp8`, `mxfp8`, `nvfp4`, `mxfp4`, `int8`, `int4`다. 혼합 파일의 모듈별 포맷은 `module_precisions`를 확인한다. NemoChonk와 일반 Dense/MoE는 조사·계획용이며 현 버전에서 네이티브 생성할 수 없다. `--engine mock`은 지정한 모델을 실제로 열지 않는다. 이름만 주어도 echo 모델이 준비된다.

**기본 길이**는 Qwen4가 `floor(131072 / max_num_seqs)`, Muse가 같은 식에서 분자 131072 또는 1048576이다. 큰 분자는 **QAT이면서 Global K와 V 모두 NVFP4를 지정**할 때 쓴다. 나머지는 감지된 `max_position_embeddings`와 500000 중 작은 값이며 정보가 없으면 500000이다. 명시한 길이는 시퀀스 수로 다시 나누지 않는다.

### KV와 speculative decoding

| CLI | 파일 키 | 타입·기본값 | 의미·제약 |
|---|---|---|---|
| `--kv-block-size` | `kv_block_size` | usize, `16` | 블록당 토큰. 2의 거듭제곱, Inkling은 16 고정, Qwen4·Muse는 128 이하 |
| `--kv-blocks` | `kv_blocks` | u32, 없음 | 총 블록 상한. 1~31250, Muse QAT는 1~65536. 미지정 시 엔진별 길이에서 계산 |
| `--kv-cache-dtype` | `kv_cache_dtype` | KvDtype, Inkling·Qwen4 `fp8_e4m3`, 그 외 `bf16` | K와 V 공통값 |
| `--k-cache-dtype` | `k_cache_dtype` | KvDtype, 공통값 | Key 저장 형식 |
| `--v-cache-dtype` | `v_cache_dtype` | KvDtype, 공통값 | Value 저장 형식 |
| `--swa-k-cache-dtype` | `swa_k_cache_dtype` | KvDtype, K 상속 또는 BF16 | Muse 전용 SWA Key. Global NVFP4면 기본 BF16 |
| `--swa-v-cache-dtype` | `swa_v_cache_dtype` | KvDtype, V 상속 또는 BF16 | Muse 전용 SWA Value. Global NVFP4면 기본 BF16 |
| `--k-cache-group-size` | `k_cache_group_size` | usize, 보통 `64` | head_dim을 나누는 64 이하 최대 2의 거듭제곱이 기본 |
| `--v-cache-group-size` | `v_cache_group_size` | usize, 보통 `64` | 기본은 K와 같은 계산(단, Muse 기본값은 최대 32; 명시 시 `head_dim=128`까지 허용) |
| `--host-l2-kv-gb`, `--host-l2-gb` | `host_l2_kv_gb`, `host_l2_gb` | u32, `12` | Host L2 예산 GiB. 0이면 공간 없음. 네이티브에서는 Inkling에 적용 |
| `--enable-prefix-caching` | `enable_prefix_caching` | bool, Qwen4·Muse false, 그 외 true | false면 L2 예산을 0으로 쓴다. Qwen4·Muse에서 true 거부 |
| `--spec-method`, `--spec-mode` | `spec_method`, `spec_mode` | SpecMode, 모델별 | `off`, `dflash2`, `mtp`. Inkling·Qwen4와 draft 경로가 있는 Muse QAT는 기본 dflash2. 나머지는 off. MTP는 헤드 검사 후 계획하는 값으로 현재 네이티브 실행 경로 없음 |
| `--num-speculative-tokens` | `num_speculative_tokens` | u32, 모델별 | off일 때만 0. DFlash2는 Inkling 기본 8(1~8), Qwen4 7 고정, Muse QAT 15 고정. mtp 기본 1 |
| `--draft-kv-cache-dtype` | `draft_kv_cache_dtype` | KvDtype, `bf16` | 네이티브 DFlash2는 BF16 |
| `--draft-quantization` | `draft_quantization` | WeightDtype, `auto` | 명시 시 Inkling `bf16`, Qwen4 `fp8`, Muse 1.5 `nvfp4` |

`KvDtype` 값은 `bf16`, `fp16`, `fp8_e4m3`(별칭 `fp8`), `fp8_e5m2`, `int8`, `int4`, `nvfp4`다. 각 그룹은 head_dim을 나누는 2의 거듭제곱이며 INT4는 최소 2, NVFP4는 반드시 16이다. Qwen4는 계획상 head_dim이 256이지만 네이티브 캐시는 128씩 두 조각으로 다룬다. 실행 시 그룹을 128 이하로 지정한다. NVFP4를 선택하면 해당 그룹 기본값만 자동으로 16이 된다. 이전 파일에 명시한 64가 남으면 직접 16으로 덮어쓴다. 블록 토큰 수와 그룹 채널 수는 별개다.

`--kv-blocks`를 주면 Qwen4는 총 슬롯을 시퀀스 수로 나눈 값으로 길이를 제한한다. Muse는 그 몫을 다시 128 단위로 내림한 뒤 요청 길이와 비교한다. 예산을 한 slab도 못 채우면 오류다. Inkling은 기본적으로 `ceil(max_model_len / 16)` 블록을 모든 시퀀스가 공유한다.

### 주석을 붙인 전체 `serve.toml` 예시

아래는 Muse 1.5용이다. 두 경로는 예시 문자열이므로 실제 체크포인트 디렉터리로 교체한다. CLI 전용 스위치를 제외한 `EngineConfig`의 모든 필드를 한 번씩 넣었다. 실제 파일에서는 기본값을 따를 필드를 생략해도 된다.

```toml
engine = "auto"                         # 헤더에서 패밀리 판별
model_path = "/path/to/Muse-Glimmer-1.5-30B-NVFP4"
draft_path = "/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant"
served_model_name = "chat"              # 클라이언트에 노출할 ID
host = "127.0.0.1"
port = 8000
tp_size = 2
gpu_memory_utilization = 0.90          # GPU당 계획 예산
max_model_len = 1048576                # 입력 + 출력
max_num_seqs = 1
max_num_batched_tokens = 1048576       # 렌더링 후 입력 상한
weight_dtype = "auto"                  # 혼합 정밀도 유지
kv_block_size = 16                     # 토큰/페이지
kv_blocks = 65536                      # 총 1,048,576 슬롯
kv_cache_dtype = "nvfp4"               # 공통 기본값
k_cache_dtype = "nvfp4"                # Global K
v_cache_dtype = "nvfp4"                # Global V
swa_k_cache_dtype = "bf16"             # SWA K
swa_v_cache_dtype = "bf16"             # SWA V
k_cache_group_size = 16                # 채널/그룹
v_cache_group_size = 16
host_l2_kv_gb = 0                      # Muse에서는 미사용
enable_prefix_caching = false
cpu_offload_layers = 0
hot_expert_cache_mb = 0
ple_mmap_drop = false                  # Qwen4로 바꿀 때는 true
enable_cudagraph = true
spec_method = "dflash2"
num_speculative_tokens = 15            # 한 블록에 anchor 1 + 제안 15
draft_kv_cache_dtype = "bf16"
draft_quantization = "nvfp4"
enable_sleep_mode = true
max_sleep_ram_gb = 28                  # cgroup 전체
```

```bash
ptx-cli plan --config serve.toml
ptx-cli plan --config serve.toml --spec-method off --max-model-len 32768
ptx-serve serve --config serve.toml
```

JSON도 같은 키를 쓴다. 예를 들어 아래 내용을 `serve.json`에 저장한 후 `ptx-cli plan --config serve.json --model-path "$MODEL"`로 파일의 일부만 덮어쓸 수 있다. 이 예시는 의도적으로 draft를 끈다.

```json
{
  "engine": "auto",
  "served_model_name": "chat",
  "max_model_len": 4096,
  "enable_cudagraph": true,
  "spec_method": "off",
  "num_speculative_tokens": 0
}
```

<a id="recipes"></a>
## 4. 모델별 실행 레시피

한 번에 **한 모델**을 선택한다. Bash에서 `MODEL`과 필요한 경우 `DRAFT`를 해당 디렉터리로 설정한다. 각 예제에서 `ptx-cli plan`까지 먼저 실행한다. 2절의 조건을 충족하면 같은 셸에서 마지막 `ptx-serve serve` 명령을 실행한다. 모든 예시는 모델 ID를 `chat`으로 통일하고 기본 루프백 포트를 쓴다.

### 4.1 Muse-Glimmer-1.5-30B-NVFP4 + DFlash2-16 + 1M

타깃은 5개 shard, `model.safetensors.index.json`, `config.json`, `tokenizer.json`과 `qat_quantization_spec.json`을 갖춘 배포본이다. 양자화 정보가 별도 파일에 있으면 `hf_quant_config.json`도 유지한다. assistant는 `DFlash2DraftModel`, block 16, 5개 층, W4A16_NVFP4의 공식 짝을 쓴다. assistant 디렉터리에도 `config.json`, `model.safetensors.index.json`, `model.safetensors`가 필요하다. `validate_muse_assistant`가 config부터 검사한다.

```bash
args=(--engine auto --served-model-name chat --model-path "$MODEL" --draft-path "$DRAFT"
      --tp-size 2 --max-model-len 1048576 --max-num-seqs 1
      --k-cache-dtype nvfp4 --v-cache-dtype nvfp4
      --swa-k-cache-dtype bf16 --swa-v-cache-dtype bf16
      --spec-method dflash2 --num-speculative-tokens 15
      --draft-quantization nvfp4 --draft-kv-cache-dtype bf16
      --enable-cudagraph --enable-sleep-mode)
ptx-cli plan "${args[@]}"
# 판정 후
ptx-serve serve "${args[@]}"
```

Global 13층은 고정 global scale 1과 그룹별 E4M3FN scale을 쓰는 NVFP4, SWA 39층은 BF16이다. SWA window는 2048이다. `kernels/src/muse_glimmer.cuh`의 `DenseLimit=8192`는 별도 실행 경계다. Muse 서버는 언어 전용이며 이미지나 비디오 입력을 거부한다.

### 4.2 Qwen4-35B-A3B + DFlash2 + NVMe PLE

타깃 11개 shard와 인덱스, `tiktoken.model`, `tokenizer_config.json`을 한 디렉터리에 둔다. PLE는 그중 앞 다섯 파일의 임베딩 영역을 매핑한다. `DRAFT`는 `model.safetensors`를 포함한 대응 draft 디렉터리다. `--draft-quantization fp8`을 써도 원본의 projection은 BF16으로 검증한 다음 업로드 중 변환한다. 첫 검증은 짧은 단일 요청부터 시작한다.

```bash
args=(--engine qwen4 --served-model-name chat --model-path "$MODEL" --draft-path "$DRAFT"
      --tp-size 2 --max-model-len 32768 --max-num-seqs 1
      --kv-cache-dtype fp8_e4m3 --ple-mmap-drop --no-enable-prefix-caching
      --spec-method dflash2 --num-speculative-tokens 7
      --draft-quantization fp8 --draft-kv-cache-dtype bf16)
ptx-cli plan "${args[@]}"
ptx-serve serve "${args[@]}"
```

블록 폭 8에서 7개를 제안한다. `--spec-method off`로 바꿀 때 제안 수를 0으로 바꾸거나 생략하고 draft 경로를 제거할 수 있다. PLE가 없거나 `--ple-mmap-drop=false`이면 이 구성으로 서빙할 수 없다.

### 4.3 Inkling-2-Mini + DFlash2 + 500K + Host L2

타깃 인덱스와 `tokenizer.json`, draft의 `model.safetensors`가 필요하다. `crates/ptx-ffi/src/inkling2/loader.rs`의 `sources`는 **spec off에서도 두 체크포인트를 연다**. draft 원본은 BF16이며 일부 projection은 로드 중 FP8로 변환한다. 500K는 전체 Global 슬롯 기준이다.

```bash
args=(--engine inkling2 --served-model-name chat --model-path "$MODEL" --draft-path "$DRAFT"
      --tp-size 2 --max-model-len 500000 --max-num-seqs 1
      --kv-block-size 16 --kv-blocks 31250 --kv-cache-dtype fp8_e4m3
      --enable-prefix-caching --host-l2-kv-gb 12
      --spec-method dflash2 --num-speculative-tokens 8 --draft-quantization bf16)
ptx-cli plan "${args[@]}"
ptx-serve serve "${args[@]}"
```

`kv.max_blocks`가 31250 미만이면 실제 용량도 줄어든다. 반복되는 긴 프롬프트에서 Host L2 사용 전후의 첫 토큰 지연과 cgroup RAM을 함께 비교한다. 자동 저장은 마지막 입력 토큰을 남긴 64토큰 정렬 경계를 사용한다. 비교할 때는 `--enable-prefix-caching`을 `--no-enable-prefix-caching`으로 바꾸거나 `--host-l2-kv-gb 12`를 `--host-l2-gb 0`으로 바꾼다. Inkling의 설정값 8은 한 번에 반환할 수 있는 토큰 상한이다. 실제 검증 폭은 anchor 포함 8이다.

### 4.4 Muse-Glimmer 1.0 (RadixArk NVFP4/MXFP8/BF16)

5개 shard의 `MIXED_PRECISION` 배포본을 사용한다. draft 경로를 주지 않는다. 모듈별 정밀도는 로더가 판별한다. `--weight-dtype mxfp8`로 전체를 지정하면 네이티브 제약을 위반한다.

```bash
args=(--engine muse_glimmer --served-model-name chat --model-path "$MODEL"
      --tp-size 2 --max-model-len 131072 --max-num-seqs 1
      --weight-dtype auto --kv-cache-dtype bf16
      --no-enable-prefix-caching --spec-method off)
ptx-cli plan "${args[@]}"
ptx-serve serve "${args[@]}"
```

### 4.5 비대칭 Split K/V 실험

아래는 Muse 1.0 예시다. K는 FP8 E4M3, V는 32채널 INT4로 저장한다. head_dim 128에서 K는 128 B, V는 `4 × (16 + 3) = 76 B`다. BF16 양쪽의 512 B에서 204 B로 약 60.2% 줄어든다. 이는 KV 자체의 비율이다. 품질은 동일한 프롬프트·seed로 별도 확인한다.

```bash
args=(--model-path "$MODEL" --served-model-name chat --engine muse_glimmer
      --spec-method off --max-model-len 32768
      --k-cache-dtype fp8_e4m3 --v-cache-dtype int4 --v-cache-group-size 32)
ptx-cli plan "${args[@]}"
ptx-serve serve "${args[@]}"
```

### 4.6 워크로드별 튜닝

[장문 실측 4.3절](../2026-12-20-ptx-serve-report.md)은 코딩·한국어·수학·JSON 네 도메인, 시퀀스당 1,024토큰, `temperature=0`, prefix cache OFF, TTFT 제외 조건이다. 표는 전체 배치의 순수 decode tok/s이며 각 셀은 **OFF → DFlash2**다.

| 모델 | B=1 (OFF 평균 → ON 도메인 범위) | B=4 혼합 | B=8 혼합 |
|---|---:|---:|---:|
| Muse 1.5 | 45.75 → 102.15~187.52 | 177.47 → 254.97 | 341.37 → 319.54 |
| Qwen4, warm PLE | 130.0 → 201.7~333.8 | 400.9 → 465.3 | 663.3 → 664.1 |

- **대화형 B=1~4**에서는 DFlash2를 먼저 시험한다. **B=8 이상을 목표로 하는 일괄 작업**은 OFF부터 비교한다. 실측 상한은 8이며 8 초과는 작업을 나눈다. B=8의 Qwen4는 거의 동률이고 Muse는 OFF가 앞섰다.
- `--max-num-seqs 8`은 HTTP 요청 8개를 자동 병합하지 않는다. 워커는 각 요청을 순서대로 처리한다. 표의 B는 네이티브 배치다. 운영에서는 대기 시간·TTFT·전체 처리량을 따로 잰다.
- 재현성 점검에는 `temperature=0`을 명시한다. 다양성이 필요하면 `temperature=0.6~0.7` 범위와 `top_k=64`, 고정 `seed`로 시작해 품질과 지연을 비교한다. 이 조합의 속도를 위 그리디 표로 예측할 수 없다. 특히 Inkling은 필터·logprobs·JSON 제약 요청에서 별도의 한 토큰씩 처리하는 logits 경로를 쓴다.

<a id="api"></a>
## 5. OpenAI 호환 채팅과 운영 API

라우트 기준은 [`crates/ptx-http/src/lib.rs`](../../crates/ptx-http/src/lib.rs)의 `ControlPlane::router`다. 아래 예제에는 `--json`을 지원하는 curl을 쓴다. 다른 터미널에서 `BASE`를 한 번 설정한다. 요청의 `model`은 현재 로드된 ID와 대소문자까지 같아야 한다.

```bash
BASE=http://127.0.0.1:8000
curl -sS -i "$BASE/health"
curl -sS "$BASE/v1/models"
curl -sS "$BASE/v1/engine/state"
curl -sS "$BASE/metrics"
ptx-cli status --addr 127.0.0.1:8000
```

| 메서드와 경로 | 해석 |
|---|---|
| `GET /health` | `ready`, `phase`, `epoch`, `last_error`. Ready만 200, 나머지는 503 |
| `GET /v1/models` | `data` 배열에 현재 모델 0~1개. 절전 중에도 ID는 남으므로 준비 여부는 health에서 확인 |
| `GET /v1/engine/state` | `phase`, `epoch`, `transition_reason`, `last_error`, `loaded_model`, `active_requests`와 아래 실측 필드 |
| `GET /metrics` | Prometheus 텍스트. 실시간 GPU 명령 없이 상태와 누적 카운터만 읽는다. |
| `POST /v1/chat/completions` | `messages` 기반의 단일 선택지 채팅, JSON 또는 SSE |
| `POST /v1/engine/load` | 선택된 백엔드에 모델 정보를 전달한다. Ready에서는 기존 요청을 비운 뒤 교체한다. |
| `POST /sleep?level=1`, `GET /is_sleeping`, `POST /wake_up` | [6절](#sleep)의 절전 전이와 확인 |

**`POST /v1/completions`는 미등록 경로다.** 아래 첫 호출은 404 확인용이다. 텍스트 프롬프트는 두 번째처럼 `user` 메시지로 바꿔 보낸다. 이때 패밀리별 채팅 템플릿이 적용된다.

```bash
curl -sS -i "$BASE/v1/completions" --json '{"model":"chat","prompt":"안녕"}'
curl -sS "$BASE/v1/chat/completions" --json '{
  "model":"chat","messages":[{"role":"user","content":"안녕"}],
  "temperature":0,"max_tokens":256
}'
```

### 스트리밍과 추론 필드

```bash
curl -sS -N "$BASE/v1/chat/completions" --json '{
  "model":"chat","stream":true,"max_completion_tokens":512,
  "messages":[{"role":"user","content":"KV 캐시를 두 문장으로 설명해 줘."}],
  "reasoning_effort":"low","include_reasoning":true,
  "temperature":0.65,"top_k":64,"top_p":0.95,"seed":7,
  "logprobs":true,"top_logprobs":3,"stop":["<END>"]
}'
```

- SSE는 `data:` 단위로 읽는다. 첫 `choices[0].delta.role`은 `assistant`다. 이후 `delta.reasoning_content`, `delta.content`, `delta.tool_calls`를 각각 누적한다. `choices[0].logprobs.content`는 공개 답변에서 완전히 방출한 토큰에만 붙는다. 추론·툴 전용 구간에는 점수가 없을 수 있다.
- 최종 `finish_reason`은 `stop`, `length`, `tool_calls` 중 하나다. 명시적 stop 문자열은 결과에서 제거된다. 헤더 이후 실패는 SSE의 `error` 이벤트 데이터로 전달될 수 있으므로 `[DONE]`만으로 성공을 판단하지 않는다.
- `stream=false`가 기본이다. `choices[0].message`에서 완성된 메시지를 읽고 네이티브 응답의 `usage.prompt_tokens`, `completion_tokens`, `total_tokens`를 확인한다. SSE에는 별도의 usage 청크가 없다. 생성 토큰 수에는 프레이밍과 종료 토큰도 포함될 수 있다.
- `include_reasoning=false`는 추론 텍스트 공개를 감춘다. 모델의 추론 강도는 별도로 지정한다. 길이 제한을 너무 작게 잡으면 추론 중에 끝나 `content`가 비어 있을 수 있다.

| 패밀리 | 요청 설정 |
|---|---|
| Inkling | `reasoning_effort`에 `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` 또는 0~0.99. 생략 시 0.9 |
| Qwen4 | 최상위 `reasoning_effort`에 `none`, `off`, `low`, `high`, `xhigh`. 기본 high. 공통 워커가 `chat_template_kwargs`를 Qwen4 렌더러로 넘기지 않으므로 최상위 필드를 쓴다. |
| Muse 1.0 | `reasoning_strength` 또는 `reasoning_effort`, 기본 high. `chat_template_kwargs.current_date`로 날짜를 고정할 수 있다. |
| Muse 1.5 | `reasoning_effort`의 low/medium/high/xhigh가 각각 8/32/256/512로 렌더링된다. 기본 512. 날짜를 고정하면 프롬프트 비교가 쉽다. |

### 샘플링 레퍼런스

[`crates/ptx-http/src/backend.rs`](../../crates/ptx-http/src/backend.rs)의 `ChatRequest`, `sampling.rs`의 `validate_sampling`과 각 모델 어댑터의 기본값을 기준으로 한다.

| JSON 필드 | 허용값과 효과 |
|---|---|
| `messages`, `model` | 비어 있지 않은 배열과 모델 ID. 메시지마다 공백이 아닌 `role` 필수 |
| `max_tokens` 또는 `max_completion_tokens` | 양의 정수. 둘 중 하나만 사용. 네이티브에서 생략하면 렌더링 후 남은 문맥 전부 |
| `temperature`, `seed` | 0~2, 0은 greedy. `seed`는 u64, 기본 0. 같은 빌드·템플릿·입력·분포로 비교한다. |
| `top_k`, `top_p`, `min_p` | 양의 정수 또는 -1(제한 해제), `0 < top_p ≤ 1`, `0 ≤ min_p ≤ 1`. 공통 기본 -1, 1, 0 |
| `repetition_penalty` | 유한 양수, 기본 1. 입력과 출력의 이미 본 토큰에 적용 |
| `presence_penalty`, `frequency_penalty` | 각각 -2~2, 기본 0. 생성한 토큰의 출현 여부와 횟수에 적용 |
| `logit_bias`, `ignore_eos` | 어휘 내 토큰 ID를 문자열 키로 하는 객체, 값 -100~100. `ignore_eos` 기본 false, true이면 해당 종료 ID를 마스킹 |
| `stop` | 비어 있지 않은 문자열 하나 또는 1~16개 배열. 토큰 경계를 넘어 보이는 답변에서 매칭 |
| `logprobs`, `top_logprobs` | 기본 비활성. 후자는 `logprobs=true`일 때만 0~20. 선택 토큰과 대안에 `token`, `bytes`, `logprob` 포함 |
| `response_format` | `text`, `json_object`, `json_schema` 타입 객체. 아래 제약 참조 |

Muse 1.5에서 온도를 생략하면 1.0이고 양수일 때 누락한 `top_k`와 `top_p`는 64와 0.95다. Muse 1.0은 온도 기본 0이다. Inkling·Qwen4의 단순 생성 경로는 온도 생략 시 greedy지만 필터·점수·문법을 지정하여 `LogitsProcessor`로 전환하면 그 기본 온도는 1이다. 정확한 재현을 위해 온도를 명시한다.

### 도구 호출

```bash
curl -sS "$BASE/v1/chat/completions" --json '{
  "model":"chat","temperature":0,"max_tokens":512,"reasoning_effort":"low",
  "messages":[{"role":"user","content":"서울 날씨를 weather 도구로 조회해 줘."}],
  "tools":[{"type":"function","function":{
    "name":"weather","description":"도시별 날씨 조회",
    "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}
  }}],"tool_choice":"auto"
}'
```

서버는 호출 정보를 생성한다. 클라이언트가 `message.tool_calls[].function.name`과 JSON **문자열**인 `arguments`를 검증하고 허용한 도구를 실행한다. 다음 요청에 기존 대화, 받은 assistant 메시지, 해당 `tool_call_id`와 결과 `content`를 가진 `role="tool"` 메시지를 차례로 넣는다. SSE에서는 동일한 `index`별로 인자 조각을 합친 후 파싱한다. `tool_choice`의 지원 방식은 렌더러마다 다르다. Inkling은 `auto`, `none`, `required`와 이름을 지정한 function 객체를 구분한다. Muse 어댑터는 `none`이면 선언을 제거한다.

### JSON Schema 출력

```bash
curl -sS "$BASE/v1/chat/completions" --json '{
  "model":"chat","temperature":0,"max_tokens":512,
  "messages":[{"role":"user","content":"x 값이 1인 JSON 객체를 반환해 줘."}],
  "response_format":{"type":"json_schema","json_schema":{
    "name":"example","strict":true,
    "schema":{"type":"object","properties":{"x":{"const":1}},
              "required":["x"],"additionalProperties":false}
  }}
}'
```

`schema`는 객체여야 한다. 선택 사항인 `name`은 영문·숫자·밑줄·하이픈 1~64자, `strict`는 bool이다. HTTP에서 스키마를 확인하고 네이티브 워커의 `llguidance`가 허용된 답변 토큰을 제한한다. `strict`를 생략해도 이 경로가 적용된다. `{"type":"json_object"}`도 가능하다. 결과의 `message.content`를 다시 JSON으로 파싱한다. `length` 종료나 사용자 stop은 JSON을 자를 수 있다. 비어 있지 않은 assistant 이어쓰기와 JSON 제약을 결합하지 않는다. 비어 있지 않은 도구 목록과 required/지명 호출을 함께 주면 `Chat::json_constraint`는 문법을 만들지 않는다.

### 모델 교체와 상태 관측

`loaded_model`에는 `id`, `family`, `path`, `quant`, `revision_sha256`이 있다. 초기 CLI 로드는 `model.safetensors.index.json`의 SHA-256을 기록한다. API는 64자리 16진수 형식만 검증하므로 요청자가 실제 매니페스트와 대조한다. `engine_git_revision`은 빌드 환경에 따라 null일 수 있다. `process_rss_mib`, `vram_mib_per_gpu`, `ct211_ram_mib`, `telemetry_error`는 상태 조회 시 갱신한다. `epoch`는 상태 전이 횟수를 추적한다.

아래는 **같은 모델을 다시 로드하는 관리자 작업**이다. `jq`가 필요하다. 기존 생성이 끝날 때까지 기다리고 기존 인스턴스를 해제하므로 유지보수 시간에만 사용한다. 교체는 시작 시 선택한 네이티브 패밀리·draft·KV·용량에 맞아야 한다. 새 옵션이나 다른 패밀리는 별도로 계획하고 새 프로세스에서 기동한다. 라우터에 인증 계층이 없고 경로 정보와 관리 기능을 제공하므로 기본 루프백을 유지하거나 접근을 통제한다.

```bash
model_info=$(curl -fsS "$BASE/v1/engine/state" | jq -ce '.loaded_model') &&
  curl -sS "$BASE/v1/engine/load" --json "$model_info"
```

| Prometheus 지표 | 의미 |
|---|---|
| `ptx_engine_ready`, `ptx_engine_sleeping` | 해당 상태면 1인 gauge |
| `ptx_engine_epoch`, `ptx_active_requests` | 현재 전이 번호와 admission을 통과해 guard를 소유한 요청 수 |
| `ptx_completed_requests_total` | `Finish` 또는 `StopSequence`를 소비한 횟수. 취소·오류는 완료로 세지 않는다. |
| `ptx_prompt_tokens_total`, `ptx_completion_tokens_total` | usage가 있는 완료 이벤트의 입력·출력 누계. 프로세스 재시작 시 초기화 |

<a id="sleep"></a>
## 6. S3 절전과 복귀

**운영 기준은 GPU 각각 1,024 MiB 이하, 전체 cgroup RAM 28 GiB(28,672 MiB) 이하**다. `--max-sleep-ram-gb`가 더 작으면 그 한도를 적용한다. `sleep`은 엔진을 비우는 API다. 호스트 S3 진입은 별도 운영 절차에 속한다.

1. 상위 라우터의 신규 요청을 중단하고 장시간 SSE를 마무리한다. 상태의 `active_requests`를 본다. 절전 요청이 수락되면 `Draining`이 새 요청을 막고 마지막 guard의 해제를 기다린다.
2. 아래 순서대로 호출한다. POST 성공 본문은 `Snapshot`이다. 실측값은 별도로 `state`에서 읽는다.

```bash
curl -sS "$BASE/v1/engine/state"
curl -sS -i -X POST "$BASE/sleep?level=1"
curl -sS "$BASE/is_sleeping"
curl -sS "$BASE/v1/engine/state"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits
cat /sys/fs/cgroup/memory.current
```

3. `phase="Sleeping"`, `is_sleeping=true`, `telemetry_error=null`, 양쪽 VRAM 및 RAM 한도를 **모두** 확인한다. `memory.current`는 바이트이며 `ct211_ram_mib`는 이를 MiB로 올림한 값이다. 프로세스 RSS만으로 판단할 수 없다. 다른 GPU 프로세스나 같은 cgroup의 파일 캐시도 합산된다. 절전 중 `/health` 503은 정상이다.
4. Inkling은 Host L2를 버리고 가중치를 호스트에 백업한다. Qwen4는 PLE에 `MADV_DONTNEED`와 파일 캐시 회수 요청을 적용하고 매핑을 닫는다. Qwen4·Muse는 복귀할 때 원본을 다시 연다. 절전 중 체크포인트와 assistant 파일을 교체하지 않는다. KV·진행 중 세션의 보존을 기대하지 않는다.
5. 복귀 후 다음을 실행한다. `Waking → Ready`, `epoch` 증가, `is_sleeping=false`, health 200과 기존 ID를 확인한 뒤 같은 고정 입력의 greedy 응답을 비교하고 트래픽을 재개한다.

```bash
curl -sS -i -X POST "$BASE/wake_up"
curl -sS "$BASE/is_sleeping"
curl -sS "$BASE/v1/engine/state"
curl -sS -i "$BASE/health"
```

절전·복귀 도중 연결이 끊겨도 승인된 작업은 계속된다. 재시도 전 상태를 조회한다. 예산 초과·측정 실패·가중치 변경으로 `Faulted`가 되면 호스트 절전을 보류하고 원인을 해결한다. `wake_up`은 Sleeping에서만 가능하다. Faulted에서는 동일한 구성의 정상 모델을 다시 로드하거나 점검 후 새로 기동한다.

<a id="faq"></a>
## 7. 문제 해결과 FAQ

| 증상 | 확인과 조치 |
|---|---|
| CLI가 옵션을 거부한다 | `ptx-serve serve --help`에서 하위 명령을 확인한다. 설정 파일에 `bind`나 `no_enable_cudagraph`를 쓰지 않는다. bool은 `=false` 형태로 지정한다. |
| `plan`은 성공했는데 기동이 실패한다 | `weights`의 실제 바이트 수, native 플래그, 명시한 TP·draft·prefix 옵션과 체크포인트 파일 수를 확인한다. `inspect`가 단일 파일을 열어도 서빙은 타깃 디렉터리의 매니페스트가 필요하다. |
| VRAM 부족 또는 요청 길이 오류 | 다른 GPU 사용량 확인 → `max_num_seqs`를 1로 낮춤 → `max_model_len`과 명시한 `kv_blocks`를 함께 축소 → 같은 인자로 재계획한다. `max_num_batched_tokens`만 낮추면 프롬프트 허용량만 줄 수 있다. 필요하면 Split KV를 검증한다. |
| Qwen4 첫 패스만 느리다 | 19.07 GiB PLE의 미캐시 n-gram에서 NVMe 페이지 폴트가 발생한다. 같은 입력을 반복해 cold/warm TTFT와 decode를 분리한다. [기록된 B=1 범위](../../README.md)는 cold OFF 91~105, DF2 104~223 tok/s, warm OFF 약 130, DF2 202~334 tok/s다. 절전 후 다시 느려질 수 있다. |
| P2P 또는 CUDA 초기화 실패 | 장치 0·1의 가시성, 드라이버, `sm_120a`, 양방향 peer access, 실행 셸의 `CUDA_VISIBLE_DEVICES`를 확인한다. TP=1로 바꾸면 현재 네이티브 검사에서 거부한다. |
| Graph 캡처 오류 | `--enable-cudagraph`를 `--no-enable-cudagraph`로 바꾸거나 옵션이 없으면 후자를 추가해 재현한다. Qwen4·Muse는 eager 경로를 비교할 수 있다. Inkling은 사전 `Engine::capture`를 건너뛰어도 `kernels/src/model.cu`의 `Rank::execute`가 해당 shape을 지연 캡처할 수 있다. |
| 400 / 404 | 샘플링 범위·모델별 reasoning 옵션·문맥 한도·스키마를 확인한다. 404이면 지원 경로와 `/v1/models`의 실제 ID를 확인한다. |
| 409 / 503, SSE가 끊긴다 | 409는 경쟁 전이·잘못된 순서·사용 중 상태를 확인한다. 503은 준비 상태·워커 큐 포화·`last_error`를 본다. SSE의 `error`와 `[DONE]`를 모두 처리하고 취소된 스트림을 닫는다. |
| 절전이 끝나지 않거나 실측값이 null이다 | 열린 SSE와 느린 소비자, `active_requests`, `telemetry_error`를 확인한다. GPU 인덱스 누락·중복·추가, `nvidia-smi` 3초 초과, cgroup 읽기 실패를 해결한다. 수치가 없으면 절전 판정을 보류한다. |
