# ptx-serve

**한국어** | [English](#ptx-serve-english)

[![Rust 2024](https://img.shields.io/badge/Rust-2024-orange.svg)](#build--quickstart)
[![CUDA sm_120a](https://img.shields.io/badge/CUDA-13.3%20%7C%20sm__120a-76B900.svg)](#key-optimizations--architecture)
[![SASS Zero-Spill](https://img.shields.io/badge/SASS%20Spills-0%20%2F%20288%20funcs-brightgreen.svg)](#key-optimizations--architecture)
[![Tests](https://img.shields.io/badge/Tests-178%2F178%20PASS-blue.svg)](#verification--honest-caveats)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-purple.svg)](LICENSE)

**Dual-RTX 5060 Ti 16GB (Blackwell `sm_120a`, PCIe Gen5 ×8 P2P, NVLink 없음)** 환경을 위해 Python · PyTorch · Ray · NCCL 런타임 없이 **Rust + CUDA C++ (`sm_120a` 인라인 PTX) + AVX-512**로 처음부터 구축한 단일 바이너리(`~19 MiB`) 베어메탈 LLM 서빙 엔진입니다.

> [!WARNING]
> **하드웨어 호환성 및 제작 안내**
> - 이 엔진은 작성자의 개인 하드웨어 구성(**2× RTX 5060 Ti 16GB `sm_120a` · PCIe Gen5 ×8 PHB P2P · 32 GiB RAM · CUDA 13.3**)에 맞춰 극한으로 최적화되었기 때문에, **다른 하드웨어 구성에서의 정상 작동이나 성능은 장담하지 않습니다.**
> - 이 프로젝트는 **AI(Gemini Neon · GPT-6.3 Astra)** 가 설계·구현·검증해 제작했습니다.

- **단일 통합 바이너리 (`--engine auto`):** 체크포인트 자동 판별, OpenAI 호환 HTTP/SSE API, 스트리밍 추론/툴콜 파서, `llguidance` 구조화 출력, TOML/JSON + CLI 희소 오버라이드(`ptx-cli plan` / `ptx-serve serve`).
- **무(無) Python/NCCL/Ray:** 단일 프로세스 2-GPU **UVA P2P AllReduce (`4.48 µs` B=1)** + **전체 디코드·DFlash2 검증 CUDA Graph 캡처**.
- **Zero-Spill Blackwell 커널:** 전체 **288개 `sm_120a` CUDA 함수 `STL = 0, LDL = 0`** (`cuobjdump -sass` 전수 검증).
- **범용 정밀도 & 비대칭 KV 압축:** **14종 가중치 포맷** + **49조합(`7×7`, NVFP4 포함) 비대칭 Split `(K, V)` 캐시 압축** + **QAT 하이브리드 Global `NVFP4` / SWA `BF16` 1M(100만) 컨텍스트 KV**.
- **S3 절전 안전 VMM Sleep/Wake:** 가상주소(VA)를 보존(Inkling은 CUDA Graph도 유지, Qwen4·Muse는 기상 시 재캡처)한 채 **`~100 ms` 만에 GPU당 `147~215 MiB`로 VRAM 대피**, 기상 시 로짓·토큰 **Bit-Exact** 복원.

---

## Benchmarks (1,024-Token Multi-Domain Pure Decode)

> **측정 조건:** 2× NVIDIA GeForce RTX 5060 Ti 16GB (GDDR7 동시 읽기 실측 `846 GB/s`, PCIe Gen5 ×8 PHB P2P `28.67 GB/s`), 32 GiB RAM, CUDA 13.3.  
> **코딩 · 한국어 기술 아티클 · 수학/알고리즘 증명 · 구조화 JSON** 4개 실전 도메인에서 **각 1,024토큰 출력**(`B=4` 4,096토큰 · `B=8` 8,192토큰), `temperature = 0.0`, 프리픽스 캐시 OFF, 양쪽 모두 프리필 대기(TTFT)를 제외한 **순수 `Decode tok/s`** 1:1 비교.

![1,024토큰 순수 디코딩 속도 비교](docs/assets/ptx-serve-01-throughput-comparison.png)

### 1. Muse-Glimmer-1.5-30B-NVFP4 + Official DFlash2-16 (`ptx-serve` vs PyTorch/vLLM 참조)

| 워크로드 (`1,024`토큰 순수 디코딩) | PyTorch/vLLM 참조 | `ptx-serve` (`sm_120a`) | 배속 | DFlash2-16 수락 길이 (수락률, `K=15`) | 실효 가속 (`DF2/OFF`) |
|---|---:|---:|---:|---|---:|
| **B=1 · Spec OFF (4도메인 평균)** | `16.12 tok/s` | **`45.75 tok/s`** (`21.86 ms/st`) | **2.84×** | — | `1.00×` |
| **B=1 · DFlash2-16 — 코딩** | `53.31 tok/s` | **`180.67 tok/s`** (`24.51 ms/st`) | **3.39×** | **`4.45 tok/step` (`23.0%`)** | **3.94×** |
| **B=1 · DFlash2-16 — 한국어** | `41.74 tok/s` | **`102.15 tok/s`** (`24.79 ms/st`) | **2.45×** | `2.53 tok/step` (`10.2%`) | **2.24×** |
| **B=1 · DFlash2-16 — 수학·증명** | `72.01 tok/s` | **`169.72 tok/s`** (`24.80 ms/st`) | **2.36×** | **`4.22 tok/step` (`21.5%`)** | **3.71×** |
| **B=1 · DFlash2-16 — 구조화 JSON** | `62.36 tok/s` | **`187.52 tok/s`** (`24.80 ms/st`) | **3.01×** | **`4.67 tok/step` (`24.5%`)** | **4.10×** |
| **B=4 · Spec OFF / DFlash2-16** | `64.61 / 137.14 tok/s` | **`177.47 / 254.97 tok/s`** | **2.75× / 1.86×** | `2.89 tok/step` (`12.6%`) | **1.44×** |
| **B=8 · Spec OFF / DFlash2-16** | `127.86 / 147.02 tok/s` | **`341.37 / 319.54 tok/s`** | **2.67× / 2.17×** | `2.86 tok/step` (`12.4%`) | `0.94×` *(OFF 우위)* |

### 2. Qwen4-35B-A3B + DFlash2 + Layer-2 Engram PLE (`ptx-serve` vs vLLM 0.35 FP8-밀집 튜닝판)

> 비교군 vLLM은 밀집층·`lm_head`·DFlash2까지 FP8로 양자화하고 `GPU_UTIL=0.955` + `CUDA Graph [1..64]`를 적용한 최강 운영 설정(부팅 `186.3s`, RAM `27.2 GiB`, 절전 불가)입니다. `ptx-serve` 역시 원본 체크포인트에서 밀집 투영·`lm_head`·`draft.fc`를 업로드 시 행별 FP8 E4M3로 변환(HC·PLE·라우터·임베딩은 BF16 유지)하되, **부팅 `14.7s` + S3 슬립(`215 MiB`)**을 유지한 채 전 항목에서 앞섰습니다.

| 워크로드 (`1,024`토큰 순수 디코딩) | vLLM 0.35 (FP8 튜닝판) | `ptx-serve` (FP8 밀집·BF16 HC/PLE) | 향상폭 | DFlash2 수락 길이 (수락률, `K=7`) | OFF↔ON 일치 |
|---|---:|---:|---:|---|---:|
| **B=1 · Spec OFF (4도메인 평균)** | `115.0 tok/s` | **`130.0 tok/s`** (`7.70 ms/st`) | **+13.0%** | — | — |
| **B=1 · DFlash2 — 코딩** | `197.3 tok/s` | **`201.7 tok/s`** | **+2.2%** | `2.60 tok/step` (`22.8%`) | `1024/1024` |
| **B=1 · DFlash2 — 한국어** | `191.0 tok/s` | **`226.4 tok/s`** | **+18.5%** | `2.92 tok/step` (`27.5%`) | `1024/1024` |
| **B=1 · DFlash2 — 수학·증명** | `323.3 tok/s` | **`333.8 tok/s`** | **+3.2%** | **`4.28 tok/step` (`46.9%`)** | `1024/1024` |
| **B=1 · DFlash2 — 구조화 JSON** | `195.4 tok/s` | **`203.2 tok/s`** | **+4.0%** | `2.63 tok/step` (`23.3%`) | `1024/1024` |
| **B=4 · Spec OFF / DFlash2** | `340.4 / 455.2 tok/s` | **`400.9 / 465.3 tok/s`** | **+17.8% / +2.2%** | `2.98 tok/step` (`28.3%`) | — |
| **B=8 · Spec OFF / DFlash2** | `581.8 / 486.5 tok/s` | **`663.3 / 664.1 tok/s`** | **+14.0% / +36.5%** | `2.98 tok/step` (`28.3%`) | — |

<details>
<summary>도메인별 DFlash2 수락률 분석 & 부팅·VMM 슬립·1M 컨텍스트 시각화 펼치기</summary>

![1,024토큰 도메인별 DFlash2 수락률 및 실효 가속](docs/assets/ptx-serve-04-dflash2-acceptance-1k.png)

![부팅 속도, VMM 슬립 VRAM, 1M 컨텍스트 메모리 스택](docs/assets/ptx-serve-02-boot-sleep-1m-kv.png)

</details>

---

## Supported Models & Capabilities

| 모델 | 아키텍처 / 특징 | 검증 결과 |
|---|---|---|
| **Muse-Glimmer-1.5-30B-NVFP4** + DFlash2-16 | 52L Dense Hybrid (39 SWA + 13 Global), `W4A16_NVFP4`, **1M 컨텍스트 QAT Global `NVFP4` KV (`11.00 GiB/GPU`)**, ATEM 템플릿 | Golden OFF `256/256` · DF2-16 `512/512` (136/136 수락 일치), Warm 부팅 `2.13s`, Sleep `173 MiB/GPU` |
| **Qwen4-35B-A3B** + DFlash2 + Layer-2 PLE | 40L Hybrid (30 GDN + 10 QSA + 4-way HC + 256-exp NVFP4 MoE), **19.07 GiB Droppable NVMe `mmap` PLE** | Golden `253/256` · 1K OFF↔ON `4096/4096`, Cold 부팅 `13.4s`, Sleep `102ms → 215 MiB/GPU` (PLE `0 B`) |
| **Inkling-2-Mini** + DFlash2 | Looped 24→48L MoE (`NVFP4/MXFP8/BF16`), SWA + RelPos + `sconv` + `attn_res`, 500K 글로벌 KV | Golden `256/256`, B=8 DFlash2 `691 E2E / 776 Decode tok/s` (+25.3% vs vLLM), Sleep `193 MiB/GPU` |
| **Muse-Glimmer 1.0** (`RadixArk/Muse-Glimmer-NVFP4`) | 52L Dense Hybrid `MIXED_PRECISION` (`NVFP4/MXFP8/BF16`) | **51.72M BF16 로짓 오차 `0`**, B=1 `39.8 tok/s` (2.65×), Sleep `48ms → 147 MiB/GPU` |

- **가중치 정밀도 (14종):** `BF16`, `FP16`, `FP8 (E4M3/E5M2)`, `MXFP8`, `NVFP4`, `MXFP4`, `INT8 (W8A8/W8A16/Q8_0)`, `INT4 (AWQ/GPTQ/Q4_0/Q4_K)`
- **KV 캐시 압축:** `--k-cache-dtype` / `--v-cache-dtype` 독립 지정(**49조합**, `7×7` NVFP4 포함) + `--swa-k-cache-dtype` / `--swa-v-cache-dtype` 레이어별 하이브리드 정책 + Host L2 KV 오프로딩.
- **CPU AVX-512 오프로드 (`cpu_kernels/`):** Zero-Spill 포화 방지 AVX-512 `VNNI`/`BF16` MXFP4 MoE 마이크로커널 (`48.35 GB/s`, 6C/12T) + Dual-GPU LRU 캐시.

---

## Key Optimizations & Architecture

![ptx-serve 6대 베어메탈 최적화 블루프린트](docs/assets/ptx-serve-03-optimization-architecture.png)

```text
ptx-serve/
├── crates/
│   ├── ptx-fsm/      # 엔진·세션·슬립(Active/Sleeping/Waking) 원자적 상태 머신
│   ├── ptx-weights/  # 체크포인트 자동 판별, 14종 포맷 레지스트리, Safetensors/GGUF 로더
│   ├── ptx-kv/       # Paged KV, 49조합(7×7) Split (K, V) 플래너, QAT 1M 하이브리드 예산 플래너
│   ├── ptx-text/     # 네이티브 Rust 토크나이저·채팅 템플릿·추론/툴 스트리밍 파서·Droppable NVMe mmap PLE
│   ├── ptx-ffi/      # CUDA C++ (sm_120a) FFI, UVA P2P, VMM Sleep, CUDA Graph, cuBLASLt 분기
│   ├── ptx-http/     # OpenAI HTTP/SSE API, 샘플링/Stop/Logprobs, /v1/engine/state, /sleep /wake_up
│   └── ptx-cli/      # 통합 CLI/서버 바이너리 (`ptx-serve serve`, `ptx-cli plan`), llguidance 구조화 출력
├── kernels/               # 288개 Blackwell sm_120a CUDA/PTX 커널 (STL=0, LDL=0)
├── cpu_kernels/           # 독립 AVX-512 MXFP4 MoE 오프로드 라이브러리
├── bench/                 # 하드웨어 실리콘 기준선 마이크로벤치마크 5종
└── docs/                  # 상세 보고서, 커뮤니티 요약, 모델별 수학·텐서 명세서
```

---

## Build & Quickstart

### 요구 사항
- **GPU:** 2× NVIDIA Blackwell (`sm_120a`, 예: RTX 5060 Ti 16GB) + PCIe P2P (`cudaDeviceCanAccessPeer = 1`)
- **소프트웨어:** Linux, CUDA Toolkit 13.3+ (`nvcc`, `cuBLASLt`), Rust 2024 toolchain (`cargo`)

### 빌드
```bash
cargo build --workspace --release
# 생성 바이너리: target/release/ptx-serve, target/release/ptx-cli
```

### 메모리/배치 사전 계획 (`ptx-cli plan`)
```bash
ptx-cli plan \
  --engine auto \
  --model-path /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-path /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --tp-size 2 --max-model-len 1048576 \
  --k-cache-dtype nvfp4 --v-cache-dtype nvfp4 \
  --swa-k-cache-dtype bf16 --swa-v-cache-dtype bf16 \
  --spec-method dflash2 --num-speculative-tokens 15
```

### 서빙 실행 (`ptx-serve serve`)
```bash
# Muse-Glimmer 1.5 + DFlash2-16 + 1M QAT Hybrid NVFP4 KV
ptx-serve serve \
  --engine auto \
  --model-path /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-path /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --host 127.0.0.1 --port 8000 \
  --tp-size 2 --max-model-len 1048576 --max-num-seqs 1 \
  --k-cache-dtype nvfp4 --v-cache-dtype nvfp4 \
  --swa-k-cache-dtype bf16 --swa-v-cache-dtype bf16 \
  --spec-method dflash2 --num-speculative-tokens 15 \
  --enable-cudagraph --enable-sleep-mode

# Qwen4-35B-A3B + DFlash2 + Droppable NVMe mmap PLE
ptx-serve serve \
  --engine auto \
  --model-path /path/to/Qwen4-35B-A3B-NVFP4 \
  --draft-path /path/to/dflash2_block_input \
  --host 127.0.0.1 --port 8000 \
  --tp-size 2 --max-model-len 32768 --max-num-seqs 8 \
  --k-cache-dtype fp8_e4m3 --v-cache-dtype fp8_e4m3 \
  --ple-mmap-drop --spec-method dflash2 \
  --enable-cudagraph --enable-sleep-mode
```

### VMM S3-Safe Sleep / Wake
```bash
curl -s -X POST "http://127.0.0.1:8000/sleep?level=1"   # ~100 ms 내 VRAM ~173~215 MiB/GPU로 대피
curl -s -X POST "http://127.0.0.1:8000/wake_up"         # ~2.1s(Warm) 내 VA·가중치 Bit-Exact 복원
```

---

## Verification & Honest Caveats

- **품질 게이트:** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings` (0 warnings), **`cuobjdump -sass` 288/288 함수 `STL=0, LDL=0`**, 통합 테스트 **`178/178 PASS`**.
- **Qwen4 PLE 콜드 vs 웜:** 19.07 GiB PLE 테이블을 RAM에 선복사하지 않고 NVMe `mmap`으로 열기 때문에, 부팅 직후 처음 만나는 미캐시 n-gram이 많은 1차 패스에서는 페이지 폴트로 일시 저하(`B=1 OFF 91~105 / DF2 104~223 tok/s`)되지만, OS 페이지 캐시에 적재된 뒤에는 위 표의 `130.0 / 202~334 tok/s`로 안정화되며 `/sleep?level=1` 시 `0 B`까지 즉시 해제됩니다.
- **배치 손익분기점:** 4개 도메인 혼합 `B=8`에서는 DFlash2 검증 연산이 GPU를 포화시켜 `Spec OFF`가 동급(Qwen4 `663.3 vs 664.1`) 또는 우위(Muse 1.5 `341.4 vs 319.5`)입니다. **대화형(`B=1~4`)은 DFlash2 ON, 대량 배치(`B=8+`)는 Spec OFF**를 권장합니다.
- **비목표 (Scope):** Blackwell `sm_120a` 듀얼 GPU P2P 환경에 극한 최적화되어 있으며 구형 아키텍처·타 벤더(ROCm/Apple) 범용 호환은 목표로 하지 않습니다.

---

## Documentation & License

- **사용·운영 가이드 (CLI·TOML/JSON·HTTP/SSE·절전 레시피):** [docs/spec/usage-guide.md](docs/spec/usage-guide.md)
- **아키텍처·유지보수·확장 플레이북 (모델/양자화/KV/Spec 패치):** [docs/spec/architecture-and-extension-guide.md](docs/spec/architecture-and-extension-guide.md)
- **상세 아키텍처·전체 4모델 검증 보고서:** [docs/2026-12-20-ptx-serve-report.md](docs/2026-12-20-ptx-serve-report.md)
- **커뮤니티 1장 요약 (Muse-Glimmer 1.5 & Qwen4):** [docs/2026-12-20-community-showcase-glimmer15-qwen4.md](docs/2026-12-20-community-showcase-glimmer15-qwen4.md)
- **하드웨어 실리콘 기준선 & 모델 수학 명세:** [docs/spec/README.md](docs/spec/README.md) · [docs/spec/hw-microbench.md](docs/spec/hw-microbench.md)
- **License:** [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`)

---

# ptx-serve (English)

[한국어](#ptx-serve) | **English**

**`ptx-serve`** is a bare-metal, single-binary (`~19 MiB`) LLM serving engine written from scratch in **Rust + CUDA C++ (`sm_120a` inline PTX) + AVX-512**, purpose-built for **Dual RTX 5060 Ti 16GB (Blackwell `sm_120a`, PCIe Gen5 ×8 PHB P2P, no NVLink)** with **zero Python, PyTorch, Ray, or NCCL runtime dependencies**.

> [!WARNING]
> **Hardware Compatibility & Authorship Notice**
> - This engine is heavily tuned for the author's specific hardware setup (**2× RTX 5060 Ti 16GB `sm_120a`, PCIe Gen5 ×8 PHB P2P, 32 GiB RAM, CUDA 13.3**); **working operation or performance on other hardware configurations is not guaranteed.**
> - This project was built by **AI (Gemini Neon & GPT-6.3 Astra)**.

### Highlights
- **Single Unified Binary (`--engine auto`):** Automatic checkpoint/quantization detection across `Muse-Glimmer-1.5-30B-NVFP4` (+ official `DFlash2-16`), `Qwen4-35B-A3B` (+ `DFlash2` + droppable 19.07 GiB NVMe `mmap` Layer-2 PLE), `Inkling-2-Mini` (+ `DFlash2`, 500K KV), and `Muse-Glimmer 1.0`.
- **Single-Process 2-GPU UVA P2P AllReduce:** `4.48 µs` B=1 latency over PCIe Gen5 ×8 PHB (`28.67 GB/s`), fully CUDA-Graph capturable with epilogue direct tile posting (`post_tile`).
- **Zero-Spill Blackwell `sm_120a` Kernels:** **288/288 CUDA device functions verified `STL = 0, LDL = 0`** via `cuobjdump -sass`; custom `M ≤ 16` decode GEMV/MMA (`1.06×–2.62×` faster than `cuBLASLt`), automatic `cuBLASLt` prefill dispatch, and lossless 5-bit delta scale packing.
- **Broad Precision & Asymmetric Split `(K, V)` Compression:** **14 weight formats** (`BF16`, `FP16`, `FP8`, `MXFP8`, `NVFP4`, `MXFP4`, `INT8`, `INT4`), **49 asymmetric `(K, V)` cache compression combinations (`7×7`, including `NVFP4`)**, plus **QAT Hybrid Global-13L `NVFP4` (`3.56×` reduction) / SWA-39L `BF16` KV** fitting a **live 1M (`1,048,576`) context in `11.00 GiB / GPU`** (`4.9 GiB` headroom per 16 GB card).
- **S3-Safe CUDA VMM Sleep/Wake:** `cuMemUnmap` evicts physical VRAM to **`147–215 MiB/GPU` in `48–102 ms`** while preserving virtual addresses (and CUDA Graphs on Inkling; Qwen4/Muse recapture graphs on wake); wakes with bit-exact logits and releases Qwen4's 19 GiB PLE to `0 B` via `MADV_DONTNEED`.

### 1,024-Token Multi-Domain Pure Decode Summary (`Decode tok/s`)

Measured across 4 long-form domains (**Coding**, **Korean Technical Writing**, **Math/Algorithm Proofs**, **Structured JSON**) at **`1,024` generated tokens per sequence** (`B=4` 4,096 tokens, `B=8` 8,192 tokens), `temperature = 0.0`, prefix caching OFF, pure `Decode tok/s` excluding TTFT:

| Model & Benchmark (`1,024` tokens, pure decode) | Baseline (`Decode tok/s`) | `ptx-serve` (`Decode tok/s`) | Gain | DFlash2 Mean Accept (Rate) |
|---|---:|---:|---:|---|
| **Muse-Glimmer 1.5** — B=1 Spec OFF (4-domain mean) | `16.12` *(PyTorch/vLLM ref)* | **`45.75`** (`21.86 ms/step`) | **2.84×** | — |
| **Muse-Glimmer 1.5** — B=1 DFlash2-16 (`code` / `json` / `math` / `korean`) | `53.3 / 62.4 / 72.0 / 41.7` | **`180.7 / 187.5 / 169.7 / 102.2`** (`24.7 ms/step`) | **2.36×–3.39×** | `4.45 / 4.67 / 4.22 / 2.53` (`23.0% / 24.5% / 21.5% / 10.2%`) |
| **Muse-Glimmer 1.5** — B=8 Spec OFF / DFlash2-16 | `127.9 / 147.0` | **`341.4 / 319.5`** | **2.67× / 2.17×** | `2.86` (`12.4%`) |
| **Qwen4-35B-A3B** — B=1 Spec OFF (4-domain mean) | `115.0` *(tuned FP8-dense vLLM 0.35)* | **`130.0`** *(on-the-fly FP8 dense + BF16 HC/PLE)* | **+13.0%** | — |
| **Qwen4-35B-A3B** — B=1 DFlash2 (`code` / `korean` / `math` / `json`) | `197.3 / 191.0 / 323.3 / 195.4` | **`201.7 / 226.4 / 333.8 / 203.2`** | **+2.2%–+18.5%** | `2.60 / 2.92 / 4.28 / 2.63` (`22.8% / 27.5% / 46.9% / 23.3%`) |
| **Qwen4-35B-A3B** — B=8 Spec OFF / DFlash2 | `581.8 / 486.5` | **`663.3 / 664.1`** | **+14.0% / +36.5%** | `2.98` (`28.3%`) |

- **Boot Time:** Qwen4 `186.3 s → 14.7 s` (**12.7×**); Muse-Glimmer 1.5 warm `72.7 s → 2.13 s` (**34×**).
- **Quality & Verification:** `178/178` tests passing, `0` clippy warnings, `288/288` kernels `STL=0 / LDL=0`, Qwen4 1K OFF↔ON `4,096/4,096 (100%)` exact parity, Muse-Glimmer 1.5 golden OFF `256/256` & DFlash2-16 `512/512` (`136/136` exact acceptance trace).
- **Honest Notes:** Qwen4's droppable 19.07 GiB NVMe `mmap` PLE incurs cold page faults on its very first uncached pass (`B=1 OFF 91–105 / DF2 104–223 tok/s`) before stabilizing at `130.0 / 202–334 tok/s` once active n-grams reside in OS page cache (equivalent RAM regime to vLLM `cpu_offload`, while still dropping to `0 B` on `/sleep?level=1`). At `B=8` heterogeneous batches, Spec OFF matches or outperforms DFlash2 due to verification compute saturation; use DFlash2 for `B=1–4` interactive workloads and Spec OFF for `B=8+` batch throughput.

### License
Licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`).
