# `ptx-serve` 최종 아키텍처·최적화·검증 보고서

> **작성일:** 2026-12-20  
> **대상 저장소:** `ptx-serve` (통합 단일 바이너리: `ptx-serve` / `ptx-cli`, Release `~18 MiB`)  
> **대상 하드웨어:** 2× NVIDIA GeForce RTX 5060 Ti 16GB (`sm_120a`, Blackwell, 각 `16,311 MiB`, L2 `32 MiB`, PCIe Gen5 ×8 PHB P2P) · AMD Ryzen 9 7950X3D CCD1 (6C/12T, L3 `32 MiB`) · 32 GiB RAM · CUDA 13.3.73 / Driver 610.43.02 / Rust 2024

---

## 1. 프로젝트 개요 및 설계 원칙

`ptx-serve`는 듀얼 RTX 5060 Ti 16GB + 32 GiB RAM 환경에서 대형 하이브리드·MoE·Speculative Decoding 모델을 Python/PyTorch/Ray/NCCL 오버헤드 없이 하드웨어 이론 한계에 근접하게 구동하기 위해 **처음부터 Rust + CUDA C++ (`sm_120a` 인라인 PTX) + AVX-512**로 설계·구현한 단일 바이너리 LLM 서빙 엔진이다.

### 핵심 설계 목표 및 달성 여부

| 목표 | 구현 및 검증 결과 | 상태 |
|---|---|---|
| **단일 통합 엔진** | `--engine auto`로 체크포인트 자동 판별(`Inkling-2-Mini`, `Qwen4-35B-A3B`, `Muse-Glimmer 1.0`, `Muse-Glimmer-1.5-30B`), TOML/JSON + CLI 오버라이드(`ptx-cli plan` / `ptx-serve serve`) | **PASS** |
| **무(無) Python/NCCL/Ray** | 단일 프로세스 2-GPU **UVA P2P AllReduce** (`4.48 µs` B=1, CUDA Graph 완전 캡처 가능), Rust 기반 토크나이저·채팅 템플릿·추론/툴 파서·HTTP SSE 서버 | **PASS** |
| **Zero-Spill Blackwell 커널** | 전체 **288개 `sm_120a` CUDA 함수 `STL = 0`, `LDL = 0`** (`cuobjdump -sass` 전수 감사) | **PASS** |
| **범용 양자화 & 비대칭 KV 압축** | **14종 가중치 포맷**(`BF16/FP16/FP8/MXFP8/NVFP4/MXFP4/INT8/INT4`) 디스패치 + **49조합(`7×7`, NVFP4 포함) 비대칭 `(K, V)` 분할 압축** + **QAT 하이브리드 Global `NVFP4` / SWA `BF16` 1M 컨텍스트 KV** | **PASS** |
| **S3 안전 초고속 VMM Sleep/Wake** | `cuMemUnmap` 기반 가상주소(VA) 보존 슬립(`48~102 ms` / VRAM `147~215 MiB/GPU`), Qwen4 19.07 GiB PLE `MADV_DONTNEED` (`0 B` 상주), 기상 후 프리필 로짓·토큰 **Bit-Exact** 복원 | **PASS** |
| **전 모델 4단계 게이트 통과** | 4개 실모델(Inkling-2-Mini, Qwen4-35B-A3B, Muse-Glimmer 1.0, Muse-Glimmer 1.5 + DFlash2-16) 모두 Gate 1~4 통과, 전체 테스트 **178/178 PASS**, `clippy -D warnings` 0건 | **PASS** |

---

## 2. 시스템 아키텍처

### 2.1 Rust 워크스페이스 및 네이티브 계층 구성

```text
ptx-serve/
├── crates/
│   ├── ptx-fsm/      # 엔진·세션·슬립(Active/Sleeping/Waking) 상태 머신 및 원자적 가드
│   ├── ptx-weights/  # 체크포인트 자동 판별, 14종 가중치 포맷 레지스트리, Safetensors/GGUF 로더
│   ├── ptx-kv/       # Paged KV 블록 관리자, 49조합(7×7) Split (K, V) 플래너, QAT Hybrid Global/SWA 1M 예산 플래너, Host L2 KV
│   ├── ptx-text/     # 네이티브 Rust 토크나이저·채팅 렌더러·스트리밍 파서·Droppable NVMe mmap PLE (Inkling2 / Qwen4 / Muse 1.0 & 1.5 ATEM / NemoChonk)
│   ├── ptx-ffi/      # CUDA C++ (sm_120a) 커널 288함수, UVA P2P, CUDA VMM Sleep, CUDA Graph, cuBLASLt 하이브리드 디스패치
│   ├── ptx-http/     # OpenAI 호환 HTTP/SSE 서버, 샘플링/Stop/Logprobs/Reasoning/Tool-Call, /v1/engine/state, /sleep /wake_up
│   └── ptx-cli/      # 단일 통합 실행 파일 (`ptx-serve serve`, `ptx-cli plan|serve`), TOML/JSON + CLI 희소 병합, llguidance 구조화 출력
├── cpu_kernels/           # 독립 AVX-512 MXFP4 MoE 오프로드 라이브러리 (Zero-Spill, 포화 방지 VNNI/BF16, Dual-GPU LRU 캐시)
├── bench/                 # Wave 1B 하드웨어 실리콘 기준선 마이크로벤치마크 5종
├── scripts/               # 모델별 Golden 로짓 생성기 4종 및 격리 페어 루프 하네스 (`pair_loop.py`)
└── docs/spec/             # 사용·운영 가이드, 아키텍처·확장 플레이북, 하드웨어 기준선, 모델별 수학·텐서 명세서 8종
```

### 2.2 지원 정밀도 및 KV 캐시 압축 매트릭스

- **가중치 포맷 (14종 전체 레지스트리 + `sm_120a` GPU 디스패치):**
  - 부동소수점: `BF16`, `FP16`, `FP8 (E4M3 / E5M2)`, `MXFP8`, `NVFP4`, `MXFP4`
  - 정수형: `INT8 (W8A8, W8A16, Q8_0)`, `INT4 (AWQ, GPTQ, Q4_0, Q4_K_M / Q4_K_XL)`
  - 하이브리드 체크포인트 자동 처리: 예) `Muse-Glimmer 1.0`의 `MIXED_PRECISION` (`NVFP4` + `MXFP8` + `BF16`), `Muse-Glimmer 1.5`의 `W4A16_NVFP4` + QAT `NVFP4` Global KV.
- **비대칭 분할 `(K, V)` 캐시 압축 (49조합 + QAT Hybrid):**
  - `--k-cache-dtype` / `--v-cache-dtype`를 `{bf16, fp16, fp8_e4m3, fp8_e5m2, int8, int4, nvfp4}` 중에서 독립 지정(7×7 = 49조합) + 그룹 크기(`--k-cache-group-size`, `--v-cache-group-size`) 조절.
  - 하이브리드 모델용 별도 레이어 정책: `--swa-k-cache-dtype` / `--swa-v-cache-dtype`로 Sliding Window Attention(SWA) 레이어는 `BF16`을 유지하면서 Global Attention 레이어만 `NVFP4 (block=16, unit scale=1.0)` 등으로 선택 압축.
- **OpenAI API 및 샘플링 기능:**
  - `/v1/chat/completions`, `/v1/models`, `/v1/engine/state`, `/v1/engine/load`, `/health`, `/metrics`, `/is_sleeping`, `/sleep?level=1`, `/wake_up`
  - `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `seed`(결정적 리플레이 검증), `stop`, `logprobs`/`top_logprobs`, `reasoning_content` 분리 스트리밍, tool calling, `llguidance` 기반 JSON Schema/Grammar 제약 생성.

---

## 3. 하드웨어 실리콘 기준선 (Wave 1B 마이크로벤치마크)

엔진 구현 전 CT211 실기기에서 측정한 물리적 한계 기준선([hw-microbench.md](spec/hw-microbench.md)):

| 벤치마크 | 핵심 실측치 | 이론 한계 대비 / 검증 |
|---|---|---|
| **01 · GDDR7 스트리밍** | 듀얼 동시 읽기 **`845.97 GB/s`** / 복사 **`766.09 GB/s`** (단독 `423.36 / 383.33 GB/s`) | 896 GB/s 이론 한계의 **94.4%** / 전 원소 대조 일치 |
| **02 · UVA P2P AllReduce** | 방향별 복사 **`28.67 GB/s`**, CUDA Graph 1-shot AllReduce: B=1 **`4.48 µs`**, B=4 **`6.37 µs`**, B=8 **`8.00 µs`** | 단일 프로세스 PHB P2P, BF16 비트 일치 (`불일치 0`) |
| **03 · Blackwell `sm_120a` FP4/FP8** | `M=1..8` 디코드 21개 형상 전체에서 **`cuBLASLt` 대비 `1.06× ~ 2.62×` 고속**; `M ≥ 32` 프리필은 `cuBLASLt` 하이브리드 디스패치 | 91개 경로 전체 FP32 참조 통과, `STL=0 / LDL=0` |
| **04 · CUDA VMM Sleep/Wake** | 24 GiB 매핑 → 대피 후 GPU당 **`137 MiB`** 잔류, 2회 연속 왕복 검증 | 2개 GPU 불일치 `0` |
| **05 · AVX-512 MXFP4 (7950X3D)** | 10개 전문가 `up+down`: VNNI **`691.3 µs` (`48.35 GB/s`)**, BF16 **`692.2 µs` (`48.29 GB/s`)**, 스레드 웨이크 `p50 = 0.310 µs` | `vpdpbusd` 포화(Overflow) 방지 검증, 레지스터 스필 `0` |

---

## 4. 4개 실모델 End-to-End 검증 및 벤치마크 결과

> **공통 측정 프로토콜:** 4개 표준 프롬프트(`p0_hello`, `p1_code`, `p2_ko`, `p3_reason`), `temperature = 0.0`, 빈 KV 캐시에서 1회 워밍업 후 3회 연속 측정의 중앙값(Median). `E2E tok/s`는 프리필 포함 전체 처리량, `Decode tok/s`는 첫 토큰 이후 순수 디코드 처리량.

### 4.1 4모델 핵심 성과 총괄표

| 모델 | 아키텍처 / 정밀도 | 정확도 (Golden Parity) | B=1 Spec OFF (E2E / Dec) | B=1 DFlash2 (E2E / Dec) | B=8 최대 처리량 (E2E / Dec) | 부팅 시간 (vs 기준) | VMM Sleep VRAM |
|---|---|---|---:|---:|---:|---:|---:|
| **Inkling-2-Mini** + DFlash2 | 24→48L Looped MoE + 500K KV (`NVFP4`) | **256/256 (100%)**<br>cos `1.000000` | `98.6 / 101.8` tok/s<br>(vLLM `95.2~98.2`) | **`224.2 / 234.9`** tok/s<br>(`α=3.81`, `mean 4.81`) | **`691.0 / 775.6`** tok/s<br>(vLLM `551.4`, **+25.3%**) | Warm **`2.05 s`**<br>HDD Cold `50.5 s` (98.9% 한계) | **`193 MiB`** / GPU<br>(Split KV `155 MiB`) |
| **Qwen4-35B-A3B** + DFlash2 + PLE | 40L Hybrid HC/GDN/QSA MoE (`NVFP4`) + 19.07 GiB PLE | **253/256** (p1~3 64/64)<br>OFF↔ON **256/256** | **`126.0 / 130.3`** tok/s<br>(vLLM `103.8`, **+21.4%**) | **`245.3 ~ 466.4`** tok/s<br>(Dec `268.8 ~ 564.1`) | **`709.1 / 952.5`** tok/s<br>(vLLM `502.0`, **+41.3%**) | Cold NVMe **`13.42 s`**<br>(vLLM `189 s`, **14.1×**) | **`215 MiB`** / GPU (`102 ms`)<br>PLE **`0 B`**, cgroup `4.53 GiB` |
| **Muse-Glimmer 1.0** (RadixArk) | 52L Dense Hybrid SWA/Global (`NVFP4/MXFP8/BF16`) | **256/256 (100%)**<br>**51.72M 로짓 오차 0** | **`39.18 / 39.80`** tok/s<br>(Ref `14.81`, **2.65×**) | — (단독 모델) | **`230.7 / 295.5`** tok/s<br>(Ref `103.9`, **2.22×**) | Warm **`2.02 s`**<br>HDD Cold `61.1 s` | **`147 MiB`** / GPU (`48 ms`)<br>Wake `2.08 s` Bit-Exact |
| **Muse-Glimmer 1.5** + DFlash2-16 | 52L Dense Hybrid + 1M QAT `NVFP4` Global KV (`W4A16_NVFP4`) | OFF **256/256** · DF2 **512/512**<br>**136/136 수락 단계 일치** | **`46.04 / 47.13`** tok/s<br>(Ref `18.84`, **2.44×**) | **`130.4 / 136.7`** tok/s<br>(`p3_reason` **`317.6 / 364.9`**) | **`369.2 / 397.4`** tok/s<br>(Ref `162.4`, **2.27×**) | Warm **`2.13 s`**<br>(Ref `72.7 s`, **34×**) | **`173 MiB`** / GPU<br>Wake `2.17 s` Bit-Exact |

---

### 4.2 모델별 상세 검증 데이터

#### A. Qwen4-35B-A3B + DFlash2 + Droppable Layer-2 Engram PLE

- **특수 아키텍처 도전 과제:** Hyper-Connections(HC 4-stream), Gated DeltaNet(GDN 선형 어텐션), QSA(Full Attention), MoE 라우팅(`256` 전문가 중 `top-8` + 공유 전문가), 그리고 **19.07 GiB NVMe 상주 Layer-2 Engram PLE 임베딩 테이블**(기존 vLLM에서는 슬립/부팅 시 32 GiB cgroup RAM OOM 및 189초 콜드 스타트 유발).
- **프롬프트별·배치별 처리량 (`qwen4_e2e_report.json`):**

| 워크로드 | 모드 | `ptx-serve` E2E | `ptx-serve` Decode | 수락 길이 (`mean_acc`) | vLLM 기준 | 향상폭 |
|---|---|---:|---:|---:|---:|---:|
| `p0_hello` (B=1) | Spec OFF | `128.09 tok/s` | `130.48 tok/s` | `1.00` | `103.3~104.2 tok/s` | **+23.4%** |
| `p1_code` (B=1) | Spec OFF | `125.48 tok/s` | `130.23 tok/s` | `1.00` | `103.3~104.2 tok/s` | **+20.9%** |
| `p2_ko` (B=1) | Spec OFF | `124.94 tok/s` | `130.16 tok/s` | `1.00` | `103.3~104.2 tok/s` | **+20.4%** |
| `p3_reason` (B=1) | Spec OFF | `125.68 tok/s` | `130.19 tok/s` | `1.00` | `103.3~104.2 tok/s` | **+21.1%** |
| `p0_hello` (B=1) | DFlash2 | **`286.09 tok/s`** | `304.92 tok/s` | `3.76` | `197.1 tok/s` | **+45.1%** |
| `p1_code` (B=1) | DFlash2 | **`245.25 tok/s`** | `268.78 tok/s` | `3.32` | `167.5 tok/s` | **+46.4%** |
| `p2_ko` (B=1) | DFlash2 | **`282.75 tok/s`** | `318.49 tok/s` | `4.06` | `221.9 tok/s` | **+27.4%** |
| `p3_reason` (B=1) | DFlash2 | **`466.38 tok/s`** (`511.3` @vLLM len) | **`564.12 tok/s`** | `7.22` | `451.6 tok/s` | **+3.3% (+13.2%)** |
| **B=4 혼합 배치** | DFlash2 | **`529.13 tok/s`** | **`650.47 tok/s`** | `4.21` | — | B=1 OFF와 100% 토큰 일치 |
| **B=8 혼합 배치** | DFlash2 | **`709.11 tok/s`** | **`952.46 tok/s`** | `4.21` | `502.0 tok/s` | **+41.3%** |

- **Gate 1 정확도:** 4개 프롬프트 프리필 Top-20 MAE `1.24e-7 ~ 1.82e-6`, Cosine `1.000000`, `p1/p2/p3` 64/64 완전 일치, `p0` 61/64 일치(총 `253/256`). 엔진 내부 `Spec OFF ↔ DFlash2` 및 `B=4/B=8 ↔ B=1`은 **`256/256` 100% 일치**.
- **Gate 3 VMM Sleep + PLE Drop:** 기동 시 `13,843 MiB/GPU` → `sleep(level=1)` **`102 ms`** 만에 **`215 MiB/GPU`**로 대피, PLE 호스트 페이지 상주량 **`63.2 MB → 0 B`** (`MADV_DONTNEED`), 전체 컨테이너 cgroup RAM **`4.53 GiB`** (`≤ 28 GiB` 제약 여유 충족). `wake_up` (`13.24 s`) 직후 프리필 로짓 **Bit-Exact** 및 `256/256` 토큰 완전 일치.

---

#### B. Meta `Muse-Glimmer-1.5-30B-NVFP4` + Official `DFlash2-16` + QAT Hybrid 1M KV

- **아키텍처 특징:** 52개 레이어 중 **39개 SWA 레이어(`window=2048`, `DenseLimit=8192`) + 13개 Global Attention 레이어**, `W4A16_NVFP4` 가중치, QAT 학습된 **Global 13L `NVFP4 (block=16, unit scale=1.0)` KV 캐시**, 그리고 공식 **DFlash2 (`block_size = 16`, 15 draft tokens/step)** 어시스턴트 모델.
- **배치·모드별 처리량 (`muse15_e2e_report.json`):**

| 배치 / 모드 | `ptx-serve` E2E | `ptx-serve` Decode | PyTorch/vLLM 참조 | 배속 (`Speedup`) |
|---|---:|---:|---:|---:|
| **B=1 · Spec OFF** | **`46.04 tok/s`** | `47.13 tok/s` | `18.84 tok/s` | **2.44×** |
| **B=4 · Spec OFF** | **`161.22 tok/s`** | `182.85 tok/s` | `69.29 tok/s` | **2.33×** |
| **B=8 · Spec OFF** | **`316.36 tok/s`** | `357.87 tok/s` | `124.53 tok/s` | **2.54×** |
| **B=1 · DFlash2-16 (평균)** | **`130.37 tok/s`** | `136.74 tok/s` | `51.28 tok/s` | **2.54×** |
| └ `p0_hello` / `p1_code` / `p2_ko` | `130.7 / 130.1 / 127.0 tok/s` | `136.8 / 136.8 / 133.3 tok/s` | (`acc = 3.33 / 3.28 / 3.10`) | 100% 수락 일치 |
| └ `p3_reason` (추론) | **`317.58 tok/s`** | **`364.93 tok/s`** | (`acc = 8.53`, 15스텝/128토큰) | 초고속 수락 |
| **B=4 · DFlash2-16** | **`270.03 tok/s`** | `302.39 tok/s` | `117.74 tok/s` | **2.29×** |
| **B=8 · DFlash2-16** | **`369.22 tok/s`** | `397.36 tok/s` | `162.40 tok/s` | **2.27×** |

- **Gate 1 & Gate 2 정확도 (100% Exact Parity):**
  - Spec OFF Golden: **`256/256` (100%)**, Top-20 MAE `2.3e-7 ~ 1.04e-6`, Cosine `1.000000`.
  - DFlash2-16 Golden: 4개 프롬프트 × 128토큰 = **`512/512` (100%)**, **136/136 전체 수락 스텝 시퀀스 완전 일치** (`mean_acceptance_length = 4.5577`).
- **Live 1M (`1,048,576` 토큰) 하이브리드 KV 검증:**
  - `16,311 MiB` GPU 2장에 **1M 컨텍스트 KV + 모델 + Draft + 런타임 상태 전량 실할당** 성공: GPU당 실점유 **`11,261 MiB` (`11.00 GiB`)** — 약 **`4.93 GiB` 여유 VRAM** 확보!
  - 구성 내역(GPU당): 모델+Draft 가중치 `8.27 GiB` + Global 13L `NVFP4` KV **`1.87 GiB`** (`1,962,934,272 B`, `BF16` `6.54 GiB` 대비 **`3.5556×` 압축**) + SWA 39L `BF16` KV `43.9 MiB` (`46,006,272 B`) + 런타임/컨텍스트 `~0.82 GiB`.
  - 품질: QAT 오라클 대비 **`256/256`**, `Spec OFF ↔ DFlash2` **`256/256`**, Paged `8193`-토큰 경계 패리티 **PASS**, BF16 기준 대비 `mean_first_logit_cosine = 0.997815`, 동일 프리픽스 토큰 일치 **`248/256` (`96.875%`)**.
- **Gate 3 VMM Sleep/Wake:** `11,261 MiB` → **`173 MiB/GPU`** (전체 cgroup `22.84 GiB`), 기상 **`2.17 s`**, 모델/상태 가상주소(VA) 100% 동일, 기상 후 첫 로짓 Bit-Exact + Spec OFF `256/256` + DFlash2 `256/256`.

---

#### C. Inkling-2-Mini + DFlash2 & Muse-Glimmer 1.0 요약

- **Inkling-2-Mini + DFlash2 (`inkling2_e2e_report.json`):**
  - 500K 슬롯 글로벌 KV 구성에서 Golden **`256/256` (100%)**, Top-20 MAE `1.48e-6`, Cosine `1.000000`.
  - 처리량: B=1 OFF `98.60 / 101.82`, B=1 DF2 **`224.18 / 234.89`** (`α=3.81`), B=4 DF2 **`414.29 / 446.25`**, B=8 DF2 **`691.01 / 775.59 tok/s`** (vLLM `551.4` 대비 **+25.3%**).
  - HDD 콜드 부팅 `50.50 s` (`393.6 MB/s` = 5400RPM HDD 물리 상한의 **98.9%**), Warm 부팅 **`2.05 s`**. VMM Sleep `4.24 s` → **`193 MiB/GPU`** (Split `K=fp8, V=int4` 적용 시 KV `-22.7%`, Sleep `155 MiB/GPU`), Wake `1.80 s` Bit-Exact.
- **RadixArk/Muse-Glimmer-NVFP4 1.0 (`muse_glimmer_e2e_report.json`):**
  - Golden **`256/256`**, 전체 **`51,724,288`개 BF16 로짓 불일치 `0`개 (`max_abs = 0.0`)**.
  - 처리량: B=1 **`39.18 / 39.80 tok/s`** (GDDR7 이론 한계 `44.73 tok/s`의 **89.0%**, 참조 대비 **2.65×**), B=4 **`135.60 / 154.51 tok/s`** (**2.59×**), B=8 **`230.66 / 295.47 tok/s`** (**2.22×**).
  - Split `K=fp8_e4m3, V=int4(g=32)`: KV 메모리 **`-60.2%`** (`208 → 82.9 MiB/GPU`), VMM Sleep **`47.6 ms` → `147 MiB/GPU`**, Wake `2.08 s` Bit-Exact.

---

### 4.3 1,024토큰 장문 출력 · 4개 도메인 순수 디코딩(`Decode tok/s`) 및 DFlash2 수락률 정밀 실측

짧은 64~128토큰 벤치마크의 프리필·수락률 편향을 배제하기 위해, 4개 실전 도메인(**`code`** Python async HTTP/WebSocket 서버, **`korean`** 6장 기술 아티클, **`math`** 조합·BFPRT·동적 CHT 증명/C++20, **`json`** 멀티리전 관측 플랫폼 명세)에서 **각 1,024토큰 출력 (`B=4` 4,096토큰 · `B=8` 8,192토큰)**, `temperature = 0.0`, 프리픽스 캐시 OFF 조건으로 양쪽 엔진의 **순수 `Decode tok/s`** 와 **DFlash2 수락률**을 1:1 실측했다.

#### A. Qwen4-35B-A3B (`1,024`토큰 · `ptx-serve` 행별 FP8 밀집·BF16 HC/PLE vs vLLM 0.35 최강 FP8-밀집 튜닝판)

| 워크로드 (`1,024`토큰 순수 디코딩) | vLLM 0.35 (FP8 튜닝, `CG64`, `GPU_UTIL=0.955`) | `ptx-serve` (웜 PLE, FP8 밀집·BF16 HC/PLE) | `ptx-serve` (콜드 NVMe PLE 1차) | 향상폭 (웜 vs vLLM) | DFlash2 수락 길이 (수락률 %, `K=7`) | OFF↔ON 일치 |
|---|---:|---:|---:|---:|---|---:|
| **B=1 · Spec OFF (4도메인 평균)** | `114.99 tok/s` | **`129.95 tok/s`** | `97.96 tok/s` | **+13.0%** | — | — |
| **B=1 · DFlash2 — `code`** | `197.25 tok/s` (`2.66 / 23.7%`) | **`201.65 tok/s`** | `104.19 tok/s` | **+2.2%** | **`2.60 tok/step` (`22.8%`)** | `1024/1024` |
| **B=1 · DFlash2 — `korean`** | `191.02 tok/s` (`2.60 / 22.8%`) | **`226.43 tok/s`** | `133.10 tok/s` | **+18.5%** | **`2.92 tok/step` (`27.5%`)** | `1024/1024` |
| **B=1 · DFlash2 — `math`** | `323.34 tok/s` (`4.35 / 47.9%`) | **`333.83 tok/s`** | `223.10 tok/s` | **+3.2%** | **`4.28 tok/step` (`46.9%`)** | `1024/1024` |
| **B=1 · DFlash2 — `json`** | `195.38 tok/s` (`2.66 / 23.7%`) | **`203.16 tok/s`** | `115.84 tok/s` | **+4.0%** | **`2.63 tok/step` (`23.3%`)** | `1024/1024` |
| **B=4 · Spec OFF (4,096토큰)** | `340.35 tok/s` | **`400.87 tok/s`** | `400.95 tok/s` | **+17.8%** | — | — |
| **B=4 · DFlash2 (4,096토큰)** | `455.15 tok/s` (`3.32 / 30.5%`) | **`465.30 tok/s`** | `465.33 tok/s` | **+2.2%** | **`2.98 tok/step` (`28.3%`)** | — |
| **B=8 · Spec OFF (8,192토큰)** | `581.83 tok/s` | **`663.25 tok/s`** | `663.76 tok/s` | **+14.0%** | — | — |
| **B=8 · DFlash2 (8,192토큰)** | `486.52 tok/s` *(KV 큐잉 `max_q=10.3s`)* | **`664.08 tok/s`** | `664.10 tok/s` | **+36.5%** | **`2.98 tok/step` (`28.3%`)** | — |

- **부팅:** vLLM 0.35 `spec_off 164.4 s` / `dflash2 186.3 s` vs `ptx-serve` **`14.65 s`** (**12.7× 빠름**).
- **PLE 페이지 캐시 특성 규명:** `ptx-serve`는 19.07 GiB Layer-2 PLE를 RAM에 선적재하지 않고 NVMe `mmap`으로 조회하므로, 부팅 직후 처음 만나는 미캐시 n-gram이 많은 1차 패스(특히 DFlash2의 탈락 드래프트 n-gram 조회)에서는 콜드 페이지 폴트가 발생한다. OS 페이지 캐시가 활성 n-gram을 적재한 이후(vLLM `cpu_offload`와 동일 RAM 상주 조건)에는 전 도메인 `Spec OFF 129.9~130.0 tok/s`, `DFlash2 201.7~333.8 tok/s`로 고정되며 `/sleep?level=1` 시 `MADV_DONTNEED`로 즉시 `0 B`까지 해제된다.

#### B. Muse-Glimmer-1.5-30B-NVFP4 + DFlash2-16 (`1,024`토큰 · `ptx-serve` vs PyTorch/vLLM 참조)

| 워크로드 (`1,024`토큰 순수 디코딩) | PyTorch/vLLM 참조 (ms/step) | `ptx-serve` (ms/step) | 배속 (`Speedup`) | DFlash2-16 수락 길이 (수락률 %, `K=15`) | 실효 가속 (`DF2/OFF`) |
|---|---:|---:|---:|---|---:|
| **B=1 · Spec OFF (4도메인 평균)** | `16.12 tok/s` (`62.0 ms`) | **`45.75 tok/s`** (`21.86 ms`) | **2.84×** | — | `1.00×` |
| **B=1 · DFlash2-16 — `code`** | `53.31 tok/s` (`71.3 ms`, `3.82 / 18.8%`) | **`180.67 tok/s`** (`24.51 ms`) | **3.39×** *(스텝 2.91×)* | **`4.45 tok/step` (`23.0%`)** | **3.94×** |
| **B=1 · DFlash2-16 — `korean`** | `41.74 tok/s` (`71.7 ms`, `2.99 / 13.3%`) | **`102.15 tok/s`** (`24.79 ms`) | **2.45×** *(스텝 2.89×)* | **`2.53 tok/step` (`10.2%`)** | **2.24×** |
| **B=1 · DFlash2-16 — `math`** | `72.01 tok/s` (`71.4 ms`, `5.15 / 27.6%`) | **`169.72 tok/s`** (`24.80 ms`) | **2.36×** *(스텝 2.88×)* | **`4.22 tok/step` (`21.5%`)** | **3.71×** |
| **B=1 · DFlash2-16 — `json`** | `62.36 tok/s` (`71.6 ms`, `4.53 / 23.5%`) | **`187.52 tok/s`** (`24.80 ms`) | **3.01×** *(스텝 2.89×)* | **`4.67 tok/step` (`24.5%`)** | **4.10×** |
| **B=4 · Spec OFF (4,096토큰)** | `64.61 tok/s` | **`177.47 tok/s`** (`22.54 ms`) | **2.75×** | — | `1.00×` |
| **B=4 · DFlash2-16 (4,096토큰)** | `137.14 tok/s` (`3.76 / 18.4%`) | **`254.97 tok/s`** (`40.73 ms`) | **1.86×** | **`2.89 tok/step` (`12.6%`)** | **1.44×** |
| **B=8 · Spec OFF (8,192토큰)** | `127.86 tok/s` | **`341.37 tok/s`** (`23.44 ms`) | **2.67×** | — | `1.00×` |
| **B=8 · DFlash2-16 (8,192토큰)** | `147.02 tok/s` (`3.52 / 16.8%`) | **`319.54 tok/s`** (`64.35 ms`) | **2.17×** | **`2.86 tok/step` (`12.4%`)** | `0.94×` |

- **스텝 지연 일관성:** 1,024토큰 장문 구간에서 `ptx-serve`는 4개 도메인 내내 `24.5~24.8 ms/step`(참조 `71.3~71.7 ms/step` 대비 **`2.88× ~ 2.91×` 순수 스텝 가속**)을 유지했으며, Dense 30B의 대역폭 지배 특성 덕분에 16행 병렬 검증 비용이 `+13%`에 불과해 `B=1`에서 **`2.24× ~ 4.10×`**의 높은 실효 DFlash2 가속을 달성했다. 반면 `B=8` 혼합 배치에서는 `Spec OFF (341.4 tok/s)`가 `DFlash2-16 (319.5 tok/s)`을 역전한다.

---

## 5. 핵심 베어메탈 최적화 기법 (성능 향상의 근원)

1. **단일 프로세스 2-GPU UVA P2P + 에필로그 직접 타일 전송 (`post_tile`)**
   - NCCL/Ray 프로세스 분리와 커널 간 글로벌 동기화를 제거하고, PCIe Gen5 ×8 PHB P2P 상에서 `st.release.sys` / `ld.acquire.sys` 기반 `4.48 µs` AllReduce를 구현했다.
   - Muse 1.5에서는 다운 프로젝션 GEMM 에필로그가 누적 직후 상대 GPU의 피어 버퍼로 타일을 직접 기록(`post_tile`)하고 2-GPU 가산을 융합하여 레이어당 동기화 오버헤드를 추가 절감했다.
2. **Blackwell `sm_120a` 인라인 PTX + 무손실 5비트 델타 스케일 패킹**
   - 디코드 구간(`M = 1..8`)에서 `cuBLASLt`의 타일 낭비를 없애기 위해 `sm_120a` 전용 `MMA` 인라인 PTX 커널을 수제작하고 `288/288` 전 함수 `STL=0, LDL=0`(레지스터 스필 제로)을 달성했다.
   - Muse 1.5 `W4A16_NVFP4`의 512개 E4M3 블록 스케일을 가중치 타일 `0..4`의 미사용 상위 비트에 **무손실 5비트 델타 인코딩으로 패킹**해 별도 스케일 메모리 로드를 없애고 메모리 대역폭 효율을 극대화했다.
3. **CUDA Graph 완전 캡처 + 1-Wave 36-SM Sandwich + 20-SM L2 프리페치 + 융합 어텐션**
   - 프리필/디코드/DFlash2 검증 루프 전체를 호스트 개입 없는 CUDA Graph로 캡처해 Python 디스패치 지연을 제거했다.
   - RTX 5060 Ti의 36 SM / 32 MiB L2 구조에 맞춰 1-Wave 36-SM `sandwich` 스케줄링, 20-SM L2 가중치 프리페치, 4-Warp RMSNorm+NVFP4 양자화 융합, 단문 컨텍스트용 단일 커널 `causal_tile` 어텐션+게이트 융합, 단일 패스 프리필 MLP(`70.8 → 54.8 ms`), Draft 컨볼루션 TP=2 분할(`-105.6 MiB/GPU`) + 융합 QKV를 적용했다.
4. **Qwen4 하이브리드(HC/GDN/QSA) 커널 융합 & Droppable 19.07 GiB PLE `mmap`**
   - Hyper-Connections 4-스트림 믹싱과 GDN 순환 상태 갱신, 라우팅 MoE GEMM을 제로-스필 `sm_120a` 커널로 통합해 `B=8` 순수 디코드 **`952.5 tok/s`**에 도달했다.
   - 19.07 GiB Layer-2 Engram PLE 테이블을 RAM에 복사하지 않고 NVMe `mmap` + 슬립 시 `MADV_DONTNEED`로 즉시 해제하여 콜드 부팅 **`189 s → 13.4 s` (14.1×)**, 슬립 시 전체 cgroup RAM **`4.53 GiB`**를 달성했다.
5. **CUDA VMM 가상주소(VA) 보존 S3 슬립/기상**
   - `cuMemAddressReserve`로 고정 가상주소를 확보하고 물리 메모리 핸들만 `cuMemUnmap`/`cuMemRelease`로 해제·재매핑한다. Inkling은 CUDA Graph 포인터까지 그대로 유지하고, Qwen4·Muse는 VA를 유지한 채 슬립 시 그래프를 정리하고 기상 시 재캡처하며, `48~102 ms` 만에 VRAM을 `147~215 MiB/GPU`로 비워 호스트 S3 절전을 안전하게 수행한다.
6. **QAT 하이브리드 Global `NVFP4` KV & 49조합 비대칭 Split `(K, V)`**
   - 1M 컨텍스트에서 39개 SWA 레이어는 `BF16` 정밀도를 유지하고 13개 Global 레이어만 `NVFP4 (block=16, unit scale=1.0)`로 압축(`3.56×` 절감)해 16 GiB GPU 2장에 `11.00 GiB/GPU`로 1M 컨텍스트를 실시간 상주시켰다.

---

## 6. 페어 에이전트(Astra Max ↔ Neon High) 개발·검증 감사 요약

모든 설계·구현·벤치마크는 CT211 격리 환경에서 **구현자(`Codex gpt-6.3-astra max`) ↔ 독립 검증자(`Antigravity gemini-4-neon high`)** 페어 루프(`scripts/pair_loop.py`)를 통해 총 **18개 페어** 모두 `VERDICT: APPROVE`를 받아 로컬 저장소에 순차 커밋되었다.

- **최종 품질 게이트 (HEAD `33cb335` 기준):**
  - `cargo fmt --all -- --check`: **PASS**
  - `cargo clippy --workspace --all-targets -- -D warnings`: **PASS (0 warnings)**
  - `cargo build --workspace --release`: **PASS**
  - `cuobjdump -sass` (`libptx_kernels.a`): **288/288 함수 `STL = 0`, `LDL = 0`**
  - `cargo test --workspace -- --test-threads=1` + opt-in GPU/E2E 테스트: **`173 + 5 = 178 / 178 PASS`**
  - 종료 시 GPU 잔류 프로세스: **`0`개 (`2 MiB / 16,311 MiB` × 2)**

---

## 7. 실행 및 설정 가이드

### 7.1 메모리·배치 계획 사전 시뮬레이션 (`ptx-cli plan`)

```bash
# Muse-Glimmer 1.5 + DFlash2-16 + 1M QAT Hybrid NVFP4 KV 예산 검증
ptx-cli plan \
  --engine auto \
  --model-path /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-path /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --tp-size 2 \
  --max-model-len 1048576 \
  --k-cache-dtype nvfp4 --v-cache-dtype nvfp4 \
  --swa-k-cache-dtype bf16 --swa-v-cache-dtype bf16 \
  --spec-method dflash2 --num-speculative-tokens 15
```

### 7.2 프로덕션 서빙 실행 예시 (`ptx-serve serve`)

```bash
# 1) Muse-Glimmer 1.5 + DFlash2-16 + 1M QAT Hybrid KV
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

# 2) Qwen4-35B-A3B + DFlash2 + Droppable PLE
ptx-serve serve \
  --engine auto \
  --model-path /path/to/Qwen4-35B-A3B-NVFP4 \
  --draft-path /path/to/dflash2_block_input \
  --host 127.0.0.1 --port 8000 \
  --tp-size 2 --max-model-len 32768 --max-num-seqs 8 \
  --k-cache-dtype fp8_e4m3 --v-cache-dtype fp8_e4m3 \
  --ple-mmap-drop --spec-method dflash2 \
  --enable-cudagraph --enable-sleep-mode

# 3) TOML 설정 파일 + CLI 오버라이드 (CLI 옵션이 파일보다 우선)
ptx-serve serve --config ./serve.toml --k-cache-dtype fp8_e4m3 --v-cache-dtype int4 --v-cache-group-size 32
```

### 7.3 S3 절전 연동 워크플로

```bash
curl -s -X POST "http://127.0.0.1:8000/sleep?level=1"   # ~100ms 내 VRAM ~173~215 MiB/GPU로 대피
# → 호스트 S3 절전(systemctl suspend) 안전 진입 및 복귀
curl -s -X POST "http://127.0.0.1:8000/wake_up"         # ~2.1s (Warm) ~ 13.2s (Cold) 내 VA·가중치 Bit-Exact 복원
```

---

## 8. 시각화 자료

- [1,024토큰 장문 순수 디코딩 속도 비교 (Qwen4 & Muse-Glimmer 1.5)](assets/ptx-serve-01-throughput-comparison.png)
- [1,024토큰 도메인별 DFlash2 수락률 및 실효 가속 분석](assets/ptx-serve-04-dflash2-acceptance-1k.png)
- [부팅 · VMM 슬립 · 1M 컨텍스트 VRAM 분석](assets/ptx-serve-02-boot-sleep-1m-kv.png)
- [6대 베어메탈 최적화 아키텍처 블루프린트](assets/ptx-serve-03-optimization-architecture.png)
