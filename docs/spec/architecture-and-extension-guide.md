# ptx-serve 아키텍처와 확장 가이드

이 문서는 장애가 발생한 계층을 찾고, 체크포인트 판별부터 GPU 실행·응답·절전까지 일관되게 수정하기 위한 개발 명세다. 경로는 저장소 루트 기준이다. 표의 심볼은 해당 파일에서 검색할 이름이며 내부 함수와 공개 API를 함께 적었다. 실행 옵션과 curl 예시는 [사용·운영 가이드](usage-guide.md)에 모았다.

| 작업 | 시작점 |
|---|---|
| 요청 정체, 취소, 재로딩, 절전 실패 | [1. 요청과 수명주기](#lifecycle) |
| 형식 판별, 문맥 길이, 템플릿, 로짓·응답 오류 | [2. Rust 파일별 책임](#rust) |
| 잘못된 포인터, 연산 오차, 느린 커널 | [3. C ABI와 커널](#kernels) · [4. 불변식과 진단](#invariants) |
| 새 패밀리, 버전, 정밀도, 생성 방식, HTTP 옵션 | [5. 패치 플레이북 A~D](#patch) |
| 회귀 판정과 배포 전 점검 | [6. 플레이북 E와 검증 게이트](#gates) · [검증 파일 색인](#evidence) |

<a id="lifecycle"></a>
## 1. 전체 시스템 아키텍처와 요청 수명주기

### 1.1 세 계층과 소유권

| 계층 | 입력과 출력 | 소유권 경계 |
|---|---|---|
| Rust 제어면 | CLI·파일·체크포인트 헤더 → 설정과 용량, HTTP JSON → 모델별 토큰 ID → SSE/JSON | `ptx-cli`가 조립한다. `ptx-http`는 요청과 전이를 중재하고 `ptx-fsm`은 admission과 상태를 보호한다. `ptx-weights`, `ptx-kv`, `ptx-text`가 파일·페이지·프로토콜 계약을 제공한다. |
| Rust/C FFI와 CUDA 실행 제어 | 검증한 shape·오프셋·TP 배치 → C 구조체, 스트림·그래프·메모리 → 후보와 로짓 | 워커 OS 스레드에 엔진 하나를 둔다. `ptx-ffi`의 `Engine`이 두 GPU를 묶은 핸들을 독점한다. 로더의 파일 매핑과 C 문자열은 동기 업로드가 끝날 때까지 살아 있다. |
| 연산 | BF16 및 압축된 가중치·KV → projection, attention, MoE, draft와 검증 | `kernels`는 Blackwell `sm_120a` 인라인 PTX와 CUDA C++, cuBLASLt를 쓴다. `cpu_kernels`는 AVX-512 전문가 연산과 LRU를 제공하는 독립 라이브러리다. 현재 네이티브 서버 세 종류는 CPU 오프로드 설정을 거부한다. |

실제 생성 대상은 Inkling-2-Mini, Qwen4-35B-A3B, Muse-Glimmer 1.0·1.5다. Muse 두 버전은 하나의 엔진을 공유한다. NemoChonk에는 체크포인트 판별, 용량 추정, Tekken과 채팅 파서, 별도의 CPU 연산이 있다. 네이티브 HTTP 생성 백엔드는 아직 없다. 모델 수학이 필요한 경우 [Inkling](inkling2-math-spec.md), [Qwen4](qwen4-math-spec.md), [Muse 1.0](muse-glimmer-math-spec.md), [Muse 1.5](muse-glimmer-1.5-math-spec.md), [NemoChonk](nemochonk-math-spec.md)를 참조한다.

### 1.2 기동과 한 요청의 경로

1. 두 바이너리의 진입점은 `ptx_cli::run`이다. `ptx-serve serve` 또는 `ptx-cli serve`가 `Serve::resolve(false)`로 희소 옵션을 병합하고 `auto_detect_model` 결과로 `EngineKind`를 결정한다. `plan`은 `resolve(true)`를 거쳐 JSON을 출력한다.
2. `Serve::serve`는 패밀리 제약을 검사하고 `manifest_revision`으로 타깃 `model.safetensors.index.json`의 SHA-256을 구한다. 이 값은 매니페스트의 식별자다. 모든 payload와 assistant를 식별하려면 별도 검증이 필요하다.
3. `ControlPlane::new`에 백엔드와 `Ct211Telemetry`를 주고 `with_sleep_policy`를 적용한다. `bind` 뒤 초기 `load_model`이 성공해야 `app.serve`로 들어간다. 초기 모델이 없으면 mock으로 Idle 상태를 제공한다. 초기 로드 중에는 HTTP 요청을 처리하는 루프가 아직 시작되지 않았다.
4. 이후의 교체는 `POST /v1/engine/load`에서 `LoadedModelInfo::validate`와 `native_family`를 거친다. Ready라면 먼저 drain하고 L2를 비운다. 워커는 기존 모델을 해제한 뒤 새 모델을 연다. 실패하면 Faulted이며 이전 모델이 자동 복구되지 않는다.

```mermaid
sequenceDiagram
    autonumber
    participant C as 클라이언트
    participant H as ptx-http
    participant F as ptx-fsm
    participant W as ptx-cli backend 및 worker
    participant T as ptx-text
    participant R as ptx-ffi
    participant G as kernels GPU 0 및 1
    C->>H: POST /v1/chat/completions
    H->>H: chat_handler, validate_sampling
    H->>F: Engine.admit()
    F-->>H: Ready이면 RequestGuard와 model_id
    H->>W: InferenceBackend.generate(ChatRequest)
    W->>T: 템플릿 렌더링, 토큰화, 새 파서
    T-->>W: prompt IDs
    W->>W: 문맥, bias, JSON 문법 검사
    W-->>H: 시작 승인 또는 StartError
    W->>R: generate_stream 또는 stream_logits
    R->>G: prefill과 TP 통신
    G-->>R: 첫 후보 또는 logits
    loop 남은 생성 길이와 유효한 수신자
        R-->>W: 첫 예측, 승인 블록 또는 행별 선택 콜백
        W->>W: 필요 시 llguidance 마스크와 샘플링
        W->>T: 확정 토큰만 파싱
        T-->>W: reasoning_content, content, tool_calls
        W->>W: 보이는 답변의 stop 검사와 점수 정렬
        W-->>H: ChatEvent
        H-->>C: 스트리밍이면 SSE delta
        opt 다음 step 필요
            W->>R: 선택 ID 또는 계속 신호
            alt DFlash2 사용 가능
                R->>G: draft 제안과 target 병렬 검증
            else 단일 decode
                R->>G: anchor 한 토큰 처리
            end
            G->>G: CUDA Graph 또는 eager 실행, UVA P2P AllReduce
            G-->>R: 후보, 검증 행 또는 logits
        end
    end
    H->>H: Finish 또는 StopSequence에서 ptx_* 카운터 갱신
    H-->>C: finish_reason과 [DONE] 또는 완성 JSON
    H->>F: events 해제 후 RequestGuard.drop()
```

**두 개의 비동기 경계**를 따로 추적한다. `generate`는 큐에 넣고 즉시 `BackendOutput::Chat`을 반환한다. HTTP는 시작용 oneshot을 기다렸다가 헤더를 확정한다. 렌더링·문맥 오류는 `StartError::Invalid`로 400, 워커 시작 불능은 `StartError::Unavailable`로 fault와 503이 된다. 큐가 가득 차 `try_send`가 실패한 경우는 503이며 그 자체로 엔진을 fault 처리하지 않는다. 잘못된 모델 ID는 admission 직후 404다.

시작 이후 이벤트 채널이 닫혔는데 종료 이벤트가 없거나 네이티브 실행이 실패하면 `Generation::next`가 엔진을 Faulted로 전환한다. 스트리밍에서는 헤더를 바꿀 수 없으므로 오류 데이터를 보낸 뒤 `[DONE]`을 보낸다. 버퍼링 모드는 완성된 메시지 델타를 최대 하나만 받는다. 길이 소진은 `length`, 정상 도구 호출은 `tool_calls`, 나머지는 `stop`이다. 명시적 stop 이벤트가 있으면 `stop`을 우선한다.

**취소 계약**은 `crates/ptx-http/src/chat.rs`의 `Generation` 필드 순서에서 시작한다. 이벤트 스트림을 먼저 내려 송신을 깨우고 `RequestGuard`를 해제한다. 워커는 `is_closed` 또는 콜백 중단으로 다음 토큰 실행을 멈춘다. 이미 실행 중인 동기 CUDA 호출은 끝날 수 있다. 따라서 전이 작업도 같은 워커 큐로 보내야 한다. 명령 큐 깊이 32와 요청당 이벤트 큐 깊이 8은 두 구현 모두 같다. 느린 클라이언트가 `blocking_send`를 지연시킬 수 있다. 한 워커는 한 번에 한 작업을 처리한다. FFI의 배치 지원과 HTTP의 동시 접속 수를 구분한다.

### 1.3 VMM Sleep/Wake와 실패 경로

```mermaid
flowchart TD
    A["Ready"] -->|"POST /sleep?level=1"| B["Draining · 신규 admission 중단"]
    B --> C["wait_drained · 마지막 guard 및 워커 작업 종료"]
    C --> D["Host L2 비우기"]
    D --> I["Inkling · 가중치 백업, 상태 폐기"]
    D --> Q["Qwen4 · PLE 매핑 해제 및 그래프 정리"]
    D --> M["Muse · 그래프 정리, 재업로드 준비"]
    I --> U["양쪽 rank 동기화 후 cuMemUnmap · VA 유지"]
    Q --> U
    M --> U
    U --> V{"새 VRAM 및 cgroup RAM 측정 통과"}
    V -->|예| S["Sleeping"]
    V -->|아니요| F["Faulted · 호스트 절전 보류"]
    S -->|"POST /wake_up"| W["Waking"]
    W --> R["같은 VA에 cuMemMap · 접근권 재설정"]
    R --> X["가중치 복원 또는 재업로드, 필요한 그래프 재캡처"]
    X -->|성공| A
    X -->|실패| F
    F -->|"유효한 모델 재로드"| L["Loading"]
    L -->|성공| A
```

- `ControlPlane::execute`는 `try_lock_owned`로 전이를 하나만 허용한다. 경쟁 요청은 409다. 수락한 전이는 `tokio::spawn`으로 분리하므로 클라이언트가 끊겨도 계속된다. `TransitionMonitor`는 비정상 중단 시 fault를 남긴다. 상태·health·metrics 조회는 이 잠금을 기다리지 않는다.
- `EnginePhase::allows`의 허용 간선은 `Idle / Faulted / Draining → Loading`, `Loading / Waking → Ready`, `Ready → Draining`, `Draining → Sleeping`, `Sleeping → Waking`과 Faulted가 아닌 상태에서 Faulted로 가는 경로다. `Loading`과 `Sleeping` 진입은 활성 요청 0을 요구한다. `Ready`는 load 완료 시 모델을 받으며 wake 완료 시 기존 정보를 유지한다.
- `epoch`는 0에서 시작하고 성공한 전이와 절전 예산 실패에 따른 Faulted 전이마다 `checked_add(1)`로 증가한다. 거부된 전이는 증가시키지 않는다. `admit`과 상태 변경은 같은 mutex를 쓴다. `wait_drained`는 먼저 알림 future를 등록하고 카운트를 다시 읽어 마지막 해제 알림 유실을 막는다.
- `Ct211Telemetry::measure`가 오프로드 후의 두 GPU 전체 사용량과 cgroup 전체 RAM을 새로 읽는다. GPU별 **≤ 1,024 MiB**, RAM **≤ 28,672 MiB**이면서 설정한 더 낮은 한도도 충족해야 한다. `MemoryBudgetGuard::check`는 물리 한도 16,311 MiB/GPU, 32,768 MiB RAM도 구분해 검사한다. 측정 누락·실패·초과면 절전 성공으로 취급하지 않는다.
- `/is_sleeping`의 bool은 전이 결과만 뜻한다. 복구 시 `/v1/engine/state`의 `epoch`, `phase`, `transition_reason`, `last_error`와 실측을 다시 읽는다. 호스트를 S3로 보내는 동작은 서버에 포함되지 않는다.

<a id="rust"></a>
## 2. Rust 워크스페이스 파일별 책임

`Cargo.toml`에는 edition 2024, resolver 3인 7개 멤버가 있다. 각 절의 첫 줄은 해당 `Cargo.toml` 기준 워크스페이스 내부 직접 의존성이다. 아래 표는 `src` 아래 59개 파일과 FFI 빌드 스크립트를 다룬다. 파일 경로를 누르면 해당 구현이 열린다.

### 2.1 ptx-fsm

워크스페이스 내부 의존성은 없다. `ptx-http`가 이 크레이트의 모델·상태 타입을 다시 노출한다.

| 파일 | 핵심 심볼과 변경 책임 |
|---|---|
| [`crates/ptx-fsm/src/lib.rs`](../../crates/ptx-fsm/src/lib.rs) | `Engine`, `EnginePhase`, `EngineError`, `Snapshot`, `RequestGuard`, `LoadedModelInfo`, `ModelFamily`, `MemoryUsage`, `MemoryBudgetGuard`. `admit`, `wait_drained`, `begin_load`/`finish_load`, `begin_drain`/`finish_sleep`, `begin_wake`/`finish_wake`, `fault`로 1절 전이를 구현한다. `SLEEP_RAM_MAX_MIB=28_672`, `SLEEP_VRAM_MAX_MIB_PER_GPU=1_024`. |

`LoadedModelInfo::validate`는 공백이 아닌 `id`·`quant`, 빈 값이 아닌 `path`, 정확히 64자리인 16진수 `revision_sha256`을 검사한다. `Loading`에서 기존 모델 정보를 지우고 Ready가 되면 `last_error`를 지운다. Faulted라도 이전 정보가 남을 수 있으므로 `loaded_model.is_some()`으로 admission을 결정하면 안 된다.

### 2.2 ptx-weights

워크스페이스 내부 의존성은 없다. `ptx-text`는 GGUF 메타데이터를, `ptx-ffi`는 텐서 위치·내용을, `ptx-cli`는 모델 프로필을 소비한다.

| 파일 | 핵심 심볼과 변경 책임 |
|---|---|
| [`crates/ptx-weights/src/lib.rs`](../../crates/ptx-weights/src/lib.rs) | `Format`, `Checkpoint`, `TensorInfo`, `ShardInfo`, `WeightError`, `AnonymousWeights`. `Source::discover`가 파일·인덱스·분할 파일을 찾는다. `Checkpoint::open`은 매핑별 범위와 이름을 검증한다. `tensor`/`data`는 메타데이터와 빌린 바이트를, `load_anonymous_ram`은 지정 예산 내 복사본을 제공한다. |
| [`crates/ptx-weights/src/safetensors.rs`](../../crates/ptx-weights/src/safetensors.rs) | 내부 `index`, `parse`, `StringMap`, `Tensors`. `weight_map`, JSON 헤더, dtype·shape·offset을 읽는다. 중복 이름이 일반 JSON map에서 덮어써지기 전에 검출한다. |
| [`crates/ptx-weights/src/gguf.rs`](../../crates/ptx-weights/src/gguf.rs) | `GgmlType::block_layout`, `tensor_bytes`, `Metadata`, `Checkpoint::metadata_array_bytes`, 내부 `Reader`와 `parse`. GGUF v3의 분할·정렬·배열·블록 크기를 처리한다. GGML wire ID와 CUDA ABI 코드는 별도다. |
| [`crates/ptx-weights/src/detect.rs`](../../crates/ptx-weights/src/detect.rs) | `ModelFamily`, `WeightPrecision::classify`, `RuntimeFeatures`, `DetectedModelProfile`, `auto_detect_model`, `validate_muse_assistant`. `family`, `recipe`, `inventory`, `tensor_precision`, `muse_quantization`, `validate_muse_qat`에서 구조와 정밀도 정책을 결정한다. |

**파일 수명** — Safetensors와 GGUF의 zero-copy는 `Checkpoint`가 소유한 읽기 전용 매핑의 슬라이스를 빌리는 범위다. GPU 업로드와 재배치에는 별도 복사가 필요하다. 인덱스가 있으면 우선 사용하고 없으면 디렉터리 내 파일 목록과 발견된 전체 분할 세트가 같아야 한다. 매핑이 살아 있는 파일을 수정·축소하지 않는다. `madvise_dontneed`와 익명 RAM 복사의 소유자는 다르다.

**패밀리와 추정값** — 감지용 `ModelFamily`는 `Inkling2`, `Qwen4`, `NemoChonk`, `MuseGlimmer`, `GenericDense`, `GenericMoe`다. FSM은 앞의 네 종류만 직렬화한다. `auto_detect_model`은 인접 `config.json`의 `text_config`, GGUF 메타데이터 또는 헤더를 보고 모델을 분류한다. `quantization`은 배포 레시피, `dominant_precision`은 PLE 등을 분리한 본체 바이트의 우세 포맷이다. `layer_precisions`, `module_precisions`, `precision_bytes`, `layer_bytes`로 혼합형을 추적한다. 구성만 있는 디렉터리는 `tensor_bytes=0`일 수 있다.

**형식 수를 혼동하지 않는다.** `WeightPrecision`의 실제 열거값은 다음 16개다. 이 중 `Mixed`는 혼합·미분류 표식이다. 공개 GPU 헤더의 `BS_DTYPE_*` 번호는 별도 14개다. 두 목록 사이에 일대일 대응이 없다.

| 분류 | `WeightPrecision` 변형 | CLI `WeightDtype` 변환 |
|---|---|---|
| 부동소수점 | `Bf16`, `Fp16`, `Fp8E4M3`, `Fp8E5M2` | `Bf16`, `Fp16`, 두 FP8은 `Fp8` |
| 블록 부동소수점 | `Mxfp8`, `Nvfp4`, `Mxfp4` | 각각 같은 이름 |
| INT8 | `Int8W8A8`, `Int8W8A16`, `Int8Q8_0` | `Int8` |
| INT4 | `Int4Awq`, `Int4Gptq`, `Int4Q4_0`, `Int4Q4KM`, `Int4Q4KXL` | `Int4` |
| 혼합·미분류 | `Mixed` | `Auto` |

`features.dflash2`, `mtp`, `ple`, `cpu_offload`와 `muse_qat` 설명만으로 특정 백엔드의 구현 여부를 판정할 수 없다. 예를 들어 Muse의 `validate_muse_assistant`는 설정의 구조를 검사하고 FFI `Layout::open`이 실제 assistant 텐서와 바이트를 다시 검사한다. Qwen4와 Inkling의 타깃·draft 검사는 각 FFI 로더가 담당한다.

### 2.3 ptx-kv

워크스페이스 내부 의존성은 없다. Rust 참조 레이아웃을 `ptx-ffi`의 `bs_kv_config_t`와 CLI의 `capacity`가 공유한다. 네이티브 모델은 자체 GPU arena와 위치 관리를 쓴다. 아래 호스트 페이지 관리자가 매 CUDA 호출마다 실행된다고 가정하지 않는다.

| 파일 | 핵심 심볼과 변경 책임 |
|---|---|
| [`crates/ptx-kv/src/lib.rs`](../../crates/ptx-kv/src/lib.rs) | `BLOCK_TOKENS=16`, `BlockPool`, `Block`, `PagedKv`, `HybridState`, `RecurrentKind`, `KvError`. 페이지 일괄 할당, 참조 수명, SWA 재활용, `append_draft`와 `truncate_to`로 순환 상태까지 롤백한다. |
| [`crates/ptx-kv/src/compression.rs`](../../crates/ptx-kv/src/compression.rs) | `KvDtype`, `KvCompressionConfig::{effective,sliding,validate,layout}`, `KvLayout`, `group_bytes`, `quantize_block`/`dequantize_block`. 그룹별 wire 형식과 overflow 검사를 구현한다. |
| [`crates/ptx-kv/src/prefix.rs`](../../crates/ptx-kv/src/prefix.rs) | 접두사 캐시의 실제 타입은 `RadixCache`다. `lookup`, `insert`, `evict_lru`가 완전한 블록과 고정되지 않은 잎을 관리한다. `HostL2Cache`와 `L2Entry`는 백엔드 소유 arena의 offset·bytes를 기록한다. `get_block`/`insert_block`은 레이아웃별로 키를 분리한다. |

**바이트 공식** — `D=head_dim`, `H=그 rank에 저장할 전체 방문의 KV head 합`, `T=block_tokens`, `g=해당 K 또는 V의 group_size`로 둔다. `H`는 각 층의 `ceil(KV heads / tp_size) × 방문 횟수`를 더한다. MQA처럼 head가 rank보다 적으면 복제된다. `T`와 두 `g` 모두 2의 거듭제곱이고 `D % g = 0`이어야 한다. 공유 CUDA 레이아웃의 `D`는 128이다.

| `KvDtype` | 그룹 바이트 `B(g)` | 표현 |
|---|---:|---|
| `Bf16`, `Fp16` | `2g` | little-endian 16비트 |
| `Fp8E4M3`, `Fp8E5M2` | `g` | FP8 한 바이트씩 |
| `Int8` | `g + 3` | FP16 scale 2 B, u8 zero 1 B, payload |
| `Int4` | `g/2 + 3` | 같은 헤더와 하위 nibble 우선 payload, `g ≥ 2` |
| `Nvfp4` | `9` | `g=16`, E4M3FN scale 1 B와 E2M1 두 값씩 담은 8 B |

```text
side_bytes_per_token = H × (D / g) × B(g)
side_bytes_per_block = T × side_bytes_per_token
bytes_per_block      = k_bytes_per_block + v_bytes_per_block
max_blocks           = floor(available_bytes / bytes_per_block)
```

한 물리 페이지에서 K 전체 다음에 V 전체가 오며 각 측은 token → visit → head → group 순이다. 그룹 사이 패딩이 없어 정수 헤더가 홀수 주소에 놓일 수 있다. D=128, K=E4M3, V=INT4(g=32)이면 한 head당 `128 + 4 × 19 = 204 B/token`이다. 길이 16 페이지, H=32이면 `104448 B/block`이다.

- 기본 여섯 형식의 비대칭 조합은 6×6=36개다. NVFP4 추가 후 공통 코덱은 **7×7=49개**다. `crates/ptx-ffi/tests/numerical/split_kv.rs`의 `split_cache_49_pairs_both_gpus`에서 두 장 모두 확인한다. 특정 모델로 49개를 모두 실기 검증했다는 의미는 아니다.
- `effective`는 NVFP4 그룹을 16으로 고정한다. `sliding`은 명시한 SWA K/V를 우선하고 없으면 Global의 동일 측을 상속하되 NVFP4는 BF16으로 바꾼다. CLI에서 SWA 별도 지정은 Muse에만 허용한다. Inkling의 `ink::Cache::configure`는 양쪽 방문에 공통 설정을 적용하며 E4M3/E4M3 전용 경로는 기존 visit-major interleaved 배치를 유지한다.
- `HybridState`는 논리 층과 `Gdn`, `Ssm`, `Sconv`별 상태를 갖는다. `append_draft`는 제안 직전 상태와 필요한 창을 보존한다. `truncate_to`에는 **수락 후 절대 길이**를 준다. 사라진 이력은 `HistoryUnavailable`, 공유된 부분 페이지 쓰기는 `SharedTail`이다. 일반 append나 상태 교체 전에 미결 제안을 해결한다.
- `RadixCache`는 같은 pool의 확정된 전체 이력 페이지만 게시한다. 미완성 꼬리·슬라이딩 시퀀스·draft는 공유하지 않는다. 순환 상태는 별도로 복구한다. Host L2는 모델 리비전이 바뀌거나 잠들기 전에 `evict_all_l2_for_sleep`으로 메타데이터를 지우고 실제 payload도 소유자가 해제해야 한다.

### 2.4 ptx-text

직접 의존성은 `ptx-weights`다. `ptx-http`의 요청 필드와 `ptx-cli` 어댑터가 여기서 정의한 타입과 프로토콜을 쓰고, Qwen4 FFI는 `Ple`를 쓴다.

| 파일 | 핵심 심볼과 변경 책임 |
|---|---|
| [`crates/ptx-text/src/lib.rs`](../../crates/ptx-text/src/lib.rs) | 패밀리 모듈과 공개 tokenizer·renderer·parser 재노출, `Error`와 `Result`. 생성 시 입력과 출력 파서를 짝지어 쓰는 규약 |
| [`crates/ptx-text/src/tokens.rs`](../../crates/ptx-text/src/tokens.rs) | Inkling `TEXT_VOCAB_SIZE=199998`, `VOCAB_SIZE=200058`, `SPECIAL_TOKENS`, `spelling`. BPE와 분리한 프레이밍 ID, `EOS=200006`, `END_MESSAGE=200010` |
| [`crates/ptx-text/src/tokenizer.rs`](../../crates/ptx-text/src/tokenizer.rs) | `InklingTokenizer`, 내부 `Bpe`, `StreamDecoder`. byte-level merge, `load`, `verify_tiktoken`, `encode_into`, `token_bytes`, UTF-8 분할과 마지막 `finish` 처리 |
| [`crates/ptx-text/src/chat.rs`](../../crates/ptx-text/src/chat.rs) | `Chat`, `Message`, `Function`, `Tool`, `ToolCall`, `FunctionCall`, `InklingChatRenderer::render`. `validate`, `continuation_prefix`, `json_constraint`, 추론 강도와 도구 선언을 토큰화 |
| [`crates/ptx-text/src/json.rs`](../../crates/ptx-text/src/json.rs) | 내부 `Style::{Declaration,Arguments,Python}`, `dumps`, `quote`, `ascii_quote`, `numeric_text`. 키 순서, 공백, 부동소수점 표기까지 참조 템플릿과 맞춤 |
| [`crates/ptx-text/src/stream.rs`](../../crates/ptx-text/src/stream.rs) | 내부 `call_delta`가 한 호출의 index를 유지하고 최초 조각에만 ID와 이름을 넣음 |
| [`crates/ptx-text/src/parser/mod.rs`](../../crates/ptx-text/src/parser/mod.rs) | `InklingStreamParser`, `ParserState`의 Header/Content/Reasoning/ToolArgs, `Delta`, `ToolCallDelta`, `FunctionDelta`. `from_prompt`, `push`, `finish`, `parse_complete`, `count_reasoning_tokens` |
| [`crates/ptx-text/src/parser/arguments.rs`](../../crates/ptx-text/src/parser/arguments.rs) | 내부 `Arguments::push`/`finish`. 분할된 name·args JSON을 UTF-8 경계에서 증분 스캔하고 불완전한 문자열을 보류 |
| [`crates/ptx-text/src/parser/schema.rs`](../../crates/ptx-text/src/parser/schema.rs) | 내부 `can_stream`, `coerce_scalar`, `corrected`. 선언상 문자열인 필드와 완성 후 타입 보정을 구분하고 큰 정수의 자릿수를 보존 |
| [`crates/ptx-text/src/qwen4/mod.rs`](../../crates/ptx-text/src/qwen4/mod.rs) | `Qwen4Tokenizer::load`가 `tiktoken.model` 순차 rank와 `tokenizer_config.json`을 검사한다. `encode_segment`, `IM_END`, `END_OF_TEXT`, `DFLASH2_MASK`, 어휘 248320 |
| [`crates/ptx-text/src/qwen4/chat.rs`](../../crates/ptx-text/src/qwen4/chat.rs) | `Qwen4ChatRenderer::render`, 내부 `effort`. ChatML 세그먼트와 thinking 설정, 도구 문맥을 렌더링 |
| [`crates/ptx-text/src/qwen4/parser.rs`](../../crates/ptx-text/src/qwen4/parser.rs) | `Qwen4StreamParser`가 thinking·도구 호출을 해석한다. `push_token`은 리터럴 제어문과 특수 ID를 구분한다. `parse_assistant_response_ids`는 엄격한 진단용 |
| [`crates/ptx-text/src/ple.rs`](../../crates/ptx-text/src/ple.rs) | `History`, `Metadata`, `Ple::load`, `row_ids`, `lookup_bf16`/`lookup_f32`, `lookup_batch_bf16`/`lookup_batch_f32`, `drop_pages`. Layer-2 Engram 조회와 파일 매핑 수명 |
| [`crates/ptx-text/src/muse_glimmer/mod.rs`](../../crates/ptx-text/src/muse_glimmer/mod.rs) | `MAX_LENGTH=131072`, `MAX_LENGTH_15=1048576`, `VOCAB_SIZE=202048`, `EOS=[END_OF_TEXT,EOT]`, `EOM`, `MESSAGE`, `render_text_15` 재노출 |
| [`crates/ptx-text/src/muse_glimmer/tokenizer.rs`](../../crates/ptx-text/src/muse_glimmer/tokenizer.rs) | `MuseGlimmerTokenizer`의 byte BPE, 특수 토큰, BOS, `encode_pair`. `qat_quantization_spec.json` 존재 여부로 `is_v15`를 정함 |
| [`crates/ptx-text/src/muse_glimmer/chat.rs`](../../crates/ptx-text/src/muse_glimmer/chat.rs) | `MuseGlimmerChatRenderer::render_text`/`render`. 1.0 ATEM의 날짜·시스템 지시·수신자·강도를 조립하고 1.5 렌더러로 분기 |
| [`crates/ptx-text/src/muse_glimmer/chat15.rs`](../../crates/ptx-text/src/muse_glimmer/chat15.rs) | `render`. 1.5 ATEM에서 구조 토큰과 입력 본문을 분리한다. 날짜, reasoning_effort, timestamp, namespace와 지연 로딩 도구를 처리 |
| [`crates/ptx-text/src/muse_glimmer/parser.rs`](../../crates/ptx-text/src/muse_glimmer/parser.rs) | `MuseGlimmerStreamParser::for_tokenizer`, `push_token`, `finish`, `parse_complete`, `is_reasoning_end`. self·user·tool 경계의 모호한 접미사를 보류하고 닫힌 호출을 내보냄 |
| [`crates/ptx-text/src/nemochonk/mod.rs`](../../crates/ptx-text/src/nemochonk/mod.rs) | `TekkenTokenizer::from_checkpoint`/`load`, `tokenize`, `encode`. GGUF 어휘와 Tekken-num3 특수 토큰, BOS=1, EOS=2 |
| [`crates/ptx-text/src/nemochonk/chat.rs`](../../crates/ptx-text/src/nemochonk/chat.rs) | `NemoChonkChatRenderer::render_text`/`render`, 내부 `Continuation`. v15 템플릿, 특별 토큰 처리와 이어쓰기 시작점 결정 |
| [`crates/ptx-text/src/nemochonk/parser.rs`](../../crates/ptx-text/src/nemochonk/parser.rs) | `Ministral3StreamParser`가 `[THINK]`, `[TOOL_CALLS]`, `[ARGS]`를 처리한다. `finish_length`는 잘림을 표시한다. `finish` 성공과 `finish_reason() == Some("tool_calls")` 후에만 호출을 확정 |

**파서 회귀를 줄이는 순서** — 같은 순서의 입력 JSON으로 렌더러와 파서를 초기화한다. 템플릿이 BOS나 assistant prefix를 넣었으면 중복 삽입하지 않는다. Inkling은 `decoder(false)`로 제어문 철자를 살리고 마지막 decoder 출력까지 `push`한 뒤 파서를 `finish`한다. 나머지는 가급적 `push_token`으로 수락한 새 ID만 넣는다. 버퍼 응답은 새 파서의 `parse_complete`에서 인자 보정도 확인한다. 특수 문자열이 여러 청크로 갈라진 경우와 한글 한 글자가 여러 ID에 걸친 경우를 모두 시험한다.

**Qwen4 PLE** — `model.language_model.layers.1.ple.ple_embedding.` 아래 128개 조각은 각 `1,250,028 × 128` E4M3 원소다. 1~5번 shard를 읽기 전용 매핑하고 6번에서 작은 메타데이터를 읽는다. 현재 ID와 직전 두 ID로 2-gram 8개, 3-gram 8개 행을 구한 뒤 16×128=2048 값을 출력한다. 조회 성공 후에만 `History`를 전진시킨다. 검증용 가상 이력은 복사본으로 계산한다. `drop_pages`는 배타적 접근 중 `UncheckedAdvice::DontNeed`와 `POSIX_FADV_DONTNEED`를 적용한다. 프로세스 페이지 테이블과 공유 파일 캐시 회수는 서로 다른 동작이다.

### 2.5 ptx-ffi

직접 의존성은 `ptx-weights`, `ptx-text`, `ptx-kv`다. 호출자는 `ptx-cli`다. 각 엔진의 `Config`, `Engine`, `Generation`은 모듈로 한정한다. HTTP 쪽의 `ptx_fsm::Engine`과 혼동하지 않는다.

| 파일 | 핵심 심볼과 변경 책임 |
|---|---|
| [`crates/ptx-ffi/build.rs`](../../crates/ptx-ffi/build.rs) | `main`이 `kernels/src` 바로 아래 확장자 `cu`를 정렬해 3개 단위로 병렬 컴파일한다. `nvcc -std=c++17 -gencode=arch=compute_120a,code=sm_120a -O3 -c -Xcompiler=-fPIC -Xptxas=-warn-spills`, `ar rcs`로 `OUT_DIR/libptx_kernels.a` 재생성, `cudart`·`cublasLt`·`cuda`·`stdc++` 동적 링크 |
| [`crates/ptx-ffi/src/lib.rs`](../../crates/ptx-ffi/src/lib.rs) | `BS_ABI_VERSION`, `bs_status_t`, `bs_tensor_t`, `bs_kv_config_t::try_from`, `bs_kv_cache_t`, `bs_*` extern 선언. `bs_linear_dispatch`, `bs_kv_append`, `bs_paged_attention` 등과 헤더의 ABI 크기·정렬 검사 |
| [`crates/ptx-ffi/src/runtime.rs`](../../crates/ptx-ffi/src/runtime.rs) | `Error`, `check`, `Runtime`, `CudaStream`, `CudaGraph`, `DeviceBuffer`, `VmmAllocation`, `AllReduceGraph`. 자원별 Drop, `capture_all_reduce_bf16`과 `replay`로 양쪽 수명과 실행 순서 보장 |
| [`crates/ptx-ffi/src/sampling.rs`](../../crates/ptx-ffi/src/sampling.rs) | `DraftStep`, `Verification`, `verify`, 내부 `pick`. sparse top-16 조건부 점수로 수락·보정·bonus 처리. 최대 15개 제안과 추가 한 행 필요 |
| [`crates/ptx-ffi/src/inkling2/mod.rs`](../../crates/ptx-ffi/src/inkling2/mod.rs) | `Config`, `Sampling`, `Engine::open`/`capture`/`forward`/`generate`, `prompt_logprobs`, `score_continuation`, `cache_prefix`, `Memory::read`, `sleep`/`wake_up`. 전역 블록과 Host L2 arena 소유 |
| [`crates/ptx-ffi/src/inkling2/loader.rs`](../../crates/ptx-ffi/src/inkling2/loader.rs) | `Layout::target`/`draft`, `sources`, `load`. 타깃 1244개, draft 81개에서 요청하는 903개 descriptor와 scale footprint 확인, shard·파일 오프셋 순으로 정렬. `WEIGHT_BYTES=9_902_044_320`. `sequential_read`와 `release_checkpoint_pages`는 I/O 검증용 |
| [`crates/ptx-ffi/src/inkling2/session.rs`](../../crates/ptx-ffi/src/inkling2/session.rs) | `InklingSession`, `Engine::session`/`generate_stream`/`stream_logits`, `step`, `extend_verified`. 프리필 첫 토큰 보류, width 8 검증과 남은 길이 절단. 사용자 logits 경로는 단일 토큰 반복 |
| [`crates/ptx-ffi/src/qwen4/mod.rs`](../../crates/ptx-ffi/src/qwen4/mod.rs) | `Config`, `Engine::open`/`sleep`/`wake_up`, 내부 `upload`와 `gather`. `Ple` 소유, callback의 `catch_unwind`, 리비전 재검사, 1·4·8 중 max_batch 이하 그래프 준비 |
| [`crates/ptx-ffi/src/qwen4/loader.rs`](../../crates/ptx-ffi/src/qwen4/loader.rs) | `Layout::open`/`plan`/`experts`, `Direct::start`, `revision`, `release_checkpoint_cache`. 타깃 11개 shard와 124267개 텐서, 선택 draft 81개 확인. `O_DIRECT` reader 또는 mmap, text projection·routing과 TP scale 계획 |
| [`crates/ptx-ffi/src/qwen4/session.rs`](../../crates/ptx-ffi/src/qwen4/session.rs) | `Qwen4Session`, `Generation`, `forward`, `generate`, `session`, `generate_stream`, `stream_logits`, `step`. `Block::verify`가 제안과 다른 첫 선택에서 멈추고 `Sequence::commit`이 위치와 PLE 이력을 확정 |
| [`crates/ptx-ffi/src/muse_glimmer/mod.rs`](../../crates/ptx-ffi/src/muse_glimmer/mod.rs) | `Config`, `State`, `Engine::open_pair`, `Allocation`, `allocation`, `kv_bytes_per_gpu`, `sleep`/`wake_up`. 버전별 길이·두 KV 정책을 검증하고 복귀 시 VA와 할당 구조를 대조 |
| [`crates/ptx-ffi/src/muse_glimmer/loader.rs`](../../crates/ptx-ffi/src/muse_glimmer/loader.rs) | `Layout::open`/`plan`/`plan_assistant`, `add`/`nv`/`mx`, `revision`, `release_pair_cache`. 모델별 slot 순서, shard 범위, 분할 방식, 스칼라 shape와 rank당 payload 검증 |
| [`crates/ptx-ffi/src/muse_glimmer/session.rs`](../../crates/ptx-ffi/src/muse_glimmer/session.rs) | `Session`(`mod.rs`에서 `MuseGlimmerSession` 별칭 제공), `Generation`, `top20`, `teacher_force`, `next_token_top_logprobs`, `forward`, `generate`, `session`/`step`, `generate_stream`, `stream_logits`. 동일 prefix 복제, 16행 검증과 선택 콜백 |

**세션과 배치의 차이** — `session`은 `&mut Engine`을 빌리고 시퀀스 0을 독점한다. 프리필을 한 번 수행한 뒤 `step(max_tokens)`의 슬라이스를 다음 호출 전에 소비한다. 첫 예측을 다시 입력하기 전에는 그 토큰의 KV가 없다. 취소 시 세션을 drop하고 다음 요청은 새로 시작한다. `generate_stream`은 이를 콜백으로 감싸며 `stream_logits`는 호출자가 선택한 ID 또는 중단을 돌려준다. `generate`는 여러 prompt의 토큰 벡터, 수락 길이, 프리필·디코드 시간을 반환하는 배치 경로다. 배치에서 서로 다른 시퀀스의 위치·슬롯·한도·seed를 섞지 않는다.

**수락 규칙** — 이전 anchor를 입력하고 draft `K`개를 검증하면 최대 `K+1`행이다. 연속으로 `a`개를 수락하면 보정 또는 bonus까지 최대 `a+1`개를 내보낸다. 실제로 게시할 입력은 **이전 anchor와 수락한 접두사**이며 마지막 출력은 다음 anchor로 남는다. 출력 한도나 중단이 앞서면 그 길이만큼만 전진시킨다. 예를 들어 anchor A, 제안 B·C·D에서 B만 맞고 다음 선택이 X라면 출력은 B·X, 커밋된 입력은 A·B다. C·D의 계산 결과를 다음 step에서 볼 수 없어야 한다.

- `sampling::verify`의 확률 경로는 제안의 조건부 분포 q와 target p로 수락을 결정하고 거절 시 양의 잔차 `max(p−q,0)`에서 뽑는다. top-16 밖도 target 어휘에 남긴다. 반올림으로 잔차가 소진되면 target을 쓴다. `proposal=-1`은 target 직접 선택이다.
- Qwen4의 `Block::verify`는 결정적 제안과 target에서 선택한 ID를 비교한다. `verify`의 행 길이 상한 202048을 Qwen4 어휘 248320에 그대로 쓰지 않는다. Muse의 `stream_logits`도 상태가 있는 사용자 선택에서는 prefix가 일치하는 행에만 콜백을 호출한다.
- Inkling은 `step`의 설정값 1~8이 출력 절단 상한이고 제안 폭 자체는 7이다. Qwen4는 7, Muse 1.5는 15개 제안을 요구한다. 문맥 말단에서 블록 전체를 쓸 공간이 없으면 단일 decode로 돌아간다.

### 2.6 ptx-http

직접 의존성은 `ptx-fsm`, `ptx-kv`, `ptx-text`다. GPU는 `ptx-cli`가 제공하는 `InferenceBackend` 뒤에 있다.

| 파일 | 핵심 심볼과 변경 책임 |
|---|---|
| [`crates/ptx-http/src/lib.rs`](../../crates/ptx-http/src/lib.rs) | `bind`, `ControlPlane`, `router`, `load_model`, `execute`/`transition`, `TransitionMonitor`, `Counters`, `ApiError`. 라우팅, 관리 전이, 상태와 Prometheus 노출 |
| [`crates/ptx-http/src/backend.rs`](../../crates/ptx-http/src/backend.rs) | `InferenceBackend: Send + Sync + 'static`의 `native_family`, `load`, `sleep`, `wake_up`, `generate`, `plain_text_output`. `ChatRequest`가 `Chat`을 flatten한다. `BackendOutput`, `ChatStream`, `ChatEvent`, `StartError`, `TokenUsage`, `MockBackend` 정의 |
| [`crates/ptx-http/src/chat.rs`](../../crates/ptx-http/src/chat.rs) | `chat_handler`/`completions`, `Generation::{next,streaming,complete}`, `text_events`, `assistant_message`, `finish_reason`. 요청 검증, guard 수명, 원시 텍스트 어댑터와 네이티브 이벤트 구분 |
| [`crates/ptx-http/src/sampling.rs`](../../crates/ptx-http/src/sampling.rs) | `ChatRequest::{validate_sampling,requires_logits,stop_matcher}`, `LogitsProcessor::sample`, `Sample::describe`, `TokenLogprob`, `TopLogprob`. 범위·JSON Schema 검사와 분포, 점수 직렬화 |
| [`crates/ptx-http/src/stop.rs`](../../crates/ptx-http/src/stop.rs) | `StopSequences`와 `StopSequenceMatcher`. 문자열마다 KMP 상태를 유지한다. 가장 먼저 끝난 일치, 같은 바이트에서 끝나면 가장 긴 일치를 택하고 가능한 접두사만 보류 |
| [`crates/ptx-http/src/telemetry.rs`](../../crates/ptx-http/src/telemetry.rs) | `Telemetry::measure`, `Ct211Telemetry`, `process_rss_mib`. `/usr/bin/nvidia-smi` 3초 제한, 인덱스 0·1 각 한 행, `/sys/fs/cgroup/memory.current` MiB 올림, `/proc/self/status` VmRSS |

`ControlPlane::router`의 전체 표면은 다음 아홉 경로다. 내부 함수 `completions`가 있어도 `/v1/completions`는 라우팅하지 않는다.

| HTTP | 핸들러와 의미 |
|---|---|
| `GET /health` | `health`. Ready만 200, 나머지 503 |
| `GET /metrics` | `metrics`. GPU 조회 없이 스냅샷과 누적 카운터 출력 |
| `GET /is_sleeping` | `is_sleeping`. `phase == Sleeping` 여부 |
| `POST /sleep?level=1` | `sleep`. level 1만 허용하고 비활성화 정책이면 거절 |
| `POST /wake_up` | `wake`. Sleeping에서 복귀 |
| `GET /v1/engine/state` | `state`. Snapshot에 `engine_git_revision`, `process_rss_mib`, `vram_mib_per_gpu`, `ct211_ram_mib`, `telemetry_error` 추가 |
| `POST /v1/engine/load` | `load`. `LoadedModelInfo` 검증 후 직렬화된 교체 |
| `GET /v1/models` | `models`. 저장된 모델 ID 0~1개 |
| `POST /v1/chat/completions` | `chat::chat_handler`. JSON 또는 SSE로 응답 |

`ptx_engine_ready`, `ptx_engine_sleeping`, `ptx_engine_epoch`, `ptx_active_requests`는 gauge다. `ptx_completed_requests_total`, `ptx_prompt_tokens_total`, `ptx_completion_tokens_total`은 counter다. 완료 이벤트가 소비되어야 요청 수가 올라가며 usage가 있어야 토큰 수가 올라간다. `state`의 측정 실패는 null과 `telemetry_error`로 확인한다. 절전 판단에는 항상 별도의 새 측정값을 쓴다.

**로짓 처리 순서** — 네이티브 어댑터에서 필요한 EOS·문법 마스크 → `LogitsProcessor`에서 입력과 생성 이력에 repetition, 생성 이력에만 presence·frequency → bias → 지정 EOS 마스크 → 양의 온도일 때 나눗셈 → min_p → top_k → 점수 내림차순·동점 ID 오름차순 → top_p → 정규화와 추출 순이다. CPU 경로는 f64와 요청별 SplitMix64를 쓴다. 온도 0은 최고점을 선택하고 온도로 나누지 않은 필터 후 분포의 로그확률을 보고한다. 네이티브 경량 경로의 난수와 동일하다고 가정하지 않는다.

### 2.7 ptx-cli

직접 의존성은 `ptx-ffi`, `ptx-http`, `ptx-kv`, `ptx-text`, `ptx-weights`다. FSM의 모델 정보는 HTTP를 통해 가져온다. `llguidance`도 이 크레이트에 연결된다.

| 파일 | 핵심 심볼과 변경 책임 |
|---|---|
| [`crates/ptx-cli/src/main.rs`](../../crates/ptx-cli/src/main.rs) | `ptx-cli`의 `main` → `ptx_cli::run` |
| [`crates/ptx-cli/src/bin/ptx-serve.rs`](../../crates/ptx-cli/src/bin/ptx-serve.rs) | `ptx-serve`의 `main` → 동일한 `run` |
| [`crates/ptx-cli/src/lib.rs`](../../crates/ptx-cli/src/lib.rs) | `Cli`, `Command`, `run`, `Serve::serve`, `inspect`, `status`, `manifest_revision`. 네 명령, 엔진별 기동 제한과 `ControlPlane` 조립 |
| [`crates/ptx-cli/src/config.rs`](../../crates/ptx-cli/src/config.rs) | `EngineKind`, `SpecMode`, `WeightDtype`, `Serve::merged`/`resolve`, `EngineConfig::from_file`/`overlay`/`resolve`, `ResolvedConfig::validate`/`muse_context`/`config`. 감지·기본값·별칭·검증 |
| [`crates/ptx-cli/src/plan.rs`](../../crates/ptx-cli/src/plan.rs) | `plan`, `capacity`, `Capacity`, `KvPlan`, `CacheBytes`, `Vram`, `Weights`, `Sleep`. TP 분배, 고정 비용, Global 슬롯, 절전 RAM 추정 |
| [`crates/ptx-cli/src/worker.rs`](../../crates/ptx-cli/src/worker.rs) | 내부 `NativeModel::{prepare,run}`, `Worker<M>`, `Events`, `template`, `Output::{emit,finish}`. Qwen4·Muse의 스레드 귀속, 큐, 시작 승인과 출력 조립 |
| [`crates/ptx-cli/src/inkling2_backend.rs`](../../crates/ptx-cli/src/inkling2_backend.rs) | `InklingBackend`, `Generator`, `Model::run`/`decode`. 자체 명령 큐에서 tokenizer·engine·문법 factory 관리. 로드 시 기존 모델과 factory 제거 |
| [`crates/ptx-cli/src/inkling2_backend/output.rs`](../../crates/ptx-cli/src/inkling2_backend/output.rs) | 내부 `Output::record`/`push`/`finish`. Content 상태의 점수만 보류하고 UTF-8·stop 통과 바이트와 함께 공개. 버퍼 모드의 tool 인자를 다시 파싱 |
| [`crates/ptx-cli/src/inkling2_backend/structured.rs`](../../crates/ptx-cli/src/inkling2_backend/structured.rs) | 세 어댑터 공용 `JsonConstraint::new`/`with_tokens`/`mask`/`accept`. `TokTrie`, `ParserFactory`, `TopLevelGrammar`, 요청별 `Matcher`로 JSON 출력 제약 |
| [`crates/ptx-cli/src/inkling2_backend/tests.rs`](../../crates/ptx-cli/src/inkling2_backend/tests.rs) | 주입한 생성기로 한 번의 prefill, EOS·UTF-8 분리, 추론·도구, 취소와 전이, `schema_masks_invalid_logits_with_checkpoint_vocabulary` 등을 검증 |
| [`crates/ptx-cli/src/qwen4_backend.rs`](../../crates/ptx-cli/src/qwen4_backend.rs) | `Qwen4Backend::configured`, `NativeModel` 구현. TP2·PLE drop·7개 제안 검증, ChatML 렌더링, thinking 종료 이후 문법·점수 적용 |
| [`crates/ptx-cli/src/muse_glimmer_backend.rs`](../../crates/ptx-cli/src/muse_glimmer_backend.rs) | `MuseGlimmerBackend::configured`, `template`, `UserChannel::observe`, `NativeModel` 구현. 버전별 기본 sampling, 미디어 거부, ATEM user 본문 감지 |

**설정과 실행 경계** — `--engine auto`의 실제 패밀리 선택은 `config.rs`에서 하고 `lib.rs`에서 백엔드로 분기한다. TOML/JSON 필드는 `Option`이며 명시한 CLI가 우선한다. 각 출처 안에서 K/V 개별 → 공통 순으로 덮어쓴다. 파일의 기존 제안 수는 CLI가 방식을 바꾸거나 끄는 경우 재계산한다. 미지정 필드만 감지 결과와 기본값으로 채운다. `ResolvedConfig::validate`를 통과해도 `configured`나 `Engine::open`에서 거부될 수 있다.

**문법과 출력** — 모델당 tokenizer용 trie와 factory는 지연 생성하며 matcher는 요청마다 새로 만든다. `Chat::json_constraint`는 `json_object`와 `json_schema`에 적용한다. required/지명 도구가 있는 경우 제약을 생략하고, 비어 있지 않은 assistant 이어쓰기에는 오류를 낸다. Inkling은 필요 시 `MSG_MODEL → TEXT_START`를 고정한다. Qwen4는 `reasoning_ended` 이후, Muse는 `to=user`와 `MESSAGE`가 이어진 본문에만 마스크를 적용한다. Muse의 `reasoning_ended`는 도구 인계 신호이므로 user 본문 판정에 쓰지 않는다. `mask`는 선택 전, `accept`는 선택 후 한 번만 호출한다. stop과 logprobs는 최종적으로 보이는 `content` 바이트에 맞추며 stop 경계를 가로지르는 토큰 점수를 통째로 공개하지 않는다.

<a id="kernels"></a>
## 3. C ABI, CUDA와 AVX-512 커널 지도

### 3.1 바인딩·오류·메모리 계약

| 헤더 | 공개 경계 |
|---|---|
| [`kernels/include/ptx_kernels.h`](../../kernels/include/ptx_kernels.h) | ABI v1, `bs_runtime_t`, `bs_vmm_t`, `bs_graph_t`, `bs_tensor_t`, 정밀도·KV·attention·selector descriptor, stream·linear·collective·연산 함수 |
| [`kernels/include/inkling2.h`](../../kernels/include/inkling2.h) | `bs_inkling`, `InkTensor`, `InkInput`, `InkOutput`. `bs_inkling_create` → `bs_inkling_warm`/`bs_inkling_run` → `bs_inkling_destroy`. `bs_inkling_prefix`, `bs_inkling_kv_bytes`, `bs_inkling_suspend`는 각각 prefix 복사, target KV 크기, 절전/복귀(wake=0/1) |
| [`kernels/include/qwen4.h`](../../kernels/include/qwen4.h) | `bs_qwen4`, `Q4File`, `Q4Tensor`, `Q4Input`, `Q4Output`, `Q4Lookup`, `bs_q4_reader`. `bs_qwen4_create` → `bs_qwen4_upload` → `bs_qwen4_capture`/`bs_qwen4_run` → `bs_qwen4_sleep` 또는 `bs_qwen4_destroy` |
| [`kernels/include/muse_glimmer.h`](../../kernels/include/muse_glimmer.h) | `bs_muse_t`, `MuseTensor`, `MuseInput`, `MuseOutput`, `MuseMemory`. `bs_muse_create` → `bs_muse_upload` → `bs_muse_capture`/`bs_muse_run`, `bs_muse_memory`, `bs_muse_top20`, `bs_muse_fork`, `bs_muse_sleep`, `bs_muse_destroy` |

`extern "C"`와 Rust `#[repr(C)]` 양쪽에서 필드 순서·부호·폭·배열 길이를 맞춘다. `BS_ABI_VERSION=1`이며 `bs_abi_version`, `bs_tensor_size`, `bs_status_name`, `bs_validate_tensor`는 호스트에서 검사할 수 있다. 반환명은 정적 NUL 종료 문자열이다. 호출자가 해제하지 않는다. `bs_status_t`는 int32이고 `check`가 0 이외 값을 `Error`로 바꾼다. destroy, probe, 크기 반환 등은 개별 원형을 확인한다.

| 코드 | 의미와 첫 점검 |
|---|---|
| `BS_OK = 0` | 요청이 성공했다. 비동기 실행 오류는 해당 stream 동기화에서 확인한다. |
| `BS_INVALID_ARGUMENT = 1` | null, rank, shape, stride, 크기, 장치, 상태, ID와 페이지 범위를 점검 |
| `BS_UNSUPPORTED = 2` | 장치 기능, peer access, 지원 dtype과 레이아웃 확인 |
| `BS_OUT_OF_MEMORY = 3` | rank별 물리 매핑, 호스트 백업, 임시 버퍼와 고정 비용 분리 |
| `BS_CUDA_ERROR = 4` | 먼저 실패한 CUDA/Driver/Lt 작업과 직전 양쪽 stream의 실행 오류 확인 |

`bs_dtype_t`는 uint32다. 아래 숫자는 `kernels/include/ptx_kernels.h`와 `crates/ptx-ffi/src/lib.rs`를 함께 유지한다. KV의 `BS_KV_*` 1~7은 별도 번호 공간이다.

| 값 | 선형 연산의 ABI 상수 (값 순서) |
|---|---|
| 1~5 | `BS_DTYPE_BF16`, `BS_DTYPE_NVFP4`, `BS_DTYPE_MXFP4`, `BS_DTYPE_FP8_E4M3`, `BS_DTYPE_MXFP8` |
| 6~8 | `BS_DTYPE_Q8_0`, `BS_DTYPE_F16`, `BS_DTYPE_F32` |
| 9~12 | `BS_DTYPE_INT8_W8A8`, `BS_DTYPE_INT8_W8A16`, `BS_DTYPE_INT4_AWQ`, `BS_DTYPE_INT4_GPTQ` |
| 13~14 | `BS_DTYPE_Q4_0`, `BS_DTYPE_Q4_K` |

`bs_tensor_t`는 data·scales, `shape[4]`, bytes, rank, dtype, device, block_elements 순이다. 크기 72 B, 정렬 8 B, shape/bytes/dtype/block_elements offset은 각각 16/48/60/68이다. `bs_kv_config_t` 20 B, `bs_kv_cache_t` 72 B, `bs_nvfp4_scales_t`와 `bs_int4_scales_t` 각 24 B다. `kernels/src/runtime.cu`의 `static_assert`와 Rust `status_names_and_layout`, `host_abi_matches`를 함께 갱신한다.

- `bs_validate_tensor`는 descriptor의 구조만 검사한다. 실제 주소의 소유권, 포맷별 필요한 전체 바이트, 유효한 물리 페이지와 scale 값은 호출자가 검증한다. `X[M,K] × W[N,K]ᵀ → Y[M,N]`이며 shape는 압축 이전의 논리 원소 수, bytes는 저장 바이트다.
- 일반 data는 빌린 device 포인터다. NVFP4 및 AWQ/GPTQ의 scales는 **호스트 descriptor**를 가리키며 그 안의 배열은 device에 있다. `bs_kv_cache_t` 안의 data/table/error도 device 포인터다. optional error를 0으로 초기화하고 동기화 뒤 확인한다. 비유한 값이나 scale overflow가 보고된 KV 쓰기는 폐기한다.
- `bs_runtime_create`에 rank 순서로 장치를 주고 `bs_stream_create`, `bs_alloc` 또는 `bs_vmm_reserve`로 자식을 만든다. `bs_memcpy`는 blocking UVA 복사이므로 선행 연산을 비운다. 마지막 양쪽 stream 완료 후 graph → buffer/VMM → stream → runtime 순으로 정리한다. 모델 핸들에 속한 내부 arena를 외부에서 `bs_free`하지 않는다.
- `bs_inkling_create` 동안에만 이름과 열린 파일 descriptor를 빌린다. 다른 두 엔진은 동기 upload가 끝날 때까지 source 매핑을 빌린다. `bs_q4_reader_start`가 빌린 fd는 `bs_q4_reader_destroy`까지 유지한다. Rust Drop과 C destroy의 소유자를 하나로 고정한다. 모델별 `run`은 외부에서 직렬화하고, 호출이 끝나기 전 입력·출력·callback 포인터가 이동하거나 해제되지 않게 한다.

### 3.2 공유 런타임과 통신

| 파일 | 찾을 심볼과 책임 |
|---|---|
| [`kernels/src/common.cuh`](../../kernels/src/common.cuh) | `status`, `select_stream`, `tensor`, `ScratchArena`, `model_scratch`, `warp_sum`/`warp_max`. 검증, 변환, reduction, 모델용 고정 임시 영역과 단독 호출용 stream-ordered 할당 구분 |
| [`kernels/src/runtime.cu`](../../kernels/src/runtime.cu) | `init`, `bs_runtime_create`/`bs_runtime_destroy`, `bs_stream_create`/`bs_stream_sync`/`bs_stream_destroy`, `bs_alloc`/`bs_free`/`bs_memcpy`, `bs_graph_begin`/`bs_graph_end`/`bs_graph_launch`/`bs_graph_destroy`. 장치별 Lt와 signal, relaxed capture |
| [`kernels/src/uva_p2p.cu`](../../kernels/src/uva_p2p.cu) | `bs_uva_enable_peer_access`, `rendezvous`, `all_reduce`, `bs_all_reduce_sum`, `push_reduce`, `ink_reduce`, `Rank::finish_row`. 양방향 접근, 시스템 범위 신호와 BF16 합산 |
| [`kernels/src/vmm_sleep.cu`](../../kernels/src/vmm_sleep.cu) | `bs_vmm::map`/`unmap`/`drain`, `bs_vmm_reserve`/`bs_vmm_address`/`bs_vmm_sleep`/`bs_vmm_restore`/`bs_vmm_release`. 물리 매핑과 예약 주소 수명을 분리 |

### 3.3 선형 연산, 양자화, KV, attention, selector

| 파일 | 찾을 심볼과 책임 |
|---|---|
| [`kernels/src/mma.cuh`](../../kernels/src/mma.cuh) | `fp4_pair`와 `mma`. E2M1 pair 변환, NVFP4·MXFP4 block scale MMA와 BF16·E4M3 MMA의 레지스터 계약 |
| [`kernels/src/matmul.cuh`](../../kernels/src/matmul.cuh) | `Rank::matmul`. cuBLASLt transpose, BF16/FP8 입출력, tile·stage·split-K와 reduction 방법, 사전 확보한 scratch |
| [`kernels/src/linear.cuh`](../../kernels/src/linear.cuh) | `grouped_linear`, `dense_decode`, `linear_int` 원형과 `situ_value`, `route_row`. 전문가 슬롯 fan-out과 routing 계산 |
| [`kernels/src/linear_quant.cu`](../../kernels/src/linear_quant.cu) | `bs_quantize`, `quant_linear`, `dense_prefill`, `dense_decode`, `grouped_linear`, `bs_linear_dispatch`, `bs_gemv`/`bs_gemm`. FP4·FP8 activation packing, warp/tiled 경로, BF16 Lt 분기 |
| [`kernels/src/linear_int.cu`](../../kernels/src/linear_int.cu) | `linear_int`, `weight`, `dynamic_int8`, `packed_weight`, `project`. W8A8/W8A16, AWQ/GPTQ와 GGUF Q8_0/Q4_0/Q4_K, F16/F32 경로 |
| [`kernels/src/repack.cuh`](../../kernels/src/repack.cuh) | `pack_tiles`, `pack_mx`, `pack_scales`, `pack_weights`, `pack_decode`. Inkling 가중치를 MMA A operand 순서로 재배치하고 복귀 시 decode 배치 재구축 |
| [`kernels/src/kv_compress.cuh`](../../kernels/src/kv_compress.cuh) | `split_kv::Side`, `Layout::init`/`offset`/`physical`, `valid`, `integer_group`, `encode`. 페이지·그룹 주소, 포맷별 해석, extrema와 오류 전달 |
| [`kernels/src/kv_compress.cu`](../../kernels/src/kv_compress.cu) | `bs_kv_append` → `append_kv`. BF16 또는 F32 K/V를 검증한 물리 페이지의 지정 head 구간에 기록 |
| [`kernels/src/paged_attn.cu`](../../kernels/src/paged_attn.cu) | `bs_attention`, `bs_paged_attention`, `bs_target_attention`, `bs_draft_store`, `bs_draft_attention`. 일반 GQA·split cache·Inkling 상대 위치·draft 임시 K/V와 online softmax 병합 |
| [`kernels/src/attention_tile.cuh`](../../kernels/src/attention_tile.cuh) | `attend`, `multiply`, `rel_pair`, `fast_ex2`. 16개 key와 출력 채널 tile, 확률을 V에 곱하기 전 BF16 반올림 |
| [`kernels/src/selector.cu`](../../kernels/src/selector.cu) | `bs_select`, `bs_top16_shard`, `bs_select_tp`, `ink_select`, `walk`. 패딩을 제외한 어휘 분할별 top-16 병합, 조건부 후보·제안과 검증용 점수 보존 |
| [`kernels/src/selector_rng.cuh`](../../kernels/src/selector_rng.cuh) | `mix`, `gumbel`. seed·위치·ID 기반 selector 난수. 호스트 재현 시 같은 키와 산술 순서 확인 |
| [`kernels/src/narrow.cuh`](../../kernels/src/narrow.cuh) | `narrow`. router·tap·controller의 좁은 출력에서 K 구간을 정해진 순서로 합산 |
| [`kernels/src/mix.cuh`](../../kernels/src/mix.cuh) | `mix_impl`, `mix_row`, `controller_mix`, `target_norm`. Inkling 작은 행의 2048+256 채널 reduction과 cross-pass 혼합 |

### 3.4 Inkling-2-Mini

`kernels/src/visit.cu`의 `Rank::forward`가 물리 24개 층을 48번 방문한다. 0~5를 한 번, 6~17을 세 번, 18~23을 한 번 실행한다. 가중치는 물리 층으로 찾고 네 convolution 이력과 KV는 **논리 방문별**로 분리한다. Global 8회, SWA 40회이며 GPU당 방문별 KV head는 4개다.

| 파일 | 찾을 심볼과 책임 |
|---|---|
| [`kernels/src/engine.cuh`](../../kernels/src/engine.cuh) | `ink::Rank`, `Cache`, `Arena`, `Work`, `WeightPrefetch`. H=2304, MaxRows=64, Swa=1088, DraftRing=2112, ConvRing=67과 실행 플래그 |
| [`kernels/src/model.cu`](../../kernels/src/model.cu) | `bs_inkling`, `Rank::allocate`/`upload`/`measure`/`quant`/`execute`/`suspend`. 파일 cursor와 pinned slab, rank 실행, shape별 그래프, `bs_inkling_prefix` 저장·복구 |
| [`kernels/src/visit.cu`](../../kernels/src/visit.cu) | `Rank::forward`/`attention`/`moe`, `store_kv`, `conv`, `update`. 방문 순서, cross-pass bank 교환, SWA·Global 분기와 이력 반영 |
| [`kernels/src/inkling_ops.cu`](../../kernels/src/inkling_ops.cu) | `bs_rms_norm`, `bs_rope`, `bs_softcap`, `bs_embedding`, `bs_residual_start`/`bs_residual_finish`, `bs_attn_res`, `bs_loop_controller`, `bs_short_conv`/`bs_history_commit`, `bs_draft_conv`, `bs_swiglu` |
| [`kernels/src/moe_fused.cu`](../../kernels/src/moe_fused.cu) | `bs_route`, `bs_situ`, `bs_moe`, `group_experts`, `combine`. 전역 top-8의 로컬 슬롯 계산과 결합 |
| [`kernels/src/expert_tiles.cuh`](../../kernels/src/expert_tiles.cuh) | `single_experts`, `compact_experts`, `sum_local`. 한 행 또는 최대 64×8 경로를 원 슬롯 번호 보존 상태로 압축 |
| [`kernels/src/projection.cu`](../../kernels/src/projection.cu) | `Rank::qkv_projection`/`controllers`/`head`, `project_taps`, `project_low`. QKV 배치, 저차원 projection, 어휘 분할과 최적 후보 |
| [`kernels/src/dflash2.cu`](../../kernels/src/dflash2.cu) | `Rank::linear`/`context`/`draft`, `unpack`, `proposals_only`. target tap으로 draft context 갱신, QKV·RoPE·양방향 draft와 selector 연결 |

`crates/ptx-ffi/src/inkling2/loader.rs`의 `Layout::draft`는 BF16 체크포인트를 읽고 일부 행렬을 온라인 FP8 변환 대상으로 지정한다. `model.cu`의 `Rank::measure`와 `Rank::quant`에서 채널별 scale을 계산한다. CLI `--draft-quantization bf16`만 보고 모든 연산의 저장 dtype을 단정하지 않는다.

`InkInput`에는 64행의 position·ID·sequence·base가 있다. `batch × width ≤ 64`, Spec이면 width 8이다. `InkOutput`은 best 64개, 제안 56개, 후보와 점수 각 896개다. `Last`이면 `heads(flags)`개 행, 그 외에는 배치×폭만큼의 행이 필요하다. 각 로짓 행은 유효 어휘 200058개다. `NoHead` 경로에서 출력 버퍼를 해석하지 않는다.

### 3.5 Qwen4-35B-A3B

`q4::Rank::forward`는 총 40층에서 `l % 4 == 3`인 10층을 QSA로, 나머지 30층을 GDN으로 실행한다. 0부터 세는 `l=1`에서 Engram이 합류한다. DFlash2용 tap은 20·24·28·32·36층이다. 각 attention과 MoE 뒤 양쪽 rank가 reduce에 참여한다.

| 파일 | 찾을 심볼과 책임 |
|---|---|
| [`kernels/src/qwen4.cuh`](../../kernels/src/qwen4.cuh) | `q4::Step`, `Cache`, `Work`, `Rank`. H=2048, Rows=64, Ring=128. 절대 위치와 physical prefill 행, main/index/raw·GDN·draft 상태 크기 |
| [`kernels/src/qwen4_reader.cuh`](../../kernels/src/qwen4_reader.cuh) | `bs_q4_reader`의 `Task`/`Batch`/`Slot`. 16 MiB 블록, 96칸, 12개 worker의 제한된 파일 읽기. 두 rank가 같은 블록을 소비할 때까지 유지하고 Engram과 보조 MTP를 제외 |
| [`kernels/src/qwen4_linear.cu`](../../kernels/src/qwen4_linear.cu) | `Rank::pack`/`linear`, `pack_words`, `pack_sf`, `dense`, `small_router`, `batched`. BF16·FP8·FP4 tile, router의 FP32 부분합과 배치별 K 누산 순서 |
| [`kernels/src/qwen4_moe.cu`](../../kernels/src/qwen4_moe.cu) | `route`, `group_routes`, `quant4`, `routed`, `finish_moe`, `Rank::moe`. 256개 전문가 중 top-8과 shared expert. 각 rank가 각 전문가의 절반을 갖는다. |
| [`kernels/src/qwen4_model.cu`](../../kernels/src/qwen4_model.cu) | `bs_qwen4_run`, `Rank::allocate`/`forward`/`run`/`clear_graphs`. 업로드, 두 구간의 그래프와 PLE 콜백, 어휘 124160개씩 양쪽 후보 병합, VMM teardown |
| [`kernels/src/qwen4_dflash2.cu`](../../kernels/src/qwen4_dflash2.cu) | `Rank::context`/`propose`, `grouped_conv`, `swa`, `selector`. 8토큰 경계를 넘지 않는 convolution, BF16 draft context와 7개 제안 |
| [`kernels/src/gdn.cu`](../../kernels/src/gdn.cu) | `causal_conv`, `delta`, `solve`, `apply_chunk`, `gated_norm`, `Rank::gdn`. 순환 상태와 prefill chunk 갱신, 같은 step의 tap은 불변 GEMM 결과에서 읽음 |
| [`kernels/src/hyperconnection.cuh`](../../kernels/src/hyperconnection.cuh) | `hyperconnection::normalize`, `write_norm`, `read` 원형. [token, stream, 2048] 레이아웃, 저차원 믹서 256과 injection 계약 |
| [`kernels/src/hyperconnection.cu`](../../kernels/src/hyperconnection.cu) | `Rank::hc`, `Rank::engram`, `ple_gate`, `ple_conv`. 4-stream residual·norm·mixing, Engram 게이트와 convolution |
| [`kernels/src/sparse_indexer.cu`](../../kernels/src/sparse_indexer.cu) | `index_prepare`, `sparse_indexer::score`/`select`, `fp8_partial`/`merge_splits`, `attention`, `Rank::qsa`. 네 key 단위 그룹과 미완성 꼬리, 최대 512개 그룹 선택, split KV 경로 |

`crates/ptx-ffi/src/qwen4/loader.rs`의 `Layout::plan`은 `lm_head.weight`와 여러 dense projection에 `fp8=true`를 넘긴다. 원본 dtype 검사는 BF16이지만 업로드 시 `qwen4_model.cu`의 `quant_row` 또는 `bs_quantize`로 E4M3을 만든다. `qwen4_linear.cu`의 `Rank::linear`는 `weight.scale` 유무로 연산을 선택한다. 과거 벤치마크의 정밀도 설명과 현재 실행 경로를 구별한다.

`Q4_PREFILL=1`, `Q4_CONTEXT=2`, `Q4_PROPOSE=4`, `Q4_NO_HEAD=8`이다. prefill은 batch 1, decode는 폭 1 또는 draft를 할당한 경우 8이다. proposal은 폭 8, 단독 플래그, 별도 logits 없이 호출한다. `pos + width ≥ 2052`이면 내부 Long 경로로 전환한다. Qwen4의 논리 head_dim은 256이지만 rank의 256채널 KV head를 128채널 두 조각으로 저장한다. `qwen4_model.cu`의 `r.cache.kv.init(kv, 2)`와 `sparse_indexer.cu`의 `prepare`가 그 경계다. `bs_kv_config_t::try_from`은 128로 검증하므로 계획 단계에서 통과한 group 256은 실행할 수 없다. raw ring을 별도 유지해야 거절로 인해 마지막 네 토큰 그룹이 다시 열려도 올바르게 계산된다.

일반 step에서 두 GPU가 layer 0을 실행하는 동안 CPU의 `Q4Lookup`이 `batch × width × 2048` BF16을 pinned 버퍼에 쓴다. `gather`는 요청별 history를 복제하고 panic을 오류로 바꾼다. 실패하면 양쪽 stream을 비운다. PLE 주소를 graph에 캡처하지 않는다. 프리필 변형이 무한히 늘지 않도록 `qwen4_model.cu`에서 rank 0의 graph map이 48개 이상이면 새 prefill key의 캡처를 제한한다.

### 3.6 Muse-Glimmer 1.0과 1.5

`muse::Rank`는 52층, H=6656, head_dim=128, TP당 Q 폭 2048·MLP 폭 9984다. `layer % 4 == 3`이면 Global NoPE, 아니면 SWA다. `Window=2048`과 `DenseLimit=8192`는 각각 모델의 창과 attention 구현 선택 경계다.

| 파일 | 찾을 심볼과 책임 |
|---|---|
| [`kernels/src/muse_glimmer.cuh`](../../kernels/src/muse_glimmer.cuh) | `Matrix`, `Layer`, `Draft`, `Step`, `Cache`, `Work`, `Rank`, `Span`, `post_tile`. slot·ring·batch 레이아웃과 peer inbox 교대 |
| [`kernels/src/muse_glimmer.cu`](../../kernels/src/muse_glimmer.cu) | `Rank::lookup`/`join`/`forward`, `sandwich`, `normalize`, `select`, `rank_top20`. embedding·norm·P2P 교환, 층 순회, softcap과 후보 |
| [`kernels/src/muse_glimmer_loader.cu`](../../kernels/src/muse_glimmer_loader.cu) | `weights`, `state`, `upload_pair`, `Rank::allocate`/`validate`, `inspect`. 논리 slot 바인딩, 코드·scale 검증과 양쪽 지문, KV·draft·임시 공간 배치 |
| [`kernels/src/muse_glimmer_linear.cu`](../../kernels/src/muse_glimmer_linear.cu) | `Rank::pack`/`project`/`output_projection`/`mlp`/`lm_head`, `pack_scales`, `restore`, `nv_quant`, `mx_quant`. NVFP4/MXFP8 projection과 QAT MLP scale 압축 |
| [`kernels/src/muse_glimmer_a16.cu`](../../kernels/src/muse_glimmer_a16.cu) | `pack_a16`, `unpack`, `fragments`, `Rank::w4a16`. E2M1과 scale로 BF16 HMMA operand 재구성, 최종 FP32 multiplier 반올림 보존 |
| [`kernels/src/muse_glimmer_attention.cu`](../../kernels/src/muse_glimmer_attention.cu) | `rotate_store`, `causal_tile`, `paged_attention`, `output_gate`, `Rank::attention`/`draft_gqa`. Global·SWA 저장, 길이별 attention, draft GQA |
| [`kernels/src/muse_glimmer_model.cu`](../../kernels/src/muse_glimmer_model.cu) | `bs_muse_run`/`bs_muse_capture`/`bs_muse_fork`/`bs_muse_top20`, `Rank::clear`. batch와 pitch에 맞는 graph 교체, prefix 복제와 sleep |
| [`kernels/src/muse_glimmer_dflash.cu`](../../kernels/src/muse_glimmer_dflash.cu) | `Rank::context`/`propose`, `conv`, `gather_draft`, `draft_prob`, `walk`. target tap, 5층 draft와 top-16 조건부 후보, 길이 16 블록 |

`MUSE_ROWS=256`, `MUSE_BATCH=8`, `MUSE_VOCAB=202048`이다. `bs_muse_run`의 mode 0은 일반 실행, 1은 draft용 context를 기록하는 실행, 2는 16행 제안·검증, 3은 QAT의 causal 입력별 scoring이다. 현재 구현은 mode 2·3 모두 width 16과 output을 요구한다. mode 0·1은 batch 1 또는 width 1이다. 1.0 최대 폭은 128, QAT는 256이다. `pitch`는 양수이고 각 `pos + width` 이상이며 할당 길이 이하여야 한다. 한 배치의 `seq`는 중복될 수 없다. logits를 읽으면 출력 행 수×202048개의 float 공간이 필요하다.

### 3.7 독립 AVX-512 CPU 오프로드

| 파일 | 찾을 심볼과 책임 |
|---|---|
| [`cpu_kernels/include/ptx_cpu_kernels.h`](../../cpu_kernels/include/ptx_cpu_kernels.h) | `BS_CPU_ABI_VERSION=1`, `bs_cpu_pool`, `bs_cpu_experts`, `bs_expert_lru`, `bs_cpu_gguf_tensor`, `bs_expert_plan`과 별도 `BS_CPU_*` 상태 코드. Linux x86-64, CUDA 의존성 없음 |
| [`cpu_kernels/src/moe.cpp`](../../cpu_kernels/src/moe.cpp) | `bs_cpu_ram_read`/`bs_cpu_ram_check`, `bs_cpu_experts_load`/`bs_cpu_experts_pack_rank`, `bs_cpu_moe_top10`, `bs_cpu_moe_mxfp4_forward`. `dot_vnni`/`dot_bf16`, FP64 fallback, thread pool과 작업 분할 |
| [`cpu_kernels/src/lru.cpp`](../../cpu_kernels/src/lru.cpp) | `bs_expert_lru_lookup_and_plan`, `bs_expert_lru_plan_promotions`, `bs_expert_lru_commit_evict`, `bs_expert_lru_release`, `bs_expert_lru_reset`. 양쪽 shard를 한 슬롯으로 관리하고 generation으로 늦게 도착한 완료를 거부 |
| [`cpu_kernels/Makefile`](../../cpu_kernels/Makefile) | C++20, `-march=znver4`, AVX-512F/BW/DQ/VL/VNNI/BF16, pthread와 `libptx_cpu_kernels.a`. `test`, `audit`, `bench`, `check`. 출력 디렉터리가 고정되어 있으므로 실행 환경을 먼저 확인 |

1. GGUF v3의 두 전문가 행렬을 독립 해석한다. `type=39`는 MXFP4다. offset은 shard 내 절대 바이트이며 `ne`는 파일 순서다. `bs_cpu_ram_check`는 여유 확인만 하므로 실제 load가 loader lock 안에서 다시 검사한다. 선택 범위만 `MAP_ANONYMOUS`에 읽어 들인다. scale 코드 255는 로드 오류다.
2. latent 768, FFN 4096, 전문가 512, top-10, batch 1~8이다. `bs_cpu_pool_create`의 threads=0은 허용된 하드웨어 스레드 중 최대 12개를 선택한다. AUTO는 VNNI, BF16은 별도 경로다. GPU hit에는 `BS_CPU_SKIP`을 넣고 CPU는 miss의 부분합만 계산한다. `bs_cpu_forward_stats`의 fallback과 quantization 범위를 점검한다.
3. LRU 자체는 VRAM을 할당하지 않는다. 요청 step은 감소할 수 없다. hit lease를 잡고 miss는 그 step에 CPU에서 실행한다. 승격 대상으로 뽑힌 경우 `bs_cpu_experts_pack_rank`로 각 절반을 준비해 양쪽 업로드가 종료된 뒤 완료 mask 3으로만 게시한다. 다른 유효한 mask는 취소다. 두 rank의 읽기 완료 후 lease를 한 번 해제한다.
4. 모델 교체·절전에서는 reader와 DMA를 모두 비운 후 LRU를 reset하고 `bs_cpu_experts_free`로 익명 페이지를 해제한다. 복귀 시 다시 로드한다. `make -C cpu_kernels check`의 CPU audit는 BF16/VNNI 각 1·2·4행 총 6개 dot 구현의 명령 개수와 stack 참조를 검사한다.

<a id="invariants"></a>
## 4. 핵심 불변식과 실무 함정

### 4.1 릴리스 SASS에서 STL과 LDL은 각각 0

[검증 보고서](../2026-12-20-ptx-serve-report.md)의 기준선은 `sm_120a` 함수 288개 전부 `STL=0`, `LDL=0`이다. `kernels/tests/audit_sass.py`는 실제 전달한 아카이브에 `cuobjdump --dump-sass`를 실행한다. `Function` 경계로 나누고 `c++filt`로 심볼을 풀어 각 본문의 독립 명령어 `STL`, `LDL`을 센다. 한 건이라도 있거나 함수가 없으면 실패한다. 전체 이미지의 NVFP4·MXFP4 OMMA, E4M3 QMMA, BF16·FP16 HMMA, INT8 IDP 및 시스템 범위 LDG/STG도 확인한다.

- 288은 측정 시점의 개수다. 스크립트가 정확히 288을 강제하지 않는다. 새 함수 추가 뒤 실제 총수와 변화를 기록하고 사라진 인스턴스도 확인한다.
- `-Xptxas=-warn-spills`만으로 합격을 판정하지 않는다. 실패하면 해당 템플릿의 큰 로컬 배열, 동적 인덱스, 과도한 unroll, 동시에 살아 있는 accumulator와 느린 수학 함수 경로를 먼저 찾는다. work tile을 줄이거나 수명을 나눈 뒤 같은 release 아카이브를 다시 감사한다. 연산 순서가 바뀌면 로짓을 다시 검증한다.
- `build.rs`는 직속 `*.cu`를 모두 컴파일한다. 벤치 전용 파일이나 이전 구현의 복사본을 `kernels/src`에 넣으면 중복 심볼·원치 않는 SASS가 생길 수 있다. `.cuh`는 포함된 translation unit에서만 컴파일된다. 빌드 스크립트는 이전 archive를 지우고 다시 묶지만 서로 다른 Cargo 출력 디렉터리의 오래된 파일까지 정리하지 않는다.

### 4.2 한 프로세스, 두 GPU, 고정된 통신 순서

1. `kernels/src/runtime.cu`의 `init`은 각 rank에서 `cudaDeviceCanAccessPeer` 확인과 `cudaDeviceEnablePeerAccess`를 수행하도록 `bs_uva_enable_peer_access`를 호출한다. peer 접근은 프로세스 내 primary context가 공유하므로 한 runtime을 없앨 때 임의로 끄지 않는다. 일반 `Runtime::new`는 1~2장을 받지만 네이티브 백엔드는 TP=2다.
2. `bs_all_reduce_sum`은 동일 shape와 BF16, rank 순서의 장치, 16바이트 정렬, 양쪽 stream의 일치하는 유효 capture 상태를 요구한다. 원소 수 12288 이하와 초과에서 별도 경로를 탄다. runtime당 한 쌍의 stream에 collective를 직렬화한다.
3. `rendezvous`는 peer에 `st.release.sys.global.u32`로 게시하고 자기 신호를 `ld.acquire.sys.global.u32`로 읽는다. 이 epoch는 GPU 신호용이며 FSM epoch와 독립이다. 5초 내 상대가 도달하지 않으면 trap이다. 한 rank에만 early return을 넣거나 peer의 읽기가 끝나기 전에 inbox를 재사용하면 안 된다.
4. 공통 collective를 캡처할 때는 **양쪽 stream에서 capture를 먼저 시작**한다. replay도 **양쪽 graph를 모두 launch한 다음** 어느 한쪽을 sync한다. `Runtime::capture_all_reduce_bf16`과 `AllReduceGraph::replay`가 참조다. eager 실행에서도 한쪽 host enqueue가 막히면 상대 제출이 불가능하므로 모델별 병렬 제출 방식을 보존한다.
5. 캡처 영역에는 host sync·blocking copy·파일 조회를 넣지 않는다. 입력·위치·출력·signal·scratch의 VA를 고정하고, 미리 마련한 staging에 새 내용을 써서 replay한다. 캡처 뒤 바뀌는 길이·pitch·flags는 그래프 키에 반영하거나 device 입력에서 읽는다. 직접 `CudaGraph::launch`를 호출할 때 캡처된 raw pointer의 유효성은 호출자 책임이다.

### 4.3 절전에서 보존할 것과 버릴 것

`bs_vmm_reserve`는 최소 할당 단위로 올림해 `cuMemAddressReserve`를 한 번 수행한다. `cuMemCreate → cuMemMap → cuMemRelease → cuMemSetAccess`로 같은 VA의 물리 저장소와 양쪽 장치 접근권을 설정한다. `cuMemRelease` 뒤에도 mapping이 참조를 갖는다. `bs_vmm_sleep`은 양쪽 장치를 비운 뒤 host가 있으면 요청한 길이만큼 DtoH하고 `cuMemUnmap`한다. `bs_vmm_restore`는 같은 VA에 다시 매핑하고 HtoD 또는 0 초기화를 수행한다. 최종 `bs_vmm_release`에서만 정상 예약 수명을 끝내고 `cuMemAddressFree`한다. 복사 크기는 반올림 전 요청 바이트와 정확히 같아야 한다.

| 엔진 | Sleep | Wake |
|---|---|---|
| Inkling | `Engine::sleep`에서 Host L2와 arena를 비우고 파일 cache 회수를 요청한다. `Rank::suspend`에서 state를 버리고 `cudaDeviceGraphMemTrim` 후 model을 호스트에 백업한다. | `bs_inkling_suspend`의 wake 분기가 model과 빈 state를 복구하고 두 주소를 확인한다. `pack_decode`로 필요한 값을 다시 만들며 기존 그래프를 유지한다. |
| Qwen4 | `Ple::drop_pages`와 매핑 해제 후 `bs_qwen4_sleep`이 graph를 정리하고 state·model을 백업 없이 unmap한다. | `revision` 비교 후 `Layout::open`, `bs_qwen4_upload`의 wake 분기, PLE 재매핑, 필요 시 재캡처한다. |
| Muse | `bs_muse_sleep`에서 이전 점수 행을 무효화하고 그래프를 지운 뒤 두 영역을 폐기한다. | 원본과 assistant 리비전 확인, `bs_muse_upload`의 wake 분기, `Allocation` 동일성 검사와 그래프 재캡처를 거친다. |

최악 RAM은 모델 백업만으로 결정되지 않는다. 파일 캐시, 임시 버퍼, 다른 프로세스를 포함한다. `max_sleep_ram_gb`는 1~28 사이에서만 선택한다. 절전 완료를 승인하기 전에 GPU별 ≤1,024 MiB와 cgroup ≤28 GiB를 모두 측정한다. 기존 요청을 이어서 실행하는 절차는 없다. 재현성 검증은 동일한 새 입력을 다시 프리필해 수행한다.

### 4.4 작은 M, 큰 M과 양자화 반올림

- **대표 경로**는 M≤16의 자체 GEMV/MMA와 M≥32의 BF16 prefill cuBLASLt다. 실제 `kernels/src/linear_quant.cu`의 `bs_linear_dispatch`에서 BF16은 **`m > 16 && n != 128`**일 때 `dense_prefill`을 호출한다. 따라서 17~31행도 해당하며 N=128은 예외다. 두 공개 함수 `bs_gemv`·`bs_gemm` 모두 이 분기로 합쳐진다.
- 정렬·shape 조건을 만족하는 F16은 전용 tile, 확장 형식은 `linear_int`, NVFP4·MXFP4·MXFP8·FP8은 `quant_linear` 등으로 분기한다. `linear_int.cu`의 launch는 M=1, 2~16, 그 이상에 각각 1·4·8행 tile을 쓴다. Qwen4의 `Rank::linear`, Muse의 `Rank::w4a16`과 `Rank::project`도 자체 분기가 있다. 새 최적화는 M=1, 8, 16, 17, 31, 32와 router 출력을 따로 비교한다.
- **Muse 1.5의 5비트 무손실 delta**는 `muse_glimmer_linear.cu`의 `Rank::pack`과 `pack_scales`에서 MLP의 gate/up 및 down scale에 적용한다. K64 tile 8개 단위의 byte 최댓값과 최솟값 차이가 32 미만이면 최솟값을 빼고 tile 0~4의 하위 5비트에 자체 값, 상위 3비트에 tile 5~7의 값을 분산한다. 뒤 세 tile은 prefill용으로 직접 접근 가능하다. `restore`가 mask와 bias로 되돌린다. 범위가 32 이상이거나 짧은 K 꼬리이면 bias 0과 전 비트 mask로 원값을 쓴다. 반올림으로 5비트에 맞추면 무손실 조건을 깨뜨린다.
- **TP=2 분할**은 저장된 `W[N,K]`를 기준으로 한다. `Split::Column`은 출력 N을 반으로, `Split::Row`는 입력 K를 반으로 나눠 부분 출력을 합친다. 결합 projection은 각 구성 요소의 head·그룹 경계를 따른다. `Split::Rep`인 norm과 F32 상수는 양쪽에 복제한다. Muse의 `weight_scale_2`와 `input_scale`은 scalar 또는 [1] 여부까지 일치시킨다. 동적 row scale은 원래 전체 행의 최대값이 필요할 수 있다. Inkling의 `peer_max`와 Qwen4의 `quant_row`를 대조한다.
- **QAT KV**는 Global 13층에 unit global scale 1.0, 16원소당 E4M3FN scale 하나와 FP4 8 B를 쓴다. SWA 39층은 BF16을 기준으로 한다. W4A16 가중치나 MLP의 보정된 activation scale을 KV에 재사용하지 않는다. `KvCompressionConfig::sliding`의 상속 규칙은 2.3절과 같다. 명시적으로 다른 정책을 고르면 별도의 품질 검증이 필요하다.

### 4.5 장애를 좁히는 순서

| 관찰 | 분리 실험과 첫 확인점 |
|---|---|
| 첫 토큰부터 다름 | 렌더링한 ID 배열·개수, BOS·generation prefix·날짜를 먼저 대조한다. 일치하면 같은 ID로 `forward`를 호출해 top-20, rank 경계, scale과 projection 순서를 비교한다. |
| 몇 step 뒤부터 다름 | 정답 이력을 넣는 teacher forcing과 자유 생성을 분리한다. 첫 불일치 전후의 절대 위치, clip·softcap·BF16 경계, table, recurrent state를 본다. OFF로 재현 후 draft만 켠다. |
| 긴 입력·거절 뒤에만 오차 | 페이지 마지막·다음 첫 토큰, SWA wrap, Qwen4 2052 경계와 부분 그룹, Muse 8192/8193을 비교한다. 재사용한 미수락 행과 잘못 복제된 prefix를 확인한다. |
| 그래프에서만 오류 | `--no-enable-cudagraph`로 비교한다. Inkling에서는 `InklingBackend::configured`의 사전 capture만 생략하고 `Rank::execute`가 다시 지연 캡처할 수 있다. shape key·VA·양쪽 제출을 직접 확인한다. |
| Qwen4 첫 패스만 느림 | PLE 19.07 GiB 매핑의 cold page fault와 warm lookup을 분리한다. 동일 입력 2회와 절전 후 첫 회를 비교하고 `crates/ptx-text/tests/ple.rs`의 `real_lookup_discard_and_refault`로 검증한다. |
| 생성은 끝났는데 Draining이 지속됨 | `active_requests`, 닫히지 않은 SSE body, 이벤트 backpressure와 워커 내부 동기 호출을 본다. `crates/ptx-http/tests/control.rs` 및 `crates/ptx-http/src/chat.rs`의 취소 테스트로 재현한다. |
| 계획은 통과하고 할당이 실패함 | `capacity`에서 제외한 context·workspace·GDN·일부 draft와 여유 VRAM을 확인한다. Inkling `Cache`의 SWA ring은 1024+64, 일반 planner는 부분 페이지 여유만 잡는다. Qwen4는 실행 시 planner 한도를 강제하지 않는다. |

<a id="patch"></a>
## 5. 단계별 확장·패치 플레이북

각 단계가 끝날 때 **같은 입력을 다음 경계로 넘겨 비교할 수 있는 증거**를 남긴다. 진단 순서는 헤더와 ID → 단일 rank 수치 → TP 결합 → 생성 이력 → HTTP 응답 → 절전 복귀다. 바꾼 적 없는 모델도 공용 코드가 바뀌면 회귀 대상에 넣는다.

### A. 신규 모델 패밀리 추가

1. **기준 입력을 고정한다.** 배포본의 인덱스·설정·tokenizer·assistant 리비전과 출력 관례를 기록한다. 층마다 물리 번호, 방문 횟수, head 수, head_dim, window, norm 위치, RoPE, scale shape, EOS, 어휘 패딩, 반복 상태를 표로 만든다. 임의 문자열과 제어 토큰이 섞인 프롬프트, 도구, 한글, 긴 입력을 준비한다.
2. **`ptx-weights`부터 조사 가능하게 한다.** `crates/ptx-weights/src/detect.rs`의 `ModelFamily`, `family`, `auto_detect_model`, `inventory` 및 필요한 recipe 분기를 확장한다. 일반 Dense/MoE fallback보다 구체적인 판별을 먼저 둔다. 실제 저장 dtype과 설정상 quantization을 대조하고 보조·vision·PLE payload를 분리한다. `crates/ptx-weights/tests/formats.rs`에는 가짜 헤더의 정상·충돌·누락 사례를, `crates/ptx-weights/tests/ct211.rs`에는 실제 개수·바이트·방문 수 검사를 둔다.
3. **`ptx-text`에서 프롬프트 ID부터 일치시킨다.** `crates/ptx-text/src/lib.rs`에 모듈과 공개 타입을 연결한다. `crates/ptx-text/src/qwen4/mod.rs`와 `crates/ptx-text/src/muse_glimmer/tokenizer.rs`의 로더를 참고해 merge 순서·특수 ID를 검증한다. 렌더러와 파서에 같은 요청을 넣고 assistant 이어쓰기, 추론 숨김, tool ID·인자, 잘린 UTF-8, EOS 직전의 미완성 호출을 점검한다. `crates/ptx-text/tests/families.rs`와 `crates/ptx-text/tests/protocol.rs`의 분할 테스트를 따른다.
4. **`ptx-kv`에서 메모리 모델을 먼저 확정한다.** 방문별 Global·SWA와 반복 상태의 분류를 결정한다. `compression.rs`에서 rank별 레이아웃을 계산하고 `lib.rs`의 `HybridState`와 `PagedKv`로 미수락 꼬리를 롤백한다. `prefix.rs`에서 재사용하면 안 되는 모델·상태·레이아웃을 격리한다. `crates/ptx-kv/tests/cache.rs`의 `dflash_rollback_restores_all_slots_and_pins_the_window`를 기준으로 창 경계와 거절을 함께 시험한다.
5. **C 경계를 만든다.** `kernels/include/muse_glimmer.h` 또는 `kernels/include/qwen4.h`처럼 불투명 핸들, 입력·출력·업로드 레코드, create·upload·capture·run·sleep·복원·destroy 수명을 결정한다. `kernels/include/ptx_kernels.h`는 공통 연산이 추가될 때 수정한다. `kernels/src`에는 rank별 model/state arena 계산, 업로드와 검증, eager forward를 먼저 구현한다. `crates/ptx-ffi/build.rs`는 `kernels/src/` 바로 아래 `.cu` 파일만 수집하므로 하위 디렉터리에 두지 않는다. 중간 실패 시 두 rank가 부분 할당을 모두 정리하도록 한다.
6. **`ptx-ffi`를 연결한다.** `crates/ptx-ffi/src/lib.rs`에 엔진 모듈을 내보낸다. `crates/ptx-ffi/src/muse_glimmer/loader.rs`처럼 slot·오프셋·리비전과 총 바이트를 검증하고 `mod.rs`에서 `#[repr(C)]`와 핸들 Drop을 대응시킨다. `session.rs`에 프리필, 한 토큰 forward, persistent session, 배치 generate, logits 콜백을 차례로 붙인다. batch 1 eager의 첫 로짓이 맞은 다음 P2P·graph·draft 경로를 비교한다.
7. **FSM과 서버 구성을 추가한다.** `crates/ptx-fsm/src/lib.rs`의 별도 `ModelFamily`와 직렬화 호환성을 갱신한다. `crates/ptx-cli/src/config.rs`의 `EngineKind`, 감지 매핑, `resolve`/`validate`에 새 제약을 넣는다. SWA를 쓰는 새 패밀리는 `config.rs`의 `!muse` SWA KV 오버라이드 가드도 함께 확장한다. 사용자 옵션을 추가했다면 `EngineConfig::overlay`와 `ResolvedConfig`까지 연결한다. `plan.rs`의 `capacity`가 반영하는 복제 가중치와 draft, SWA 여유, 고정 상태를 실제 할당량과 대조한다.
8. **모델 어댑터와 라우팅을 완성한다.** `crates/ptx-cli/src/qwen4_backend.rs`의 `InferenceBackend`와 `worker.rs`의 `NativeModel`을 기준으로 새 어댑터를 연결한다. `prepare`에서는 템플릿·문맥·bias·문법을 검증하고 `run`에서는 이벤트를 보낸다. `crates/ptx-cli/src/lib.rs`의 모듈 선언과 `Serve::serve` 분기, 기본 ID, quant 표시, 교체 시 패밀리 검사를 추가한다. `lib.rs`의 `manifest_revision`은 `model.safetensors.index.json`을 가정하므로 단일 샤드 safetensors나 GGUF 기반 패밀리를 네이티브로 붙일 때 함께 확장한다. 기존 채팅 계약이면 HTTP 라우트를 추가할 필요가 없다.
9. **독립 기준과 실기 판정기를 짝지어 추가한다.** `scripts/gen_muse15_golden.py`의 프롬프트·정답·메타데이터 분리, `crates/ptx-ffi/examples/muse15_verify.rs`의 자식 실행·종료 후 검사 방식을 따른다. `crates/ptx-cli/tests/common/mod.rs`의 실제 바이너리 테스트로 auto·명시 엔진, SSE 취소, 동일 모델 재로드, 잘못된 패밀리 거부와 절전을 시험하고 6절 네 게이트를 통과시킨다.

### B. 기존 패밀리의 변형 추가 — Muse 1.0에서 1.5로

별도 라우터 없이 공통 엔진을 유지한 실제 분기를 추적한다. 같은 이름을 공유해도 체크포인트 버전 판정과 템플릿 판정이 일치하는지 확인해야 한다.

| 검증 대상 | 1.0 | 1.5 QAT |
|---|---|---|
| 전체 인벤토리 | 5 shards, 1618개, 19,667,683,780 B | 5 shards, 2778개, 17,401,086,400 B. vision 1159개를 제외한 text slot 1619개 |
| rank당 타깃 payload 상수 | `WEIGHT_BYTES=9_835_234_244` | `QAT_WEIGHT_BYTES=7_836_550_392` |
| V, lm_head, MLP down | BF16, MXFP8, MXFP8 | W4A16_NVFP4, W4A16_NVFP4, NVFP4 |
| 길이·SWA 예약 | 최대 131072, `min(cap,2048+128)` | 최대 1048576, `min(cap,2048+256)` |
| assistant | 허용하지 않음 | 선택. 1개 shard, 153개 텐서, `DRAFT_WEIGHT_BYTES=1_040_603_792`/rank |
| HTTP 온도 생략 | 0 | 1.0, 양수일 때 기본 top_k=64, top_p=0.95 |

1. **감지** — `crates/ptx-weights/src/detect.rs`의 `muse_quantization`은 내장 설정과 `hf_quant_config.json`의 `quant_algo`·`quantized_layers` 충돌을 거부한다. `max_position_embeddings=1048576`과 `model.language_model.embed_tokens`의 `W4A16_NVFP4`가 QAT 신호다. `validate_muse_qat`는 `qat_quantization_spec.json`의 버전, `3,7,…,51` Global, 나머지 SWA, KV block 16·E4M3FN·unit scale 및 각 projection을 검증한다. 구성만 조사하는 경우와 전체 로드를 각각 테스트한다.
2. **로더** — `crates/ptx-ffi/src/muse_glimmer/loader.rs`의 `Layout::plan`, `nv`, `mx`와 `muse_glimmer_loader.cu`의 `weights` 순서를 맞춘다. `self_attn.gate_proj`의 sidecar 별명 `self_attn.output_gate_proj`는 조회에만 쓴다. 원래 파일 키와 slot 번호를 바꾸지 않는다. `weight`의 `[N,K/2]`와 `weight_scale`의 `[N,K/16]`을 같은 축으로 나누고 `weight_scale_2`는 복제한다. MLP에는 `input_scale`도 필요하다.
3. **연산** — `muse_glimmer_a16.cu`에 W4A16 unpack·HMMA 경계, `muse_glimmer_linear.cu`에 W4A4 MLP와 lossless scale 경계를 둔다. `muse_glimmer_attention.cu`에서 QAT V와 기존 별도 BF16 V 경로를 구분한다. Global에만 16원소당 9 B를 적용하면 GPU당 한 토큰의 K는 `13 × 8 × 9 = 936 B`다. 1M K+V는 1,962,934,272 B, SWA BF16은 46,006,272 B다. `plan.rs`는 별도로 draft KV `seqs × (2048+16) × 5 × 2 × 4 × 128 × 2` B를 잡는다.
4. **assistant** — `validate_muse_assistant`에서 `DFlash2DraftModel`, 비인과 5층, target 52층, tap `[1,13,25,37,49]`, mask ID 201818, selector rank 256·top-16, block 16, SWA 2048, W4A16_NVFP4 group 16을 확인한다. `plan_assistant`, `muse_glimmer_dflash.cu`, `bs_muse_run` mode 2, `crates/ptx-ffi/src/muse_glimmer/session.rs`의 `block`에서 mask와 15개 제안 길이를 함께 맞춘다. draft가 없으면 QAT도 OFF로 동작해야 한다.
5. **사용자 계약** — `is_v15`는 sidecar 파일 존재를 사용한다. 이름만 바꾸거나 다른 배포본의 sidecar를 섞으면 tokenizer와 가중치의 버전 판정이 갈릴 수 있다. `chat15.rs`, `MuseGlimmerStreamParser::for_tokenizer`와 `MuseGlimmerBackend`의 `UserChannel`을 함께 점검한다. `crates/ptx-text/tests/muse15.rs`, `crates/ptx-text/tests/muse_glimmer.rs`, `crates/ptx-cli/tests/muse_glimmer.rs`에서 날짜 고정, 도구 호출, 기본값과 명시값의 seed 재현을 확인한다.
6. **비교** — 두 버전의 검증기를 따로 실행한다. 1.5에서는 BF16 KV, Global NVFP4/SWA BF16, 같은 포맷의 OFF↔ON, QAT 기준 구현 대비 결과를 분리한다. BF16과 손실 압축 사이에는 유사도와 동일 prefix 점수를 쓰고 같은 설정의 sleep 전후에는 bit-exact를 요구한다.

### C. 가중치 또는 KV 압축 포맷 추가

#### C1. 가중치

1. `crates/ptx-weights/src/detect.rs`의 `WeightPrecision`, `classify`, `recipe` 및 `tensor_precision`을 확장한다. 파일에서 알아내는 형식과 실행 시 선택 가능한 형식을 따로 정한다. `safetensors.rs`의 바이트 계산, `gguf.rs`의 `GgmlType`과 블록 geometry, `crates/ptx-weights/tests/formats.rs`의 손상·오버플로 사례를 맞춘다.
2. `kernels/include/ptx_kernels.h`와 `crates/ptx-ffi/src/lib.rs`에 같은 번호와 동일한 descriptor를 배정한다. 기존 번호는 재사용하지 않는다. `runtime.cu`의 `bs_validate_tensor`에서 검사하는 상한, `common.cuh`의 `tensor`에서 확인하는 최소 바이트, `linear_quant.cu`의 `extended` 비교가 기존 enum 순서를 가정한다. 값을 끝에 붙이기만 하면 다른 경로로 빠질 수 있다.
3. 부동소수점·블록 포맷은 `linear_quant.cu`의 `bs_quantize`, `quant_linear`, `bs_linear_dispatch`와 `mma.cuh`에, 정수는 `linear_int.cu`의 `weight`, `linear_int`와 `linear.cuh`에 연결한다. `Q8_0`, `Q4_0`, `Q4_K`는 각각 32개/34 B, 32개/18 B, 256개/144 B다. AWQ/GPTQ는 `BS_INT4_ROW`, `BS_INT4_NATIVE`, `BS_INT4_GPTQ_V1`의 순서와 zero 보정을 구분한다. MX의 UE8M0 255는 거부해야 한다.
4. 해당 모델의 Rust loader와 CUDA repack·upload가 코드와 scale을 같은 TP 축으로 잘라야 한다. `crates/ptx-cli/src/config.rs`의 `WeightDtype` 변환과 backend 허용 목록, `plan.rs`의 실제 payload 및 복제량을 갱신한다. 탐지만 구현한 경우에는 계획까지만 허용한다.
5. `crates/ptx-ffi/tests/numerical/linear.rs`와 `crates/ptx-ffi/tests/numerical/integer.rs`에서 원시 바이트, 단독 dequant, matmul 순으로 대조한다. zero·tie·포화·비정렬 꼬리·TP 절단점과 각 M 경계를 넣고 두 GPU에서 확인한다.

#### C2. KV

1. `crates/ptx-kv/src/compression.rs`의 `KvDtype`, serde 이름, `FromStr`, `group_bytes`, `effective`, `sliding`, `validate`, `quantize`와 `dequantize`를 함께 수정한다. 대표 한 그룹의 **정확한 바이트**를 먼저 고정한다. 같은 비트 수라도 scale 저장 위치가 다르면 별도 레이아웃이어야 한다.
2. `BS_KV_*` 번호를 양쪽 ABI에 추가하고 `bs_kv_config_t::try_from`에 연결한다. `kv_compress.cuh`의 `Side::init`·`get`·`encode`와 `Layout::offset`, `kv_compress.cu`의 append, `paged_attn.cu`의 read 경로를 대조한다. `Side::init`의 dtype 범위와 `Layout::interleaved_fp8` 고속 경로를 점검한다. 특히 `encode()`의 `side.dtype >= BS_KV_INT8`, `Side::get()`의 INT4 else 분기, `Side::init()`의 stride 삼항 연산자는 INT8·INT4만 fallthrough 한다고 가정하므로, `BS_KV_* > 7`인 새 형식은 `BS_KV_NVFP4`처럼 반드시 `>= BS_KV_INT8`보다 **앞에서** 명시적으로 분기해야 침묵 손상(INT4 오인코딩/오디코딩)을 막을 수 있다.
3. 모델 전용 접근 지점은 `visit.cu`, `sparse_indexer.cu`, `muse_glimmer_attention.cu`다. 읽기·쓰기가 같은 포맷을 쓰고 wrap 이전의 유효 key를 덮어쓰지 않는지 본다. `muse_glimmer_attention.cu`의 `causal_tile` 고속 경로(`BS_KV_BF16 || BS_KV_NVFP4`, `72` B/행 하드코딩)와 `sparse_indexer.cu`의 `BS_KV_FP8_E4M3` 쿼리 반올림 분기도 함께 확인한다. `bs_kv_cache_t`의 `first_head`가 0이 아닌 사례와 페이지 순서가 뒤집힌 table도 시험한다.
4. `config.rs`와 `plan.rs`에서 양쪽 dtype·group·SWA 옵션의 상속과 슬롯 계산을 갱신한다. `HostL2Cache`의 서로 다른 레이아웃이 같은 token prefix로 충돌하지 않게 한다. `kv_bytes_per_gpu`와 계획값의 차이는 draft, ring 여유, 정렬 등으로 분해해 기록한다.
5. `crates/ptx-kv/tests/compression.rs`의 round trip·typed L2·NVFP4 테스트와 `crates/ptx-ffi/tests/numerical/split_kv.rs`의 dtype 배열을 모두 늘린다. 기존 모든 K에 새 V, 새 K에 기존 모든 V, 새 형식 양쪽을 추가한다. nonfinite·overflow·잘못된 group·페이지 경계와 `crates/ptx-cli/tests/inkling_split.rs`의 실제 prefix 복원까지 확인한다.

### D. Speculative decoding 또는 샘플링·HTTP 추가

#### D1. 제안과 검증 방식을 바꿀 때

1. **폭과 확률 계약을 고정한다.** 제안 수 K, 검증 행 수, anchor, mask ID, 입력별 tap, 조건부 q의 표현, EOS와 bonus, 남은 문맥이 K+1 미만인 경우를 정한다. 결정적 제안은 `crates/ptx-ffi/src/qwen4/session.rs`의 `Block::verify`, 확률 제안은 `crates/ptx-ffi/src/sampling.rs`의 `verify`를 비교 기준으로 쓴다. target sampling과 draft sampling이 어느 분포를 쓰는지 기록한다.
2. **발견부터 기동까지 연결한다.** `detect.rs`의 `RuntimeFeatures`, `config.rs`의 `SpecMode`·`parse_method`·`overlay`·기본 개수와 검증, `plan.rs`의 draft weight·KV 추정과 별도 작업 공간 실측, `lib.rs`와 해당 backend의 `configured`를 점검한다. `off`는 개수 0과 동치다. 기존 `mtp`의 열거값만으로 실행 지원을 추론하지 않는다.
3. **폭에 묶인 저장소를 전수 추적한다.** 모델 헤더의 입력·후보·제안 배열, Rust `Input`/`Output`, C++ arena와 ring 여유, 검증용 logits 길이, 그래프 key, launch grid, selector 후보 수, batch×width 상한을 같이 바꾼다. `dflash2.cu`, `qwen4_dflash2.cu`, `muse_glimmer_dflash.cu`의 context와 propose 단계를 대조한다. GPU가 쓰는 행 수보다 작은 호스트 버퍼를 넘기면 안 된다.
4. **게시 지점을 하나로 둔다.** `session.rs`에서 최초 anchor를 한 번만 발행한다. 이후 첫 불일치까지 검증하고 남은 출력 길이에 맞춰 자른다. PLE history·GDN·sconv·KV·grammar와 RNG는 실제 선택에만 전진시킨다. 거절 지점 뒤의 임시행은 이후 문맥에 보이지 않게 한다. `stream_logits`와 `generate`가 각각 같은 규칙을 지키는지 확인한다.
5. **테스트** — 전부 거절, 중간 거절, 전부 수락+bonus, EOS와 stop이 블록 중간인 경우, 마지막 한 자리, 콜백 취소, 고정 seed, 동일·상이한 prompt의 B=1/4/8을 확인한다. `crates/ptx-ffi/tests/numerical/selector.rs`의 `selector_conditional_scores_and_walk`, `sparse_rejection_bonus_and_greedy`, `crates/ptx-ffi/tests/inkling2.rs`의 `dual_gpu_chunked_prefix_rollback_and_sampling`이 출발점이다.

#### D2. 샘플링 또는 HTTP 파라미터를 추가할 때

1. 요청마다 달라지는 값은 `crates/ptx-http/src/backend.rs`의 `ChatRequest`에 둔다. 템플릿과 공통으로 쓰는 메시지 필드라면 `crates/ptx-text/src/chat.rs`의 `Chat` 또는 `Message`에 둔다. 누락과 0·false의 의미가 다르면 Option을 사용한다. 구조체 직접 초기화와 serde 별칭도 찾아 고친다.
2. `sampling.rs`의 `validate_sampling`에 범위·상호배제 검사를 넣는다. 로짓을 바꾸면 `requires_logits`와 `LogitsProcessor::new`/`sample`을 함께 수정한다. 필터 적용 전후의 점수 의미를 고정하고 잘못된 값은 SSE 첫 청크 전에 거부한다. 모델 의존적인 어휘 검사는 워커 준비 단계에서 한다.
3. `worker::template`, `muse_glimmer_backend.rs`의 별도 `template`, `qwen4_backend.rs`의 `prepare`, `inkling2_backend.rs`의 `Model::run`을 모두 추적한다. serde에 필드만 추가하면 일부 모델에서는 빠질 수 있다. 문법은 `structured.rs`, 보이는 답변과 점수는 `worker::Output` 및 `inkling2_backend/output.rs` 양쪽을 확인한다.
4. CPU에서 logits를 후처리하는 경우 기존 `stream_logits`로 검증한다. `requires_logits()`에 새 필드를 추가하면 `LogitsProcessor::new`가 생략된 `temperature` 기본값을 `1.0`으로 해석하는 점(Inkling·Qwen4 fast path는 `0.0`)과, Inkling의 `stream_logits`는 DFlash2를 끄고 단일 토큰으로 실행되는 반면 Qwen4·Muse는 `stream_logits` 안에서도 DFlash2를 유지하는 차이를 반드시 고려한다. device 경로가 필요하면 모델별 `Sampling`·입력 레코드, C 헤더와 selector 및 graph 입력 복사까지 확장한다. 모델이 지원하지 않는 조합에는 명시적인 시작 오류를 반환한다.
5. 응답 형식을 바꾸면 `chat.rs`의 `Generation::streaming`과 `complete`, `assistant_message`, `ChatEvent`, `Counters::record`를 함께 확인한다. 새로운 엔드포인트는 `ControlPlane::router`에 실제 등록하고, 생성이면 `RequestGuard`, 관리 전이면 `execute`의 직렬화 규칙을 재사용한다.
6. `crates/ptx-http/tests/sampling.rs`에 정규화·동점·seed 테스트, `crates/ptx-http/tests/control.rs`에 잘못된 요청의 상태 코드, SSE 종료와 취소, 완료 카운터를 추가한다. `crates/ptx-cli/tests/qwen4.rs`·`crates/ptx-cli/tests/muse_glimmer.rs`와 Inkling backend 테스트에서 실제 전달까지 확인한다.

<a id="gates"></a>
## 6. 플레이북 E — 패치 후 검증 게이트

검증은 CUDA 13.3, Rust 2024, `sm_120a` 두 장이 보이는 전용 장비에서 수행한다. 실기 예제에는 특정 환경의 체크포인트·fixture·도구·출력 경로가 들어 있으므로 먼저 각 예제의 상수와 `CARGO_TARGET_DIR`을 확인한다. GPU를 점유하는 테스트와 verifier를 직렬 실행한다. 다른 작업의 GPU 프로세스를 정리하는 방식으로 유휴 조건을 맞추지 않는다.

### 6.1 기준 데이터와 실행 프로그램

| 대상 | 독립 기준 생성기 | 4단계 실기 검증 진입점 |
|---|---|---|
| Inkling | `scripts/gen_inkling2_golden.py` | `crates/ptx-ffi/examples/inkling2_verify.rs`, 감독·최종 판정은 `crates/ptx-ffi/examples/inkling2_verify/report.rs` |
| Qwen4 | `scripts/gen_qwen4_golden.py` | `crates/ptx-ffi/examples/qwen4_verify.rs` |
| Muse 1.0 | `scripts/gen_muse_glimmer_golden.py`, 원본 BF16 로짓은 `kernels/tests/muse_glimmer_reference.py` | `crates/ptx-ffi/examples/muse_glimmer_verify.rs` |
| Muse 1.5 | `scripts/gen_muse15_golden.py` | `crates/ptx-ffi/examples/muse15_verify.rs` |

- 참조 구현과 엔진의 revision, 정밀도, 모델·토크나이저·assistant 식별값, 프롬프트별 입력 ID, 온도·seed, 생성 길이와 캐시 조건을 고정한다. `prompts.json`, `golden_spec_off.json`, 해당 시 `golden_dflash2.json`과 `baseline_meta.json`을 구분한다. 엔진 출력으로 정답을 덮어쓰지 않는다.
- Qwen4와 Muse 생성기는 기존 fixture 검사에 `--verify`를 지원한다. Muse 두 생성기의 `--verify-weights`는 가중치도 다시 검증한다. Inkling 생성기에는 같은 옵션을 가정하지 않는다. 생성기는 별도 참조 런타임과 GPU를 사용할 수 있다.
- 다음 예제 중 대상에 맞는 것을 **인자 없이** 실행하면 각 감독 경로로 들어간다. Inkling은 `CARGO_TARGET_DIR`이 필요하며 Muse 1.0은 그 값이 해당 파일의 `TARGET`과 같은지 검사한다. 설정이 다른 예제들을 한 셸에서 무조건 이어서 실행하지 않는다. `--live`, `--measure`, `--inference` 등 내부 분기만으로는 전체 판정이 끝나지 않는다.

```bash
cargo run --release -p ptx-ffi --example inkling2_verify
cargo run --release -p ptx-ffi --example qwen4_verify
cargo run --release -p ptx-ffi --example muse_glimmer_verify
cargo run --release -p ptx-ffi --example muse15_verify
```

### Gate 1. 템플릿과 golden 로짓·토큰 일치

같은 ID 배열로 프리필하고 참조 top-20을 ID에 맞춰 로그확률 MAE·cosine과 첫 토큰을 비교한다. 이후 OFF greedy 자유 생성 4개 프롬프트 × 64토큰을 비교한다. 불일치 위치부터 정답 이력으로 재실행해 누적 분기와 한 step 수치 오류를 나눈다. 다음은 현재 검증기의 주요 조건이다.

| 대상 | 합격 근거 |
|---|---|
| Inkling | 첫 토큰 4/4, 평균 MAE < 0.05, 최저 cosine ≥ 0.999, 자유 생성 256/256. teacher forcing 결과는 진단용 |
| Qwen4 | 첫 토큰 4/4, 프롬프트별 ≥60/64, cosine ≥0.999, MAE <0.05. [기준 보고서](../2026-12-20-ptx-serve-report.md)의 외부 golden 253/256과 엔진 내부 OFF↔ON 256/256을 구분 |
| Muse 1.0 | 첫 토큰 4/4, 각 ≥60/64, cosine ≥0.999, MAE <0.05, 세션·전체 로짓 생성 ID 일치, BF16 로짓 불일치 0, 각 step top-20 ID와 최대 차이 <0.0001 확인 |
| Muse 1.5 | 첫 top-1과 출력 4/4, 각 ≥60/64, cosine ≥0.9999, MAE <0.05. 장문 draft 대조는 Gate 2에서 수행 |

### Gate 2. 실행 방식 간 일치와 처리량

같은 워밍 조건에서 B=1·4·8, OFF와 지원하는 draft 방식을 비교한다. 총 처리량은 `B × N / (prefill_s + decode_s)`, 첫 토큰을 제외한 순수 decode는 `B × (N−1) / decode_s`다. 공개한 토큰만 센다. 짧은 실기 게이트와 1,024토큰 장문 벤치의 수치를 섞지 않는다.

- **Inkling** — `report::run`은 B=1 OFF ≥95, ON ≥215, B=8 ON ≥551.4 tok/s와 parity를 확인한다. cold <15초 또는 명시된 디스크 한계 대안이 필요하다. 후자는 cold와 순차 읽기 모두 사전 상주 0, 순차 읽기 >15초, cold 처리율이 순차의 90% 이상, warm ready <2.5초다. `pass_with_strict_cold_boot`도 별도로 기록한다.
- **Qwen4** — OFF↔ON 256/256, 배치별 B=1 OFF와 같은 ID, 프롬프트마다 ON이 OFF보다 빠름, ready <15초, B=8 ≥502 tok/s를 확인한다. cold와 warm PLE 조건을 분리한다.
- **Muse 1.0** — B=1/4/8 각각 총·decode ≥32/110/190 tok/s, warm <3.5초, split KV와 FP8 ring 검사까지 필요하다.
- **Muse 1.5** — OFF 64개, ON 128개 조건의 총·decode 하한은 각각 B=1/4/8에서 44/150/260과 130/260/360 tok/s다. warm <3.5초, 고정 seed 재현, OFF↔ON 256/256, draft golden 512/512, 프롬프트별 평균 수락 길이 차이 <1e-6을 확인한다. `identical_acceptance_trace`는 추가로 읽는다. 평균 일치만으로 step별 완전 일치가 보장되지는 않는다.
- **1M QAT 검사** — `cli_plan`의 GPU당 계산 ≤16 GiB, `max_single_context=1048576`, K 936 B/token, 제안 15개와 `hybrid`의 실제 할당을 둘 다 확인한다. 8193토큰 경계, 내부 parity 256개, 평균 첫 로짓 cosine ≥0.997, 같은 prefix 일치율 ≥0.95, Global 바이트와 GPU 사용량을 본다. `qat_oracle_matches_256` 등 개별 관찰값도 남긴다.

### Gate 3. 절전·복귀와 취소 안전성

1. 고정 입력에서 첫 로짓의 원시 비트, greedy ID, 수락 이력, 가능하면 모델·상태 VA, GPU별 VRAM, cgroup·RSS를 기록한다. Inkling은 prefix 적중 전후 결과도 비교한다.
2. 활성 SSE와 버퍼 요청을 둔 채 drain을 시험한다. 새 admission을 거부하고 기존 요청의 종료·취소 후에만 sleep하도록 한다. `crates/ptx-http/tests/control.rs`의 `draining_waits_for_both_response_types_before_sleep_and_wake`, `disconnected_sleep_client_cannot_strand_draining`, `faulted_and_unsafe_or_missing_samples_fail_closed`를 확인한다.
3. level 1에서 양쪽 GPU 각각 ≤1,024 MiB와 cgroup ≤28 GiB를 검증한다. Qwen4는 PLE resident가 양수에서 0 B가 되는지, 다시 사용할 때 page fault로 상주량이 늘어나는지 확인한다. 절전 중 생성을 허용하지 않는다.
4. wake 후 같은 VA와 layout을 확인하고 동일한 prompt를 처음부터 실행한다. 같은 설정에서 로짓 비트와 생성 ID가 정확히 같아야 한다. Inkling의 `sleep_test`는 수락 이력도 비교한다. Muse 1.5의 `replay`는 VA와 OFF·ON 각 256개, Qwen4는 첫 로짓과 256개를 확인한다. 저수준 회귀는 `crates/ptx-ffi/tests/runtime.rs`의 `peer_sum_graph_and_vmm`을 사용한다.

### Gate 4. 품질·코드 생성·종료 정리

아래 검사는 실기 장비용이다. 셸 변수 `ARCHIVE`는 **해당 release 빌드의 `ptx-ffi`가 만든 `OUT_DIR/libptx_kernels.a`**로 지정한다. Cargo 상세 출력이나 verifier의 SASS 입력 경로로 빌드와 일치하는지 확인한다.

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo build --workspace --release
python3 kernels/tests/audit_sass.py "$ARCHIVE"
cargo test --workspace -- --test-threads=1
# 모든 검증용 자식 프로세스와 CUDA context가 종료된 후
nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
```

- `crates/ptx-ffi/tests/numerical.rs`가 연결한 `numerical/ops.rs`, `attention.rs`, `linear.rs`, `integer.rs`, `selector.rs`, `split_kv.rs`에서 연산·배치·경계값을 확인한다. CPU 변경이면 별도 Makefile 검사도 수행한다. `justfile`의 `_cargo`는 실행 환경을 변경하고 GPU 가시성을 비우므로 실기 재현 셸을 구분한다.
- 합격 조건은 포맷 차이·경고·실패 테스트·SASS local load/store가 모두 0이고, 기준 장비에서 **compute PID 0개와 GPU 사용량 [2, 2] MiB**다. 이 값은 프로세스 종료 뒤의 기준이다. `Sleeping` 상태의 허용 상한과 구분한다.
- 최종 JSON에서 Inkling의 `gate1`~`gate4`와 총괄 `pass`, 나머지의 각 `passed`와 총괄 결과를 직접 읽는다. 비교 대상 revision, 환경, 실제 함수 수, 최초 불일치, 속도 원자료, 절전 전후 메모리와 종료 값을 함께 남긴다. 검증 프로그램이 출력한 관찰값과 합격 조건을 구분하고 미실행 항목은 미검증으로 표시한다.

<a id="evidence"></a>
## 부록. 검증 파일 색인

2절과 3절의 파일별 표는 Rust 소스와 빌드 스크립트, GPU·CPU 헤더 및 구현을 직접 연결한다. 아래에서 변경한 경계에 맞는 테스트와 참조 데이터를 찾을 수 있다. 테스트의 입력·리비전·장치 조건은 실행 전에 소스에서 확인한다.

| 점검 범위 | 파일 |
|---|---|
| 워크스페이스·명령·실측 | [`Cargo.toml`](../../Cargo.toml) · [`justfile`](../../justfile) · [`README.md`](../../README.md) · [`docs/2026-12-20-ptx-serve-report.md`](../../docs/2026-12-20-ptx-serve-report.md) |
| 상태 전이 | [`crates/ptx-fsm/Cargo.toml`](../../crates/ptx-fsm/Cargo.toml) · [`crates/ptx-fsm/src/lib.rs`](../../crates/ptx-fsm/src/lib.rs) |
| 헤더와 감지 | [`crates/ptx-weights/Cargo.toml`](../../crates/ptx-weights/Cargo.toml) · [`crates/ptx-weights/tests/ct211.rs`](../../crates/ptx-weights/tests/ct211.rs) · [`crates/ptx-weights/tests/formats.rs`](../../crates/ptx-weights/tests/formats.rs) |
| 페이지·압축 | [`crates/ptx-kv/Cargo.toml`](../../crates/ptx-kv/Cargo.toml) · [`crates/ptx-kv/tests/cache.rs`](../../crates/ptx-kv/tests/cache.rs) · [`crates/ptx-kv/tests/compression.rs`](../../crates/ptx-kv/tests/compression.rs) |
| 템플릿·파서·PLE | [`crates/ptx-text/Cargo.toml`](../../crates/ptx-text/Cargo.toml) · [`crates/ptx-text/tests/checkpoint.rs`](../../crates/ptx-text/tests/checkpoint.rs) · [`crates/ptx-text/tests/differential.rs`](../../crates/ptx-text/tests/differential.rs) · [`crates/ptx-text/tests/families.rs`](../../crates/ptx-text/tests/families.rs) · [`crates/ptx-text/tests/live.rs`](../../crates/ptx-text/tests/live.rs) · [`crates/ptx-text/tests/muse15.rs`](../../crates/ptx-text/tests/muse15.rs) · [`crates/ptx-text/tests/muse_glimmer.rs`](../../crates/ptx-text/tests/muse_glimmer.rs) · [`crates/ptx-text/tests/ple.rs`](../../crates/ptx-text/tests/ple.rs) · [`crates/ptx-text/tests/protocol.rs`](../../crates/ptx-text/tests/protocol.rs) |
| GPU 수명과 수치 | [`crates/ptx-ffi/Cargo.toml`](../../crates/ptx-ffi/Cargo.toml) · [`crates/ptx-ffi/tests/inkling2.rs`](../../crates/ptx-ffi/tests/inkling2.rs) · [`crates/ptx-ffi/tests/muse_glimmer.rs`](../../crates/ptx-ffi/tests/muse_glimmer.rs) · [`crates/ptx-ffi/tests/numerical.rs`](../../crates/ptx-ffi/tests/numerical.rs) · [`crates/ptx-ffi/tests/runtime.rs`](../../crates/ptx-ffi/tests/runtime.rs) |
| 제어·샘플링 | [`crates/ptx-http/Cargo.toml`](../../crates/ptx-http/Cargo.toml) · [`crates/ptx-http/tests/control.rs`](../../crates/ptx-http/tests/control.rs) · [`crates/ptx-http/tests/sampling.rs`](../../crates/ptx-http/tests/sampling.rs) |
| 통합 실행 | [`crates/ptx-cli/Cargo.toml`](../../crates/ptx-cli/Cargo.toml) · [`crates/ptx-cli/tests/cli.rs`](../../crates/ptx-cli/tests/cli.rs) · [`crates/ptx-cli/tests/inkling_split.rs`](../../crates/ptx-cli/tests/inkling_split.rs) · [`crates/ptx-cli/tests/muse_glimmer.rs`](../../crates/ptx-cli/tests/muse_glimmer.rs) · [`crates/ptx-cli/tests/plan.rs`](../../crates/ptx-cli/tests/plan.rs) · [`crates/ptx-cli/tests/qwen4.rs`](../../crates/ptx-cli/tests/qwen4.rs) |
| 수치 테스트 모듈 | [`crates/ptx-ffi/tests/numerical/attention.rs`](../../crates/ptx-ffi/tests/numerical/attention.rs) · [`crates/ptx-ffi/tests/numerical/integer.rs`](../../crates/ptx-ffi/tests/numerical/integer.rs) · [`crates/ptx-ffi/tests/numerical/linear.rs`](../../crates/ptx-ffi/tests/numerical/linear.rs) · [`crates/ptx-ffi/tests/numerical/ops.rs`](../../crates/ptx-ffi/tests/numerical/ops.rs) · [`crates/ptx-ffi/tests/numerical/selector.rs`](../../crates/ptx-ffi/tests/numerical/selector.rs) · [`crates/ptx-ffi/tests/numerical/split_kv.rs`](../../crates/ptx-ffi/tests/numerical/split_kv.rs) |
| 실제 HTTP 테스트 서버 | [`crates/ptx-cli/tests/common/mod.rs`](../../crates/ptx-cli/tests/common/mod.rs) |
| 독립 기준·SASS | [`kernels/tests/audit_sass.py`](../../kernels/tests/audit_sass.py) · [`kernels/tests/muse_glimmer_reference.py`](../../kernels/tests/muse_glimmer_reference.py) |
| Golden 생성기 | [`scripts/gen_inkling2_golden.py`](../../scripts/gen_inkling2_golden.py) · [`scripts/gen_muse15_golden.py`](../../scripts/gen_muse15_golden.py) · [`scripts/gen_muse_glimmer_golden.py`](../../scripts/gen_muse_glimmer_golden.py) · [`scripts/gen_qwen4_golden.py`](../../scripts/gen_qwen4_golden.py) |
| 4단계 검증 프로그램 | [`crates/ptx-ffi/examples/inkling2_verify/report.rs`](../../crates/ptx-ffi/examples/inkling2_verify/report.rs) · [`crates/ptx-ffi/examples/inkling2_verify.rs`](../../crates/ptx-ffi/examples/inkling2_verify.rs) · [`crates/ptx-ffi/examples/muse15_verify.rs`](../../crates/ptx-ffi/examples/muse15_verify.rs) · [`crates/ptx-ffi/examples/muse_glimmer_verify.rs`](../../crates/ptx-ffi/examples/muse_glimmer_verify.rs) · [`crates/ptx-ffi/examples/qwen4_verify.rs`](../../crates/ptx-ffi/examples/qwen4_verify.rs) |
