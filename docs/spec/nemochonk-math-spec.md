# NemoChonk-Nano-95B-A7B-Preview · Phase 3 수학과 TP=2 서빙 명세

**첫 구현은 12개 층의 라우팅 전문가를 GPU 두 장에 분할 상주시키고 16개 층을 CPU 익명 RAM에 둔다.** 131,072칸 공유 문맥에 동시 4개 시퀀스, 합산 3 GiB의 전문가 캐시, MTP 비활성으로 시작한다. GPU당 계획 상한은 15,844 MiB, 컨테이너 계획 상한은 32,560 MiB다. 여유가 작아 실제 가용량을 확인한 뒤에만 요청을 받는다. 65,536칸에서는 캐시를 4 GiB로 늘릴 수 있다. §4의 **설계와 추정**이며, 실행 기록은 §1.1에 분리했다. (`H:15–17`, `R:4–8`, `N7:325–330`, `P4:818–864`)

**가장 중요한 연산 순서**는 MoE의 라우터와 latent 입력을 attention **이전**의 3개 잔차 스트림에서 읽는 것이다. 공유 전문가는 attention **이후**의 스트림을 읽는다. 이 차이로 CPU 계산을 attention 시점부터 겹칠 수 있다. FFN은 32개만 있고 세 종류 모두 `max(0,16·tanh(x/16))²`를 사용한다. (`N:25–26,214–258,296–319`, `G:2214–2219,2332–2339,2755–2763`, `A:K13,K23`)

## 1. 근거와 비교 기준

이 문서는 아래 현지 파일의 스냅샷에 한정한다. **원본**은 체크포인트 레코드나 그래프, **실측**은 기존 실행 로그 또는 이번 읽기 전용 표본, **설계**는 barbatos에서 구현할 정책이다. **추정**은 부록 Python의 조건부 산출값이다. 이번 분석에서는 추론, 벤치마크, GPU 실행을 하지 않았다. 용량은 B, MiB(2²⁰ B), GiB(2³⁰ B), 전송률은 십진 GB/s, 시간은 따로 표시하지 않으면 µs다. (`H:15–17`)

| 인용 기호 | 파일 또는 디렉터리 |
|---|---|
| `L` | `/hdd/tools/llama.cpp-nemochonk`, HEAD `630552ef9d2c990b88a8fd75d34595082f6970ea` |
| `N`, `Q4`, `Δ` | `L/src/models/nemochonk.cpp` 전체 1–405, `L/src/models/qwen4exp.cpp`, `L/src/models/delta-net-base.cpp` |
| `G`, `Arch`, `Model`, `HP` | `L/src/llama-graph.cpp`, `L/src/llama-arch.cpp`, `L/src/llama-model.cpp`, `L/src/llama-hparams.cpp` |
| `Idx`, `KV`, `Cache`, `Vocab` | `L/src/llama-memory-hybrid-idx.cpp`, `L/src/llama-kv-cache.cpp`, `L/src/llama-moe-cache.cpp`, `L/src/llama-vocab.cpp` |
| `C/`, `ggml/`, `src/`, `common/`, `tools/` | `C/`는 `L/ggml/src/ggml-cuda/`, 나머지는 `L/` 기준 |
| `E/`, `Run`, `Speed`, `Sweep` | `/hdd/tools/nemochonk-eval/` 아래 `serve_nemochonk.sh`, `results/speed_bench.json`, `results/sweep_offload_r2.json` |
| `N7`, `N5` | `E/logs/N7_12gpu_6c0_6c1_16cpu_cache4400_cs07.log`, `E/logs/N5_12gpu_5c0_7c1_16cpu_mtp3.log` |
| `R`, `H`, `Qref` | 작업 트리 `docs/spec/README.md`, `docs/spec/hw-microbench.md`, `docs/spec/qwen4-math-spec.md`. `bench/`와 `AGENTS.md`는 작업 트리 기준 |
| `A`, `B` | `/hdd/model/NemoChonk-Nano-95B-A7B-Preview-GGUF-unsloth/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf`, 같은 경로 끝을 `00002-of-00002.gguf`로 바꾼 파일 |
| `M` | `/hdd/model/NemoChonk-Nano-95B-A7B-Preview-GGUF-unsloth/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` |
| `P1`…`P5` | 이 파일 §8의 Python 코드. 콜론 뒤 숫자는 이 Markdown 파일의 실제 줄 번호 |

텍스트 근거는 `파일:줄`이다. 개행이 없는 GGUF는 **파일별 1부터** 세는 `K`(메타데이터), `T`(tensor_info) 레코드 번호로 인용한다. `A:T68`은 A의 68번째 텐서다. `J:줄`은 `A:K57`의 UTF-8 문자열을 `splitlines()`한 1기준 줄로 `M:K55`와 같다. 부록은 K/T마다 0기준 파일 바이트 주소와 J의 전 행을 출력한다. 기존 로더 로그의 KV 번호는 0부터다. (`P1:660–702`, `P2:705–773`, `N7:15–86`, `N5:204–273`)

### 1.1 배포 설정과 두 성능 기준

| 기록 | 조건과 관찰 | 근거 |
|---|---|---|
| 배포 스크립트 기본값 | `-ngl 999 -sm layer -fa on -c 131072 -np 4 --kv-unified -b 1024 -ub 512 -t 10 -tb 10 -lm none --cache-ram 256 -fit off --jinja`, 12 GPU층과 16 CPU층, embedding은 CPU. MoE 캐시 3,400 MiB, miss CPU 비율 0.7 | `Run:3–33` |
| 장문 생성과 동시 요청 | B1 high(최대 4096) 서버 생성 49.12 / 49.53 / 49.66, low(최대 2048) 49.57 / 49.64 / 49.68 tok/s. B4 high는 4×1,024토큰, 벽시계 36.85초, **합산 111.15 tok/s**, 요청당 27.79. 벤치마크 종료 시 GPU 15,715 / 15,285 MiB, RAM 사용 28,453 MiB | `Speed:4–57,59–104,149–221,256–263`, `E/bench_speed_nemochonk.py:118–139,152–155` |
| N7 단일 요청 스윕 | `-c 65536 -np 1`, 캐시 4,400 MiB, CPU 비율 0.7, 10스레드, MTP 없음. code_py 1,024토큰에서 **50.89 ≈ 50.9 tok/s**, ko_prose 50.57 | `E/sweep_offload_r2.py:14–15,21–22,34–35,45`, `Sweep:80–118` |

B1 비교 지표는 서버의 생성 속도다. 클라이언트 `decode_tps`는 `(completion_tokens−1)/(wall−TTFT)`, B4 `agg_tps`는 `Σcompletion_tokens/wall`이다. 후자는 프리필과 최초 토큰까지 포함한다. 50.9는 N7에서 가져왔다. `Speed`의 B1 평균으로 쓰면 비교가 달라진다. 긴 문맥의 `ctx_4k/ctx_16k`도 실제 입력은 6,936 / 27,552토큰이다. (`E/bench_speed_nemochonk.py:70–115,129–156`, `Speed:224–254`)

N7의 `ubatch≤8` 집계는 hit 274,066 / miss 95,721, **74.11%**, CPU 처리 miss 66,379, 업로드 93,527.62 MiB다. `ubatch>8`은 3.84%다. 742+616 슬롯 외에 작은 배치에서 연산 버퍼를 빌린 317슬롯이 있다. 이 수치는 해당 layer split의 집계다. 새 캐시 크기나 B4의 적중률은 측정해야 한다. 원본의 `-sm tensor`는 NemoChonk에서 거부되므로 §4는 별도 엔진 설계다. (`N7:190–206,329–332`, `Arch:1606–1608,1645–1658`, `E/logs/probe2a_tensor_ncmoe14.log:5`)

## 2. GGUF v3 검사와 전수 지도

### 2.1 바이트 계약

`GGUF`, little-endian u32 버전 3, u64 `n_tensors,n_kv` 다음에 KV 전부, tensor_info 전부, 32 B 정렬된 data가 온다. 문자열은 u64 바이트 길이와 UTF-8 본문이다. 텐서마다 문자열 이름, u32 차원 수, u64 차원들, u32 타입, u64 상대 오프셋을 읽는다. 세 파일 모두 차원 수는 4다. 표는 **뒤의 1만 생략**한다. `ne[0]`가 가장 빨리 바뀌며 행렬은 `[K,N]`, 전문가 묶음은 `[K,N,E]`다. (`ggml/src/gguf.cpp:472–538,608–628,752–807`, `ggml/include/gguf.h:47`, `P1:660–702`, `P2:705–773`)

| 파일 | T / K | descriptor 끝 다음 | data 시작 | payload B | data 패딩 B | 전체 파일 B |
|---|---:|---:|---:|---:|---:|---:|
| A | 952 / 67 | 19,264,387 | 19,264,416 | 49,504,915,972 | 4,892 | 49,524,185,280 |
| B | 96 / 3 | 7,802 | 7,808 | 3,858,651,192 | 584 | 3,858,659,584 |
| M | 29 / 65 | 19,190,576 | 19,190,592 | 3,511,302,144 | 0 | 3,530,492,736 |

컴파일러나 경로명이 바뀌어도 식별할 수 있도록 `[0,data 시작)`의 SHA-256을 적는다. 가중치 내용의 해시는 포함하지 않았다. (`P1:660–702`, `A:T1–952`, `B:T1–96`, `M:T1–29`)

```text
A  ecb811d6395973b71692d97dfa290a5802f76901c657e38d4104baab8a9150c9
B  8e9ca3a20ab332b7aa313a62298e38f25751cbebcd336096211f3d61c693f642
M  12eaa0d7c51698cb73bbae90a24eaeba9eed61bcb732bd54e3e3ec7eedaef908
```

`base = align_up(end,32)`는 파일마다 새로 계산한다. `physical = base + offset`, `next_offset = offset + align_up(nb,32)`이며 마지막은 파일 길이와 일치해야 한다. `nb`는 정렬 전 텐서 바이트다. A의 마지막은 `blk.36.exp_probs_b.bias`, B의 첫 텐서는 `blk.36.ffn_down_exps.weight`다. 블록 단위로 파일을 고르지 않는다. Rust는 `checked_mul/add`, C++는 오버플로 검사 후 범위가 검증된 64비트 위치로 읽는다. 전역 이름 중복은 A+B 내부에서 검사하고 M은 별도 namespace로 둔다. (`A:T947–952`, `B:T1–24`, `ggml/src/gguf.cpp:777–807`, `P2:705–773`)

| 타입 | 1블록의 원소와 디스크 표현 | 본체 개수 / B | M 개수 / B |
|---|---|---:|---:|
| 0 F32 | 1개, LE float 4 B | 598 / 187,001,404 | 14 / 6,445,056 |
| 8 Q8_0 | 32개, fp16 스케일 2 B + signed i8[32] | 394 / 5,260,836,864 | 13 / 1,793,581,056 |
| 39 MXFP4 | 32개, UE8M0 1 B + E2M1 16 B | 56 / 47,915,728,896 | 2 / 1,711,276,032 |
| **합계** | `nb=prod(ne)×block_bytes/block_elems` | **1,048 / 53,363,567,164** | **29 / 3,511,302,144** |

본체는 95,192,439,439개 원소, 순수 payload 49.698695 GiB, A+B 파일 53,382,844,864 B다. M은 4,910,913,024개 원소다. 파일명에 있는 `Q4_K_XL`, `Q8_0`를 개별 텐서의 형식으로 가정하면 안 된다. 양자화 텐서는 `K%32=0`이다. (`ggml/include/ggml.h:219,227,258`, `ggml/src/ggml-common.h:237–242,274–279`, `ggml/src/ggml.c:672–676,746–765`, `N7:84–88`, `N5:271–276`, `P2:705–773`)

### 2.2 KV 전체와 블록 집합

표에서 모델별 키의 접두사는 `nemochonk.`다. 실수 설정은 디스크 f32다. 정수 크기와 배열 원소형은 개별 키의 태그를 따른다. 아래 소수 일부는 가독성을 위해 반올림했다. 67개는 A의 KV 수이며 B의 분할 표식 3개가 별도로 있다. (`N7:15–83`, `Arch:169,263,355–357,383,430`, `N:5–82`, `P1:660–702`)

| 원본 레코드 | 필드와 값 |
|---|---|
| `A:K1–4` | `general.architecture=nemochonk`, `type=model`, `name=NemoChonk-Nano-95B-A7B-Preview`, `size_label=95B-A7B` |
| `A:K5–9` | `general.license=other`, `license.name=mistral-5-ecosystem-open-weight-license`, `license.link`는 K64 경로 뒤 `/blob/main/LICENSE.md`, `tags=[unsloth]`, `languages` 문자열 49개(순서는 P2 출력) |
| `A:K10–13` | `block_count=40`, `context_length=1048576`, `embedding_length=3072`, `feed_forward_length[i]=12288·1_D(i)` |
| `A:K14–19` | `attention.head_count=16`, `attention.head_count_kv[i]=1_Q(i)`, `rope.freq_base=10000`, `attention.layer_norm_rms_epsilon=1e-5`, `attention.key_length=value_length=256` |
| `A:K20–23` | `expert_count=512`, `expert_used_count=10`, `expert_shared_count=1`, `expert_feed_forward_length[i]=4096·1_X(i)` |
| `A:K24–27` | `expert_weights_scale=3.1600000858306885`, `expert_weights_norm=true`, `expert_gating_func=2`(sigmoid), `moe_latent_size=768` |
| `A:K28–31` | `attention.indexer.{head_count,key_length,top_k}=(4,128,2048)`, `attention.layer_norm_epsilon=1e-6` |
| `A:K32–38` | `ssm.{conv_kernel,group_count,state_size,time_step_rank,inner_size}=(4,24,128,24,1536)`, `router_bias_space=score`, `hyper_connection.count=3` |
| `A:K39–45` | `tokenizer.ggml.{model,pre,merges}`는 gpt2, tekken-num3, 532,391쌍. `{bos,eos,unknown,padding}_token_id` 순서로 1,2,0,11 |
| `A:K46–51` | `tokenizer.ggml.{tokens,scores,token_type}` 각각 262,144개, `vocab_size=262144`, `tokenizer.ggml.add_bos_token=true`, `add_eos_token=false` |
| `A:K52–56`, `B:K1–3` | `general.quantization_version=2`, `general.file_type=38`. `split.{no,tensors.count,count}`는 A=(0,1048,2), B=(1,1048,2) |
| `A:K57–60` | `tokenizer.chat_template` 10,060 B(§6), `general.{basename,quantized_by,repo_url}`는 NemoChonk-Nano, Unsloth, `https://huggingface.co/unsloth` |
| `A:K61–64` | `general.base_model.count=1`, `.0.name=NemoChonk Nano 95B A7B Preview`, `.0.organization=Mistralai`, `.0.repo_url=https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview` |
| `A:K65–67` | `general.sampling.{temp,top_p,min_p}=(1,1,0.005)`. 요청이 덮어쓸 수 있는 메타데이터 값 |

**KV 타입과 텐서 타입은 별도 열거형이다.** A에서 K54,56은 u16, K55는 i32, K16,17,24,31,65…67은 f32, K25,50,51은 bool이다. 나머지 스칼라 수는 u32다. 배열은 type 9 뒤에 u32 원소형, u64 길이가 온다. K8,9,41,46은 문자열 배열(type 8), K13,15,23,47,48은 i32 배열(type 5)이다. 특히 `scores`는 i32를 읽어 float로 변환한다. B의 세 항목은 u16, i32, u16이다. (`ggml/include/gguf.h:53–68`, `Vocab:2889–2907,2937–2945`, `P1:660–702`, `P2:705–773`)

M의 KV는 A에서 `split.*` 세 개를 빼고 `M:K20 nextn_predict_layers=1`을 더한 65개다. `M:K4,K10,K54`는 각각 `512x1.7B`, 41, 7이다. 배열 `M:K13,K15,K24`는 A의 40개 항목 뒤에 0, 1, 4096을 각각 덧붙인다. 나머지 공통 키의 값과 토크나이저는 동일하다. (`N5:204–273`, `M:K1–65`, `P1:660–702`, `P2:705–773`)

**정확한 전개 규칙**은 다음과 같다. 블록 번호는 0부터다. G는 전역 이름을 그대로 쓰고 나머지는 집합의 각 i에 대해 `blk.{i}.`를 앞에 붙인다. M 표의 G는 M 전용 전역 텐서다. (`A:K13,K15,K23`, `N:59–81,100–184`, `P2:705–773`)

```text
U = 0..39                                              (40)
Q = {3,7,12,17,22,27,32,36}                            ( 8)  MQA
S = U \ Q                                              (32)  GDP
D = {0,1,38,39}                                        ( 4)  dense
X = {3,4,5,7,8,9,10,12,13,14,15,17,18,19,20,
     22,23,24,25,27,28,29,30,32,33,34,36,37}           (28)  MoE
F = D ∪ X                                              (32)  FFN
U \ F = {2,6,11,16,21,26,31,35}                        ( 8)  GDP only
M = {40}                                               ( 1)  draft
```

본체의 교차 분류는 GDP+dense 4층×21개, GDP 단독 8층×15개, GDP+MoE 20층×30개, MQA+MoE 8층×30개다. 전역 4개와 합쳐 1,048개다. `A:T5–946`은 0…35층, `A:T947–952`와 `B:T1–24`는 36층, `B:T25–54`는 37층, `B:T55–96`은 38…39층이다. (`P2:705–773`, `Arch:611–614,650–651,701,917`)

### 2.3 본체 1,048개

각 행의 첫 열은 그 그룹의 첫 descriptor다. 같은 키가 두 번 나오면 집합에 따라 shape가 달라진다. 그룹 내 모든 레코드의 `type, shape, nb`가 같음을 검사했다. (`N:84–185`, `P2:705–773`)

| 첫 T | 집합 | 키 | ne | type | 수 | 개당 B | 합계 B |
|---|---|---|---|---:|---:|---:|---:|
| A:T1 | G | `hc_head_read.weight` | 3 | 0 | 1 | 12 | 12 |
| A:T2 | G | `output.weight` | 3072×262144 | 8 | 1 | 855,638,016 | 855,638,016 |
| A:T3 | G | `output_norm.weight` | 3072 | 0 | 1 | 12,288 | 12,288 |
| A:T4 | G | `token_embd.weight` | 3072×262144 | 8 | 1 | 855,638,016 | 855,638,016 |
| A:T5 | S | `attn_gate.weight` | 3072×1536 | 8 | 32 | 5,013,504 | 160,432,128 |
| A:T6 | S | `attn_k.weight` | 3072×9216 | 8 | 32 | 30,081,024 | 962,592,768 |
| A:T7 | U | `attn_norm.weight` | 3072 | 0 | 40 | 12,288 | 491,520 |
| A:T8 | S | `attn_output.weight` | 1536×3072 | 8 | 32 | 5,013,504 | 160,432,128 |
| A:T9 | S | `attn_q.weight` | 3072×3072 | 8 | 32 | 10,027,008 | 320,864,256 |
| A:T10 | S | `attn_v.weight` | 3072×4608 | 8 | 32 | 15,040,512 | 481,296,384 |
| A:T11 | D | `ffn_down.weight` | 12288×3072 | 8 | 4 | 40,108,032 | 160,432,128 |
| A:T12 | F | `ffn_norm.weight` | 3072 | 0 | 32 | 12,288 | 393,216 |
| A:T13 | D | `ffn_up.weight` | 3072×12288 | 8 | 4 | 40,108,032 | 160,432,128 |
| A:T14 | U | `hc_attn_mix.weight` | 3×3 | 0 | 40 | 36 | 1,440 |
| A:T15 | U | `hc_attn_read.weight` | 3 | 0 | 40 | 12 | 480 |
| A:T16 | U | `hc_attn_write.weight` | 3 | 0 | 40 | 12 | 480 |
| A:T17 | F | `hc_ffn_mix.weight` | 3×3 | 0 | 32 | 36 | 1,152 |
| A:T18 | F | `hc_ffn_read.weight` | 3 | 0 | 32 | 12 | 384 |
| A:T19 | F | `hc_ffn_write.weight` | 3 | 0 | 32 | 12 | 384 |
| A:T20 | S | `ssm_a.weight` | 24 | 0 | 32 | 96 | 3,072 |
| A:T21 | S | `ssm_alpha.weight` | 3072×24 | 8 | 32 | 78,336 | 2,506,752 |
| A:T22 | S | `ssm_beta.weight` | 3072×72 | 8 | 32 | 235,008 | 7,520,256 |
| A:T23 | S | `ssm_conv1d.weight` | 4×16896 | 0 | 32 | 270,336 | 8,650,752 |
| A:T24 | S | `ssm_dt.bias` | 24 | 0 | 32 | 96 | 3,072 |
| A:T25 | S | `ssm_norm.weight` | 1536 | 0 | 32 | 6,144 | 196,608 |
| A:T62 | Q | `attn_k.weight` | 3072×256 | 8 | 8 | 835,584 | 6,684,672 |
| A:T64 | Q | `attn_output.weight` | 4096×3072 | 8 | 8 | 13,369,344 | 106,954,752 |
| A:T65 | Q | `attn_q.weight` | 3072×4096 | 8 | 8 | 13,369,344 | 106,954,752 |
| A:T66 | Q | `attn_v.weight` | 3072×256 | 8 | 8 | 835,584 | 6,684,672 |
| A:T67 | X | `exp_probs_b.bias` | 512 | 0 | 28 | 2,048 | 57,344 |
| A:T68 | X | `ffn_down_exps.weight` | 4096×768×512 | 39 | 28 | 855,638,016 | 23,957,864,448 |
| A:T69 | X | `ffn_down_shexp.weight` | 4096×3072 | 8 | 28 | 13,369,344 | 374,341,632 |
| A:T70 | X | `ffn_gate_inp.weight` | 3072×512 | 0 | 28 | 6,291,456 | 176,160,768 |
| A:T71 | X | `ffn_latent_down.weight` | 3072×768 | 8 | 28 | 2,506,752 | 70,189,056 |
| A:T72 | X | `ffn_latent_up.weight` | 768×3072 | 8 | 28 | 2,506,752 | 70,189,056 |
| A:T74 | X | `ffn_pre_exp_norm.weight` | 3072 | 0 | 28 | 12,288 | 344,064 |
| A:T75 | X | `ffn_routed_norm.weight` | 768 | 0 | 28 | 3,072 | 86,016 |
| A:T76 | X | `ffn_up_exps.weight` | 768×4096×512 | 39 | 28 | 855,638,016 | 23,957,864,448 |
| A:T77 | X | `ffn_up_shexp.weight` | 3072×4096 | 8 | 28 | 13,369,344 | 374,341,632 |
| A:T84 | X | `hc_moe_read.weight` | 3 | 0 | 28 | 12 | 336 |
| A:T85 | Q | `indexer.attn_k.weight` | 3072×128 | 8 | 8 | 417,792 | 3,342,336 |
| A:T86 | Q | `indexer.attn_q_b.weight` | 3072×512 | 8 | 8 | 1,671,168 | 13,369,344 |
| A:T87 | Q | `indexer.k_norm.bias` | 128 | 0 | 8 | 512 | 4,096 |
| A:T88 | Q | `indexer.k_norm.weight` | 128 | 0 | 8 | 512 | 4,096 |
| A:T89 | Q | `indexer.proj.weight` | 3072×4 | 0 | 8 | 49,152 | 393,216 |
| A:T90 | Q | `indexer.q_norm.bias` | 3072 | 0 | 8 | 12,288 | 98,304 |
| A:T91 | Q | `indexer.q_norm.weight` | 3072 | 0 | 8 | 12,288 | 98,304 |

### 2.4 MTP 29개

`M:T3–29`는 40번 블록 전체다. `nextn.eh_proj`만 입력 폭이 두 배이고 HC 텐서는 없다. (`N:89–115,135–151,167–184`, `P2:705–773`)

| T | 집합 | 키 | ne | type | 수 | 개당 B | 합계 B |
|---|---|---|---|---:|---:|---:|---:|
| M:T1 | G | `output.weight` | 3072×262144 | 8 | 1 | 855,638,016 | 855,638,016 |
| M:T2 | G | `token_embd.weight` | 3072×262144 | 8 | 1 | 855,638,016 | 855,638,016 |
| M:T3 | M | `attn_k.weight` | 3072×256 | 8 | 1 | 835,584 | 835,584 |
| M:T4 | M | `attn_norm.weight` | 3072 | 0 | 1 | 12,288 | 12,288 |
| M:T5 | M | `attn_output.weight` | 4096×3072 | 8 | 1 | 13,369,344 | 13,369,344 |
| M:T6 | M | `attn_q.weight` | 3072×4096 | 8 | 1 | 13,369,344 | 13,369,344 |
| M:T7 | M | `attn_v.weight` | 3072×256 | 8 | 1 | 835,584 | 835,584 |
| M:T8 | M | `exp_probs_b.bias` | 512 | 0 | 1 | 2,048 | 2,048 |
| M:T9 | M | `ffn_down_exps.weight` | 4096×768×512 | 39 | 1 | 855,638,016 | 855,638,016 |
| M:T10 | M | `ffn_down_shexp.weight` | 4096×3072 | 8 | 1 | 13,369,344 | 13,369,344 |
| M:T11 | M | `ffn_gate_inp.weight` | 3072×512 | 0 | 1 | 6,291,456 | 6,291,456 |
| M:T12 | M | `ffn_latent_down.weight` | 3072×768 | 8 | 1 | 2,506,752 | 2,506,752 |
| M:T13 | M | `ffn_latent_up.weight` | 768×3072 | 8 | 1 | 2,506,752 | 2,506,752 |
| M:T14 | M | `ffn_norm.weight` | 3072 | 0 | 1 | 12,288 | 12,288 |
| M:T15 | M | `ffn_pre_exp_norm.weight` | 3072 | 0 | 1 | 12,288 | 12,288 |
| M:T16 | M | `ffn_routed_norm.weight` | 768 | 0 | 1 | 3,072 | 3,072 |
| M:T17 | M | `ffn_up_exps.weight` | 768×4096×512 | 39 | 1 | 855,638,016 | 855,638,016 |
| M:T18 | M | `ffn_up_shexp.weight` | 3072×4096 | 8 | 1 | 13,369,344 | 13,369,344 |
| M:T19 | M | `indexer.attn_k.weight` | 3072×128 | 8 | 1 | 417,792 | 417,792 |
| M:T20 | M | `indexer.attn_q_b.weight` | 3072×512 | 8 | 1 | 1,671,168 | 1,671,168 |
| M:T21 | M | `indexer.k_norm.bias` | 128 | 0 | 1 | 512 | 512 |
| M:T22 | M | `indexer.k_norm.weight` | 128 | 0 | 1 | 512 | 512 |
| M:T23 | M | `indexer.proj.weight` | 3072×4 | 0 | 1 | 49,152 | 49,152 |
| M:T24 | M | `indexer.q_norm.bias` | 3072 | 0 | 1 | 12,288 | 12,288 |
| M:T25 | M | `indexer.q_norm.weight` | 3072 | 0 | 1 | 12,288 | 12,288 |
| M:T26 | M | `nextn.eh_proj.weight` | 6144×3072 | 8 | 1 | 20,054,016 | 20,054,016 |
| M:T27 | M | `nextn.enorm.weight` | 3072 | 0 | 1 | 12,288 | 12,288 |
| M:T28 | M | `nextn.hnorm.weight` | 3072 | 0 | 1 | 12,288 | 12,288 |
| M:T29 | M | `nextn.shared_head_norm.weight` | 3072 | 0 | 1 | 12,288 | 12,288 |

### 2.5 양자화 주소, UE8M0 표본과 포화 경계

행렬 `[K,N,E]`에서 전문가 e, 출력 n, 입력 k의 F32 바이트 주소는 `physical+4·((e·N+n)·K+k)`다. 양자화 형식의 블록 번호는 `(e·N+n)·(K/32)+⌊k/32⌋`다. 전역 2D 행렬은 e=0이다. Q8_0은 해당 34 B의 `fp16_le(d)·int8(q[k%32])`다. MXFP4는 해당 17 B의 첫 바이트를 지수 a로, 다음 16바이트를 q로 읽는다. `i=k%32`, `code=(q[i%16] >> (4·⌊i/16⌋)) & 15`, `w=ldexp(LUT[code],a−128)`다. 두 영점은 모두 0이다. (`ggml/src/ggml.c:672–676`, `ggml/src/ggml-quants.c:556–589`, `ggml/src/ggml-common.h:1160–1165`, `C/dequantize.cuh:489–499`)

```text
LUT = [0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12]   # 2 × E2M1
up   K=768   N=4096  row=24×17=408 B
down K=4096  N=768   row=128×17=2176 B
one matrix / expert = 98,304 blocks = 1,671,168 B
up + down / expert = 3,342,336 B = 3.1875 MiB
512 experts / layer = 1,711,276,032 B = 1,632 MiB
```

**실측 방법.** `A+B`의 type 39 전부 56개와 M의 2개 각각에서 전문가 ID `0,73,146,219,292,365,438,511`을 고정하고 각 행렬 98,304블록을 모두 읽었다. 첫 스케일 주소는 `physical+1,671,168·id`이며 이후 17 B 간격이다. 본체 표본은 44,040,192 / 2,818,572,288블록(1/64), M은 1,572,864 / 100,663,296블록이다. 총 45,613,056개에서 **a=0, 1, 255 및 126 이상은 각각 0회**였다. 고정 간격 표본이므로 미선택 ID까지 부재를 보장하지 않는다. (`A:T68,T76`, `B:T1,T9,T32,T40`, `M:T9,T17`, `P3:776–801`)

| 원본과 방향 | min…max | 62…79 | 80…99 | 100…117 | 118…119 | 120 | 121 | 122…125 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 본체 up | 62…123 | 9,783 | 170,484 | 257,765 | 376,957 | 17,094,349 | 4,101,981 | 8,777 |
| 본체 down | 118…125 | 0 | 0 | 0 | 84,393 | 17,064,323 | 4,857,595 | 13,785 |
| M up | 75…123 | 24 | 72 | 72 | 0 | 6,438 | 654,377 | 125,449 |
| M down | 120…125 | 0 | 0 | 0 | 0 | 3,343 | 641,997 | 141,092 |

아래는 각 방향 786,432블록의 별도 검산이다. 주소는 해당 파일 기준 expert 0의 시작 B다. 62는 본체 up에서 6회(15,19,20층에 출현), 125는 본체 down에서 8회다. 본체 표본의 97.907%가 120 또는 121이지만 스케일 전체 폭은 **2⁻⁶⁵…2⁻²**다. FP16으로 먼저 내리거나 Wave 1B의 UE4M3 변환을 일괄 적용하면 작은 스케일을 잃는다. (`P3:776–801`, `A:T407,T512,T542`, `H:89–103,278–280`)

| 층 | up T / 주소 | down T / 주소 | up 범위 / a<120 | down 범위 / a<120 |
|---|---|---|---:|---:|
| 3 | A:T76 / 2,997,107,840 | A:T68 / 2,116,767,872 | 63…122 / 227,966 | 118…122 / 4,537 |
| 17 | A:T451 / 23,055,268,512 | A:T443 / 22,174,928,544 | 63…122 / 7,580 | 119…122 / 3,170 |
| 37 | B:T40 / 2,697,048,992 | B:T32 / 1,816,709,024 | 72…122 / 9,956 | 119…124 / 1,932 |
| 40 | M:T17 / 2,639,230,784 | M:T9 / 1,758,890,816 | 75…123 / 168 | 120…125 / 0 |

**구현 계약.** 적재하면서 각 블록을 검사한다. 원본 CPU의 half-scale 함수는 a=0,1에서 FP32 비트 `0x00200000,0x00400000`을 쓴다. UE8M0 자체의 a=0은 2⁻¹²⁷이다. 255는 예약 NaN 코드로 로더가 거부해야 한다. 일반 CPU 변환의 NaN 분기가 주석 처리되어 있고 half-scale 식도 NaN을 만들지 않으므로 변환기에 검사를 위임하지 않는다. (`ggml/src/ggml-impl.h:494–553`, `ggml/src/ggml-quants.c:5560–5567,5755–5757`, `C/common-float.cuh:5–20`)

- 2…252는 `bit_cast<float>((u32(a)−1)<<23)`로 LUT의 배율을 만든다. 0,1은 위 상수와 서브노멀을 보존하는 경로를 사용한다. 253,254는 코드별 FP32 범위를 검사한다. 큰 scale과 정수 내적을 먼저 곱할 때의 overflow도 검사하고 필요하면 FP64 `ldexp` 참조로 재계산한다. 표본 밖의 지수나 비유한 값은 계수하고 비유한 가중치·출력은 적재 또는 요청을 실패시킨다. (설계, `bench/05_avx512_mxfp4.cpp:23–53,94–101`, `ggml/src/ggml-impl.h:532–550`)
- VNNI는 LUT를 i16으로 확장하고 32개씩 `vpdpwssd`를 **0에서 시작**한다. 두 원소당 최대 `2×12×32768=786432`, 블록 전체 절댓값 상한 12,582,912로 i32가 안전하다. 서로 다른 지수의 정수 합을 섞지 않는다. 블록별 FP32 환산은 `sum_i32·2^(a−128)·s_x`다. (`bench/05_avx512_mxfp4.cpp:17–21,40–53`, `H:278–280`)
- Wave 1B 코드는 `hidden=4096, intermediate=768` 순서로 시작한다. 합성 루프는 4096→768→4096이고 활성화가 빠졌다. 총 weight traffic은 동일하다. 실모델은 768→4096→768이다. 합성 입력의 1/128 고정 척도는 [−256,255.9921875], down 입력의 1/1024는 [−32,31.9990234375]만 표현한다. §3.4의 출력은 FP32에서 [0,256]까지다. 최근접 짝수 반올림 시 `φ(z)≥32767.5/1024`, 즉 `z≥16·atanh(√(32767.5/1024)/16)≈5.91193423`부터 i16 양의 포화가 시작된다. (`bench/05_avx512_mxfp4.cpp:13–15,67–92`, `H:263–280`, `N:25–26,180–181`, `P3:804–815`)
- 실제 up의 expert 0 첫 256행에서 `max_{‖x‖∞≤1} w·x=Σ|w|`를 계산했다. 각 행에 그 행의 부호를 맞춘 입력을 상정한다. 3층은 최댓값 21.4609375, 경계 이상 217행, 17층 14.1796875 / 256행, 37층 19.24609375 / 255행, M 37.890625 / 256행이다. **고정 척도가 안전하다는 가설을 반박하는 가중치 검사**다. 실제 토큰별 포화 빈도는 활성값을 관찰해야 알 수 있다. (`A:T76,T451`, `B:T40`, `M:T17`, `P3:804–815`)
- 따라서 동적 i16 실험 경로는 토큰별 latent와 (토큰,전문가)별 활성화에 각각 `m=max|x|`, `s_x=m/32767`, `q=roundEven(x/s_x)`를 쓴다. m=0이면 `s_x=1, q=0`, 비유한 값·척도 underflow·변환 전 범위 초과는 별도 계수하고 FP32로 처리한다. i16 캐스트 전 검사하며 silent clamp는 금지한다. 정적 down 척도가 필요하면 `256/32767` 이상으로 잡는다. 허용 오차는 실기 A/B로 정하며 정밀 참조는 입력을 재양자화하지 않는다. (설계, `H:280–291`, `P3:804–815`)

## 3. 본체 40블록의 정방향

`Arch:169,1512–1543`, `Model:236–237,3497–3500,3523–3543,3566–3587`가 `nemochonk`를 hybrid+indexer 메모리에 연결한다. `n_head_kv(i)==0`이 GDP 판정식이다. 본체에는 `n_layer_nextn=0`, 초안에는 1을 써서 `n_layer=n_layer_all−n_layer_nextn=40`을 얻는다. (`N:34–81`, `HP:375–377`, `A:K10,K15`, `M:K10,K20`)

**표기와 정밀도.** D=3072(집합 D와 구분), T=이번 마이크로배치 토큰 수, B=시퀀스 수다. 토큰 축을 생략한 수식은 열별로 계산한다. `P(W,x)[n]=Σ_k decode(W[k,n])·x[k]`, `P_e`는 세 번째 축 e의 slice다. 아래 W 이름에서 `blk.i.`와 `.weight`를 생략한다. LoRA·추가 스케일 없는 파일의 참조는 §2.5의 가중치를 풀어 F32로 누산한다. 실제 backend의 활성값 양자화와 축약 순서는 §4.2에서 별도로 고정한다. (`G:1922–1938,2016–2023,2049–2081`, `C/norm.cu:11–56,142–222`)

```text
RMS_w(x) = w ⊙ x / sqrt(mean(x²) + εr)                 εr = A:K17 = f32(1e-5)
LN_w,b(x) = w ⊙ (x−μ) / sqrt(mean((x−μ)²) + εl) + b    μ = mean(x), εl = A:K31 = f32(1e-6)
σ(x) = 1/(1+exp(−x))      SiLU(x) = x·σ(x)
softplus(x) = x if x>20 else log1p(exp(x))
L2(x) = x/sqrt(Σx²+1e−6) = RMS_without_weight(x,1e−6/128)/sqrt(128)
```

분모의 통계는 각 벡터의 `ne[0]` 위에서 계산한다. `L2`는 일반 `ggml_l2_norm`의 max 방식과 다르다. GDP에서 실제 그래프의 RMS→scale 순서까지 보존할 수 있다. (`src/models/models.h:13–18`, `C/norm.cu:222,431–459`, `C/unary.cuh:98–100`, `C/unary.cu:95–97`)

### 3.1 3-way HyperConnections와 전체 순서

`S[s,d,t]`의 ggml 연속 오프셋은 `s+3·(d+3072·t)`다. 동일한 (d,t)의 세 스트림 값이 연속한다. `r,w`는 길이 3, `A`는 `[src,dst]` 3×3이다. 입력은 Q8_0 token row 또는 지정된 raw embedding이다. (`N:89–114,192–257`, `G:2862–2881,3013–3048`, `A:T1–4,T14–19,T84`)

```text
read(S,r,norm) = RMS_norm(Σ_s r[s]·S[s,:,:])
write(S,A,w,u)[j,d,t] = Σ_s A[s,j]·S[s,d,t] + w[j]·u[d,t]

S[s,:,t] = decode(token_embd[:,token[t]])    for s = 0,1,2
for i = 0..39:
    x = read(S,hc_attn_read,attn_norm)
    if i in X: z = read(S,hc_moe_read,ffn_pre_exp_norm)
    a = GDP_i(x) if i in S_layers else MQA_i(x)
    S = write(S,hc_attn_mix,hc_attn_write,a)
    if i in F:
        y = read(S,hc_ffn_read,ffn_norm)
        u = Dense_i(y) if i in D_layers else MoE_i(y,z)
        S = write(S,hc_ffn_mix,hc_ffn_write,u)
h = read(S,hc_head_read,output_norm)            # 3072 × T
logits = P(output,h[:,out_ids])                # 262144 × requested rows
```

`S_layers,D_layers`는 §2.2의 S,D다. `write`는 기존 S 전체를 읽은 후 갱신한다. mix 자체가 잔차 경로이고 읽기·쓰기 벡터에 sigmoid, softmax, 1/3을 붙이지 않는다. `hc_moe_read`에는 별도 write가 없다. `t_h_nextn`은 마지막 정규화 후, 출력 행렬 전의 h다. `crop_before_nextn`과 `crop_after_nextn`에 맞춰 초안에서 필요로 하는 행은 logits를 자르기 전에 보존한다. (`N:194–211,217–257`)

**Qwen4와의 공통점과 차이.** 양쪽 모두 여러 스트림을 하나의 서브레이어 입력으로 읽고 출력으로 갱신한다. Qwen4의 4×2048 구성은 각 스트림을 RMS 정규화한 후 펼쳐 low-rank down/4 → SiLU → up → sigmoid로 feature별 게이트를 만들고 평균한다. 정규화 후 펼친 벡터를 n이라 하면 주입은 `S_j+2·σ((W_inject·n)_j/4)·u`다. NemoChonk는 학습된 상수의 선형 결합 뒤 RMS, 전 스트림 3×3 혼합과 선형 주입이다. Qwen4 HC의 저랭크 게이트 또는 identity 잔차 커널을 그대로 쓰지 않는다. (`Qref:65–68,95–98,291–306`, `Q4:46–55,377–466`, `N:217–244`)

### 3.2 GDP / SSM 32층

한 층의 `H=24, d=128, v=1536/24=64, r=3, k=4`다. `dt_rank=24`이고 세 번의 업데이트 수는 소스의 `ssm_householder_count=3`에서 온다. 각 시퀀스마다 길이 Tₛ를 동일하게 맞추고 `T=Tₛ·B`, `token=t+Tₛ·seq`로 평탄화한다. 길이가 다르면 같은 길이끼리 나눈다. (`N:11–16,25,34–40,117–134,354–363`, `Idx:78–105`, `A:K32–36`)

**투영과 causal depthwise convolution.** `p_t=concat(P(attn_q,x_t),P(attn_k,x_t),P(attn_v,x_t))`의 구간 길이는 3072,9216,4608이다. 채널 c마다 `u_t[c]=SiLU(Σ_{j=0}³ ssm_conv1d[j,c]·p_{t−3+j}[c])`. 새 시퀀스의 과거는 0으로 두고 매 토큰 뒤 직전 3개의 **투영 원본**만 저장한다. 마이크로배치에서는 [3,16896,B] 과거와 [Tₛ,16896,B]의 concat 끝 3행을 복사한다. (`N:365–369`, `Δ:53–81`, `C/ssm-conv.cu:32–60`)

```text
0 ≤ h < 24, 0 ≤ j < 3, slice 시작:끝은 반개구간
q_h   = L2(u[128h : 128(h+1)])
k_jh  = L2(u[3072+128(24j+h) : 3072+128(24j+h+1)])
v_jh  = u[12288+64(24j+h) : 12288+64(24j+h+1)]
β_jh  = σ(P(ssm_beta,x)[24j+h])
g_h   = softplus(P(ssm_alpha,x)[h]+ssm_dt.bias[h]) · ssm_a[h]
gate  = SiLU(P(attn_gate,x))
```

q와 k는 각각 128개마다 정규화한다. v에는 L2를 적용하지 않는다. `ssm_a`는 저장값 그대로 곱한다. `ssm.decay_min` 키가 없어서 기본 0이며 `min<0`일 때만 수행하는 clamp는 생략한다. (`N:16,371–387`, `src/llama-hparams.h:218–219`, `A:K1–67`)

**상태 전이.** 편의상 h,t,seq를 생략한다. SSM 상태를 `Z[row,col]`로 두며 연속축 row가 key 성분이다. 참조 커널에서는 128×128을 사용해 value 뒤쪽 64개를 0으로 채운다. 초기 Z는 0이다. 각 토큰마다 아래 세 단계를 순서대로 한 번씩 수행한다. (`N:385–400`, `Δ:8–50,287–318`, `C/gated_delta_net.cu:228–255,505–519`)

```text
for j = 0,1,2:                              # flattened time = 3t+j
    λ = exp(g_h) if j==0 else 1
    k = k_jh
    v = [v_jh ; zeros(64)]
    δ = β_jh · (v − λ · (Zᵀ k))
    Z = λ · Z + k δᵀ
    if j==2: o_h = (Zᵀ q_h)[0:64] / sqrt(128)
a_h = o_h ⊙ gate[64h : 64(h+1)]
b_h = a_h / sqrt(mean_64(a_h²)+εr)
GDP(x) = P(attn_output, concat_h(b_h) ⊙ ssm_norm)
```

첫 substep만 감쇠한다. q를 앞에 두 칸 0으로 pad하므로 세 번째 갱신 **후**에만 읽는다. `1/√128`이 gate 곱과 RMS보다 앞이다. 뒤쪽 64열은 초깃값과 v가 0이면 귀납적으로 0이라 직사각형 커널도 가능하다. 기본 예산과 checkpoint 호환 경로는 정사각형을 유지한다. (`N:385–404`, `C/gated_delta_net.cu:231–255,427`)

| F32 상태 | 시퀀스당 층별 B | 시퀀스당 32층 B | TP rank당 32층 B |
|---|---:|---:|---:|
| R, `3×16896` | 202,752 | 6,488,064 | 3,244,032 |
| Z, `128×128×24` | 1,572,864 | 50,331,648 | 25,165,824 |
| **합계** | **1,775,616** | **56,819,712 = 54.1875 MiB** | **28,409,856 = 27.09375 MiB** |

R의 층 내부 F32 주소는 `lag+3·(c+16896·seq)`, Z는 `row+128·(col+128·(h+24·seq))`다. TP 시 c와 h를 로컬 재배열하고 16896과 24를 반으로 줄인다. 한 GPU의 4시퀀스는 108.375 MiB, 두 장 합계 216.75 MiB다. KV 길이와 독립이며 롤백 복사본은 별도다. (`HP:240–243,280–282`, `C/gated_delta_net.cu:98–114`, `Δ:66–78`, `Model:3577–3582`, `N7:181–183`, `P4:818–864`)

### 3.3 Sparse-indexed MQA 8층

`x`는 §3.1의 attention 입력이다. head별 `Q_h=P(attn_q,x)[256h:256(h+1)]`, `h=0…15`이고 `K=P(attn_k,x)`와 `V=P(attn_v,x)`는 각각 256짜리 한 벡터다. K,V를 16개 질의가 공유한다. GGUF의 `rope.freq_base`와 무관하게 이 아키텍처의 `rope_type=NONE`이다. Q/K에 회전, 별도 QK 정규화, attention gate를 추가하지 않는다. (`N:135–151,287–294`, `Model:3895–3908`, `N7:131,176–180`)

1. 토큰별 `κ=LN_indexer.k_norm(P(indexer.attn_k,x))`를 만든다. LN의 γ,β는 모두 128이다. **항상** 현재 κ를 K와 같은 슬롯에 쓴다. attention K,V도 현재 슬롯에 저장하고 이 토큰을 포함하여 읽는다. 별도 index cache는 K만 있고 `type_k`를 따른다. 기준은 K,V,κ 모두 F16이다. (`N:321–335`, `G:3615–3631`, `Idx:50–71,124–135`, `src/llama-context.cpp:4851–4852`)
2. `m_t[p]`는 비어 있거나 패딩, 다른 시퀀스, 미래 위치면 −∞이고 나머지는 0이다. 분기 기준은 실제 문장 길이가 아니라 `idx.get_n_kv()`다. 기본 슬롯 경로에서는 stream별 최고 사용 칸+1을 256 단위로 올림하고 최소 256, 최대 용량으로 제한한 뒤 stream 최대를 쓴다. `n_kv≤2048`이면 아래 index 질의·점수·선택을 건너뛰고 `m′=m`을 사용한다. (`KV:1316–1330,1819–1846,1869–1877,3198–3217`, `N:331–345`)
3. 그보다 크면 아래 식을 적용한다. `LN_indexer.q_norm`은 투영 **전 3072축**의 γ,β를 모두 쓴다. `w`는 원래 x에서 얻은 부호 있는 가중치다. ggml의 `q′,keys,w` 형상은 각각 `[128,4,tokens,streams]`, `[128,1,n_kv,streams]`, `[4,tokens,1,streams]`다. (`N:337–351`, `C/lightning-indexer.cu:466–491,512–519,678–711`)

```text
q′ = reshape_128×4(P(indexer.attn_q_b,LN_indexer.q_norm(x)))
w  = P(indexer.proj,x) / sqrt(128·4)
score_t[p] = f16(m_t[p]) + Σ_{a=0}³ w_t[a]·max(0, q′_t[:,a]·κ[p])
I_t = top_2048_indices(score_t)
m′_t[p] = m_t[p] + (0 if p ∈ I_t else −∞)

ℓ_h[p] = (Q_h·K[p])/16 + m′_t[p]
π_h[p] = exp(ℓ_h[p]−max ℓ_h) / Σ_j exp(ℓ_h[j]−max ℓ_h)
o_h    = Σ_p π_h[p] V[p]
MQA(x) = P(attn_output, concat_{h=0..15}(o_h))
```

4. 하나의 집합 I를 모든 본체 질의 head가 쓴다. 선택된 2,048개 중 원래 금지된 칸은 계속 −∞다. 원본은 top-k mask를 raw mask에 더하고 FA 또는 softmax로 넘긴다. 최적화 시 동일한 **유효 집합**만 gather한다. 타이는 작은 물리 열 번호 우선으로 정하고 집합 비교 시 정렬한다. CUDA radix는 이 기준이고 CUB는 출력 순서를 보장하지 않으므로 경계 동점인 경우 대상 backend의 집합도 비교한다. 유효 칸이 전혀 없는 패딩 질의는 처리하지 않는다. (`G:3311–3315,3399–3421,3627–3640,3738–3770`, `C/top-k.cu:53–60,217–247,342–376`)

**메모리.** 설계상 한 rank에서 Q의 오름차순 층 인덱스 ℓ과 물리 슬롯 p에 대해 `t=ℓ·C+p`로 둔다. 독립 F16 배열 K,V의 원소 오프셋은 `256·t+d`, κ는 `128·t+d`다. 슬롯 소유 시퀀스와 position은 별도 관리한다. 층·칸당 `(256+256+128)×2=1280 B`, 8층 10,240 B다. unified는 시퀀스 합계 C칸으로, 65,536칸은 640 MiB, 131,072칸은 1,280 MiB, 1,048,576칸은 10 GiB다. TP 설계에서는 두 장에 각각 이 용량을 둔다. top-k는 저장량을 제한하지 않는다. KV 복사·삭제·rollback 시 index 슬롯과 위치 및 sequence 소유권도 함께 바꾼다. (`N7:176–189`, `src/llama-context.cpp:447–458`, `Idx:130–135,188–217,259–285`)

**Qwen4 QSA와 비교.** 둘 다 별도 index K, rectified dot, top-k와 causal mask를 쓴다. 이 저장소의 Qwen4도 4×128 index 질의를 쓰며 4칸씩 묶어 최대 512그룹을 고른다. QSA는 연속 블록 raw key의 평균→RMS→첫 위치 RoPE, 질의 투영→RMS→RoPE, 고정 `1/√d`로 합산한다. `top_k/compress_ratio`개 블록을 고른 뒤 구성 칸과 불완전한 tail을 사용한다. NemoChonk는 LN과 학습된 `w_t`, 회전 없는 토큰별 선택을 쓴다. 최근 tail의 강제 포함도 없다. (`Qref:437–450,454–471`, `Q4:65–84,1000–1004,1033–1047,1108–1142,1215–1217`, `N:328–351`)

### 3.4 Dense 4층과 shortcut latent MoE 28층

세 경로의 공통 함수는 `φ(x)=square(ReLU(16·tanh(x/16)))`다. 순서는 `scale(1/16) → tanh → scale(16) → ReLU → sqr`다. Dense는 `P(ffn_down,φ(P(ffn_up,y)))` 한 쌍으로 3072→12288→3072다. 게이트 분기나 bias가 없다. (`N:25–26,164–166,241–253`, `G:2214–2219,2235–2244,2332–2339,2377–2384,2755–2763`)

**MoE의 두 입력을 구별한다.** `z`는 attention 전 shortcut의 `ffn_pre_exp_norm` 결과, `y`는 attention 후 `ffn_norm` 결과다. `ffn_gate_inp`는 F32 라우터다. `build_moe_ffn`에 전달된 `logits`가 `probs_in`으로 들어가서 latent 768을 다시 라우터에 넣지 않는다. `router_bias_space=score`, gating enum 2와 `expert_weights_norm_eps=0`이 다음 식을 고정한다. (`N:28–39,230–244,296–319`, `src/llama-hparams.h:16–20,142`, `G:2466–2478,2488–2491,2505–2511`)

```text
p = σ(P(ffn_gate_inp,z))                                  # 512
ids = argsort_desc(p + exp_probs_b.bias)[:10]             # selection only
s = max(Σ_{i∈ids} p[i], 0.00006103515625)                 # 2^-14
α_i = (p[i]/s) · f32(3.16)
l = P(ffn_latent_down,z)                                  # 768
u_i = φ(P_i(ffn_up_exps,l))                               # 4096
v_i = P_i(ffn_down_exps,u_i)                              # 768
r = Σ_{i∈ids} α_i · v_i
routed = P(ffn_latent_up,RMS_ffn_routed_norm(r))           # 768 → 3072
shared = P(ffn_down_shexp,φ(P(ffn_up_shexp,y)))           # 3072 → 4096 → 3072
MoE(y,z) = shared + routed
```

동점은 낮은 expert ID 우선이다. bias는 순위만 바꾼다. 분모 clamp가 작동하지 않으면 선택 가중치 합은 약 3.16이다. 별도 gate 전문가가 없고 가중치는 down **뒤**, RMS는 10개를 더한 **뒤** 한 번만 적용한다. CUDA 융합 경로에서는 선택된 expert 인덱스의 하위 5비트로 lane을 정해 p를 누적하고 warp 합산 후 clamp와 역수 곱을 적용한다. 비융합 그래프는 나눗셈을 쓴다. 참조 그래프의 합산 순서는 `ids[0]`부터 `ids[9]`까지다. shared는 항상 한 번, 자체 스케일 없이 더한다. `hc_ffn_write`는 이 합에 한 번만 적용한다. (`N:171–183,296–319`, `G:2549–2564,2580–2605,2660–2683,2755–2763,2781–2796,2820–2849`, `C/topk-moe.cu:226–239,269–300,326–356,428–429`)

## 4. TP=2, 양쪽 GPU의 LRU, CPU 비동기 실행

이 절의 배치·예산·스케줄은 **Phase 3 설계**다. 원본의 계산 순서 중 의존성이 없는 가지를 앞당긴다. CT211은 GPU당 16,311 MiB, 양방향 PHB P2P, 32 GiB cgroup이다. CPU 배정은 `8,11-15,24,27-31`의 물리 **6코어 × SMT 2**, 같은 L3 **32 MiB**를 기준으로 한다. (`R:4–8`, `H:15–17,48–63,342`, `N:229–253`)

### 4.1 배치와 통신 계약

`g`를 GPU에 모두 상주시킬 **라우팅 전문가 층 수**로 둔다. 기본 `g=12`에서 CPU 집합은 `[3,4,5,7,8,9,10,12,13,22,23,24,25,27,28,29]`이고 GPU 집합은 `[14,15,17,18,19,20,30,32,33,34,36,37]`이다. g=13,14는 비교를 위해 CPU 목록 뒤에서 29,28 순으로 옮긴다. 슬롯 적중률과 대기 시간을 수집한 후에만 이 순위를 바꾼다. 원본 배치는 `Run:13–22`, 계산은 `P4:818–864`와 `P5:867–923`에 있다.

rank p∈{0,1}는 분할 축 길이 L 중 `[p·L/2,(p+1)·L/2)`를 가진다. column parallel은 `ne[1]`, row parallel은 `ne[0]`를 나눈다. 다음은 `A:T1–952`·`B:T1–96`에 이 규칙을 적용한 **정렬 전, 한 장당** 합계다. (`N:84–185`, `P4:818–864`)

| 텐서 | rank별 저장과 연산 | B/rank |
|---|---|---:|
| `token_embd` | Q8_0 원본을 CPU에서 1회 보관. 해당 행 3,264 B를 양쪽에 보내 풀거나 CPU에서 풀어 보냄 | 0 |
| `output` | 어휘 행 131,072개씩. rank 1의 FP32 logits 절반을 0으로 모으고 원 순서로 샘플 | 427,819,008 |
| HC 전부, `attn_norm, ffn_norm, output_norm` | 양쪽 복제. 스트림 3개도 양쪽에서 동일하게 유지 | 901,692 |
| GDP 전용 투영과 SSM 전부 | 각 12그룹. q 1536, k 3×1536, v 3×768, gate 768, α 12, β 3×12, conv 8448채널. output 입력축 반분 | 1,052,249,088 |
| MQA `attn_q,attn_output` | 8 query heads씩, 2048 출력축과 입력축 | 106,954,752 |
| MQA `attn_k,attn_v` | KV head 1개 전체 복제 | 13,369,344 |
| indexer 전부 | 투영·LN·캐시 복제. 양쪽에 동일한 선택 집합 적용 | 17,309,696 |
| dense | up 출력 6144, down 입력 6144 | 160,432,128 |
| shared | up 출력 2048, down 입력 2048 | 374,341,632 |
| `gate_inp, exp_probs_b, latent_down/up, pre_exp_norm, routed_norm` | 두 장 모두 전체 768차원과 라우터 보유 | 317,026,304 |
| **상시 합계** | `ffn_{up,down}_exps` 제외 | **2,470,403,644** |
| 상주 routed | 512개 모두 up 출력 2048, down 입력 2048 | **g × 855,638,016** |

GDP에서 k,v,β는 **각 j마다** h의 절반을 골라 다시 잇는다. conv도 Q, K₀…₂, V₀…₂ 각각의 같은 h 구간을 고른다. `ssm_norm, attn_gate, attn_output`에 동일한 그룹 순서를 적용한다. MQA는 전용 K,V,κ를 복제하고 rank 0의 선택을 기준으로 한다. 동일 커널과 입력에서 로컬 선택의 일치가 확인되지 않으면 rank 0의 `2048×i32`를 질의마다 배포한다. (설계, `N:365–404,321–351`)

전문가 한 쌍의 rank별 부분은 **1,671,168 B**다. expert별 up 원본에서 p번째 2048행(835,584 B)을 읽는다. down은 768행 **각각** 2,176 B 중 p번째 1,088 B를 모은다. 각 반쪽 행렬은 49,152블록이다. GPU에는 `codes[49152][16]`와 `scales[49152]`로 저장하고 `codes[b][j]=code(2j) | (code(2j+1)<<4)`로 재배열한다. 별도 UE4M3 사본과 원본 VRAM 사본은 만들지 않는다. 한 rank의 슬롯 i는 `base+1671168·i`에서 시작한다. up codes, up scales, down codes, down scales가 그 순서로 오며 슬롯 내부 바이트 오프셋은 `0,786432,835584,1622016`이다. 로컬 블록 b는 up에서 `n_local·24+⌊k/32⌋`, down에서 `n·64+⌊k_local/32⌋`이다. Q8_0과 MXFP4의 절단 위치는 모두 32원소 경계다. (`A:T68,T76`, `bench/03_fp4_fp8_gemv.cu:222–239`, `H:89–103`)

**토큰 묶음당 collective 100회**가 기준이다. attention의 3072 부분합 40회, dense/shared의 3072 부분합 32회, routed의 768 부분합 28회다. 각 층에서 통신 순서는 attention → 존재하면 dense/shared → MoE면 routed로 고정한다. HC write 전에 필요한 합을 끝낸다. routed partial을 두 rank가 합산하면 정규화와 `latent_up`은 복제 계산한다. CPU 기여분은 rank 0에 한 번만 넣어 routed 합산에 포함한다. CPU 단독 처리층도 두 rank 모두 동일 순번에 참여한다. 출력 어휘는 concatenate하며 합산하지 않는다. (설계, `N:229–257,296–319`, `G:2820–2849`)

단일 프로세스에서 양방향 peer 접근을 확인하고 stream별 입력/결과 버퍼와 통신 epoch를 분리한다. 1-shot은 양측 모두 peer의 원본을 읽어 자기 출력에만 쓴다. `release.sys` ready → 상대 `acquire.sys` → 합산 → done 교환이 끝나야 입력을 재사용한다. 동일 주소를 덮는 graph replay와 epoch wrap을 금지한다. B1 6 KiB는 1-shot, B4 24 KiB는 1/2-shot 모두 측정할 대상이다. (`H:48–50,65–82,338`)

### 4.2 커널 정밀도와 동치성

- **참조 구현**은 §3의 F32 연산과 F16 KV/κ, 원본 순서의 전문가 가중합을 사용한다. 각 GPU의 down 부분 벡터를 expert별로 더한 뒤 cold 결과와 원래 순서대로 합산해 비교한다. 이 모드의 통신량을 아래의 성능 모델에 넣지 않았다. (`N:296–319`, `G:2820–2849`, `N7:176–187`)
- **llama.cpp CUDA 대조**에서는 경로를 기록한다. MMVQ의 Q8_1 활성값은 32개마다 `d=maxabs/127`, `q=roundf(x/d)`(전부 0이면 0), `half2(d,d·Σq)`다. Q8_0은 i8 dot과 양쪽 d를 곱한다. MXFP4는 두 배 LUT와 Q8_1의 dp4a에 `0.5·scale_w·d_x`를 곱한다. (`C/quantize.cu:181–206`, `C/mmvq.cu:56,1604–1605`, `C/vecdotq.cuh:317–336,1050–1065`)
- **Blackwell MMQ**의 기본 W4A4 분기는 32개 입력의 `m=maxabs`에 대해 `a=clamp(roundEven(log2(m))−2+127,0,254)`, `m=0`이면 a=0과 코드 0이다. `x/2^(a−127)`를 E2M1으로 변환하고 두 scale/64원소로 `m16n8k64`와 F32 accumulator를 쓴다. 요청 정밀도 Q8 또는 미지원 하드웨어에서는 다른 분기로 간다. 디스크 nibble, llama.cpp MMQ packing, §4.1의 barbatos packing을 구분한다. (`C/mmq.cu:81–87,134–146`, `C/quantize.cu:209–229,520–558`, `C/mma.cuh:1289–1296`, `bench/03_fp4_fp8_gemv.cu:88–102`)
- **첫 배포 후보**는 hit/miss가 수치 정책을 바꾸지 않도록 routed에 공통 Q8_1 활성값을 쓴다. GPU MMVQ와 CPU VNNI가 같은 양자화 코드와 half로 반올림한 d를 사용한다. CPU는 signed q를 i16으로 확장하고 §2.5의 블록 내적마다 해당 d를 곱한다. `roundf`는 0.5 동점에서 절댓값이 커지는 방향이며 fp16로 내리기 전 d로 q를 구한다. 각 32개 블록은 rank 경계에 걸치지 않는다. GPU의 MMVQ는 §4.1의 인접 nibble을 풀도록 수정한다. 원본 `vec_dot_mxfp4_q8_1`는 디스크 배치를 읽는다. 동적 i16, GPU W4A4, BF16 통신은 각각 독립 실험으로 켠다. §2.5의 4096축 전체 동적 i16을 TP에서도 유지하려면 두 rank의 최댓값을 down 직전에 max-reduce해야 한다. 이 추가 통신은 기본 100회와 §4.5에 포함하지 않는다. W4A4를 통일하려면 CPU도 같은 E2M1 반올림과 블록 지수로 LUT×LUT를 누산하고 `2^(a_w+a_x−256)`을 곱한다. 캐시가 바뀔 때 route·logits 변화를 검증한다. 원본의 kernel 선택이나 전체 logits의 비트 일치를 가정하지 않는다. (설계, `H:86–91,105–109,273–291`, `C/quantize.cu:190–206`, `C/vecdotq.cuh:317–336`)
- **§4.5의 성능 후보**는 위 W4A4 시간과 VNNI 시간을 대용값으로 쓰며, rank별로 expert 출력을 F32 가중합한 뒤 routed를 한 번만 F32 합산한다. 3072축 통신만 BF16으로 모델링한다. 라우터, LN/RMS 통계, softmax와 지수·상태, 마지막 logits은 F32다. F32 fallback과 근사 경로의 오차를 분리해 보고한다. (설계, `H:67–82,165–199,261–291`)

### 4.3 VRAM과 RAM 수지

**단위는 표 전체에서 MiB**다. 용량 C는 unified 총 칸 수, B는 최대 활성 시퀀스 수다. 256 B 단위로 텐서를 배열하면 고정 부분은 rank당 2,470,475,008 B다. W(가중치), LRU, KV+κ, RS(R+Z) 네 VMM 영역을 각각 2 MiB 단위로 올림했다. 실제 granularity는 초기화 시 질의해 교체한다. 잡비 J는 768 MiB 상한(컨텍스트·라이브러리 320, 연산·그래프 384, 슬롯표·통신·기타 64)으로 설정한 **설계 할당량**이다. 작은 B1 전용 시험의 J=384는 각각 288,64,32다. 실제 사용량은 기존 엔진과 다를 수 있다. (`P4:818–864`, `bench/04_vmm_sleep.cu:31–45`, `N7:201–208,325–328`)

| g / CPU | C / B | 합산 캐시 GiB / 쌍 수 | W | LRU | KV+κ | RS | J | GPU당 합 | 16,311 여유 | 15,888 여유 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **12 / 16** | **131072 / 4** | **3 / 963** | 12150 | 1536 | 1280 | 110 | 768 | **15844** | 467 | 44 |
| 12 / 16 | 131072 / 4 | 3.5 / 1124 | 12150 | 1792 | 1280 | 110 | 768 | 16100 | 211 | −212 |
| 12 / 16 | 65536 / 4 | 4 / 1285 | 12150 | 2048 | 640 | 110 | 768 | 15716 | 595 | 172 |
| 12 / 16 | 16384 / 4 | 5 / 1606 | 12150 | 2560 | 160 | 110 | 768 | 15748 | 563 | 140 |
| 13 / 15 | 131072 / 4 | 3 / 963 | 12966 | 1536 | 1280 | 110 | 768 | 16660 | −349 | −772 |
| 13 / 15 | 32768 / 4 | 3 / 963 | 12966 | 1536 | 320 | 110 | 768 | 15700 | 611 | 188 |
| 14 / 14 | 131072 / 4 | 3 / 963 | 13782 | 1536 | 1280 | 110 | 768 | 17476 | −1165 | −1588 |
| 14 / 14 | 8192 / 1 | 3 / 963 | 13782 | 1536 | 80 | 28 | 768 | 16194 | 117 | −306 |
| 14 / 14 | 8192 / 1 | 3 / 963 | 13782 | 1536 | 80 | 28 | 384 | 15810 | 501 | 78 |

마지막 열은 N7이 보고한 CUDA 총량 15,888 MiB로 다시 계산한 값이다. 16,311은 장치 명세다. 음수면 해당 한도 아래에서는 불가하다. 예컨대 14층을 131072칸에서 유지하려면 예산을 바꿔야 한다. 시작 시 양쪽 `cuMemGetInfo`, 실제 상주량과 이후 추가 할당량을 대조한다. 이미 사용한 컨텍스트를 이중 차감하지 않는다. 큐에 공개한 C,B가 고정이면 몰래 줄이지 말고 부족한 MiB와 가능한 프로필을 반환한다. (`H:15`, `N7:325–327`, `bench/04_vmm_sleep.cu:104`, `P4:818–864`)

J 안에서 프리필은 처음에 최대 64행(작은 프로필 8행)으로 잘라 층별 scratch를 재사용한다. 예를 들어 `64×131072` F32 index 점수는 32 MiB, F16 mask는 16 MiB, `64×10×4096` F32 전문가 중간값은 10 MiB다. 선택된 K/V 전체를 질의별로 물리 복제하지 않고 타일로 읽는다. slot metadata와 score buffer, expert workspace, logits, graph pool의 동시 생존 구간을 추적하고 C/B/토큰 모양별 상한을 넘으면 더 작은 마이크로배치로 재계획한다. N7의 512행 예약은 CUDA0에서 1,069.51 MiB를 사용했다. (설계, `N:337–351`, `N7:201–208`, `E/sweep_offload_r2.py:22`)

| g / CPU | CPU 전문가 | embedding | 익명 가중치 합 | ARC 예비 | 런타임 예비 | 총계 | 32,768 여유 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 12 / 16 | 26,112 | 816 | 26,928 | 4096 | 1536 | **32,560** | 208 |
| 13 / 15 | 24,480 | 816 | 25,296 | 4096 | 1536 | 30,928 | 1840 |
| 14 / 14 | 22,848 | 816 | 23,664 | 4096 | 1536 | 29,296 | 3472 |

**CPU 적재 계약.** `(28−g)×1632+816`을 익명 RAM에 한 번만 할당한다. `-lm none`에 대응하며 GGUF 파일 mmap, swap 용량 의존, CPU 전용 전체 repack 사본, 대형 프롬프트 캐시를 배제한다. 적재 시 최종 위치로 직접 읽고 GPU 데이터만 제한된 pinned ring으로 중계한다. ARC 4 GiB는 보수적으로 한 번 잡은 여유다. 실시간 `memory.current`에 이미 잡힌 메모리를 다시 더하지 않는다. 1536은 tokenizer·metadata 512, I/O와 DMA staging 128, CPU scratch·큐 256, 나머지 프로세스·컨테이너 예비 640이다. 시작·wake·승격 때 cgroup 현재량과 남은 최대 증가분을 검사한다. 단일 확대 할당으로 32 GiB를 넘길 수 있으면 요청 승인 전에 실패 처리한다. (설계, `R:6–8`, `Run:13–14,27–29`, `common/arg.cpp:2718–2732`, `N7:151–157,328`, `P4:818–864`)

### 4.4 핫 전문가 LRU와 CPU 실행 순서

원본 `ClassLRU`는 장치와 tensor layout별 은행, 사용 빈도의 감쇠 누계(CRF), class별 LRU를 둔다. 현재 계획의 슬롯을 보호하고 빈도 낮은 miss 일부를 CPU로 보낸다. CPU 몫은 캐시가 찬 뒤 누산 이월한다. 장치의 빈 슬롯을 0으로 읽는 방식, miss 업로드와 hit 계산의 분리, host ticket 발행 뒤 결과 병합을 참고한다. (`Cache:48–68,195–249,275–345,1019–1061,1321–1335,2496–2515,3083–3131`, `C/internal-ops.cu:51–63,236–253,358–387,442–450`, `G:2627–2631,2791–2796`)

**Phase 3 선택.** 하나의 논리 LRU를 두 GPU가 공유한다. `slot i`에 양쪽이 **같은 전문가의 서로 다른 반쪽**을 보관한다. 슬롯 수는 `floor((cache_GiB·2³⁰/2)/1671168)`다. CPU에는 전량 원본이 남는다. 빈 슬롯, map, event, 제어 큐는 payload에 가산하지 않고 §4.3의 잡비에 넣는다. 커스텀 커널은 compact ID 목록과 경계 검사를 사용하여 원본의 zero 슬롯과 여분 read-ahead 슬롯이 필요 없게 한다. (설계, `P4:818–864`, `Cache:1329–1335`)

1. Rust의 단일 소유자가 `key=(model_epoch,layer,expert,layout_version)`, `slot=(generation,state,refs,last_touch,done[2])`를 관리한다. `Empty → Loading → Ready → Retiring → Empty`로 이동한다. 같은 배치의 (층,전문가) 요청을 합치되 token,순위,α의 역매핑을 유지한다. 첫 등장 순서로 Ready hit을 모두 pin한 뒤 MRU로 옮긴다. Loading은 현재 요청에서 miss로 처리한다. (설계, `Cache:195–249,275–288`, `C/internal-ops.cu:236–246`)
2. miss는 이번 토큰에 **CPU로 한 번만** 보낸다. 두 번째 접촉이 최근 64 decode step 안에 있으면 다음 사용을 위한 승격 후보에 넣는다. 중복 Loading을 제거하고 최근 64스텝 사용 횟수 내림차순, 동률은 (layer,expert) 오름차순으로 최대 B쌍/step만 승격한다. 빈 슬롯부터 쓰고 없으면 refs=0이고 두 rank의 독자 완료 이벤트가 끝난 LRU를 제거한다. 자리가 없거나 ring이 차면 그 승격을 생략한다. 프리필은 ID별 행렬 재사용을 우선하고 마지막 64토큰의 빈도만 초기 힌트로 사용한다. (설계, `Cache:275–345`, `N7:329–332`)
3. 두 반쪽 업로드를 낮은 우선순위의 H2D stream에서 진행한다. 양쪽 완료와 epoch·generation 일치를 확인한 뒤에만 map에 Ready를 공개한다. 한쪽 실패 시 둘 다 무효화한다. refs는 마지막 사용 이벤트가 **양쪽 모두** 끝난 뒤 내린다. 취소·eviction·wake 이후 지연된 완료는 버린다. 캐시는 불변 가중치의 복사본이므로 writeback하지 않는다. (설계, `Cache:538–579,805–848`, `R:10–14`)
4. 활성 요청 배열은 (engine_epoch,seq_id,step,layer,plan_id)로 태그한다. up/down이 같은 slot generation을 읽도록 한다. 결과가 늦으면 그 층에서 기다리며 미완료 값을 0으로 확정하지 않는다. CUDA/CPU 오류는 요청에 전달하고 양쪽 rank가 전부 통신을 끝내거나 함께 중단한다. (설계, `Cache:3087–3129`, `H:67–69`)

**한 MoE 층의 의존 관계.** host에서는 CPU worker pool 하나를 두고 두 GPU가 같은 miss를 중복 요청하지 않도록 한다. C++/CUDA는 장치별 stream과 이벤트를 소유하고 Rust가 계획·취소·버퍼 수명을 소유한다. (설계, `N:229–244,296–319`, `Cache:3087–3116`)

```text
S_in ┬─ read_moe → z → gate/top10 & latent_down → route_ready
     │                 ├─ D2H → plan → CPU cold up → φ → down → weighted sum → H2D(rank0)
     │                 └─ plan → both GPU hot/resident up → φ → down → weighted partial
     └─ read_attn → GDP or MQA → AR3072 → HC attn write → read_ffn
                                                      └─ shared → AR3072
rank0_partial += cold exactly once → AR768 → RMS_routed → latent_up
(shared + routed) → HC ffn write → S_out
```

- 두 rank의 동일한 `S_in`에서 z와 x를 만든다. 라우터·latent를 우선 제출하고 rank 0이 라우팅 결정을 확정한다. CPU층에서는 pinned D2H를 즉시 예약하고 두 GPU는 attention과 shared 계산을 수행한다. 호스트가 두 rank에 동일한 compact plan을 전달한다. 작은 rank 간 전송과 제어는 아래의 고정 비용/큐 비용에 포함한다. GPU 상주층은 CPU lookup과 D2H를 생략한다. (설계, `N:230–244`, `G:2607–2608,2627–2629`)
- 토큰당 D2H payload는 `latent[768] f32 + id[10] i32 + α[10] f32 = 3152 B`, H2D는 CPU 부분합 `768 f32 = 3072 B`다. 헤더와 plan은 별도다. 16층 모두 CPU 작업이 있으면 왕복 데이터 합은 step당 `99,584·B 바이트`다. CPU는 12스레드를 출발점으로 하며, up 출력행을 병렬 분할하고 φ와 down 입력 인코딩 후 barrier, down 출력행을 분할한다. B4는 같은 전문가에 배정된 토큰을 묶어 동일 weight row를 재사용한다. 10전문가만으로 31.875 MiB여서 L3 상주를 전제하지 않는다. (설계, `H:16,263–280`, `bench/05_avx512_mxfp4.cpp:67–92`)
- CPU가 끝나기 전에 두 GPU의 shared와 hot partial을 준비한다. rank 0의 cold 합산을 기다린 후 양쪽이 같은 순서로 AR768에 들어간다. `Ready`가 아닌 slot을 graph가 읽지 않게 고정 주소의 plan과 명시적 event를 쓴다. 큰 miss 원본을 그 토큰의 임계 경로에서 GPU로 가져오지 않는다. (설계, `H:65–69`, `Cache:3106–3129`)

### 4.5 B1 / B4 루프라인과 병목

아래 수치는 **MTP 없이 한 decode step을 모델링한 추정치**다. `P5:867–923`가 생성한다. 합산 스트리밍 실측 845.970 GB/s에 양쪽 고정 가중치만 대입하면 5.840 ms다. 모든 전문가가 GPU에 있고 매 토큰 선택이 전부 다르면 이 값에 `28·10·B·3342336` B를 더 읽어 6.947 / 10.265 ms가 된다. 반대로 16개 CPU층을 hit과 재사용 없이 처리하는 선형 연산량은 10.803 / 43.213 ms다. 앞의 두 값은 가중치 스트리밍만의 시간이고 세 번째는 CPU 선형 연산의 환산값이다. (`H:35–46,263–280`, `P4:818–864`)

| 항목 | 실측 근거 | 모델에 넣은 값과 한계 |
|---|---|---|
| GPU weight bandwidth | `H:39–44,108` | rank당 `845970/2×η` B/µs, 기본 η=0.65. Q8_0 실효율 미측정 |
| MXFP4 | `H:86–91,103–109,165–199` | M=1 up mma 5.3870, down mma 5.8810. **5.39는 한 방향**이다. down warp는 5.5245. 양쪽 반분의 이상 0.5 대신 0.625를 가정해 한 쌍 `τ=7.0425`. M=4 같은 expert 4행은 5.5145+5.9610, 네 개 다른 expert의 비용과 구분 |
| CPU | `H:263–280`, `bench/05_avx512_mxfp4.cpp:13–15,67–92` | 10개 up+down 중앙 675.200, p99 714.629. 기본 `67.520×cold 수`로 선형 근사. 작은 작업의 병렬 효율, 실제 방향과 φ는 별도 오차 |
| AllReduce | `H:67–82,338` | 3072 BF16은 B1 6 KiB 4.448, B4 24 KiB는 18/36 KiB 사이 7.0293. 768 F32는 B1 3 KiB에 4.448을 대용, B4 12 KiB 5.408. dtype과 미측정 크기의 추정이며 총 444.800 / 657.536 µs |
| 전송과 잔여 | `H:54–63,278`, `P5:867–923` | logits 절반은 `2.240+B·524288/28671`. 28.671 GB/s는 P2P 실측이다. 승격용 H2D는 **가정** 12 GB/s, host read+pack write+DMA read는 49.501 GB/s 대용. 승격 한 쌍에 481.090 µs를 비중첩 비용으로 잡음 |

**산식.** L은 시퀀스당 유효 길이, `n=align_up(B·L,256)`은 빈틈 없이 배치했을 때의 공유 cache 범위다. h는 CPU층의 요청 중 이미 캐시된 비율이다. B개의 선택은 겹치지 않는다고 두어 층당 `u=10B`다. 실제로는 unique ID와 ID별 토큰 수 히스토그램을 대입한다. `η,τ,25,2000`과 승격률은 가정이다. (`P5:867–923`, `N7:329–330`)

```text
V = 8B · (1024·min(L,2048) + 256·n·1[n>2048])           # selected K,V + index scan
skip = 8 · (1671168 + 49152 + 24576) · 1[n≤2048]       # index Q, proj, Q norm
bw = 845970 · η / 2                                    # B/µs per rank
Tbase = (2470403644 − skip + 2B·28409856 + V) / bw
Tgpu_exp = (g + (28−g)h) · u · τ
Tcpu_layer = (1−h) · u · 67.520 · miss_multiplier
Tstall = Σ_cpu_layers max(0, Tcpu_layer + 25 − W_i − h·u·τ)
Tstep = Tbase + Tgpu_exp + Tstall + TAR + Tlogits_copy + Tpromotion + 2000
throughput = 10⁶ B / Tstep
```

`W_i`는 `Tbase` 중 같은 층의 GDP(상태 read/write 포함) 또는 MQA(index·KV 포함)와 shared에 해당하는 시간이다. GPU의 attention·shared·hit을 서로 더한 시간과 CPU 시간을 비교하고 **가려지지 않은 CPU 대기만** 더한다. CPU 앞뒤의 D2H/큐/H2D에 25 µs/층, 따로 재지 못한 norm/활성화·양자화·top-k·graph 제출·샘플링 등에 합계 2 ms/step을 설정했다. 승격은 `min(B,(28−g)u(1−h))`쌍으로 제한한다. B4에서 branch별 miss 편차, 반복 HBM 읽기, P2P 경합과 커널 포화는 이 평균 모델이 놓칠 수 있다. (설계·추정, `P5:867–923`, `H:54–69,105–109,263–280`)

| g=12, L=4096 | B1 대기 ms | B1 step ms | B1 tok/s | B4 대기 ms | B4 step ms | B4 합산 tok/s |
|---|---:|---:|---:|---:|---:|---:|
| h=0 | 8.668 | 21.743 | 45.99 | 40.464 | 59.046 | 67.74 |
| h=40% | 3.896 | 17.422 | 57.40 | 21.376 | 41.761 | 95.78 |
| h=60% | 1.510 | 15.261 | 65.52 | 11.832 | 33.119 | 120.78 |
| h=74.11%, N7 값 대입 | 0.125 | 14.035 | 71.25 | 5.099 | 27.021 | 148.03 |
| h=85% | 0 | 14.033 | 71.26 | 0 | 22.413 | 178.47 |
| h=100% | 0 | 13.721 | 72.88 | 0 | 21.165 | 188.99 |
| h=74.11%, 보수 가정 | 0.047 | 19.750 | **50.63** | 5.507 | 36.625 | **109.22** |

보수 행은 η=0.50, shard 배율 1.0, CPU 배율 1.3, 잔여 4 ms다. 이때 **두 목표 모두 미달**한다. 기본 가정에서 g=13, h=74.11%라면 71.16 / 149.41 tok/s다. g=12에서 총 131072칸이 차면 같은 h로 67.31 / 138.53이다. 캐시 3 GiB가 N7과 같은 h를 낸다는 근거는 없다. 승격 상한과 LRU 정책도 다르다. (`P5:867–923`, `N7:190–204,329–332`)

50.9와 111.15를 decode로만 환산하면 각각 step **19.646 / 35.987 ms 미만**이 필요하다. 기본 계수에서 h를 이분 탐색하면 약 19.41% / 53.36%다. 같은 L에서 B4 벽시계는 별도로 `4096/(TTFT+1023·Tstep_s)`를 사용한다. `Speed:149–220`의 TTFT 0.934초를 가정하면 35.110 ms 미만이 필요하고 h=40/60/74.11%의 합산은 93.83/117.65/143.33 tok/s다. **합격은 동일 요청의 실측치로 판정**한다. (`P5:867–923`, `E/bench_speed_nemochonk.py:85–115,152–156`, `Sweep:96–108`)


**기준 요청 길이에 맞춘 계산.** N7 code_py는 prompt 42개, Speed B4는 각각 52개다. 첫 출력 뒤 j=1…1023 스텝에서 `L=prompt+j`를 대입해 시간을 더하면 B1은 index 질의를 끝까지 생략한다. B4는 j=461부터 인덱서를 실행한다. B1은 `1023/ΣTstep_s`, B4는 `4096/(0.934+ΣTstep_s)`다. h=40/60/74.11%에서 B1은 **57.55/65.73/71.49**, B4는 **94.35/118.48/144.56** tok/s다. 이 모델에서 필요한 h는 각각 약 **18.97%, 54.84%**다. 초반 cold start, 적중의 층별 편중, 동시 요청의 비동기 종료, 실제 슬롯 빈틈이 있으면 각 step의 계획과 실측을 넣어 다시 계산한다. (`Sweep:96–108`, `Speed:149–221`, `KV:1316–1330`, `P5:867–923`)

### 4.6 sleep(level=1)과 wake

**결정은 GPU 가중치 폐기 후 재적재**다. 12/16 프로필에서 캐시·KV를 먼저 버려도 GPU 가중치 arena만 `2×12150=24300 MiB`다. 여기에 CPU 가중치 26,928 MiB를 더하면 51,228 MiB다. 이미 32 GiB를 초과한다. Wave 1B의 20 GiB host 백업 방식은 이 모델에 쓸 수 없다. 원본 GGUF가 영속 사본이다. (`R:6–14`, `H:237–250,259,341`, `P4:818–864`)

1. `POST /sleep?level=1`을 받으면 `Ready → Draining`으로 전환한다. 신규 요청·승격을 막고 epoch와 전환 사유를 기록한다. 이미 시작한 요청을 완료하거나 취소 절차를 끝내고 CPU worker, H2D/D2H, 양방향 P2P, graph, copy 이벤트가 모두 종료됐는지 확인한다. 대기 중인 슬롯의 generation을 바꾸기 전에 참조를 회수한다. (설계, `R:10–14`, `H:67–69`)
2. KV, κ, R/Z, MTP·스냅샷과 LRU를 폐기한다. 이전 세션의 캐시 재사용을 무효화한다. graph와 pool을 정리하고, 양쪽의 W까지 `cuMemUnmap → cuMemRelease`한다. VA만 남길 수 있다. GPU 가중치의 host 백업은 0 B다. 호스트 pinned ring도 해제한다. (설계, `bench/04_vmm_sleep.cu:31–49,120–130`, `H:241–243`)
3. CPU에는 §4.1 목록 앞 **최대 13개 층**만 익명 RAM으로 유지한다. 그 외 CPU 전문가, 양쪽 모델 embedding과 재구성 가능한 작업 공간은 해제한다. 보수 합계 `13×1632+4096+1536=26848 MiB`다. 실제 cgroup이 크면 층을 뒤에서부터 더 해제한다. (설계, `P4:818–864`, `R:6–8`)
4. **양쪽 각각 VRAM ≤1024 MiB, CT211 `memory.current≤28672 MiB`, 활성 요청 0**을 관측해야 `Sleeping`이다. GPU가 초과하면 남은 자체 컨텍스트도 해제하고 재검사한다. 계측 실패·외부 점유·timeout이면 `Faulted`로 기록하고 성공 응답을 금지한다. `GET /is_sleeping`과 `GET /v1/engine/state`도 실제 상태를 반환한다. `GET /health`에서 요청 수락 가능 여부는 Ready와 일치시킨다. Wave 1B의 137 MiB는 선례다. 이 경로는 호스트 절전을 실행하지 않는다. (`R:8–14`, `AGENTS.md:15`, `H:245–250`)
5. `POST /wake_up → Waking`. epoch를 갱신하고 파일 크기·헤더 해시·운영 시 최초 로드에서 저장한 payload 구간별 검증값을 확인한다. 원본이 바뀌었으면 남긴 CPU층도 무효화한다. §4.3의 실제 가용량 검사를 거쳐 같은 VA에 `cuMemCreate → cuMemMap → cuMemSetAccess`하고, 원본에서 필요한 범위를 순서대로 읽어 작은 이중 버퍼로 양쪽에 직접 분배한다. 검증된 NVMe 조각이 있는 경우에만 먼저 사용하고 기본은 HDD다. NVMe 여유 33 GiB에 A+B 전체 복사를 계획하지 않는다. (설계, `AGENTS.md:11–13`, `P1:660–702`, `bench/04_vmm_sleep.cu:31–41,127–130`)
6. R/Z와 캐시를 초기화하고 peer 접근, graph 주소, 슬롯표, 합산 및 샘플링 상태를 다시 설정한다. warmup과 무결성 확인이 끝나면 `Ready`, 실패하면 부분 할당을 정리한 뒤 `Faulted`다. 재적재 시간은 저장소 read와 repack에 의존하므로 Wave 1B의 RAM 복원 1.81…1.83초를 SLA로 사용하지 않는다. (설계, `R:10–14`, `H:247–250,341`)

## 5. MTP와 VRAM 적중률 기반 투기 디코딩

### 5.1 초안 1층의 ABI

**기본은 끈다.** 별도 모델 M에는 전역 2개와 `blk.40.*` 27개만 있다. `n_layer_all=41, n_layer_nextn=1`이고 trunk probe 부재로 MTP-only로 판정한다. MTP context에서 40번의 MQA·indexer만 캐시하고 recurrent layer는 없다. HC, 본체 `output_norm`도 없다. `token_embd`와 `output`은 크기가 같아도 서로 또는 본체와 같다고 가정하지 않는다. byte 동일성 확인 전까지 각각 과금한다. (`M:T1–29`, `Model:3532–3543,4350–4369`, `N:56–64,89–114,192–211`, `N5:337–367`)

본체가 위치 p까지 처리한 뒤 얻은 `h_p=t_h_nextn[p]`와 다음 토큰 `x_{p+1}`를 M의 위치 p+1에서 짝짓는다. 모두 폭 3072다. 처음에는 이전 h를 0으로 놓고 요청별로 보존한다. M에 실제 `ffn_pre_exp_norm`이 있어 아래 분기를 택한다. (`N:260–285`, `M:T14–16,T26–29`, `HP:140–142`, `common/speculative.cpp:2004–2025,2035–2038,2093,2186–2226`)

```text
e = RMS_nextn.enorm(decode(M.token_embd[:,x_{p+1}]))
h = RMS_nextn.hnorm(h_p)
x = P(nextn.eh_proj, concat(e,h))                 # e first, 6144 → 3072
a = x + MQA_40(RMS_attn_norm(x))
y = RMS_ffn_norm(a)
z = RMS_ffn_pre_exp_norm(x)
h′_{p+1} = RMS_nextn.shared_head_norm(a + MoE_40(y,z))
draft_logits_{p+2} = P(M.output,h′_{p+1})
```

`MQA_40`와 `MoE_40`는 §3.3–3.4를 쓴다. draft를 계속하면 같은 층에 직전 draft h′와 방금 뽑은 id를 다음 위치로 입력한다. 검증 후에는 target h로 돌아온다. prefill의 조각 경계에서 첫 입력은 이전 조각의 마지막 h, 나머지는 같은 요청의 직전 target 행을 쓴다. 시퀀스가 서로 섞였다면 요청별로 정렬하거나 이전 행 인덱스를 따로 전달한다. (`common/speculative.cpp:2190–2226,2279–2296,2335–2339,2438–2442,2473–2488`)

### 5.2 용량과 도입 판정

M의 816 MiB embedding은 CPU로 보낸다. 나머지는 §4.1과 같은 TP 규칙을 적용하되 `nextn.*`는 복제한다. 한 장당 `489830400 B + 816 MiB = 1283.138672 MiB` 추가다. M 자체의 별도 캐시는 칸당 1280 B다. 검증 시작점에 본체 R/Z 스냅샷 1개를 더 둔다. 다음 표는 양자화된 출력 가중치도 공유하지 않은 계산이다. (`M:T1–29`, `P4:818–864`, `N5:341–367`)

| 12/16, 합산 3 GiB 캐시 | W | LRU | 양쪽 모델 KV+κ | 본체 RS 2벌 | J | 합계 MiB/rank | RAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| C=131072, B=4 | 13432 | 1536 | 1440 | 218 | 768 | 17394 | 32608 |
| C=4096, B=1 | 13432 | 1536 | 46 | 56 | 768 | 15838 | 32608 |

긴 문맥 프로필에서는 불가하다. 짧은 시험도 RAM `27744+4096+768=32608`에 한한다. 이는 추가 embedding 때문에 런타임 예비를 768 MiB(공통 tokenizer·메타 320, ring 64, scratch 128, 기타 256)까지 줄일 수 있을 때의 조건이다. 기존 1536을 유지하면 33,376 MiB로 초과한다. 실제 용량이 모자라면 M을 로드하지 않는다. (설계, `P4:818–864`, `R:4–8`)

이전 N5는 캐시 없는 12/16, draft 길이 3, CUDA0에 M, 12스레드에서 code_py 25.39 tok/s(442/1000), ko_prose 20.02(270/1162)였다. 괄호는 JSON의 `draft_acc/draft_n`이다. N6은 11/17, 캐시 3000 MiB에서 draft용 2532.64 MiB CUDA0 할당에 실패했다. 이 결과만으로 TP 구현의 수용률이나 속도를 확정할 수 없다. (`E/sweep_offload_r2.py:16–31`, `Sweep:3–41,65–77`, `N5:341–342`)

### 5.3 검증·rollback·길이 결정

**정합성 설계.** 이 fork에서 NemoChonk는 부분 recurrent rollback 지원 목록에 없고 `n_rs_seq`는 0으로 내려간다. 토큰 하나에 세 번 갱신된 Z를 KV 길이만 줄여 복원할 수 없다. 먼저 아래의 단일 스냅샷과 재생 경로를 구현한다. (`Arch:1561–1585`, `src/llama-context.cpp:194–202`, `Δ:287–318`, `N7:170–171`)

1. target prefix p와 확정했지만 아직 target에 입력하지 않은 토큰 x를 둔다. R/Z 전체와 target·draft KV/κ 쓰기 경계, pending h, 샘플러·문법 상태를 저장한다. 여유 칸 `k+1`이 없으면 길이를 줄인다. 초안 `d₁…d_k`를 만들고 target으로 `[x,d₁,…,d_k]`를 causal 검증한다. 행 0은 d₁용, k는 bonus용이다. (`common/speculative.cpp:2004–2015,2335–2343,2438–2442`, `common/sampling.cpp:703–728`)
2. greedy는 첫 불일치까지 채택하고 target 토큰으로 대체한다. 확률적 검증은 실제 정책 적용 후 정규화된 target p와 생성 당시 draft q를 저장해 `min(1,p(d)/q(d))`로 채택한다. 거절 시 `normalize(max(p−q,0))`에서 한 개를 뽑고 남은 제안을 폐기한다. q 또는 호환 문법이 없으면 target sample-and-match를 택한다. 전부 채택하면 target bonus 한 개를 뽑는다. EOS·출력 한도에 도달하면 즉시 멈춘다. (`common/sampling.cpp:703–728,742–844`, `common/speculative.cpp:2320–2333`)
3. a개를 채택했다면 새 target 처리 경계는 `p+1+a`, pending h는 검증 행 a다. 거절 시 저장한 R/Z와 cache 경계를 복구하여 `[x,d₁,…,d_a]`만 재생한다. bonus/교체 토큰은 다음 회차의 x다. draft는 임시 suffix를 잘라 승인된 입력과 **target**의 한 칸 지연 h로 catch-up한다. 재생 중 샘플러·문법은 다시 전진시키지 않는다. 미검증 토큰은 스트림이나 tool parser에 내보내지 않는다. (설계, `common/speculative.cpp:2190–2226,2471–2488`, `tools/server/server-context.cpp:72–98`, `Idx:188–217`)

**적응 정책 제안.** k∈{0,1,2,3}에서 0은 target 단독이다. 적중률로 expert나 토큰 확률을 바꾸지 않는다. 해당 시퀀스의 최근 64개 확정 토큰에 대해 CPU층 hit/lookup, 고유 cold 수, CPU queue 대기, verify/replay 시간과 위치별 연속 채택률을 기록한다. 미래 target의 ID를 미리 안다고 가정하지 않는다. (설계 근거 `N7:329–330`, `N5:624,1341,2170`, `P5:867–923`)

- 길이별 `p_j=P(앞 j개 전부 채택)`를 같은 B·문맥 구간·적중률 구간에서 추정한다. `cost(k)=(Tdraft(k)+Tverify(k+1,h)+E[Trestore+Treplay+Tcatchup])/(1+Σ_{j=1..k}p_j)`를 실측 `cost(0)`와 비교한다. 시간에는 실패한 제안에서 발생한 cache miss와 스냅샷을 포함한다. (설계, `common/sampling.cpp:703–728,803–845`)
- 첫 시험은 B1, h≥0.70, CPU backlog 0, 공간 확인 후 k=1로 제한한다. 32개 검증 창마다 인접한 길이만 시험하고, 평균 비용이 5% 이상 개선되며 p99가 악화되지 않을 때만 올린다. h<0.60, 지연 초과 또는 누락된 state가 있으면 0으로 내린다. M을 건너뛴 구간은 h를 보존해 따라잡거나 재구축할 때까지 계속 끈다. **판정은 단문 실험만 가능, 기본 서비스는 보류**다. 임계값은 튜닝 초깃값이다. (설계, `Sweep:19–41,65–77`, `P4:818–864`)

## 6. 토크나이저, 대화, 추론과 도구 호출

### 6.1 Tekken-num3 BPE

`tokenizer.ggml.model=gpt2`, `pre=tekken-num3`다. 262,144개 문자열 중 ID 0…999는 GGUF token_type=3, 1000…262143은 type=1, 모든 score는 0이다. merge 순위는 532,391개 문자열의 파일 순서다. EOG는 2 하나다. M과 A의 tokenizer 키를 전부 대조했다. (`A:K39–51,K57`, `M:K40–52,K55`, `N7:92–96,141–150`, `P2:705–773`)

| ID | 조각 | ID | 조각 |
|---:|---|---:|---|
| 0 / 1 / 2 | `<unk>` / `<s>` / `</s>` | 11 | `<pad>` |
| 3 / 4 | `[INST]` / `[/INST]` | 5 / 6 | `[AVAILABLE_TOOLS]` / `[/AVAILABLE_TOOLS]` |
| 7 / 8 | `[TOOL_RESULTS]` / `[/TOOL_RESULTS]` | 9 / 19 | `[TOOL_CALLS]` / `[TOOL_CONTENT]` |
| 10 / 12 / 13 | `[IMG]` / `[IMG_BREAK]` / `[IMG_END]` | 14 / 15 / 16 | `[PREFIX]` / `[MIDDLE]` / `[SUFFIX]` |
| 17 / 18 | `[SYSTEM_PROMPT]` / `[/SYSTEM_PROMPT]` | 24 / 25 | `[AUDIO]` / `[BEGIN_AUDIO]` |
| 32 / 33 | `[ARGS]` / `[CALL_ID]` | 34 / 35 | `[THINK]` / `[/THINK]` |
| 36 / 37 | `[MODEL_SETTINGS]` / `[/MODEL_SETTINGS]` | 1010 | LF |

1. `add_bos=true, add_eos=false, clean_spaces=false, ignore_merges=true`. 템플릿은 BOS를 출력한다. llama.cpp는 적용 후 첫 템플릿 BOS를 제거하고 전체 입력 앞에 다시 한 번 넣는다. 직접 렌더한 경우 BOS를 유지하고 인코더 자동 첨가를 끈다. 특수 토큰은 UTF-8 바이트 길이 내림차순으로 검사하고 일반 텍스트보다 먼저 분리한다. 기본 호환 `chat_input_special=true`는 전체 문자열의 특수 기호를 해석한다. false 모드는 템플릿 조각에만 `parse_special=true`를 쓴다. (`J:60`, `Vocab:2689–2693,3488–3502,3718–3728,3882–3894,3960–3989`, `common/common.h:713`, `common/chat.cpp:1312–1325`, `tools/server/server-common.cpp:1152–1176`)
2. 일반 문자열은 아래 정규식의 대안 순서와 lookahead를 보존한다. `\p{N}` 연속열을 오른쪽에서 세 자리씩 나눈다. llama.cpp의 Unicode category 변환과 UTF-8 복원을 따르고, 분할 후 각 바이트를 GPT-2 문자로 치환한다. 바이트 `21…7E,A1…AC,AE…FF`(hex)는 같은 코드포인트, 나머지는 바이트 오름차순으로 U+0100부터 매긴다. (`Vocab:460–466,728–738`, `src/unicode.cpp:155–173,2190–2216,2268–2310`)

```text
[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

3. 치환한 단어 전체가 vocab에 있으면 즉시 그 ID를 쓴다. 없으면 기호별 연결 목록에 인접 merge 후보를 넣고 `(rank,left_index)` 최솟값부터 합친다. merge 키는 첫 문자 뒤부터 첫 ASCII 공백에서 둘로 나눈다. stale 후보를 버리고 인접 쌍을 재등록한다. 단어 경계를 넘어 합치지 않는다. 최종 조각이 없으면 그 조각의 문자열을 바이트별로 다시 조회하고 찾은 ID를 순서대로 낸다. 해독 시 byte 치환을 역으로 풀고 UTF-8 불완전 꼬리를 다음 청크로 넘긴다. (`Vocab:270–278,766–875,2310–2332`, `src/unicode.cpp:176–218`)
4. 헤더와 분할식에서 유도한 단위 검사용 벡터는 자동 BOS 없이 `1234567 → 1|234|567 → [1049,16557,28299]`, `Hello world! → Hello|Ġworld|! → [21424,7451,1033]`다. (`A:K46`, `P2:705–773`, `Vocab:460–465,773–776`)

### 6.2 입력 렌더링

원본 `J:1–187`의 v15 템플릿을 사용한다. `tojson`은 기본적으로 입력 키 순서, 비ASCII 그대로, 항목 구분 `", "`와 키 구분 `": "`를 쓴다. 구조를 직렬화한 JSON과 이미 직렬화된 문자열을 구별한다. (`common/jinja/value.cpp:306–330`, `common/chat.cpp:455–481,1401–1418,1744–1758`)

| 단계 | 텍스트 경로의 정확한 처리 | 근거 |
|---|---|---|
| system | 각 메시지마다 `[SYSTEM_PROMPT]내용[/SYSTEM_PROMPT]`. 첫 system을 임의 삽입하지 않는다 | `J:60–69,116–118` |
| 첫 user 직전 | tools가 있으면 `[AVAILABLE_TOOLS][…][/AVAILABLE_TOOLS]`. 각 항목은 `{"type": "function", "function": {"name": …, "description": …, "parameters": …}}`, 없거나 빈 설명과 매개변수는 `""`와 `{}`. 항목 사이 쉼표와 공백 | `J:119–130` |
| 설정 | 이어서 단 한 번 `[MODEL_SETTINGS]…[/MODEL_SETTINGS]`. `reasoning_effort`는 low/high/max, 생략 또는 falsy면 high. 직접 Jinja에 다른 문자열을 전달하면 오류 | `J:131–147` |
| 구조화 출력 | 직접 `json_schema` 우선. 없으면 `response_format.json_schema.schema` 또는 json_object의 `{"anyOf": [{"type": "object"}, {"type": "array"}]}`. 설정 키 순서는 json_schema, reasoning_effort | `J:135–147` |
| user | 같은 역할의 연속 메시지는 하나의 `[INST]…[/INST]`로 묶는다. 이어지는 텍스트 메시지는 LF 2개, 같은 메시지 안의 연속 text part는 바로 연결 | `J:2–37,62–69,149–151` |
| assistant | reasoning_content 또는 reasoning을 `[THINK]…[/THINK]`로 먼저 쓰고 본문을 잇는다. thinking part의 `closed=false`는 닫지 않는다. 생각 없는 연속 응답의 마지막 텍스트만 오른쪽 ASCII 공백 제거 | `J:20–36,46–54,69–115,152–158` |
| 호출과 끝 | 같은 assistant 묶음의 호출을 끝에 순서대로 `[TOOL_CALLS]이름[ARGS]JSON`으로 반복한다. args가 문자열이면 그대로, 그 외 tojson, 비어 있으면 `{}`. 마지막 메시지의 prefix가 거짓이면 EOS 한 번 | `J:159–168` |
| tool | 연속 결과를 직전 호출의 비어 있지 않은 id 순으로 정렬하고 불일치·무ID 결과는 입력 순서로 뒤에 붙인다. 각각 `[TOOL_RESULTS]내용[/TOOL_RESULTS]`. 사용한 목록 초기화 | `J:169–183` |

문자열 안의 media marker와 part 형태는 별도 처리한다. 텍스트가 있는 user 묶음의 유일한 이미지가 끝에 있을 때만 `[INST]` 직후로 옮긴다. 지원하지 않는 role이나 part는 오류다. 이 문서의 텍스트 그래프에 미디어 인코더를 가정하지 않는다. HTTP의 `none/off` 처리는 템플릿 바깥에서 thinking 플래그를 내리고 지원하지 않는 값을 제거할 수 있다. 템플릿 자체에는 off 직렬화가 없다. (`J:6–19,39–55,80–114,149–151,184–187`, `tools/server/server-common.cpp:1706–1725`)

단일 user `Hello`의 기본 렌더 결과다. 태그 사이에 추가 공백, 마지막 줄바꿈이나 자동 `[THINK]`가 없다. (`J:60,119–151,187`, `common/jinja/value.cpp:321–326`)

```text
<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hello[/INST]
```

### 6.3 출력 파서와 스트리밍

`[CALL_ID]`는 vocab에 있지만 템플릿에는 없다. `[SYSTEM_PROMPT]`, `[TOOL_CALLS]`, `[ARGS]`가 있는 이 조합은 `common_chat_params_init_ministral_3` 선택 조건이다. system/assistant 입력의 `reasoning_content`는 해당 경로에서 thinking part로 옮기고 원 필드를 지워 이중 렌더링을 피한다. J는 thinking part를 assistant에서만 허용하므로 system의 thinking part는 거부한다. (`common/chat.cpp:1468–1474`, `common/parsers/ministral3.cpp:7–55`, `J:46–55,152–158`)

- **시작과 reasoning.** 보존 ID는 34,35,9,32다. reasoning 추출 활성 시 맨 앞의 선택적 `[THINK]`에서 `[/THINK]`까지를 `reasoning_content`에 보낸다. 9가 먼저 오면 그 마커는 소비하지 않고 reasoning을 끝낸다. 추출을 끈 경우 reasoning 문법은 빈 식이다. continuation은 `[THINK]`와 기존 reasoning, content continuation이면 `[/THINK]`와 기존 본문까지 붙인다. (`common/parsers/ministral3.cpp:46–78`)
- **우선순위.** response schema가 있으면 reasoning 다음의 언어 표기가 `json`인 여는 코드 펜스, schema를 통과하는 JSON 본문, 닫는 세 backtick을 기대한다. 반환 content는 JSON 부분이다. 그다음이 tools 활성 경로다. 미등록·비활성 tools이면 남은 문자열 전체가 content다. (`common/parsers/ministral3.cpp:80–109`)
- **호출.** 본문을 9까지 읽고 `9 → 등록된 함수명 → 32 → JSON 한 값`을 반복한다. 함수별 schema 검증, required 최소 1회, auto 최소 0회, parallel=false 최대 1회다. auto일 때 9에서 lazy grammar를 시작한다. `[CALL_ID]` 토큰을 추가하지 않는다. (`common/parsers/ministral3.cpp:86–121`, `J:161–166`)
- **청크.** 태그는 가능한 한 token ID로 인식하고 문자열 경로에서는 불완전 접두사를 보류한다. JSON 내부의 따옴표·escape·중첩을 추적하며 문자열 안의 `[TOOL_CALLS]`에서 나누지 않는다. 호출 인덱스별 id를 한 번 생성해 이후 delta에 재사용하고 name과 arguments의 새 부분만 방출한다. EOS/stop으로 끝났을 때 정상 호출이 있으면 `finish_reason=tool_calls`, 없으면 `stop`이다. 길이 초과 시 미완료 reasoning을 일반 본문으로 승격하거나 미완성 JSON을 실행하지 않는다. (설계, `common/chat.h:119–130`, `tools/server/server-common.cpp:195–197`, `tools/server/server-task.cpp:160–222,418–433`, `Speed:13–26`)

## 7. 구현 함정 Top 10과 검증 순서

| 번호 | 실패 양상 | 검증할 불변식과 근거 |
|---:|---|---|
| 1 | 파일명으로 타입을 정하거나 36층을 통째로 B에서 읽음 | A:T952 다음은 B:T1, M:T9와 T17은 39. `P2:705–773`, `N5:271–276` |
| 2 | 40층 모두 FFN을 실행하거나 HC에 잔차를 다시 더함 | write가 40+32회. 2,6,11,16,21,26,31,35층은 attention 뒤 종료. `N:153–162,223–255` |
| 3 | shortcut과 shared의 입력이 같음 | 3층에서 `hc_moe_read` 결과를 attention write 전 캡처하고 shared는 이후 캡처. `N:230–244,296–319` |
| 4 | GDP를 일반 1회 delta update로 계산 | R에는 raw 3행, Z에는 세 갱신, 감쇠는 첫 회, 읽기는 마지막 회. `N:365–404`, `C/gated_delta_net.cu:228–255` |
| 5 | Qwen4 RoPE나 pooling 사용, 짧은 구간 κ 누락 | 2048→2049 전환과 타 요청 마스크를 확인. `Model:3895–3908`, `N:328–351`, `G:3761–3770` |
| 6 | 일반 ReLU², SwiGLU, bias가 섞인 정규화 | 세 FFN의 tanh, unbiased p, 2⁻¹⁴ floor와 3.16을 확인. `G:2214–2219,2505–2510,2580–2605,2755–2763` |
| 7 | 인접 nibble로 원본 해석, VNNI 고정 스케일 재사용 | 0/16 인덱스, a=0,1,62,125,255, z=5.91과 5.92를 검사. `P3:804–815`, `ggml/src/ggml-quants.c:572–588,5560–5567` |
| 8 | 한 rank만 캐시 hit, CPU 합 부분 중복 | 세대가 일치한 양쪽 slot만 사용, CPU 값을 한 번 더하고 768 완전합 뒤 RMS. `Cache:3087–3131`, `N:300–318` |
| 9 | 초안 거절 시 KV만 잘라 Z나 h가 한 칸 앞섬 | 거절 지점별 R/Z·κ·pending h를 단독 target과 대조. `Arch:1561–1585`, `common/speculative.cpp:2471–2488` |
| 10 | BOS 중복, 닫히지 않은 THINK에서 호출 유실 | BOS 1개, 9를 lookahead로 보존, 분할 JSON과 역순 결과를 재생. `J:60,169–183`, `common/parsers/ministral3.cpp:52–103` |

**후속 실기 검증 설계.** 먼저 0·2·3·4·36·39층에서 `attn_norm, indexer_score/top_k, ffn_moe_probs/topk/weights, ffn_moe_relu_sqr, ffn_moe_out, l_out, result_norm, result_output` 중 해당되는 지점을 비교한다. 같은 토큰을 프리필 한 번, 서로 다른 경계의 chunk, 한 토큰씩으로 나눠 R/Z·KV·κ와 logits를 대조한다. B4는 길이·슬롯이 다른 요청과 퇴거 중인 slot 재사용을 섞는다. (설계, `N:200–211,230–257,345–351`, `G:2503–2510,2550–2564,2755–2763,2842–2858`)

정수 ID·주소·바이트는 전수 일치, 실수는 비유한 개수, max_abs_err, cosine, top-1, 경계 점수차와 첫 분기 층을 기록한다. FP32 참조 → 동일 활성값 형식 → TP → 강제 전 hit/전 miss → 혼합 → MTP 순서로 차이를 격리한다. Wave 1B의 오차 허용치는 합성 GEMV용이다. 전체 모델 승인 조건으로 전용하지 않는다. 속도 판정에는 §1.1의 동일 요청, 실제 TTFT, B4 합산, CPU stall, H2D 바이트, peak VRAM·memory.current와 두 번의 sleep/wake 후 결과를 남긴다. (설계, `H:105–109,245–259,282–291`, `Speed:12–57,149–222`, `Sweep:80–118`)

## 8. 재현용 Python

CT211에서 `source /etc/profile.d/barbatos-rust-cuda.sh` 후 아래 한 블록을 Python 3.10 이상의 `python3 -B -` 표준 입력으로 실행한다. 표준 라이브러리만 사용한다. assert를 켜 둔다. P1–P2는 세 파일의 헤더, P3는 선택 전문가의 packed 데이터 775,421,952 B와 별도 행 검사 417,792 B를 읽는다. P4–P5는 메모리에서 계산한다. 출력은 표준 출력뿐이다. (`AGENTS.md:11–13`, `P1:660–702`, `P2:705–773`, `P3:776–801,804–815`)

- P1은 배열마다 파일·array·키·원소형·길이를 출력한다. 파일별 요약 순서는 파일, T 수, K 수, descriptor 끝 다음, data 시작, 파일 크기, 헤더 SHA-256이다. P2의 K 행은 레코드 순번·주소·타입·키·값(100개 초과 배열과 템플릿은 길이), T 행은 순번·descriptor 주소·이름·전체 shape·타입·payload 주소·바이트다. J는 템플릿이다. (`P1:660–702`, `P2:705–773`)
- P3의 구간은 왼쪽 포함, 오른쪽 미포함이다. L1 검사 행은 파일·T·경계·최소·최대·최대 행 인덱스·경계 이상 개수 순이다. P4의 pools 순서는 W, LRU, KV+κ, RS다. (`P3:776–801,804–815`, `P4:818–864`)
- P5의 열은 B, g, h, L, Tbase, GDP층 W, MQA층 W, GPU 전문가, 층당 CPU, stall, AR, logits 전송, 승격, step, 합산 tok/s 순이다. 시간 열은 µs다. (`P5:867–923`)

```python
# P1  GGUF v3
import struct, math, hashlib, re, pathlib
from collections import Counter, defaultdict
root = pathlib.Path("/hdd/model/NemoChonk-Nano-95B-A7B-Preview-GGUF-unsloth")
paths = sorted((root/"UD-Q4_K_XL").glob("*.gguf")) + list(root.glob("mtp-*.gguf"))
meta, rows = {}, []
for tag, path in zip("ABM", paths, strict=True):
    with path.open("rb") as f:
        def read(fmt):
            return struct.unpack("<"+fmt, f.read(struct.calcsize("<"+fmt)))[0]
        def string():
            return f.read(read("Q")).decode("utf8")
        def val(t):
            if t == 8: return string()
            if t == 9:
                et, n = read("I"), read("Q")
                print(tag,"array",key,et,n)
                return [val(et) for _ in range(n)]
            return read("BbHhIif?xxQqd"[t])
        magic, version = f.read(4), read("I")
        assert (magic,version)==(b"GGUF",3)
        nt, nk = read("Q"), read("Q")
        meta[tag] = {}
        for j in range(nk):
            start=f.tell()
            key=string()
            typ=read("I")
            assert key not in meta[tag]
            meta[tag][key]=(j+1,start,typ,val(typ))
        ts=[]
        for i in range(nt):
            start=f.tell()
            name=string()
            shape=tuple(read("Q") for _ in range(read("I")))
            t,off=read("I"),read("Q")
            ts.append((name,shape,t,off,start,i+1))
        assert ts[0][3]==0
        end=f.tell()
        base=(end+31)//32*32
        f.seek(0)
        print(tag,nt,nk,end,base,path.stat().st_size,hashlib.sha256(f.read(base)).hexdigest())
        for i,(name,shape,t,off,start,j) in enumerate(ts):
            nextoff=ts[i+1][3] if i+1<nt else path.stat().st_size-base
            rows.append((tag,name,shape,t,off,base+off,nextoff-off,start,j))

# P2  metadata, template & tensor inventory
A={k:v[-1] for k,v in meta["A"].items()}
def active(k): return {i for i,x in enumerate(A["nemochonk."+k]) if x}
U=set(range(40))
Q=active("attention.head_count_kv")
S=U-Q
D=active("feed_forward_length")
X=active("expert_feed_forward_length")
F=D|X
print("U, Q, S, D, X, F, U-F",U,Q,S,D,X,F,U-F)
assert [len(meta[t]) for t in "ABM"]==[67,3,65]
assert Counter(t for t,*_ in rows)=={"A":952,"B":96,"M":29}
assert len(rows)==1048+29
assert [v[-1] for v in meta["B"].values()]==[1,1048,2]
expect={k:v for k,v in A.items() if not k.startswith("split.")}
expect.update({"general.size_label":"512x1.7B","general.file_type":7,
               "nemochonk.block_count":41,"nemochonk.nextn_predict_layers":1})
for k,x in [("feed_forward_length",0),("attention.head_count_kv",1),
            ("expert_feed_forward_length",4096)]:
    expect["nemochonk."+k]=A["nemochonk."+k]+[x]
assert {k:v[-1] for k,v in meta["M"].items()}==expect
for tag,ms in meta.items():
    for k,(i,start,typ,v) in ms.items():
        short=(isinstance(v,list) and len(v)>100) or k=="tokenizer.chat_template"
        print(tag,"K",i,start,typ,k,len(v) if short else v)
for i,line in enumerate(A["tokenizer.chat_template"].splitlines(),1):
    print("J",i,line)
for k,v in A.items():
    if k.startswith("tokenizer."): assert meta["M"][k][-1]==v
assert A["tokenizer.ggml.token_type"]==[3]*1000+[1]*261144
assert set(A["tokenizer.ggml.scores"])=={0}
tokens=A["tokenizer.ggml.tokens"]
print(list(enumerate(tokens[:38])))
print([(i,tokens[i]) for i in (1010,1049,16557,28299,21424,7451,1033)])
groups=defaultdict(list)
tot=Counter()
counts=Counter()
seen=set()
for tag,name,sh,t,off,ab,span,at,j in rows:
    m=tag=="M"
    assert (m,name) not in seen
    seen.add((m,name))
    assert len(sh)==4 and sh[-1]==1 and (t==0 or sh[0]%32==0)
    n=math.prod(sh)
    nb=n*{0:128,8:34,39:17}[t]//32
    assert off%32==0 and span==(nb+31)//32*32
    print(tag,"T",j,at,name,sh,t,ab,nb)
    tot[tag,t]+=nb
    counts[tag,t]+=1
    tot[tag,"span"]+=span
    tot[tag,"params"]+=n
    layer=int(name.split(".")[1]) if name.startswith("blk.") else -1
    key=re.sub(r"^blk\.\d+\.","",name)
    groups[m,key,sh,t,nb].append((tag,j,layer))
print(tot,counts)
for model in ("AB","M"):
    print(model, [sum(tot[tag,k] for tag in model) for k in (0,8,39,"span","params")])
for i in range(41):
    ids=[(tag,j) for tag,name,*_,j in rows if name.startswith(f"blk.{i}.")]
    print(i,ids[0],ids[-1],len(ids))
sets=[("U",U),("Q",Q),("S",S),("D",D),("X",X),("F",F),("G",{-1}),("M",{40})]
for (m,key,sh,t,nb),items in groups.items():
    ids={i for _,_,i in items}
    label=next(k for k,v in sets if v==ids)
    assert len(ids)==len(items)
    while sh[-1]==1: sh=sh[:-1]
    shape="×".join(map(str,sh))
    tag,j,_=items[0]
    print(f"| {tag}:T{j} | {label} | "+chr(96)+key+chr(96)+
          f" | {shape} | {t} | {len(ids)} | {nb:,} | {nb*len(ids):,} |")

# P3  UE8M0
hist=defaultdict(Counter)
for tag,name,sh,t,off,ab,span,at,j in rows:
    if t!=39: continue
    il=int(name.split(".")[1])
    side="up" if "_up_" in name else "down"
    c=Counter()
    with paths["ABM".index(tag)].open("rb") as f:
        for expert in [0,73,146,219,292,365,438,511]:
            f.seek(ab+expert*1671168)
            data=f.read(1671168)
            assert len(data)==1671168
            c.update(data[::17])
    for key in [("M" if tag=="M" else "AB",side),("M" if tag=="M" else "AB","all"),(il,side)]:
        hist[key].update(c)
    print(f'{tag}:{j} {il} {side}', ab, min(c),max(c),c[0],c[255])
for key,c in hist.items():
    if key[0] in ("AB","M",3,17,22,37):
        bins=[0,62,80,100,118,120,121,122,126,256]
        parts=[sum(c[e] for e in range(a,b)) for a,b in zip(bins,bins[1:])]
        print(key,sum(c.values()),parts,sorted(c.items()))

for group,n in [("AB",44040192),("M",1572864)]:
    c=hist[group,"all"]
    assert sum(c.values())==n
    print(group, min(c),max(c), c[0],c[1],c[255],(c[120]+c[121])*100/n)
print("a=62 layers",[(k,c[62]) for k,c in hist.items() if isinstance(k[0],int) and c[62]])

# P3  up projection row L1
threshold=16*math.atanh(math.sqrt(32767.5/1024)/16)
LUT=[0,1,2,3,4,6,8,12]*2
for tag,name,sh,t,off,ab,span,at,j in rows:
    if t!=39 or "_up_" not in name or int(name.split(".")[1]) not in (3,17,37,40): continue
    vals=[]
    with paths["ABM".index(tag)].open("rb") as f:
        f.seek(ab)
        for _ in range(256):
            r=f.read(24*17)
            vals.append(sum(math.ldexp(sum(LUT[b&15]+LUT[b>>4] for b in r[k+1:k+17]),r[k]-128)
                            for k in range(0,len(r),17)))
    print(tag,j,threshold, min(vals),max(vals),vals.index(max(vals)),sum(x>=threshold for x in vals))

# P4  bytes & MiB
Mi=1<<20
def pad(x,a): return -(-x//a)*a
E=2*1671168
R=32*(3*16896+24*128*128)*4//2
part=Counter()
raw=Counter()
packed=Counter()
for tag,name,sh,t,off,ab,span,at,j in rows:
    nb=math.prod(sh)*{0:128,8:34,39:17}[t]//32
    m=int(tag=="M")
    il=int(name.split(".")[1]) if name.startswith("blk.") else -1
    key=re.sub(r"^blk\.\d+\.","",name).split(".")[0]
    if t==39: continue
    if key=="token_embd": continue
    if key=="output": p="output"
    elif key.startswith("hc_") or key in ("output_norm","attn_norm","ffn_norm"): p="hc"
    elif key.startswith(("attn_","ssm_")) and il in S: p="ssm"
    elif key in ("attn_q","attn_output"): p="mqa_qo"
    elif key in ("attn_k","attn_v"): p="mqa_kv"
    elif key=="indexer": p="index"
    elif key in ("ffn_up","ffn_down"): p="dense"
    elif key.endswith("_shexp"): p="shared"
    elif key.startswith("ffn_") or key=="exp_probs_b": p="route"
    elif key=="nextn": p="nextn"
    else: raise ValueError(key)
    size=nb//2 if p in ("output","ssm","mqa_qo","shared","dense") else nb
    part[m,p]+=size
    raw[m]+=size
    packed[m]+=pad(size,256)
print(part,raw,packed,R)
def budget(g,c,k,b,m,limit):
    w=packed[0]+g*816*Mi+m*(packed[1]+816*Mi)
    cache=int(c*512)*Mi
    kv=k*(10240+1280*m)
    state=R*b*(1+m)
    pools=[pad(n,2*Mi)//Mi for n in (w,cache,kv,state)]
    gpu=sum(pools)+limit
    ram=(28-g)*1632+816*(1+m)
    print(g,c,k,b,m,pools,cache//1671168,gpu,16311-gpu,15888-gpu,ram,
          ram+4096+(768 if m else 1536))
for cfg in [(12,3,131072,4),(12,3.5,131072,4),(12,4,65536,4),(12,5,16384,4),
            (13,3,131072,4),(13,3,32768,4),(14,3,131072,4),(14,3,8192,1)]:
    budget(*cfg,0,768)
budget(14,3,8192,1,0,384)
budget(12,3,4096,1,1,768)
budget(12,3,131072,4,1,768)
print("sleep MiB",13*1632+4096+1536,"full copy MiB",2*12150+16*1632+816)

# P5  decode estimates
host=[3,4,5,7,8,9,10,12,13,22,23,24,25,27,28,29]
def roof(b,h,g=12,L=4096,eta=.65,shard=.625,miss=1.,over=2000,show=True):
    # time us per step, per-rank bandwidth B/us, distinct experts per layer
    bw=845970/2*eta
    u=10*b
    unit=(5.3870+5.8810)*shard
    a=4.448 if b==1 else 6.368+(8.352-6.368)/3
    r=4.448 if b==1 else (4.448+6.368)/2
    ar=72*a+28*r
    out=2.240+b*131072*4/28671
    promot=min(b,(28-g)*u*(1-h))*(E/12000+3*E/49501)
    n=pad(b*L,256)
    idx=n>2048
    kv=b*8*(min(L,2048)*1024+idx*n*256)
    skip=(not idx)*8*(1671168+49152+24576)
    dense=(raw[0]-skip+2*b*R+kv)/bw
    ws=(part[0,"ssm"]/32+2*b*R/32+part[0,"shared"]/28)/bw
    wq=((part[0,"mqa_qo"]+part[0,"mqa_kv"]+part[0,"index"]-skip+kv)/8
        +part[0,"shared"]/28)/bw
    gpu=(g+(28-g)*h)*u*unit
    cpu=u*(1-h)*67.520*miss
    stall=sum(max(0,cpu+25-(wq if il in Q else ws)-u*h*unit)
              for il in host[:28-g])
    step=dense+gpu+stall+ar+out+promot+over
    if show: print(b,g,h,L,*(round(x,3) for x in
          (dense,ws,wq,gpu,cpu,stall,ar,out,promot,step,b*1e6/step)))
    return step
for b in (1,4):
    for h in (0,.4,.6,.7411,.85,1): roof(b,h)
    roof(b,.7411,g=13)
    roof(b,.7411,L=131072//b)
    roof(b,.7411,eta=.5,shard=1,miss=1.3,over=4000)
    lo,hi=0.,.75
    target=1e6*b/(50.9 if b==1 else 111.15)
    for _ in range(40):
        mid=(lo+hi)/2
        if roof(b,mid,show=False)>target: lo=mid
        else: hi=mid
    print("threshold",b,target,hi)
for b in (1,4):
    print("bounds",raw[0]*2/845970,(raw[0]*2+28*10*b*E)/845970,16*675.2*b)
for h in (.4,.6,.7411):
    print("B4_wall",h,4096/(.934+1023*roof(4,h,show=False)/1e6))
print("B4_gate",(4096/111.15-.934)*1e6/1023)
# Vary L as each request advances. Use the 1,023 post-TTFT steps.
def matched(b,h):
    prompt=42 if b==1 else 52
    usec=sum(roof(b,h,L=prompt+i,show=False) for i in range(1,1024))
    return 1023e6/usec if b==1 else 4096/(.934+usec/1e6)
for b in (1,4):
    lo,hi=0.,.75
    goal=50.9 if b==1 else 111.15
    for _ in range(24):
        mid=(lo+hi)/2
        if matched(b,mid)<goal: lo=mid
        else: hi=mid
    print("matched B/h_min/rates",b,hi,[matched(b,h) for h in (.4,.6,.7411)])
```
