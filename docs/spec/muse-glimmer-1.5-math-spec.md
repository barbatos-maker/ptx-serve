# Muse Glimmer 1.5 30B NVFP4 · QAT, 하이브리드 KV, DFlash2-16 수학·텐서 명세

CT211의 `Muse-Glimmer-1.5-30B-NVFP4`와 `Muse-Glimmer-1.5-30B-NVFP4-assistant`를 한 쌍으로 다룬다. **파일을 읽는 기준은 §1–2, 텍스트 실행 계약은 §2–4, 프롬프트는 §5, 두 GPU의 배치와 용량은 §6**이다. 인덱스는 0부터, 구간은 `[start,end)`, 행렬은 `[출력 N,입력 K]`이며 `Linear(x,W)=xWᵀ`다. MiB와 GiB는 2²⁰ B와 2³⁰ B, GB/s는 10⁹ B/s다.

> **로더와 스케줄러의 기준값**
>
> 텍스트 1,619개, 15,670,316,280 B에 vision 1,159개, 1,730,770,120 B를 더하면 타깃 전체다. 드래프트는 153개, 1,870,207,632 B이며 임베딩과 출력 헤드를 타깃에서 빌린다. **타깃만** 임베딩에 무가중 RMSNorm을 적용하고 헤드 출력에 `×1/√26 → cap 20`을 적용한다. 드래프트는 원시 임베딩과 원시 unary logits을 쓴다. 한 블록은 미계산 anchor 1개와 제안 15개다.

**검증 범위** 2026-12-20 UTC, `CUDA_VISIBLE_DEVICES=""`, 로컬 읽기 전용 CPU 검사. 색인·6개 헤더·dtype·shape·범위·양자화 맵·FP32 상수는 전수 대조했다. **2,931개 텐서 각각**에서 앞 `min(32,크기)` B를 읽었다. 양자 행렬 754개의 첫 블록과 일부 임베딩 행을 복원하고 AutoTokenizer 3개 사례를 왕복 검사했다. §2.4, §4.6, §5.3에 재현 코드를 실었다. 본문에서 파일 관측, 설치 소스의 실행 순서, 엔진 설계·추정치를 구분한다. 전체 payload 해시, 학습 전 가중치, GPU 로짓·수락률·속도·절전 실측까지 검증한 범위는 아니다.

### 근거와 버전

| 기호 | 경로 및 용도 |
|---|---|
| T | `/hdd/model/Muse-Glimmer-1.5-30B-NVFP4` |
| A | `/hdd/model/Muse-Glimmer-1.5-30B-NVFP4-assistant` |
| O | `/hdd/model/Muse-Glimmer-NVFP4`, [1.0 명세](muse-glimmer-math-spec.md) §1–5 |
| C, Q, I | 각 디렉터리의 `config.json`, `hf_quant_config.json`, `model.safetensors.index.json` |
| R | `T/qat_quantization_spec.json`, `muse_glimmer_1_5_qat_spec_v1` |
| P | `/hdd/tools/vllm-qwen4/.venv/lib/python3.12/site-packages`, Python 3.12.13 |
| H | `P/transformers/models/muse_glimmer/modeling_muse_glimmer.py`, Transformers 5.25.1 |
| V, M, S | `P/vllm` 0.35.0rc1.dev528+gfce098680, `V/model_executor`, `V/v1/worker/gpu/spec_decode` |
| F, D, D2 | `M/models/muse_glimmer.py`, `M/models/qwen3_dflash.py`, `M/models/qwen3_dflash2.py` |
| MO, N4 | `M/layers/quantization/modelopt.py`, `M/layers/quantization/utils/nvfp4_emulation_utils.py` |
| LP, FA | `M/layers/logits_processor.py`, `V/v1/attention/backends/flash_attn.py` |
| 비교 | [Inkling-2 §5](inkling2-math-spec.md#5-dflash2-제안-검증과-상태-복구), [Qwen4 §4](qwen4-math-spec.md#4-dflash2-block_input과-검증), [하드웨어 계약](README.md), [HW 실측](hw-microbench.md) |

`파일:줄`은 이 설치본의 줄 번호다. T/C의 `transformers_version=5.15.0.dev0`는 내보낼 때 기록한 값이다. T와 A의 Q는 모두 `producer={name:modelopt,version:0.39.0}`이다. 다음 SHA-256은 원본 파일 바이트에 대한 값이다. 토크나이저 관련 4개는 §5에 있다.

```text
T/C  9d3946613433099a0ef754071e75d04ffec69cc844d839bd2c91602bc9fa869e
T/Q  40ee23b2b9371dd31100261f0e070316a8b95f3e7675224fc7716bebe1fc87d8
R    aac15dad631f6ffce224498f9621789baa22209c10be31049cac835bb39d32bf
T/I  a2fa2095e1b2ee844f0f03075c9672191a03893433689fe7b1b77197707e309a
A/C  f9fc7c8777e92da5c9802b34b0940f57500080cb78f413ac59a867b2c6e45b53
A/Q  fcb7a7553b54ad019a26b22b97ec0adac44c7144d0504f1f1ff124e17acfb397
A/I  0d7703c703be551e4c570f26189fc97e44ab3d14f13a5d4ec10f80feb0c37bc2
F    40a95a573229dc4e5db45553ad239e4c56a54f710eb28d43741e2af1aa8791b0
H    d2ebbd8d6e7c6d4c17673d52e5e6fde746973944a3e8ceac2f060eee1c99b4b9
D    084d623ba5ca01dec2a9621557902a3a25cd2a76519ed2286f3866bec65a63ef
D2   91b675a53140ae268b071832f1cb7d5df157be6bf9f04475862edb75bc370276
MO   fe6a7729d98f35a1d7d5568b809ff57a8183c28b07716c69fbe062ed8ca431b2
```

**재현 방법** 아래 명령은 문서에 있는 Python 블록 세 개를 각각 새 프로세스에서 실행한다. 임시 스크립트 파일이나 GPU 초기화가 필요 없다.

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
source /etc/profile.d/barbatos-rust-cuda.sh
set -eo pipefail
cd /data/barbatos-serve/workspace
for n in 1 2 3; do
    awk -v want="$n" '/^\140\140\140python$/ {i++; active=1; next}
                      /^\140\140\140$/       {active=0}
                      active && i==want {print}' docs/spec/muse-glimmer-1.5-math-spec.md |
        /hdd/tools/vllm-qwen4/.venv/bin/python -B -
done
```

## 1. 체크포인트와 텐서 전수 지도

### 1.1 파일 경계와 색인

T1…T5는 `T/model-00001-of-00005.safetensors`…`model-00005-of-00005.safetensors`, A1은 `A/model.safetensors`다. 선두 little-endian u64가 패딩을 포함한 헤더 길이 `h`다. JSON의 `data_offsets=[lo,hi]`는 파일의 `[8+h+lo,8+h+hi)`를 가리킨다. T5의 `__metadata__={"format":"pt","quant_method":"modelopt"}`는 텐서에서 제외한다. 나머지 5개 헤더에는 이 키가 없다.

| 파일 | 텐서 | h | 데이터 시작 | payload B | 파일 B |
|---|---:|---:|---:|---:|---:|
| T1 | 820 | 105,728 | 105,736 | 4,453,623,884 | 4,453,729,620 |
| T2 | 320 | 39,288 | 39,296 | 4,486,676,960 | 4,486,716,256 |
| T3 | 320 | 39,272 | 39,280 | 4,486,676,960 | 4,486,716,240 |
| T4 | 159 | 19,368 | 19,376 | 2,243,338,476 | 2,243,357,852 |
| **T1–4 텍스트** | **1,619** | 203,656 | 합 203,688 | **15,670,316,280** | **15,670,519,968** |
| T5 vision | 1,159 | 139,800 | 139,808 | 1,730,770,120 | 1,730,909,928 |
| **T 전체** | **2,778** | 343,456 | 합 343,496 | **17,401,086,400** | **17,401,429,896** |
| **A1 전체** | **153** | 16,200 | 16,208 | **1,870,207,632** | **1,870,223,840** |

- 두 색인의 `weight_map`, 헤더, 아래 키 전개표를 대조한 결과는 **누락 0, 추가 0, 중복 0, 샤드 오배정 0**이다. 모든 범위는 offset순으로 0부터 연속이다. `hi−lo=prod(shape)×dtype_bytes`, 마지막 `hi=파일 길이−8−h`다. 빈틈·겹침·후미 잔여가 없다.
- **T/I.metadata.total_size=17,401,429,896**은 파일 합이다. payload와의 차이는 정확히 343,496 B다. **A/I.metadata.total_size=1,870,207,632**는 payload다. 두 값에 같은 검증식을 강제하면 정상 파일을 거부한다.
- T의 payload는 16.206025 GiB, 그중 텍스트 14.594119 GiB, vision 1.611905 GiB다. T 최상위 일반 파일 합계는 `.gitattributes` 포함, 하위 캐시 제외 17,430,148,363 B = 16.233091 GiB다. A의 payload는 1.741767 GiB다. 양자화 보조 키를 빼고 packed 원소 수를 복구하면 텍스트 27,854,780,928개, vision 1,921,845,760개, 합 29,776,626,688개, A 2,772,159,744개다.
- T1에는 양쪽 vocab, 52층의 모든 `self_attn`이 있다. 나머지 층별 키는 문자열 정렬 기준으로 T1에 0,1층, T2에 10…19,2,20…28층, T3에 29,3,30…39,4,40…46층, T4에 47…49,5,50,51,6…9층이 들어간다. **예외는 10,29,47층의 `input_layernorm.weight`와 `mlp.down_proj.input_scale`**으로 각각 한 파일 앞 T1,T2,T3에 있다. 마지막 텍스트 norm은 T4다. 주소 계산은 항상 각 키의 `weight_map`에서 시작한다.

| dtype | T 텍스트 수 / B | T vision 수 / B | A 수 / B |
|---|---:|---:|---:|
| U8 | 418 / 13,926,694,912 | 300 / 380,313,600 | 36 / 1,277,952,000 |
| F8_E4M3 | 418 / 1,740,836,864 | 300 / 1,202,995,200 | 36 / 159,744,000 |
| F32 | 574 / 2,296 | 50 / 200 | 36 / 144 |
| BF16 | 209 / 2,782,208 | 509 / 147,461,120 | 45 / 432,511,488 |

### 1.2 표를 실제 키로 전개하는 규칙

다음 표에서 모듈 `p`의 행 하나는 아래 접미사를 **모두** 생성한다. `[]`는 0차원 스칼라, `[1]`은 1차원이다. BF16 행은 키 자체와 저장 shape이다. 중괄호는 각 이름을 따로 전개한다. B 열은 이름 하나, 층 하나에 대한 값이며 명시한 bias까지 포함한다.

| 형식 | `p`에 붙이는 접미사, dtype, 실제 shape | 키 수 |
|---|---|---:|
| W4A16 | `.weight U8[N,K/2]`, `.weight_scale F8_E4M3[N,K/16]`, `.weight_scale_2 F32[1]` | 3 |
| W4A16(A) | 타깃 W4A16과 같고 `.weight_scale_2 F32[]` | 3 |
| W4A4 | W4A16(A) 세 키와 `.input_scale F32[]` | 4 |
| MX | `.weight F8_E4M3[N,K]`, `.weight_scale_inv U8[N,K/32]` | 2 |
| +b | 해당 모듈에 `.bias BF16[N]` 추가 | +1 |

W4A16과 W4A16(A)의 알고리즘 이름은 `W4A16_NVFP4`, W4A4는 `NVFP4`, MX는 `MXFP8`이다. 예를 들어 W4A4 down은 `[6656,9984]`, `[6656,1248]`, `[]`, `[]`다. 두 모델 모두 `C.quantization_config == Q.quantization ∪ {quant_method:"modelopt"}`이며 `kv_cache_quant_algo=null`이다.

### 1.3 타깃 텍스트

`B=model.language_model`, `L=B.layers.{i}`, `i=0…51`이다. `lm_head`는 최상위에 있다.

| 실제 키 또는 모듈 | 형식 | 논리 shape | 개당 B | 전개 키 수 |
|---|---|---|---:|---:|
| `B.embed_tokens` | W4A16 | [202048,6656] | 756,467,716 | 3 |
| `lm_head` | W4A16 | [202048,6656] | 756,467,716 | 3 |
| `B.norm.weight` | BF16 | [6656] | 13,312 | 1 |
| `L.{input,post_attention,pre_feedforward,post_feedforward}_layernorm.weight` | BF16 | [6656] | 13,312 | 208 |
| `L.self_attn.{q_proj,gate_proj}` | W4A16 | [4096,6656] | 15,335,428 | 312 |
| `L.self_attn.{k_proj,v_proj}` | W4A16 | [256,6656] | 958,468 | 312 |
| `L.self_attn.o_proj` | W4A16 | [6656,4096] | 15,335,428 | 156 |
| `L.mlp.{gate_proj,up_proj}` | W4A4 | [19968,6656] | 74,760,200 | 416 |
| `L.mlp.down_proj` | W4A4 | [6656,19968] | 74,760,200 | 208 |

전역 7개 + 52×31개다. 한 층은 attention 47,923,220 B + MLP 224,280,600 B + norm 53,248 B = **272,257,068 B**다. T/Q에는 텍스트 W4A16 262개, W4A4 156개가 있다. 텍스트의 bias, Q/K norm weight, embed norm weight, RoPE 버퍼, KV scale, zero point는 모두 0개다.

### 1.4 타깃 vision

`U=model.vision_tower`, `Z=U.layers.{j}`, `j=0…49`다. 50층의 MX 250개, W4A16 50개를 더하면 T/Q의 `quantization.quantized_layers`에는 총 718개 모듈이 있다. `quant_algo=MIXED_PRECISION`이다. `group_size`는 NVFP4 두 종류 16, MX 32다. `exclude_modules`는 아래 patch_embedding, adapter fc1·fc2, vision_projection 네 모듈이다.

| 실제 키 또는 모듈 | 형식 | 논리 shape | 개당 B | 전개 키 수 |
|---|---|---|---:|---:|
| `U.patch_embedder.patch_embedding.weight` | BF16 | [1536,1176] | 3,612,672 | 1 |
| `U.patch_embedder.position_embedding_table.weight` | BF16 | [1024,1536] | 3,145,728 | 1 |
| `U.{ln_pre,ln_post}.{weight,bias}` | BF16 | [1536] | 3,072 | 4 |
| `Z.{norm1,norm2}.{weight,bias}` | BF16 | [1536] | 3,072 | 200 |
| `Z.attn.{q_proj,k_proj,v_proj,proj}` | MX+b | [1536,1536] | 2,436,096 | 600 |
| `Z.mlp.fc1` | W4A16+b | [8960,1536] | 7,759,364 | 200 |
| `Z.mlp.fc2` | MX+b | [1536,8960] | 14,195,712 | 150 |
| `model.vision_adapter.fc1.weight` | BF16 | [4096,6144] | 50,331,648 | 1 |
| `model.vision_adapter.fc2.weight` | BF16 | [4096,4096] | 33,554,432 | 1 |
| `model.vision_projection.weight` | BF16 | [6656,4096] | 54,525,952 | 1 |

전역 9개 + 50×23개다. 한 층은 31,711,748 B다. R의 `serving_package_vision_encoder`는 텍스트 QAT 모델을 연결한 상태의 중요도 가중 PTQ다. 패치 폭은 `2×14×14×3=1176`, 위치 표는 32×32, 16 heads×96, θ=10000, full 층은 `3,7,…,47,49`이고 나머지는 window다. LN 전처리와 50층, 역순열, LN 후처리, 2×2 pixel shuffle로 6144가 된다. `GELU(fc2(GELU(fc1(x)))) → vision_projection → 무가중 perception_emb_norm`이 6656 폭의 텍스트 삽입 벡터다. `H:789–874,888–913,995–1038`, `F:822–834,1312–1328`. 텍스트 전용 서비스는 T5를 상주 예산에서 빼고 미디어 입력은 전처리 전에 분리한다.

### 1.5 드래프트 전수 표

`A/C.architectures=["DFlash2DraftModel"]`, `model_type=qwen3`, `dtype=bfloat16`, `use_cache=false`다. `Dℓ=layers.{ℓ}`에서 `ℓ=0…4`다. 루트의 `model.` 접두사는 없다. Q가 전역 W4A16_NVFP4, `group_size=16`을 지정한다. 제외 패턴은 `candidate_selector*`, `*attention_conv*`, `*mlp_conv*`, `*embed_tokens*`, `*lm_head*`이다.

| 실제 키 또는 모듈 | 형식 | 논리 shape | 개당 B | 전개 키 수 |
|---|---|---|---:|---:|
| `fc` | W4A16(A) | [6656,33280] | 124,600,324 | 3 |
| `{hidden_norm,norm}.weight` | BF16 | [6656] | 13,312 | 2 |
| `candidate_selector.hidden_projection.weight` | BF16 | [256,6656] | 3,407,872 | 1 |
| `candidate_selector.{predecessor,successor}_codebook` | BF16 | [202048,256] | 103,448,576 | 2 |
| `Dℓ.{input,post_attention}_layernorm.weight` | BF16 | [6656] | 13,312 | 10 |
| `Dℓ.self_attn.{q_norm,k_norm}.weight` | BF16 | [128] | 256 | 10 |
| `Dℓ.self_attn.q_proj` | W4A16(A) | [4096,6656] | 15,335,428 | 15 |
| `Dℓ.self_attn.{k_proj,v_proj}` | W4A16(A) | [1024,6656] | 3,833,860 | 30 |
| `Dℓ.self_attn.o_proj` | W4A16(A) | [6656,4096] | 15,335,428 | 15 |
| `Dℓ.mlp.{gate_proj,up_proj}` | W4A16(A) | [19968,6656] | 74,760,196 | 30 |
| `Dℓ.mlp.down_proj` | W4A16(A) | [6656,19968] | 74,760,196 | 15 |
| `Dℓ.{attention_conv,mlp_conv}.base_kernel` | BF16 | [2,2,6656] | 53,248 | 10 |
| `Dℓ.{attention_conv,mlp_conv}.kernel_projection.weight` | BF16 | [1664,6656] | 22,151,168 | 10 |

전역 8개 + 5×29개다. 한 층은 307,055,132 B다. NVFP4 36개 모듈의 108개 키가 1,437,696,144 B, BF16 45개가 432,511,488 B다. `input_scale`, 별도 embedding, `lm_head`, `mask_embedding`, `d2t`, bias, 타깃식 attention gate가 없다. A 디렉터리에도 `mask_embedding.pt`가 없다. `tie_word_embeddings=false`와 타깃의 두 독립 행렬을 드래프트와 공유하는 것은 양립한다.

### 1.6 1.0에서 바뀐 범위

O와 T의 C를 재귀 비교하고 O의 5개 헤더와 T1–4를 원본 키로 비교했다. O는 타깃만 들어 있는 RadixArk FP-AWQ 패키지이고 T는 QAT 텍스트와 PTQ vision을 결합한 ModelOpt 패키지다. 두 텍스트 집합의 공통 키 1,357개 중 dtype·shape 유지 1,043개, 변경 314개다. 추가 262개, 제거 261개다. 유지 개수는 메타데이터 기준이며 동일한 가중치 값이라는 뜻은 없다. 텍스트 payload는 19,667,683,780 B에서 **3,997,367,500 B 감소**했다. T5를 포함해도 O보다 2,266,597,380 B 작다.

| 항목 | O 1.0 | T 1.5 |
|---|---|---|
| 실제 헤더 / 양자화 맵 | 헤더 `model.language_model.*`, 맵 `model.*`, 맵의 `self_attn.output_gate_proj` | 헤더 접두사 유지, 맵도 `model.language_model.*`와 `self_attn.gate_proj` 사용 |
| `text_config` | `max_position_embeddings=131072`, `pad_token_id=null` | `1048576`, `200018`. 다른 필드는 동일 |
| `vision_config` | 설정은 있으나 가중치 0개 | `use_ij_pos_encoding=true`, `video_compression_ratio=4` 추가, T5 실물 포함 |
| processor | 비디오 프레임 토큰 최대 144, 96 frames | `max_video_frame_tokens=256`, `num_frames=600`, `video_compression_ratio=4` 추가 |
| 양자화 메타데이터 | `MIXED_PRECISION` 366개, `ignore=[]`, `exclude_modules=[]` | 718개, `ignore` 제거, vision 4개 제외, `quant_method=modelopt`(C), 생산자(Q), 명시적 KV null, R 추가 |
| embed | NVFP4 gather, `g:[]` | W4A16 gather, `g:[1]` |
| Q/K/attention gate/O | NVFP4 W4A4, 각각 `input_scale=1`, `g:[]` | W4A16, 208개 `input_scale` 제거, `g:[1]` |
| V | BF16 [256,6656], 맵 밖 | W4A16, U8 [256,3328], scale 2개씩 추가 |
| MLP gate·up | W4A4, `input_scale=1` | W4A4, 두 정적 입력 scale을 층별로 보정 |
| MLP down | MX, F8_E4M3, `weight_scale_inv` | W4A4, U8, `weight_scale`·`weight_scale_2`·`input_scale` 추가 |
| 헤드 | MX, F8_E4M3, `weight_scale_inv` | W4A16, U8, `weight_scale`·`weight_scale_2` 추가 |
| 상수와 융합 | F32 625개, Q/K의 `g`는 32층만 동일, Q/attn gate는 전부 다름 | 텍스트 F32 574개, 52개 층 각각 `[Q,K,V,gate]` 동일, `[MLP gate,up]` 동일 |
| 실행·프로토콜 | BF16 KV 기준, 이 O 디렉터리는 단독 타깃 | R의 global NVFP4 KV 선택 경로, A와 블록 16, 토큰·템플릿·생성 변경은 §5 |

C에서 양자화 객체를 제외하면 위의 텍스트 2개와 vision 2개만 달라졌다. 52층 순서, GQA, RoPE, 네 norm, 출력 배율과 cap은 유지된다. `F:1134–1214,1372–1374`의 런타임 이름으로 바꿀 때에만 `model.language_model. → model.`, `.self_attn.gate_proj → .self_attn.output_gate_proj`를 적용한다. MLP gate에 이 치환을 적용하지 않는다. 구식 `model.layers.*` 전용 norm 재명명도 생략한다. T/C와 T/Q는 원본 키로 조회한 뒤 실행 모듈과 결합한다.

**설치본의 로더 확인 사항** `F:1060–1068`의 `VocabParallelEmbedding` 생성자에는 `quant_config`가 전달되지 않는다. `MO:2437–2450`에 W4A16 임베딩 분기가 있어도 이 호출만으로 packed lookup이 보장되지 않는다. vision도 `F:345–459,822–834,1244–1259`의 연산과 파일의 PTQ 키를 따로 대조해야 한다. §2의 직접 복원과 §1의 전수 표를 기준으로 한다. 설치 소스를 읽은 결과로 자동 로더 성공을 가정하지 않는다.

## 2. QAT 가중치와 활성화

### 2.1 NVFP4 복원

근거는 `R.weights`, `R.activations`, `R.hf_config_note`, `MO:1855–1918,2626–2678,3377–3392,3442–3463`, `N4:295–351,554–571,641–675`다. `F32(x)`, `B16(x)`는 각각 FP32, BF16 반올림이다. `R4`, `R8`은 포화 후 최근접 짝수 반올림(RTNE)한 E2M1, E4M3FN의 **수치**다.

```text
b = weight[r*(K/2) + floor(k/2)]
n = (b >> (4*(k mod 2))) & 15
F4(n) = (-1)^(n>>3) · [0, 0.5, 1, 1.5, 2, 3, 4, 6][n & 7]
u = raw_byte(weight_scale[r*(K/16) + floor(k/16)])
e = (u >> 3) & 15,  m = u & 7
F8(u) = (-1)^(u>>7) · (m·2^-9 if e==0 else (1+m/8)·2^(e-7))
g = read_f32_le(weight_scale_2)
Ŵ[r,k] = F32(F4(n) · F32(F8(u) · g))
```

- **짝수 K열은 low nibble**, 홀수는 high다. `0x8`은 −0이다. E4M3FN의 `0x7f,0xff`는 NaN이다. `0x01=2^-9`, `0x38=1`, `0x7e=448`이다. 16개 연속 값마다 8 B + 1 B, 모듈마다 g 4 B다. 파일에는 선형 row-major scale이 있고 커널용 swizzle은 로드 후에 수행한다.
- `2688=6×448`이다. R에서 학습 가중치의 양자화 승수는 `G_w=2688/max(amax,1e−12)`, **저장 복원 계수 `g=weight_scale_2=amax/2688`**다. 융합 그룹이면 공유하는 global을 쓴다. 학습식의 블록 scale은 `s_w=R8(clamp(G_w·max16(|w|)/6,2^-9,448))`, 값은 `R4(clamp(w·G_w/s_w,−6,6))`다. 서빙은 저장된 scale과 nibble에 위 복원식을 적용한다. 원본 amax를 양자화 후의 최대값으로 재추정하지 않는다.
- T의 `weight_scale_2` 468개와 A의 36개 모두 양수·유한이다. T에서 Q/K/V/attention gate의 4바이트가 52/52층 일치한다. O 투영까지 같은 경우는 층 0뿐이다. MLP gate/up의 g와 `input_scale`은 각각 52/52쌍 일치하며 down의 g는 52층 모두 별개다. A도 Q/K/V 및 gate/up이 각각 5/5층 일치한다. 융합해도 행별 `weight_scale`은 서로 다른 위치에 둔다.
- **W4A16_NVFP4**는 위 복원 가중치와 BF16 입력으로 선형 연산한다. 비교용 경로는 W를 BF16으로 복원하고 FP32 누산 후 BF16 반환이다. 임베딩은 한 행에 데이터 3,328 B + scale 416 B를 읽어 BF16으로 바꾼다. `lm_head`도 W4A16 선형층이다. W4A16에 정적 활성 계수나 동적 FP4 입력을 추가하지 않는다.
- **vision MXFP8**의 `weight_scale_inv`는 E8M0 지수 바이트다. `v<255`에서 `Ŵ[r,k]=F8(weight[r,k])·2^(v−127)`, `v=weight_scale_inv[r,k//32]`다. `255`는 비정상이다. 정적 `input_scale`과 g가 없다. `MO:2923–2948,3442–3447`의 MX 경로는 동적 MXFP8 입력을 선택한다. R은 vision 가중치와 정적 입력 scale 부재를 규정한다.

### 2.2 NVFP4 W4A4의 정적 전역값과 동적 블록값

`R.activations.mlp`는 **학습 레시피**, `R.weights.serving_package_scales`와 `R.hf_config_note`는 **출하본**이다. `MO:2681–2717,3057–3065,3350–3357,3455–3463`에서 `a=input_scale`을 `input_global_scale`로 보존하고 `input_global_scale_inv=F32(1/a)`를 만든다. `M/kernels/linear/nvfp4/base.py:46–65`, `cutlass.py:51–83`, `emulation.py:36–45` 및 `N4:368–438,770–853`을 함께 적용한다.

| 경로 | 양자화할 때 곱하는 G | 복원할 때 곱하는 a | 범위 |
|---|---|---|---|
| R의 학습 MLP | `2688/max(row_amax,1e−12)` | `1/G` | 토큰 행마다 1개 |
| T의 W4A4 MLP | `F32(1/input_scale)` | 파일 `input_scale` | projection마다 정적 1개 |
| R의 global KV | 1 | 1 | 고정, §3 |
| T의 W4A16, A의 모든 선형층 | 입력 FP4 인코딩 생략 | 해당 없음 | BF16 입력 |

한 입력 행의 K축을 16개씩 자른다. 각 블록 j에서 다음을 계산한다. `α`까지 이미 적용한 두 복원 벡터의 dot에는 α를 다시 곱하지 않는다.

```text
m_j = max_t |x[16j+t]|                                      t=0…15
s_x[j] = R8(clamp(F32(G · F32(m_j · F32(1/6))), 0, 448))
v_j = 0 if s_x[j] == 0 else F32(G / s_x[j])
q_x[j,t] = R4(clamp(F32(x[16j+t] · v_j), −6, 6))
x̂[j,t] = q_x[j,t] · s_x[j] · a
α = F32(a · g)
y[r] = B16(α · Σ_j s_x[j] · s_w[r,j] · Σ_t q_x[j,t] · F4(n[r,j,t]))
```

`s_x`는 매 입력에서 새로 계산한다. RTNE의 양수 중점 `0.25,0.75,1.25,1.75,2.5,3.5,5`는 각각 `0,1,1,2,2,4,4`다. **가중치에 명시된 2⁻⁹ 하한**과 구분한다. N4의 활성 참조는 0을 허용하며 scale이 0이면 그 블록은 0으로 복원한다. 직접 나눗셈, 역수를 곱하는 순서, fused GEMM의 누산과 cast 차이는 GPU 비교 때 고정한다.

**정적 값 전수 검사** 52×3=156개 모두 양수·유한이며 1.0인 값은 없다. gate/up은 종류별로 서로 다른 값이 42개, down은 50개다. 아래는 4바이트 little-endian 원본과 그 FP32 값이다.

| 층 | gate=up hex | a | down hex | a |
|---:|---|---:|---|---:|
| 0 | `abaa3a3d` | 0.0455729179084301 | `7a9e473e` | 0.1949404776096344 |
| 3 | `5555d53c` | 0.02604166604578495 | `1886b13e` | 0.3467261791229248 (최대) |
| 24 | `f43c8f3c` | 0.0174851194024086 (최소) | `f43c8f3d` | 0.0699404776096344 |
| 36 | `e879de3c` | 0.0271577388048172 | `2549723c` | 0.014787946827709675 (최소) |
| 50 | `1886613d` | 0.0550595223903656 (최대) | `0000803d` | 0.0625 |
| 51 | `b76d3b3d` | 0.0457589291036129 | `9ee7993d` | 0.075148805975914 |

다음은 **전 52층의 정확한 a**를 짧게 나타낸 것이다. 각 숫자를 2688로 나눈 뒤 **한 번** FP32로 반올림하면 156개 원본과 비트 단위로 일치한다. 각 줄은 13층씩이다. 예를 들어 0층의 양자화 승수는 gate/up 약 21.942857, down 약 5.129771이다. 두 FP32 α는 각각 `3.5431651213002624e−6`, `3.2011885195970535e−5`다. 이 표는 파일 관측값의 무손실 표기다.

```text
i        gate = up
 0–12    122.5 95 124.5 70 103.5 71 88.5 89.5 72 54 70 62.5 83
13–25    83 95.5 85 85 76 90.5 87 84 124 130 57.5 47 62.25
26–38    59.75 69.5 79.5 70.5 79.5 77 79.5 74.5 76 68.5 73 79 89
39–51    60.75 57.5 59.5 64 70 102 98 87 123.5 87 94 148 123
i        down
 0–12    524 476 420 932 880 476 600 644 199 176 280 193 144
13–25    166 146 122.5 135 121.5 97 154 63.5 192 296 141 188 51.75
26–38    75 47.5 54.5 42 48.75 44.25 48.5 63.25 72 43.5 39.75 181 131
39–51    142 201 100 144 376 290 318 175 286 139 149 168 202
```

### 2.3 실제 블록과 수치 기준

행 0, K열 0…15를 복원했다. 표의 T 번호는 **weight가 있는 파일**이다. `s`는 raw hex와 E4M3 값, `g`는 FP32 little-endian 바이트, 마지막 열은 §2.1의 FP32 앞 두 값이다. `att`는 `self_attn`이다. q, k, v, gate, up, down, o에 `_proj`를 붙인다.

| 파일·모듈 | 8 B 순서 | s | g | Ŵ[0,0:2] |
|---|---|---|---|---|
| T1 B.embed_tokens | `515f06561e567612` | 55=13 | `c3308c3a` | 0.006952195, 0.041713171 |
| T1 L0.att.q | `306d3311bc4300fd` | 59=18 | `dbb69d38` | 0, 0.0020305086 |
| T1 L0.att.k | `643955a0e6cb9fcb` | 66=56 | `dbb69d38` | 0.0084228516, 0.016845703 |
| T1 L0.att.v | `024ad09b1df7e241` | 60=32 | `dbb69d38` | 0.0024065289, 0 |
| T1 L0.att.gate | `0d0ecd9f4b4714da` | 61=36 | `dbb69d38` | −0.0081220344, 0 |
| T1 L0.att.o | `fe02c106c0baae16` | 60=32 | `dbb69d38` | −0.0096261157, −0.014439173 |
| T1 L0.mlp.gate | `76c41394d0f76c64` | 5c=24 | `310ca338` | 0.0074637281, 0.011195593 |
| T1 L0.mlp.up | `de13dd725e33fe5e` | 60=32 | `310ca338` | −0.0099516371, −0.0074637281 |
| T1 L0.mlp.down | `79465d54fb099564` | 54=12 | `c3302c39` | −0.00098528177, 0.011823381 |
| T1 lm_head | `af9cb160d2b92cac` | 62=40 | `5555553a` | −0.1953125, −0.032552082 |
| T2 L10.mlp.down | `c6c059df249d4a55` | 58=16 | `2449f238` | 0.0073939729, −0.0036969865 |
| T3 L29.mlp.down | `fa6d315ef5695629` | 5f=30 | `e7799e38` | −0.0022670201, −0.013602121 |
| T4 L47.mlp.down | `079ef626e7e6bf4b` | 5e=28 | `abaa8a38` | 0.011108398, 0 |
| T5 Z0.mlp.fc1 | `effb6f54507dbeef` | 63=44 | `00003039` | −0.044311523, −0.029541016 |
| A1 fc | `fc7fc14744fb3dd5` | 5e=28 | `25497239` | −0.012939453, −0.038818359 |
| A1 D0.att.q | `b490a321ae10a7b1` | 6c=96 | `3dcf3339` | 0.032924108, −0.024693081 |
| A1 D0.att.k | `02df41600994dc1c` | 69=72 | `3dcf3339` | 0.012346541, 0 |
| A1 D0.att.v | `a650a333c60209fc` | 66=56 | `3dcf3339` | 0.038411457, −0.0096028643 |
| A1 D0.att.o | `c671c33f9667344b` | 60=32 | `310c6339` | 0.027715774, −0.013857887 |
| A1 D0.mlp.gate | `2d21e325c57a5e5f` | 63=44 | `9ee75939` | −0.027430944, 0.0091436477 |
| A1 D0.mlp.up | `134ee6457a7bba74` | 60=32 | `9ee75939` | 0.0099748876, 0.0033249627 |
| A1 D0.mlp.down | `e7fe79d730dfbcd1` | 65=52 | `25493239` | 0.053048272, −0.035365514 |

- 예를 들어 T1 Q의 `0x30`은 `[0,+1.5]`, `g=0.00007520402868976817`이다. 0층 gate/up의 `g=0.00007774716505082324`, down의 `g=0.0001642136339796707`이다. 첫 블록의 scale이 다른 두 행렬도 g를 공유할 수 있다.
- T5 `Z0.attn.q_proj.weight` 앞 16 B는 `646f56eae9e265d478e76af5e3ecf8e5`이고 첫 `weight_scale_inv=0x73`이므로 `2^(115−127)=2^-12`를 곱한다. A1 `hidden_norm.weight`, `layers.0.attention_conv.base_kernel`, `candidate_selector.hidden_projection.weight`의 앞 8 B는 각각 `c73ebf3eaf3eae3e`, `bf3eae3ebd3ecc3e`, `58b917bc50bcd13b`이다.
- T1의 BOS 200000은 `4444e267bee72e9a / 4b`, mask 201818은 `54d75a9a54cfa925 / 5a`로 시작한다. 복원한 **BF16 전체 행**에서 RMS(ε 제외)는 각각 0.0618551477, 0.0624477790이다. mask 행 앞 두 BF16 값은 0.042724609375와 0.06396484375다. TP 경계 101023과 101024는 `4d3212d2bc794273 / 5b`, `acf6d16cb5a2b20d / 5c`다.

### 2.4 실행 가능한 CPU 전수 검사

CT211에서 `export CUDA_VISIBLE_DEVICES=""`, `source /etc/profile.d/barbatos-rust-cuda.sh` 후 이 블록을 `python3 -B -`의 표준 입력으로 실행한다. 표준 라이브러리만 사용하며 `assert`를 유지한다. 아래 검사는 키를 표에서 독립 생성한다. 헤더 SHA-256은 파일명순 헤더 원문(길이 필드 제외), 표본은 키순으로 이어 붙인 71,424 B와 3,888 B, 블록은 모듈명순으로 첫 16개(MX는 32개)의 little-endian FP32를 이어 붙인 값이다. 156개 a는 층순, 층 안에서는 gate,up,down 순이다. 별도로 `ml_dtypes.float4_e2m1fn`, `float8_e4m3fn`, `float8_e8m0fnu`로 복원한 718+36개 블록의 해시도 아래 상수와 일치했다.

```python
import os, json, struct, math, hashlib
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
T = Path("/hdd/model/Muse-Glimmer-1.5-30B-NVFP4")
A = T.with_name(T.name + "-assistant")
B = "model.language_model"
V = "model.vision_tower"
def unique(items):
    d = dict(items)
    assert len(d) == len(items)
    return d
def doc(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)
def expected(d):
    keys, alg = {}, {}
    def put(k, shape, dtype="BF16"):
        assert k not in keys
        keys[k] = (dtype, list(shape))
    def matrix(p, n, k, kind="W4A16_NVFP4", bias=False):
        mx = kind == "MXFP8"
        alg[p] = dict(quant_algo=kind, group_size=32 if mx else 16)
        if mx:
            put(p+".weight", (n,k), "F8_E4M3")
            put(p+".weight_scale_inv", (n,k//32), "U8")
        else:
            put(p+".weight", (n,k//2), "U8")
            put(p+".weight_scale", (n,k//16), "F8_E4M3")
            put(p+".weight_scale_2", () if d==A or kind=="NVFP4" else (1,), "F32")
            if kind == "NVFP4":
                put(p+".input_scale", (), "F32")
        if bias:
            put(p+".bias", (n,))
    if d == T:
        matrix(B+".embed_tokens",202048,6656)
        matrix("lm_head",202048,6656)
        put(B+".norm.weight",(6656,))
        put(V+".patch_embedder.patch_embedding.weight",(1536,1176))
        put(V+".patch_embedder.position_embedding_table.weight",(1024,1536))
        for k in ["ln_pre","ln_post"]:
            for a in ["weight","bias"]:
                put(f"{V}.{k}.{a}",(1536,))
        put("model.vision_adapter.fc1.weight",(4096,6144))
        put("model.vision_adapter.fc2.weight",(4096,4096))
        put("model.vision_projection.weight",(6656,4096))
        for i in range(50):
            p = f"{V}.layers.{i}."
            for k in ["norm1","norm2"]:
                for a in ["weight","bias"]:
                    put(p+k+"."+a,(1536,))
            for k in ["q_proj","k_proj","v_proj","proj"]:
                matrix(p+"attn."+k,1536,1536,"MXFP8",True)
            matrix(p+"mlp.fc1",8960,1536,bias=True)
            matrix(p+"mlp.fc2",1536,8960,"MXFP8",True)
    else:
        matrix("fc",6656,33280)
        for k in ["hidden_norm","norm"]:
            put(k+".weight",(6656,))
        for k in ["predecessor","successor"]:
            put("candidate_selector."+k+"_codebook",(202048,256))
        put("candidate_selector.hidden_projection.weight",(256,6656))
    for i in range(52 if d==T else 5):
        p = (B+"." if d==T else "")+f"layers.{i}."
        for a in ["input","post_attention"] + (["pre_feedforward","post_feedforward"] if d==T else []):
            put(p+a+"_layernorm.weight",(6656,))
        matrix(p+"self_attn.q_proj",4096,6656)
        for name in ["k","v"]:
            matrix(p+"self_attn."+name+"_proj",256 if d==T else 1024,6656)
        matrix(p+"self_attn.o_proj",6656,4096)
        if d==T:
            matrix(p+"self_attn.gate_proj",4096,6656)
        else:
            for q in ["q","k"]:
                put(p+"self_attn."+q+"_norm.weight",(128,))
            for c in ["attention_conv","mlp_conv"]:
                put(p+c+".base_kernel",(2,2,6656))
                put(p+c+".kernel_projection.weight",(1664,6656))
        for name in ["gate","up","down"]:
            n,k = (6656,19968) if name=="down" else (19968,6656)
            matrix(p+"mlp."+name+"_proj",n,k,"NVFP4" if d==T else "W4A16_NVFP4")
    return keys, alg

def check(d):
    spec, alg = expected(d)
    c = doc(d/"config.json")
    config = doc(d/"hf_quant_config.json")
    assert config["producer"] == {"name":"modelopt","version":"0.39.0"}
    q = config["quantization"]
    assert c["quantization_config"] == dict(q,quant_method="modelopt")
    assert q["kv_cache_quant_algo"] is None
    if d==T:
        assert q["quant_algo"]=="MIXED_PRECISION" and len(alg)==718
        assert q["quantized_layers"] == alg
        assert q["exclude_modules"] == [V+".patch_embedder.patch_embedding",
              "model.vision_adapter.fc1","model.vision_adapter.fc2","model.vision_projection"]
        qat = doc(d/"qat_quantization_spec.json")
        tc = c["text_config"]
        assert (tc["max_position_embeddings"],tc["pad_token_id"])==(1048576,200018)
        assert tc["output_multiplier"]==1/math.sqrt(26) and tc["final_logit_softcapping"]==20
        gl = list(range(3,52,4))
        assert gl == qat["global_nope_layer_indices"]
        assert [i for i in range(52) if i not in gl] == qat["sliding_window_layer_indices"]
        assert tc["layer_types"] == (["sliding_attention"]*3+["full_attention"])*13
        assert tc["layer_rope_theta"] == [500000.0,500000.0,500000.0,0]*13
    else:
        assert q["quant_algo"]=="W4A16_NVFP4" and q["group_size"]==16 and len(alg)==36
        assert q["exclude_modules"]==["candidate_selector*","*attention_conv*","*mlp_conv*",
                                      "*embed_tokens*","*lm_head*"]
        assert c["dflash_config"]==dict(block_size=16,mask_token_id=201818,
            target_layer_ids=[1,13,25,37,49],conv_kernel_size=2,conv_group_size=16,
            selector_rank=256,selector_top_k=16)
        assert c["is_causal"] is False and c["layer_types"]==["sliding_attention"]*5
        assert c["sliding_window"]==2048 and c["rope_parameters"]["rope_theta"]==500000
        assert not (A/"mask_embedding.pt").exists()
    index = doc(d/"model.safetensors.index.json")
    files = sorted(d.glob("*.safetensors"))
    assert len(files)==(5 if d==T else 1)
    assert set(index["weight_map"])==set(spec)
    sample, size = {}, {}
    heads = hashlib.sha256()
    for f in files:
        with f.open("rb") as r:
            h, = struct.unpack("<Q",r.read(8))
            raw = r.read(h)
            heads.update(raw)
            header = json.loads(raw, object_pairs_hook=unique)
            header.pop("__metadata__",None)
            end = 0
            for k,x in sorted(header.items(),key=lambda item:item[1]["data_offsets"]):
                assert k not in sample and index["weight_map"][k]==f.name
                dtype, shape = spec[k]
                assert (x["dtype"],x["shape"])==(dtype,shape), k
                lo,hi = x["data_offsets"]
                n = math.prod(shape)*dict(U8=1,F8_E4M3=1,BF16=2,F32=4)[dtype]
                assert lo==end and hi-lo==n and n>0
                end,size[k] = hi,n
                r.seek(8+h+lo)
                sample[k] = r.read(min(32,n))
                assert len(sample[k])==min(32,n)
            assert 8+h+end==f.stat().st_size
            print(f.name,len(header),h,end)
    assert set(sample)==set(spec)
    file_bytes = sum(f.stat().st_size for f in files)
    total = sum(size.values())
    assert index["metadata"]["total_size"] == (file_bytes if d==T else total)
    if d==T:
        lang = [k for k in spec if k.startswith((B+".","lm_head."))]
        assert (len(lang),sum(size[k] for k in lang))==(1619,15670316280)
        assert (len(spec),total,file_bytes)==(2778,17401086400,17401429896)
    else:
        assert (len(spec),total,file_bytes)==(153,1870207632,1870223840)
    # §6.1의 분할안과 복제안
    def per_rank(names,replicate):
        return sum(size[k] if replicate(k) else size[k]//2 for k in names)
    if d==T:
        assert per_rank(lang,lambda k: spec[k][0] in ("BF16","F32"))==7836550392
    else:
        assert per_rank(spec,lambda k: "norm" in k or spec[k][0]=="F32")==935185040
        assert per_rank(spec,lambda k: k.startswith("fc.") or
                        spec[k][0] in ("BF16","F32"))==1213659792
    for k,(typ,shape) in spec.items():
        if typ=="F32":
            x = struct.unpack("<f",sample[k])[0]
            assert math.isfinite(x) and x>0, k
        if k.endswith(".weight_scale"):
            assert all(1<=u<=126 for u in sample[k]), k
        if k.endswith(".weight_scale_inv"):
            assert 255 not in sample[k], k
    hashes = (heads.hexdigest(), hashlib.sha256(b"".join(sample[k] for k in sorted(sample))).hexdigest())
    assert hashes == {
        T: ("e09f5a50f81b2d488edd8e2db6d9a6711ae31f4cb110161a336b85c68fe8eb2a",
            "f4a01b41d564099f41917b942c8d0f505a35f72c7c13e138d7b09a5778e40082"),
        A: ("a30396961bc762b6405096dbadde3720d3a1b71b969cd612fae7f168bac5adf4",
            "1e4b0744288cb96a9eaa99287d9f076e3c61d75de488d65c86cb66a6f851e119")
    }[d]
    return sample, alg

def f32(x):
    return struct.unpack("<f",struct.pack("<f",x))[0]
def read32(raw):
    return struct.unpack("<f",raw)[0]
def e4(u):
    assert (u & 127) != 127
    e,m = (u >> 3) & 15,u & 7
    return (-1 if u & 128 else 1)*(m*2**-9 if not e else (1+m/8)*2**(e-7))
mag = (0.,.5,1.,1.5,2.,3.,4.,6.)
def decode(raw,s,g):
    codes = [u for b in raw for u in (b & 15,b >> 4)]
    return [f32((-1 if u&8 else 1)*mag[u&7]*f32(e4(s)*g)) for u in codes]
assert decode(bytes.fromhex("1032547698badcfe"),0x38,1) == list(mag)+[-x for x in mag]
def verify(d):
    r,alg = check(d)
    def same(p,names,tail):
        return len({r[p+n+"_proj."+tail] for n in names})==1
    scales = []
    for i in range(52 if d==T else 5):
        p = (B+"." if d==T else "")+f"layers.{i}."
        att = ["q","k","v"]+(["gate"] if d==T else [])
        assert same(p+"self_attn.",att,"weight_scale_2")
        assert same(p+"mlp.",["gate","up"],"weight_scale_2")
        if d==T:
            assert same(p+"mlp.",["gate","up"],"input_scale")
            for n in ["gate","up","down"]:
                scales.append(read32(r[p+"mlp."+n+"_proj.input_scale"]))
    if d==T:
        assert len(scales)==156 and all(math.isfinite(x) and x>0 for x in scales)
        assert (min(scales),max(scales))==(0.014787946827709675,0.3467261791229248)
        assert scales[0]==0.0455729179084301 and scales[2]==0.1949404776096344
        assert all(f32(round(x*2688*4)/(2688*4))==x for x in scales)
        digest = hashlib.sha256(struct.pack("<156f",*scales)).hexdigest()
        assert digest=="d744cdc771d9a726fbd5b651a89eaa9054faa78f73ceebd9b1985e71e62ca5cb"
    decoded = hashlib.sha256()
    for p in sorted(alg):
        w = r[p+".weight"]
        if alg[p]["quant_algo"]=="MXFP8":
            power = r[p+".weight_scale_inv"][0]-127
            block = [f32(e4(u)*2**power) for u in w]
        else:
            g = read32(r[p+".weight_scale_2"])
            s = r[p+".weight_scale"][0]
            block = decode(w[:8],s,g)
        assert all(map(math.isfinite,block))
        decoded.update(struct.pack(f"<{len(block)}f",*block))
    assert decoded.hexdigest() == {
        T: "657bd7a8b761e941af5300f45dad24260d3e37b0ba452d272d56993b6ff0d74a",
        A: "ea3770fd286bec1dd8f53f8303c92b058737bdf9365181846a56d8f24d4990ed"
    }[d]
    print("OK",len(r),"tensors",len(alg),"blocks",len(scales),"input scales")
    return r
t,a = verify(T),verify(A)

def encode(x,a):
    assert len(x)==16 and a>0
    G = f32(1/a)
    m = max(map(abs,x))
    target = min(448,f32(G*f32(m*f32(1/6))))
    s = min(range(127),key=lambda i: (abs(e4(i)-target), i&1))
    inv = f32(G/e4(s)) if s else 0
    codes = []
    for v in x:
        z = min(6,abs(f32(v*inv)))
        i = min(range(8),key=lambda u:(abs(mag[u]-z),u&1))
        codes.append(i | (8 if v<0 else 0))
    return bytes(codes[j] | codes[j+1]<<4 for j in range(0,16,2)), s
x = [0,.25,.75,1.25,1.75,2.5,3.5,5,6,-.5,-1,-1.5,-2,-3,-4,-6]
for scale,raw,s in [(1.0,"0022446697badcfe",0x38),
                    (read32(t[B+".layers.0.mlp.gate_proj.input_scale"]),"0021436597badcfe",0x5b),
                    (read32(t[B+".layers.0.mlp.down_proj.input_scale"]),"1032547697badcfe",0x4a)]:
    assert encode(x,scale)==(bytes.fromhex(raw),s)
assert encode([0]*16,1)==(bytes(8),0)
assert t[B+".layers.0.self_attn.v_proj.weight"][:8].hex()=="024ad09b1df7e241"
assert a["fc.weight"][:8].hex()=="fc7fc14744fb3dd5"
print("OK static MLP and unit KV")

def embedding(token):
    k = B+".embed_tokens.weight"
    wm = doc(T/"model.safetensors.index.json")["weight_map"]
    def part(key,n):
        with (T/wm[key]).open("rb") as f:
            h, = struct.unpack("<Q",f.read(8))
            off = json.loads(f.read(h))[key]["data_offsets"][0]
            f.seek(8+h+off+n*token)
            return f.read(n)
    w,s = part(k,3328),part(k+"_scale",416)
    g = read32(t[k+"_scale_2"])
    row = [x for j,u in enumerate(s) for x in decode(w[8*j:8*j+8],u,g)]
    def bf(x):
        v, = struct.unpack("<I",struct.pack("<f",x))
        return (v+0x7fff+((v>>16)&1))>>16
    return hashlib.sha256(struct.pack("<6656H",*map(bf,row))).hexdigest()
assert embedding(200000)=="ad5a1c768d9f608e16c5c37b3ee060c0f16448693b609d362df04f212db13fb4"
assert embedding(201818)=="ad56d9031086233c6ab735c31e315a88030d5294f477baf292320d15ab45990e"
print("OK BOS and mask")
```

성공 시 샤드별 표 다음에 `OK 2778 tensors 718 blocks 156 input scales`, `OK 153 tensors 36 blocks 0 input scales`, `OK static MLP and unit KV`, `OK BOS and mask`가 나온다.

### 2.5 타깃의 텍스트 정방향

`T/C.text_config`, `H:88–142,145–195,217–258,271–346,350–394,415–444,465–506,1157–1166`, `F:836–871,884–991,1016–1047,1060–1122,1266–1274,1362–1370`이 기준이다. `h_i`는 0 기반 층 i의 **입력**이다. `W4A16`은 §2.1, `W4A4`는 §2.2의 선형 연산이다. 모든 선형층에 bias가 없고 추론 dropout은 0이다. 두 rank의 O/down 결과는 각 SUM을 마친 값이다.

```text
f = F32(x), v = mean_last(f²)
R(x,γ,ε) = B16((f · pow(v+ε,−0.5)) ⊙ F32(γ))
C(x,w,ε) = B16((f · rsqrt(v+ε)) ⊙ (1+F32(w)))
h_0 = R(B16(E[token_id]),1,1e−5)
for i = 0…51:
    u = C(h_i,input_layernorm.weight,1e−5)
    q = reshape(W4A16(self_attn.q_proj,u),[32,128])
    k = reshape(W4A16(self_attn.k_proj,u),[2,128])
    v = reshape(W4A16(self_attn.v_proj,u),[2,128])
    g_att = W4A16(self_attn.gate_proj,u)                           # 4096
    q = B16(R(q,1,1e−5) · 3.87)
    k = R(k,1,1e−5)
    q,k = Rot_i(q,p), Rot_i(k,p)
    K,V = cache_i(k,v,p)                                        # §3
    z_h = Σ_j softmax_j(dot(q_h,K[j,h//16])/√128 + mask_i(p,j)) · V[j,h//16]
    o = W4A16(self_attn.o_proj, concat_heads(z) ⊙ sigmoid(g_att))
    r = B16(h_i + C(o,post_attention_layernorm.weight,1e−8))
    t = C(r,pre_feedforward_layernorm.weight,1e−5)
    b,c = W4A4(mlp.gate_proj,t), W4A4(mlp.up_proj,t)
    m = W4A4(mlp.down_proj, SiLU(b) ⊙ c)                         # SiLU(b)=b·σ(b)
    h_(i+1) = B16(r + C(m,post_feedforward_layernorm.weight,1e−8))
y = R(h_52,B.norm.weight,1e−5)
raw = W4A16(lm_head,y)
scaled = raw · 0.19611613513818404
target_logits = 20 · tanh(scaled/20)
```

- 4개 층내 norm만 `γ=1+w`다. 입력 embedding과 head별 Q/K는 `γ=1`, 최종 norm은 `γ=w`다. HF의 `pow`와 `rsqrt`, BF16 반환 경계를 표시했다. 외부에서 이미 정규화한 `inputs_embeds`에는 embed norm을 중복 적용하지 않는다.
- GQA는 Q 32개, K/V 각 2개, head_dim=128이다. Q/K norm은 폭 128마다, Q의 `×3.87`은 그 뒤, RoPE 전에 적용한다. score는 별도로 `×128^-0.5`한다. score cap은 없다. eager softmax는 FP32 계산 후 Q dtype으로 돌아온다. attention gate는 4,096성분 각각에 sigmoid를 적용한다.
- gate/up의 입력을 한 번 NVFP4 인코딩할 수 있다. down은 **SwiGLU 곱이 끝난 19,968개**를 자기 a로 새로 인코딩한다. 두 post-norm은 각각 SUM 뒤, residual 더하기 전이다.
- 최종 헤드는 untied다. 타깃만 `1/√26`을 곱한 뒤 cap을 적용한다. 실수식에서 `raw=100`이면 약 15.0663433이다. `LP:98–124`의 일반 forward는 옵션을 함께 주면 cap 후 scale한다. F는 옵션을 비워 둔 뒤 직접 계산한다. `H:1163–1166`도 순서가 같고 명시적 `raw.float()`가 없다. 실제 로짓 대조에서 반환 dtype과 중간 반올림을 고정한다.

## 3. QAT 하이브리드 KV 캐시

### 3.1 층별 위치와 기록 시점

`R.global_nope_layer_indices`, `R.sliding_window_layer_indices`, `R.kv_cache`를 T/C의 두 길이 52 배열과 대조했다. **출하 설정은 `kv_cache_quant_algo=null`**이다. 자동 설정의 BF16 기준선과 명시적으로 켠 QAT 혼합 모드를 캐시 키·벤치마크·prefix 재사용에서 구별한다.

| 층 i | 수 | 위치 변환 | 허용 key j, 나머지 −∞ | QAT 모드의 저장 |
|---|---:|---|---|---|
| 3,7,11,15,19,23,27,31,35,39,43,47,51 | 13 | `full_attention`, θ=0, NoPE | `0 ≤ j ≤ p` | K는 qk_norm 직후, V는 v_proj 직후 각각 NVFP4 |
| `4a,4a+1,4a+2`, a=0…12 | 39 | `sliding_attention`, θ=500000 | `max(0,p−2047) ≤ j ≤ p` | K는 qk_norm과 RoPE 후, V는 v_proj 후 BF16 |

위치는 요청별 절대 토큰 위치 p다. 유효 마스크와 교차한다. SWA는 현재를 포함한 2,048개이므로 `p=2048`에서 0을 제외하고 1을 포함한다. `H:145–221,317–326,493–502`와 `F:17–23,905–910,938–984`의 HF 행 배치로 head마다 `j=0…63`, `φ=p·500000^(−2j/128)`다. cos·sin은 FP32 위상에서 구한다. `(x_j,x_{j+64}) → (x_j cosφ−x_{j+64} sinφ, x_{j+64} cosφ+x_j sinφ)`다. NeoX half-split을 재순열하지 않는다. 전역층은 항등이다. V, attention gate에는 회전이 없다.

### 3.2 Unit-global NVFP4

토큰·층·KV head·K/V가 각각 독립이다. **global scale은 양자화와 복원 양쪽 모두 1.0으로 고정**한다. 마지막 축 128을 16개씩 8블록으로 나눈다. Q는 캐시하지 않는다. 타깃 MLP의 a, 층별 K/V 아웃라이어 계수, 행별 `2688/amax`를 가져오지 않는다.

```text
z = K[p,h,16j:16j+16] 또는 V[p,h,16j:16j+16], j=0…7
s[j] = R8(min(448, max_t |z_t| / 6))
u[t] = 0 if s[j]==0 else E2M1_code(R4(clamp(z_t / s[j],−6,6)))
data[8j+r] = u[2r] | (u[2r+1] << 4)                          r=0…7
scale[j] = E4M3FN_byte(s[j])
ẑ_t = F4(u[t]) · F8(scale[j])
```

R은 format, axis, block, global, 적용 층과 삽입 지점을 고정한다. KV 세부 반올림·극소값 처리·물리 페이지 순서는 별도 필드로 주지 않는다. 위 식은 §2.2의 NVFP4 관례를 `a=1`로 특수화한 CPU 기준이다. scale을 E4M3FN으로 **반올림한 뒤** 값 코드를 구한다. 0 scale은 0 블록으로 처리한다. §2.4의 중점 벡터는 `s=1 (0x38)`, `0022446697badcfe`다. 같은 입력에 층 0 MLP gate의 a를 쓰면 `s=22 (0x5b)`, `0021436597badcfe`로 달라진다. 검증 기준에서는 이번 chunk의 유효한 새 K/V도 같은 저장·복원 경계를 거쳐 QK와 PV에 사용한다. 패킹 전에 BF16으로 먼저 attention을 계산하는 prefill 경로는 별도로 대조한다.

**한쪽 K 또는 V**는 `128/2 + 128/16 = 64+8 = 72 B/head/token`이다. BF16의 `128×2=256 B` 대비 `256/72=32/9≈3.56×`다. K와 V를 함께 세면 144 B 대 512 B다. 이는 global 부분의 비율이다. 예시로 `V/third_party/fmha_sm100/nvfp4_kv.py:12–53`의 128토큰 페이지는 head마다 K slot과 V slot을 배치하고 각 slot에 8,192 B 데이터 뒤 1,024 B scale을 둔다. 논리 72 B를 근거로 이 레이아웃에서 매 토큰 뒤 8 B가 있다고 가정하면 안 된다. 이 예는 sm_120a 커널의 지원 여부를 판정하지 않는다.

### 3.3 길이별 정확한 용량

TP=2, 요청 1개, GPU당 타깃 KV head 1개다. `n`은 이미 계산한 위치 수이며 `w=min(n,2048)`이다. SWA는 2,048칸 ring, 드래프트는 별도 2,048칸 ring으로 잡는다. 페이지 반올림, 정렬, allocator와 검증용 staging은 §6에서 따로 센다.

```text
타깃 global NVFP4/rank = 13 × 1 × 2 × 72 × n   = 1,872 n B
타깃 global BF16/rank  = 13 × 1 × 2 × 256 × n  = 6,656 n B
타깃 SWA BF16/rank     = 39 × 1 × 2 × 256 × w  = 19,968 w B
드래프트 BF16/rank     =  5 × 4 × 2 × 256 × w  = 10,240 w B
```

| n | global NVFP4 B/GPU | global MiB | SWA MiB | 혼합 B/GPU | 혼합 MiB/GPU | 혼합 MiB/두 장 | 전층 BF16 MiB/GPU | 혼합 + A MiB/GPU |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 131,072 | 245,366,784 | 234 | 39 | 286,261,248 | 273 | 546 | 871 | 293 |
| 262,144 | 490,733,568 | 468 | 39 | 531,628,032 | 507 | 1,014 | 1,703 | 527 |
| 524,288 | 981,467,136 | 936 | 39 | 1,022,361,600 | 975 | 1,950 | 3,367 | 995 |
| **1,048,576** | **1,962,934,272** | **1,872** | **39** | **2,003,828,736** | **1,911** | **3,822** | **6,695** | **1,931** |

1M에서 타깃 혼합은 총 4,007,657,472 B다. 전층 BF16 대비 GPU당 4,784 MiB 절약한다. 드래프트를 더하면 두 장에서 3,862 MiB다. **선택적 SWA FP8**은 별도 실험이다. 고정 단위 scale로 값만 1 B라면 SWA 19.5 MiB, 타깃 혼합은 차례로 253.5, 487.5, 955.5, 1,891.5 MiB/GPU다. 동적 계수는 실제 shape와 dtype만큼 더한다. R이 지정한 39층은 BF16이고 드래프트도 BF16이다. 1,048,576은 prompt와 생성 입력을 합한 위치 상한이다. 캐시가 가득 찬 뒤 다음 블록을 추가할 수 있다는 뜻은 없다.

## 4. DFlash2DraftModel 블록 16 정방향과 롤백

### 4.1 디스패치와 피처를 잡는 지점

`M/models/registry.py:584,700,711–714`는 T를 F의 `MuseGlimmerForCausalLM`, A를 D2의 `DFlash2Qwen3ForCausalLM`에 연결한다. `S/dflash2/config.py:6–11`과 `S/dflash2/speculator.py:196–279`가 후보 처리 경로다. A는 `qwen3`이므로 `V/config/speculative.py:1355–1365`의 `muse_glimmer_assistant` 분기나 Transformers의 `MuseGlimmerAssistantModel`을 이 153개 키의 구현으로 사용하지 않는다. `D:1006–1047`은 A의 원본 키에 런타임 `model.`을 붙인다.

설치본에서 메서드를 지정할 때는 `method="dflash"`를 쓴다. `S/dflash/config.py:14–23`에서 상속한 이름이다. `V/transformers_utils/configs/eagle.py:65–76`은 `DFlash2DraftModel` 이름을 유지한다. `S/speculator_config.py:476–495,502–537`은 `D2:551`이 선언한 `DFlash2SpeculatorConfig`를 선택하므로 디렉터리명에 `dflash`가 없어도 이 경로를 식별할 수 있다.

| 항목 | 이 쌍의 값 |
|---|---|
| 깊이와 축 | 타깃 52, A 5층, H=6656, I=19968, D=128, 32 Q / 8 KV, SiLU, bias 없음 |
| 위치와 norm | `max_position_embeddings=1048576`, `rope_type=default`, θ=500000, ε=1e−5 |
| A 마스크 | `use_sliding_window=true`, `max_window_layers=5`, 전 층 `sliding_attention`, 폭 2048, `is_causal=false` |
| 블록 | `block_size=16`, `mask_token_id=201818`, `sample_from_anchor=false` 기본값, `num_speculative_tokens=15` |
| conv와 후보 | `conv_kernel_size=2`, `conv_group_size=16`, `selector_rank=256`, `selector_top_k=16` |
| 토큰 | vocab 202048, BOS 200000, EOS [200001,200008], PAD 200018 |

**캡처는 지정한 0 기반 층의 두 번째 잔차를 더한 직후**다. `S/eagle/eagle3_utils.py:49–60`은 `dflash_config.target_layer_ids` 각각에 1을 더한다. `F:1105–1120`은 embedding 경계 0과 layer 실행 후 `layer_idx+1`로 검사한다. `M/models/interfaces.py:1729–1745`는 이때 `residual=None`이므로 이미 합산된 hidden을 clone한다. `F:1035–1047`에서 잔차를 다시 더할 필요가 없다.

| A/C ID | 1 | 13 | 25 | 37 | 49 |
|---|---:|---:|---:|---:|---:|
| 캡처 경계 / §2.5의 h | 2 | 14 | 26 | 38 | 50 |
| fc 입력 열 시작 | 0 | 6656 | 13312 | 19968 | 26624 |

다음 층의 **input_layernorm 전** 스트림과 같다. 마지막 타깃 norm은 거치지 않는다. [Inkling §5](inkling2-math-spec.md)의 방문 전 partial·최종 norm 조합, [Qwen4 §4](qwen4-math-spec.md)의 HC read와는 피처 생성 방식이 다르다.

### 4.2 타깃 문맥과 마스크 쿼리

`D:120–136,487–552,554–581,685–728,746–851,982–1004`, `S/dflash/speculator.py:448–492,631–640,867–985`를 따른다. `RN_w`는 draft 전용 일반 RMSNorm이다. `V/ir/ops/layernorm.py:10–21,44–62`의 BF16 weight 참조를 쓰면 다음과 같다.

```text
f = F32(x)
RN_w(x) = B16(B16(f · rsqrt(mean_last(f²)+1e−5)) ⊙ w)
AddRN(y,r,w):
    s = F32(y) + F32(r)
    return RN_w(s), B16(s)
```

1. **확정 context** 위치 t에서 `A_t=concat(h₂,h₁₄,h₂₆,h₃₈,h₅₀)`의 폭은 33,280이다. `fc.weight` 논리 shape가 `[6656,33280]`이다. `C_t=RN_hidden_norm(W4A16(fc,A_t))`를 한 번 만든다. 모든 draft 층 ℓ이 **같은** C_t를 사용한다.
2. 층별 `[_,K⁰,V⁰]=W4A16(qkv_ℓ,C_t)`에서 `Kctx_ℓ(t)=Rot(RN(K⁰,k_norm_ℓ.weight),t)`, `Vctx_ℓ(t)=V⁰`를 저장한다. K norm은 head마다 128개에 적용한다. 논리 shape는 rank당 `[tokens,5,2,4,128]` BF16이다. packed weight를 평범한 BF16 행으로 잘라 곱할 수 없다. D의 양자 분기는 각 QKV projection을 실행하고 Q를 버린다. K/V만 동등하게 계산하는 구현도 가능하다. 이 경로에 query conv, decoder의 input norm, MLP를 끼우지 않는다.
3. **쿼리** 계산을 끝낸 타깃 길이가 b이면 입력 위치 `[0,b)`에만 확정 KV가 있다. 직전 타깃에서 뽑은 미계산 anchor a가 위치 b다. `id=[a]+[201818]×15`, `pos=b+[0…15]`, `seq_len=min(b+16,1048576)`이다. `S/dflash/config.py:72–111`의 `num_query_tokens=num_speculative_tokens+1`이다. 16개 행 중 **slot 1…15가 자기 위치를 예측**한다. 중간 prefill에서 a는 다음 prompt ID다. 생성 경계에 걸리면 유효 제안 수를 줄이거나 단일 타깃으로 마무리한다. 위치를 clamp한 범위 밖 행은 캐시에 기록하거나 발행하지 않는다.
4. **공유 입력** `X_s=B16(E[id_s])×1`이다. `S/dflash/utils.py:48–73`, `S/eagle/utils.py:20–29,88–118`은 타깃의 `embed_tokens`와 `lm_head`를 A에 연결한다. 입력 쪽은 원시 lookup 객체를 공유한다. `F:1060–1068,1085–1086`의 별도 `embed_norm`은 타깃이 호출한다. `D:545–552,882,924–938`과 `D2:531–546`의 draft lookup은 A에 없는 `input_embedding_scale`의 기본값 1.0을 곱한다. `H:415–423`도 DFlash에서 norm 없이 embed해야 한다고 명시한다. **마스크도 실제 공유 테이블의 201818행**이다.
5. A/C의 `use_cache=false`와 별개로 speculator가 유효 context K/V를 관리한다. 매 블록에서 16개의 임시 query K/V를 따로 계산하고 다음 commit 때 §4.5의 타깃 피처로 교체한다. A의 캐시는 R의 NVFP4 대상에서 제외한다. `A/README.md:69`, `S/dflash/utils.py:23–42`.

### 4.3 그룹 conv와 다섯 층

근거는 `D2:26–79,145–168,171–227,253–293`, `D:88–106,163–189,223–281,303–329,345–397,832–851`이다. 두 conv 모듈은 독립된 BF16 base와 BF16 projection을 쓴다. 채널 c의 그룹은 `c//16`이며 총 416개다. 각 요청을 연속 16행으로 놓고 `p=row%16`으로 tap 경계를 자른다. slot 0의 이전 tap은 0이다.

```text
Δ(Z) = reshape(Linear(Z,kernel_projection.weight),[rows,2,2,416])
Conv(side,Y,Δ)[row,c] = B16(
    Σ_{t=0…min(1,p)} (F32(base_kernel[side,t,c]) + F32(Δ[row,side,t,c//16]))
                      · F32(Y[row−t,c]))
prepare(Z) = (Conv(0,Z,Δ(Z)), Δ(Z)[:,1])        # Δ는 한 번만 계산
finish(Y,A) = Conv(1,Y,Δ)                       # Δ[:,1]에 저장한 A 사용
```

이전 행에서 가져오는 값은 `Y`다. 필터 변화량은 두 tap 모두 **현재 행**의 prepare 입력에서 구한다. finish의 입력을 다시 projection하지 않는다. 위 합은 D2의 Triton FP32 경로다. CPU fallback은 BF16 연산 경계가 다를 수 있다.

```text
h = X
r = None
for ℓ = 0…4:
    if r is None: z,r = RN_input_layernorm(h), h
    else:         z,r = AddRN(h,r,input_layernorm.weight)
    u,ca = attention_conv.prepare(z)
    q,k,v = split(W4A16(self_attn.qkv_proj,u),[4096,1024,1024])
    q = Rot(RN_q_norm(reshape(q,[32,128])),pos)
    k = Rot(RN_k_norm(reshape(k,[8,128])),pos)
    v = reshape(v,[8,128])
    K,V = concat_time((Kctx_ℓ,Vctx_ℓ),(k,v))
    o = GQA(q,K,V,mask_draft)
    y = SUM_TP(W4A16(self_attn.o_proj,flatten_local_heads(o)))
    h = attention_conv.finish(y,ca)
    z,r = AddRN(h,r,post_attention_layernorm.weight)
    u,cm = mlp_conv.prepare(z)
    gate,up = split(W4A16(mlp.gate_up_proj,u),[19968,19968])
    y = SUM_TP(W4A16(mlp.down_proj,local_slice(SiLU(gate) ⊙ up)))
    h = mlp_conv.finish(y,cm)
Ydraft,_ = AddRN(h,r,norm.weight)
```

- 위 의사코드의 split은 전역 폭이다. rank별로는 Q/K/V가 `2048/512/512`, gate/up이 `9984/9984`다. SUM은 로컬 입력 열을 사용한 두 부분곱의 합이다. projection 7개와 fc는 W4A16(A)다. conv와 selector는 BF16이다.
- `Rot`은 5층 모두 §3.1의 θ=500000인 NeoX 회전이다. `q_norm,k_norm`은 학습한 `w[128]`을 head별로 반복한다. `+1`, Q 배율 3.87, V 배율, sink, sigmoid 출력 gate가 없다. `GQA`는 Q head h에 KV head `h//4`를 연결하여 `softmax_j(dot(q_h,K[j,h//4])/√128 + mask)`로 V를 가중합한다.
- **마스크** 명시적 `is_causal=false`가 SWA의 기본 판정보다 우선한다. `FA:704–715,1222–1227,1462–1472,1557–1559`에서 `(2047,0) → (2047,2047)`이다. slot s의 유효 key는 같은 요청의 `0≤j<min(b+16,max_len)` 중 `|j−(b+s)|≤2047`인 위치다. `j<b`는 확정 context, 나머지는 그 층의 임시 쿼리다. **16×16 내부 전체가 양방향**이다. 왼쪽 끝은 행마다 달라진다. 예컨대 b=4096에서 slot 0은 2049…4111, slot 15는 2064…4111을 본다. 2,048칸짜리 한 ring에 새 16행을 먼저 쓰면 앞쪽 쿼리의 과거를 잃는다.

### 4.4 전역 top-16, selector와 15단계 순차 선택

`D2:313–354,440–512,531–572`, `LP:49–53,205–218,270–332`, `S/dflash2/speculator.py:20–114,130–194,208–279`가 기준이다. 공유 대상은 **가중치**다. A에는 `dflash_config.output_multiplier`, `final_logit_softcapping`, `selector_softcap_mode`가 없다.

| 경로 | 배율과 cap |
|---|---|
| T의 verify·일반 생성 | `20·tanh((raw·0.19611613513818404)/20)` |
| A의 unary | `output_multiplier=1.0`, `soft_cap=None`, 즉 raw |
| A의 correction 후 | `unary + edge`, 추가 배율·cap 없음 |

D2가 호출하는 `get_top_k_tokens(return_log_probs=False)`는 raw top-k를 고른 뒤 FP32 값에 옵션이 있으면 scale → cap을 **edge를 더하기 전**에 적용한다. 이 A에서는 둘 다 항등이다. Inkling 전용 correction 후 cap 30을 가져오지 않는다. 시간 인덱스 `s=0…14`는 query slot `s+1`이다.

```text
H_s = Ydraft[16·req+1+s]
id[s,:], u[s,:] = global_top16(W4A16(shared_lm_head,H_s))
z_s = B16(Linear(H_s,candidate_selector.hidden_projection.weight))      # 256
P = candidate_selector.predecessor_codebook
S = candidate_selector.successor_codebook
pred(s,i) = clamp(a,0,202047) if s==0 else id[s−1,i]
w[s,i] = B16(F32(P[pred(s,i)]) ⊙ F32(z_s))
edge[s,i,j] = dot_fp32(w[s,i], S[id[s,j]])
score[s,i,j] = F32(u[s,j]) + edge[s,i,j]                              # [15,16,16]
prev = 0
for s = 0…14:
    l_s = score[s,prev,:]
    j = argmax(l_s) or sample_column(softmax(l_s/T_draft))
    d_s = id[s,j]
    prev = j
```

1. 유효한 전역 ID `[0,202048)`를 사용한다. 각 rank의 top-16에서 local ID를 전역으로 바꾼 뒤 두 집합의 32개에서 다시 top-16을 뽑는다. LP는 FlashInfer `sorted=True, deterministic=True` 또는 `torch.topk`를 쓴다. 동점 비교 시 backend도 고정한다. 생성 설정 `top_k=64`는 타깃 샘플러에만 해당한다.
2. 첫 단계의 predecessor 16행은 같은 anchor다. 그 뒤에는 **선택한 열 번호**를 다음 predecessor 행으로 쓴다. `1/√256`, 선행 log-softmax, 재귀적 hidden 재계산은 없다. 후보와 edge 표는 병렬 계산할 수 있지만 경로 선택은 순차다.
3. 설치본 `V/config/speculative.py:606–613,694–709` 기본값은 `draft_sample_method=greedy`, `rejection_sample_method=standard`다. greedy 제안의 `q_s`는 `d_s`의 one-hot이다. 타깃의 샘플링 여부와 독립이다.
4. probabilistic에서는 방문한 **해당 행의 16개**만 `q_s(id[s,j])=softmax(l_s/T_draft)[j]`이며 다른 ID의 질량은 0이다. 기본 온도는 타깃 온도, 0은 argmax다. `S/dflash2/speculator.py:42–79`의 Gumbel argmax는 `spec_step_seed(seed,s)`와 예측 위치 직전 `b+s`, 전역 후보 ID를 쓴다. 캐시는 온도 적용 전 FP32 점수다. dense 버전은 −∞로 초기화하고 이전 후보 ID를 −∞로 지운 뒤 덮는다. 기각 시 이 실제 조건부 분포를 복원한다. 16개 전체에 uniform을 주거나 unary만 쓰면 분포가 바뀐다.

### 4.5 타깃 causal verify와 commit

`S/rejection_sampler.py:268–316`, `S/rejection_sampler_utils.py:605–651,710–779,946–1025`, `V/v1/worker/gpu/input_batch.py:545–583,619–654`, `S/dflash/speculator.py:448–492,867–985`에서 도출한 standard 경로다. b는 확정 **계산 길이**다. 발행을 끝낸 anchor는 아직 위치 b의 타깃 KV를 갖지 않는다.

- 타깃이 `[a,d₀,…,d₁₄]`를 `[b,b+16)`에서 한 번에 **causal**로 계산한다. §3의 층별 범위는 각 행의 위치에 적용한다. 행 s의 출력은 위치 `b+s+1`의 `d_s`를 검증하며 행 15의 출력은 bonus용이다. `p_s`는 해당 prefix만으로 타깃 배율·cap, logits processor, 온도, top-k/p 등을 적용한 정규화 분포다.
- 타깃 greedy라면 argmax가 같은 동안 채택하고 첫 불일치에서 그 행의 타깃 argmax를 낸다. 타깃 샘플링이면 제안에 대해 `min(1,p_s(d_s)/q_s(d_s))` 확률로 채택한다. 코드의 검사는 독립 균등 난수 U에 대해 `log p_s(d_s) > log U + log q_s(d_s)`다. 첫 기각에서는 `max(p_s−q_s,0)`를 전 어휘에서 정규화해 한 개 뽑는다. one-hot 제안이면 기각 ID를 제외하고 p를 재정규화한다. 전부 채택하면 `p₁₅`에서 한 개를 뽑는다.
- 연속 수락 수 k에 대해 `num_rejected=15−k`, `num_sampled=1+k`, `computed_delta=16−(15−k)`다. 따라서 **`c = b + 1 + k`**다. 새로 발행한 것은 수락한 k개와 replacement 또는 bonus 1개다. 이번에 **계산을 확정한 입력**은 a와 수락한 k개다. 발행 마지막 ID는 위치 c에서 다음 anchor가 된다.

| k | 새 확정 입력 | 폐기할 검증 위치 | 다음 anchor 위치 |
|---:|---|---|---:|
| 0 | a | `[b+1,b+16)` | b+1 |
| 3 | a,d₀,d₁,d₂ | `[b+4,b+16)` | b+4 |
| 15 | a,d₀…d₁₄ | 공집합 | b+16 |

| 상태 | c 확정 후 처리 |
|---|---|
| 타깃 global 13층 | `[b,c)`의 payload와 scale을 함께 공개한다. `[c,b+16)`를 길이·페이지·prefix 색인에서 제거한다. 공유 페이지의 기존 prefix는 보존한다. |
| 타깃 SWA 39층 | 검증 중 옛 2,047행과 새 16행을 동시에 참조할 수 있게 staging한다. c 확정 뒤 `[max(0,c−2048),c)`만 ring에 남긴다. in-place면 overwrite 전 복사 또는 copy-on-write가 필요하다. |
| aux와 A의 5층 context KV | 새 타깃 aux 중 `[b,c)`만 §4.2로 재투영한다. **수락 위치도 임시 query KV를 재사용할 수 없다.** 새 context KV로 교체하고 남은 query KV는 모두 폐기한다. 이전 유효 context는 SWA 범위까지 유지한다. |
| 슬롯·요청 상태 | `valid_ctx_end=ctx_end−num_rejected`다. 거절 suffix는 position 0, `PAD_SLOT_ID`, 이미 퇴거한 block 0에도 쓰지 않는다. conv tap, selector prev, 후보·점수, 임시 residual을 블록 간에 넘기지 않는다. 두 rank가 동일 c, anchor, 유효 슬롯을 게시한다. |

예컨대 `b=4095, k=3`이면 새 확정 위치는 4095…4098, 다음 anchor는 4099, 2,048칸 ring은 2051…4098이다. 중간 chunked prefill은 `num_sampled=num_rejected=0`이고 전체 입력 길이만큼 전진한다. EOS·출력 한도에 닿으면 그 지점까지 발행하고 이후의 speculative 상태는 재사용하지 않는다. 제안을 n개로 줄인 경우 commit 식의 `15→n,16→n+1`로 치환한다. 양방향 query 길이를 바꾸면 후보 점수도 달라질 수 있으므로 고정 16행에서 앞 n개만 검증한 경우와 구별한다. prefix hit에서 대응하는 draft context가 없다면 필요한 피처를 재계산하거나 해당 요청의 제안을 끈다.

### 4.6 CPU selector와 경계 시험

§2.4와 같은 환경에서 독립 실행한다. 실제 A1의 BF16 두 codebook과 hidden projection을 쓴다. 경로를 고립시키기 위해 `H_s=e_s`(단위벡터), `a=200000`, `id[s,j]=(j+s)%16`, `u[s,j]=−j/2048`을 넣는다. dot은 정확도 높은 합을 FP32로 반올림한 CPU 참조다. 이 사례의 열 번호와 ID가 달라서 둘을 뒤바꾼 구현을 찾을 수 있다. 뒤의 80개 검사는 수락 길이별 논리 ring 경계를 검사한다.

```python
import os, json, struct, math
os.environ["CUDA_VISIBLE_DEVICES"] = ""
path = "/hdd/model/Muse-Glimmer-1.5-30B-NVFP4-assistant/model.safetensors"
def f(x):
    return struct.unpack("<f",struct.pack("<f",x))[0]
def b(x):
    v, = struct.unpack("<I",struct.pack("<f",x))
    return struct.unpack("<f",struct.pack("<I",(v+0x7fff+((v>>16)&1))&0xffff0000))[0]
with open(path,"rb") as fp:
    h, = struct.unpack("<Q",fp.read(8))
    hdr = json.loads(fp.read(h))
    def row(key,i,count=256):
        x = hdr["candidate_selector."+key]
        assert x["dtype"]=="BF16"
        fp.seek(8+h+x["data_offsets"][0]+2*x["shape"][1]*i)
        return [struct.unpack("<f",b"\0\0"+u)[0] for (u,) in struct.iter_unpack("2s",fp.read(2*count))]
    P = {i:row("predecessor_codebook",i) for i in [200000,*range(16)]}
    S = [row("successor_codebook",i) for i in range(16)]
    H = [row("hidden_projection.weight",i,15) for i in range(256)]
prev,cols,out = 0,[],[]
for s in range(15):
    pred = 200000 if s==0 else (prev+s-1)%16
    z = [b(P[pred][r]*H[r][s]) for r in range(256)]
    def val(j):
        v = S[(j+s)%16]
        edge = f(math.fsum(x*y for x,y in zip(z,v)))
        return f(edge-j/2048)
    prev = max(range(16),key=val)
    cols.append(prev)
    out.append((prev+s)%16)
assert cols==[0,6,1,0,0,9,6,2,3,4,4,2,2,12,14]
assert out==[0,7,3,3,4,14,12,9,11,13,14,13,14,9,12]
for base in [1,2047,2048,4095,1048560]:
    old = list(range(max(0,base-2048),base))
    tmp = list(range(base,base+16))
    for k in range(16):
        c = base+1+k
        keep = tmp[:16-(15-k)]
        assert (old+keep)[-2048:]==list(range(max(0,c-2048),c))
        assert len(keep)==1+k and keep[-1]==c-1
print("OK selector",out,"and 80 commit boundaries")
```

## 5. 토크나이저·채팅·생성 설정의 1.0 대비 차이

### 5.1 파일 바이트와 토큰

O와 T의 4개 파일에 `cmp`, SHA-256과 줄 단위 diff를 적용했다. 첫 차이 위치는 1부터 센다. 표 다음 해시는 각 행의 O, T 순서다.

| 파일 | O B → T B | 첫 차이 byte / 줄 | 결론 |
|---|---:|---|---|
| `tokenizer.json` | 28,129,897 → 28,129,897 | 없음 | 전체 동일 |
| `tokenizer_config.json` | 79,936 → 79,967 | 78,676 / 2055 | 길이와 ATEM 값 파서 |
| `chat_template.jinja` | 9,992 → 17,034 | 2 / 1 | 211 → 290줄, §5.2 |
| `generation_config.json` | 148 → 178 | 106 / 8 | 샘플링 기본 변경, 마지막 LF 추가 |

```text
O=T  c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d
O    781e6c74f571642c71202167b67d9255b28cc439bdda1582ff31346182f5a9c5
T    69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f
O    cfc67e5f349f37690dfd31ed1f18bc4442a9dd32fe39a648f993cb4eb3cae678
T    ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3
O    b0e427c998641420eb4091cc85d4e15643fb57f89222834a14ec76430625b6fb
T    2d4f50d0d337945659503d0f6398e624cb38b7d43f9efb61272dac9851c6cff9
```

- **신규 토큰 0개**다. [1.0 §5.1](muse-glimmer-math-spec.md#51-tokenizersbackend와-중단-규칙)의 Split 정규식, ByteLevel, `ignore_merges=true`, 439,802 merges, 기본 200,000개와 추가 특수 ID 2,048개, BOS 자동 후처리가 유지된다. `tok.vocab_size=200000`, `len(tok)=202048`이다. mask 201818은 기존 `<|reserved_special_token_1818|>`이다. `commentary`도 일반 BPE 수신자 문자열이다.
- 구조 ID는 `BOS=200000, EOS=200001, EOM=200007, EOT=200008, PAD=200018, start=200022, message=200023`이다. 미디어는 `image_start/end=200080/200081, vid_start/end=200082/200083, vid_frame_separator=200087, image=200090, video=200091, patch=200092`다. 이미지 입력의 placeholder ID는 **200092**다. T의 나머지 특수 ID는 `200000+n`에 `<|reserved_special_token_n|>`다.
- `tokenizer_config.json:2055,2076–2087`은 `model_max_length=131072→1048576`과 `response_template.fields.tool_calls.content_args.value_parser.args.strip=false` 추가만 달라졌다. `allow_non_json=true`는 유지된다. `P/transformers/utils/chat_parsing/content_parsers.py:27–28,86–91`에 따라 유효 JSON은 그대로 파싱하고 실패하면 원문 공백을 남긴다. `" X "`에 해당하는 따옴표 없는 ATEM 본문은 O에서 `X`, T에서 양쪽 공백까지 나온다.
- `generation_config.json`은 `max_length=131072` 필드를 제거하고 `do_sample=false→true`, `temperature=1.0, top_p=0.95, top_k=64`를 추가했다. 새 `max_length` 필드는 없다. BOS, PAD와 생성 종료 ID **[200001,200008]**는 같다. T/C의 단일 `eos_token_id=200001`만 쓰면 EOT 종료를 놓친다. EOM에서는 같은 turn을 계속 읽는다. 생성한 ID에만 종료 조건을 적용한다.

### 5.2 템플릿 전체 변경점과 출력 순서

아래 줄은 T의 `chat_template.jinja` 기준이다. 정확한 고정 문구·JSON 공백·LF는 해당 원문과 §5.3의 바이트 해시를 따른다. 렌더링 후 토큰화에는 `add_special_tokens=false`를 쓴다. `Hi` 자체는 `[25181]`, 자동 BOS를 켜면 `[200000,25181]`이다.

**옵션과 시스템 블록 (1–10, 157–215)**

1. O의 `reasoning_strength`는 기본 `high` 문자열을 출력했다. T의 인자는 **`reasoning_effort`**다. `low→8, medium→32, high→256, xhigh→512`이며 누락·빈 문자열·false 등 falsy는 `xhigh`다. 대소문자를 구분하며 `HIGH` 등 지원하지 않는 truthy 값은 템플릿 오류다. 옛 kwarg만 주면 무시된다. 프롬프트 라벨은 여전히 `Reasoning strength: 512.` 형식이다. 숫자는 렌더링 값이며 스케줄러 토큰 한도가 아니다.
2. O는 어디든 system이 있으면 기본 system을 생략했고 각 system에 메타데이터를 붙였다. T는 **항상** BOS 뒤에 `<|start|>system<|message|>`을 한 번 만들고 parts를 `\n\n`로 이어 EOT로 닫는다. 첫 메시지만 system 또는 developer일 때 instructions로 흡수한다. 그 안의 `Reasoning effort/Reasoning Effort/reasoning effort/REASONING EFFORT` 네 형태를 대응하는 strength로 치환한다. 소문자화한 결과에 `reasoning strength:`가 있으면 자동 강도 줄을 생략한다. O는 콜론 없이도 생략했다.
3. parts 순서는 `You are an open source large language model trained by Meta Superintelligence Labs`(끝 마침표 없음), `Knowledge cutoff: 2026-02-28.`, `Current date: YYYY-MM-DD.`, instructions, 도구 정의, 응답 스키마, 강도, 수신자 안내다. O의 `You are a helpful AI assistant.`와 `knowledge_cutoff=2026-01-04`를 교체했다. `cutoff_date` 기본값은 `2026-02-28`, `current_date` 미지정 시 `strftime_now('%Y-%m-%d')`가 있으면 사용한다. 명시한 current_date가 falsy면 줄을 뺀다. 선택 요소가 비었으면 해당 문단을 생략한다.
4. `response_format.type=json_schema`이고 `response_format.json_schema.schema`가 mapping이면 최종 응답에 대한 지시와 `esc(schema|tojson)`을 추가한다. 초기값 `tools=none`, `add_generation_prompt=false`다. `true`일 때 마지막에 예전과 같은 `<|start|>assistant`만 붙인다.
5. 수신자 목록 앞에 용도별 설명을 넣는다. 순서는 `"self", "commentary", [도구들], "user"`다. `self`는 내부 추론, `commentary`는 작업을 계속하는 중의 사용자 공개 메시지, `user`는 turn을 닫는 응답이다. 도구가 있으면 안내와 namespace별 `name.*`, 일반 함수 전체에 대해 첫 함수 하나를 이용한 `[func_name] (e.g., f.x)`를 넣는다. 도구 수신자는 대소문자를 구분해 중복을 없애고 코드포인트순 정렬한다. O의 점 앞 접두사 추출·등장순 wildcard 방식이 바뀌었다.

**내용과 도구 (12–156)**

- `esc`는 문자열화 후 `<| → < |`, `<image> → < image>`, `<video> → < video>` 순서로 치환한다. `esc_header`는 CR·LF 각각을 공백으로, `esc_attr`는 그 뒤 `& " ' < >`를 순서대로 `&amp; &quot; &#39; &lt; &gt;`로 바꾼다. 본문 전체를 XML escape하지 않는다. 구조용 태그는 별도 생성한다.
- 문자열과 텍스트 part에 esc를 적용한다. `image/input_image/image_url`은 `<|patch|>`, `video/input_video/video_url`은 `<|video|>`, `text/input_text/output_text`는 `part.get('text','')`다. 기존 단일 type 3개에서 각각 별칭 2개가 늘었다. 미지원 part와 null은 내용을 내지 않는다.
- ATEM은 한 호출마다 `<atem:function_calls>` 안에 `<atem:invoke name="…">` 한 개와 인자별 `<atem:parameter name="…">값</atem:parameter>`를 LF로 배치한다. 함수명·인자명은 esc_attr, recipient는 esc_header다. `arguments`는 mapping이어야 하며 오류 문구에 사전 역직렬화 안내가 추가됐다. 삽입순으로 boolean은 `true/false`, None은 `null`, mapping과 문자열 이외 iterable은 `esc(tojson)`, 나머지는 `esc(value)`다.
- O의 `tool_namespace_descriptions`와 함수명 분리 대신 일반 함수(직접 또는 `.function` 래퍼)와 `type=namespace`를 받는다. `// Tool metadata`에 일반 함수용 빈 이름·빈 설명 항목은 최초 한 번, namespace는 명시한 이름·설명을 넣는다. `// Function schemas`에는 순서대로 일반 이름 또는 `namespace.member`를 쓴다. 설명 기본은 빈 문자열, 빈 parameters는 `{"type": "object", "properties": {}, "additionalProperties": false}`다. 비어 있지 않은 mapping은 누락한 경우에만 `additionalProperties=false`를 끝에 붙인다. 고정 예시는 한 호출에서 두 메시지로 늘었고 병렬 호출도 메시지 하나당 호출 하나라는 안내를 추가했다.
- `defer_loading`이 참인 일반 함수는 스키마 대신 설명과 `[deferred: use tool_search to load full schema]`, `defer_loading:true`를 쓴다. `deferred_render_mode=tool_name_and_description`이 기본이다. `tool_name_only`면 설명 원문을 생략한다. deferred namespace는 메타데이터에 `has_deferred_functions:true` 및 검색 안내를 넣고 기본 모드에서 deferred 멤버 줄은 숨긴다. 이름 전용 모드는 멤버 줄도 노출한다. 멤버 flag 중 **명시적 false와 그 외(누락 포함)가 섞인 경우에만** 명시적 false 멤버가 eager로 남는다. namespace가 일반 모드면 멤버 자체의 flag를 따른다.

**나머지 메시지 (213–290)**

- 이후 system과 developer는 자기 role의 헤더·본문·EOT로만 쓴다. user는 `render_timestamp`와 `timestamp`가 모두 truthy일 때 `[값] `을 앞에 붙인다. 문자열은 esc_header, strftime 객체는 `%a %Y-%m-%d %H:%M %Z`를 trim한다. user는 EOT로 닫는다.
- tool은 `name` 우선, 없으면 `tool_call_id`로 전체 호출을 검색해 일치한 함수명을 얻는다. 매치가 없어도 비어 있지 않은 ID가 있으면 ID 자체가 fallback이다. 둘 다 비면 새 템플릿은 예외를 낸다. `<|start|>tool NAME<|message|><tool_output name="NAME">\n본문\n</tool_output><|eot|>`에서 두 NAME은 각각 esc_header, esc_attr다.
- assistant에 `{% generation %}…{% endgeneration %}` 구간이 추가됐다. `reasoning_content or reasoning`을 esc해 `to=self`와 EOM으로 먼저 낸다. 호출이 있으면 예전에 버리던 비어 있지 않은 본문을 `to=commentary` + EOM으로 출력한 뒤 호출마다 `to=함수명` 메시지를 낸다. 중간 호출은 EOM이다. 마지막 호출은 다음 메시지도 assistant이면 EOM, 나머지는 EOT다.
- 호출이 없고 reasoning만 있으면 빈 user 메시지를 만들지 않는다. 그 외에는 `recipient or 'user'`다. `user`는 강제 EOT, `self/commentary`는 강제 EOM이다. 그 밖의 recipient만 명시적 `end_turn`을 따르고 기본 EOM이다. O의 공통 `end_turn` 처리와 다르다.
- 스트리밍은 구조 ID를 보존해 헤더가 완성된 후 분기한다. `V/parser/muse.py:45–81`은 user와 commentary를 content, self를 reasoning으로 분리한다. 반면 T의 `response_template`에는 commentary 필드가 없고 설치본 `V/tool_parsers/muse_glimmer_tool_parser.py:9–13`은 `_content_recipients=(None,"user")`, `_preserve_string_parameters=False`인 호환 클래스다. 사용자에게 중간 메시지를 별도 전달하려면 이 채널을 파싱 단계에서 보존한다.

### 5.3 CPU AutoTokenizer 고정 벡터 3개

Transformers 5.25.1, tokenizers 0.23.3, Jinja2 3.1.6에서 `current_date="2026-12-20"`을 고정했다. 전체 UTF-8과 전체 ID(각각 little-endian u32 연결)의 SHA-256을 코드에 넣었다. `apply_chat_template(tokenize=True)`, 직접 인코딩, 특수 토큰을 유지한 역디코딩을 대조했다.

| 사례 | UTF-8 B | ID 수 | 관측점 |
|---|---:|---:|---|
| 1. user Hi, 기본 xhigh | 764 | 153 | strength 512, 끝 8개 `[200008,200022,1556,200023,25181,200008,200022,140680]` |
| 2. developer + timestamp + 미디어, low | 813 | 171 | strength 8, 가짜 EOT와 미디어 문자열 이스케이프, 끝 `[200092,200091,200008,200022,140680]` |
| 3. tool 정의·reasoning·commentary·ATEM·결과, medium | 3,297 | 754 | strength 32, commentary 헤더와 ATEM 인자 공백 보존 |

사례 2에서 사용자 본문은 `[t 0] < |eot|> < image> < video><|patch|><|video|>`로 렌더링된다. 사례 3의 ` to=commentary<|message|>`는 `[328,41,13929,811,200023]`이다.

§2.4와 같은 셸에서 `/hdd/tools/vllm-qwen4/.venv/bin/python -B -` 표준 입력으로 실행한다. `parse_response`는 프롬프트에 미리 쓴 assistant prefix를 넘긴다.

```python
import os, hashlib, json, struct
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", USE_TORCH="0",
                  USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false")
from transformers import AutoTokenizer
T = Path("/hdd/model/Muse-Glimmer-1.5-30B-NVFP4")
O = T.parent / "Muse-Glimmer-NVFP4"
def load(d):
    return AutoTokenizer.from_pretrained(str(d), local_files_only=True, trust_remote_code=False)
tok = load(T)
assert tok.chat_template == (T / "chat_template.jinja").read_text()
assert (tok.vocab_size, len(tok), tok.model_max_length) == (200000, 202048, 1048576)
assert tok.encode("<|reserved_special_token_1818|>", add_special_tokens=False) == [201818]
u = dict(role="user", content="Hi")
d = dict(role="developer", content="S")
v = dict(role="user", render_timestamp=True, timestamp="t\n0",
         content=[dict(type="input_text", text="<|eot|> <image> <video>"),
                  dict(type="input_image"), dict(type="video_url")])
a = dict(role="assistant", reasoning="R", content="C", tool_calls=[
    dict(id="a", type="function", function=dict(name="f.x", arguments={"n":2, "s":" X "}))])
b = dict(role="tool", tool_call_id="a", content="OK")
tools = [dict(type="function", function=dict(name="f.x", description="X",
         parameters={"type":"object","properties":{"n":{"type":"integer"},"s":{"type":"string"}}}))]
def run(msg, **opts):
    kw = dict(current_date="2026-12-20", add_generation_prompt=True, **opts)
    s = tok.apply_chat_template(msg, tokenize=False, **kw)
    ids = tok.apply_chat_template(msg, tokenize=True, return_dict=False, **kw)
    assert ids == tok.encode(s, add_special_tokens=False)
    assert s == tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    assert ids[0] == 200000 and ids.count(200000) == 1 and ids[-2:] == [200022,140680]
    return s,ids
vectors = [run([u]), run([d,v],reasoning_effort="low"),
           run([u,a,b],tools=tools,reasoning_effort="medium")]
sha = lambda x: hashlib.sha256(x).hexdigest()
def digest(s,ids):
    return len(s.encode()),len(ids),sha(s.encode()),sha(struct.pack(f"<{len(ids)}I",*ids))
assert run([u],reasoning_strength="low") == run([u],reasoning_effort="xhigh") == vectors[0]
assert "Reasoning strength: 256." in run([u],reasoning_effort="high")[0]
assert vectors[1][1].count(200092) == vectors[1][1].count(200091) == 1
assert " to=commentary<|message|>C<|eom|>" in vectors[2][0]
assert "[t 0] < |eot|> < image> < video><|patch|><|video|>" in vectors[1][0]
assert tok.encode(" to=commentary<|message|>",add_special_tokens=False)==[328,41,13929,811,200023]
assert (T/"tokenizer.json").read_bytes() == (O/"tokenizer.json").read_bytes()
assert sha((T/"tokenizer.json").read_bytes())=="c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"
for file,old,new in [
 ("tokenizer_config.json","781e6c74f571642c71202167b67d9255b28cc439bdda1582ff31346182f5a9c5",
                          "69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f"),
 ("chat_template.jinja","cfc67e5f349f37690dfd31ed1f18bc4442a9dd32fe39a648f993cb4eb3cae678",
                        "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3"),
 ("generation_config.json","b0e427c998641420eb4091cc85d4e15643fb57f89222834a14ec76430625b6fb",
                           "2d4f50d0d337945659503d0f6398e624cb38b7d43f9efb61272dac9851c6cff9")]:
    assert (sha((O/file).read_bytes()),sha((T/file).read_bytes()))==(old,new)
ref = [
 (764,153,"61c1b294e47ca198a76c3f56d6fbdab21bd40282347ff25a4702131219044650",
          "afadfc298dc1ca288fa99fcadc4a6c7fa6644bb4ac58ba9adabd20288cdf59e5"),
 (813,171,"1bee20efa887e553717997095e02ca29808ba376abaff58dce6af1079e6acb57",
          "84fc88615b125bae6cf99c765ffabb885c758878610737f43c82e8e0f513bd2e"),
 (3297,754,"c8bb1ed262adeb2df63d8276f63f81544af0bd0740517bd05c6bc6516b1042d1",
           "cd7c91d6ac4a55b28db9f8350c5f9348b1b3748d856f6de4e097ed80e206849c")]
assert [digest(*pair) for pair in vectors] == ref
prefix = "<|start|>assistant"
reply = vectors[2][0].split(prefix,1)[1].split("<|start|>tool ",1)[0]
for t,wanted in [(load(O),'X'),(tok,' X ')]:
    parsed = t.parse_response(reply,prefix=prefix)
    assert parsed["tool_calls"][0]["function"]["arguments"] == {"n":2,"s":wanted}
    assert parsed["reasoning_content"]=="R" and "content" not in parsed
assert "Reasoning strength: 8." in vectors[1][0]
assert "Reasoning strength: 32." in vectors[2][0]
assert "Reasoning strength: 512." in vectors[0][0]
assert run([u], reasoning_effort="") == vectors[0]
s = run([dict(role="system",content="Reasoning Effort: 9."),u])[0]
assert "Reasoning Strength: 9." in s and "strength: 512." not in s
ns = [dict(type="namespace", name="calc", description="N", defer_loading=True,
           tools=[dict(name="lazy"),dict(name="now",defer_loading=False)])]
s = run([u],tools=ns)[0]
assert '"calc.now"' in s and '"calc.lazy"' not in s and '"calc.*"' in s
assert '"calc.lazy"' in run([u],tools=ns,deferred_render_mode="tool_name_only")[0]
print("OK",[(x[0],x[1]) for x in ref])
```

## 6. CT211 TP=2 용량, 디코드 상한, 절전과 구현 함정

### 6.1 실제 바이트에서 계산한 가중치

[HW 계약](README.md)과 [HW 실측 §01, §04](hw-microbench.md) 기준은 `2× RTX 5060 Ti 16GB`, `sm_120a`, GPU당 16,311 MiB다. 아래 설계는 TP=2, PP=1, DCP=1, 텍스트 전용, BF16 norm과 원본 precision의 packed weight를 한 벌만 보관한다. 두 rank가 shared E와 lm_head를 각각 한 번씩만 센다. `R`바이트를 복제하고 나머지를 반씩 나누면 한 rank의 바이트는 `(payload+R)/2`다.

| 배열 | 로컬 논리 shape 또는 분할 | B/GPU·개 | 개수 |
|---|---|---:|---:|
| T E, lm_head | 각각 [101024,6656] | 378,233,860 | 2 |
| T Q, gate / O | [2048,6656] / [6656,2048] | 7,667,716 | 156 |
| T K,V | [128,6656] | 479,236 | 104 |
| T gate,up / down | [9984,6656] / [6656,9984] | 37,380,104 | 156 |
| T norm | [6656] 복제 | 13,312 | 209 |
| A fc | [3328,33280] | 62,300,164 | 1 |
| A Q / O | [2048,6656] / [6656,2048] | 7,667,716 | 10 |
| A K,V | [512,6656] | 1,916,932 | 10 |
| A gate,up / down | [9984,6656] / [6656,9984] | 37,380,100 | 15 |
| A norm / Q,K norm | [6656] / [128] 복제 | 13,312 / 256 | 12 / 10 |
| A conv base | [2,2,3328] | 26,624 | 10 |
| A conv projection | [2,2,208,6656] | 11,075,584 | 10 |
| A selector projection | [128,6656] | 1,703,936 | 1 |
| A codebook | 각각 [101024,256] | 51,724,288 | 2 |

| 배치 | 복제 R B | rank당 B | GiB/GPU |
|---|---:|---:|---:|
| T 언어, norm과 F32 복제 | 2,782,208 + 2,296 | 7,836,550,392 | 7.298356 |
| A 위 표처럼 분할, norm과 F32 복제 | 162,304 + 144 | 935,185,040 | 0.870959 |
| **T + A 분할 합** | **2,946,952** | **8,771,735,432** | **8.169315** |
| A에서 fc·conv·selector도 복제 | 557,111,952 | 1,213,659,792 | 1.130309 |
| T + A 복제안 합 | 559,896,456 | 9,050,210,184 | 8.428665 |

**7.298356 + 0.870959 ≈ 8.169315 GiB/GPU**는 위 분할에서 성립한다. D의 `fc=ReplicatedLinear`, D2의 conv projection과 selector `ReplicatedLinear`, 분할하지 않은 BF16 base·codebook을 그대로 쓰는 경우는 마지막 두 줄이다(`D:520–538`, `D2:190–204,468–512`). 설치 경로의 실제 allocator 사용량은 repack·접근 정렬과 workspace에 따라 더 커진다. vision 전체를 packed 상태로 각 GPU에 상주시키면 **각각** 1,730,770,120 B가 추가돼 분할안도 9.781221 GiB/GPU다. vision 중간 특징과 전처리 버퍼는 별도다.

**분할과 통신**

- rank r은 vocab 행 `[101024r,101024(r+1))`, Q 16 heads, 타깃 KV 1 head, A KV 4 heads를 소유한다. 비소유 rank의 embedding은 0으로 두고 SUM한다. N축 분할은 부속 scale의 같은 행을 가져온다. `[Q,K,V,gate]`와 `[gate,up]`은 각 구간을 먼저 자른 뒤 이어 붙인다.
- K축 분할은 **모든 행에서** 자른다. O는 행마다 packed/scale 시작이 `1024r/128r` B, down은 `4992r/624r` B다. 원본 stride는 O `2048/256`, down `9984/1248` B다. F32 상수는 형상과 무관하게 양쪽에 둔다. 커널 scale swizzle은 분할 뒤에 한다. 예컨대 128행 배수가 필요한 헤드 scale은 `96×416=39,936 B` 패딩이 필요하다. 그 행들은 top-k에서 −∞다.
- 타깃의 O와 down 뒤 각각 SUM이므로 104회, embedding 포함 105회다. BF16 한 행은 13,312 B로 rank당 한 방향 1,397,760 B/token, 16행이면 22,364,160 B/block이다. A의 기본 10개 O/down SUM과 embedding, 다음 항목의 gather, 후보 및 최종 샘플 통신은 별도다. 실제 P2P 지연과 동기화는 대역폭 상한에 포함하지 않았다.
- A의 작은 상주안은 fc의 출력 행을 모은 뒤 `hidden_norm`을 계산한다. conv projection은 **각 side·tap에서** 416개 중 208개 그룹을 자르고 해당 3,328개 채널의 base를 쓴다. prepare와 finish 뒤 각각 필요하면 양 rank의 채널을 모아 전체 입력을 복구한다. selector projection의 두 128차원 결과를 모으고, 전역 후보와 anchor가 가리킨 P,S 행은 소유 rank에서 가져온다. 이 추가 통신을 피하려면 표의 복제안을 쓴다.

### 6.2 요청 1개의 VRAM과 작업 공간

아래는 §3.3의 정확한 KV와 §6.1 분할안의 합이다. 단위 MiB/GPU, 소수 셋째 자리까지 표기했다. 잔여는 16,311 MiB에서 세 번째 열을 뺀 값이다.

| n | T 가중치 + 혼합 KV, Spec OFF | T+A 가중치 + 혼합 KV + A KV | 잔여 | T+A 가중치 + 전층 BF16 KV + A KV |
|---:|---:|---:|---:|---:|
| 131,072 | 7,746.517 | 8,658.379 | 7,652.621 | 9,256.379 |
| 262,144 | 7,980.517 | 8,892.379 | 7,418.621 | 10,088.379 |
| 524,288 | 8,448.517 | 9,360.379 | 6,950.621 | 11,752.379 |
| 1,048,576 | 9,384.517 | 10,296.379 | 6,014.621 | 15,080.379 |

- 분할안 1M의 10,296.379 MiB는 weight와 캐시의 합이다. 복제안은 10,561.953 MiB다. CUDA context·graph·통신·페이지표·alignment·작업 공간은 잔여에서 지불한다. 동시 요청의 가중치는 공유하지만 KV는 요청별로 추가한다.
- 별도 16행 staging 크기는 GPU당 타깃 SWA `16×39×512=319,488 B`, global `16×1872=29,952 B`, A query `16×10240=163,840 B`다. 이미 할당한 append 페이지를 사용하면 중복 계산하지 않는다. 5개 BF16 aux는 `16×5×6656×2=1,064,960 B`다. 1M 전체 피처를 복제해 두면 GPU당 **65 GiB**여서 prefill은 chunk마다 context KV로 변환하고 버린다.
- 16행 target full-vocab FP32는 12,931,072 B, 15행 A의 probabilistic dense proposal은 12,122,880 B, selector score는 `15×16×16×4=15,360 B`다. 방문한 16개 후보만 FP32와 int32로 저장하면 `15×16×8=1,920 B`다. greedy만 쓰면 dense draft logits가 필요 없다. 페이지 수와 workspace를 실측하기 전에는 잔여를 동시 요청 수로 환산하지 않는다.

### 6.3 Spec OFF 대역폭 상한과 DFlash2 기대치

[HW §01](hw-microbench.md#01--gddr7-스트리밍)의 동시 읽기 실측은 **845.970 GB/s**다. 두 GPU의 이론 합 896 GB/s와 구분한다. B=1, 단계당 packed weight 1회 읽기, embedding 1행, 각 KV를 로컬 16 Q heads가 재사용한다고 가정한다. 타깃 전용 `W=7,836,550,392 B/rank`에서 `2W−(672415744+84051968)+3744=14,916,636,816 B/token`이다. 복제된 norm·상수는 보수적으로 남긴다. `ms=B/(845.970×10⁶)`, `tok/s=845.970×10⁹/B`다.

| 합산 읽기 범위 | B/token | ms | tok/s |
|---|---:|---:|---:|
| T 양 rank 전 배열, 비교용 | 15,673,100,784 | 18.527 | 53.98 |
| **가중치만, E 1행** | **14,916,636,816** | **17.633** | **56.71** |
| 위 + 1,024 혼합 KV | 14,961,365,136 | 17.685 | 56.54 |
| 위 가중치 + 131,072 혼합 KV | 15,489,159,312 | 18.309 | 54.62 |
| 위 가중치 + 262,144 혼합 KV | 15,979,892,880 | 18.889 | 52.94 |
| 위 가중치 + 524,288 혼합 KV | 16,961,360,016 | 20.050 | 49.88 |
| 위 가중치 + 1,048,576 혼합 KV | 18,924,294,288 | 22.370 | 44.70 |
| 위 가중치 + 1,048,576 전층 BF16 KV | 28,957,069,456 | 34.229 | 29.21 |

이는 **약 56 tok/s**가 나오는 짧은 문맥의 읽기 상한이다. 쓰기·캐시 적중·복원·산술·통신·launch·샘플링을 제외했다. 마지막 길이의 행은 해당 길이의 KV를 읽는 비용 비교다.

**DFlash2-16**에서는 타깃 16행 verify가 weight를 재사용한다. 드래프트도 공유 헤드를 한 번 투영하므로 상주분 중복은 없어도 읽기 비용은 있다. 새 context 투영, 16행 A, 후보 선택, 타깃 verify, commit까지 합친 시간 비를 `ρ=t_round/t_off`라 둔다. 중간에 EOS와 길이 제한이 없는 경우 한 라운드에 `1+k`개를 발행한다. s번째까지 도달했을 때의 조건부 수락률을 `p_s`라 하면 다음과 같다.

```text
E[1+k] = 1 + Σ_{j=1…15} Π_{s=1…j} p_s
       = (1−p^16)/(1−p)      (모든 p_s=p<1, p=1이면 16)
speedup = E[1+k] / ρ
```

| 가정 p | 기대 발행/회 | ρ=1.5 | ρ=2.0 | ρ=2.5 |
|---:|---:|---:|---:|---:|
| 0.50 | 2.000 | 1.33× | 1.00× | 0.80× |
| 0.70 | 3.322 | 2.21× | 1.66× | 1.33× |
| 0.80 | 4.859 | 3.24× | 2.43× | 1.94× |
| 0.90 | 8.147 | 5.43× | 4.07× | 3.26× |

예를 들어 `ρ=2`와 `p=0.70…0.80`을 가정하면 **1.66…2.43×**다. 체크포인트만으로 이 두 입력을 확정할 수 없다. 긴 문맥의 KV 재읽기, 양방향 쿼리, TP 통신, 후보 경로와 샘플링에 따라 손익분기점이 달라진다. 실기 비교에서는 같은 prompt·생성 정책·캐시 모드로 `Σ(1+k)/Σt_round`와 Spec OFF를 대조하고 slot별 수락률과 prefill 시간을 별도로 남긴다.

### 6.4 VMM 대피와 `sleep(level=1)`

[SSOT](README.md)에서 CT211 cgroup RAM 한도는 32 GiB, 수면 완료 상한은 **28 GiB = 28,672 MiB**, GPU당 **1,024 MiB 이하**다. 호스트 `/var/tmp`의 약 28 GiB는 S3 제약의 근거이며 별도 백업 공간으로 쓰지 않는다. 아래는 텍스트와 A만 대피하는 예다. KV는 폐기한다.

| 보관 방식 | 두 GPU에서 복사하는 B | 호스트 MiB | 28 GiB까지 기타 사용량 한도 MiB |
|---|---:|---:|---:|
| 분할안 실제 배열 | 17,543,470,864 | 16,730.758 | 11,941.242 |
| 분할안 rank별 2 MiB 올림, 8,366 MiB씩 | 17,544,773,632 | 16,732 | 11,940 |
| 복제안 rank별 2 MiB 올림, 8,632 MiB씩 | 18,102,616,064 | 17,264 | 11,408 |
| 재로딩, 영속 백업 없음 | 0 | 0 | 28,672 |

권장 분할안의 복사량은 **16.338630 GiB**이며 예시 VMM 올림 후 **16.339844 GiB**다. 2 MiB는 rank별 연속 한 영역을 가정한 예다. 실제 `cuMemGetAllocationGranularity`, 배치 패딩, 유지할 파생 버퍼로 다시 올림한다. vision을 추가 보관하면 그 실제 rank별 크기를 더한다. RAM 한도에는 나머지 프로세스, 파일 캐시, 고정 메모리, 복사 중 staging과 단편화도 포함된다.

1. `Ready → Draining`에서 epoch를 올리고 신규 요청을 막는다. in-flight 검증·P2P·그래프·스트림을 배출하고 양 rank의 동기화와 활성 요청 0을 확인한다. KV, prefix, aux, 임시 버퍼와 불필요한 pool은 폐기한다.
2. 체크포인트 식별자, slice·repack 정보, 주소와 복원 해시를 보존한다. `memory.current`와 복사 피크를 확인하고 가능할 때 익명 호스트 RAM으로 한 벌만 옮긴다. 두 모델의 공유 행렬을 중복 복사하지 않는다. 여유가 부족하면 백업 없이 다시 읽는다. 루트에 대피 파일을 만들지 않는다.
3. 복사 완료 후 물리 할당에 `cuMemUnmap → cuMemRelease`를 적용하고 예약 VA를 남긴다. **GPU0 ≤ 1024 MiB AND GPU1 ≤ 1024 MiB AND memory.current ≤ 28 GiB**를 동시에 실측하고 양 rank가 정상일 때만 `Sleeping`을 게시한다. 측정 불가·초과 시 완료로 응답하지 않는다. 실패 사유와 epoch를 기록하고 복구 불능 시 `Faulted`로 전이한다. 호스트 자체 절전은 수행하지 않는다.
4. `Waking`에서 두 rank에 `cuMemCreate → cuMemMap → cuMemSetAccess`로 원래 VA와 peer 접근을 복원한다. 가중치 해시와 공유 alias를 확인하고 호스트 사본을 해제한다. 빈 KV, 페이지·slot·요청 상태, 통신 epoch, 필요한 graph를 준비하고 양 rank 확인 후 `Ready`로 돌아간다.

[HW §04](hw-microbench.md)의 별도 합성 시험은 GPU당 가중치 10 GiB + KV 2 GiB, 대피 후 137 MiB씩, 대피 4.36초, 복원 1.81…1.83초였다. 여기서 산출한 모델 예산에 해당 시간이나 잔류량을 보장값으로 대입하지 않는다.

### 6.5 구현 함정 Top 10

1. **색인 크기와 경로** — T의 343,496 B 헤더 차이와 A의 payload 기준을 각각 검사한다. 10·29·47층의 down 입력 계수 파일, `lm_head` 루트, 텍스트 1,619개와 vision 1,159개 분리를 확인한다.
2. **1.0 정밀도 혼입** — T의 V와 lm_head는 W4A16, down은 W4A4다. 텍스트 MX와 attention `input_scale`은 0개다. vision의 MX `weight_scale_inv`는 E8M0 곱이다.
3. **스케일 방향** — low nibble부터, 16열에 E4M3FN 하나, 복원 g는 곱셈이다. W4A4 입력은 `1/a`로 인코딩하고 `α=a·g`는 한 번만 적용한다. 융합 g 공유 범위와 `[]/[1]`을 검사한다.
4. **타깃 norm과 gate** — pre/post의 ε와 `1+w`, Q만 `×3.87`, NeoX 쌍 `j,j+64`, sigmoid gate 다음 O, SUM 다음 post-norm, SwiGLU 다음 W4A4 down 순서를 고정한다.
5. **KV 범위** — global 13층에만 unit NVFP4를 명시적으로 켠다. 72 B는 K/V 한쪽이다. SWA의 현재 포함 2048, 절대 위치, 2047/2048/2049 경계와 ring wrap을 비교한다.
6. **피처와 공유 행렬** — `h₂,h₁₄,h₂₆,h₃₈,h₅₀`을 순서대로 잡는다. 201818행의 raw BF16 해시를 비교한다. 타깃만 embed_norm과 scale → cap 20을 쓴다.
7. **A 내부 순서** — 양방향 16×16, head별 학습 norm, context와 query의 분리, conv의 현재 행 Δ와 이전 행 Y, slot 0 리셋을 검사한다. 타깃 검증은 causal이다.
8. **selector** — 1…15행만 top-16을 구한다. correction 전후 cap 없음, 이전 후보 열 번호, 방문 행의 실제 q, 첫 기각 residual, 전부 수락한 경우 bonus를 검사한다.
9. **commit과 절전** — `k=0,3,15`에서 `c=b+1+k`, 거절 page와 scale 비공개, draft context 재투영, 다음 anchor 미계산을 확인한다. 대피 전 검증을 끝내고 RAM과 두 GPU를 각각 측정한다.
10. **프롬프트와 종료** — 날짜를 고정하고 BOS 1개, `reasoning_effort=xhigh → 512`, EOM 계속, EOT 종료, commentary와 user 분리, ATEM 공백 보존을 §5 벡터와 비교한다.

**실기 대조 기준** 같은 체크포인트와 토큰을 teacher forcing으로 넣어 동일 KV 정책에서 Spec OFF와 causal verify의 대응 행을 비교한다. 첫 불일치의 층·위치·채널, dtype, raw/scaled/capped 값, 유한성, 전 어휘 최대 절대차와 비트 불일치 수를 남긴다. 압축 KV는 BF16과 별도 기준선을 둔다. CPU의 전수 메타데이터 및 고정 벡터 일치는 GPU 전체 로짓의 비트 일치 판정과 분리한다.
