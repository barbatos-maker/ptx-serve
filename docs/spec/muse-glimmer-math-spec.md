# Muse Glimmer · RadixArk NVFP4/MXFP8 수학·텐서·TP=2 명세

`RadixArk/Muse-Glimmer-NVFP4`의 **텍스트 전용** 추론 계약이다. 모델은 `MuseGlimmerForConditionalGeneration`, 실행 대상은 CT211의 RTX 5060 Ti 16 GB 두 장(`sm_120a`), TP=2, PP=1이다. 인덱스는 0부터, 구간은 `[시작,끝)`, 파일 주소와 크기는 바이트로 센다. 용량은 MiB=2²⁰ B, GiB=2³⁰ B, 대역폭은 GB/s=10⁹ B/s다.

> **로더가 먼저 확인할 차이점** — 이 사본의 `v_proj`는 52개 모두 **BF16**이다. MXFP8은 `down_proj`와 `lm_head`에만 적용한다. 임베딩은 NVFP4로 저장되어 있다. 어텐션 게이트의 실제 키는 `self_attn.gate_proj`이고 양자화 맵과 vLLM에서는 `self_attn.output_gate_proj`를 쓴다. `A/README.md:19-37`의 V 분류와 실제 파일이 다르다. `I:6-42,1614-1623`, `Q:2-38,1389-1419` 및 §1의 전수 대조를 기준으로 삼는다.

**검증 범위** — 2026-12-19 UTC에 CUDA를 숨기고 지정 경로에서 5개 헤더, 색인, 두 양자화 맵, 625개 FP32 스칼라를 전수 대조했다. 627개 weight 각각의 첫 블록, 대응 scale, BOS 임베딩 전체 행 및 52층 Q/K 표본을 읽었다. §2에 재현 코드를, §5에 CPU AutoTokenizer 결과를 실었다. 헤더 집합의 완전성과 표본 디코더 일치를 확인했다. 전체 payload 해시, 원본 BF16 변환 이력, 외부 SGLang 포크의 실행 경로, GPU golden logits·처리량·절전은 미검증이다. §3은 설치 코드의 순서, §4는 검증된 크기와 기존 합성 실측을 사용한 엔진 설계다.

### 근거 경로

`파일:줄`은 1부터 양 끝을 포함한다. 표와 식의 인용은 해당 소절에 적용한다. 바이너리는 `파일 + 키 + data_offsets`로 식별한다. `P`의 패키지 버전은 각 `*.dist-info/METADATA:3` 기준이다.

| 약칭 | 경로 |
|---|---|
| A | `/hdd/model/Muse-Glimmer-NVFP4` |
| C / Q / I / G | `A/config.json` / `A/hf_quant_config.json` / `A/model.safetensors.index.json` / `A/generation_config.json` |
| J / TC / TT | `A/chat_template.jinja` / `A/tokenizer_config.json` / `A/tokenizer.json` |
| P | `/hdd/tools/vllm-qwen4/.venv/lib/python3.12/site-packages` |
| V / M | `P/vllm` (`0.35.0rc1.dev528+gfce098680`) / `V/model_executor` |
| F | `M/models/muse_glimmer.py` |
| H / T / HC | `P/transformers/models/muse_glimmer` (`5.25.1`) / `H/modeling_muse_glimmer.py` / `H/configuration_muse_glimmer.py` |
| O / MO | `M/layers/quantization` / `O/modelopt.py` |
| N / X | `O/utils/nvfp4_emulation_utils.py` / `O/utils/mxfp8_utils.py` |
| K / FI | `M/kernels/linear` / `P/flashinfer/quantization` (`0.7.6.post1`) |
| R / U / MP | `V/reasoning/muse_reasoning_parser.py` / `V/tool_parsers/muse_tool_parser.py` / `V/parser/muse.py` |
| SS / HW | [README.md](README.md) / [hw-microbench.md](hw-microbench.md) |
| IN / QW | [inkling2-math-spec.md](inkling2-math-spec.md) / [qwen4-math-spec.md](qwen4-math-spec.md) |

`C:149`에 기록된 내보내기 버전은 `5.15.0.dev0`이다. 설치본에서 `M/models/registry.py:584`는 위 architecture를 `F`의 `MuseGlimmerForCausalLM`에 연결한다. 아래 SHA-256은 원문 바이트 기준이다.

```text
319e07491e3eb9587165c8f23b908b4f76f676073317f939abfb69c991e241b6  C
0c0106b2cf98eadd28ed204623c288640127c9aa11b66b847ec468f508e43bb7  Q
168c08c85a5246669b0fac0b6c5918ec840457e15bc3b4da7720b629a1fc7688  I
b0e427c998641420eb4091cc85d4e15643fb57f89222834a14ec76430625b6fb  G
c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d  TT
781e6c74f571642c71202167b67d9255b28cc439bdda1582ff31346182f5a9c5  TC
cfc67e5f349f37690dfd31ed1f18bc4442a9dd32fe39a648f993cb4eb3cae678  J
40a95a573229dc4e5db45553ad239e4c56a54f710eb28d43741e2af1aa8791b0  F
d2ebbd8d6e7c6d4c17673d52e5e6fde746973944a3e8ceac2f060eee1c99b4b9  T
```

## 1. 체크포인트 전수 지도

### 1.1 다섯 샤드와 색인

`A/model-00001-of-00005.safetensors`부터 `A/model-00005-of-00005.safetensors`까지 순서대로 `s=1..5`다. 선두 8바이트는 little-endian u64 `h`다. 다음 `h` 바이트는 패딩을 포함한 JSON 헤더다. 각 `data_offsets=[a,b]`가 가리키는 파일 범위는 `[8+h+a,8+h+b)`이다. `__metadata__={"format":"pt"}`는 수량에서 뺐다. 아래 양 끝 키는 `I.weight_map`에 나열된 순서다. 물리 저장 순서는 offset을 따른다.

| s | 개수 | h | payload 시작 | payload B | 파일 B | 색인 첫 키 → 마지막 키 |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 209 | 26,048 | 26,056 | 4,275,175,748 | 4,275,201,804 | `B.embed_tokens.weight` → `L6.mlp.gate_proj.input_scale` |
| 2 | 395 | 49,704 | 49,712 | 4,290,990,688 | 4,291,040,400 | `L6.mlp.up_proj.weight` → `L19.self_attn.v_proj.weight` |
| 3 | 390 | 49,136 | 49,144 | 4,224,297,568 | 4,224,346,712 | `L19.self_attn.gate_proj.weight` → `L31.pre_feedforward_layernorm.weight` |
| 4 | 393 | 49,576 | 49,584 | 4,290,964,064 | 4,291,013,648 | `L31.mlp.down_proj.weight` → `L44.mlp.gate_proj.input_scale` |
| 5 | 231 | 29,064 | 29,072 | 2,586,255,712 | 2,586,284,784 | `L44.mlp.up_proj.weight` → `L51.post_feedforward_layernorm.weight` |
| **합** | **1,618** | **203,528** | **203,568** | **19,667,683,780** | **19,667,887,348** | `I:2-5,6-1623` |

- 각 샤드에서 offset순 첫 시작 0, 모든 직전 끝과 다음 시작 일치, 모든 길이 `prod(shape)×dtype_size` 일치, 마지막 끝은 파일 크기에서 `8+h`를 뺀 값이다. 중복·빈틈·겹침·샤드 오배정·누락·추가 **각 0개**. `I.metadata.total_size`와 합계의 차이는 **0 B**다.
- payload는 **18.316958 GiB**, 다섯 파일은 **18.317147 GiB**다. 토크나이저 등 최상위 일반 파일 전부(숨김 `.gitattributes` 포함, 하위 캐시 제외)는 19,696,368,542 B = 18.343673 GiB다. 모델 카드의 `18.34 GiB`와 반올림이 맞는 범위다.
- 샤드 번호순 원본 헤더 SHA-256은 다음과 같다. 8바이트 길이 필드는 제외한다.

```text
1  0354f0fa4ea8896a53b14782b1b889214537479575a8c940526d207c13120a75
2  531e25ecfc5215b706edc59699d7db6e6de4a0f3159be2645f5c1bf04a4b6b2b
3  5be6c771e077d232eadb17f0da148b54b55cba22a16da32fb82d5bc62e5d17ec
4  5c9c9073b0a597dabc17c011b55bfca3ad260e77fe6646e87841429c54ba7748
5  040b4e9ba5f66a88e08442fa1e05b52b55b6e787e21af55ded2bcf0ac6623d70
```

### 1.2 모든 키의 저장 형상

`B`는 `model.language_model`, `L`은 `model.language_model.layers.{i}`를 뜻한다. `L0`처럼 숫자가 있으면 그 층 하나, 없으면 `i=0..51`을 앞자리 0 없이 전개한다. `lm_head`는 최상위다. `[]`는 원소 한 개의 스칼라다. 표의 37행을 전개하면 전역 6개와 층당 31개로 `6+52×31=1,618`이 된다.

| 헤더 키 | 개수 | dtype | 저장 shape | 개당 B | 합계 B |
|---|---:|---|---|---:|---:|
| `B.embed_tokens.weight` | 1 | `U8` | `[202048,3328]` | 672,415,744 | 672,415,744 |
| `B.embed_tokens.weight_scale` | 1 | `F8_E4M3` | `[202048,416]` | 84,051,968 | 84,051,968 |
| `B.embed_tokens.weight_scale_2` | 1 | `F32` | `[]` | 4 | 4 |
| `B.norm.weight` | 1 | `BF16` | `[6656]` | 13,312 | 13,312 |
| `L.input_layernorm.weight` | 52 | `BF16` | `[6656]` | 13,312 | 692,224 |
| `L.mlp.down_proj.weight` | 52 | `F8_E4M3` | `[6656,19968]` | 132,907,008 | 6,911,164,416 |
| `L.mlp.down_proj.weight_scale_inv` | 52 | `U8` | `[6656,624]` | 4,153,344 | 215,973,888 |
| `L.mlp.gate_proj.input_scale` | 52 | `F32` | `[]` | 4 | 208 |
| `L.mlp.gate_proj.weight` | 52 | `U8` | `[19968,3328]` | 66,453,504 | 3,455,582,208 |
| `L.mlp.gate_proj.weight_scale` | 52 | `F8_E4M3` | `[19968,416]` | 8,306,688 | 431,947,776 |
| `L.mlp.gate_proj.weight_scale_2` | 52 | `F32` | `[]` | 4 | 208 |
| `L.mlp.up_proj.input_scale` | 52 | `F32` | `[]` | 4 | 208 |
| `L.mlp.up_proj.weight` | 52 | `U8` | `[19968,3328]` | 66,453,504 | 3,455,582,208 |
| `L.mlp.up_proj.weight_scale` | 52 | `F8_E4M3` | `[19968,416]` | 8,306,688 | 431,947,776 |
| `L.mlp.up_proj.weight_scale_2` | 52 | `F32` | `[]` | 4 | 208 |
| `L.post_attention_layernorm.weight` | 52 | `BF16` | `[6656]` | 13,312 | 692,224 |
| `L.post_feedforward_layernorm.weight` | 52 | `BF16` | `[6656]` | 13,312 | 692,224 |
| `L.pre_feedforward_layernorm.weight` | 52 | `BF16` | `[6656]` | 13,312 | 692,224 |
| `L.self_attn.gate_proj.input_scale` | 52 | `F32` | `[]` | 4 | 208 |
| `L.self_attn.gate_proj.weight` | 52 | `U8` | `[4096,3328]` | 13,631,488 | 708,837,376 |
| `L.self_attn.gate_proj.weight_scale` | 52 | `F8_E4M3` | `[4096,416]` | 1,703,936 | 88,604,672 |
| `L.self_attn.gate_proj.weight_scale_2` | 52 | `F32` | `[]` | 4 | 208 |
| `L.self_attn.k_proj.input_scale` | 52 | `F32` | `[]` | 4 | 208 |
| `L.self_attn.k_proj.weight` | 52 | `U8` | `[256,3328]` | 851,968 | 44,302,336 |
| `L.self_attn.k_proj.weight_scale` | 52 | `F8_E4M3` | `[256,416]` | 106,496 | 5,537,792 |
| `L.self_attn.k_proj.weight_scale_2` | 52 | `F32` | `[]` | 4 | 208 |
| `L.self_attn.o_proj.input_scale` | 52 | `F32` | `[]` | 4 | 208 |
| `L.self_attn.o_proj.weight` | 52 | `U8` | `[6656,2048]` | 13,631,488 | 708,837,376 |
| `L.self_attn.o_proj.weight_scale` | 52 | `F8_E4M3` | `[6656,256]` | 1,703,936 | 88,604,672 |
| `L.self_attn.o_proj.weight_scale_2` | 52 | `F32` | `[]` | 4 | 208 |
| `L.self_attn.q_proj.input_scale` | 52 | `F32` | `[]` | 4 | 208 |
| `L.self_attn.q_proj.weight` | 52 | `U8` | `[4096,3328]` | 13,631,488 | 708,837,376 |
| `L.self_attn.q_proj.weight_scale` | 52 | `F8_E4M3` | `[4096,416]` | 1,703,936 | 88,604,672 |
| `L.self_attn.q_proj.weight_scale_2` | 52 | `F32` | `[]` | 4 | 208 |
| `L.self_attn.v_proj.weight` | 52 | `BF16` | `[256,6656]` | 3,407,872 | 177,209,344 |
| `lm_head.weight` | 1 | `F8_E4M3` | `[202048,6656]` | 1,344,831,488 | 1,344,831,488 |
| `lm_head.weight_scale_inv` | 1 | `U8` | `[202048,208]` | 42,025,984 | 42,025,984 |
| **전체** | **1,618** | | | | **19,667,683,780** |

| 저장 dtype | 텐서 수 | 합계 B | 의미 |
|---|---:|---:|---|
| `U8` | 366 | 10,012,394,496 | NVFP4 데이터 313 + MXFP8 지수 53 |
| `F8_E4M3` | 366 | 9,475,295,232 | NVFP4 블록 scale 313 + MXFP8 데이터 53 |
| `F32` | 625 | 2,500 | `weight_scale_2` 313 + `input_scale` 312 |
| `BF16` | 261 | 179,991,552 | V 52 + 층별 norm 208 + 최종 norm 1 |

### 1.3 양자화 맵과 로더

`C:222-1639`의 `quantization_config`와 `Q:2-1419`의 `quantization`은 JSON 객체로 동일하다. `quant_algo=MIXED_PRECISION`, `ignore=[]`, `exclude_modules=[]`. `quantized_layers`는 모듈 단위로 366개다. 아래 수량은 각 모듈에 붙은 모든 보조 텐서를 포함한 바이트다. `A/README.md:19-24,30-37`에 나오는 `fp_awq`는 변환 레시피 이름이다. 실제 키에 `fp_awq`, 별도 smoothing 벡터, zero point, bias, KV scale, Q/K norm weight, RoPE 버퍼가 없다.

| 분류 | 맵 키 또는 실제 BF16 키의 모듈 부분 | 모듈 수 | 텐서 수 | 전체 B |
|---|---|---:|---:|---:|
| NVFP4, `group_size=16` | `model.embed_tokens`, `model.layers.{i}.self_attn.{q_proj,k_proj,output_gate_proj,o_proj}`, `model.layers.{i}.mlp.{gate_proj,up_proj}` | 313 | 1,251 | 10,973,696,452 |
| MXFP8, K축 32 | `model.layers.{i}.mlp.down_proj`, `lm_head` | 53 | 106 | 8,513,995,776 |
| BF16, 맵 밖 | `L.self_attn.v_proj`, `L.{input,post_attention,pre_feedforward,post_feedforward}_layernorm`, `B.norm` | 261 | 261 | 179,991,552 |

MXFP8 항목에 `group_size` 필드는 없다. 실제 `19968/624=6656/208=32`와 `X:10-13`이 일치한다. 논리 weight 원소 수는 NVFP4 19,508,789,248 + MXFP8 8,255,995,904 + BF16 89,995,776 = **27,854,780,928**이다. 저장 dtype 하나로 알고리즘을 결정하면 데이터와 보조 텐서가 뒤바뀐다.

1. 원본 키로 `I`와 헤더를 먼저 검증한다. 모듈 이름으로 조회할 때만 `model.language_model. → model.`, `.self_attn.gate_proj → .self_attn.output_gate_proj`를 적용한다. `mlp.gate_proj`는 그대로 둔다. 현재 네 norm 이름은 이미 표준형이다. 레거시 `^model\.layers\.`용 norm 치환을 하지 않는다. `F:1134-1173,1184-1189,1202-1214,1372-1374`, `T:281-299,357-360`.
2. MXFP8의 `weight_scale_inv`를 내부 UE8M0 블록 배열에 바인딩한다. 설치본의 일반화된 `MO:2923-2948`에서는 이를 `weight_scale`이라고 부른다. `F:912-920,970-971`의 논리적 QKV 결합은 서로 다른 저장 타입을 보존해야 한다. `MO:2294-2315,2332-2355`는 맵에 존재하는 부분만 모아 fused 타입을 고를 수 있다. V 누락을 Q/K와 동일한 정밀도로 해석하면 잘못된 stride가 생긴다.
3. `F:1060-1068`의 임베딩 생성자에는 `quant_config`가 전달되지 않고, `MO:2437-2450`의 전용 임베딩 분기는 `W4A16_NVFP4`를 검사한다. 이 파일의 맵 값은 `NVFP4`다. §2의 직접 gather를 구현한다. 일반 설치본의 자동 로딩 성공을 수학 검증의 전제로 두지 않는다.
4. `C:1-11,149-221`에는 vision 설정이 있고 `F:114-115,1232-1264`는 설정 존재로 tower를 고른다. 실제 헤더 집합에서 vision tower·adapter·projection·perception norm은 **0개**다. `--language-model-only`로 실행하며 이미지·비디오 요청은 전처리 전에 거부한다. `H/processing_muse_glimmer.py:22-41,71-100`의 placeholder 확장은 이 경로에서 사용하지 않는다.

## 2. NVFP4·MXFP8 수치 계약과 실물 블록 검산

### 2.1 저장 형식과 복원

모든 선형층은 논리적 `W[N,K]`에 대해 `Y=X Wᵀ`를 계산한다. 파일은 행 우선이고 안쪽 축이 K다. `fl`은 FP32 반올림, `B16`은 BF16 최근접 짝수 반올림이다. `R4, R8`은 각각 E2M1, E4M3FN의 유한 범위로 포화한 뒤 최근접 짝수로 반올림한 **수치**다. 아래 `F4, F8, S8`은 저장 코드를 수치로 해독한다. `N:34-67,322-364,554-571,629-674`, `MO:1792-1818,1895-1902,1914-1918,3377-3393`, `X:10-13,340-353`.

```text
F4(n) = (-1)^(n>>3) * [0,0.5,1,1.5,2,3,4,6][n&7]
e = (b>>3)&15, m = b&7
F8(b) = (-1)^(b>>7) * (m/512 if e == 0 else (1+m/8)*2^(e-7))
S8(b) = 2^(int(b)-127)                               for 0 <= b <= 254
```

`F4(8)`는 음의 0이다. `F8`의 `0x7f,0xff` 및 `S8`의 `0xff`는 NaN 코드다. 비정상 weight/scale을 만나면 로딩을 중단한다. `F8(0x7e)=448`, `S8(0)=2^-127`(FP32 `0x00400000`), `S8(127)=1`이다. UE8M0의 뺄셈 전에 정수로 확장한다. `N:55-67`, `X:161-177`, `FI/quantization_cute_dsl_utils.py:159-196`, `IN:336-340`.

**NVFP4** — `weight`의 한 바이트는 K축의 연속 두 값이다. 짝수 열은 **하위 4비트**, 홀수 열은 상위 4비트다. `weight_scale`은 group 16마다 E4M3FN 하나, `g=weight_scale_2`는 projection마다 FP32 하나다. 둘 다 곱한다. `input_scale`은 weight 복원에 넣지 않는다. `MO:2600-2648,2674-2678,3383-3393`, `N:331-356,737-739`.

```text
p = weight[r*(K/2) + k//2]
n = (p >> (4*(k&1))) & 15
s = F8(weight_scale[r*(K/16) + k//16])
W4[r,k] = fl(F4(n) * fl(s*g))
```

**`embed_tokens` gather** — `0 ≤ id < 202048`를 확인한 뒤 §4의 소유 rank에서 `t=id-101024*rank`다. 전체 파일을 직접 읽으면 `t=id`다. 행의 데이터 `[t*3328,(t+1)*3328)`와 scale `[t*416,(t+1)*416)`만 가져온다. 위 식에 `r=t, K=6656, g=B.embed_tokens.weight_scale_2`를 넣어 각 `E[id,k]=B16(W4[t,k])`를 구한다. 한 ID에 데이터 3,328 B + scale 416 B, 전역 스칼라는 공유한다. lookup에는 활성 양자화도 `input_scale`도 없다. rank를 합친 뒤 §3의 무가중 RMSNorm을 한 번 적용한다. `MO:1781-1818,1821-1839,1847-1853,1908-1918`, `F:1085-1086`, `T:415-423`.

**MXFP8** — `weight`는 연속 E4M3FN이고 `weight_scale_inv`는 K축 32개마다 한 바이트의 UE8M0다. `_inv`라는 접미사에도 실제 복원 방향은 곱셈이다. `W8[r,k]=F8(weight[r*K+k])*S8(weight_scale_inv[r*(K/32)+k//32])`. 전역 scale은 없다. V와 norm의 BF16 저장값은 리틀엔디언 16비트를 FP32의 상위 16비트로 옮겨 해독한다. `I:10-11,20,39-40`, `MO:2893-2905,2919-2948,3377-3382`, `X:340-353`.

### 2.2 선형층의 활성 양자화

파일에서 확정되는 것은 weight, 타입 맵, 전역 scale이다. 여기서는 설치본 ModelOpt의 `NVFP4 → W4A4`, `MXFP8 → W8A8` 선형층을 수치 기준으로 정한다. `MO:181-194,2681-2715,3057-3065,3442-3463`. `T`의 `nn.Linear`는 양자 커널을 지정하지 않는다. `A/README.md:55-66`에 명시된 별도 SGLang 포크와의 비트 일치는 같은 입력·커널·반올림으로 비교해야 한다.

**전역 상수 전수 검사** — 312개 `input_scale` 모두 파일 바이트 `00 00 80 3f`, 즉 **1.0f**다. 313개 `weight_scale_2`는 모두 양수이며 최솟값 `2.0435878468560986e-05`, 최댓값 `0.0067894347012043`이다. MLP gate/up은 52쌍 모두 동일하다. Q/K는 **32번 층 한 쌍만 동일**하고 Q/attention gate는 0쌍이다. `MO:2667-2678`의 fused 전역 최대값을 이들에 일괄 적용하면 51개 층에서 적어도 한 행 묶음의 크기가 변한다. 입력 인코딩은 공유해도 출력별 `g`는 보존한다.

**NVFP4** — 각 입력 행을 K축 16개씩 자른다. 디스크의 `a=input_scale`은 정적 복원 계수다. 동적인 값은 16개마다의 `s_x`다. `N:368-382,405-437,780-808,834-853`, `K/nvfp4/base.py:46-65`, `V/_custom_ops.py:1546-1576,1595-1621`, `K/nvfp4/cutlass.py:51-83`, `QW:604-619`.

```text
G   = fl(1/a)
m   = max_i(abs(x_i))                           # 16 consecutive inputs
s_x = R8(clamp(fl(G * fl(m * fl(1/6))),0,448))
u   = 0 if s_x == 0 else fl(G/s_x)
q_i = R4(clamp(fl(x_i*u),-6,6))
x̂_i = q_i * s_x * a
alpha = fl(a*g)
Y_r = alpha * Σ_blocks [s_x * s_w[r,block] * Σ_i(q_i * F4(n_ri))]
```

`s_w`는 `F8(weight_scale)`이다. 위 dot은 아직 전역 계수를 적용하지 않은 값들의 수학식이다. 양쪽을 이미 복원한 참조 matmul에서는 `alpha`를 생략한다. 0 블록은 0으로 복원한다. `|x|`의 E2M1 경계 `0.25,0.75,1.25,1.75,2.5,3.5,5`에서 크기는 각각 `0,1,1,2,2,4,4`다. 이 모델은 1.0이라는 전역값을 그대로 쓴다. `N:845-853`의 별도 행별 `2688/amax` 경로, BF16 입력 그대로의 W4A16 경로로 바꾸면 수치가 달라진다. FP32 누산 후 BF16 출력이 구현 기준이다. 연산 재결합, 역수 근사, Tensor Core 누산 순서는 실제 비교 대상과 고정한다.

**MXFP8** — 각 입력 행에서 연속 32개씩 다시 양자화한다. `down_proj`는 SwiGLU의 곱, `lm_head`는 최종 norm의 출력이 입력이다. `X:40-71,158-177,284-310,329-337`, `K/mxfp8/flashinfer.py:95-116,124-158`, `FI/kernels/mxfp8_quantize.py:376-383,1168-1183`, `FI/quantization_cute_dsl_utils.py:42,159-196,209-233,294-325`.

```text
m   = max_i(abs(x_i))                           # 32 consecutive inputs
rho = fl(m * fl(1/448))
b_x = 0 if rho <= 2^-127 else min(254,127+ceil(log2(rho)))
d_x = S8(b_x)
q_i = R8(clamp(fl(x_i * inv_x),-448,448))
x̂_i = q_i * d_x
Y_r = Σ_blocks [d_x * S8(b_w[r,block]) * Σ_i(q_i * F8(w_ri))]
```

- 일상적인 지수에서 `inv_x=2^(127-b_x)`. 실제 `X:303-310`은 FlashInfer가 있으면 `backend="cute-dsl"`을 호출한다. 이 경로의 지수는 FP32 `rho`의 biased exponent에 mantissa가 0이 아니면 1을 더한 후 254로 포화한다. `rho≤2^-127`이면 0이다. 역수는 **`b_x==0`이면 0**, 그 외에는 `float_from_bits((254-b_x)<<23)`다. 따라서 254에서도 역수 비트가 0이다. 이 특례는 활성 인코더에만 해당한다. 디스크의 UE8M0 코드 0은 여전히 `2^-127`이다.
- `X:58-71`의 순수 PyTorch 참조는 `b_x=clamp(ceil(log2(max(m,2^-126)/448))+127,0,254)`와 `x/d_x`를 쓴다. 극소값이나 반올림 경계에서는 비교하려는 구현과 같은 경로를 고정한다. 블록마다 `b_w`와 `b_x`를 따로 사용하며 별도 `alpha`는 없다. V projection은 BF16 입력과 BF16 가중치를 사용한다.

### 2.3 실물 바이트와 고정 시험값

모두 샤드 1의 **파일 절대 주소**다. 행 0의 첫 블록을 읽었다. 왼쪽부터 파일 순서의 hex다. 전역 계수는 little-endian FP32, `input_scale`이 있는 행은 해당 주소에서 모두 `0000803f`다. 마지막 열은 §2.1의 순서로 복원한 첫 4개의 float32를 little-endian 바이트로 이어 붙인 값이다. 음의 0까지 비교한다.

| 모듈 | `weight` 주소 / 8 B | `weight_scale` 주소 / 1 B / 수치 | `weight_scale_2` 주소 / 4 B | `input_scale` 주소 | 복원 FP32 16 B |
|---|---|---|---|---:|---|
| `B.embed_tokens` | 2435376908 / `4539b3881154f49d` | 1369045772 / `5b` / 22 | 26056 / `5655953a` | — | `00009a3d56554d3d56554dbc00001a3d` |
| `L0.self_attn.q_proj` | 3272967948 / `68440f0cbf231495` | 1606132492 / `59` / 18 | 26104 / `dcb66d3b` | 26100 | `00000080dcb6853edcb6053edcb6053e` |
| `L0.self_attn.k_proj` | 3258484492 / `5ea8560fabeea0a4` | 1604322060 / `60` / 32 | 26088 / `2549d23a` | 26084 | `254952bedcb61d3e00000080254952bd` |
| `L0.self_attn.gate_proj` | 3244853004 / `116ec5e74bcd0466` | 1602618124 / `58` / 16 | 26080 / `1986a13b` | 26076 | `1986213d1986213d1986a1be1986a13e` |
| `L0.self_attn.o_proj` | 3259336460 / `f86b439dd9a5cf47` | 1604428556 / `4c` / 6 | 26096 / `b76d1b39` | 26092 | `000000806edbaebb6edbaeba9224693b` |
| `L0.mlp.gate_proj` | 3111945996 / `a943a2a983f5b00b` | 1586004748 / `59` / 18 | 26064 / `0cc34039` | 26060 | `6edbd8ba6edb58bb92a4a23b6edbd83b` |
| `L0.mlp.up_proj` | 3178399500 / `efd463327dbc6d64` | 1594311436 / `5f` / 30 | 26072 / `0cc34039` | 26068 | `248907bddbb6b4bcdbb6343c248987bc` |

- 임베딩의 `45 39`는 코드 `[5,4,9,3]`, 값 `[3,2,-0.5,1.5]`이다. `s=22`, `g=0.0011393229942768812`이므로 첫 두 결과는 `0.0751953125`, `0.0501302108168602`다. BOS 행의 주소는 `3100976908` / `1452245772`, 첫 8 B는 `d953b5994b5c1f4b`, 첫 scale은 `44`다. norm 직전 BF16 첫 8개는 `e0ba28bca83b283c283ca8bbe0bae0ba`다.
- `L0.self_attn.v_proj.weight`의 주소는 `79628`이다. `ac3d773e14beea3e`를 BF16으로 읽으면 `[0.083984375, 0.2412109375, -0.14453125, 0.45703125]`다. 대응 scale은 없다. V의 첫 32값을 **양자화 유닛 테스트 입력**으로 재사용하면 앞 16개의 NVFP4 scale은 `20`(0.125), packed 값은 `416aa2ff4e14623c`다. 32개 MXFP8 scale은 `77`(십진 119)이다. 실제 V 경로는 이 재양자화를 생략한다.

| 모듈 | `weight` 주소 / E4M3FN 32 B | `weight_scale_inv` 주소 / 1 B / 실제 계수 | 앞 두 복원값 |
|---|---|---|---|
| `L0.mlp.down_proj` | 1453097740 / `ef6ce0e5676cf46b5a6e6de66be8dceeea6dd76d295af962cfee426af2eaf8ea` | 3107792652 / `6f` / 2⁻¹⁶ | −0.0018310546875, 0.00146484375 |
| `lm_head` | 24214284 / `e374ee6c6860f5ddc570e9ddcf3cf1ec7c7469e7ea6170f1e1eff67769df6f72` | 2393350924 / `74` / 2⁻¹¹ | −0.021484375, 0.09375 |

### 2.4 재현 가능한 CPU 검사

CT211에서 아래 환경으로 `"$PY" -B -`에 Python 블록을 표준 입력으로 전달한다. 파일 생성이나 모델 로드는 필요 없다. NumPy 2.3.5와 ml_dtypes 0.7.0을 사용했다. 첫 검사는 명세로부터 예상 키·형상·dtype을 독립 생성한다. 두 번째는 블록을 비트식과 타입 라이브러리로 각각 디코딩한다. 모든 weight의 시작에서 NVFP4 16개, MXFP8 32개, BF16 16개씩을 비교한다. SHA-256의 입력은 정렬된 모듈명 UTF-8 + NUL + 해당 결과의 FP32 바이트를 차례로 연결한 값이다. 별도로 BOS 6,656개의 BF16 바이트를 검사한다. 마지막 검사는 §3.4의 Q/K 배치 대조다.

```bash
export CUDA_VISIBLE_DEVICES=""
source /etc/profile.d/barbatos-rust-cuda.sh
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/hdd/tools/vllm-qwen4/.venv/bin/python
```

```python
from pathlib import Path
from collections import Counter
from hashlib import sha256
from math import prod
import json, os, struct
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import ml_dtypes as ml

A = Path("/hdd/model/Muse-Glimmer-NVFP4")
def unique(items):
    d = dict(items)
    assert len(d) == len(items)
    return d
def load(path):
    return json.loads((A/path).read_bytes(), object_pairs_hook=unique)

idx = load("model.safetensors.index.json")
cfg = load("config.json")
tc = cfg["text_config"]
qc = load("hf_quant_config.json")["quantization"]
assert cfg["architectures"] == ["MuseGlimmerForConditionalGeneration"]
assert {key:tc[key] for key in ("num_hidden_layers","hidden_size","intermediate_size",
        "num_attention_heads","num_key_value_heads","head_dim","vocab_size")} == dict(
        num_hidden_layers=52,hidden_size=6656,intermediate_size=19968,
        num_attention_heads=32,num_key_value_heads=2,head_dim=128,vocab_size=202048)
assert [tc[k] for k in ("rms_norm_eps","post_norm_eps","qk_scale_factor",
        "output_multiplier","final_logit_softcapping","sliding_window",
        "max_position_embeddings")] == [1e-5,1e-8,3.87,0.19611613513818404,20.,2048,131072]
assert qc == cfg["quantization_config"]
assert qc["quant_algo"] == "MIXED_PRECISION" and qc["ignore"] == qc["exclude_modules"] == []
assert tc["layer_rope_theta"] == ([500000.0]*3+[0])*13
assert tc["layer_types"] == (["sliding_attention"]*3 + ["full_attention"])*13
B = "model.language_model."
E = B + "embed_tokens"
def L(i):
    return B + f"layers.{i}."
nv = {E: (202048,6656)}
mx = {"lm_head": (202048,6656)}
bf = {B+"norm": (6656,)}
for i in range(52):
    p = L(i)
    for name, n, k in [("q",4096,6656),("k",256,6656),("gate",4096,6656),("o",6656,4096)]:
        nv[p+f"self_attn.{name}_proj"] = (n,k)
    for name in ("gate","up"):
        nv[p+f"mlp.{name}_proj"] = (19968,6656)
    mx[p+"mlp.down_proj"] = (6656,19968)
    bf[p+"self_attn.v_proj"] = (256,6656)
    for name in ("input","post_attention","pre_feedforward","post_feedforward"):
        bf[p+name+"_layernorm"] = (6656,)

def alias(p):
    return p.replace(B,"model.").replace(".self_attn.gate_proj",".self_attn.output_gate_proj")
qm = {alias(p): dict(quant_algo="NVFP4",group_size=16) for p in nv}
qm.update({alias(p): dict(quant_algo="MXFP8") for p in mx})
assert len(qm) == 366 and qm == qc["quantized_layers"]
expected = {p+".weight": ("BF16",shape) for p,shape in bf.items()}
for p,(n,k) in nv.items():
    expected[p+".weight"] = ("U8",(n,k//2))
    expected[p+".weight_scale"] = ("F8_E4M3",(n,k//16))
    expected[p+".weight_scale_2"] = ("F32",())
    if p != E:
        expected[p+".input_scale"] = ("F32",())
for p,(n,k) in mx.items():
    expected[p+".weight"] = ("F8_E4M3",(n,k))
    expected[p+".weight_scale_inv"] = ("U8",(n,k//32))

loc, sizes = {}, Counter()
files = sorted(A.glob("*.safetensors"))
assert len(files) == 5
header_hashes = [
    "0354f0fa4ea8896a53b14782b1b889214537479575a8c940526d207c13120a75",
    "531e25ecfc5215b706edc59699d7db6e6de4a0f3159be2645f5c1bf04a4b6b2b",
    "5be6c771e077d232eadb17f0da148b54b55cba22a16da32fb82d5bc62e5d17ec",
    "5c9c9073b0a597dabc17c011b55bfca3ad260e77fe6646e87841429c54ba7748",
    "040b4e9ba5f66a88e08442fa1e05b52b55b6e787e21af55ded2bcf0ac6623d70",
]
for f,hh in zip(files,header_hashes,strict=True):
    with f.open("rb") as stream:
        h, = struct.unpack("<Q",stream.read(8))
        raw = stream.read(h)
    assert sha256(raw).hexdigest() == hh
    d = json.loads(raw,object_pairs_hook=unique)
    assert d.pop("__metadata__") == {"format":"pt"}
    last = 0
    for name,t in sorted(d.items(),key=lambda kv: kv[1]["data_offsets"]):
        assert name not in loc and idx["weight_map"][name] == f.name
        dt,shape = expected[name]
        assert (t["dtype"],tuple(t["shape"])) == (dt,shape)
        lo,hi = t["data_offsets"]
        size = prod(shape)*{"BF16":2,"U8":1,"F8_E4M3":1,"F32":4}[dt]
        assert lo == last and hi-lo == size
        loc[name] = (f,8+h+lo,size)
        sizes[dt] += size
        last = hi
    assert 8+h+last == f.stat().st_size
    print(f.name,len(d),h,last,sha256(raw).hexdigest())
assert loc.keys() == idx["weight_map"].keys() == expected.keys()
assert len(loc) == 1618 and sizes.total() == idx["metadata"]["total_size"] == 19667683780

def read(key,n,off=0):
    f,pos,size = loc[key]
    assert 0 <= off <= size-n
    with f.open("rb") as s:
        s.seek(pos+off)
        data = s.read(n)
    assert len(data) == n
    return data
def scalar(key):
    return struct.unpack("<f",read(key,4))[0]
g = {p: scalar(p+".weight_scale_2") for p in nv}
assert all(0 < v < float("inf") for v in g.values())
assert all(scalar(p+".input_scale") == 1 for p in nv if p != E)
assert all(g[L(i)+"mlp.gate_proj"] == g[L(i)+"mlp.up_proj"] for i in range(52))
assert [i for i in range(52) if g[L(i)+"self_attn.q_proj"] == g[L(i)+"self_attn.k_proj"]] == [32]
assert all(g[L(i)+"self_attn.q_proj"] != g[L(i)+"self_attn.gate_proj"] for i in range(52))
assert len([k for k in loc if k.endswith(".weight")]) == 627
assert sum(p.stat().st_size for p in files) == 19667887348
rep = sum(n for key,(_,_,n) in loc.items() if len(expected[key][1]) < 2)
assert rep == 2784708 and (sizes.total()+rep)//2 == 9835234244
print(len(loc),sizes,min(g.values()),max(g.values()))

def u8(data):
    return np.frombuffer(data,np.uint8)
def e4(x):
    e,m = (x>>3)&15, x&7
    assert (x&127) != 127
    return (-1. if x&128 else 1.)*(m/512 if not e else (1+m/8)*2.**(e-7))
def same(a,b):
    assert np.isfinite(a).all() and a.astype("<f4").tobytes() == b.astype("<f4").tobytes()
lut = [0.,.5,1.,1.5,2.,3.,4.,6.]
def nvrow(p,row,count):
    k = nv[p][1]
    raw = read(p+".weight",count//2,row*(k//2))
    sf = read(p+".weight_scale",count//16,row*(k//16))
    code = [(b>>shift)&15 for b in raw for shift in (0,4)]
    v = np.array([(-1 if c&8 else 1)*lut[c&7] for c in code],np.float32)
    s = np.array([e4(b) for b in sf],np.float32)*np.float32(g[p])
    y = v*s.repeat(16)
    a = u8(raw)
    n = np.stack([a&15,a>>4],axis=1).ravel()
    assert np.array_equal(n[::2] | (n[1::2]<<4),a)
    w = n.view(ml.float4_e2m1fn).astype(np.float32)
    z = u8(sf).view(ml.float8_e4m3fn).astype(np.float32)*np.float32(g[p])
    same(y,w*z.repeat(16))
    return y
def mxrow(p,row,count):
    k = mx[p][1]
    raw = read(p+".weight",count,row*k)
    sf = read(p+".weight_scale_inv",count//32,row*(k//32))
    assert max(sf) < 255
    y = np.array([e4(b)*2.**(sf[j//32]-127) for j,b in enumerate(raw)],np.float32)
    w = u8(raw).view(ml.float8_e4m3fn).astype(np.float32)
    z = u8(sf).view(ml.float8_e8m0fnu).astype(np.float32)
    same(y,w*z.repeat(32))
    return y
def bfrow(p):
    raw = read(p+".weight",32)
    y = np.frombuffer(raw,"<u2").astype("<u4") << 16
    y = y.view("<f4")
    same(y,np.frombuffer(raw,ml.bfloat16).astype(np.float32))
    return y

digest = sha256()
for p in sorted(nv.keys() | mx.keys() | bf.keys()):
    y = nvrow(p,0,16) if p in nv else mxrow(p,0,32) if p in mx else bfrow(p)
    digest.update(p.encode()+b"\0"+y.astype("<f4").tobytes())
bos = nvrow(E,200000,6656).astype(ml.bfloat16)
print(digest.hexdigest(),sha256(bos.tobytes()).hexdigest())
assert digest.hexdigest() == "a4a88b4cf3959026c6385122fd6c984b4a5e119210bbdd3c30edef8f5f491695"
assert sha256(bos.tobytes()).hexdigest() == "c4c098910a1fa51626c96ca3e812a0bc4a0d19a168b01e3b7b39ca274d6eaf6f"

# BF16 V에서 가져온 고정 시험 벡터
x = np.frombuffer(read(L(0)+"self_attn.v_proj.weight",64),ml.bfloat16).astype(np.float32)
a = np.float32(scalar(L(0)+"self_attn.q_proj.input_scale"))
s = np.float32(max(abs(x[:16]))*np.float32(1/6)/a).astype(ml.float8_e4m3fn)
q = np.clip(x[:16]/(a*np.float32(s)),-6,6).astype(ml.float4_e2m1fn).view("u1")
b = np.float32(max(abs(x))*np.float32(1/448))
e = max(0,min(254,127+int(np.ceil(np.log2(b)))))
z = np.ldexp(x,127-e).astype(ml.float8_e4m3fn)
assert s.tobytes().hex() == "20"
assert (q[::2]|(q[1::2]<<4)).tobytes().hex() == "416aa2ff4e14623c"
assert e == 119 and z.tobytes().hex() == "5b67e16f60e1f3f4f068695c5f71e76476dfe85e60ee716be2e27166fb6f6862"

def head(p,h):
    def sub(s,cols):
        return u8(read(p+s,128*cols,h*128*cols)).reshape(128,cols)
    a = sub(".weight",3328)
    codes = np.stack((a&15,a>>4),axis=-1).reshape(128,416,16)
    w = codes.view(ml.float4_e2m1fn).astype(np.float64)
    sf = sub(".weight_scale",416).view(ml.float8_e4m3fn).astype(np.float64)
    x = (w*sf[...,None]).reshape(128,6656)
    return x/np.linalg.norm(x,axis=1,keepdims=True)

def score(i):
    b = L(i)+"self_attn."
    q = np.stack([head(b+"q_proj",r*16) for r in (0,1)])
    k = np.stack([head(b+"k_proj",r) for r in (0,1)])
    def pair(d):
        t = np.arange(128).reshape(-1,2,d)
        u,v = t[:,0].ravel(),t[:,1].ravel()
        a = (q[:,u]*k[:,v]).sum(-1)
        c = (q[:,v]*k[:,u]).sum(-1)
        return -2*(a*c).sum()/(a*a+c*c).sum()
    return pair(64),pair(1)
scores = np.array([score(i) for i in range(52)])
for mask in (np.arange(52)%4!=3,np.arange(52)%4==3):
    z = scores[mask]
    print(len(z),z.mean(0),int((z[:,0]>z[:,1]).sum()))
assert (scores[np.arange(52)%4!=3,0] > scores[np.arange(52)%4!=3,1]).all()

# Check rotation conventions with actual row coordinates and different positions.
q,k = (head(L(0)+"self_attn."+s+"_proj",0)[:,0] for s in ("q","k"))
def inter(x):
    return x.reshape(2,64).T.ravel()
def rot(x,t,step):
    u,v = (x.reshape(2,64) if step == 64 else x.reshape(64,2).T)
    f = t*500000.**(-np.arange(64)/64.)
    y = np.r_[u*np.cos(f)-v*np.sin(f),v*np.cos(f)+u*np.sin(f)]
    return y if step == 64 else inter(y)
d = rot(q,17,64) @ rot(k,3,64)
alt = rot(inter(q),17,1) @ rot(inter(k),3,1)
wrong = rot(q,17,1) @ rot(k,3,1)
print(d,alt,wrong)
assert abs(d+0.00028323166675220423) < 1e-15
assert abs(d-alt) < 1e-15 and abs(d-wrong) > 1e-8
```

## 3. 52층 텍스트 정방향

### 3.1 차원과 정밀도

`C:2-22,130-147`, `HC:80-108,115-159`, `F:884-910`, `T:271-299`. 배치와 위치를 묶은 현재 행 수를 `Tn`이라 쓴다. 어텐션은 각 요청의 과거만 참조한다.

| 기호 | 값 | 뜻 |
|---|---:|---|
| H | 6,656 | 텍스트 residual 폭 |
| D | 128 | 각 head 차원, `128 ≠ 6656/32` |
| Q / KV | 32 / 2 | GQA, KV 하나당 연속 Q 16개 |
| QD / KVD | 4,096 / 256 | Q·어텐션 게이트·O 입력 폭 / K·V 폭 |
| Iff | 19,968 | MLP의 gate와 up 각각의 출력 폭 |
| vocab / 최대 길이 | 202,048 / 131,072 | 임베딩과 독립 헤드의 행 수 / 프롬프트와 출력 합계 |

`Lin4(P,x)`와 `Lin8(P,x)`는 §2.2의 알고리즘으로 입력을 양자화하고 projection `P`를 적용한다. `LinB`는 BF16 선형층이다. bias는 전부 없고 추론 시 dropout은 0이다. 아래는 전역 행렬식이며 TP=2의 두 row-parallel 연산은 §4의 부분합과 SUM까지 끝낸 결과를 뜻한다. 기준 구현은 GEMM FP32 누산, 반환값·잔차·KV는 BF16이다. HF eager의 연산 경계와 vLLM의 fused 경로는 반올림 위치가 다를 수 있다. golden을 비교할 때 backend, TP 수, cast 위치를 함께 기록한다.

### 3.2 세 가지 norm과 임베딩

`D_x`는 벡터의 마지막 차원, `f=x.float()`, `v=mean(f²,axis=-1,keepdim=True)`다. 평균값 자체를 빼는 과정은 없다. 가중치는 FP32로 승격해 곱하고 마지막에 원래 dtype으로 돌린다.

```text
R(x,eps)     = B16(f * pow(v + eps, -0.5))
Cen(x,w,eps) = B16((f * rsqrt(v + eps)) * (1 + float32(w)))
Last(x,w)    = B16((f * pow(v + 1e-5, -0.5)) * float32(w))
h[0,p]       = R(E[id[p],:], 1e-5)
```

| 위치 | D_x | eps | γ | 근거 |
|---|---:|---:|---|---|
| `embed_norm` | 6656 | 1e-5 | 1, weight 없음 | `T:88-106,415-423,438-440,468-469`, `F:1060-1068,1085-1086` |
| Q/K 각각 head별 `qk_norm` | 128 | 1e-5 | 1, weight 없음 | `T:298-299,313-318`, `F:908-910,973-979` |
| `input_layernorm`, `pre_feedforward_layernorm` | 6656 | 1e-5 | 1+w | `T:109-123,357-360`, `F:1016-1027` |
| `post_attention_layernorm`, `post_feedforward_layernorm` | 6656 | 1e-8 | 1+w | `T:357-360,385-392`, `M/layers/layernorm.py:146-170` |
| `B.norm` | 6656 | 1e-5 | w | `T:88-106,444,506`, `F:1077-1080,1120` |

임베딩에 `sqrt(H)`나 `output_multiplier`를 곱하지 않는다. `inputs_embeds` 경로는 이미 입력 벡터를 받은 경우 lookup과 `embed_norm`을 건너뛴다(`F:1095-1100`, `T:465-469`). HF 상위 래퍼는 ID 200092와 200091을 lookup 전에 0으로 치환한 다음 필요시 시각 특징으로 교체한다(`T:892-893,995-999,1012-1038`, `C:6,150`, `F:1278-1284`). 이 두 placeholder는 텍스트 입력 검증 시 별도로 구분한다. 순수 텍스트에서는 일반 ID로 lookup한 결과가 `inputs_embeds`로 한 번 전달된다. `T:97-106`의 `pow`와 `T:115-123`의 `rsqrt`를 구별한다. 최종 norm의 저장 dtype은 BF16이며 `F:1078-1080`은 이를 FP32 norm 파라미터에 로드할 수 있다. §4의 엔진 예산은 BF16을 보관하고 읽을 때 승격한다.

### 3.3 층 i의 투영과 Q/K 정규화

다음 식을 `i=0..51`에 같은 순서로 적용한다. `A_i=L{i}.self_attn`, `M_i=L{i}.mlp`, `h=h[i,p]`다. `F:912-936,965-991,1035-1040`와 `T:281-299,310-326,344-346,372-386` 두 경로 모두 게이트에 들어가는 값은 첫 pre-norm의 결과 `u`다.

```text
u  = Cen(h, input_layernorm.weight, 1e-5)
q0 = reshape(Lin4(A_i.q_proj,    u), [32,128])
k0 = reshape(Lin4(A_i.k_proj,    u), [ 2,128])
v  = reshape(LinB(A_i.v_proj,    u), [ 2,128])
g  =         Lin4(A_i.gate_proj, u)                # [4096]
q1 = B16(R(q0,1e-5) * 3.87)
k1 =     R(k0,1e-5)
(q,k) = rotate_i(q1,k1,p)
```

각 투영은 `u`에서 독립적으로 시작한다. Q/K/gate에 쓰는 `u`의 NVFP4 표현 하나를 공유할 수 있다. V는 `u`의 원래 BF16 값을 읽는다. 배율 `3.87`은 Q만, **head별 RMSNorm 반환 직후, RoPE 직전**이다. K에는 곱하지 않는다. `F:978-979`는 Q,K를 V dtype에 맞춘다. attention score의 `1/sqrt(128)`은 §3.5에서 별도로 적용한다. 실수식에서만 두 계수의 곱이 `0.34206290539899237`이다. 둘을 미리 합치면 BF16 반올림 위치가 바뀐다.

### 3.4 RoPE, NoPE와 RadixArk 행 순서

`C:22-75,76-129,140-144` 두 배열을 모두 전개해 확인했다. `F:905-906,938-963,981-984`와 `T:474-500`은 theta의 참·거짓과 layer type을 각각 검사한다.

| i | 층 수 | `layer_rope_theta[i]` | `layer_types[i]` | `rotate_i` |
|---|---:|---:|---|---|
| `4a,4a+1,4a+2`, `a=0..12` | 39 | 500000.0 | `sliding_attention` | NeoX, D 전체 |
| `3,7,11,15,19,23,27,31,35,39,43,47,51` | 13 | 0 | `full_attention` | 항등, NoPE |

절대 위치 `p=past_seen_tokens+offset`를 쓴다. SWA의 물리적 슬롯 번호를 위치로 쓰지 않는다. `j=0..63`에서 `inv[j]=1/(500000.0^(2j/128))`, `φ=p*inv[j]`다. HF는 FP32로 위상을 만들고 `[φ,φ]`를 이어 붙여 cos/sin을 계산한 뒤 입력 dtype으로 cast한다. `rope_type=default`, `attention_scaling=1`이다. Q와 K의 각 head `x`에 다음 두 성분을 동시에 대입한다. `T:145-188,191-195,217-221,320-326`.

```text
(x'[j],x'[j+64]) = (x[j]*cosφ - x[j+64]*sinφ,
                    x[j+64]*cosφ + x[j]*sinφ)
```

**로더 규칙** — `muse_glimmer.py:17-23`(`F`)에서 `convert_muse_glimmer_weights_to_hf.py`의 `_permute_for_rope`는 native 인접 쌍의 행 `(2j,2j+1)`을 HF 행 `(j,j+64)`로 옮긴다. `F:943-945`는 `is_neox_style=True`, `T:191-195`는 `rotate_half`다. 이 파일은 **읽은 출력 행 순서를 보존한 채 (j,j+64)를 회전**한다. HF 변환을 다시 적용하지 않는다. 인접쌍 연산자에 맞춰 별도로 repack해야 한다면 그 역변환 `dst[2j]=src[j], dst[2j+1]=src[j+64]`를 각 Q/K head의 `weight`와 `weight_scale` **행 전체**에 한 번씩 적용한다. 입력 열의 nibble 순서, V, gate, O는 건드리지 않는다. NoPE에는 변환이 필요 없다.

**실물 대조** — 헤더는 `format=pt`만 제공한다. `A/README.md:30-34`가 지목하는 양자화 변환기는 `convert_fp_awq_to_hf.py`다. 구체적인 변환 이력은 이 메타데이터만으로 판정할 수 없다. 그래서 코드 계약에 더해 §2.4로 이 사본의 행을 직접 검사했다.

| 층 0, head 0 | 행 0 | 행 64, NeoX 짝 | 행 1, 인접 행 |
|---|---|---|---|
| Q 첫 8 B / scale | `68440f0cbf231495 / 59` | `356fa68e90e6bfd9 / 56` | `14a64bd6df9a1864 / 58` |
| K 첫 8 B / scale | `5ea8560fabeea0a4 / 60` | `80209823a9f112c9 / 63` | `d3580a411a6bc67c / 60` |

- 층마다 `(Q head 0,K head 0)`, `(Q head 16,K head 1)`에서 각 128행의 6,656열을 복원하고 행마다 L2 길이를 1로 만든다. 양의 공통 `g`는 정규화에서 소거된다. 두 후보 쌍 `(u,v)`에 대해 `a=dot(Q_u,K_v)`, `c=dot(Q_v,K_u)`를 계산한다. 회전의 두 교차항에 반대 부호가 나타나는 정도를 `−2Σac/Σ(a²+c²)`로 비교한다. 합은 두 head 쌍의 총 128개 좌표 쌍, 표는 층별 점수의 평균이다.
- 각도에 따른 부호 구조를 확인하는 **통계 검사**다. sliding 층 39개 모두 half-split 쪽이 높았다. 대조군인 NoPE는 같은 경향을 보이지 않았다. 이 검사는 원본 native 가중치와의 바이트 비교를 대체하지 않는다.

| 층 | half-split | 인접 | half-split 점수가 높은 층 |
|---|---:|---:|---:|
| sliding | 0.15025649 | −0.31798362 | 39/39 |
| full | −0.41739473 | −0.38320218 | 5/13 |

§2.4 끝의 결정적 단위 검사는 위 방식으로 행을 정규화한 층 0, head 0의 열 0을 벡터로 사용한다. Q 위치 17, K 위치 3에서 FP64 회전 후 내적은 `−0.00028323166675220423`이다. 양쪽을 interleave하고 인접 회전해도 절대차가 `10^-15` 미만이다. 파일 순서에 인접 회전을 바로 쓰면 `−0.0006966379785490558`가 나온다. 위치가 같은 두 토큰만 쓰면 직교 회전이 내적에서 상쇄되어 이 실수를 놓친다.

### 3.5 KV, 마스크, GQA와 출력 게이트

`T:224-233,236-258,313-346,479-503`, `F:886-910,951-991`. `P/transformers/masking_utils.py:78,90-99,132-136`은 `j≤p`와 `j>p−2048`을 동시에 적용한다. `V/v1/attention/backends/flash_attn.py:1222-1227`의 decoder용 `(left,right)=(2047,0)`과 같다.

1. 캐시에 현재 **정규화 및 필요한 회전이 끝난 K**와 **V 투영 결과**를 넣는다. V에 norm·RoPE를 적용하지 않는다. 각 rank는 자기 KV head 한 개만 저장한다.
2. 유효 key 위치 `J_i(p)`는 full에서 `[0,p+1)`, sliding에서 `[max(0,p−2047),p+1)`다. 여기에 해당 요청의 유효 토큰 마스크를 교차한다. `p=2047`에서 `0..2047`, `p=2048`에서 `1..2048`, `p=131071`에서 `129024..131071`이다. 현재 토큰도 2,048개 한도에 포함한다.
3. HF의 `DynamicSlidingWindowLayer`는 과거와 이번 chunk를 이어 반환하고 기본적으로 다음 호출용 과거 **2,047**개만 보존한다(`P/transformers/cache_utils.py:239-249`). 엔진은 현재 토큰 포함 2,048칸 ring을 쓸 수 있다. 여러 토큰을 한꺼번에 처리할 때는 앞선 query가 읽어야 할 과거 K/V가 덮이지 않게 이전 2,047개와 새 chunk를 함께 참조한 뒤 commit한다.
4. Q head `h_q`가 읽는 KV head는 `r=floor(h_q/16)`다. `repeat_kv`는 이 인덱싱의 수학적 표현이다. 각 head의 길이 128 벡터에 대해 다음을 계산한다.

```text
score[h_q,p,j] = dot(q[h_q,p], K[r,j]) * (128 ** -0.5)
                  + (0 if j in J_i(p) else -∞)
prob = softmax(score, dim=j, dtype=FP32).to(q.dtype)
z[h_q,p] = Σ_j prob[h_q,p,j] * V[r,j]
zflat = concat(z[0,p], ..., z[31,p])                   # 4096
gated = zflat ⊙ sigmoid(g)                             # g = gate_proj(u)
a = Lin4(A_i.o_proj, gated)                            # 4096 → 6656
h_att = h + Cen(a, post_attention_layernorm.weight, 1e-8)
```

`T:249-256`의 eager 경로는 matmul 반환 → scale → mask → FP32 softmax → query dtype → V matmul 순이다. FA의 online softmax와 동일한 반올림을 보장하지 않는다. 어텐션 score에는 softcap이 없다(`F:960`). 게이트는 head의 **각 성분마다** 하나씩 총 4,096개다. `g`는 입력 `u`에서 구하고 sigmoid는 어텐션 결과에 곱한다. 그 곱을 O용 NVFP4로 양자화한다. O의 TP SUM이 끝난 뒤 post-norm을 거쳐 residual에 더한다.

### 3.6 SwiGLU와 두 번째 잔차

`F:836-871,1009-1047`, `T:129-142,350-394`, `M/layers/activation.py:116-120,140-144`. `mlp.gate_proj`와 `mlp.up_proj`의 순서는 `[gate,up]`이다. 각 pre/post norm은 자기 weight를 쓴다.

```text
t = Cen(h_att, pre_feedforward_layernorm.weight, 1e-5)
b = Lin4(M_i.gate_proj, t)                            # 19968
c = Lin4(M_i.up_proj,   t)                            # 19968
s = SiLU(b) ⊙ c                                       # SiLU(b) = b ⊙ sigmoid(b)
m = Lin8(M_i.down_proj, s)                            # 19968 → 6656
h[i+1,p] = h_att + Cen(m, post_feedforward_layernorm.weight, 1e-8)
```

`s`를 만든 다음 MXFP8로 인코딩한다. down의 두 부분합을 합산하기 전에는 post-norm을 적용할 수 없다. 잔차 두 곳의 덧셈은 BF16 반환 경계다. vLLM의 층 진입 시 `residual = hidden_states`로 갱신되므로 이전 층의 residual을 추가로 누적하지 않는다(`F:1035-1047,1108-1120`).

### 3.7 최종 norm, 독립 헤드와 logit

`C:16,135,145`, `F:1077-1080,1120,1266-1274,1362-1370`, `T:444,506,1045-1057,1157-1166`, `H/modular_muse_glimmer.py:1142-1147`. 마지막 사용 위치를 선택한 뒤 `lm_head`를 적용한다. `tie_word_embeddings=false`이며 실제 두 행렬은 타입도 다르다.

```text
h_final = Last(h[52,p], B.norm.weight)
raw     = Lin8(lm_head, h_final)                       # 202048
scaled  = raw * 0.19611613513818404                    # 1/sqrt(26)
logits  = 20.0 * tanh(scaled / 20.0)
```

**배율을 먼저 곱하고 그 뒤 softcap**한다. `muse_glimmer.py:1366-1369`(`F`), `modeling_muse_glimmer.py:1163-1166`(`T`) 모두 같은 순서다. 실수식에서 `raw=100`이면 `15.0663432936`, 순서를 바꾸면 `3.9219665726`이다. 각 연산 반환을 BF16으로 둔 예에서는 `19.625 → 0.98046875 → 0.75390625 → 15.0625`다. 이 두 소스에는 명시적 `raw.float()`가 없다. 헤드가 반환한 dtype과 각 중간 cast를 일치시켜야 한다. `M/layers/logits_processor.py:69-96,98-124,145-160,184-203`의 일반 옵션은 내부에서 cap 뒤 scale을 적용하므로 이 두 옵션으로 대신 설정하지 않는다. `F:1272-1274`는 기본 processor를 만들고 두 연산을 직접 수행한다.

## 4. CT211 TP=2 분할·메모리·디코드·절전

### 4.1 rank별 행렬과 바이트

`SS:3-8`, `HW:7-17,39-44`, `HC:98-108`, `F:846-859,886-936,1060-1068,1266-1274`, `T:1045-1055`. rank 0은 GPU 0, rank 1은 GPU 1이다. 행렬은 `[출력 N,입력 K]`다. column-parallel은 N행, row-parallel은 K열을 나눈다. 모든 토큰의 residual과 norm은 두 rank에 복제한다.

| 축 | GPU 0 | GPU 1 | rank당 크기 |
|---|---|---|---:|
| Q head / gate head | `[0,16)` | `[16,32)` | 16 |
| K와 V head | `[0,1)` | `[1,2)` | **1, KV 복제 0** |
| Q·gate 출력, O 입력 | `[0,2048)` | `[2048,4096)` | 2,048 |
| K·V 출력 | `[0,128)` | `[128,256)` | 128 |
| gate·up 출력, down 입력 | `[0,9984)` | `[9984,19968)` | 9,984 |
| 임베딩·헤드 vocab 행 | `[0,101024)` | `[101024,202048)` | 101,024 |
| residual·norm | `[0,6656)` | `[0,6656)` | 6,656 |

다음은 **각 GPU의 동일한 원본 정밀도** 기준이다. 모든 2차원 scale을 대응 축에 맞춰 자르고 0차원 스칼라는 복제한다. 아래 수치는 헤더·정렬 패딩·임시 버퍼를 제외하며, `×2`가 붙은 행은 두 projection 각각의 개당 크기를 적고 합계에는 둘 다 넣었다.

| 모듈 | 로컬 논리 shape | 로컬 저장 weight / 블록 scale | 개당 B | 개수 | rank 총 B |
|---|---|---|---:|---:|---:|
| embed | `[101024,6656]` | `[101024,3328] / [101024,416]` | 378,233,860 | 1 | 378,233,860 |
| Q, attention gate ×2 | `[2048,6656]` | `[2048,3328] / [2048,416]` | 7,667,720 | 104 | 797,442,880 |
| K | `[128,6656]` | `[128,3328] / [128,416]` | 479,240 | 52 | 24,920,480 |
| V | `[128,6656]` | BF16 | 1,703,936 | 52 | 88,604,672 |
| O | `[6656,2048]` | `[6656,1024] / [6656,128]` | 7,667,720 | 52 | 398,721,440 |
| MLP gate, up ×2 | `[9984,6656]` | `[9984,3328] / [9984,416]` | 37,380,104 | 104 | 3,887,530,816 |
| down | `[6656,9984]` | `[6656,9984] / [6656,312]` | 68,530,176 | 52 | 3,563,569,152 |
| 네 norm 한 세트 | `4×[6656]` | BF16 | 53,248 | 52 | 2,768,896 |
| final norm | `[6656]` | BF16 | 13,312 | 1 | 13,312 |
| lm_head | `[101024,6656]` | `[101024,6656] / [101024,208]` | 693,428,736 | 1 | 693,428,736 |
| **합계** | | | | | **9,835,234,244** |

- 한 층은 rank당 168,529,968 B다. 복제하는 `R=209×6656×2+625×4=2,784,708 B`를 사용하면 `W=(19,667,683,780+R)/2=9,835,234,244 B = 9,379.610294 MiB = 9.159776 GiB`다. 두 rank 합은 19,670,468,488 B다. 모든 스칼라는 한 배열에 두고 `a=1`인 이 버전에서는 `alpha=g`, `1/a=1`을 alias할 수 있다.
- row-parallel은 **매 행**을 자른다. rank `r`의 O는 packed byte `1024r`, scale `128r`에서 시작한다. down은 데이터 `9984r`, scale `312r`에서 시작한다. 원본 row stride는 각각 2048/256, 19968/624 B다. 게이트와 up을 합칠 때는 각자 rank 구간을 먼저 잘라 `[gate_r,up_r]` 순으로 이어 붙인다.
- 파일의 scale은 선형이다. 필요할 때만 TP 분할 **후** 128×4 scale layout을 만든다. `O/utils/nvfp4_utils.py:20-57`, `X:16-37`, `K/mxfp8/flashinfer.py:83-116`. 행 `n`과 그룹 `c`, 4 배수로 올린 그룹 수 `C'`에 대한 byte offset은 `((n//128)*(C'//4)+c//4)*512 + (n%32)*16 + ((n//32)%4)*4 + c%4`다. 남는 칸은 zero-pad한다. 원본과 변환본을 동시에 상주시키지 않는다.
- 임베딩은 선형 그대로 둔다. 모든 local GEMM의 K축 그룹 수는 4의 배수다. 헤드 N=101024는 32의 배수이고 128로 나눈 나머지가 32이므로 scale만 96행, 즉 19,968 B가 늘어난다. 이 배치의 실데이터는 **9,835,254,212 B/rank**다. 다른 모든 2차원 배열과 norm은 256 B 배수이며 스칼라 배열을 맨 뒤에 둔다. 예를 들어 VMM 단위가 2 MiB인 하나의 연속 weight 영역이면 `ceil(W'/2 MiB)×2 MiB=9,380 MiB`다. 실제 할당 단위는 `cuMemGetAllocationGranularity`로 확인해 다시 올림한다. 전체 LM weight를 128행 배수로 맞추는 커널은 추가 `96×6656 B`와 rank별 패딩 제거도 필요하다.

### 4.2 통신과 실행 순서

`M/layers/vocab_parallel_embedding.py:545-587`, `M/layers/linear.py:1868-1891`, `M/layers/logits_processor.py:126-138,184-203,226-268`, `IN:589-601`. 행 수 `Tn`에는 그래프의 패딩 행도 포함한다. 2-rank 직접 교환에서 버퍼 크기는 **rank당 한 방향** 기준이며 동기화 플래그와 PCIe 패킷은 별도다.

| 지점 | SUM 횟수 | BF16 버퍼 B, Tn=1 | Tn행 합계 B |
|---|---:|---:|---:|
| 소유 rank만 embedding 복원, 나머지는 0 | 1 | 13,312 | `13312×Tn` |
| O 직후와 down 직후 | 52×2 = 104 | 1,384,448 | `1384448×Tn` |
| **vocab 분할 기준 전체** | **105** | **1,397,760** | `1397760×Tn` |

- 기본 경로는 **105회**다. 소유 rank의 3,744 B packed embedding 행을 peer에 직접 전달하고 양쪽에서 복원하면 SUM은 **104회**이며 행 전송과 동기화 한 번이 남는다. 두 경우 모두 KV 교환은 없다. 복원 이후 각자 같은 무가중 norm을 한다.
- 헤드는 rank별 `[Tn,101024]`에서 필요한 행만 계산하고, 전체 로짓 검산 시 vocab 순서로 gather 또는 all-gather한다. 한 행당 rank 입력은 BF16 202,048 B 또는 FP32 404,096 B다. SUM 횟수에 넣지 않는다. greedy 전용이면 두 rank에서 **배율·softcap·요청별 로짓 처리 후**의 최댓값과 전역 ID만 교환할 수 있다. 동점은 작은 ID, 패딩은 후보에서 제외한다. logprobs·확률 샘플링은 전역 정규화가 필요하다.
- `HW:67-82,336-340`에서 4..18 KiB는 1-shot, 36 KiB는 2-shot이 유리했다. 본 모델 B=1은 13 KiB이므로 1-shot부터, B≥3은 2-shot부터 실측한다. 18..36 KiB의 전환점은 미정이다. epoch와 버퍼 재사용을 동기화한다. B=1의 직렬 SUM 시간은 `105×실측 13 KiB 지연`으로 예산화한다. Inkling 4.5 KiB의 4.480 µs를 이 모델의 지연으로 쓰지 않는다.
- B=1에서는 Q/K/attention gate의 공통 입력 변환, MLP 두 투영의 공통 입력 변환, 전체 head gate와 O 입력 패킹, SiLU 곱과 down 입력 패킹을 각각 합칠 수 있다. V는 별도 BF16 연산으로 유지한다. post-norm과 잔차, 다음 pre-norm은 SUM 완료 후 한 번의 읽기로 합칠 수 있으나 두 BF16 경계와 서로 다른 eps를 유지한다(`V/compilation/passes/fusion/muse_glimmer_sandwich_norm_fusion.py:30-46,90-97`). `HW:86-108,339-340`에 따라 작은 M의 warp GEMV와 MMA, 큰 M의 라이브러리 GEMM을 **실제 로컬 shape별**로 비교한다. HW에서 측정한 일반 FP8이나 MXFP4의 수치로 MXFP8 속도를 추정하지 않는다.

### 4.3 131,072 토큰의 KV 예산

요청 하나, rank 하나에서 토큰·층 한 쌍당 K와 V 각각 128개다. `S(T)=13T+39 min(T,2048)`, 최대 `S=1,703,936+79,872=1,783,808`이다. 비교용 전층 full 할당은 6,815,744칸이다. BF16으로 K만 256 B, V도 256 B이므로 처음 2,048토큰까지 토큰당 26 KiB, 그 뒤 신규 상주분은 6.5 KiB씩 증가한다. `C:22-147`, §3.5에서 유도했다.

| K / V 형식 | 값 B/칸 | full 13층 MiB/rank | sliding 39층 MiB/rank | 합계 B/rank | 합계 MiB/rank | 두 GPU 합 MiB | 전층 full MiB/rank |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 / BF16 | 512 | 832 | 39 | 913,309,696 | **871** | 1,742 | 3,328 |
| FP8 E4M3 / FP8 E4M3 | 256 | 416 | 19.5 | 456,654,848 | **435.5** | 871 | 1,664 |
| FP8 E4M3 / INT4 | 192 | 312 | 14.625 | 342,491,136 | **326.625** | 653.25 | 1,248 |

**Golden 기본값은 BF16 KV**다. 위 표는 순수 값만 센다. 압축 KV는 체크포인트에 scale이 없는 별도 품질 실험이다. 실제 계획 예로 FP8은 토큰·층·head·K/V마다 FP16 계수 1개, INT4 V는 32개마다 FP16 계수 1개를 둔다. FP8은 `amax/448`, INT4는 `amax/7`를 FP16으로 저장한 뒤 그 수치로 나눠 각각 R8, 최근접 짝수 정수 `[-7,7]`로 양자화한다. 0 그룹은 0으로 복원한다. 비영 계수는 FP16의 최소 양수 이상으로 유지한다. INT4는 2의 보수, 짝수 열 하위 nibble이며 zero point는 없다. 읽을 때 계수를 곱한다. 값과 계수는 분리 배열로 둔다. 이 정책의 오버헤드까지 넣으면 다음과 같다.

| 형식 | 값+계수 B/칸 | KV B/rank | KV MiB/rank | 2 MiB 단위 KV | weights+KV+표 MiB/rank | 16,311 MiB 중 남은 MiB |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 512 | 913,309,696 | 871 | 872 | 10,254 | 6,057 |
| FP8/FP8 | 256+4 | 463,790,080 | 442.3046875 | 444 | 9,826 | 6,485 |
| FP8/INT4 | 192+2+8 | 360,329,216 | 343.63671875 | 344 | 9,726 | 6,585 |

할당 예는 weight 영역 9,380 MiB, 통합 KV 영역 하나, 16토큰 페이지당 u32 하나인 페이지 표 `111488×4=445952 B`를 별도 2 MiB로 올림했다. 페이지 테이블을 병합하거나 별도 할당하면 올림을 다시 계산한다. 남은 공간에는 CUDA context, graph, 통신·임시 버퍼, RoPE 표, logits, prefill chunk 및 다른 요청이 들어간다. 동시 요청은 공유하지 않는 각 시퀀스의 `S(T)`를 더한다. 최대 길이를 프롬프트로 전부 채우면 생성 여유가 없다는 점도 검증한다.

### 4.4 B=1 메모리 대역폭 상한

`HW:7-17,39-44`의 양쪽 동시 읽기 **845.970 GB/s**(약 846), 이론 핀 대역폭 896 GB/s를 구별한다. 아래 표는 `ms=bytes/(845.970×10^6)`와 `tok/s=845.970×10^9/bytes`다. 매 step 가중치를 한 번씩 읽고 KV를 rank별 16개 Q head가 완전히 재사용한다고 가정했다. 쓰기·캐시 효과·P2P·연산·런치·샘플링은 제외한다. 두 GPU 바이트에 두 GPU 대역폭을 한 번만 적용한다.

| 계산 범위 | 합산 읽기 B/token | ms/token | tok/s |
|---|---:|---:|---:|
| 파일 payload 한 번 | 19,667,683,780 | 23.249 | 43.01 |
| TP 복제 포함 가중치 전부 | 19,670,468,488 | 23.252 | 43.01 |
| decode weight만, embedding 한 행 | 18,914,004,520 | 22.358 | 44.73 |
| 위 항목 + T=1,024 BF16 KV | 18,968,530,472 | 22.422 | 44.60 |
| 위 weight + T=131,072 BF16 KV | 20,740,623,912 | 24.517 | 40.79 |
| 위 weight + T=131,072 FP8/FP8, 계수 포함 | 19,841,584,680 | 23.454 | 42.64 |
| 위 weight + T=131,072 FP8/INT4, 계수 포함 | 19,634,662,952 | 23.210 | 43.09 |

decode의 weight 읽기는 `2W−(672415744+84051968)+3744`다. 보수적으로 복제된 norm과 scalar 읽기를 남겼고 패딩 읽기는 제외했다. **18.34 GiB / 846 GB/s = 23.277 ms**다. 21.6 ms는 18.3을 십진 GB로 계산할 때 나온다. 이 가정에서 짧은 문맥의 40 tok/s도 약 757 GB/s의 가중치 처리율이 필요하다. 46 tok/s는 약 870 GB/s가 필요해 실측 읽기 기준을 넘는다. `A/README.md:39-53`의 **12.1 tok/s**는 단일 DGX Spark GB10에서 SGLang, greedy, 1024 in / 1024 out으로 측정한 출력 속도다. CT211의 표는 예산이고, 모델 실측은 동일 조건에서 별도로 수집한다.

### 4.5 VMM과 `sleep(level=1)`

`SS:6-14`, `HW:237-259,341`, `QW:907-911`. CT211 cgroup 한도 32 GiB, 절전 완료 상한 **28 GiB = 28,672 MiB**, 각 GPU 전체 사용량 상한 **1,024 MiB**다. `/var/tmp`의 약 28 GiB는 S3 제약의 원인이며 백업 위치로 쓰지 않는다.

| 대피 선택 | 호스트 추가 RAM | 28 GiB에서 기타 사용량에 남는 최대치 |
|---|---:|---:|
| rank별 원본 배열만 복사 | 19,670,468,488 B | 10,394,302,584 B ≈ 9.68045 GiB |
| §4.1의 두 9,380 MiB 영역 그대로 복사 | 18,760 MiB = 19,671,285,760 B | **9,912 MiB** |
| 무백업 재로딩 | 0 B의 영속 weight 복사 | 28,672 MiB |

1. `Ready → Draining`에서 epoch를 올리고 신규 요청을 막는다. in-flight 작업·collective·그래프 replay를 배출하고 두 rank의 완료를 확인한다. 파일 식별자·헤더·TP slice·repack 방식과 복원 검사용 해시를 보존한다. KV, 페이지 표, prefix cache, 임시 버퍼는 폐기한다.
2. 기타 cgroup 사용량과 복사 중 staging·페이지·프로세스 피크를 합해 9,912 MiB 이내에서 두 영역을 보관할 수 있으면 익명 호스트 RAM으로 복사한다. `memory.current`에는 파일 캐시 등도 들어간다. 한계에 가까우면 **0-backup**을 선택하고 `A`에서 다시 읽는다. 백업을 두 벌 만들지 않는다. 캐시나 임시 파일을 루트에 두지 않는다.
3. 양쪽 weight·KV·비상주 영역을 `cuMemUnmap` 후 `cuMemRelease`한다. 예약 VA만 유지하며 남는 graph pool이나 allocator 잔량도 예산에 포함한다. **GPU 0 ≤ 1,024 MiB AND GPU 1 ≤ 1,024 MiB AND cgroup memory.current ≤ 28 GiB**를 동시에 실측하고 활성 요청 0, 양 rank 정상까지 확인한 뒤에만 `Sleeping`으로 전이한다. 측정 불능·rank 실패·상한 초과면 원인을 기록하고 완료 응답을 금지한다. 복구 실패 시 `Faulted`로 전이한다. 호스트 자체 절전은 호출하지 않는다.
4. `Waking`에서 같은 VA에 `cuMemCreate → cuMemMap → cuMemSetAccess`로 양쪽 물리 영역과 peer 접근을 복구한다. 백업은 그대로 복사하거나 §1의 색인에서 재로딩해 동일하게 repack한다. 해시 검증 후 호스트 버퍼를 해제하고 KV와 슬롯·길이·통신 epoch를 초기화한다. 무효화된 graph는 다시 capture한다. 두 rank 모두 준비된 뒤에만 `Ready`로 전이한다. 상태와 실패 사유는 `SS:10-14`의 상태 API에 노출한다.

HW의 2회 합성 실측은 GPU당 10 GiB weight + 2 GiB KV에서 대피 후 137 MiB씩, 컨테이너 관측 최대 23,823.88 MiB였다. 이 결과를 Muse 실행의 보증값으로 사용하지 않는다.

## 5. 토크나이저·ATEM 직렬화·응답 파서

### 5.1 TokenizersBackend와 중단 규칙

`TT:1-14,18438-18528,218525-218534,1977735-1977741`, `TC:1-30,2051-2058,2101`, `G:1-10`. CPU에서 `transformers 5.25.1`, `tokenizers 0.23.3`으로 확인했다. `tok.vocab_size=200000`은 기본 BPE만, `len(tok)=202048`은 특수 토큰까지 센다. 모델의 두 vocab 행렬은 후자를 사용한다.

- TT 버전 1.0, normalizer·padding·truncation은 null이다. `Sequence`의 첫 단계는 `Split(behavior=Isolated,invert=false)`이며 다음 줄은 JSON escape를 한 겹 해제한 정규식 그대로다. 유니코드 속성, 대소문자 범위, negative lookahead를 지원해야 한다.

```text
[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

- 다음은 ByteLevel(`add_prefix_space=false,trim_offsets=true,use_regex=false`)이다. BPE vocab은 0..199999 전부, ordered merges는 **439,802쌍**이다. 첫 쌍은 `["Ġ","Ġ"]`, 마지막은 `["(g","e"]`다. `ignore_merges=true`이므로 분할된 조각 전체가 vocab에 있으면 바로 그 ID를 쓰고 그 외에는 저장된 순위로 merge한다. `dropout,unk_token,continuing_subword_prefix,end_of_word_suffix`는 null, `fuse_unk=byte_fallback=false`다. decoder는 ByteLevel(`add_prefix_space=true,trim_offsets=true,use_regex=true`)이다.
- `post_processor=TemplateProcessing`은 single에 `BOS A`(type 0), pair에 `BOS A BOS B`(0,0,1,1)를 만든다. 채팅은 `J:104`가 이미 BOS를 쓰므로 **`add_special_tokens=false`**로 렌더링 결과를 인코딩한다. `F:152-153`, `P/transformers/tokenization_utils_base.py:1106-1107,3177-3180,3198-3208`. 이 사본의 `sanitize_control_tokens` 기본값은 false다. 실제 `"Hi"`는 기본 모드 `[200000,25181]`, 이 옵션에서는 `[25181]`이다.
- `TT.added_tokens` 2,048개의 content 순서가 `TC.extra_special_tokens`와 같다. 모두 `special=true`, `single_word=lstrip=rstrip=normalized=false`다. 아래 15개 외 나머지 2,033개는 ID `200000+n`에 `<|reserved_special_token_n|>`를 쓴다(`n=0..2047` 중 아래 예외 제외). `TT:5-18438`, `TC:5-2054`.

```text
200000 <|begin_of_text|>          200001 <|end_of_text|>
200007 <|eom|>                    200008 <|eot|>
200018 <|finetune_right_pad|>     200022 <|start|>
200023 <|message|>                200080 <|image_start|>
200081 <|image_end|>              200082 <|vid_start|>
200083 <|vid_end|>                200087 <|vid_frame_separator|>
200090 <|image|>                  200091 <|video|>
200092 <|patch|>
```

`C:14-16,136`의 단일 EOS 200001, `pad_token_id=null`과 생성 설정의 용도를 구분한다. 생성은 `G:2-9` 기준 **BOS 200000, EOS [200001,200008], PAD 200018, max_length 131072, do_sample=false**다. EOS는 생성한 새 ID에 검사한다. 프롬프트 안의 EOT는 과거 turn 경계다. **EOM 200007은 다음 채널로 이어진다.** 여기에 멈추면 self 이후 답변이나 병렬 호출을 잃는다. 모델 카드의 샘플링 권고 `temperature=0.95,top_p=1.0`은 별도 선택이다(`A/README.md:94-96`).

### 5.2 ATEM 프롬프트

`J`의 9,992바이트 원문을 그대로 실행하는 것을 기준으로 한다. `J:1-25`의 공백 제거 태그는 소스 들여쓰기를 없앤다. 아래 구조에서 `\n`은 LF 한 개, `{...}`는 치환 자리다. 행과 행 사이에 임의의 구분자를 넣지 않는다. 문자열은 그대로, content 배열은 `text`의 `text`를 순서대로 이어 붙인다. `None`은 빈 문자열이다. 원본의 image/video 치환은 §1.3의 텍스트 전용 정책에 따라 요청 전 단계에서 차단한다.

**시스템** — `J:83-159`. 전체 messages에서 system 존재를 먼저 검사한다. `bos_token`은 무조건 한 번 쓴다. system이 하나도 없을 때의 형식은 다음과 같다.

```text
<|begin_of_text|><|start|>system<|message|>You are a helpful AI assistant.\nKnowledge cutoff: {kc}.\nCurrent date: {date}.\n\nReasoning strength: {rs}.{tool_section}\n\n# Valid recipients: {recipients}.<|eot|>
```

- `kc=knowledge_cutoff` 기본 `2026-01-04`. `current_date`가 비면 `strftime_now('%Y-%m-%d')`, 함수도 없으면 날짜 줄 전체를 생략한다. `reasoning_strength`가 비면 `high`다. HF의 날짜는 `datetime.now()`를 사용하므로 golden 입력은 날짜를 고정한다. `P/transformers/utils/chat_template_utils.py:624-630,663-668`.
- 명시된 system은 원래 위치에서 `<|start|>system<|message|>{본문}`으로 시작하고 자동 인사·날짜는 생략한다. `Reasoning effort / Reasoning Effort / reasoning effort / REASONING EFFORT` 네 철자를 각각 `Reasoning strength / Reasoning Strength / reasoning strength / REASONING STRENGTH`로 치환한다. 소문자 변환 후 `reasoning strength`가 없을 때만 `\n\nReasoning strength: {rs}.`를 붙인다. 이후 도구 섹션·수신자 줄·EOT는 동일하다.
- 수신자는 `"self"`, 첫 등장 순서로 중복 제거한 `"namespace.*"`들, `"user"`를 `, `로 연결한다. namespace는 함수명에서 첫 점 앞부분이며 bare 이름이면 그 자체다. 도구가 없을 때는 정확히 `# Valid recipients: "self", "user".`다.
- `tool_section`은 도구가 없으면 빈 문자열이고 있으면 `\n\n`과 `J:51-82`의 `render_tool_defs`를 연결한다. 사용 지침과 ATEM 예시(52-56) → `// Tool metadata`와 namespace별 JSON 한 줄(57-69) → `// Function schemas`와 함수별 JSON 한 줄(70-74) → 줄바꿈이 있는 예시 전체(75-81)다. 고정 영어 문자열은 해당 매크로에서 그대로 가져온다. `fn=tool.function`이 있으면 이를, 없으면 `tool`을 사용한다. namespace 설명은 `tool_namespace_descriptions[ns]` 또는 빈 문자열이다. `tojson`은 HF의 `json.dumps(ensure_ascii=False,sort_keys=False,indent=None,separators=None)`와 같은 공백·키 순서를 쓴다. §5.4의 도구 예에서 가변 부분은 다음과 같다.

```text
// Tool metadata
{"name": "f", "description": ""}
// Function schemas
{"name": "f.x", "description": "X", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}}
```

**대화 본문** — `J:26-50,130-211`. 아래 각 행은 하나의 조각이다. assistant의 첫 ` to=` 앞에는 공백 한 개가 있다.

```text
<|start|>user<|message|>{content}<|eot|>
<|start|>assistant to=self<|message|>{reasoning_content}<|eom|>
<|start|>assistant to={recipient}<|message|>{content}{end}
<|start|>assistant to={fn.name}<|message|>{atem}{call_end}
<|start|>tool {name}<|message|><tool_output name="{name}">\n{content}\n</tool_output><|eot|>
```

1. `reasoning_content`가 truthy이면 self 조각을 먼저 쓴다. `tool_calls`가 없으면 일반 답변을 이어 쓴다. `recipient` 기본값은 `user`이고 `end_turn`이 명시되면 그 값을 따른다. 누락되거나 null이면 수신자가 user일 때만 true다. true이면 `end=<|eot|>`, false이면 `<|eom|>`이다.
2. `tool_calls`가 있으면 일반 답변 본문을 생략하고 **호출마다 별개 채널과 wrapper 하나**를 쓴다. 마지막 이전은 항상 EOM, 마지막은 바로 다음 message의 role도 assistant이면 EOM, 그 외에는 EOT다. 다음은 `fn.name=f.x`, arguments가 `{"n":2}`일 때의 `{atem}`이다. 마지막 닫는 태그와 종료 토큰 사이에 LF가 없다.

```text
<atem:function_calls>
<atem:invoke name="f.x">
<atem:parameter name="n">2</atem:parameter>
</atem:invoke>
</atem:function_calls>
```

3. `tc.function.arguments`는 **mapping 필수**다. OpenAI 형식의 JSON 문자열은 호출 전에 객체로 파싱한다. 문자열 그대로 넘기면 `J:28-30`에서 예외가 난다. 순회는 `args.items()` 순서, 값은 boolean `true/false`, None `null`, mapping·비문자열 iterable은 `tojson`, 나머지는 따옴표 없이 그대로다. 매 parameter 뒤에 LF를 붙이고 인자가 비면 parameter 줄은 없다. 엄격한 XML escape/재직렬화를 하지 않는다.
4. tool 결과의 이름은 명시된 `name` 우선, 없으면 전체 이력에서 `tool_call_id`와 일치하는 `tc.id`의 함수명, 일치가 없으면 ID 또는 빈 문자열이다. user와 tool은 항상 EOT다. `J`가 처리하는 role은 system/user/tool/assistant뿐이다.
5. `add_generation_prompt=true`는 끝에 **`<|start|>assistant`까지만** 추가한다. 다음 ` to=self`, ` to=user` 또는 ` to=...`부터 모델이 생성한다. 이 접두사에 수신자나 `<|message|>`를 미리 넣지 않는다.

### 5.3 채널 라우팅과 ATEM 추출

`V/reasoning/__init__.py:159-170`, `V/tool_parsers/__init__.py:185-196`에서 **`muse_glimmer`와 `muse`는 서로 다른 구현**을 가리킨다. 이 명세의 기본 API 호환 대상은 설치된 vLLM의 `muse_glimmer` 두 파서다. 모델 카드 `A/README.md:61-66`의 `muse`는 SGLang 옵션이다. vLLM에서 이름만 보고 같은 동작을 가정하지 않는다.

| 동작 | vLLM `muse_glimmer` | vLLM `muse` / `musespark` |
|---|---|---|
| 구현 | `V/reasoning/muse_glimmer_reasoning_parser.py:6-10`, `V/tool_parsers/muse_glimmer_tool_parser.py:6-13`에서 R과 U를 상속 | `V/reasoning/muse_engine_reasoning_parser.py:6-16`, `V/tool_parsers/muse_engine_tool_parser.py:4-8`, `V/parser/engine/registered_adapters.py:157-160` → MP |
| self / user | reasoning / content | reasoning / content |
| recipient 생략 | R의 채널 정규식은 명시된 수신자를 찾음, U에서는 content | message 앞 수신자가 없으면 reasoning |
| commentary / developer | U에서 두 이름 모두 tool 후보 | content / 버림 |
| tool 단계 진입 | tool 수신자와 ATEM 시작을 함께 확인 | tool header에서 전이 |
| 인자 | JSON 해석 후 실패 시 원문 | schema가 허용하는 string 보존, `V/tool_parsers/schema_types.py:117-128` |

**Glimmer 호환 처리 순서**

1. 요청별로 독립 상태를 만든다. `skip_special_tokens=false`로 구조 토큰을 보존한다. `required`나 지정 함수 요청도 ATEM 네이티브 경로로 파싱하며 JSON 강제 디코딩을 걸지 않는다. `R:149-174`, `U:186-250`.
2. 프롬프트의 시스템 예시나 지난 호출을 파싱하지 않는다. 도구 단계 판정은 마지막 `<|start|>assistant` 뒤에서 시작한다. 닫힌 self 및 열린 self 구간을 제거하고 첫 `to=...<|message|>` 중 self/user 외 수신자의 헤더부터 찾는다. 그 나머지에 `<atem:function_calls>` 또는 `<atem:invoke`가 있어야 `is_reasoning_end`가 true다. `to=user`는 R이 직접 처리한다. self 종료 EOM이 누락된 경우 열린 구간을 다음 채널 헤더에서 제한한다. `R:28-77,113-122,176-200,230-259`.
3. 비스트리밍 R은 연속 self 사이를 LF로 합치고 닫힌 span과 잘린 마지막 self를 `reasoning`으로 모은다. 나머지에 ATEM이 있으면 헤더를 보존한 채 U에 넘긴다. 없으면 첫 user 본문을 EOM/EOT/끝까지 추출한다. self만 있으면 content는 비고, 채널이 없으면 평문을 반환한다. 스트리밍은 현재 출력 전체에서 self/user 본문을 분류하고 실제 내보낸 prefix 뒤의 증가분만 보낸다. EOM/EOT, 다음 채널 전환, 불완전한 마커 및 ` to=...` 꼬리를 구분한다. 도구 단계 진입 시 **첫 tool 헤더부터** 정확히 한 번 넘긴다. `R:125-146,279-310,362-389,421-457`.
4. U는 선택적 assistant 접두사와 `to=([A-Za-z0-9_.\-]+)` 뒤 `<|message|>`를 인식한다. EOM/EOT, 다음 헤더 또는 끝에서 본문을 닫는다. 수신자가 명시된 tool 본문만 모은다. 모든 헤더가 유실된 경우에 한해 ATEM이 있는 원문 전체를 경고와 함께 검사하는 fallback이 있다. self 안의 가짜 invoke는 호출이 아니다. `U:82-105,119-159,254-306`.
5. `U:97-116,324-398`처럼 DOTALL, 비탐욕 패턴으로 **닫힌** `<atem:invoke ...>...</atem:invoke>`마다 한 건을 만든다. 실제 이름은 invoke의 큰따옴표 `name`이다. `<atem:parameter ... name="키">값</atem:parameter>`를 순서대로 모은다. 같은 키는 마지막 값, 인자가 없으면 `{}`다. 값은 `json.loads(raw)`가 되면 해당 타입, 실패하면 공백 포함 원문이다. Glimmer에서는 string schema 보존 분기가 꺼져 있다. API의 `function.arguments`는 `json.dumps(args,ensure_ascii=False)` 문자열이다. 이력을 다시 J에 넣을 때 객체로 되돌린다.
6. 등록 이름과 정확히 맞으면 유지한다. 등록된 bare 이름 `f`에 대해 미등록 `f.f`는 `f`로, `f.any`는 등록된 `f.` 하위 이름이 하나도 없을 때만 `f`로 줄인다. 다른 미등록 이름은 그대로 반환한다. 접미사만 비교해 함수에 연결하지 않는다. `U:331-368`.
7. 호출 종료 태그가 여러 delta에 걸쳐도 `</atem:invoke>`를 완성한 시점에만 호출을 내보낸다. 이전 호출 개수와 content/reasoning 길이를 보관해 중복을 막고 순차 index와 호출 ID를 준다. 닫히지 않은 호출은 내보내지 않는다. 도구 전환 후의 user 응답도 U가 담당한다. `U:413-455,459-551`. 통합 엔진 MP의 별도 경로는 `MP:47-75,85-120,144-215,217-235,260-314,316-353`에 있다.

**HF 응답 템플릿** — `TC:2058-2100`의 `start_anchor=<|start|>assistant`, 기본 role은 assistant다. `to=self`는 EOM, `to=user`는 EOT/EOM으로 닫는다. invoke는 반복 가능하고 `xml-inline`의 parameter를 `json` + `allow_non_json=true`로 읽어 arguments 객체를 만든다. `tok.parse_response`에는 `prefix=`가 필요하다(`P/transformers/tokenization_utils_base.py:3499-3512,3549-3553`). HF의 비 JSON fallback은 기본 strip을 한다(`P/transformers/utils/chat_parsing/content_parsers.py:27-28,86-90,123-146`). CPU에서 공백 두 개로 양쪽을 감싼 `a`가 HF에서는 `"a"`, 설치된 U의 `_decode_value`에서는 `"  a  "`가 됐다. R/U의 순수 함수만 분리해 self 안의 가짜 invoke 제외와 `f.f → f`도 확인했다.

### 5.4 CPU AutoTokenizer 고정 벡터

두 벡터 모두 `add_generation_prompt=true`, `current_date="2026-12-19"`다. 문자열 블록의 첫 문자부터 마지막 `assistant`까지만 인코딩한다. 끝의 LF는 없다. 각 ID를 little-endian u32로 직렬화한 SHA-256도 아래 코드에서 검사한다.

**벡터 1** — system 없이 `user="Hi"`, 자동 날짜·기본 reasoning 설정, **57 IDs**.

```text
<|begin_of_text|><|start|>system<|message|>You are a helpful AI assistant.
Knowledge cutoff: 2026-01-04.
Current date: 2026-12-19.

Reasoning strength: high.

# Valid recipients: "self", "user".<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant
```

```text
[200000, 200022, 15651, 200023, 4662, 583, 262, 19933, 12133, 43910, 335, 111198, 67059, 38,
 220, 837, 34, 25, 1761, 25, 2468, 335, 8048, 4282, 38, 220, 837, 34,
 25, 738, 25, 656, 1574, 34956, 300, 9762, 38, 2244, 1574, 15, 14757, 73965,
 38, 392, 2540, 706, 392, 1556, 4205, 200008, 200022, 1556, 200023, 25181, 200008, 200022,
 140680]
```

**벡터 2** — 명시적 system, self, tool 호출 이력, ID로 매칭되는 결과. 현재 요청의 정의 목록은 생략했다. **102 IDs**.

```text
<|begin_of_text|><|start|>system<|message|>S

Reasoning strength: high.

# Valid recipients: "self", "user".<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant to=self<|message|>R<|eom|><|start|>assistant to=f.x<|message|><atem:function_calls>
<atem:invoke name="f.x">
<atem:parameter name="n">2</atem:parameter>
</atem:invoke>
</atem:function_calls><|eot|><|start|>tool f.x<|message|><tool_output name="f.x">
OK
</tool_output><|eot|><|start|>assistant
```

```text
[200000, 200022, 15651, 200023, 63, 368, 34956, 300, 9762, 38, 2244, 1574, 15, 14757,
 73965, 38, 392, 2540, 706, 392, 1556, 4205, 200008, 200022, 1556, 200023, 25181, 200008,
 200022, 140680, 328, 19669, 200023, 62, 200007, 200022, 140680, 328, 34927, 3954, 200023, 40,
 33255, 50337, 123688, 460, 40, 33255, 38, 68137, 1327, 508, 82, 3954, 1153, 40,
 33255, 38, 16691, 1327, 508, 90, 1110, 30, 695, 33255, 38, 16691, 460, 695,
 33255, 38, 68137, 460, 695, 33255, 50337, 123688, 42, 200008, 200022, 21188, 288, 3954,
 200023, 40, 21188, 18107, 1327, 508, 82, 3954, 1153, 6304, 198, 695, 21188, 18107,
 42, 200008, 200022, 140680]
```

**정의 포함 추가 검사** — 벡터 2에 `f.x` 정의를 추가하면 수신자는 `"self", "f.*", "user"`가 되고 UTF-8 1,888 B, **428 IDs**가 된다. 세 경우 모두 렌더링, 직접 인코딩, 역디코딩이 일치했다. `<|start|>assistant`는 `[200022,140680]`, ` to=self<|message|>`는 `[328,19669,200023]`, ` to=user<|message|>`는 `[328,76976,200023]`다. `<atem:function_calls>` 자체는 `[40,33255,50337,123688,42]`로 분할된다. 구두점·LF와 함께 인코딩하면 경계에서 병합될 수 있으므로 단일 ID로 태그를 검색하지 않는다.

§2.4의 동일한 환경에서 다음 블록을 독립 실행한다.

```python
import os, hashlib, json
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", USE_TORCH="0",
                  USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false")
from transformers import AutoTokenizer
A = Path("/hdd/model/Muse-Glimmer-NVFP4")
tok = AutoTokenizer.from_pretrained(str(A),local_files_only=True,trust_remote_code=False)
assert (tok.vocab_size,len(tok)) == (200000,202048)
assert tok.chat_template == (A/"chat_template.jinja").read_text()
assert (tok.bos_token_id,tok.eos_token_id,tok.pad_token_id) == (200000,200001,200018)
assert json.loads((A/"generation_config.json").read_bytes())["eos_token_id"] == [200001,200008]
u = dict(role="user",content="Hi")
s = dict(role="system",content="S")
tc = dict(id="a",type="function",function=dict(name="f.x",arguments={"n":2}))
a = dict(role="assistant",reasoning_content="R",tool_calls=[tc])
b = dict(role="tool",tool_call_id="a",content="OK")
tools = [dict(type="function",function=dict(name="f.x",description="X",
         parameters={"type":"object","properties":{"n":{"type":"integer"}}}))]
def vector(msgs,**extra):
    kw = dict(add_generation_prompt=True,current_date="2026-12-19",**extra)
    text = tok.apply_chat_template(msgs,tokenize=False,**kw)
    ids = tok.apply_chat_template(msgs,tokenize=True,return_dict=False,**kw)
    assert ids == tok.encode(text,add_special_tokens=False)
    assert text == tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    data = b"".join(i.to_bytes(4,"little") for i in ids)
    return text,ids,hashlib.sha256(data).hexdigest()
one,two,three = vector([u]),vector([s,u,a,b]),vector([s,u,a,b],tools=tools)
assert len(three[0].encode()) == 1888
assert [len(z[1]) for z in (one,two,three)] == [57,102,428]
assert one[2] == "e57b2eeee741a5b3087abc0b172ff73a85590b009253c79532167a18a1de908a"
assert two[2] == "97ec1c0abdc62f8bf69e87bcf4dbf781c3b5d7113806c8a017030c5731706a11"
assert three[2] == "1b389dd66c0ba63e53dc738a978dfacf794f197561404363d189ab5ee41e76df"
assert hashlib.sha256(three[0].encode()).hexdigest() == "fb04338c105aac7312a666ec8860a2de194b1a472811a98124df184bbaf9a947"
for text,ids,digest in (one,two,three):
    print(repr(text),ids,digest)
prefix = "<|start|>assistant"
r = " to=self<|message|>R<|eom|>" + prefix
reply = tok.parse_response(r+" to=user<|message|>OK<|eot|>",prefix=prefix)
assert reply == dict(role="assistant",reasoning_content="R",content="OK")
call = (' to=f.x<|message|><atem:function_calls>\n<atem:invoke name="f.x">\n'
        '<atem:parameter name="n">2</atem:parameter>\n'
        '<atem:parameter name="s">  a  </atem:parameter>\n'
        '</atem:invoke>\n</atem:function_calls><|eot|>')
reply = tok.parse_response(r+call,prefix=prefix)
assert reply["reasoning_content"] == "R"
assert reply["tool_calls"][0]["function"] == {"name":"f.x","arguments":{"n":2,"s":"a"}}
```

## 6. 로짓 불일치 점검 Top 10

- [ ] **1. 키와 임베딩** — 5개 샤드 1,618개, 19,667,683,780 B를 정확히 맞춘다. `B.embed_tokens`는 NVFP4 gather → BF16 → 무가중 RMSNorm이다. BOS 행 hash, 두 rank 경계 ID 101023/101024를 비교한다. sqrt(H) 배율과 vision 로드를 끈다. §1, §2.3–2.4.
- [ ] **2. V와 MXFP8** — `v_proj`는 52개 모두 BF16이다. `down_proj`와 `lm_head`만 MXFP8이다. `weight_scale_inv`는 UE8M0 지수 바이트이며 32열마다 `2^(b−127)`를 곱한다. `L0` down의 `0x6f`와 헤드의 `0x74`를 확인한다. §1.3, §2.1.
- [ ] **3. NVFP4 scale과 정밀도** — 짝수 열 low nibble, 16열당 E4M3FN, FP32 전역 곱은 한 번이다. 정적 `input_scale=1`이어도 블록 양자화는 수행한다. Q/K별 scale을 유지하고 V 입력을 양자화하지 않는다. §2.1–2.4.
- [ ] **4. norm과 잔차** — 네 층내 norm은 `1+w`, pre는 `1e-5`, post는 `1e-8`이다. SUM → post → residual 순이다. 최종 norm만 학습된 `w`를 그대로 곱한다. §3.2, §3.5–3.7.
- [ ] **5. QK 배율** — D=128별 무가중 norm → Q만 `×3.87` → RoPE → QK 내적 `×128^-0.5` 순서와 cast를 확인한다. §3.3.
- [ ] **6. 행 순열** — `convert_muse_glimmer_weights_to_hf.py`의 변환을 되풀이하지 않는다. HF 행 `j,j+64` 쌍과 블록 scale 행이 일치하는지, 위치 17과 3의 내적이 §3.4의 값인지 확인한다.
- [ ] **7. NoPE와 KV** — 3,7,…,51은 full+NoPE, 나머지 39층은 theta 500000.0과 현재 포함 2048이다. 위치 2048에서 key 0 제외, key 1 포함을 검사한다. 각 rank의 16 Q가 로컬 KV 1개를 공유한다. §3.4–3.5, §4.1.
- [ ] **8. 두 gate와 TP** — `self_attn.gate_proj → output_gate_proj`는 `sigmoid(gate(u))⊙attention` 뒤 O로 보낸다. MLP는 `SiLU(gate)⊙up` 뒤 down이다. rank별 K축 slice와 두 SUM을 대조한다. §3.5–3.6, §4.1–4.2.
- [ ] **9. 로짓** — untied head의 202,048개를 올바른 vocab 순서로 복원한다. `×0.19611613513818404` 후 `20*tanh(x/20)`다. `raw=100` 예와 cap 전후 전체 벡터를 비교한다. §3.7.
- [ ] **10. 토큰과 채널** — BOS를 한 번만 넣고 날짜를 고정한다. 구조 토큰을 보존하고 첫 self·다음 tool·최종 user를 분리한다. `EOS=[200001,200008]`, `PAD=200018`이며 `200007`은 계속 생성한다. §5.

### Golden 판정 절차

비교 대상의 체크포인트 세대, 엔진·커널 버전, TP=2, BF16 KV, 활성 양자화 및 중간 cast를 고정한다. §5.4의 입력을 teacher forcing으로 동일하게 넣고 prefill 마지막 행과 이어지는 한 토큰씩의 decode를 비교한다. 별도 장문 입력은 2047/2048/2049 경계와 ring 재사용, KV head 분할을 포함한다. 차이가 나면 embedding → 첫 pre-norm → Q/K/V와 양자화 scale → 회전된 K → 게이트 적용 전후 → 두 SUM과 post-norm → 최종 norm → raw → scaled → logits 순으로 첫 불일치 층·위치·채널을 찾는다.

**100% 일치**는 약속한 dtype에서 모든 비교 위치의 202,048개 최종 logit 비트가 모두 같고 비유한 값이 없을 때만 기록한다. 최대 절대차·불일치 원소 수·첫 ID와 양쪽 비트를 함께 남긴다. greedy 토큰 일치만으로는 로짓 동등성을 판정할 수 없다. 압축 KV, 다른 누산 순서, fused 경로는 이 기준선과 따로 비교한다. 이 문서의 CPU 검산 결과로 GPU 동등성을 선언하지 않는다.
