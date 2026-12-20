# Inkling-2-Mini와 DFlash2 수학·텐서 명세

CT211의 언어 전용 런처 기준이다. 구현자는 §1의 파일 계약으로 로더를 만들고 §2~3의 계산 순서, §4의 통신·메모리, §5의 제안·검증, §6의 입출력 규약 순서로 대조할 수 있다. 표의 바이트는 별도 표시가 없으면 저장 데이터만 센다. 1 MiB = 2²⁰ B, 1 GiB = 2³⁰ B. 인덱스는 0부터 센다. `[a,b)`는 a 이상 b 미만, `a..b`는 양 끝을 포함한다.

> **검증 범위** — CT211의 설치 파일과 헤더를 직접 읽고 Python 표준 라이브러리로 집계했다. §2의 두 블록을 표본 검증하고 NVFP4의 amax·분모는 전수 확인했다. 실행 수치는 기존 로그의 해당 실행에만 해당한다. 이번 조사에서 GPU 실행, 로짓 일치, 처리량, 절전 성공은 검증하지 않았다. 특히 `Log:241-255`에는 한 작업자가 사망한 절전 실패가 남아 있다. 한쪽 GPU의 잔여량만으로 절전 완료를 선언할 수 없다.

### 근거 경로

아래 접두사는 CT211 절대 경로다. `N/loop.py:353-356`처럼 줄 번호는 원문 1부터 양 끝 포함으로 표기한다. 별칭이 없는 하위 소스 경로는 `V/` 기준이다. 각 소절에서 인용한 범위는 바로 앞 수식·표 전체에 적용한다. 이진 파일은 줄 번호 대신 실제 바이트 오프셋과 한 줄 JSON 헤더의 키를 사용한다.

```text
SS  /data/barbatos-serve/workspace/docs/spec/README.md
M   /hdd/model/Inkling-2-Mini
D   /hdd/model/Inkling-2-Mini-DFlash2
W   /hdd/tools/vllm-inkling2
V   W/.venv/lib/python3.12/site-packages/vllm
TR  W/.venv/lib/python3.12/site-packages/triton/language/random.py
I   V/models/inkling2
N   I/nvidia
O   N/ops
C   V/models/inkling/nvidia/sconv_swa_attn.py
Q   V/model_executor/models/qwen3_dflash.py
Q2  V/model_executor/models/qwen3_dflash2.py
B   V/models/beam/nvidia
S   V/v1/worker/gpu/spec_decode
F   S/dflash/speculator.py
F2  S/dflash2/speculator.py
LP  V/model_executor/layers/logits_processor.py
OF  V/model_executor/layers/quantization/online/fp8.py
K   V/v1/core/single_type_kv_cache_manager.py
E   V/renderers/inkling_encoding.py
R   V/renderers/inkling.py
A   V/parser/inkling.py
Run W/serve_inkling2_mini_dflash2.sh
Fix W/apply_inkling2_dflash2_patches.py
Log W/logs/serve_inkling2.log
HM  M/model-00001-of-00001.safetensors
HD  D/model.safetensors
HP  M/mtp.safetensors
```

설치 버전은 `0.35.0rc1.dev528+gfce098680`이며 현장 패치가 있다. NVIDIA 루프 모델과 Qwen3 기반 DFlash2 경로를 따른다. AMD, LoRA, 비전, DSpark, Beam은 이 런처에서 실행하는 텍스트 순방향에 포함되지 않는다. TP=2, SM120, `MAX_LEN=500000`, 동시 요청 상한 4, 한 배치 상한 512, prefix caching, target FP8 KV, draft BF16 KV와 `fp8_per_channel`, `MOE_BACKEND=auto`, `SPEC_TOKENS=7`, `probabilistic`을 기준으로 고정한다. 근거 `V/_version.py:21-24`, `Run:3-6,17-18,22-76`, `Fix:16-62,173-185,352-477`, `I/__init__.py:26-49,71-80`, `N/model.py:555-592,775-779`, `I/speculator_config.py:33-102`, `Log:1,49-55,74-83`.

`Fix:3-13,17-477`은 설치 파일의 문자열을 치환한다. 스크립트의 19개 `patch(rel,old,new)` 호출을 Python AST로 읽어 각각의 `V/rel`에 `new`가 정확히 1번 있는지 확인했다. 대상은 임베딩과 norm 공유, selector와 softcap, 모델 선택, Host L2 해제와 복구다. 패치 스크립트는 실행하지 않았다.

## 1. 체크포인트의 모든 텐서

### 1.1 크기와 무결성

| 파일 | 키 수 | 헤더 N (B) | 데이터 시작 | 데이터 B | 파일 B | 헤더 SHA-256 (패딩 포함) |
|---|---|---|---|---|---|---|
| HM | 1,244 | 148,408 | 148,416 | 19,525,870,752 | 19,526,019,168 | `4b1fa8297cb1a0f6484c707bef69e7f0f81d08325ccf2c5b25b86d528f64acf2` |
| HD | 81 | 8,760 | 8,768 | 989,966,848 | 989,975,616 | `ae66860d0b451696ef7df275512344963cd6d1761535d1b32a393e04add59220` |
| HP | 54 | 5,664 | 5,672 | 635,795,744 | 635,801,416 | `753b21c80ea24bce28d63e40a64e49fc27b4a9c59b855837b99e563868dc4bc1` |

`HM`과 `HD` 합계 1,325개, 20,515,837,600 B. 별도 `HP`를 포함한 디렉터리 내 세 파일 합계 1,379개, 21,151,633,344 B. `HM`의 422개 비전 텐서를 제외하면 본체 822개와 드래프트 81개가 언어 경로의 원본 903개다. `HP`는 실제 존재하며 DFlash2 가중치와 별개다. 근거 `HM/HD/HP` 각 `[0,8+N)`, `M/model.safetensors.index.json:1-1249`, `M/config.json:75-121`, `Run:24-25,34-36,49-51,69-72`, `N/model.py:567-573,775-779`.

```python
# Python 3, CT211. 오프셋은 8+N 뒤부터 세며, 모든 키에 대해 검산한다.
import hashlib, json, math
from pathlib import Path

def header(path):
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        raw = f.read(n)
    h = json.loads(raw)
    h.pop("__metadata__", None)
    size = dict(BF16=2, F32=4, U8=1, F8_E4M3=1)
    end = 0
    for k, v in sorted(h.items(), key=lambda item: item[1]["data_offsets"]):
        i, j = v["data_offsets"]
        assert i == end and j-i == math.prod(v["shape"]) * size[v["dtype"]], k
        end = j
    assert 8+n+end == path.stat().st_size
    print(path.name, len(h), n, end, hashlib.sha256(raw).hexdigest())
    return h

m = Path("/hdd/model/Inkling-2-Mini")
hm = header(m / "model-00001-of-00001.safetensors")
hd = header(Path(str(m) + "-DFlash2/model.safetensors"))
hp = header(m / "mtp.safetensors")
assert set(hm) == set(json.loads((m / "model.safetensors.index.json").read_text())["weight_map"])
```

| 파일 | 헤더 dtype | 개수 | 합계 B |
|---|---|---|---|
| HM | F32 | 154 | 991,392 |
| HM | BF16 | 994 | 3,854,435,328 |
| HM | F8_E4M3 | 48 | 5,350,883,328 |
| HM | U8 | 48 | 10,319,560,704 |
| HD | BF16 | 81 | 989,966,848 |
| HP | BF16 | 54 | 635,795,744 |

| HM 분류 (서로 배타적) | 개수 | 합계 B |
|---|---|---|
| AttnRes 질의 | 48 | 516,096 |
| NVFP4 전문가와 부속 scale | 160 | 11,466,199,200 |
| 라우터 | 48 | 14,168,064 |
| 컨트롤러와 교차 패스 질의 | 146 | 57,065,472 |
| 임베딩·출력 및 양쪽 norm | 4 | 1,852,646,400 |
| attn 하위 키 전체 | 296 | 1,293,355,008 |
| 층 norm과 hidden sconv | 104 | 1,142,784 |
| 비전 | 422 | 636,512,256 |
| MXFP8 전문가와 부속 scale | 16 | 4,204,265,472 |

### 1.2 본체 1,244개 키의 정확한 전개 규칙

`{i}`를 아래 집합의 각 정수로 치환한다. 십진수, 앞자리 0 없음. 한 행의 크기는 해당 집합 전체 합이다. `all`은 0..23, `G`는 5,11,17,23, `L`은 all에서 G 제외, `core`는 6..17, `A3`는 4,10,16,22, `A1`은 0..22에서 A3 제외, `NV`는 0..19, `MX`는 20..23, `vis`는 0..22다. `attn_queries.{i}`는 물리층 i+1에 쓰인다. HF 설정의 단일 `NVFP4` 표시만 보고 전체를 디코딩하면 안 된다. 근거 `HM:[8,148416)` 전 키, `M/model.safetensors.index.json:6-1249`, `M/hf_quant_config.json:3-1184`, `I/quant_config.py:25-34,49-68,76-78`, `N/model.py:132-162,533-553,763-824`.

§1.4의 HP 전체는 `skip`이다. TP 열은 `rep` 양쪽 복제, `voc` 어휘 행 분할, `EP` 전문가 축 분할, `col` 저장 축 0 분할, `row` 저장 축 1 분할, `skip` 언어 경로 제외다. 끝의 `8`은 로드 후 온라인 FP8 변환이다. TP별 근거와 런타임 패딩은 §4에 있다.

| 키 | i | 수 | shape | dtype | B | TP |
|---|---|---|---|---|---|---|
| `model.llm.attn_res.attn_queries.{i}` | A3 | 4 | `[3,2304]` | F32 | 110,592 | rep |
| `model.llm.attn_res.attn_queries.{i}` | A1 | 19 | `[2304]` | F32 | 175,104 | rep |
| `model.llm.attn_res.mlp_queries.{i}` | all | 24 | `[2304]` | F32 | 221,184 | rep |
| `model.llm.attn_res.output_query` | — | 1 | `[2304]` | F32 | 9,216 | rep |
| `model.llm.embed.weight` | — | 1 | `[201024,2304]` | BF16 | 926,318,592 | voc |
| `model.llm.embed_norm.weight` | — | 1 | `[2304]` | BF16 | 4,608 | rep |
| `model.llm.layers.{i}.attn.attn_sink_proj.weight` | all | 24 | `[24,2304]` | BF16 | 2,654,208 | col |
| `model.llm.layers.{i}.attn.gate_attn.weight` | all | 24 | `[3072,2304]` | BF16 | 339,738,624 | col |
| `model.llm.layers.{i}.attn.k_sconv.static_w` | G | 4 | `[4,1024]` | BF16 | 32,768 | row |
| `model.llm.layers.{i}.attn.k_sconv.weight` | L | 20 | `[1024,1,4]` | BF16 | 163,840 | col |
| `model.llm.layers.{i}.attn.k_sconv.weight_proj` | G | 4 | `[32,2304]` | BF16 | 589,824 | col |
| `model.llm.layers.{i}.attn.q_l2_clip.scale` | all | 24 | `[24,128]` | BF16 | 147,456 | col |
| `model.llm.layers.{i}.attn.rel_l2_clip.scale` | all | 24 | `[24,16]` | BF16 | 18,432 | col |
| `model.llm.layers.{i}.attn.rel_logits_proj.proj` | all | 24 | `[16,1024]` | BF16 | 786,432 | rep |
| `model.llm.layers.{i}.attn.v_sconv.static_w` | G | 4 | `[4,1024]` | BF16 | 32,768 | row |
| `model.llm.layers.{i}.attn.v_sconv.weight` | L | 20 | `[1024,1,4]` | BF16 | 163,840 | col |
| `model.llm.layers.{i}.attn.v_sconv.weight_proj` | G | 4 | `[32,2304]` | BF16 | 589,824 | col |
| `model.llm.layers.{i}.attn.wk_dv.weight` | all | 24 | `[1024,2304]` | BF16 | 113,246,208 | col |
| `model.llm.layers.{i}.attn.wo_ud.weight` | all | 24 | `[2304,3072]` | BF16 | 339,738,624 | row |
| `model.llm.layers.{i}.attn.wq_du.weight` | all | 24 | `[3072,2304]` | BF16 | 339,738,624 | col |
| `model.llm.layers.{i}.attn.wr_du.weight` | all | 24 | `[384,2304]` | BF16 | 42,467,328 | col |
| `model.llm.layers.{i}.attn.wv_dv.weight` | all | 24 | `[1024,2304]` | BF16 | 113,246,208 | col |
| `model.llm.layers.{i}.attn_norm.weight` | L | 20 | `[2304]` | BF16 | 92,160 | rep |
| `model.llm.layers.{i}.attn_sconv.weight` | all | 24 | `[2304,1,4]` | BF16 | 442,368 | rep |
| `model.llm.layers.{i}.controllers.attn.down_weight` | core | 12 | `[64,4608]` | BF16 | 7,077,888 | rep |
| `model.llm.layers.{i}.controllers.attn.forget_weight` | core | 12 | `[2304,64]` | BF16 | 3,538,944 | rep |
| `model.llm.layers.{i}.controllers.attn.gain_weight` | core | 12 | `[2304,64]` | BF16 | 3,538,944 | rep |
| `model.llm.layers.{i}.controllers.k.down_weight` | core | 12 | `[64,4608]` | BF16 | 7,077,888 | rep |
| `model.llm.layers.{i}.controllers.k.forget_weight` | core | 12 | `[2304,64]` | BF16 | 3,538,944 | rep |
| `model.llm.layers.{i}.controllers.k.gain_weight` | core | 12 | `[2304,64]` | BF16 | 3,538,944 | rep |
| `model.llm.layers.{i}.controllers.mlp.down_weight` | core | 12 | `[64,4608]` | BF16 | 7,077,888 | rep |
| `model.llm.layers.{i}.controllers.mlp.forget_weight` | core | 12 | `[2304,64]` | BF16 | 3,538,944 | rep |
| `model.llm.layers.{i}.controllers.mlp.gain_weight` | core | 12 | `[2304,64]` | BF16 | 3,538,944 | rep |
| `model.llm.layers.{i}.controllers.v.down_weight` | core | 12 | `[64,4608]` | BF16 | 7,077,888 | rep |
| `model.llm.layers.{i}.controllers.v.forget_weight` | core | 12 | `[2304,64]` | BF16 | 3,538,944 | rep |
| `model.llm.layers.{i}.controllers.v.gain_weight` | core | 12 | `[2304,64]` | BF16 | 3,538,944 | rep |
| `model.llm.layers.{i}.k_input_norm.weight` | G | 4 | `[2304]` | BF16 | 18,432 | rep |
| `model.llm.layers.{i}.mlp.experts.w13_weight` | NV | 20 | `[128,2304,1152]` | U8 | 6,794,772,480 | EP |
| `model.llm.layers.{i}.mlp.experts.w13_weight` | MX | 4 | `[128,2304,2304]` | F8_E4M3 | 2,717,908,992 | EP |
| `model.llm.layers.{i}.mlp.experts.w13_weight_amax` | NV | 20 | `[128]` | F32 | 10,240 | EP |
| `model.llm.layers.{i}.mlp.experts.w13_weight_outer_scale_denominator` | NV | 20 | `[1]` | F32 | 80 | rep |
| `model.llm.layers.{i}.mlp.experts.w13_weight_scale` | MX | 4 | `[128,2304,72]` | U8 | 84,934,656 | EP |
| `model.llm.layers.{i}.mlp.experts.w13_weight_scale` | NV | 20 | `[128,2304,144]` | F8_E4M3 | 849,346,560 | EP |
| `model.llm.layers.{i}.mlp.experts.w2_weight` | NV | 20 | `[128,2304,576]` | U8 | 3,397,386,240 | EP |
| `model.llm.layers.{i}.mlp.experts.w2_weight` | MX | 4 | `[128,2304,1152]` | F8_E4M3 | 1,358,954,496 | EP |
| `model.llm.layers.{i}.mlp.experts.w2_weight_amax` | NV | 20 | `[128]` | F32 | 10,240 | EP |
| `model.llm.layers.{i}.mlp.experts.w2_weight_outer_scale_denominator` | NV | 20 | `[1]` | F32 | 80 | rep |
| `model.llm.layers.{i}.mlp.experts.w2_weight_scale` | MX | 4 | `[128,2304,36]` | U8 | 42,467,328 | EP |
| `model.llm.layers.{i}.mlp.experts.w2_weight_scale` | NV | 20 | `[128,2304,72]` | F8_E4M3 | 424,673,280 | EP |
| `model.llm.layers.{i}.mlp.gate.bias` | all | 24 | `[128]` | F32 | 12,288 | rep |
| `model.llm.layers.{i}.mlp.gate.weight` | all | 24 | `[128,2304]` | BF16 | 14,155,776 | rep |
| `model.llm.layers.{i}.mlp_norm.weight` | all | 24 | `[2304]` | BF16 | 110,592 | rep |
| `model.llm.layers.{i}.mlp_sconv.weight` | all | 24 | `[2304,1,4]` | BF16 | 442,368 | rep |
| `model.llm.layers.{i}.q_input_norm.weight` | G | 4 | `[2304]` | BF16 | 18,432 | rep |
| `model.llm.layers.{i}.v_input_norm.weight` | G | 4 | `[2304]` | BF16 | 18,432 | rep |
| `model.llm.middle_cycle_cross_pass_kv_queries` | — | 1 | `[24,2304]` | F32 | 221,184 | rep |
| `model.llm.middle_cycle_cross_pass_queries` | — | 1 | `[24,2304]` | F32 | 221,184 | rep |
| `model.llm.norm.weight` | — | 1 | `[2304]` | BF16 | 4,608 | rep |
| `model.llm.unembed.weight` | — | 1 | `[201024,2304]` | BF16 | 926,318,592 | voc |
| `model.visual.backbone.embeddings.class_embedding` | — | 1 | `[1024]` | BF16 | 2,048 | skip |
| `model.visual.backbone.embeddings.cls_position_embedding` | — | 1 | `[1024]` | BF16 | 2,048 | skip |
| `model.visual.backbone.embeddings.patch_embedding.weight` | — | 1 | `[1024,1200]` | BF16 | 2,457,600 | skip |
| `model.visual.backbone.embeddings.position_embedding` | — | 1 | `[1024,1024]` | BF16 | 2,097,152 | skip |
| `model.visual.backbone.layers.{i}.ln_1.bias` | vis | 23 | `[1024]` | BF16 | 47,104 | skip |
| `model.visual.backbone.layers.{i}.ln_1.weight` | vis | 23 | `[1024]` | BF16 | 47,104 | skip |
| `model.visual.backbone.layers.{i}.ln_2.bias` | vis | 23 | `[1024]` | BF16 | 47,104 | skip |
| `model.visual.backbone.layers.{i}.ln_2.weight` | vis | 23 | `[1024]` | BF16 | 47,104 | skip |
| `model.visual.backbone.layers.{i}.ls_1.gamma` | vis | 23 | `[1024]` | BF16 | 47,104 | skip |
| `model.visual.backbone.layers.{i}.ls_2.gamma` | vis | 23 | `[1024]` | BF16 | 47,104 | skip |
| `model.visual.backbone.layers.{i}.mlp.c_fc.bias` | vis | 23 | `[4096]` | BF16 | 188,416 | skip |
| `model.visual.backbone.layers.{i}.mlp.c_fc.weight` | vis | 23 | `[4096,1024]` | BF16 | 192,937,984 | skip |
| `model.visual.backbone.layers.{i}.mlp.c_proj.bias` | vis | 23 | `[1024]` | BF16 | 47,104 | skip |
| `model.visual.backbone.layers.{i}.mlp.c_proj.weight` | vis | 23 | `[1024,4096]` | BF16 | 192,937,984 | skip |
| `model.visual.backbone.layers.{i}.self_attn.k_proj.bias` | vis | 23 | `[1024]` | BF16 | 47,104 | skip |
| `model.visual.backbone.layers.{i}.self_attn.k_proj.weight` | vis | 23 | `[1024,1024]` | BF16 | 48,234,496 | skip |
| `model.visual.backbone.layers.{i}.self_attn.out_proj.bias` | vis | 23 | `[1024]` | BF16 | 47,104 | skip |
| `model.visual.backbone.layers.{i}.self_attn.out_proj.weight` | vis | 23 | `[1024,1024]` | BF16 | 48,234,496 | skip |
| `model.visual.backbone.layers.{i}.self_attn.q_proj.bias` | vis | 23 | `[1024]` | BF16 | 47,104 | skip |
| `model.visual.backbone.layers.{i}.self_attn.q_proj.weight` | vis | 23 | `[1024,1024]` | BF16 | 48,234,496 | skip |
| `model.visual.backbone.layers.{i}.self_attn.v_proj.bias` | vis | 23 | `[1024]` | BF16 | 47,104 | skip |
| `model.visual.backbone.layers.{i}.self_attn.v_proj.weight` | vis | 23 | `[1024,1024]` | BF16 | 48,234,496 | skip |
| `model.visual.backbone.ln_pre.bias` | — | 1 | `[1024]` | BF16 | 2,048 | skip |
| `model.visual.backbone.ln_pre.weight` | — | 1 | `[1024]` | BF16 | 2,048 | skip |
| `model.visual.proj_in.weight` | — | 1 | `[4096,4096]` | BF16 | 33,554,432 | skip |
| `model.visual.proj_out.weight` | — | 1 | `[2304,4096]` | BF16 | 18,874,368 | skip |

### 1.3 DFlash2 81개 전수 목록

`HD:[8,8768)`의 모든 키는 BF16이다. 오프셋은 데이터 영역 기준이며 파일 바이트 주소에 8,768을 더한다. TP 열의 변환 표시는 `Q:223-254,438-443,487-545`, `Q2:187-203,258-271,484-498`, `Log:78-82`를 적용했다. 별도 임베딩, LM head, `mask_embedding` 키는 없다.

| # | 키 | shape | dtype | 시작 B | 크기 B | TP |
|---|---|---|---|---|---|---|
| 1 | `candidate_selector.hidden_projection.weight` | `[256,2304]` | BF16 | 0 | 1,179,648 | rep |
| 2 | `candidate_selector.predecessor_codebook` | `[201024,256]` | BF16 | 1,179,648 | 102,924,288 | rep |
| 3 | `candidate_selector.successor_codebook` | `[201024,256]` | BF16 | 104,103,936 | 102,924,288 | rep |
| 4 | `fc.weight` | `[2304,9216]` | BF16 | 207,028,224 | 42,467,328 | rep8 |
| 5 | `hidden_norm.weight` | `[2304]` | BF16 | 249,495,552 | 4,608 | rep |
| 6 | `layers.0.attention_conv.base_kernel` | `[2,2,2304]` | BF16 | 249,500,160 | 18,432 | rep |
| 7 | `layers.0.attention_conv.kernel_projection.weight` | `[576,2304]` | BF16 | 249,518,592 | 2,654,208 | rep8 |
| 8 | `layers.0.input_layernorm.weight` | `[2304]` | BF16 | 252,172,800 | 4,608 | rep |
| 9 | `layers.0.mlp.down_proj.weight` | `[2304,6912]` | BF16 | 252,177,408 | 31,850,496 | row8 |
| 10 | `layers.0.mlp.gate_proj.weight` | `[6912,2304]` | BF16 | 284,027,904 | 31,850,496 | col8 |
| 11 | `layers.0.mlp.up_proj.weight` | `[6912,2304]` | BF16 | 315,878,400 | 31,850,496 | col8 |
| 12 | `layers.0.mlp_conv.base_kernel` | `[2,2,2304]` | BF16 | 347,728,896 | 18,432 | rep |
| 13 | `layers.0.mlp_conv.kernel_projection.weight` | `[576,2304]` | BF16 | 347,747,328 | 2,654,208 | rep8 |
| 14 | `layers.0.post_attention_layernorm.weight` | `[2304]` | BF16 | 350,401,536 | 4,608 | rep |
| 15 | `layers.0.self_attn.k_norm.weight` | `[128]` | BF16 | 350,406,144 | 256 | rep |
| 16 | `layers.0.self_attn.k_proj.weight` | `[1024,2304]` | BF16 | 350,406,400 | 4,718,592 | col8 |
| 17 | `layers.0.self_attn.o_proj.weight` | `[2304,4096]` | BF16 | 355,124,992 | 18,874,368 | row8 |
| 18 | `layers.0.self_attn.q_norm.weight` | `[128]` | BF16 | 373,999,360 | 256 | rep |
| 19 | `layers.0.self_attn.q_proj.weight` | `[4096,2304]` | BF16 | 373,999,616 | 18,874,368 | col8 |
| 20 | `layers.0.self_attn.v_proj.weight` | `[1024,2304]` | BF16 | 392,873,984 | 4,718,592 | col8 |
| 21 | `layers.1.attention_conv.base_kernel` | `[2,2,2304]` | BF16 | 397,592,576 | 18,432 | rep |
| 22 | `layers.1.attention_conv.kernel_projection.weight` | `[576,2304]` | BF16 | 397,611,008 | 2,654,208 | rep8 |
| 23 | `layers.1.input_layernorm.weight` | `[2304]` | BF16 | 400,265,216 | 4,608 | rep |
| 24 | `layers.1.mlp.down_proj.weight` | `[2304,6912]` | BF16 | 400,269,824 | 31,850,496 | row8 |
| 25 | `layers.1.mlp.gate_proj.weight` | `[6912,2304]` | BF16 | 432,120,320 | 31,850,496 | col8 |
| 26 | `layers.1.mlp.up_proj.weight` | `[6912,2304]` | BF16 | 463,970,816 | 31,850,496 | col8 |
| 27 | `layers.1.mlp_conv.base_kernel` | `[2,2,2304]` | BF16 | 495,821,312 | 18,432 | rep |
| 28 | `layers.1.mlp_conv.kernel_projection.weight` | `[576,2304]` | BF16 | 495,839,744 | 2,654,208 | rep8 |
| 29 | `layers.1.post_attention_layernorm.weight` | `[2304]` | BF16 | 498,493,952 | 4,608 | rep |
| 30 | `layers.1.self_attn.k_norm.weight` | `[128]` | BF16 | 498,498,560 | 256 | rep |
| 31 | `layers.1.self_attn.k_proj.weight` | `[1024,2304]` | BF16 | 498,498,816 | 4,718,592 | col8 |
| 32 | `layers.1.self_attn.o_proj.weight` | `[2304,4096]` | BF16 | 503,217,408 | 18,874,368 | row8 |
| 33 | `layers.1.self_attn.q_norm.weight` | `[128]` | BF16 | 522,091,776 | 256 | rep |
| 34 | `layers.1.self_attn.q_proj.weight` | `[4096,2304]` | BF16 | 522,092,032 | 18,874,368 | col8 |
| 35 | `layers.1.self_attn.v_proj.weight` | `[1024,2304]` | BF16 | 540,966,400 | 4,718,592 | col8 |
| 36 | `layers.2.attention_conv.base_kernel` | `[2,2,2304]` | BF16 | 545,684,992 | 18,432 | rep |
| 37 | `layers.2.attention_conv.kernel_projection.weight` | `[576,2304]` | BF16 | 545,703,424 | 2,654,208 | rep8 |
| 38 | `layers.2.input_layernorm.weight` | `[2304]` | BF16 | 548,357,632 | 4,608 | rep |
| 39 | `layers.2.mlp.down_proj.weight` | `[2304,6912]` | BF16 | 548,362,240 | 31,850,496 | row8 |
| 40 | `layers.2.mlp.gate_proj.weight` | `[6912,2304]` | BF16 | 580,212,736 | 31,850,496 | col8 |
| 41 | `layers.2.mlp.up_proj.weight` | `[6912,2304]` | BF16 | 612,063,232 | 31,850,496 | col8 |
| 42 | `layers.2.mlp_conv.base_kernel` | `[2,2,2304]` | BF16 | 643,913,728 | 18,432 | rep |
| 43 | `layers.2.mlp_conv.kernel_projection.weight` | `[576,2304]` | BF16 | 643,932,160 | 2,654,208 | rep8 |
| 44 | `layers.2.post_attention_layernorm.weight` | `[2304]` | BF16 | 646,586,368 | 4,608 | rep |
| 45 | `layers.2.self_attn.k_norm.weight` | `[128]` | BF16 | 646,590,976 | 256 | rep |
| 46 | `layers.2.self_attn.k_proj.weight` | `[1024,2304]` | BF16 | 646,591,232 | 4,718,592 | col8 |
| 47 | `layers.2.self_attn.o_proj.weight` | `[2304,4096]` | BF16 | 651,309,824 | 18,874,368 | row8 |
| 48 | `layers.2.self_attn.q_norm.weight` | `[128]` | BF16 | 670,184,192 | 256 | rep |
| 49 | `layers.2.self_attn.q_proj.weight` | `[4096,2304]` | BF16 | 670,184,448 | 18,874,368 | col8 |
| 50 | `layers.2.self_attn.v_proj.weight` | `[1024,2304]` | BF16 | 689,058,816 | 4,718,592 | col8 |
| 51 | `layers.3.attention_conv.base_kernel` | `[2,2,2304]` | BF16 | 693,777,408 | 18,432 | rep |
| 52 | `layers.3.attention_conv.kernel_projection.weight` | `[576,2304]` | BF16 | 693,795,840 | 2,654,208 | rep8 |
| 53 | `layers.3.input_layernorm.weight` | `[2304]` | BF16 | 696,450,048 | 4,608 | rep |
| 54 | `layers.3.mlp.down_proj.weight` | `[2304,6912]` | BF16 | 696,454,656 | 31,850,496 | row8 |
| 55 | `layers.3.mlp.gate_proj.weight` | `[6912,2304]` | BF16 | 728,305,152 | 31,850,496 | col8 |
| 56 | `layers.3.mlp.up_proj.weight` | `[6912,2304]` | BF16 | 760,155,648 | 31,850,496 | col8 |
| 57 | `layers.3.mlp_conv.base_kernel` | `[2,2,2304]` | BF16 | 792,006,144 | 18,432 | rep |
| 58 | `layers.3.mlp_conv.kernel_projection.weight` | `[576,2304]` | BF16 | 792,024,576 | 2,654,208 | rep8 |
| 59 | `layers.3.post_attention_layernorm.weight` | `[2304]` | BF16 | 794,678,784 | 4,608 | rep |
| 60 | `layers.3.self_attn.k_norm.weight` | `[128]` | BF16 | 794,683,392 | 256 | rep |
| 61 | `layers.3.self_attn.k_proj.weight` | `[1024,2304]` | BF16 | 794,683,648 | 4,718,592 | col8 |
| 62 | `layers.3.self_attn.o_proj.weight` | `[2304,4096]` | BF16 | 799,402,240 | 18,874,368 | row8 |
| 63 | `layers.3.self_attn.q_norm.weight` | `[128]` | BF16 | 818,276,608 | 256 | rep |
| 64 | `layers.3.self_attn.q_proj.weight` | `[4096,2304]` | BF16 | 818,276,864 | 18,874,368 | col8 |
| 65 | `layers.3.self_attn.v_proj.weight` | `[1024,2304]` | BF16 | 837,151,232 | 4,718,592 | col8 |
| 66 | `layers.4.attention_conv.base_kernel` | `[2,2,2304]` | BF16 | 841,869,824 | 18,432 | rep |
| 67 | `layers.4.attention_conv.kernel_projection.weight` | `[576,2304]` | BF16 | 841,888,256 | 2,654,208 | rep8 |
| 68 | `layers.4.input_layernorm.weight` | `[2304]` | BF16 | 844,542,464 | 4,608 | rep |
| 69 | `layers.4.mlp.down_proj.weight` | `[2304,6912]` | BF16 | 844,547,072 | 31,850,496 | row8 |
| 70 | `layers.4.mlp.gate_proj.weight` | `[6912,2304]` | BF16 | 876,397,568 | 31,850,496 | col8 |
| 71 | `layers.4.mlp.up_proj.weight` | `[6912,2304]` | BF16 | 908,248,064 | 31,850,496 | col8 |
| 72 | `layers.4.mlp_conv.base_kernel` | `[2,2,2304]` | BF16 | 940,098,560 | 18,432 | rep |
| 73 | `layers.4.mlp_conv.kernel_projection.weight` | `[576,2304]` | BF16 | 940,116,992 | 2,654,208 | rep8 |
| 74 | `layers.4.post_attention_layernorm.weight` | `[2304]` | BF16 | 942,771,200 | 4,608 | rep |
| 75 | `layers.4.self_attn.k_norm.weight` | `[128]` | BF16 | 942,775,808 | 256 | rep |
| 76 | `layers.4.self_attn.k_proj.weight` | `[1024,2304]` | BF16 | 942,776,064 | 4,718,592 | col8 |
| 77 | `layers.4.self_attn.o_proj.weight` | `[2304,4096]` | BF16 | 947,494,656 | 18,874,368 | row8 |
| 78 | `layers.4.self_attn.q_norm.weight` | `[128]` | BF16 | 966,369,024 | 256 | rep |
| 79 | `layers.4.self_attn.q_proj.weight` | `[4096,2304]` | BF16 | 966,369,280 | 18,874,368 | col8 |
| 80 | `layers.4.self_attn.v_proj.weight` | `[1024,2304]` | BF16 | 985,243,648 | 4,718,592 | col8 |
| 81 | `norm.weight` | `[2304]` | BF16 | 989,962,240 | 4,608 | rep |

### 1.4 별도 MTP 54개

`HP:[8,5672)` 전체다. `{i}`는 0,1,2다. `M/config.json:90-117`의 3층·Markov head를 DFlash2의 5층·selector와 혼용하지 않는다. `I/speculator_config.py:17-35`, `D/config.json:2-23,42-45`.

| 키 | 수 | shape | dtype | 합계 B |
|---|---|---|---|---|
| `fuse_weight` | 1 | `[4,4]` | BF16 | 32 |
| `layers.{i}.dflare_norm.weight` | 3 | `[2304]` | BF16 | 13,824 |
| `layers.{i}.input_layernorm.weight` | 3 | `[2304]` | BF16 | 13,824 |
| `layers.{i}.mlp.down_proj.weight` | 3 | `[2304,9216]` | BF16 | 127,401,984 |
| `layers.{i}.mlp.gate_proj.weight` | 3 | `[9216,2304]` | BF16 | 127,401,984 |
| `layers.{i}.mlp.up_proj.weight` | 3 | `[9216,2304]` | BF16 | 127,401,984 |
| `layers.{i}.post_attention_layernorm.weight` | 3 | `[2304]` | BF16 | 13,824 |
| `layers.{i}.self_attn.k_norm.weight` | 3 | `[128]` | BF16 | 768 |
| `layers.{i}.self_attn.k_norm_ctx.weight` | 3 | `[128]` | BF16 | 768 |
| `layers.{i}.self_attn.k_proj.weight` | 3 | `[1024,2304]` | BF16 | 14,155,776 |
| `layers.{i}.self_attn.k_proj_ctx.weight` | 3 | `[1024,2304]` | BF16 | 14,155,776 |
| `layers.{i}.self_attn.o_proj.weight` | 3 | `[2304,3072]` | BF16 | 42,467,328 |
| `layers.{i}.self_attn.q_norm.weight` | 3 | `[128]` | BF16 | 768 |
| `layers.{i}.self_attn.q_proj.weight` | 3 | `[3072,2304]` | BF16 | 42,467,328 |
| `layers.{i}.self_attn.v_proj.weight` | 3 | `[1024,2304]` | BF16 | 14,155,776 |
| `layers.{i}.self_attn.v_proj_ctx.weight` | 3 | `[1024,2304]` | BF16 | 14,155,776 |
| `markov_head.dflare_norm.weight` | 1 | `[2304]` | BF16 | 4,608 |
| `markov_head.hidden_out.bias` | 1 | `[2304]` | BF16 | 4,608 |
| `markov_head.hidden_out.weight` | 1 | `[2304,256]` | BF16 | 1,179,648 |
| `markov_head.markov_w1.weight` | 1 | `[201024,256]` | BF16 | 102,924,288 |
| `markov_head.rnn_proj.bias` | 1 | `[768]` | BF16 | 1,536 |
| `markov_head.rnn_proj.weight` | 1 | `[768,5120]` | BF16 | 7,864,320 |
| `mask_embed` | 1 | `[2304]` | BF16 | 4,608 |
| `norm.weight` | 1 | `[2304]` | BF16 | 4,608 |

## 2. 전문가 가중치와 활성화의 비트 계약

### 2.1 로드 및 논리 주소

`M/config.json:118-121`은 상위 표기다. `I/quant_config.py:25-34,49-50,56-78`이 Inkling2로 재지정하고 `M/hf_quant_config.json:1089-1173`의 `w13_weight` 집합으로 물리층별 형식을 정한다. `N/model.py:213-218,795-805`, `N/moe.py:96-134,150-158,183-206,234-259`, `O/__init__.py:6-13` 기준 SM120/auto는 원본 행 순서를 유지한다. SM100용 shuffle이나 scale swizzle을 파일에 적용하지 않는다.

아래 `e,n,k`는 전문가, 출력 행, 입력 열이다. `(N,K)=(2304,2304)`는 w13, `(2304,1152)`는 w2. C 순서, 최하위 축 연속, 전역 파일에서 `r=e*N+n`, 분할 후 `r=(e-64*rank)*N+n`. 64비트 주소를 사용한다. `w13[2j,:]`가 gate, `w13[2j+1,:]`가 up, `0≤j<1152`다. `O/activation.py:63-79,220-227`의 little-endian BF16 pair와 `O/moe_sm120.py:43-74,122-156` 참조.

### 2.2 NVFP4, 물리 0..19

- `u=W_bytes[r*(K/2)+(k>>1)]`, `c=(u >> (4*(k&1))) & 15`. 짝수 k는 low, 홀수는 high. `E2(c)=(-1)^(c>>3) * [0,0.5,1,1.5,2,3,4,6][c&7]`. 부호 있는 0 포함. PTX `cvt.rn.satfinite.e2m1x2.f32 dst,high,low`. `O/nvfp4.py:27-84,132-161`, `O/moe_sm120.py:45-69`.
- `s=E4(weight_scale[r*(K/16)+(k>>4)])`. 한 행에서 연속 16열마다 1 B. 흔히 UE4M3라고 부르는 비음수 scale의 **저장 dtype은 F8_E4M3 (e4m3fn)** 이다. E4 바이트 u에서 `a=(u>>3)&15, b=u&7`. 크기는 `a==0 ? b*2^-9 : (8+b)*2^(a-10)`, 부호는 bit 7, `a=15,b=7`은 NaN, 유한 최댓값 448. scale에 임의로 부호 비트를 지우거나 exponent bias를 바꾸지 않는다. `M/hf_quant_config.json:1090-1099,1142-1147`, `N/moe.py:109-134`, `O/nvfp4.py:98-107`.
- **디코더 방향**은 `W[e,n,k]=E2(c) * s * g_w[e]`. `g_w[e]=float32(w*_weight_amax[e])/float32(w*_weight_outer_scale_denominator[0])`이며 `w*` 자리에 해당 w13 또는 w2를 쓴다. `weight_scale_2`라는 키는 HM에 **0개**다. 이 이름을 내부적으로 쓴다면 위 **양의 곱셈 계수**를 담는다. 분모는 투영별 스칼라, 분자는 전문가별이다. `N/moe.py:121-134,204-219,234-259`의 일반 변환과 아래 SM120 실행식을 함께 확인한다.
- HM에 `input_scale`도 **0개**다. w13 입력은 라우터가 보는 BF16 행, w2 입력은 §3의 γ까지 곱한 뒤 BF16으로 반올림한 전문가 행이다. 두 번 독립적으로 동적 양자화한다. `a_x=max_k abs(x_k)`, `enc=min(div_rn(1536,a_x),FLT_MAX)`, `dec=div_rn(1,enc)`, `g_x=a_x*(1/1536)`. 16열마다 `d∈{6,4}`에 대해 `s_d=E4_RNE(min(maxabs16*(enc*(1/d)),448))`, `z_d=E2_RNE_sat(x*min(div_rn(1,s_d*dec),FLT_MAX))`. `Σ16 |(z_d*s_d)*g_x−x|`를 이웃 쌍부터 트리 합산한다. 오차가 **엄격히** 작을 때만 d=4를 택한다. 영행은 0으로 복원한다. `O/nvfp4.py:87-129,154-205,227-247`, `O/moe.py:308-344,396-419`, `O/activation.py:149-188,229-253`.
- SM120은 FP32 `acc=Σk (z_x*s_x)*(E2(c)*s)`를 `dot_scaled`로 구하고 `BF16((acc*1) * ((a_x*amax_w[e])*rcp_rn(1536*denominator)))`를 쓴다. `ExpertScale=ones`의 이유가 이 결합된 `RowScale`이다. 별도 g_w를 또 곱하지 않는다. w13은 `O/moe.py:348-355,651-665,699-704,845-852`, w2는 `O/activation.py:108-119,154-174`, 공통 `N/moe.py:243-259,277-291,396-410`, `O/moe_sm120.py:43-74,204-234`.

### 2.3 MXFP8, 물리 20..23

`u=W_bytes[r*K+k]`, `b=weight_scale[r*(K/32)+(k>>5)]`. FP32 복원값은 **`E4(u) * 2^(int(b)−127)`**. UE8M0 코드 0은 `2^-127`(FP32 비트 `0x00400000`), 127은 1, 254는 `2^127`이다. 255는 인코더의 NaN 표식이므로 유한 모델 입력에서 오류 처리한다. SM120의 단순 `b<<23`은 255에서 +∞를 만든다. `M/hf_quant_config.json:1150-1172`의 훈련 변환 `[32,32]`와 무관하게 **저장 주소는 매 출력 행마다** 계산한다. `N/moe.py:109-126,234-238`, `O/moe_sm120.py:77-90,122-156`.

입력 양쪽 GEMM에 같은 규칙을 쓴다. 각 32열에서 `r0=maxabs32*(1/448)`, `b=0` if `r0≤2^-127`, 그 외 `min(254,127+ceil(log2(r0)))`. 정확히는 FP32 비트에 `0x007fffff`를 더해 지수 8비트를 뽑고 상기 경계를 적용한다. `E4_RNE(clamp(x*2^(127−b),−448,448))`로 저장한다. SM120은 가중치와 입력 각각 복원 후 **BF16** 캐스팅, FP32 누산, BF16 출력이다. 추가 outer scale은 없다. `O/mxfp8.py:14-30,53-69`, `O/moe.py:340-355,916-927`, `O/activation.py:97-104,234-253`, `O/moe_sm120.py:148-156,172-203`.

전문가별 타일로 정렬한 **활성화** scale만 다음 주소를 쓴다. `r`은 패딩 포함 목적 행, `c`는 그룹 번호, `C=K/group`. `TILE≥128`이면 `((r//128)*(C//4)+c//4)*512+(r%32)*16+((r//32)%4)*4+c%4`, `0<TILE<128`이면 `((r//8)*(C//4)+c//4)*32+(r%8)*4+c%4`, 일반 배열은 `r*C+c`. `O/block_scales.py:34-44`, `O/moe_sm120.py:52-67,132-149`.

### 2.4 실제 블록 검산

아래는 HM의 `model.llm.layers.{i}.mlp.experts.w13_weight` 및 같은 키 뒤에 붙인 suffix다. 모두 `e=n=0`인 첫 그룹의 **파일 절대 주소**이며 hex는 파일 순서다. §1.1의 `hm,m`을 사용한다.

| i | 주소 B | 필드 | bytes (hex) |
|---|---:|---|---|
| 0 | 9,206,458,464 | weight | `f2 c4 8c d5 03 54 1a 1c` |
| 0 | 3,855,575,136 | _scale | `75` |
| 0 | 664,512 | _amax | `fa 0d f8 3d` |
| 0 | 665,024 | _outer_scale_denominator | `00 00 28 45` |
| 20 | 4,683,688,032 | weight | `73 61 69 6d 6e 62 f1 e6 70 f8 e2 db dc 62 69 54 5d 5d f1 70 e1 64 70 ca 59 df f4 ea e4 72 f0 cf` |
| 20 | 15,831,361,632 | _scale | `73` |

```python
import struct
def e4(u):
    a, b = (u >> 3) & 15, u & 7
    assert (a, b) != (15, 7)
    return (-1 if u & 128 else 1) * (b*2.**-9 if not a else (8+b)*2.**(a-10))
with (m / "model-00001-of-00001.safetensors").open("rb") as f:
    for i in (0, 20):
        name = f"model.llm.layers.{i}.mlp.experts.w13_weight"
        def read(suffix, count):
            f.seek(148416 + hm[name + suffix]["data_offsets"][0])
            return f.read(count)
        w, b = read("", 8 if i == 0 else 32), read("_scale", 1)[0]
        if i == 0:
            a, d = (struct.unpack("<f", read(s, 4))[0]
                    for s in ("_amax", "_outer_scale_denominator"))
            y = [(-1 if c & 8 else 1)*[0,.5,1,1.5,2,3,4,6][c&7]*e4(b)*a/d
                 for u in w for c in (u & 15, u >> 4)]
        else:
            y = [e4(u)*2.**(b-127) for u in w]
        assert all(map(math.isfinite, y))
        print(i, y[:2], min(y), max(y))
    def floats(suffix):
        for key, entry in hm.items():
            if key.endswith(suffix):
                lo, hi = entry["data_offsets"]
                f.seek(148416 + lo)
                yield from struct.unpack(f"<{(hi-lo)//4}f", f.read(hi-lo))
    am, den = list(floats("_amax")), list(floats("_outer_scale_denominator"))
    assert len(am) == 5120 and all(math.isfinite(x) and x > 0 for x in am)
    assert den == [2688.] * 40
    assert not any(k.endswith(("weight_scale_2","input_scale")) for k in hm)
    print(min(am), max(am), set(den))
```

Python 실측값(반올림 전 실수식)에서 L0은 `s=208, a=0.1211204081773758, d=2688, g_w≈4.5059675661e−5`. `f2`의 첫 두 값은 `+0.0093724125, −0.0562344752`, 16개 범위는 `[−0.0562344752, +0.0281172376]`다. HM의 모든 w13/w2에서 5,120개 amax는 `[0.1014291793,0.8520593643]`, 40개 분모는 전부 2688이었다. L20은 `b=115`, 배율 `1/4096`, 첫 두 값 `0.04296875, 0.0087890625`, 32개 범위 `[−0.0625,+0.04296875]`다. 두 표본 모두 유한하고 NV 표본은 해당 전문가 amax 이내다. 이 검사는 두 블록의 복원 방향을 검사하며 전체 파일의 수치 품질을 보증하지 않는다.

## 3. 타깃 한 번의 정방향

### 3.1 차원, 정밀도, 순회

`T`는 이번 호출의 실제 토큰 행 수, `t`는 요청 안의 0 기반 절대 위치, `i`는 물리층, `v`는 0 기반 방문 번호, `p`는 코어 패스다. `H=2304, D=128, R=16, ε=10^-6`. `B(x)`는 BF16으로 한 번 반올림, `F(x)`는 FP32 승격, `L(x,W)=B(x Wᵀ)`는 BF16 피연산자·FP32 누산, `LF`는 FP32 결과다. 따로 표시하지 않은 합·곱·지수·내적은 FP32다. `σ(x)=1/(1+exp(−x))`. 계층 키는 `model.llm.layers.{i}.` 이하로 쓴다.

`u(x)=x*rsqrt(Σx²/width+ε)`, `RN(x,w)=B(u(F(x))*F(w))`. 마지막 축별이며 평균을 빼지 않고 **w 그대로** 곱한다. `1+w` 오프셋과 bias는 없다. `rsqrt.approx.f32` 사용. 정수 ID에서 vocab-shard lookup → 소유하지 않은 행 0 → TP 합 → `X=RN(embed[id],embed_norm.weight)`, `X:[T,H]`. 임베딩 배율은 1. 최초 층의 `attn_norm`은 이와 별개의 두 번째 norm이다. 근거 `M/config.json:8-27,50-73`, `I/configs.py:60-72,138-181`, `N/model.py:105-129,264-275,308-309,574-592,744-755`, `O/norm.py:14-70`, `O/linear.py:21-40`.

| 방문 v (양 끝 포함) | 물리 i | p | Global 방문 | 메시지 원천 |
|---|---|---|---|---|
| 0..5 | v | 0 | 5 | 없음 |
| 6..17 | v | 0 | 11,17 | 없음 |
| 18..29 | v−12 | 1 | 23,29 | p=0의 두 코어 블록 |
| 30..41 | v−24 | 2 | 35,41 | p=1의 두 코어 블록 |
| 42..47 | v−24 | 0 | 47 | 없음, p=2 상태를 계속 사용 |

물리 `5,11,17,23`만 Global이다. 나머지 **40회**는 SWA. MXFP8은 방문 44..47에만 등장한다. `is_varloop=false`, `loop_share_cache=false`. 모든 방문은 같은 토큰의 동일 t를 쓰며 코어에서 가중치만 공유한다. `(request,i,p)`마다 독립적인 KV 및 네 conv 스트림을 갖는다. `M/config.json:28-56,67-73`, `I/configs.py:143-181`, `N/model.py:174-205`, `N/loop.py:140-158,332-412`, `N/attention.py:167-180,267-289,326-331`.

### 3.2 AttnRes와 패스 간 게이트

`Mix(S,q)`는 토큰 축과 독립적으로 **같은 토큰의 깊이 방향** 소스 목록 S를 혼합한다. q가 여러 행이면 각 행마다 아래를 수행한다. 저장된 `attn_res.*` 및 교차 패스 질의는 로드 때 FP32로 `1/√2304=1/48`을 **한 번** 곱한다. 아래 q는 이미 스케일된 값이다. 파일의 `[2304]` 질의는 `[1,2304]`로 view하고, Q개 질의에 대한 `Mix`의 반환 shape은 `[Q,T,2304]`다.

```text
x_j = F(S[j])                                    # 선택적 마지막 합은 FP32
a_j = rsqrt(fma(sum_d x_j[d]^2, 1/2304, 1e-6))
z_j = dot(q,x_j) * a_j
e_j = exp(z_j - max_j z_j)
inv = 1 / sum_j e_j
Mix = (sum_j (e_j * a_j) * x_j) * inv             # FP32, 소스 순서 FMA
```

`attn_res_normalize_values=true`이므로 분모에는 `a_j`를 넣지 않고 value에 한 번 더 적용한다. 결과에 norm을 요청하면 `RN(Mix,w)`를 한 뒤에만 BF16으로 내린다. 게이트 전 목적지와 메시지는 FP32로 유지한다. `norm_weight=None, norm_eps=0`인 호출도 소스별 ε는 `1e−6`이다. `N/model.py:132-162`, `O/attn_res.py:20-31,89-119,212-246,249-311`, `O/conv_mix.py:90-119`.

누산 순서까지 맞추려면 `T*Q≤256`일 때 2048개와 나머지 256개를 별도 축소한 뒤 두 FP32 합을 더한다. 그보다 크면 1024 lane에 d, d+1024, d+2048 순으로 각 제곱·내적을 FMA 누적한 후 lane을 합친다. 범위 밖은 0이다. 후자의 출력 norm은 1024개씩 부분 제곱합을 차례로 더한다. 소스 수는 다음 2의 거듭제곱으로 패딩하며 무효 logit은 −∞다. `O/attn_res.py:34-55,89-166,203-246,291-311`.

`j=i−6`, `U=model.llm.middle_cycle_cross_pass_queries`, `Vq=model.llm.middle_cycle_cross_pass_kv_queries`라 두면 이전 패스의 완성된 코어 두 블록 `bank=[C6..11,C12..17]`에 다음 질의를 적용한다. `p=0`은 모든 controller를 건너뛴다. `p=1,2`는 **같은** 물리층의 다음 키를 재사용한다. 체크포인트에 pass별 가중치 suffix가 없다.

| 스트림 s | 메시지 `m_s=Mix(bank,·)`에 넣을 질의 | 게이트 가중치 접두사 | 마지막 norm |
|---|---|---|---|
| q | `U[2j]/48` | `controllers.attn.` | local `attn_norm` 또는 `q_input_norm` |
| k | `Vq[2j]/48` | `controllers.k.` | local `attn_norm` 또는 `k_input_norm` |
| v | `Vq[2j+1]/48` | `controllers.v.` | local `attn_norm` 또는 `v_input_norm` |
| mlp | `U[2j+1]/48` | `controllers.mlp.` | `mlp_norm` |

```text
Blend_s(d,m,w):
    z = concat(B(u(d)), B(u(m)))                  # 두 개의 2304 RMS, gamma 없음
    h = L(z, down_weight[64,4608])                # 중간 활성화 없음
    g = tanh(LF(h, gain_weight[2304,64]))
    f = tanh(LF(h, forget_weight[2304,64]))
    y = (1 - f)*d + g*m                          # d,m은 정규화 이전 FP32
    return RN(y,w)
```

네 스트림을 쌓는 순서 `[attn,k,v,mlp]`, up 결합은 `[gain,forget]`. `N/loop.py:39-68,82-108,117-137,162-190,239-266,291-296`, `O/loop.py:30-63,67-72,98-125,133-155`.

### 3.3 실행 순서와 잔차 갱신

`S`는 완성 소스 목록, `P`는 그 뒤에 놓이는 BF16 부분 블록이다. `S+[P]` 표기는 목록 연결이다. 입력의 마지막 원소를 깊이 방향으로 읽고, 첫 층에서 이를 보존한 뒤 새 부분 블록을 연다. 아래는 `N/loop.py:203-211,213-330,338-412`의 다음 층 mix 선계산을 소비 위치로 옮긴 동치 순서다. `N/sconv.py:151-204`, `O/sconv.py:383-393`, `O/conv_mix.py:95-119`, `N/moe.py:304-312` 참조.

```text
S = []
P = X
aux = []
for (v,i,p) in visits_of_3_1:
    local = i not in {5,11,17,23}
    if i == 6 and p == 0:
        pre = (copy(S), clone(P))                  # S=[X], P=출력 0..5
    if i == 6 and p > 0:
        bank = clone([S[2], P])                    # 직전 코어 두 블록만, 덮어쓰기 전
        (S,P) = clone(pre)                         # 재시작, KV/conv는 되감지 않음
    if v in {5,23,41}: aux.append(clone(P))        # 이번 층의 연산 전

    if i == 0:
        xq = xk = xv = RN(P,attn_norm.weight)
    else:
        Dst = Mix(S+[P], attn_res.attn_queries[i-1])
        dQ,dK,dV = broadcast_3(Dst[0]) if local else (Dst[0],Dst[1],Dst[2])
        wQ,wK,wV = broadcast_3(attn_norm.weight) if local else
                   (q_input_norm.weight,k_input_norm.weight,v_input_norm.weight)
        if p > 0:
            mq,mk,mv,mm = Mix(bank, message_queries[i-6])
            xq,xk,xv = Blend_q(dQ,mq,wQ), Blend_k(dK,mk,wK), Blend_v(dV,mv,wV)
        else:
            xq,xk,xv = RN(dQ,wQ), RN(dK,wK), RN(dV,wV)

    a_local = AttentionRank(xq,xk,xv,i,p,t)        # §3.4–3.5, wo까지
    a_raw = AllReduceSUM_BF16(a_local)
    A = StaticConv(a_raw,attn_sconv.weight)        # BF16, a_raw를 캐시
    first = (i % 6 == 0)
    if first:
        S.append(P)                                # 이후 P 대입과 alias 금지
        R0 = F(A)
    else:
        R0 = F(P) + F(A)                           # 중간 BF16 반올림 금지
    dM = Mix(S+[R0], attn_res.mlp_queries[i])[0]
    z = Blend_mlp(dM,mm,mlp_norm.weight) if p > 0 else RN(dM,mlp_norm.weight)
    m_local = ExpertsRank(z,i)                     # §3.6, combine까지
    m_raw = AllReduceSUM_BF16(m_local)
    M = StaticConv(m_raw,mlp_sconv.weight)         # BF16, m_raw를 캐시
    P = B(R0 + F(M))

Y = RN(Mix(S+[P],attn_res.output_query)[0],model.llm.norm.weight)
aux.append(Y)                                      # v=48
```

즉 `i=0,6,12,18`에서만 블록 경계가 생긴다. 종료 시 소스는 순서대로 `[X,0..5,6..11(p2),12..17(p2),18..23]`다. `stack` 최대 `[5,T,2304]`. `i=17` 이후 다음 방문이 `i=6`이면 이전 상태의 다음 입력을 사용하지 않는다. `attn_queries[5]`와 복원한 pre로 계산한 FP32 `prelude_dests`를 사용한다. `N/loop.py:363-395`.

### 3.4 네 개의 causal short convolution과 캐시 경계

너비 `W=4`. 각 토큰 행에서 채널별로 다음을 계산한다. 모든 `X[t]`는 **conv 입력** BF16이다. 과거 세 항은 같은 요청·방문·스트림에서 가져온다. 커널 내부 FP32로 tap을 순서대로 누산하고 현재 입력을 한 번 더 더한다.

```text
StaticConv(X,w)[t,c] =
    B((sum_{j=0..3} F(w[c,0,j])*F(X[t-3+j,c]) + F(X[t,c])) / sqrt(5))
DynamicConv(X,src,static_w,weight_proj)[t,c]:
    delta = reshape(L(src[t],weight_proj),[nKV,4])
    h = c // 128
    tap_l = F(static_w[l,c]) + F(delta[h,l])
    return B((sum_{l=0..3} tap_l*F(X[t-l,c]) + F(X[t,c])) / 3)
```

- `attn_sconv`, `mlp_sconv`와 local K/V는 static(과거→현재), Global K/V는 dynamic(현재→과거)이다. 동적 계수는 **현재** 토큰의 해당 `xk` 또는 `xv`에서 만들고 동일 head의 128채널에 방송한다. 두 종류 모두 channel mixing, bias, 활성화가 없다. `N/sconv.py:41-110`, `N/attention.py:279-289,392-404`, `O/sconv.py:3-22,128-184,256-267,296-302,443-462,818-831,983-986`.
- 요청의 이번 호출 절대 시작 `b`, 현재 행 `r`라 할 때 `s=t−lag<0`이면 0, `s≥b`이면 현재 호출 입력 행 `r−lag`, 그 외는 `block_table[req,s//N]`의 `s%N`이다. prefill 중간 및 chunk 첫 행, 단일 decode, 8행 verify 모두 같다. batch 내 이전 요청의 행을 참조하지 않는다. slot 0번 블록은 null, conv 저장은 `valid && slot≥N`일 때만 한다. prefix hit h는 모든 스트림의 `[max(0,h−3),h)`가 필요하다. `O/sconv.py:33-92,128-164,256-267`, `C:51-67,218-273`.
- TP=2에서 방문별 논리 view는 `BF16[num_blocks,4,N,2048]`이다. `N`은 실제 page의 토큰 수, 기본 spec은 4이며 통합 후 `cache.shape[2]`를 읽는다. head별 `[0,128) K_raw`, `[128,256) V_raw`, `[256,832) a_raw`, `[832,1408) m_raw`, 나머지 padding. 뒤 두 스트림은 rank마다 전체 2304를 네 조각으로 모은다. 채널 c는 `head=c//stream_width, col=stream_offset+c%stream_width`. `N/model.py:183-198`, `N/sconv.py:3-8,31-38,134-149`, `C:317-354,365-403`. tail-only 최적화는 `kv_transfer_config is None` 등 `C:385-400` 조건부다. offload와 함께 항상 켜진다고 가정하지 않는다.

**페이지 주소 계약**. `Log:87`은 `LBNHC`를 선택한다. 레이어별 논리 view `[num_blocks,4,N,C]`의 조밀한 물리 순서는 `[num_blocks,N,4,C]`다. 레이어·패스·캐시 그룹마다 자기 base와 block table을 사용한다. `j`번 토큰을 읽을 때 `P=block_table[req,j//N], u=j%N`이고, 쓸 때는 해당 그룹의 `slot_mapping`에서 `P=slot//N, u=slot%N`을 얻는다. 유효 slot만 접근한다.

| 그룹 | 원소 | C | head h에서 성분 d의 채널 c | 해당 로그의 N |
|---|---|---:|---|---:|
| target KV | FP8 | 256 | K는 d, V는 128+d | 128 |
| draft KV | BF16 | 256 | K는 d, V는 128+d | 64 |
| target conv | BF16 | 2048 | 위의 stream_offset + head 내 성분 d | 8 |

추가 pitch가 없으면 `byte_addr=base+(((P*N+u)*4+h)*C+c)*sizeof(element)`. 고정 stride나 더 작은 kernel block을 쓰면 실제 view의 byte strides로 `base+P*sB+h*sH+u*sN+c*sC`를 쓴다. TP는 context parallel과 독립이며 여기서는 CP=1이다. `v1/kv_cache_layout.py:17-39`, `v1/kv_cache_interface.py:432-466,590-626`, `N/attention.py:114-145,360-370,437-480`, `O/sconv.py:832-843`, `v1/attention/backends/flash_attn.py:1344-1354,1407-1424,1591-1598`, `Log:102-104`.

### 3.5 AttentionRank

1. `xq`에서 `q0=L(xq,wq_du.weight)`, `r0=L(xq,wr_du.weight)`, `g=L(xq,gate_attn.weight)`, `s=L(xq,attn_sink_proj.weight)`. `k0=L(xk,wk_dv.weight)`, `v0=L(xv,wv_dv.weight)`. 전체 폭은 순서대로 `[3072,384,3072,24,1024,1024]`. head마다 `[128,16,128,1,128,128]`, Q측 24헤드, KV측 8헤드다. 모두 bias가 없다. local의 p>0도 입력이 셋으로 갈린다. `N/model.py:226-246,535-553`, `N/attention.py:194-265,333-358,389-410`.
2. `Clip(x,C)`는 head별 `a=Σx², n=(a>0 ? a*rsqrt(a) : 0), x*min(C/(n+10^-6),1)`. `q1=B(Clip(F(q0)*F(q_l2_clip.scale),22.627416997969522))`, `r1=B(Clip(F(r0)*F(rel_l2_clip.scale),8))`. learned scale을 먼저 곱한다. Global만 `τ(t)=1+0.1*ln(max((t+1)/8192,1))`로 `q=B(F(q1)*τ), r=B(F(r1)*τ)`. local은 `q=q1,r=r1`. `t=8191`까지 τ=1. `N/model.py:236-246,496-501`, `O/attention.py:347-370`, `O/norm.py:73-82,133-172`, `O/sconv.py:889-903`.
3. §3.4의 K/V conv를 `k0,v0`에 각각 적용하여 `kc,vc`를 얻는다. Global의 `src=xk,xv`다. `K=Clip(F(kc),22.627416997969522)`, `V=u(F(vc))`. K에는 learned scale이 없고 V의 RMS는 128성분별로 gamma 없이 수행한다. K,V에는 τ가 없다. `kv_slot≥0`에 두 FP32 결과를 직접 E4M3FN으로 저장한다(단위 배율). 현재 행도 이 캐시를 BF16으로 읽는다. conv의 원자료와 서로 다른 저장소다. `N/attention.py:291-303,360-370,454-487`, `O/sconv.py:778-843`, `O/attention_sm90.py:39-80,180-215`.
4. head `h`의 KV head `a=h//3`. 요청의 key 위치 j, `d=t−j`. `d<0` 또는 `local && d≥1024`이면 점수 −∞. 그 외 `0≤d<1024`에서 `bias=B(Σ_{l=0..15} r[h,l]*rel_logits_proj.proj[l,d])`, 더 먼 Global key에서는 **bias=0**. `score_j=dot(q[h],K[j,a])/√128 + F(bias)`. RoPE가 없고 bias에 `1/√128`을 곱하지 않는다. SWA는 자기 자신 포함 최대 1024개다. `O/sconv.py:474-497`, `O/norm.py:116-126,150-185`, `O/attention_sm90.py:123-170,192-201`, `N/attention.py:205-214,620-636`.
5. `lse=logsumexp_j(score)`, `o=Σ_j exp(score_j−lse)*V[j,a]`, `y[h,:]=B((o*σ(F(g[h,:])))*σ(lse−F(s[h])))`. sink는 토큰·Q head마다 하나인 0-value 가상 항과 동치다. 실제 LSE에는 sink를 미리 넣지 않는다. `a_local=L(flatten_heads(y),wo_ud.weight)`. 이어 §3.3 첫 합산. `O/attention_sm90.py:218-257`, `O/attention.py:277-318,482-500`, `N/attention.py:408-410,488-535`.

커널 정밀도 대조 시 SM120의 prefill은 `MODE_OUT_LSE`, decode/verify는 `MODE_GATED` 또는 split partial이다. 타일별 `s2=dot(q,K)*(log2(e)/√128)+F(bias)*log2(e)`, `m'=max(m,max s2)`, 유효 항이 전혀 없으면 감산 기준만 0으로 둔다. `α=2^(m−기준), p=2^(s2−기준)`, `l←α*l+Σp, acc←α*acc+dot(B(p),V), m←m'`, 초기 `(−∞,0,0)`. `o=acc/l`, `lse2=m+log2(l)`, 빈 split은 `(o=0,lse2=−∞)`. split 병합은 `2^(lse2−max)` 정규화 가중합과 전체 logsumexp를 구해 자연로그로 바꾼 뒤 gate와 sink를 한 번 적용한다. 상대위치 표를 미리 만들면 `[8,17,1536]`의 `[shift,:,y]`에서 `d=shift+1280−y`, 범위 밖 projection은 0, 마지막 행은 금지 위치 −∞, 나머지 0이다. sheared logits `[T+128,12,1280]`의 열은 `j−(ceil((past+tile_end)/128)*128−1280)`, `tile_end=min(128*(q_idx//128+1),q_len)`. `O/attention_sm90.py:165-168,170-257,328-379`, `O/attention.py:482-500,1240-1299`, `N/attention.py:448-453,615-639`.

SM120 커널 순서를 재현할 때는 다음과 같이 타일을 고른다. `N/attention.py:537-599,613-639`, `O/attention.py:256-273,375-409,466-500,1245-1300`, `O/attention_sm90.py:33-35,122-178,260-262,316-334,367-379`.

- 최대 query 길이 L이 `64//3=21` 이하면 전체를 decode/verify로 처리한다. 길면 선두의 짧은 요청 묶음에 `L=min(max_decode_query_len,decode_tokens−decode_reqs+1)`로 다시 시도한다. 나머지는 prefill로 1 split을 사용한다.
- decode/verify는 `w=4*요청수`, `SM=num_compute_units()`다. Global의 split 수는 `max(SM//w,min(SM//8,(6*SM)//w))`. local은 `w≤(16 if L≤2 else 8)`이면 9개, 나머지는 w가 16,32,64 이하일 때 각각 5,3,2개, 초과하면 1개다.
- `BM`은 3L 이상인 16,32,64,128 중 최솟값(상한 128), `BN=128 if BM≤32 else 64`다. CTA는 KV head 하나의 `BM//3`개 query를 처리한다. 타일의 절대 첫·끝 위치를 t0,t1이라 두면 key 타일 시작은 local에서 `max(0,t0−1023)//BN`, Global에서 0이다. split s는 이 시작에 s를 더한 뒤 split 수만큼 건너뛰며 `ceil((t1+1)/BN)` 미만까지 읽는다. split partial은 FP32다. 한 split으로 끝내는 decode는 `1/(1+exp2(−x*log2(e)))`, merge와 prefill gate는 `ex2.approx` 후 `rcp.approx`를 사용한다.

타일의 `q_idx`는 요청 시작으로부터의 행 번호, `past=seq_len−q_len`이다. 예를 들어 `t=1024`이면 local 가시 범위는 `[1,1025)`다. Global에서는 j=0도 보이고 그 항만 상대 바이어스가 0이다. `t=8192`에서 처음으로 `τ=1+0.1*ln(8193/8192)`가 된다. 작은 증가분은 뒤 BF16 반올림에서 사라질 수 있다. `O/attention_sm90.py:165-169,192-201`, `O/attention.py:347-359`.

### 3.6 ExpertsRank와 최종 출력

`M/config.json:59-66`, `N/moe.py:69-84,270-312,332-343,380-410`의 routed expert만 사용한다. 토큰마다 다음 순서를 지킨다.

1. `r_e=LF(z,mlp.gate.weight)[e]`, e=0..127. K축을 1024,1024,256으로 나눈 FP32 partial을 순서대로 더한다. `O/linear.py:44-97,208-216,250-266`, `O/moe.py:69-80,628-656,933-940,979-1001`.
2. `score_e=σ(r_e)+mlp.gate.bias[e]`. 전체 128 중 높은 8개를 내림차순 선택, 동점은 작은 expert ID 우선이다. 선택 점수는 여기서 버린다. `a_e=min(r_e,0)−log1p(exp(−abs(r_e)))`, `m=max_selected a`, `b_j=exp(a_j−m)`. `S8=((b0+b2)+(b1+b3))+((b4+b6)+(b5+b7))`. `γ_e=8*exp(a_e−(m+ln(S8)))`. 즉 bias 없는 sigmoid를 선택 집합에서 재정규화한 후 route_scale을 적용한다. 유효 토큰의 γ 합은 실수 연산에서 8이다. 정렬까지 재현하려면 `b=bitcast_u32(score)`에서 `key=((uint64)(b XOR (signbit ? 0xffffffff : 0x80000000))<<16) | (128−e)`를 내림차순으로 정렬한다. `O/moe.py:22-65,102-146,653-665`.
3. 로컬 소유 ID만 처리한다. padding/미소유 슬롯은 `src2dst=−1`로 합에서 0이다. §2로 z를 양자화하고 `w13`과 GEMM하여 BF16 `[g0,u0,g1,u1,…]`를 얻는다. `j=0..1151`에서 `c_L(x)=L*tanh(x/L)`라 쓰면 **`y_j=B(((c_4(g_j)*σ(g_j))*c_25(u_j))*γ_e)`**. sigmoid 입력은 원래 gate다. SiTU 커널은 `ex2.approx.ftz`와 `rcp.approx.ftz`, `tanh.approx.f32`, 정확한 /4와 /25 보정을 사용한다. `O/activation.py:20-79,220-227`, `O/moe.py:162-171,249-288`.
4. 이 BF16 y를 다시 §2로 양자화하고 w2 GEMM → 전문가별 BF16 2304벡터. γ를 다시 곱하지 않는다. 원 top-8 슬롯 순서로 FP32 합산 → BF16 local 결과 → §3.3 두 번째 합산. `O/activation.py:149-188`, `O/moe.py:1078-1107`, `N/moe.py:277-312`.
5. 48회 종료 후 §3.3의 `Y` 중 예측할 행만 사용한다. `LF(Y,model.llm.unembed.weight)`는 embed와 별개다. rank 순으로 gather해 `[...,0:200058]`만 남기고 `logits=30*tanh(logits/30)`. 할당 폭 201024의 마지막 966행은 표적 분포에서 제외한다. `skip_gather` 경로는 자동 절단되지 않으므로 유효 ID 경계를 별도로 적용한다. −∞ 마스크를 tanh에 통과시키면 −30이 되므로 절단 또는 **cap 이후** −∞를 쓴다. `I/configs.py:70-72,218-230`의 head 기본 FP32, `N/model.py:82-102,580-592,757-761`, `LP:95-138,162-218`, `M/hf_quant_config.json:1174-1183`.

## 4. TP=2 분할, 통신과 메모리

### 4.1 분할 축과 로드 후 물리 형태

`r∈{0,1}`에 대해 분할 차원 크기 n의 구간은 `[r*n/2,(r+1)*n/2)`다. §1의 TP 열을 아래와 함께 적용한다. `row`와 `col`은 선형층의 병렬화 명칭이다. 보조 텐서의 경우 같은 **저장 축**만 나타낸다.

| 표기 | 저장·실행 계약 |
|---|---|
| voc | 축 0, rank당 100512행. rank 1의 유효 행은 99546개. embed와 head는 별개이고 각자 draft와 공유한다. |
| col | 축 0. Q/R/gate/sink, clip scale은 Q 12헤드, K/V와 그 conv는 KV 4헤드. 동적 `weight_proj`는 head 단위 16행이다. |
| row | 축 1. `wo_ud[:,1536r:1536(r+1)]`는 partial을 낸다. `static_w[:,512r:512(r+1)]` 자체는 통신하지 않는다. |
| EP | 축 0, rank 0은 전문가 0..63, rank 1은 64..127. 입력·중간 폭은 온전하다. 전문가별 amax/scale도 동반한다. 분모는 rep. |
| rep | norm, AttnRes, 교차 메시지, controller, 라우터, 상대 projection, hidden conv, selector와 codebook 등을 rank마다 전부 둔다. |
| col8 / row8 / rep8 | draft에서 분할 후 §5.2의 FP8. Q/K/V는 각각 2048/512/512행, gate/up은 각각 3456행으로 쪼갠 후 연결한다. o/down은 입력 열 2048/3456, `fc`와 10개 conv projection은 복제한다. |
| skip | 언어 전용에서는 `model.visual.*`와 HP 전체가 0 B다. DFlash2로 MTP의 norm·mask·Markov head를 로드하지 않는다. |

근거 `N/model.py:132-162,183-224,535-553,763-824`, `N/attention.py:194-265,333-358`, `N/sconv.py:64-95`, `N/moe.py:69-84,98-138,183-202`, `N/loop.py:89-108,162-190`, `model_executor/layers/vocab_parallel_embedding.py:40,260-320,504-545`, `Q:223-254,438-443,487-545`, `Q2:187-203,484-498`, `model_executor/models/qwen3.py:78-112`.

본체 `qkvr` rank별 순서는 `[q:1536,r:192,gate:1536,sink:12,k:512,v:512,pad:4]`. 원본 합 4300을 4304로 맞춘다. q-side만 정렬한 경우 뒤 4개는 버리고 **K 시작은 3276**, V 시작은 3788이다. `qkv` 세 행렬을 임의로 붙인 뒤 중앙에서 자르지 않는다. `N/attention.py:219-240,339-358`, `N/model.py:543-553`. 서로 다른 입력을 쓰는 경우 SM120의 `T≤16` 연속 BF16 입력은 이 두 경계를 이용해 한 번에 계산할 수 있다. 다른 경우에도 q-side의 패딩 출력만 버리고 K,V는 원래 경계에서 읽는다. `O/ll_gemm_sm120.py:16,244-279,335-353`, `O/linear.py:21-40`. 일반 저배치 선형층의 split-K는 `O/ll_gemm_sm120.py:44-85,174-189`의 결정 순서로 선택한다. 타일 완료 순서와 무관하게 FP32 partial을 split 0부터 더하고 마지막에만 출력 dtype으로 바꾼다.

§1의 `skip`도 파일별로 별도의 TP 규칙이 있다. 아래는 **해당 모듈을 따로 활성화한 경우**의 원본 텐서만 집계한 것이다. §4.3 합계와 통신 횟수에서 제외한다.

| 별도 경로 | §1 원본 키 | TP | 개수 | B/rank |
|---|---|---|---:|---:|
| HM vision | `model.visual.*` 전체, Q/K/V도 전폭으로 결합 | rep | 422 | 636,512,256 |
| HP DSpark | `layers.{i}.self_attn.{q_proj,k_proj,v_proj,k_proj_ctx,v_proj_ctx}.weight` 및 `layers.{i}.mlp.{gate_proj,up_proj}.weight` | col | 21 | 176,947,200 |
| HP DSpark | `layers.{i}.self_attn.o_proj.weight` 및 `layers.{i}.mlp.down_proj.weight` | row | 6 | 84,934,656 |
| HP DSpark | 모든 norm, `markov_head.*`, `fuse_weight`, `mask_embed` | rep | 27 | 112,032,032 |

HP 원본의 rank당 합은 373,913,888 B다. `markov_w1`은 일반 embedding이며 나중에 LM head와 합치는 `fold_weight`는 파생 버퍼다. 근거 `N/vision.py:171-195,287-304`, `N/dspark.py:127-159,268-301,330-360,393-408,447-460,574-589`, `I/configs.py:268-305`.

### 4.2 AllReduce 원소와 바이트

`T`는 실제 전송 행 수(그래프 padding 포함). 표는 **rank당 한 collective에 들어가는 논리 버퍼**를 센다. 2-rank 직접 교환이면 송신량과 수신량이 각각 이 값이다. 양방향 합, PCIe 패킷·동기화 비용은 별도다. `N/loop.py:140-141,266-330`, `N/moe.py:304-312`, `O/allreduce.py:68-90`, `Log:128-133`. SM120에서는 전용 multicast fusion 조건을 통과하지 않으며 loop는 sequence parallel을 쓰지 않는다.

| 범위 | SUM 횟수 | shape 및 합계 B | T=1 | T=8 | T=512 |
|---|---:|---|---:|---:|---:|
| wo 직후 또는 MoE combine 직후 | 1 | `BF16[T,2304]`, 4608T | 4,608 | 36,864 | 2,359,296 |
| 한 방문 | 2 | 9216T | 9,216 | 73,728 | 4,718,592 |
| 48방문 | **96** | 442368T | 442,368 | 3,538,944 | 226,492,416 |

- 본체 lookup은 호출당 1회 더해 **97회**, `446976T` B다. vocab head는 gather/all-gather, AttnRes 및 gate에는 별도 reduce가 없다. `model_executor/layers/vocab_parallel_embedding.py:545-587`, `LP:126-138,184-203`.
- draft 한 블록은 요청 수 J, `T_d=8J`. lookup 1회와 `o_proj,down_proj` 각 5회로 **11회**, `50688T_d` B. context의 QKV는 column-parallel, fc는 replicated다. candidate는 rank당 `7J×16`개의 value와 int64 ID를 각 한 번 all-gather한 뒤 다시 top-16이다. 값들이 FP32라면 rank당 `7J*16*(4+8)=1344J` B 입력이다. `Q:239-254,312-330,700-730`, `model_executor/layers/linear.py:1767-1794,1887-1888`, `LP:297-332`. 로드 시에만 row8의 채널 amax MAX 통신 10회가 있다(§5.2).

### 4.3 Python 집계 가중치

모든 수는 GPU **한 장** 기준이다. 같은 물리 가중치는 한 번 세며 언어 전용, 원본 저장 축을 기준으로 온라인 변환까지 반영했다. §1 헤더의 `data_offsets`와 TP 표기, `OF:89-128,516-544`, `Log:49-55,73-83`에서 산출했다.

| 파일·분할 | 키 수 | 원본 분할 후 B | 변환 후 값 B | 추가 FP32 scale B | 합계 MiB |
|---|---:|---:|---:|---:|---:|
| HM rep | 412 | 73,688,224 | 73,688,224 | 0 | 70.274567 |
| HM voc | 2 | 926,318,592 | 926,318,592 | 0 | 883.406250 |
| HM col | 240 | 476,382,208 | 476,382,208 | 0 | 454.313477 |
| HM row | 32 | 169,902,080 | 169,902,080 | 0 | 162.031250 |
| HM EP (원본 scale 포함) | 136 | 7,835,232,256 | 7,835,232,256 | 0 | 7472.259766 |
| **HM 언어 소계** | **822** | **9,481,523,360** | **9,481,523,360** | **0** | **9042.285309** |
| HD rep | 35 | 207,270,400 | 207,270,400 | 0 | 197.668457 |
| HD rep8 | 11 | 69,009,408 | 34,504,704 | 32,256 | 32.937012 |
| HD row8 | 10 | 126,812,160 | 63,406,080 | 92,160 | 60.556641 |
| HD col8 | 25 | 230,031,360 | 115,015,680 | 199,680 | 109.877930 |
| **HD 소계** | **81** | **633,123,328** | **420,196,864** | **324,096** | **401.040039** |
| **비패딩 합계** | **903** | **10,114,646,688** | **9,901,720,224** | **324,096** | **9443.325348** |

따라서 **9,902,044,320 B/GPU**다. qkvr 패딩 `24*4*2304*2=442368` B를 포함한 행렬 할당은 **9443.747223 MiB/GPU**다. 이 숫자에는 런타임 파생 버퍼가 없다. 예를 들어 `message_queries` 0.421875 MiB, shifted relative table 9.5625 MiB, K norm stack 1280 B, 미사용 mask parameter 4608 B, vocab 차이에 따른 int64 ID map 1,608,192 B, `[1048576,128]` 공유 BF16 RoPE 테이블 256 MiB를 모두 유지하면 합계 약 **9711.271 MiB**다. 메모리 계획에서 임시 activation, graph, allocator 및 통신 영역은 다시 더한다. `N/loop.py:170-190`, `O/sconv.py:474-497`, `Q:500-507,559-586,648-650,920-927,1035-1048`, `model_executor/layers/rotary_embedding/__init__.py:30-71`, `model_executor/layers/rotary_embedding/base.py:59-64,95-104`.

재현 코드는 §1.1을 먼저 실행한 후 저장소 루트에서 실행한다. 표의 키 집합을 실물 헤더와 양방향으로 검사한다.

```python
from collections import Counter
f = Path("docs/spec/inkling2-math-spec.md").read_text()
def fields(sec):
    for row in f.split("### 1."+str(sec), 1)[1].split("\n##", 1)[0].splitlines():
        if row.startswith("| ") and "`[" in row:
            yield [x.strip(" `") for x in row.strip("|").split("|")]
def bytes_of(v):
    a,b = v["data_offsets"]
    return b-a
def integer(s):
    return int(s.replace(",", ""))
all_i, G, A3 = set(range(24)), {5,11,17,23}, {4,10,16,22}
ranges = dict(all=all_i, G=G, L=all_i-G, A3=A3, A1=all_i-A3-{23},
              core=range(6,18), NV=range(20), MX=range(20,24), vis=range(23))
ranges["—"] = [0]
def audit(h, sec):
    seen, value, scale = set(), Counter(), Counter()
    for row in fields(sec):
        if sec == 2:
            name, group, n, shape, dt, size, tp = row
            indices = ranges[group]
        elif sec == 3:
            _, name, shape, dt, off, size, tp = row
            assert integer(off) == h[name]["data_offsets"][0]
            indices, n = [0], "1"
        else:
            name, n, shape, dt, size = row
            indices, tp = range(integer(n)), "skip"
        keys = [name.format(i=i) for i in indices]
        assert len(keys) == integer(n)
        assert sum(bytes_of(h[k]) for k in keys) == integer(size)
        for key in keys:
            v = h[key]
            assert key not in seen and v["dtype"] == dt and v["shape"] == json.loads(shape)
            seen.add(key)
            if tp == "skip":
                continue
            local = bytes_of(v) // (1 if tp.startswith("rep") else 2)
            value[tp] += local // (2 if tp.endswith("8") else 1)
            if tp.endswith("8"):
                scale[tp] += 4*v["shape"][0] // (2 if tp == "col8" else 1)
    assert seen == set(h)
    print(sec, dict(value), dict(scale), (value.total()+scale.total())/2**20)
    return value.total()+scale.total()
assert [audit(h,s) for s,h in enumerate((hm,hd,hp),2)] == [9481523360,420520960,0]
```

### 4.4 500K KV 및 상태

`500K=500000` 토큰 **한 요청**, TP=2, 각 GPU에 4 KV heads. `N/attention.py:114-130,194-214,267-303,360-370`, `C:317-354,375-403`, `D/config.json:26-57`, `Run:27-39`. 아래는 유효 데이터 하한이다. `max_num_seqs=4`가 500K 문맥 네 개의 동시 상주를 보장하지 않는다.

| 상주 데이터 | 산식 B/GPU | MiB/GPU |
|---|---|---:|
| Global FP8 KV | `500000*8*2*4*128*1` | 3906.250000 |
| SWA FP8 KV | `1024*40*2*4*128*1` | 40.000000 |
| 타깃 KV 소계 | `4096000000+41943040` | **3946.250000** |
| draft SWA BF16 KV | `2048*5*2*4*128*2` | 20.000000 |
| conv 3개 과거 행, 조밀한 저장 | `3*48*4*1408*2` | 1.546875 |
| conv 3개 과거 행, head padding | `3*48*4*2048*2` | 2.250000 |
| conv 기본 4행 또는 통합 page 8행 하나씩 | `(4 또는 8)*48*4*2048*2` | 3 또는 6 |

conv 표의 마지막 세 줄은 대안이다. `Log:51-52`에 보이는 `conv_state` 24개는 기본 패스다. 코어의 `conv_state.pass1`과 `conv_state.pass2`가 각각 12개씩 더 등록된다. `N/loop.py:75-84`, `N/model.py:174-205`, `C:358-361`, `Log:103-104`에 따라 실제 상태는 48벌이다. FP8 KV에 conv를 섞지 않는다. 전 방문을 Global로 가정하면 23437.5 MiB가 되므로 SWA 퇴거가 필수다. 가중치 비패딩+두 KV+조밀한 과거 3행 합계는 **13411.122223 MiB**다.

**페이지와 실행 여유**. `Log:87-90,99-112,151-156`, `v1/core/kv_cache_planning.py:214-225,271-293,401-411`, `v1/core/kv_cache_utils.py:905-909`에서 해당 실행은 128 KiB/layer-page, 8개씩 한 묶음(1 MiB)으로 해석된다. conv `48/8=6`그룹은 8토큰/page, target `48/8=6`그룹은 128토큰/page, draft 1그룹은 64토큰/page, 5층에 3층분 padding이다. 공통 정렬 128. Global 3907 MiB, SWA 40 MiB, draft 32 MiB는 페이지 경계 정렬 시 기준이다. conv 8행 한 페이지만으로 임의 경계나 기각을 처리할 수 없다.

```python
from math import ceil
MiB = 1 << 20
for T in (1,8,32,512):
    print(T, 4608*T, 2*4608*T, 96*4608*T)
raw = 9902044320 + (500000*8 + 1024*40)*1024 + 2048*5*2048 + 3*48*4*1408*2
print(raw/MiB, (28*1024**3-2*9902044320)/MiB)
for steps in (1,2):
    flight = 512*steps + 8
    def pages(window, page):
        return ceil((window-1+flight)/page)+1
    groups = (ceil(500000/128), 5*pages(1024,128), pages(2048,64), 6*pages(4,8))
    print(groups, sum(groups), (4796684039/MiB)-sum(groups))
print("L2 + backups (GiB)", 12+2*9902044320/2**30)
```

위 코드는 `K:1102-1128,1346-1410`의 일반 window 상한식을 사용한 **설계 예**다. 추가 보존 0, in-flight 512행/step, lookahead 8, 경계당 1 page 여유로 잡아 1 step이면 `3907+70+42+402=4421 MiB`, 2 steps면 `3907+90+50+786=4833 MiB`다. allocator 공용 null page·메타데이터와 추가 prefix 보존은 별도다. tail 전용 관리자는 `C:51-112`, `K:1372-1410`의 제한을 적용한다. 동시 요청마다 각 길이로 다시 합산한다. 과거 로그는 가용 KV 4.73 GiB, 502073토큰, 500K 동시성 1.00×, 모델 로드 9.55 GiB, weights+non-torch 9.73 GiB, peak activation 0.32 GiB, graph 0.12 GiB였다. 이 항목들은 포함 관계가 있으며 9.55와 9.73을 합산하지 않는다. `SS:4-8`의 16311 MiB와 로그의 프로세스 가시 용량 15.52 GiB도 구분한다.

`Log:153,156`의 프로파일러가 요청 사용률 0.953에 맞춰 제안한 KV 한도는 4,796,684,039 B(4574.474 MiB)다. 당시 free VRAM을 전부 활용하는 제안값도 5,042,198,016 B(4808.615 MiB)였다. 아래 수지는 첫 번째 값을 기준으로 한 **한 요청의 추정치**다.

| 설계 | 페이지 MiB | 가중치와 파생 버퍼 예시 9711.271 MiB를 더한 소계 | KV 한도에서 남는 MiB |
|---|---:|---:|---:|
| 1 step | 4421 | 14132.271 | +153.474 |
| 2 steps | 4833 | 14544.271 | −258.526 |

따라서 해당 사용률로 2 steps를 무조건 허용할 수 없다. 실제 admission은 그 시점의 남은 page와 대조한다. 위 소계에는 graph, peak activation, allocator 등이 빠져 있다. 프로파일러의 KV 한도에는 이미 그 비용이 반영돼 있다. draft 전용 관리자를 구현하면 일반 window 상한을 `min(일반 상한, (steps+1)*(ceil((2048+7*steps+extra_retained_tokens+lookahead)/64)+1))`로 더 제한한다. 긴 프리필에서 필요한 꼬리 밖의 draft page를 null로 둘 수 있다. 길이 L의 요청에서 h까지 prefix hit이면 draft가 재사용할 범위는 `[max(0,L−2047),h)`와 보유 페이지의 교집합이다. `K:1346-1410`.

### 4.5 Host L2와 level 1의 수명

| 단계 | GPU당 | CT211 전체 RAM |
|---|---|---|
| Ready | §4.3 가중치와 §4.4의 admission 한도 적용 | L2 **12288 MiB**, rank당 6144 MiB = 6144개 1 MiB 블록. 32 GiB 한도에서 L2 외 20480 MiB |
| Draining | 신규 배치 차단, 양 rank 동기화, prefix·spec 상태 무효화 | 진행 중 copy/store 종료, L2 unpin 및 해제 완료 후 weight 백업 |
| Sleeping | weights/KV/임시 할당 0 목표, 컨텍스트·기타 잔류량 합 **≤1024 MiB** | 조밀한 백업 18886.650696 MiB라면 나머지 **≤9785.349304 MiB**. rank당 9.68 GiB 백업 가정 시 총 19.36 GiB, 나머지 ≤8.64 GiB |
| Waking | 두 rank 복원과 동기화 확인 | weight 복원 완료분 백업 해제 후 L2 재할당. 이전 prefix hit 재사용 금지 |

L2와 두 rank의 조밀한 백업만 동시 유지해도 **30.444 GiB**로 절전 목표를 넘는다. 복제된 파라미터를 호스트에서 중복 제거하지 않은 산정이다. `SS:4-14`에 따라 epoch와 사유를 기록하고, 모든 worker 생존·복사 완료 및 **양쪽 VRAM 각각**과 **cgroup 사용량 ≤28 GiB** 실측을 만족할 때만 Sleeping을 보고한다. 초과나 worker 소실 시 Faulted로 전환하고 호스트 절전을 허용하지 않는다. `Log:241-255`는 TP1 0.78 GiB 잔류, TP0 사망으로 실패한 예다. 숫자는 성공 보장이 아니다. 근거 `Run:38-43,75-76`, `Log:107-112,162-163`, `Fix:352-477`, `v1/simple_kv_offload/worker.py:242-305,324-362`, `v1/worker/gpu_worker.py:322-378`, `device_allocator/cumem.py:269-336,372-401`.

## 5. DFlash2 제안, 검증과 상태 복구

### 5.1 경로와 피처

`Run:24-36,49-51`은 `method="dflash"`로 요청한다. `D/config.json:2-23`의 `DFlash2DraftModel`과 target `inkling2_loop_text`에 대해 `Fix:173-348`, `I/speculator_config.py:33-102`, `S/dflash2/config.py:6-11`이 DFlash2 worker를 고른다. `Q2:522-593`, `Log:54-55,73-83,150`가 실제 Qwen3 계열 경로다. `B/dflash2.py:3-13,53-81,205-245,540-568`은 Beam용이다. `B/dflash2_conv_ops.py:30-53`과 `B/dflash2_context_ops.py:33-83`은 2-tap·NeoX 짝의 비교 근거이며, 그 전용 fused residual·FP8 cache 경로는 본 설정에 적용하지 않는다.

`target_layer_ids`는 0 기반 방문의 **입력 partial** 세 개와 출력 한 개다. `N/loop.py:361-411`의 clone 위치가 우선한다. `I/speculator_config.py:65-102`의 검사대로 추가 +1 보정은 없다.

| ID | 해당 방문 | BF16 피처 [T,2304] |
|---|---|---|
| 5 | i=5, p=0 직전 | i=4의 MLP conv까지 더한 부분 블록(0..4) |
| 23 | i=11, p=1 직전 | 두 번째 패스 i=10 직후 부분 블록(6..10) |
| 41 | i=17, p=2 직전 | 세 번째 패스 i=16 직후 부분 블록(12..16) |
| 48 | 47 종료 후 | 출력 AttnRes와 final RMSNorm **이후**, unembed 이전 Y |

앞 세 개는 직전 방문의 잔차 갱신 **후**, 이번 방문의 AttnRes 혼합·controller·input norm **전** `stack[num_blocks]`다. 전체 깊이 합이나 정규화된 attention 입력을 저장하면 다르다. 방문 5,23,41은 Global 직전이다. `F:466-492`와 `Q:127-136,522-541,988-1009`에 따라 마지막 축에 이 순서대로 concatenate해 `[T,9216]`을 만든다.

### 5.2 온라인 FP8 linear

HD의 BF16 행렬 가운데 §1.3의 `8` 표기 46개를 31개 모듈로 만든다. `fc` 1개와 층마다 `self_attn.{qkv_proj,o_proj}, mlp.{gate_up_proj,down_proj}, {attention_conv,mlp_conv}.kernel_projection` 6개다. `Q:438-443,463-475,509-545`, `Q2:187-203,258-271,484-498`, `Log:78-82`. 두 codebook, `hidden_projection`, base kernels, norm 및 공유 임베딩·head는 BF16을 유지한다. codebook의 rank 256은 TP 폭과 독립이다.

- 출력 채널 n별 `a_n=max_k abs(W[n,k])`. row8은 입력 축이 나뉘므로 두 rank의 `a_n`에 로드 시 MAX를 취한다. `s_w[n]=max(F(a_n)/448,1/(448*512))`, `W8[n,k]=E4_RNE(clamp(F(W[n,k])/s_w[n],±448))`. 물리 GEMM operand는 `W8ᵀ`이고 FP32 scale 한 개/출력행이다. rank당 81024개다. 모든 K,N이 16의 배수라 CUTLASS 추가 패딩이 없다.
- 호출마다 입력의 **로컬** 행별 `s_x[t]=max(maxabs_k(F(X[t,k]))/448,1/(448*512))`, `X8=E4_RNE(clamp(F(X)*rcp(s_x),±448))`. `L8(X,W)=B((X8 W8ᵀ) * s_x[:,None] * s_w[None,:])`. 누산은 FP32, row8은 이 로컬 출력 뒤에 BF16 SUM을 한다. 입력 scale의 checkpoint 복사본은 없다. `OF:83-128,422-438,516-565`, `model_executor/layers/quantization/utils/quant_utils.py:44-63`, `model_executor/layers/quantization/input_quant_fp8.py:23-25,118-132,202-231`, `model_executor/kernels/linear/scaled_mm/cutlass.py:173-180,204-214,234-263`.

### 5.3 확정된 문맥과 임시 쿼리

1. **문맥**. `C0=L8(concat(aux),fc.weight)`, `C=RNd(C0,hidden_norm.weight)`. 같은 C를 5개 층에 따로 적용한다. 층 ℓ별 `[_,K0,V0]=L8(C,qkv_proj_ℓ)`에서 Q는 폐기, `Kctx=RoPE(RNd(K0,k_norm_ℓ),t)`, `Vctx=V0`. `[T,5,2,4,128]`에 해당하는 rank별 값을 유효 slot에 BF16으로 저장한다. K norm은 각 head 안에서만 하고 V에는 norm·RoPE·추가 scale이 없다. 문맥에는 block conv나 draft decoder를 돌리지 않는다. PTPC는 raw weight concat이나 ModelOpt MXFP8 전용 투영에 해당하지 않으므로 양자화된 QKV를 재사용한다. `Q:67-70,120-124,543-545,559-586,633-674,690-749,751-835`, `F:448-492,633-640`.
2. **위치**. 마지막 유효 target 입력 위치를 `b−1`이라 한다. 다음으로 내보낸 토큰 `a`(anchor)는 아직 target KV에 없다. 샘플이 없는 prefill에서는 `next_prefill_token`이 그 역할을 한다. 요청별 연속 8행의 ID는 `[a,200056,200056,200056,200056,200056,200056,200056]`, 위치는 `b..b+7`. `sample_from_anchor=false`라서 slot 1..7만 각각 **자기 위치**의 토큰을 예측한다. `seq_len=min(b+8,MAX_LEN)`. 범위 밖은 위치를 `MAX_LEN−1`로 clamp하더라도 기록·발행하지 않는다. `S/dflash/config.py:72-111`, `S/utils.py:131-140`, `F:95-105,864-884,924-992`.
3. **공유 입력**. `X=RN(target.embed[id],target.embed_norm.weight)*1`. `mask_embedding.pt`가 D에 없고 HD에도 전용 키가 없어 mask 역시 **ID 200056의 실제 임베딩**을 쓴다. `model.mask_embedding`의 0 초기값을 사용하지 않는다. LM head도 공유한다. `Fix:16-60`, `S/dflash/utils.py:60-82`, `Q:487-507,547-557,1011-1056,1069-1079`, `Q2:537-562`, `Log:74-76`.
4. **norm·RoPE**. draft는 Qwen3 일반 RMSNorm `RNd`, ε=1e−6, w에 +1 없음. 재현용 native IR 기준 `RNd(x,w)=B(B(u(F(x)))*w)`. `AddNorm(y,res,w)`는 `s=F(y)+F(res)`에서 `(RNd(s,w),B(s))`를 반환한다. norm을 위한 분산은 FP32 s에서 구한다. 타깃의 §3.1 구현과 draft의 native IR을 구분한다. 설치 CUDA는 `vllm_c`를 우선하므로 fusion의 마지막 반올림은 별도 대조 대상이다. `model_executor/layers/layernorm.py:37-64,76-117`, `ir/ops/layernorm.py:10-21,44-62`, `Log:57-60`.
5. `D/config.json:39-52`의 theta=10000이 명시되어 `Q:346`의 결측 기본값 1000000은 쓰이지 않는다. NeoX 방식으로 `j=0..63`, `θ=t*10000^(−2j/128)`, `c=B(cos θ), s=B(sin θ)`. head의 `(x[j],x[j+64])=(l,h)`를 `B(l*c−h*s),B(h*c+l*s)`로 바꾼다. 위치는 절대 위치다. `transformers_utils/config.py:703-709`, `model_executor/layers/rotary_embedding/__init__.py:30-71`, `model_executor/layers/rotary_embedding/base.py:59-64,84-104`, `Q:256-261,300-328,366-384,751-769`.

### 5.4 다섯 층의 block-8 처리

각 층의 두 conv 모듈은 서로 다른 가중치를 쓴다. `Z:[8J,2304]`에서 `Δ=reshape(L8(Z,kernel_projection.weight),[8J,2,2,144])`, `base=base_kernel[2,2,2304]`. 16개 채널이 한 그룹이다. 절대 위치가 아니라 `p=row%8`로 자른다. `side=0`은 prepare, `side=1`은 finish이다. 두 side의 Δ는 **동일한 prepare 입력**에서 한 번 계산한다.

```text
Conv(side,X,A)[row,c] =                           # A:[8J,2,144]
    B(sum_{l=0..min(1,row%8)}
      (F(base[side,l,c])+F(A[row,l,c//16])) * F(X[row-l,c]))
prepare(Z)  -> Conv(0,Z,Δ[:,0]), Δ[:,1]
finish(Y,A) -> Conv(1,Y,A)                        # A는 prepare가 반환한 Δ[:,1]
```

별도 `+X`나 `1/√5`, 과거 블록 cache가 없다. 첫 slot은 현재 tap만 쓴다. `Q2:43-79,145-168,171-227,253-293`.

```text
h = X
res = None
for ℓ = 0..4:
    if res is None:
        res = h
        z = RNd(h,input_layernorm.weight)
    else:
        z,res = AddNorm(h,res,input_layernorm.weight)
    z,ca = attention_conv.prepare(z)
    q,k,v = split(L8(z,qkv_proj),[2048,512,512])                 # rank 기준
    q = RoPE(RNd(reshape_heads(q),q_norm.weight),position)
    k = RoPE(RNd(reshape_heads(k),k_norm.weight),position)
    v = reshape_heads(v)
    insert_all_8_temporary_KV(k,v)
    o = BF16_attention(q,Kctx+Ktmp,Vctx+Vtmp,mask)                # +는 시간축 연결
    y = AllReduceSUM_BF16(L8(flatten_heads(o),o_proj))
    h = attention_conv.finish(y,ca)
    z,res = AddNorm(h,res,post_attention_layernorm.weight)
    z,cm = mlp_conv.prepare(z)
    gate,up = split(L8(z,gate_up_proj),[3456,3456])
    a = B((F(gate)*σ(F(gate)))*F(up))
    y = AllReduceSUM_BF16(L8(a,down_proj))
    h = mlp_conv.finish(y,cm)
Yd,_ = AddNorm(h,res,norm.weight)
```

`gate_up_proj`는 gate 뒤에 up을 붙인 두 구간이다. 타깃 MoE의 짝수·홀수 결합이나 SiTU cap을 적용하지 않는다. `Q:303-330,345-397,438-443,837-856`, `Q2:273-293`, `model_executor/models/qwen3.py:78-112`.

**마스크**. `D/config.json:26-56`의 `is_causal=false`가 `layer_types=sliding_attention`의 기본 causal 판정보다 우선한다. 각 층은 32 Q/8 KV, rank당 16/4, head `a=h//4`. 쿼리 `p=0..7`은 같은 요청의 유효 key j에 대해 `0≤j<min(b+8,MAX_LEN)` 이고 `|j−(b+p)|≤2047`이면 `dot(q_p,K_j)/√128`, 아니면 −∞다. 즉 8×8 내부는 전부 허용하며 문맥의 왼쪽 끝은 행마다 달라진다. softmax 후 V 가중합, BF16 출력. relative bias, sink, gate는 없다. `Q:88-99,163-189,223-281,351-379`, `F:362-383,682-699`, `v1/attention/backends/flash_attn.py:704-715,1222-1227,1462-1472,1557-1559`. 이 마스크를 target의 **causal** verify에 사용하지 않는다.

### 5.5 selector와 조건부 제안 분포

`Q2:313-357,440-464,484-519,537-593`, `Fix:62-171`, `F2:196-216,227-245,255-283`. 요청별 `s=0..6`, `H_s=Yd[8*req+1+s]`. 각 행에 대해 다음을 수행한다.

1. 공유 unembed로 raw unary를 구한다. `min(target.get_vocab_size(),draft.vocab_size)=200058` 밖을 마스킹한 뒤 TP top-16으로 `(id[s,c],u[s,c])`를 얻는다. `output_multiplier=1`. 이때 unary는 cap이나 log-softmax를 통과하지 않는다. 후보 순서는 로컬과 전역 모두 점수 내림차순이다. 정확한 동점 처리에는 `LP:49-53`의 FlashInfer `sorted=True, deterministic=True` 또는 설치 시 선택된 `torch.topk`를 따른다. MoE용 ID 타이브레이크는 여기서 보장되지 않는다. `LP:49-53,205-218,270-332`, `config/model.py:1895-1896`, `transformers_utils/model_arch_config_convertor.py:86-91`.
2. `z_s=L(H_s,candidate_selector.hidden_projection.weight)`는 BF16 256벡터다. `pred(s,p)=a` if s=0, 아니면 `id[s−1,p]`다. 첫 행은 anchor를 `[0,201023]`에 clamp해 16번 방송한다. `P,S`는 각각 `predecessor_codebook,successor_codebook`이다.
3. `edge[s,p,c]=dot(B(F(P[pred(s,p)])*F(z_s)), S[id[s,c]])`를 FP32로 누산한다. `score[s,p,c]=30*tanh((F(u[s,c])+edge[s,p,c])/30)`. `selector_softcap_mode="after_correction"`이다. 텐서 shape은 `[J,7,16,16]`. 별도 `1/√256` 계수는 없다.
4. `prev=0`에서 시작해 s를 증가시킨다. `l_s=score[s,prev,:]`, `q_s(id[s,c])=softmax_c(l_s/Td)[c]`, 나머지 ID는 0. 이 분포에서 열 index c를 뽑아 `d_s=id[s,c]`, `prev=c`로 갱신한다. 이전 **열 번호**로 다음 행을 읽는다. `Td=0`이면 argmax다. 7행 forward는 병렬이지만 이 walk는 순차다.
5. **방금 사용한 16개 l_s**를 온도 적용 전 FP32로 보존한다. dense 구현은 `[cache_rows,7,200058]`를 −∞로 초기화하고 이전 16개 ID 위치를 지운 후 새 ID에 scatter한다. 4개 row면 약 21.3685 MiB다. sparse 구현은 ID 16개와 score 16개를 저장하고 누락 ID의 q를 0으로 읽는다. 요청 slot 재사용 시 매핑도 초기화한다. `F2:35-79,96-129,143-192`, `config/speculative.py:692-708`.

### 5.6 표준 확률적 기각

`Run:34-35,49-51`, `config/speculative.py:606-613,692-708`의 조합은 probabilistic draft와 standard rejection이다. `Td=Ttarget`가 기본이다. `v1/worker/gpu/sample/states.py:33-41,67-71`, `S/rejection_sampler.py:268-316`, `S/rejection_sampler_utils.py:159-204,614-651,694-735,766-779,899-919,966-1012,1104-1146`을 따른다.

- target은 `[a,d0,…,d6]`를 위치 `[b,b+8)`에서 **한 번** causal forward한다. input 행 s에서 `d_s`를 검증하고 마지막 행에서 bonus를 얻는다. `p_s`는 §3.6 logits에 요청의 제약을 반영한 전체 유효 어휘 분포다. logit bias → penalties → bad words → custom processors → thinking budget → 온도 → min-p → top-k/top-p → 정규화 순이다. 각 행에는 그 행까지의 가정된 prefix만 포함한다. `v1/worker/gpu/sample/sampler.py:66-82,225-275`. q에는 target의 필터를 사후 복제하지 않는다.
- 실제 검증할 draft 수를 n(최대 7)이라 한다. 길이 예산이나 scheduler가 제안을 줄이면 n+1개 행만 사용한다. `log p=processed_logits−LSE`, `log q=l/Td−LSE(l/Td)`다. 양수 온도에서 매 단계 독립 균등수 U로 아래를 수행한다.

```text
for s in 0..n-1:
    accept = log p_s(d_s) > log(U_s) + log q_s(d_s)
    if accept: emit d_s and continue
    r(v) = max(p_s(v) - q_s(v), 0)                # 전체 어휘, 16개 밖도 포함
    emit sample(r / sum(r))
    return accepted=s
emit sample(p_n)                                   # n=0 또는 전부 수락
return accepted=n
```

수락 확률은 `min(1,p/q)`다. 보정 분포는 `log q<log p`이면 `log p+log1p(−exp(log q−log p))`, 나머지는 −∞로 계산한다. 유효하지 않은 −1 placeholder는 즉시 기각하고 해당 target 분포를 그대로 뽑는다. `Ttarget=0`이면 target argmax와 일치하는 연속 prefix만 수락하고 첫 불일치의 argmax 또는 bonus argmax를 발행한다. EOS·요청 stop·출력 한도에 닿으면 그 위치에서 끝내고 뒷행은 외부로 노출하지 않는다.

난수 재현 시 `v1/worker/gpu/sample/gumbel.py:13-19,67-77,81-168,172-212,263-285`, `F2:58-79`, `S/rejection_sampler_utils.py:630-633,808-840`을 따른다. 기본 FP32(`config/model.py:319`) 제안은 `argmax_c(l_s[c]/Td + G_c)`. seed는 `seed XOR (s<<32)`, 위치는 `sample_pos−1+2^30=b+s+2^30`, key는 전역 token ID다. `Murmur3_x86_32`의 초기 h=0, 입력은 low32(seed), high32(seed), low32(position), token ID 네 word이며 길이 16으로 fmix한다. 결과를 `u=hi16*2^-16+(lo16+0.5)*2^-32`로 바꾼다. `G=−ln(−log1p(−u))`, 내부 log1p는 `u<0.25`에서 8차 급수, 그 외 `ln(max(1−u,2^-24))`. 검증의 U는 별도로 `max(tl.rand(seed,b+s),4.6566127342e−10)`, 보정·bonus Gumbel은 원래 seed와 target 행 위치에 draft salt 없이 적용하며 온도를 두 번 나누지 않는다.

`TR:5-42,45-69,84-110,126-156`에 따른 수락용 `tl.rand`의 이식 규칙은 다음과 같다. `Philox4x32-10`의 counter는 `(low32(b+s),high32(b+s),0,0)`, key는 seed의 하위·상위 word 순이다. 10라운드 후 첫 word를 부호 있는 int32로 재해석한 x에 대해 `U=max(1,float32(x<0 ? ~x : x))*4.6566127342e−10f`다. draft의 Gumbel salt나 step XOR를 여기에 사용하지 않는다. 수락식은 엄격 부등식이며 `p=q`일 때 항상 수락한다.

### 5.7 commit 경계와 롤백

`v1/worker/gpu/input_batch.py:545-563,643-654`, `F:864-928,937-984`, `K:1346-1410`, `C:51-67`, `O/sconv.py:128-164,256-267`, `N/loop.py:338-387`에서 도출한 구현 규약이다. 아래 staging은 별도 엔진에서 같은 가시 범위를 보장하는 방법이다.

- 진입 시 확정 **계산** 길이 b와 아직 미계산인 anchor를 분리한다. 수락 개수 k라면 발행 ID는 `[d0,…,d(k−1),replacement_or_bonus]`. `num_sampled=k+1, num_rejected=n−k, computed_delta=(n+1)−(n−k)=k+1`. 새 계산 길이는 `c=b+1+k`. 이번에 확정 계산한 것은 **anchor와 수락한 k개**다. 새로 발행한 마지막 ID는 다음 호출의 anchor이며 해당 위치 c의 KV는 미계산이다.
- target의 48개 KV에 대해 `[b,c)`만 publish한다. `[c,b+n+1)`를 길이·slot·prefix 색인에서 폐기하며 공유 page의 유효 앞부분은 유지한다. SWA는 기각 시 필요할 수 있는 과거 1023행을 안전하게 남기고 새 길이가 확정된 뒤 퇴거한다. inplace ring이면 overwrite 전 복사하거나 투기 영역을 따로 둔다.
- 네 conv 입력의 `[max(0,b−3),b)`와 투기 `[b,b+n+1)`를 모두 보전한다. commit 뒤 `[max(0,c−3),c)`만 다음 호출의 history로 채택한다. 조밀한 단일 in-flight 예는 방문마다 최대 `3+8=11`행이다. 첫 토큰 기각도 옛 두 행과 anchor 행이 필요하다. 검증 끝의 세 행으로 무조건 교체하지 않는다.
- AttnRes stack·bank·partial은 **토큰별 forward scratch**다. 지속하는 시간축 상태가 없으므로 기각한 행의 scratch·aux를 버리면 된다. 수락 범위의 네 피처로 draft context KV를 다시 투영하여 임시 query KV를 덮는다. `valid_ctx_end=ctx_end−num_rejected`, 잘린 행은 position 0과 PAD slot이며 저장하지 않는다. block conv, 후보 walk의 prev도 새 블록에서 리셋한다. 두 rank는 같은 k·다음 anchor를 사용한다.
- 예를 들어 `b=100,n=7,k=2`면 100의 anchor와 101,102의 d0,d1만 유지한다. correction은 103에서 다음에 계산한다. conv history는 100..102다. k=0이면 c=101, k=7이면 c=108이다. 중간 chunked prefill은 `num_sampled=num_rejected=0`, 해당 입력 전부를 계산 길이에 더한다.

## 6. 토크나이저, 채팅 직렬화와 응답 파서

### 6.1 두 파일이 나타내는 어휘

`Log:11,25`, `config/model.py:836-844`, `R:76-117,128-163`의 native Inkling2 renderer는 HF fast tokenizer로 일반 텍스트를 인코딩한 뒤 구조 ID를 직접 넣는다. `M/chat_template.jinja:1-18,40-58,97-125`도 존재하지만 이 경로의 호출 대상은 `E:444-533`이다.

- `M/tokenizer.json:1-5,547-588,589-200587,200588-1898243`은 HF Tokenizers v1.0 **byte-level BPE**다. 일반 vocab 199998개, 병합 pair **424413개**. truncation·padding·normalizer·dropout·unk가 null, `byte_fallback=false, ignore_merges=true`. `M/tokenizer_config.json:1-23,546-548`의 `PreTrainedTokenizerFast`, `model_max_length=1048576`, 공백 cleanup 비활성이다.
- `M/tiktoken/tokenizer.model:1-200058`은 행마다 `base64(raw_bytes) SP decimal_id`다. SentencePiece protobuf로 해석하지 않는다. Python으로 모든 행을 디코딩해 0..199997은 ByteLevel 역매핑한 HF vocab, 199998..200057은 HF added token의 UTF-8 spelling과 **전부 일치**함을 확인했다. 마지막 60행은 텍스트 병합 후보에서 제외한다.
- 텍스트 함수 `T(s)`는 `add_special_tokens=false, split_special_tokens=true`다. Unicode 정규화나 BOS/EOS, 선행 공백을 삽입하지 않는다. `M/tokenizer.json:552-565`의 Split(Isolated, invert=false) 후 ByteLevel(`add_prefix_space=false, trim_offsets=true, use_regex=false`)이다. Unicode 속성, lookahead, 국소 대소문자 무시를 지원하는 구현으로 **554행 JSON 문자열을 unescape한 패턴**을 사용한다. 아래는 그 원형이다.

```text
[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

각 조각의 UTF-8 바이트 중 33..126, 161..172, 174..255는 같은 코드포인트에, 나머지는 바이트 오름차순으로 U+0100부터 대응시킨다. 변환 조각 전체가 일반 vocab에 있으면 즉시 그 ID를 쓴다. 없으면 단일 byte symbol에서 시작해 `model.merges`의 배열 순위가 가장 낮은 인접 pair를 먼저 결합한다. 동일 순위는 왼쪽부터, 새 인접 pair를 갱신해 더 이상 없으면 vocab ID로 바꾼다. 조각 경계를 넘지 않는다. 역방향은 ID별 바이트를 이어 UTF-8로 디코딩한다. 스트림 중간의 불완전한 다중 바이트는 다음 delta까지 보류한다. `M/tokenizer.json:567-587,589-845,200580-200596`, `M/tiktoken/tokenizer.model:1-257,199995-200058`. 구조 토큰 spelling을 사용자 본문에 넣어도 `T`에서 단일 제어 ID로 바꾸지 않는다.

### 6.2 특수 ID 전수 표

`M/tokenizer.json:5-546`과 `M/tokenizer_config.json:24-504`에 공통으로 있는 60개는 `special=true`, `single_word,lstrip,rstrip,normalized=false`다. 아래 두 번째 열은 **`<|`와 `|>` 사이 문자열**이다. 범위는 양 끝 포함, N은 그 행의 십진 ID다. 각 ID의 직접 근거는 `M/tokenizer_config.json`의 `24+8*(ID−199998)`행부터 8행, `M/tiktoken/tokenizer.model`의 `ID+1`행이다. 명명된 제어 15개는 `M/special_tokens_map.json:2-20`, `E:32-90`에도 있다.

| ID | 내부 문자열 | 용도 |
|---:|---|---|
| 199998 | `unused` | 예약 |
| 199999 | `endoftext` | PAD |
| 200000 | `message_user` | 사용자 |
| 200001 | `message_model` | assistant 역할, MSG_MODEL |
| 200002 | `message_system` | system 및 developer |
| 200003 | `message_tool` | 도구 응답 |
| 200004 | `content_text` | TEXT_START |
| 200005 | `content_image` | 이미지 마커 |
| **200006** | `content_model_end_sampling` | **EOS**, END_SAMPLING |
| 200007 | `unused_N` | 예약 |
| 200008 | `content_thinking` | THINK_START |
| 200009 | `unused_N` | 예약 |
| **200010** | `end_message` | 모든 블록의 종결, THINK_END |
| 200011..200021 | `unused_N` | 예약 |
| 200022 | `content_tool_error` | TOOL_ERROR, 표시 텍스트 |
| 200023 | `unused_N` | 예약 |
| 200024 | `content_xml` | 도구 선언 블록 |
| 200025..200027 | `unused_N` | 예약 |
| 200028 | `begin_of_text` | 이 채팅 경로에서 자동 삽입 안 함 |
| 200029..200048 | `unused_N` | 예약 |
| 200049 | `content_invoke_tool_json` | TOOL_START, 구조화된 호출 |
| 200050..200053 | `unused_N` | 예약 |
| 200054 | `unused_200054` | 비전 pad, 언어 전용 경로 제외 |
| 200055 | `unused_N` | 예약 |
| **200056** | `unused_200056` | DFlash2 mask |
| 200057 | `content_invoke_tool_text` | TOOL_TEXT, 표시 텍스트 |

`M/config.json:7,51`, `M/generation_config.json:2-5`, `I/processing.py:43-46,247-256`, `D/config.json:8-16`. PAD는 sampling 종료 ID가 아니다. 200058..201023에는 디코딩 이름이 없다.

### 6.3 채팅 ID 생성 순서

블록 `Msg(role,author,kind,text)=[role] ++ T(author 또는 "") ++ [kind] ++ T(text) ++ [200010]`. `++`는 배열 연결이다. 이름 뒤 구분 공백·개행을 넣지 않는다. 역할 ID와 kind는 §6.2를 쓴다. `E:49-56,240-250,287-314,361-379,444-533`.

1. `continue_final_message`이고 마지막 메시지가 assistant의 단순 문자열이며 tool_calls와 유효 reasoning이 없으면 목록에서 빼서 prefix로 보존한다(빈 문자열 포함). 그 외에는 평상시대로 닫는다. `E:459-464,536-555`.
2. 요청 tools를 앞에 놓고 developer별 tools를 메시지 순서로 추가한다. `choice=none`은 요청 tools만 제외한다. named function은 그 이름만 남긴다. 목록이 있으면 **가장 먼저** `Msg(200002,"tool_declare",200024,선언 JSON)`을 한 번 넣는다. 배열 순서는 입력 순서, 각 선언은 `description`(기본 빈 문자열), `name`, `parameters`(기본 객체), `type`(기본 function) 네 키다. 함수 필드의 None은 제외한다. parameters는 객체여야 한다. `E:240-250,466-484,602-613,683-705`.
3. effort 기본 0.9. `none/minimal/low/medium/high/xhigh/max` → `0/0.1/0.2/0.7/0.9/0.99/0.99`. 숫자 문자열도 허용하며 bool, 미지원 값과 `[0,0.99]` 밖은 오류다. Python binary64의 `m=round(x*1000), z=round((m/1000)*100)/100` 및 `f"Thinking effort level: {z:g}"`를 사용한다. 선행 system/developer 블록이 끝나는 지점, 즉 첫 다른 role **직전**에 `Msg(200002,"",200004,effort_text)`를 넣는다. 그런 role이 없으면 끝에 넣는다. `R:44-73,153-163`, `E:106-107,486-503,526-533,673-680`.
4. 선언이 있으면 아래 지시문을 첫 메시지가 system/developer인 경우 그 본문에, 아니면 effort 본문에 붙인다. 비어 있지 않은 문자열에는 `\n\n` 뒤에 붙이고 빈 내용은 대체하며 part 배열에는 text part를 추가한다. named의 NAME은 `json.dumps(name)` 결과다. `E:487-496,616-643`.

| choice | parallel=true | parallel=false |
|---|---|---|
| named | `Call the function named NAME in your next response.` | `Call the function named NAME exactly once in your next response.` |
| required | `Call at least one of the provided functions in your next response.` | `Call exactly one of the provided functions in your next response.` |
| auto (기본) | 없음 | `If you call a function, call at most one function in your next response.` |
| none | 없음 | 없음 |

5. 입력 순서대로 **각 part별로 독립된 Msg**를 쓴다. 문자열 및 `text/input_text`는 200004, thinking은 200008, tool_error는 200022다. None은 0개, 빈 문자열은 보통 빈 text 블록이다. 지원하지 않는 role/part는 오류다. tool 응답 author는 명시한 name 우선, 아니면 앞서 기록한 tool_call_id→name, 없으면 생략한다. `E:498-522,646-670`.
6. assistant는 `reasoning`(None이면 `reasoning_content`)이 비어 있지 않을 때 thinking → 일반 part들 → tool_calls 순이다. reasoning 또는 호출이 있을 때 빈 content 문자열은 버린다. 각 호출은 `Msg(200001,name,200049,{"name":NAME,"args":ARGS})`다. NAME은 JSON 문자열, ARGS는 arguments 문자열을 JSON으로 파싱하거나 객체 그대로 사용한다. 빈 입력은 `{}`, 객체 외는 오류다. ID가 있으면 이후 tool 응답을 위해 기록한다. 이 assistant의 블록이 하나 이상이면 **맨 마지막에만** 200006을 한 번 붙인다. `E:414-428,523-524,536-539,558-594`.
7. 평상시 generation prompt에 200001이나 BOS를 추가하지 않는다. 모델이 직접 역할과 kind를 연다. 1단계에서 보존한 prefix가 있을 때만 `[200001,200004] ++ T(prefix)`로 끝내며 닫지 않는다. `E:526-533`, `A:330-333`.

JSON은 UTF-8, 불필요한 공백 없음, 문자열 key만 허용, NaN/∞ 거부. 선언은 재귀적으로 key를 정렬하고 호출은 wrapper의 name 뒤에 args, **args의 최상위 key만** 정렬하며 중첩 순서는 유지한다. 정수 `[−2^63,2^64)` 외 및 `-0`은 유한 double 경유. 실수는 Python `repr`에서 지수 표기일 때 `−5≤exp<16`이면 십진수로 펼치고 정수형으로 끝나면 `.0`를 붙인다. 그 외 지수는 선행 0을 제거하고 양의 지수에서 선언만 `+`를 쓴다. `E:583-591,683-780`.

**짧은 ID 검산**. 도구 없는 유일한 user 메시지 `Hi`, 기본 effort면 완성 prompt는 아래와 같다. `Thinking`은 `Think`, `ing` 두 ID다. `M/tokenizer.json:602-614,809,868,5485,34771,151217,155143,200588-1898241`, `E:499-503,513-533,673-680`.

```text
[200002,200004,34182,279,154554,150628,25,220,15,13,24,200010,
 200000,200004,4896,200010]
```

### 6.4 스트리밍 상태와 종료

`reasoning/inkling_reasoning_parser.py:4-6` 및 `tool_parsers/inkling_tool_parser.py:4-11`은 adapter다. `parser/engine/registered_adapters.py:138-140`, `parser/engine/adapters.py:56-108,173-188,220-242`, `A:186-316`이 실제 계약이다. 아래 `PE`는 `V/parser/engine/parser_engine.py`, `SE`는 `V/parser/engine/streaming_parser_engine.py`다. 한 번에 파싱할 때는 하나의 상태 머신을 쓴다. 분리 adapter라면 reasoning pass는 tool span의 표식을 보존하고 tool pass는 CONTENT에서 이어받는다. `SE:430-480`.

- `skip_special_tokens=false`, `wait_for_reasoning=true`, `token_id_terminals={}`. decoder가 복원한 **문자열 표식**을 증분 렉싱한다. 매 조각 끝에서 제어 리터럴의 미완성 접두사를 보관하고 다음 조각과 함께 판정한다. 한 delta의 여러 완성 표식은 순서대로 처리한다. 종료 시 남은 미완성 접두사는 일반 내용으로 flush한다. `PE:313-317,546-575`, `parser/engine/incremental_lexer.py:69-73,122-150,179-250`, `SE:226-271,296-300,361-371`.
- 초기값 H=MESSAGE_HEADER. 프롬프트 끝부터 `A:80-89,399-426`의 관련 표식을 역탐색해 200008이면 R=REASONING, 200004이면 C=CONTENT, 200001이면 H로 시작한다. 다른 관련 종결·도구 표식에서 검색을 멈추며 과거 메시지 안으로 들어가지 않는다. J=TOOL_ARGS. 텍스트 블록 사이에도 C를 쓴다.

| 현재 | 입력 | 다음 | 출력 또는 동작 |
|---|---|---|---|
| H | 일반 문자열 | H | header 임시 저장. 유효 kind 도착 시 author는 숨김 |
| C | 일반 문자열 | C | TEXT_CHUNK |
| H 또는 C | 200001 | H | header 초기화 |
| H 또는 C | 200004, 200022, 200057 | C | REASONING_END. 이후 표시 텍스트 |
| H 또는 C | 200008 | R | REASONING_START |
| H, C, R | 200049 | J | REASONING_END → TOOL_CALL_START, tool_index 증가, 새 JSON 상태 |
| R | 일반 문자열 | R | REASONING_CHUNK |
| R | 200008 | R | 추가 이벤트 없음 |
| R | 200010 | C | 블록만 닫고 REASONING_END는 다음 표시·도구 opener까지 유예 |
| R | 200006 | C | REASONING_END |
| J | 일반 문자열 | J | JSON 버퍼와 안정된 인수 조각 갱신 |
| J | 200010 또는 200006 | C | 남은 인수 flush → TOOL_CALL_END |
| H | 200010 또는 200006 | C | kind가 없었다면 비어 있지 않은 header를 TEXT_CHUNK로 복구 |
| C | 200010 또는 200006 | C | 표식만 소비 |

표의 200006은 샘플러도 종료시킨다. 미정의 전이는 현재 상태의 일반 문자열로 처리한다. EOF에서 열린 J는 잔여 문자와 TOOL_CALL_END, R은 REASONING_END, H는 남은 header를 내보내고 C로 정리한다. `A:197-316`, `SE:296-353,413-425,487-588`.

**도구 및 delta 처리**. `M/tokenizer_config.json:505-545`, `A:105-182,293-316,486-521`, `SE:590-656`, `parser/utils.py:101-150`, `PE:392-545,904-1105,1145-1313`.

1. J마다 index, 생성된 call ID, name_sent, 원본 JSON 누적, 발행한 arguments 접두사, depth, in_string, escape를 독립 보존한다. 문자열 내 괄호·escaped quote를 무시한다. 바깥 닫는 괄호는 다음 문자나 종료까지 보류한다. header의 이름 대신 본문의 `"name"\s*:\s*"([^"]*)"`에서 찾은 비어 있지 않은 이름을 한 번 `{index,id,type:"function",function:{name}}`으로 내보낸다. ID는 history count와 함께 한 번 배정한다. `validate_tool_names=false`는 이름의 선언 목록 대조를 생략한다. tools가 있고 `tool_choice=none`이면 호출 delta를 억제한다.
2. 전체 wrapper에서 깊이 1의 `args` 객체 원문만 추출한다. 미도착 시 partial은 빈 문자열, 종료 시 누락은 `{}`, 비객체는 converter 오류다. 객체가 열린 동안은 여는 `{`부터 현재까지의 접두사만 반환한다. `arguments`에 wrapper나 header를 넣지 않는다. 완전 JSON에서 이름까지 복구해야 하는 fallback은 `args → arguments → parameters` 순이다.
3. 마지막 최상위 값이 아직 변할 수 있으면 마지막 colon과 뒤 공백까지만 확정한다. schema가 없거나 허용 타입이 오직 string인 해당 key는 닫는 따옴표 전까지 문자열 내용을 먼저 보낼 수 있다. 이미 보낸 prefix와 일치하는 새 suffix만 발행한다. 종료 시 남은 suffix를 보낸다. 타입 보정이 가능한 완성 객체는 properties/items로 재귀 처리한다. 허용된 타입에서 null → integer → number → boolean → object → array → string 순으로 변환을 시도한다. `PE:337-389,464-506,1145-1222`, `tool_parsers/utils.py:1184-1269`.
4. 같은 index의 delta는 합치고 도구 이벤트 이후의 표시 텍스트는 다음 drain까지 보류한다. 완결 파싱에서도 마지막 보류분을 붙인다. 표시 텍스트는 그대로 연결하되 호출 앞 공백뿐인 content는 버린다. reasoning의 끝 공백은 다음 reasoning 조각까지 보류하고 종료 시 제거한다. `include_reasoning=false`라도 상태 전이를 수행한다. `PE:546-605,850-871,904-990,1107-1137`, `A:486-510`.
5. 토큰 카운터는 200008 다음부터 200010 또는 200006 직전까지의 payload만 센다. `is_reasoning_end`는 별도다. 역방향으로 가장 최근 `{200004,200008,200006}` 하나를 기억하고 처음 만나는 role이 model이며 기억한 ID가 200004일 때만 참이다. role이 없으면 기억한 ID가 200004인지 본다. `A:428-484`.
6. JSON 응답 형식은 기본적으로 `(200001 200008 free 200010)* 200001 200004 JSON 200010`으로 제약하며 free에서 제어 표식을 제외한다. 빈 assistant continuation이면 `JSON 200010`, 비어 있지 않은 continuation은 오류다. named/required tool 선택은 이 JSON 제약을 적용하지 않으며 구조화 호출 문법 강제가 없다. `A:335-397`, `tool_parsers/inkling_tool_parser.py:7-11`.

예를 들어 `200001 200008 "R " 200010 200001 "f" 200049 '{"name":"f","args":{"k":"v"}}' 200010 200001 200004 "ok" 200010 200006`에서 따옴표로 표시한 구간은 텍스트 조각이다. 최종 reasoning은 `R`, function name은 `f`, arguments 문자열은 `{"k":"v"}`, content는 `ok`다. `<|content_invoke_`와 `tool_json|>`가 서로 다른 전송 조각에 와도 결과가 같아야 한다.

## 7. 로짓·출력 불일치 점검 Top 10

| # | 첫 비교 지점 | 확인할 불변식과 근거 |
|---:|---|---|
| 1 | 첫 expert weight | NV low nibble 먼저, `amax/2688` 곱은 한 번. MX는 행별 `2^(b−127)`. §2.4의 두 블록과 비교한다. `O/nvfp4.py:132-161`, `O/moe.py:348-355`, `O/moe_sm120.py:67-82,122-154` |
| 2 | 방문 0 입력과 출력 norm | embed_norm 후 attn_norm. 모든 target RMS의 gamma를 그대로 곱한다. `O/norm.py:37-44`, `N/loop.py:259-263` |
| 3 | 여섯 층 경계 | first에서는 이전 P를 보존하고 새 부분합에 넣지 않는다. AttnRes의 key와 value 모두 RMS 보정, 쿼리 /48 한 번. `N/loop.py:269-307`, `O/attn_res.py:212-244` |
| 4 | 방문 18,30 진입 | 직전 패스 두 블록 복제 후 pre 복원, 네 controller의 gain/forget 순서와 독립 캐시 확인. `N/loop.py:181-190,363-385`, `O/loop.py:67-72` |
| 5 | chunk 경계의 conv 3행 | 입력 원본 캐시, static 과거 우선 /√5, dynamic 현재 우선 /3. `O/sconv.py:5-22,128-184,256-267` |
| 6 | t=1023,1024,8191,8192 | Global 장거리 상대항 0, SWA 장거리 제외, τ는 Global Q/R clip 반올림 후에만 적용. `O/norm.py:74-82`, `O/attention.py:347-370`, `O/attention_sm90.py:192-201` |
| 7 | attention 출력 | K clip·V gamma 없는 RMS 후 FP8, score에서 상대항은 별도 더하기, gate 뒤 `σ(lse−sink)`. `O/sconv.py:823-843`, `O/attention.py:295-305` |
| 8 | top-8과 w2 입력 | bias는 선택 전용. γ 합 8, 교차 배치한 gate/up과 raw gate sigmoid, γ는 w2 양자화 전. `O/moe.py:33-65`, `O/activation.py:63-79` |
| 9 | head와 draft 후보 | 유효 200058만. target cap과 draft의 edge 후 cap을 구분하고 피처는 세 번의 pre-visit partial과 마지막 Y로 맞춘다. `LP:184-218`, `N/loop.py:386-411`, `Q2:507-519,578-593` |
| 10 | 첫 기각 후 다음 행 | block-8은 draft만 비인과, 7개 조건부 분포의 실제 행을 저장한다. `c=b+1+k`이면 확정 구간은 `[0,c)`이고 correction은 다음 anchor다. `F2:42-79`, `F:864-928`, `v1/worker/gpu/input_batch.py:643-654` |
