# Qwen4-35B-A3B · DFlash2 · Engram PLE 수학 및 텐서 명세

Phase 2의 기준은 **mlfix 텍스트 전용, TP=2, PP=1, EP 없이 256개 전문가 각각의 중간 차원을 두 GPU가 반분**하는 경로다. 기본형은 7개 제안을 검증하고 장문형은 드래프트를 끈다. 체크포인트에 함께 들어 있는 vision·MTP도 색인과 크기 검증에 포함한다. 실행 범위의 근거는 `A/config.json:2-8,79-89,128-145`, `S/serve_vllm_opt.sh:20-49,58-72`, `Main:10-28`, `Batch:8-20`, `Log:1,8,75-86,108-118`이다.

**근거 읽는 법** — 아래 경로 약칭 뒤의 숫자는 1부터 센 줄 번호다. 실행 로그 버전은 `0.35.0rc1.dev528+gfce098680`이다(`Log:30`, `V/_version.py:21-24`). 이진 safetensors의 `:1`은 선두 u64 다음의 단일 JSON 헤더 줄이다. 텐서 키와 바이트 범위를 함께 사용한다. 표·식의 근거는 직전 또는 직후 문단에서 묶어 표시한다. Python 계산은 헤더·설정·명시한 배치 규칙에서 유도했다. “설계”는 barbatos 구현 계약, “로그”는 기존 vLLM 기록이다. 이 문서 작성 시 가중치 payload, GPU 수치·속도·절전 전이는 시험하지 않았다.

|표기|파일 또는 디렉터리|
|---|---|
|A| `/data/model/Qwen4-35B-A3B-NVFP4-RadixArk-mlfix` |
|I| `A/model.safetensors.index.json` |
|D| `/data/model/dflash2_block_input` |
|S| `/hdd/tools/qwen4_speed` |
|Main / Batch| `S/serve_qwen4_fp8_dflash2_main.sh` / `S/serve_qwen4_fp8_batch_longctx.sh` |
|Log| `S/logs/vllm_nvme_v2_cpu_offload.log` |
|P| `/hdd/tools/vllm-qwen4/.venv/lib/python3.12/site-packages` |
|H / HCf| `P/transformers/models/qwen4_exp/modeling_qwen4_exp.py` / 같은 디렉터리의 `configuration_qwen4_exp.py` |
|V / M| `P/vllm` / `V/model_executor` |
|N / C| `V/models/qwen4_exp/nvidia` / `V/models/qwen4_exp/common` |
|G / F| `M/layers/mamba/gdn/qwen_gdn_linear_attn.py` / `V/third_party/flash_linear_attention/ops` |
|O| `M/layers/quantization` |
|B / J| `M/models/qwen3_dflash2.py` / `V/v1/worker/gpu/spec_decode` |
|별도 경로 없는 .md| 이 문서와 같은 `docs/spec/` |
|별도 경로 없는 .2.gz| `/usr/share/man/man2/`에서 압축 해제한 원문 줄 |

`qwen4_moe`는 이 설치본에서 `qwen4_exp`로 변환된다. 원래 `full_attention`인 10개 층은 설정 생성 시 `indexed_attention`이 된다. Python의 클래스 이름으로 다른 모델을 선택하지 않는다. `V/transformers_utils/config.py:447-458`, `M/models/registry.py:647-654`, `HCf:169-187`, `N/model.py:305-338`.

## 1. 체크포인트 전수 지도

### 1.1 파일과 무결성

파일 번호 1…11은 `A/model-{s:05d}-of-00011.safetensors`, 12는 `D/model.safetensors`다. 11개 본체 파일은 **124,267키, payload 46,861,194,748 B, 파일 합 46,877,915,780 B**다. D는 **81키, 395,158,784개 BF16, 790,317,568 B**다. 본체 중 `model.visual.*` 333키 893,142,496 B, `mtp.*` 31키 1,717,249,536 B를 건너뛴다. 근거는 `I:2-124272`, 각 파일 `:1`, `D/README.md:17-33` 및 아래 검산이다.

|파일|헤더 N|키 수|데이터 B|파일 B|
|---|---:|---:|---:|---:|
|1|4,376|27|4,320,096,768|4,320,101,152|
|2|4,384|27|4,320,096,768|4,320,101,160|
|3|4,384|27|4,320,096,768|4,320,101,160|
|4|4,392|27|4,320,096,768|4,320,101,168|
|5|3,264|20|3,200,071,680|3,200,074,952|
|6|2,352,152|17,624|4,999,506,572|5,001,858,732|
|7|3,847,504|28,646|4,999,808,192|5,003,655,704|
|8|3,820,016|28,335|4,981,233,712|4,985,053,736|
|9|3,815,120|28,299|4,999,545,344|5,003,360,472|
|10|2,864,704|21,230|4,780,592,256|4,783,456,968|
|11|648|5|1,620,049,920|1,620,050,576|
|12|8,776|81|790,317,568|790,326,352|

본체의 dtype별 집계는 다음과 같다. DFlash2는 전부 BF16이다. 근거는 위와 같은 헤더 전체와 `I:2-5`다.

|본체 dtype|키 수|데이터 B|
|---|---:|---:|
|BF16|1,255|8,261,096,672|
|F32|61,441|245,764|
|F8_E4M3|30,848|22,493,724,672|
|I64|3|280|
|U8|30,720|16,106,127,360|

### 1.2 손실 없는 키 전개표

`L.`은 `model.language_model.layers.{l}.`이다. `l`은 0…39, `linear_attn`이면 `l%4!=3`, `self_attn`이면 `l%4==3`, `ple`이면 1이다. `{e}`는 0…255, `{p}`는 0…127, `{b}`는 0…26, D의 `{j}`는 0…4다. 모든 인덱스는 0 패딩 없는 십진수다. 각 행의 독립 변수를 모두 전개한다. `[]`는 원소 한 개인 스칼라다. 마지막 열은 해당 키들의 색인 첫 줄…끝 줄로 다른 행과 겹칠 수 있다. 키별 실제 파일은 `I.weight_map[key]`, shape·dtype·offset의 일차 근거는 해당 파일 `:1`의 JSON 필드다. 12번은 D 전용이다. 표에서 `D:1`은 `D/model.safetensors:1`을 줄인 표기다.

#### 본체

|키|shape|dtype|개수|B/개|합계 B|파일|I 줄 또는 D 헤더|
|---|---|---|---:|---:|---:|---|---|
|`L.attn_hyper_connection.block_inject_weight.weight`|`[4, 8192]`|BF16|40|65,536|2,621,440|6,7,8,9,10|11–120815|
|`L.attn_hyper_connection.hc_norm.weight`|`[8192]`|BF16|40|16,384|655,360|6,7,8,9,10|12–120816|
|`L.attn_hyper_connection.input_mix_weight_down.weight`|`[256, 8192]`|BF16|40|4,194,304|167,772,160|6,7,8,9,10|13–120817|
|`L.attn_hyper_connection.input_mix_weight_up.weight`|`[8192, 256]`|BF16|40|4,194,304|167,772,160|6,7,8,9,10|14–120818|
|`L.linear_attn.A_log`|`[32]`|BF16|30|64|1,920|6,7,8,9,10|15–120819|
|`L.linear_attn.conv1d.weight`|`[8192, 1, 4]`|BF16|30|65,536|1,966,080|6,7,8,9,10|16–120820|
|`L.linear_attn.dt_bias`|`[32]`|BF16|30|64|1,920|6,7,8,9,10|17–120821|
|`L.linear_attn.in_proj_a.weight`|`[32, 2048]`|BF16|30|131,072|3,932,160|6,7,8,9,10|18–120822|
|`L.linear_attn.in_proj_b.weight`|`[32, 2048]`|BF16|30|131,072|3,932,160|6,7,8,9,10|19–120823|
|`L.linear_attn.in_proj_qkv.weight`|`[8192, 2048]`|BF16|30|33,554,432|1,006,632,960|6,7,8,9,10|20–120824|
|`L.linear_attn.in_proj_z.weight`|`[4096, 2048]`|BF16|30|16,777,216|503,316,480|6,7,8,9,10|21–120825|
|`L.linear_attn.norm.weight`|`[128]`|BF16|30|256|7,680|6,7,8,9,10|22–120826|
|`L.linear_attn.out_proj.weight`|`[2048, 4096]`|BF16|30|16,777,216|503,316,480|6,7,8,9,10|23–120827|
|`L.mlp.experts.{e}.down_proj.input_scale`|`[]`|F32|10240|4|40,960|6,7,8,9,10|24–123888|
|`L.mlp.experts.{e}.down_proj.weight`|`[2048, 256]`|U8|10240|524,288|5,368,709,120|6,7,8,9,10|25–123889|
|`L.mlp.experts.{e}.down_proj.weight_scale`|`[2048, 32]`|F8_E4M3|10240|65,536|671,088,640|6,7,8,9,10|26–123890|
|`L.mlp.experts.{e}.down_proj.weight_scale_2`|`[]`|F32|10240|4|40,960|6,7,8,9,10|27–123891|
|`L.mlp.experts.{e}.gate_proj.input_scale`|`[]`|F32|10240|4|40,960|6,7,8,9,10|28–123892|
|`L.mlp.experts.{e}.gate_proj.weight`|`[512, 1024]`|U8|10240|524,288|5,368,709,120|6,7,8,9,10|29–123893|
|`L.mlp.experts.{e}.gate_proj.weight_scale`|`[512, 128]`|F8_E4M3|10240|65,536|671,088,640|6,7,8,9,10|30–123894|
|`L.mlp.experts.{e}.gate_proj.weight_scale_2`|`[]`|F32|10240|4|40,960|6,7,8,9,10|31–123895|
|`L.mlp.experts.{e}.up_proj.input_scale`|`[]`|F32|10240|4|40,960|6,7,8,9,10|32–123896|
|`L.mlp.experts.{e}.up_proj.weight`|`[512, 1024]`|U8|10240|524,288|5,368,709,120|6,7,8,9,10|33–123897|
|`L.mlp.experts.{e}.up_proj.weight_scale`|`[512, 128]`|F8_E4M3|10240|65,536|671,088,640|6,7,8,9,10|34–123898|
|`L.mlp.experts.{e}.up_proj.weight_scale_2`|`[]`|F32|10240|4|40,960|6,7,8,9,10|35–123899|
|`L.mlp.gate.weight`|`[256, 2048]`|BF16|40|1,048,576|41,943,040|6,7,8,9,10|3096–123900|
|`L.mlp.shared_expert.down_proj.weight`|`[2048, 512]`|BF16|40|2,097,152|83,886,080|6,7,8,9,10|3097–123901|
|`L.mlp.shared_expert.gate_proj.weight`|`[512, 2048]`|BF16|40|2,097,152|83,886,080|6,7,8,9,10|3098–123902|
|`L.mlp.shared_expert.up_proj.weight`|`[512, 2048]`|BF16|40|2,097,152|83,886,080|6,7,8,9,10|3099–123903|
|`L.mlp.shared_expert_gate.weight`|`[1, 2048]`|BF16|40|4,096|163,840|6,7,8,9,10|3100–123904|
|`L.mlp_hyper_connection.block_inject_weight.weight`|`[4, 8192]`|BF16|40|65,536|2,621,440|6,7,8,9,10|3101–123905|
|`L.mlp_hyper_connection.hc_norm.weight`|`[8192]`|BF16|40|16,384|655,360|6,7,8,9,10|3102–123906|
|`L.mlp_hyper_connection.input_mix_weight_down.weight`|`[256, 8192]`|BF16|40|4,194,304|167,772,160|6,7,8,9,10|3103–123907|
|`L.mlp_hyper_connection.input_mix_weight_up.weight`|`[8192, 256]`|BF16|40|4,194,304|167,772,160|6,7,8,9,10|3104–123908|
|`L.ple.conv1d.weight`|`[8192, 1, 4]`|BF16|1|65,536|65,536|6|6199|
|`L.ple.key_proj.weight`|`[8192, 2048]`|BF16|1|33,554,432|33,554,432|6|6200|
|`L.ple.norm_conv.weight`|`[8192]`|BF16|1|16,384|16,384|6|6201|
|`L.ple.norm_key.weight`|`[8192]`|BF16|1|16,384|16,384|6|6202|
|`L.ple.norm_query.weight`|`[8192]`|BF16|1|16,384|16,384|6|6203|
|`L.ple.ple_embedding.layer_multipliers`|`[3]`|I64|1|24|24|6|6204|
|`L.ple.ple_embedding.ngram_embedding.shard_{p}.weight`|`[1250028, 128]`|F8_E4M3|128|160,003,584|20,480,458,752|1,2,3,4,5|6205–6332|
|`L.ple.ple_embedding.ngram_embedding.weight_scale`|`[1]`|F32|1|4|4|6|6333|
|`L.ple.ple_embedding.ngram_heads_offsets`|`[16]`|I64|1|128|128|6|6334|
|`L.ple.ple_embedding.ngram_heads_vocab_sizes`|`[16]`|I64|1|128|128|6|6335|
|`L.ple.value_proj.weight`|`[2048, 2048]`|BF16|1|8,388,608|8,388,608|6|6336|
|`L.self_attn.indexer.index_qk_proj.weight`|`[640, 2048]`|BF16|10|2,621,440|26,214,400|6,7,8,9,10|12516–117712|
|`L.self_attn.indexer.k_layernorm.weight`|`[128]`|BF16|10|256|2,560|6,7,8,9,10|12517–117713|
|`L.self_attn.indexer.q_layernorm.weight`|`[128]`|BF16|10|256|2,560|6,7,8,9,10|12518–117714|
|`L.self_attn.k_norm.weight`|`[256]`|BF16|10|512|5,120|6,7,8,9,10|12519–117715|
|`L.self_attn.k_proj.weight`|`[512, 2048]`|BF16|10|2,097,152|20,971,520|6,7,8,9,10|12520–117716|
|`L.self_attn.o_proj.weight`|`[2048, 4096]`|BF16|10|16,777,216|167,772,160|6,7,8,9,10|12521–117717|
|`L.self_attn.q_norm.weight`|`[256]`|BF16|10|512|5,120|6,7,8,9,10|12522–117718|
|`L.self_attn.q_proj.weight`|`[8192, 2048]`|BF16|10|33,554,432|335,544,320|6,7,8,9,10|12523–117719|
|`L.self_attn.v_proj.weight`|`[512, 2048]`|BF16|10|2,097,152|20,971,520|6,7,8,9,10|12524–117720|
|`lm_head.weight`|`[248320, 2048]`|BF16|1|1,017,118,720|1,017,118,720|10|6|
|`model.language_model.embed_tokens.weight`|`[248320, 2048]`|BF16|1|1,017,118,720|1,017,118,720|6|7|
|`model.language_model.hyper_connection_mixer.hc_norm.weight`|`[8192]`|BF16|1|16,384|16,384|10|8|
|`model.language_model.hyper_connection_mixer.input_mix_weight_down.weight`|`[256, 8192]`|BF16|1|4,194,304|4,194,304|10|9|
|`model.language_model.hyper_connection_mixer.input_mix_weight_up.weight`|`[8192, 256]`|BF16|1|4,194,304|4,194,304|10|10|
|`model.visual.blocks.{b}.attn.proj.bias`|`[1152]`|BF16|27|2,304|62,208|6|123909–124221|
|`model.visual.blocks.{b}.attn.proj.weight`|`[1152, 1152]`|BF16|27|2,654,208|71,663,616|6|123910–124222|
|`model.visual.blocks.{b}.attn.qkv.bias`|`[3456]`|BF16|27|6,912|186,624|6|123911–124223|
|`model.visual.blocks.{b}.attn.qkv.weight`|`[3456, 1152]`|BF16|27|7,962,624|214,990,848|6|123912–124224|
|`model.visual.blocks.{b}.mlp.linear_fc1.bias`|`[4304]`|BF16|27|8,608|232,416|6|123913–124225|
|`model.visual.blocks.{b}.mlp.linear_fc1.weight`|`[4304, 1152]`|BF16|27|9,916,416|267,743,232|6|123914–124226|
|`model.visual.blocks.{b}.mlp.linear_fc2.bias`|`[1152]`|BF16|27|2,304|62,208|6|123915–124227|
|`model.visual.blocks.{b}.mlp.linear_fc2.weight`|`[1152, 4304]`|BF16|27|9,916,416|267,743,232|6|123916–124228|
|`model.visual.blocks.{b}.norm1.bias`|`[1152]`|BF16|27|2,304|62,208|6|123917–124229|
|`model.visual.blocks.{b}.norm1.weight`|`[1152]`|BF16|27|2,304|62,208|6|123918–124230|
|`model.visual.blocks.{b}.norm2.bias`|`[1152]`|BF16|27|2,304|62,208|6|123919–124231|
|`model.visual.blocks.{b}.norm2.weight`|`[1152]`|BF16|27|2,304|62,208|6|123920–124232|
|`model.visual.merger.linear_fc1.bias`|`[4608]`|BF16|1|9,216|9,216|6|124233|
|`model.visual.merger.linear_fc1.weight`|`[4608, 4608]`|BF16|1|42,467,328|42,467,328|6|124234|
|`model.visual.merger.linear_fc2.bias`|`[2048]`|BF16|1|4,096|4,096|6|124235|
|`model.visual.merger.linear_fc2.weight`|`[2048, 4608]`|BF16|1|18,874,368|18,874,368|6|124236|
|`model.visual.merger.norm.bias`|`[1152]`|BF16|1|2,304|2,304|6|124237|
|`model.visual.merger.norm.weight`|`[1152]`|BF16|1|2,304|2,304|6|124238|
|`model.visual.patch_embed.proj.bias`|`[1152]`|BF16|1|2,304|2,304|6|124239|
|`model.visual.patch_embed.proj.weight`|`[1152, 3, 2, 16, 16]`|BF16|1|3,538,944|3,538,944|6|124240|
|`model.visual.pos_embed.weight`|`[2304, 1152]`|BF16|1|5,308,416|5,308,416|6|124241|
|`mtp.fc_embedding.weight`|`[2048, 2048]`|BF16|1|8,388,608|8,388,608|10|124242|
|`mtp.fc_hidden.weight`|`[2048, 2048]`|BF16|1|8,388,608|8,388,608|10|124243|
|`mtp.hyper_connection_mixer.hc_norm.weight`|`[8192]`|BF16|1|16,384|16,384|10|124244|
|`mtp.hyper_connection_mixer.input_mix_weight_down.weight`|`[256, 8192]`|BF16|1|4,194,304|4,194,304|10|124245|
|`mtp.hyper_connection_mixer.input_mix_weight_up.weight`|`[8192, 256]`|BF16|1|4,194,304|4,194,304|10|124246|
|`mtp.layers.0.attn_hyper_connection.block_inject_weight.weight`|`[4, 8192]`|BF16|1|65,536|65,536|10|124247|
|`mtp.layers.0.attn_hyper_connection.hc_norm.weight`|`[8192]`|BF16|1|16,384|16,384|10|124248|
|`mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight`|`[256, 8192]`|BF16|1|4,194,304|4,194,304|10|124249|
|`mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight`|`[8192, 256]`|BF16|1|4,194,304|4,194,304|10|124250|
|`mtp.layers.0.mlp.experts.down_proj`|`[256, 2048, 512]`|BF16|1|536,870,912|536,870,912|11|124251|
|`mtp.layers.0.mlp.experts.gate_up_proj`|`[256, 1024, 2048]`|BF16|1|1,073,741,824|1,073,741,824|11|124252|
|`mtp.layers.0.mlp.gate.weight`|`[256, 2048]`|BF16|1|1,048,576|1,048,576|11|124253|
|`mtp.layers.0.mlp.shared_expert.down_proj.weight`|`[2048, 512]`|BF16|1|2,097,152|2,097,152|10|124254|
|`mtp.layers.0.mlp.shared_expert.gate_proj.weight`|`[512, 2048]`|BF16|1|2,097,152|2,097,152|10|124255|
|`mtp.layers.0.mlp.shared_expert.up_proj.weight`|`[512, 2048]`|BF16|1|2,097,152|2,097,152|10|124256|
|`mtp.layers.0.mlp.shared_expert_gate.weight`|`[1, 2048]`|BF16|1|4,096|4,096|10|124257|
|`mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight`|`[4, 8192]`|BF16|1|65,536|65,536|10|124258|
|`mtp.layers.0.mlp_hyper_connection.hc_norm.weight`|`[8192]`|BF16|1|16,384|16,384|10|124259|
|`mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight`|`[256, 8192]`|BF16|1|4,194,304|4,194,304|11|124260|
|`mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight`|`[8192, 256]`|BF16|1|4,194,304|4,194,304|11|124261|
|`mtp.layers.0.self_attn.indexer.index_qk_proj.weight`|`[640, 2048]`|BF16|1|2,621,440|2,621,440|10|124262|
|`mtp.layers.0.self_attn.indexer.k_layernorm.weight`|`[128]`|BF16|1|256|256|10|124263|
|`mtp.layers.0.self_attn.indexer.q_layernorm.weight`|`[128]`|BF16|1|256|256|10|124264|
|`mtp.layers.0.self_attn.k_norm.weight`|`[256]`|BF16|1|512|512|10|124265|
|`mtp.layers.0.self_attn.k_proj.weight`|`[512, 2048]`|BF16|1|2,097,152|2,097,152|10|124266|
|`mtp.layers.0.self_attn.o_proj.weight`|`[2048, 4096]`|BF16|1|16,777,216|16,777,216|10|124267|
|`mtp.layers.0.self_attn.q_norm.weight`|`[256]`|BF16|1|512|512|10|124268|
|`mtp.layers.0.self_attn.q_proj.weight`|`[8192, 2048]`|BF16|1|33,554,432|33,554,432|10|124269|
|`mtp.layers.0.self_attn.v_proj.weight`|`[512, 2048]`|BF16|1|2,097,152|2,097,152|10|124270|
|`mtp.pre_fc_norm_embedding.weight`|`[2048]`|BF16|1|4,096|4,096|10|124271|
|`mtp.pre_fc_norm_hidden.weight`|`[8192]`|BF16|1|16,384|16,384|10|124272|

#### DFlash2

|키|shape|dtype|개수|B/개|합계 B|파일|I 줄 또는 D 헤더|
|---|---|---|---:|---:|---:|---|---|
|`candidate_selector.hidden_projection.weight`|`[256, 2048]`|BF16|1|1,048,576|1,048,576|12|D:1|
|`candidate_selector.predecessor_codebook`|`[248320, 256]`|BF16|1|127,139,840|127,139,840|12|D:1|
|`candidate_selector.successor_codebook`|`[248320, 256]`|BF16|1|127,139,840|127,139,840|12|D:1|
|`fc.weight`|`[2048, 10240]`|BF16|1|41,943,040|41,943,040|12|D:1|
|`hidden_norm.weight`|`[2048]`|BF16|1|4,096|4,096|12|D:1|
|`layers.{j}.attention_conv.base_kernel`|`[2, 2, 2048]`|BF16|5|16,384|81,920|12|D:1|
|`layers.{j}.attention_conv.kernel_projection.weight`|`[512, 2048]`|BF16|5|2,097,152|10,485,760|12|D:1|
|`layers.{j}.input_layernorm.weight`|`[2048]`|BF16|5|4,096|20,480|12|D:1|
|`layers.{j}.mlp.down_proj.weight`|`[2048, 6144]`|BF16|5|25,165,824|125,829,120|12|D:1|
|`layers.{j}.mlp.gate_proj.weight`|`[6144, 2048]`|BF16|5|25,165,824|125,829,120|12|D:1|
|`layers.{j}.mlp.up_proj.weight`|`[6144, 2048]`|BF16|5|25,165,824|125,829,120|12|D:1|
|`layers.{j}.mlp_conv.base_kernel`|`[2, 2, 2048]`|BF16|5|16,384|81,920|12|D:1|
|`layers.{j}.mlp_conv.kernel_projection.weight`|`[512, 2048]`|BF16|5|2,097,152|10,485,760|12|D:1|
|`layers.{j}.post_attention_layernorm.weight`|`[2048]`|BF16|5|4,096|20,480|12|D:1|
|`layers.{j}.self_attn.k_norm.weight`|`[128]`|BF16|5|256|1,280|12|D:1|
|`layers.{j}.self_attn.k_proj.weight`|`[256, 2048]`|BF16|5|1,048,576|5,242,880|12|D:1|
|`layers.{j}.self_attn.o_proj.weight`|`[2048, 2048]`|BF16|5|8,388,608|41,943,040|12|D:1|
|`layers.{j}.self_attn.q_norm.weight`|`[128]`|BF16|5|256|1,280|12|D:1|
|`layers.{j}.self_attn.q_proj.weight`|`[2048, 2048]`|BF16|5|8,388,608|41,943,040|12|D:1|
|`layers.{j}.self_attn.v_proj.weight`|`[256, 2048]`|BF16|5|1,048,576|5,242,880|12|D:1|
|`norm.weight`|`[2048]`|BF16|1|4,096|4,096|12|D:1|

### 1.3 PLE의 NVMe 주소

**`model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{p}.weight`** 한 개는 `F8_E4M3[1250028,128]`, 160,003,584 B다. 총 160,003,584행, **20,480,458,752 B = 19.073913574 GiB**다. `layers.1.ple.*` 전체는 138키 20,522,516,764 B다. 숫자 접미사 `p`는 체크포인트 안의 논리 파트다. 파일 내 위치와 구분한다. `A/config.json:74,90-91,101-105,120,204-230`, `I:6199-6336`, `N/ngram_embedding.py:672-739`, 파일 1…6 `:1`.

|절대 디렉터리 A 아래 파일명|p (양끝 포함)|첫 payload 절대 B|물리 순서|
|---|---|---:|---|
|model-00001-of-00011.safetensors|0…26|4,384|0, 1, 10…19, 2, 20…26, 3…9|
|model-00002-of-00011.safetensors|27…53|4,392|27…53|
|model-00003-of-00011.safetensors|54…80|4,392|54…80|
|model-00004-of-00011.safetensors|81…107|4,400|100…107, 81…99|
|model-00005-of-00011.safetensors|108…127|3,272|108…127|

논리 행 `r`의 `(p,u)=divmod(r,1250028)`. `I[key]`는 이하 `I.weight_map[key]`를 뜻한다. 해당 파일의 `8+N+header[key].data_offsets[0]+128*u`부터 128 B를 읽는다. 동치식은 표의 첫 주소 + 물리 순번(0부터) × 160,003,584 + 128u다. 전역 FP32 `weight_scale[1]`, I64 multiplier·size·offset은 **파일 6**에 따로 있다. `I:6204-6335`, `N/ngram_embedding.py:145-166,674-694,717-745`, `C/ngram_embedding.py:367-423`.

파일 6인 `A/model-00006-of-00011.safetensors:1`에서 같은 `model.language_model.layers.1.ple.ple_embedding.` 아래의 작은 텐서는 다음 절대 바이트 구간을 갖는다. 끝 주소는 배타적이다. 근거는 해당 헤더와 `I:6204,6333-6335`다.

|suffix|[start,end) B|형식|
|---|---|---|
|`layer_multipliers`|[2352160,2352184)|I64[3]|
|`ngram_heads_offsets`|[2352184,2352312)|I64[16]|
|`ngram_heads_vocab_sizes`|[2352312,2352440)|I64[16]|
|`ngram_embedding.weight_scale`|[2364728,2364732)|F32[1]|

### 1.4 전수 검산 Python

저장소 루트에서 아래와 뒤의 집계 코드를 같은 Python 3 세션으로 순차 실행한다. 파일 읽기는 길이 필드와 헤더까지다. `t[key]`는 파일 번호, dtype, shape, 바이트 수, 파일 기준 시작점을 보존한다. 필요 시 `print(k,s,d,...)`의 주석을 해제하면 개별 키 전부가 물리 순서로 복원된다. 근거는 §1.1의 12개 헤더와 `I:2-124272`다.

```python
from pathlib import Path
from collections import Counter,defaultdict
import json,struct,math,re
A=Path("/data/model/Qwen4-35B-A3B-NVFP4-RadixArk-mlfix")
D=Path("/data/model/dflash2_block_input")
idx=A/"model.safetensors.index.json"
I=json.loads(idx.read_bytes())
lines={line.strip().split('"')[1]:i for i,line in enumerate(idx.open(),1) if 'safetensors"' in line}
t={}
stats=[]
for s,p in enumerate(sorted(A.glob("*.safetensors"))+[D/"model.safetensors"],1):
    with p.open("rb",buffering=0) as f:
        h=struct.unpack("<Q",f.read(8))[0]
        b=f.read(h)
    z=json.loads(b)
    z.pop("__metadata__",None)
    end=0
    for k,v in sorted(z.items(),key=lambda kv:kv[1]["data_offsets"][0]):
        x,y=v["data_offsets"]
        d,w=v["dtype"],tuple(v["shape"])
        assert k not in t and x==end and y-x==math.prod(w)*{"BF16":2,"F32":4,"U8":1,"F8_E4M3":1,"I64":8,"I32":4,"F16":2}[d]
        assert s==12 or I["weight_map"][k]==p.name
        t[k]=(s,d,w,y-x,8+h+x)
        end=y
    assert p.stat().st_size==8+h+end
    stats.append((s,h,len(z),end,8+h+end))
assert {k for k,v in t.items() if v[0]!=12}==set(I["weight_map"])
assert sum(row[3] for row in stats[:-1])==I["metadata"]["total_size"]
for s,h,count,payload,total in stats:
    print(s,h,count,payload,total)
for is_draft in (False,True):
    counts,sizes=Counter(),Counter()
    for s,d,_,size,_ in t.values():
        if (s==12)==is_draft:
            counts[d]+=1
            sizes[d]+=size
    print(is_draft,counts,sizes,sum(counts.values()),sum(sizes.values()),
          sum(row[4] for row in stats if (row[0]==12)==is_draft))
for prefix in ("model.visual.","mtp."):
    lengths=[v[3] for k,v in t.items() if k.startswith(prefix)]
    print(prefix,len(lengths),sum(lengths))
for s in range(1,6):
    parts=[int(k.split("shard_")[1].split(".")[0]) for k,v in t.items() if v[0]==s]
    assert parts==sorted(range(27*(s-1),min(27*s,128)),key=str)
for k,(s,d,w,n,o) in t.items():
    # print(k,s,d,w,n,o,o+n,lines.get(k,1))
    assert o+n <= stats[s-1][-1]

# §1.2의 132행을 다시 전개한다. 중복과 누락을 모두 오류로 본다.
import ast,itertools
doc=Path("docs/spec/qwen4-math-spec.md").read_text(encoding="utf-8")
tables=doc.split("### 1.2 ",1)[1].split("### 1.3 ",1)[0]
seen=set()
rows=0
for line in tables.splitlines():
    if not line.startswith("|`"):
        continue
    key,shape,dt,count,width,total,files,loc=line.strip("|").replace("`","").split("|")
    if key.startswith("L."):
        key="model.language_model.layers.{l}."+key[2:]
    layers=range(40)
    if ".linear_attn." in key:
        layers=[i for i in layers if i%4!=3]
    elif ".self_attn." in key:
        layers=range(3,40,4)
    elif ".ple." in key:
        layers=[1]
    domains=dict(l=layers,e=range(256),p=range(128),b=range(27),j=range(5))
    args=re.findall(r"\{(.)\}",key)
    keys=[key.format(**dict(zip(args,vs)))
          for vs in itertools.product(*(domains[a] for a in args))]
    num,size,agg=(int(x.replace(",","")) for x in (count,width,total))
    expected=(dt,tuple(ast.literal_eval(shape)),size)
    assert len(keys)==num and num*size==agg
    for k in keys:
        assert k not in seen and t[k][1:4]==expected,k
        seen.add(k)
    assert sorted({t[k][0] for k in keys})==list(map(int,files.split(",")))
    if files=="12":
        assert loc=="D:1"
    else:
        ls=[lines[k] for k in keys]
        assert (min(ls),max(ls))==(int(loc.split("–")[0]),int(loc.split("–")[-1]))
    rows+=1
assert rows==132 and len(seen)==124348 and seen==t.keys()
print(rows,len(seen),len(t.keys()-seen))   # 132 124348 0
```

## 2. 40층 텍스트 정방향

### 2.1 순회와 표기

한 요청 안에서 절대 토큰 위치 `t`, 층 `l`, 헤드와 채널은 0부터 센다. 배치의 물리 행 수를 T, 폭을 H=2048로 둔다. 행 텐서의 선형 사상은 `L_W(x)=x Wᵀ`, 체크포인트는 C 연속 `[out,in]`, 텍스트 projection에 bias가 없다. 아래 §3의 양자화와 §5의 TP 배치를 이 사상에 적용한다. `b(x)`는 BF16으로 반올림, `σ`는 sigmoid, `silu(x)=xσ(x)`, `⊙`는 원소별 곱이다. 감소 연산은 별도 표기가 없으면 FP32를 기준으로 한다. `R_w(x)=x·rsqrt(mean(x²)+10⁻⁶)⊙w`, `G_w(x)=b(R_{1+w}(x))`다. HC·PLE와 타깃 Q/K의 Gemma식 affine에는 1을 더한다. GDN 출력과 드래프트의 일반 RMSNorm은 저장된 w를 쓴다. `A/config.json:8-27,69-123`, `H:154-198,926-955,1112-1138,1318-1330`, `D/config.json:10-16`, §1.2.

```text
X[t,c,:] = embed_tokens[id[t],:]     c=0,1,2,3     # [T,4,H]
for l = 0..39:
    if l == 1: X = PLE(X, ids, history)             # 외부 잔차 포함
    x, a = read(attn_hyper_connection[l], X)
    if l in capture_set: save block_input[l] = x     # §4
    y = QSA[l](x) if l % 4 == 3 else GDN[l](x)
    X = write(X, a, y)
    x, a = read(mlp_hyper_connection[l], X)
    X = write(X, a, MoE[l](x))
h = read_without_inject(hyper_connection_mixer, X)
logits = L_lm_head(h)                                # [T_selected,248320]
```

QSA 층은 **3, 7, 11, 15, 19, 23, 27, 31, 35, 39**, 나머지 30층은 GDN이다. 각 층의 두 HC는 독립이다. embedding 행을 연속으로 네 번 복사하고 마지막 mixer 직후 untied head를 적용한다. 추가 decoder RMSNorm이나 embedding 배율을 넣지 않는다. PLE는 `ple_layer_ids=[2]`를 1부터 세므로 **두 번째 decoder의 attention HC 직전**에 한 번만 실행한다. `A/config.json:27-68,103-105,121-125`, `H:1378-1429,1582-1599,1707-1721`, `N/model.py:289-305,382-446,694-714,734-764,825-838,951-989,1142-1144`, `I:6-10`.

### 2.2 HyperConnections의 mix, read, write

한 토큰에서 c는 스트림, d는 채널이다. flatten 인덱스는 `c*2048+d`다. Wd, Wu, Wi는 순서대로 `input_mix_weight_down`, `input_mix_weight_up`, `block_inject_weight`다. 표준 경로 및 BF16 경계의 근거는 `C/hyperconnection.py:81-97,171-206,216-251`, `H:1112-1140,1421-1428`, `N/ops/hc.py:58-65,116-119,166-176,312-319,419-439,691-713`다.

```text
N[c,:] = G_{hc_norm[c,:]}(X[c,:])                  # 그룹마다 2048, affine은 8192
n      = flatten(N)                                  # [8192]
r      = b(silu(b(Wd n)/4))                           # [256]
v      = Wu r                                          # FP32 누적 [8192]
m[c,d] = σ(v[c*H+d]) 또는 σ(b(v[c*H+d]))               # 아래 T별 분기 [4,2048]
x[d]   = b(Σ_c m[c,d] N[c,d] / 4)                     # [2048] read
a[c]   = 2 σ(b(Wi n)[c]/4)                            # [4] 실수에서 0<a<2, 유한 정밀도에서 양 끝으로 포화 가능
X'[c,d]= b(X[c,d] + a[c] y[d])                        # write
```

식 안의 행렬곱은 토큰 한 개를 열벡터로 썼다. mix는 채널마다 sigmoid를 따로 취한 뒤 **4로 나눠** 합한다. Wi에는 정규화한 n을 넣고, write의 기준은 원래 X다. 이전 블록의 a를 다음 HC가 소비해도 Wi의 소속은 이전 블록이다. 마지막 mixer는 Wi 없이 x만 낸다. 실제 fused 경로는 injection logit을 보관하다 combine에서 sigmoid를 취할 수 있다. `N/hyperconnection.py:93-159,193-235,260-333`, `N/ops/hc.py:228-241,321-334,567-576,692-713`, `N/model.py:565-581,785-808,825-833`.

**CT211에서의 반올림과 dispatch** — 기본 설정에서 LoRA와 batch invariant 옵션을 끈 sm_120a를 기준으로 한다. 여기서 T는 패딩 포함 실제 GEMM의 행 수다.

- Wd·Wi는 T=1…4면 128-thread FMA, 5…16이면 MMA (split-K=2, stages=5, tile_n=8), 17…48이면 (2,4,16)이다. 49 이상은 일반 merged linear와 SiLU다. 어느 경우든 down 결과는 **먼저 BF16**이다. Wi 없이 끝나는 mixer는 별도 Wd linear다. `N/hyperconnection.py:123-151,193-233`, `N/ops/cute_dsl/hc_down_silu.py:27-44,57-69,161-174`, `N/ops/cute_dsl/_hc_down_silu_fma.py:319-333`, `N/ops/cute_dsl/_hc_down_silu_mma.py:518-534`.
- Wu는 **T≤32**면 CuTe가 FP32 MMA 결과 v를 그대로 써서 `rcp_approx(1+exp(−v))`를 구한다. 스트림별 FP32 곱을 공유 메모리에 놓고 0,1,2,3 순으로 더해 1/4을 곱한 후 BF16으로 내린다. **T≥33**이면 일반 linear의 b(v)를 다시 FP32로 올려 sigmoid와 누적을 수행한다. `N/hyperconnection.py:161-167,235-271`, `N/ops/hc.py:166-176,443-453`, `N/ops/cute_dsl/hc_up_gate_mix_small_m.py:3-16,184-229`.
- Transformers eager 대조에서는 sigmoid 출력과 원소곱도 원래 dtype으로 materialize된다. 크기별 커널의 차이를 평가할 때 동일한 T와 같은 branch를 기준으로 한다. `H:1130-1140`, `C/hyperconnection.py:220-252`.

#### sm_120a 퓨전 설계

기존 프로파일에서 Qwen4 CuTe 계열 두 줄 8.08%+7.12%와 combine_norm 0.99%를 더하면 16.19%다. 횟수도 각각 3440=43×80, 3483=43×81로 층별 두 down+inject와 마지막 mixer까지 포함한 up 횟수에 부합한다. 이름이 잘린 앞 두 줄의 귀속은 추정이다. 16.31%인 별도 CUTLASS GEMM을 HC라고 단정하지 않는다. 이미 vLLM은 combine+norm과 up+gate+mix를 지원한다. 아래는 같은 반올림을 지키며 재현할 설계다. `S/logs/vllm_kv5b_v2_3piece_u955.log:302-315`, `Log:144-145`, `N/hyperconnection.py:106-190,193-333`, `hw-microbench.md:15-17,79-80`.

1. **직전 write + 다음 그룹 정규화** — (token,c)당 한 CTA로 Y와 X를 벡터 로드한다. 필요하면 `routed+σ(shared_gate)·shared`를 먼저 FP32로 결합한다. write를 BF16으로 저장한 값으로 제곱합을 구하고 warp→CTA 감소 후 다음 HC의 1+w를 곱한다. X'와 N만 기록한다. 층 1의 PLE 진입, 외부 상태 전달, 마지막 잔차가 필요한 지점에서는 pending write를 확정한다. `N/model.py:385-411,425-446,804-832`, `N/ops/hc.py:641-713`.
2. **down + inject** — BF16 `[Wd;Wi]`를 로드 시 260행으로 묶는다. vLLM처럼 16행 정렬이 필요하면 272행으로 패딩하고 뒤 12행을 버린다. 작은 T에서는 위의 FMA 또는 2분할 MMA로 K=8192를 누적한다. 고정 순서로 FP32 부분합을 합친 뒤 260행을 BF16으로 내린다. 앞 256행만 /4→SiLU, 나머지 4개는 logit이다. 큰 prefill에서는 GEMM+epilogue를 쓴다. 마지막 mixer는 256행만 계산한다. `N/model.py:162-175`, `N/hyperconnection.py:106-151,193-235`, `N/ops/hc.py:282-353`.
3. **up + sigmoid + gated mean** — 작은 T에서는 CTA당 16개 d, 네 warp에 스트림 하나씩, K=256을 32씩 처리한다. 위의 T별 반올림을 지키고 warp 간 FP32 곱 네 개를 공유 메모리에서 합쳐 BF16 x만 쓴다. 큰 T에서는 BF16 gate logit을 레지스터에서 다시 FP32로 올려 같은 epilogue를 수행한다. 분리된 BF16 gate를 전역 메모리에 쓰고 읽는 경로와 비교하면 토큰·HC당 `8192×2×2=32768 B` 줄일 수 있다. x는 필요 시 드래프트 탭으로도 보존한다. T=1,8,32와 prefill에서 unfused 출력·주입·최종 로짓을 따로 비교한 후 임계값을 정한다. `N/ops/cute_dsl/hc_up_gate_mix_small_m.py:3-16,184-229`, `N/ops/hc.py:402-440,498-508`, `N/hyperconnection.py:161-191`, `N/model.py:409-415`.
4. **TP=2, T=1에서 SUM + write + norm 퓨전 후보** — attention 출력 또는 routed와 shared를 합친 로컬 출력이 준비되면 rank당 512스레드 CTA 하나로 1-shot SUM을 한다. 각 스레드가 양쪽에서 BF16 4채널씩 읽고 `add.rn.bf16x2`로 합친 y를 네 스트림에 재사용한다. 준비·완료 epoch는 `st.release.sys.global.u32`와 `ld.acquire.sys.global.u32`로 교환한다. CTA 전체가 peer 읽기를 끝낸 뒤에 완료를 알리고, 양쪽 완료 전에는 슬롯을 재사용하지 않는다. y와 X′의 BF16 경계를 모두 유지하고 c별 warp→CTA 제곱합으로 N을 만든다. SUM 결과를 따로 썼다 읽는 방식 대비 경계당 rank별 `2048×2×2=8192 B`의 전역 메모리 접근을 줄인다. 층 0→1에서는 X′만 확정한 뒤 PLE로 넘긴다. T>1은 1~3단계를 사용한다. 아래 §5.1의 4.480 μs는 SUM만의 비교 기준이다. 퓨전의 지연 시간은 미측정이다. `hw-microbench.md:65-70,79-80`, `N/model.py:209-223,385-411,425-446`, `N/ops/hc.py:691-713`.

### 2.3 두 번째 층의 PLE

#### 해시와 테이블

`ngram_size=3`은 2-gram과 3-gram 두 묶음이다. 각 묶음에 8개 head가 있으며 128차원씩 이어 붙인다. 실제 로드 시 파일 6의 `layer_multipliers[3]`, `ngram_heads_vocab_sizes[16]`, `ngram_heads_offsets[16]`를 복사한다. 다음 생성식·검산값은 기본 초기화에서 유도했다. 헤더만으로 저장된 배열의 **값**을 확인할 수 없으므로 로드 시 저장값을 우선하고 차이를 기록한다. `I:6204,6333-6335`, `HCf:151`, `N/ngram_embedding.py:267-280,310-362,382-427,672-705`, `H:1143-1222`.

- PLE의 dense 번호는 0이다. 일반식의 seed는 `1234+10007*dense_id`다. SplitMix64의 더하기·곱하기는 mod 2⁶⁴, 시프트는 논리 우측이다. 초기 입력과 함수 안에서 gamma가 각각 더해진다. 크기는 9,999,999보다 큰 소수 16개를 순서대로 쓰고 앞 크기의 배타적 누적합을 offset으로 쓴다. 기본 유효 행 160,003,086개를 512의 배수로 올리면 §1.3의 행 수다.
- 현재 ID를 u₀, 직전 두 개를 u₁,u₂로 둔다. 요청 시작 전 및 이전 EOS 너머는 `248044`다. 현재 토큰 자체가 EOS면 그 행은 이전 문맥을 볼 수 있다. 이전 토큰이 EOS면 u₂도 EOS다. chunk 경계에서 요청별 직전 두 ID를 연결한다. packed batch의 바로 앞 물리 행을 참조하지 않는다. `A/config.json:11-13`, `N/model_state.py:35-54,71-97`, `C/ops/ple.py:50-108`, `H:1224-1288`.
- `h₂=(u₀·m₀) XOR (u₁·m₁)`, `h₃=h₂ XOR (u₂·m₂)`. head i의 행은 `offset[i]+rem_euclid(h_{2+i//8},sizes[i])`다. 곱은 64비트 wrap 후 signed로 해석하고 음수 나머지는 양수로 보정한다. 아래 Python은 기본 multiplier와 정상 어휘 범위의 검산용이다. `N/ngram_embedding.py:510-542,589-617`, `C/ops/ple.py:64-105`.

```python
gamma=0x9E3779B97F4A7C15
mask=(1<<64)-1
def splitmix(x):
    x=(x+gamma)&mask
    x=((x^(x>>30))*0xBF58476D1CE4E5B9)&mask
    x=((x^(x>>27))*0x94D049BB133111EB)&mask
    return x^(x>>31)
bound=((1<<63)-1)//248320//2
mul=[2*(splitmix(1234+gamma*(i+1))%bound)+1 for i in range(3)]
sizes=[]
offsets=[]
p=10_000_000
while len(sizes)<16:
    if all(p%d for d in range(2,math.isqrt(p)+1)):
        offsets.append(sum(sizes))
        sizes.append(p)
    p+=1
def row_ids(cur,prev=248044,old=248044):
    h2=cur*mul[0] ^ prev*mul[1]
    h3=h2 ^ (248044 if prev==248044 else old)*mul[2]
    return [o+(h2 if i<8 else h3)%n for i,(o,n) in enumerate(zip(offsets,sizes))]
print(mul,sizes,offsets,sum(sizes),row_ids(42),row_ids(42,11,7),sep="\n")
```

```text
mul = [23703573157769, 20109073645365, 8052911324071]
sizes = [10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,
         10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339]
row_ids(42,11,7) = [1854005,10761235,24342686,37035748,49734768,56701771,64246244,73929740,
                     84057808,91500473,103832451,111277930,124539749,133618587,146683523,151405069]
```

#### 투영, 게이트, dilation

각 행은 E4M3FN을 BF16으로 변환한 뒤 BF16으로 내린 공통 scale을 곱한다. 16행을 head 순서로 concat해 `E[t,2048]`를 만든다. key는 스트림별이고 value는 공유된다. 식의 c별 norm은 모두 별도 2048채널 그룹이다. `C/ngram_embedding.py:367-423`, `N/ple_layer.py:96-140,426-461`, `H:1307-1375`, `C/ops/ple.py:217-239,371-428`.

```text
K = reshape(L_key_proj(E), [T,4,H])       V = L_value_proj(E) [T,H]
k = G_norm_key(K[t,c])                    q = G_norm_query(X[t,c])
d = b(b(Σ_i b(k_i q_i)) / sqrt(2048))
g = b(σ(sign(d) · b(sqrt(max(abs(d), 1e-6)))))        # sign(0)=0
U[t,c] = b(g V[t])                                    # [2048]
Z[t,c] = G_norm_conv(U[t,c])
j = c*2048+i
p[t,j] = b(Σ_{r=0..3} conv1d.weight[j,0,r] Z[t-9+3r,j])
Xout[t,j] = b(X[t,j] + b(U[t,j] + b(silu(p[t,j]))))
```

마지막 두 식에서 X,U,Z는 뒤 두 축을 편 것이다. 과거가 없으면 Z=0이다. 채널별 과거 **9행**은 정규화된 Z다. 해시의 두 ID와 수명이 다르다. conv는 dilation=3, tap 순서 t−9, t−6, t−3, t다. 입력 패딩은 유효 토큰과 분리하고 마스킹 시 U,Z를 0으로 둔다. 검증 중 vLLM은 9+7행을 쓸 수 있다. 파일 매핑 수명과 해제는 §5에서 다룬다. `N/model.py:1017-1046`, `N/ple_layer.py:184-194,390-405`, `C/ops/ple.py:403-428,540-575,635-650`, `H:1370-1375`.

### 2.4 Gated DeltaNet 30층

#### 투영과 인과 conv

입력은 HC read의 x다. `[Q₀,K₀,V₀]=L_in_proj_qkv(x)`를 **[2048,2048,4096]** 순서로 분할한다. `z=L_in_proj_z(x)`는 4096, `b₀=L_in_proj_b(x), a₀=L_in_proj_a(x)`는 각 32다. vLLM은 `[Q₀,K₀,V₀,z]`와 `[b₀,a₀]`를 별도 GEMM으로 합친다. GQA interleave는 꺼져 있다. `A/config.json:69-75,97`, `H:537-582,600-637`, `N/model.py:305-313`, `G:869-897,1252-1292,1312-1320`, `Log:49-53`.

```text
P_t = concat(Q₀,K₀,V₀)_t
C[t,j] = b(silu(Σ_{r=0..3} conv1d.weight[j,0,r] · P[t-3+r,j]))
Q,K,V = split(C) → [T,16,128], [T,16,128], [T,32,128]
h = 0..31, u = h//2
q_t = Q[t,u] / sqrt(sum(Q[t,u]²)+1e-6) / sqrt(128)
k_t = K[t,u] / sqrt(sum(K[t,u]²)+1e-6)
v_t = V[t,h]
β_t = σ(b₀[t,h])
s_t = float(a₀[t,h])+float(dt_bias[h])
g_t = -exp(float(A_log[h])) · softplus(s_t)
α_t = exp(g_t)
```

과거 입력은 0으로 시작하며 캐시에는 SiLU 전의 원시 P 세 행을 둔다. z,a₀,b₀에는 conv가 없다. L2는 합을 쓴다. softplus는 s>20이면 s, 그 외에는 log1p(exp(s))다. 이 설정의 β 배율은 1이다. `H:214-257,312-315,350-376,611-648`, `G:875-883,960-989`, `F/fused_sigmoid_gating.py:124-156,192-202`, `M/layers/mamba/ops/causal_conv1d.py:352-356,465-510,938-943,1073-1112`.

#### decode

vLLM 연속 저장 순서는 `S[request,32,V=128,K=128]` FP32다. rank별 16개 value head가 있다. H의 표기 `[K,V]`와 전치 관계다. 처음은 0, 이후에는 그 요청·층·head에서 직전 확정 상태를 읽는다. `M/layers/mamba/mamba_utils.py:280-306`, `N/model.py:1048-1081`, `H:492-525`, `F/fused_recurrent.py:103-165`.

```text
P̄ = α_t S_{t-1}
δ = β_t (v_t - P̄ k_t)                 # [128 V]
S_t = P̄ + δ k_tᵀ                      # [V,K]
o_t = S_t q_t                           # 현재 write까지 읽음
u_t[h] = b(R_norm.weight(b(o_t)) ⊙ σ(z[t,h,:]))
out_t = L_out_proj(concat_h u_t[h])     # 4096 → 2048
```

감쇠 후 예측을 빼고 갱신한다. 출력 norm은 head별 128차원, weight는 모든 head에 공유된다. **conv의 SiLU와 출력 z의 sigmoid**를 구분한다. H의 eager는 정규화 결과를 입력 dtype으로 내리고 w를 곱한다. fused 구현은 norm·게이트를 FP32로 누적해 마지막에 내릴 수 있다. `H:182-198,571-574,714-721`, `G:975-995,1535-1539`, `F/layernorm_guard.py:146-177`, `F/fused_gdn_decode_post_conv_mtp.py:71-99,121-133`.

**운영 분기** — 기본형 로그의 spec decode는 CUDA다. `causal_conv1d_update` 뒤에 `fused_gdn_decode_post_conv_mtp`로 (a,b), S, gate z, norm weight, `scale=128⁻¹ᐟ²`, `eps=1e−6`, `activation=sigmoid`를 넘긴다. 동일 인터페이스의 Triton 구현은 §2.4의 recurrence에서 o를 BF16으로 내린 뒤 FP32로 제곱합을 구한다. 여기서 Triton은 수식 대조용이다. 설치된 CUDA op 내부의 명령별 반올림은 실기 대조 대상으로 남는다. `Log:49-50`, `G:278-288,1087-1091,3208-3284,3320-3362`, `V/_custom_ops.py:3059-3099`, `F/fused_gdn_decode_post_conv_mtp.py:50-99,121-133`.

#### prefill의 동치 삼각계

요청별 head별 길이 m≤64인 chunk를 예로 든다. Q,K,V는 위의 정규화·스케일 적용 후 각 행을 쌓은 행렬이다. B=diag(β), `c_i=Σ_{j≤i}g_j`, `d_i=exp(c_i)`, `D_ij=exp(c_i−c_j)` (j≤i), 그 밖은 0이다. S는 chunk 진입 시 [V,K]다. `H:319-329,350-376,381-419,429-449`.

```text
L = I + strict_lower((B K Kᵀ) ⊙ D)
U = solve_lower_unit(L, B V)
W = solve_lower_unit(L, diag(d) B K)
Δ = U - W Sᵀ
O = diag(d) Q Sᵀ + ((Q Kᵀ) ⊙ D) Δ
S_next = d_last S + Δᵀ diag(exp(c_last-c_i)) K
```

마지막 chunk의 가상 행은 Q,K,V,β,g=0으로 채우고 출력을 버린다. 상삼각은 exp 전에 마스킹한다. 절대 지수의 나눗셈 대신 차의 exp를 구한다. chunk 사이에는 S_next만 전달하고 conv history도 독립 갱신한다. 64는 H의 기준 분할이다. 운영 FlashInfer prefill용 준비 커널은 FP32에서 L2 정규화한 Q,K를 BF16에 한 번 저장하고 1/√128은 attention 쪽에 맡긴다. s≤20에서는 `max(s,0)+log(1+exp(−abs(s)))`로 softplus를 평가한다. g와 β를 FP32로 만들고 FlashInfer에는 이미 exp를 취한 α와 β를 전달한다. FLA recurrent 코드는 g에 exp를 적용한다. 검증에는 prefix별 상태를 남기는 순차식을 쓴다. `H:373-376,399-404,639-712`, `G:565-590,2500-2513`, `F/fused_gdn_prefill_post_conv.py:89-120,140-164,215-220,254-258`, `F/fused_recurrent.py:131-165`, `Log:49-50`.

### 2.5 Sparse-Indexed Full Attention 10층

#### 동일 RoPE를 쓰는 두 경로

타깃은 `θ=10,000,000`, rotary 폭 `256×0.25=64`, 32쌍의 NeoX 회전이다. main Q/K와 indexer Q/압축 K에 **같은 64채널**을 쓴다. head 폭 128인 indexer에서 0.25를 다시 곱하지 않는다. j=0…31에 대해 축은 `j%3`이 각각 0,1,2이면 시간·높이·너비다. 이 범위에서 11,11,10쌍이 된다. 텍스트에서는 세 좌표가 모두 절대 위치 t다. `A/config.json:17,100,106-117`, `H:119-151,724-765,799-813,1540-1557`, `N/qsa.py:825-852,893-906`, `N/ops/qsa_prepare.py:14-85,224-259`.

```text
φ_j = float(position[axis(j)]) · θ^(-2j/64)
Rot(x,p)[j]    = x[j] cosφ_j - x[j+32] sinφ_j
Rot(x,p)[j+32] = x[j+32] cosφ_j + x[j] sinφ_j
Rot(x,p)[64:]  = x[64:]
```

주파수·삼각함수는 FP32로 계산하고 cos/sin 테이블은 모델 dtype으로 내린다. fused prepare에서 main은 BF16 norm 결과와 표 값을 FP32로 올려 회전하고, 저장 직전 BF16을 거쳐 FP8로 내린다. indexer는 norm 결과를 cos와 같은 dtype으로 내린 뒤 회전해 목적 dtype으로 쓴다. `N/ops/qsa_prepare.py:58-106,219-232,253-260,303-321,465-477`. 논리 위치는 causal 가시성과 4개 그룹을 정하며 RoPE 좌표는 위상만 정한다. 물리 페이지 번호를 둘 중 어느 쪽에도 대입하지 않는다. `H:129-151`, `C/qsa_indexer.py:59-105,172-202`, `N/ops/qsa_prepare.py:398-420`.

#### 인덱서와 정확한 Top-K

입력 x 하나에서 별도 `L_index_qk_proj(x)` 640개를 `[4×128 Qᵢ, 1×128 Kraw]`로 분리한다. 두 rank에 동일한 projection을 둔다. `castI`는 운영 시 scale=1 E4M3FN, BF16 대조 시 BF16이다. raw K는 두 경우 모두 BF16이다. `A/config.json:21-25`, `I:12516-12518`, `H:769-817`, `N/qsa_indexer.py:148-213,280-305,340-395`, `N/qsa.py:96-135,932-948`.

```text
IQ[t,h] = castI(Rot(G_q_layernorm(Qᵢ[t,h]), p[t]))      h=0..3
n = t+1                      # 같은 요청에서 자기 자신까지 가시적인 길이
m = n//4                     # 완성 그룹 수
for g = 0..m-1:
    if not cached(g):        # K만 재사용, 점수는 매 query에서 갱신
        pooled = b(sum_fp32(Kraw[4g:4g+4]) / 4)
        IK[g] = castI(Rot(G_k_layernorm(pooled), p[4g]))
    score[t,g] = Σ_{h=0..3} max(0, dot_fp32(IQ[t,h], IK[g]))
B_t = TopK_groups(score[t,0:m], min(512,m))
J_t = concat([4g,4g+1,4g+2,4g+3] for g in B_t) ++ [4m,...,n-1]
```

1. 반드시 **raw K의 평균 → norm → 그룹 첫 토큰 RoPE** 순서로 한다. 이전 chunk가 그룹 한가운데 끝나면 미완성 raw K와 첫 좌표를 불러온다. 마스크에 구멍이 있는 일반형은 `[0,n)` 대신 요청 내 가시 토큰을 시간순으로 열거해 네 개씩 묶는다. `H:829-861`, `N/ops/qsa_prepare.py:398-420,454-477`.
2. H는 head별 내적에 ReLU를 적용하고 합한 뒤 √128로 나눈다. NVIDIA Triton은 순위에 공통인 양의 배수를 생략한다. softmax, 학습된 head 가중치, V, 별도 최근 window 가산은 없다. 같은 선택 집합을 모든 main head가 쓴다. 각 query가 보는 완성 그룹 수만 유효하다. 비교 시 vLLM의 FP32 score를 기준으로 한다. `H:863-875`, `N/ops/qsa_indexer.py:101-114,217-231,572-610,643-690`.
3. 블록 ID 출력은 `int32[T,512]`, 유효 항목 우선, 나머지 −1이다. 토큰 개수는 `4·min(m,512)+n%4`다. n=2048,2049,2050,2051이면 전부 보이고 n=2052이면 513그룹 중 512개만 본다. **방금 완성된 그룹도 탈락할 수 있다.** 미완성 꼬리는 항상 포함한다. n=0인 padding은 0개다. `N/model.py:263-265`, `N/ops/qsa_indexer.py:236-285`.
4. 설계상 GPU 두 장의 tie-break는 동일 점수에서 작은 논리 그룹 ID 우선으로 고정한다. 타깃 Top-K 라이브러리는 동점 순서를 이 Python 인터페이스에서 보장하지 않는다. 경계 동점 시에는 선택 집합도 함께 대조한다. 장문 prefill은 query를 나눠 `4·rows·columns` B의 FP32 logits 작업공간을 제한하고, 열 타일을 나누면 각 타일의 후보 512개를 재병합한다. `N/ops/qsa_indexer.py:572-610,651-688,693-778`, `S/serve_vllm_opt.sh:14-16`.
5. CT211의 auto는 persistent Top-K다. GVR2는 SM100 family이고 cooperative는 SM120을 제외한다. prefill의 열 수는 `min(물리 최대 열,max(64,round_up(ceil(max_seq_len/4),64)))`, 한 번의 행 수는 `max(1,floor(64·2²⁰/(4·열 수)))`다. 예컨대 524288에서 131072열과 128행이다. decode는 전체 열과 실제 query 행 수를 곱해 잡는다. 별도 Top-K workspace 1 MiB와 int32 결과 버퍼도 둔다. `N/ops/qsa_indexer.py:16,462-486,582-610,651-654,728-744`, `N/qsa.py:1015-1033`.

#### 본 attention

```text
[Qraw[h],Gate[h]] = reshape(L_q_proj(x),[16,2,256])[h]
Kraw_main,V = reshape(L_k_proj(x),[2,256]), reshape(L_v_proj(x),[2,256])
Q[t,h] = Rot(G_q_norm(Qraw[h]),p[t])
K[t,u] = Rot(G_k_norm(Kraw_main[u]),p[t])
u = h//8
s_j = dot(Q[t,h], K[j,u]) / 16             j ∈ J_t
a_j = exp(s_j-max(s)) / Σ_{k∈J_t} exp(s_k-max(s))
y_h = b(b(Σ_j a_j V[j,u]) ⊙ σ(Gate[h]))
out = L_o_proj(concat_h y_h)               # 4096 → 2048
```

Q 투영의 행 배치는 **head마다 Q 256개 다음 gate 256개**다. V와 gate는 norm·RoPE를 건너뛴다. 마스크는 causal과 J의 교집합이다. TP rank마다 Q/gate 4096, K 256, V 256, replicated index 640을 합쳐 5248행 GEMM으로 만들 수 있다. `H:889-925,929-952,963-1010`, `N/qsa.py:96-135,781-832,932-952,1123-1158`.

운영 FP8 경로는 회전된 Q도 단위 scale로 FP8에 내린다. KV는 `E4M3(b(K)/sK), E4M3(b(V)/sV)`를 저장하고 점수에 sK, 출력에 sV를 복원한다. 이 파일에는 main K/V 전용 scale 키가 없으므로 기본 sK=sV=1이다. 압축 indexer 키, main KV와 §3의 weight scale은 별개다. §1.2, `M/layers/attention/attention.py:160-181`, `N/qsa.py:680-719,854-870,902-907,963-965`, `N/ops/qsa_prepare.py:89-106,195-260,303-328`.

**sm_120a의 실제 연산 순서** — `N/ops/qsa.py`의 일반 Triton split-K가 적용된다. `N/ops/qsa_fp8.py`의 별도 decode 커널과 FlashInfer prefill은 SM100 family 조건이 있다. CT211에서 Q와 K는 **E4M3 그대로** MMA에 들어가며 V와 PV에 들어가는 지수 가중치만 FP16으로 변환한다. QK 결과, online softmax의 최댓값·합·분자, 분할 결과는 FP32다. `Log:79`, `N/qsa.py:590-622,680-719`, `N/ops/qsa_flashinfer.py:20-39`, `N/ops/qsa_fp8.py:28-30,375-379`, `N/ops/qsa.py:22-25,163-191,220-310,775-781,817-851,871-902`.

```text
각 split에 대해 M=−1e20, Z=0, A=0, 타일 번호=split_id, split_id+num_splits, …
s = dot_fp8(Q,K) · (sK/16) · log₂(e)       # 무효 열 −1e20
m = max(M,max(s)), ρ = exp2(M−m)
w = where(valid,exp2(s−m),0)
A = ρ A + dot(fp16(w),fp16(V))
Z = ρ Z + sum(w), M = m
Y_split = A · (sV/max(Z,1e−20)) if Z>0 else 0
L_split = M + log₂(max(Z,1e−20)) if Z>0 else −∞
r_split = exp2(L_split−max_over_splits(L_split)) if L_split > −∞ else 0
Y = sum(r_split Y_split)/sum(r_split)      # 모두 비면 Y=0
y_h = b(b(Y) ⊙ σ(float(Gate[h])))
```

split=1이면 Y_split을 바로 쓴다. 여러 split일 때만 L과 Y를 저장한다. `base_programs=실제 행 수×로컬 KV head 수`의 상한 24,32,64,128,256,512,2048 순으로 FP8의 `(BLOCK_N,target_splits,warps)`는 (64,64,8), (128,8,4), (64,8,4), (32,4,4), (128,4,4), (64,4,4), (32,2,1)이다. 초과 시 prefill은 (32,2,1), 그 외는 (64,1,2)다. `num_splits=min(target_splits,ceil(2051/BLOCK_N))`이므로 단일 8행 검증에서는 33이다. `N/ops/qsa.py:164-175,291-310,334-372,563-586,659-676,707-710,871-902`.

### 2.6 256개 routed expert와 shared expert

`x∈R²⁰⁴⁸`는 MLP HC read다. `norm_topk_prob` 기본값은 true다. 라우터 `mlp.gate`와 전문가 내부의 `gate_proj`, shared 출력 스칼라 `shared_expert_gate`를 각각 로드한다. `A/config.json:78,93-98,118-119`, `HCf:158`, `H:1013-1026,1042-1109`, `M/models/qwen3_next.py:200-263`, `N/model.py:202-223`.

```text
r = L_gate(x) [256]                       p = softmax_fp32(r)
E = TopK(p,8)                             π_e = p_e / Σ_{k∈E} p_k
F_e(x) = D_e(silu(G_e(x)) ⊙ U_e(x))       # 2048 → 512 → 2048
R = Σ_{e∈E} π_e F_e(x)
S = D_s(silu(G_s(x)) ⊙ U_s(x))            # 독립 shared 1개
out = R + σ(L_shared_expert_gate(x)) S
```

라우팅 계수는 down 결과에 한 번 곱한다. H는 선택 확률을 logits dtype으로 내린다. fused 경로는 Top-K weight를 직접 넘긴다. 스칼라 sigmoid는 shared의 모든 채널에 방송한다. router auxiliary loss는 추론 출력에 더하지 않는다. TP=2에서 shared와 routed의 부분합을 합쳐 한 번 reduce한다. 복제한 shared를 쓸 경우에는 routed reduce가 끝난 뒤 한 번만 더한다. `H:1060-1109`, `N/model.py:202-223,236-243`, `M/layers/fused_moe/experts/flashinfer_cutlass_moe.py:398-422`.

## 3. 체크포인트와 운영 정밀도

### 3.1 양자화가 실제 적용되는 경계

두 런처는 같은 target 규칙을 사용한다. `Main:11-28`, `Batch:9-20`, `S/serve_vllm_opt.sh:20-66`, `Log:49-55,75-86,108-118`이 근거다. `A/config.json:146-230,498-640`의 ModelOpt mixed precision은 저장 형식이다. `*` 패턴 적용 대상은 모듈 구현과 로드 후의 병합 여부로 확인한다.

|모듈|파일 → 실행|근거|
|---|---|---|
|GDN qkv+z, b+a, out|BF16 → FP8 per-channel 90개|`Log:53,82`|
|QSA qkv+gate, o, index_qk|BF16 → FP8 30개 논리 projection, 병합 후 20개|`Log:53,82`, `N/qsa.py:932-948`|
|shared gate+up, down|BF16 → FP8 80개|`Log:53,82`|
|lm_head|BF16 → FP8 정적 채널 weight 1개, activation은 동적|`Main:25`, `Log:53,82`, `V/config/quantization.py:49,287-292`|
|embed, HC 전체, PLE kv, GDN conv, shared_expert_gate|BF16 유지. HC down+inject 합침|`Log:81`, `N/hyperconnection.py:109-159`|
|router, norm, conv, dt_bias, A_log|router BF16 저지연 GEMM, norm·conv·dt_bias BF16, A_log는 FP32로 확장|`I:11-23,3096-3104`, `Log:83,154`, `G:875-881,960-989`, `N/low_latency_gemm.py:982-1009`|
|routed, PLE 테이블|NVFP4 W4A4 FlashInferExperts 40개, PLE E4M3FN + 전역 scale|`Log:51-52,84-85`|
|DFlash2|5×(qkv,o,gate_up,down,두 kernel_projection) + fc + 공유 head가 FP8. hidden_projection, 두 codebook, base_kernel, norm, 공유 embedding은 BF16|`Log:108-116`, `B:171-204,468-514`, `D/model.safetensors:1`|
|캐시|main KV와 index Q·압축 K는 FP8, raw K는 BF16, draft KV는 BF16, GDN S는 FP32|`Main:18-26`, `N/qsa_indexer.py:164-203`, `Log:79-80,114`, `A/config.json:75`|

`lm_head`에는 `weight=fp8_per_channel_static`만 명시한다. `Log:8`의 `activation=None` 표시는 생략된 필드에도 나온다. 로더가 `fields_set`을 확인하므로 이 런처는 기본 동적 토큰별 activation 양자화를 쓴다. 명시적인 JSON null일 때만 W8A16 분기로 간다. `Main:25`, `Batch:18`, `V/config/quantization.py:113-136`, `O/online/base.py:407-415`, `O/online/fp8.py:425-455,482-514`.

본체에서 **201개**가 선택되고 index 병합으로 CUTLASS FP8 linear는 **191개**다. 드래프트 32개에는 이미 공유된 head 1개가 포함된다. `Batch`는 spec off, 기본 KV/인덱서 FP8, prefix cache on이다. `KV=auto ATTN_CFG=''`는 별도 BF16 대조 모드다. DFlash2가 FP8이라는 표기는 모든 파라미터와 캐시에 일괄 적용되지 않는다. `Main:2-8,15-27`, `Batch:2-19`, `Log:53,81-85,108-116`.

### 3.2 온라인 FP8 linear

`scale(z)=max(amax(abs(z))/448, 1/(448·512))`를 FP32로 계산한다. `Q8(z,s)=E4M3FN(clamp(float(z)/s,−448,448))`다. weight는 출력행별 sW, activation은 토큰별 sX를 둔다. `Y[t,o]=b(sX[t]·sW[o]·Σ_k float(Q8(X[t,k],sX[t]))·float(Q8(W[o,k],sW[o])))`다. TP가 입력 K를 쪼갠 RowParallel의 **weight** amax는 rank MAX를 먼저 한다. 활성화는 해당 GEMM의 rank-local 입력에서 구한다. 입력 0행도 scale 하한을 지킨다. weight 양자화는 실제 나눗셈으로 하고 GEMM에는 전치 view를 넘긴다. `O/online/fp8.py:90-130,422-455,482-501,530-565`, `O/utils/quant_utils.py:44-63`, `O/input_quant_fp8.py:22-25,125-132,201-226`. activation의 native 구현은 FP32 reciprocal을 먼저 계산해 곱한다. weight 경로의 나눗셈과 연산 순서를 구별한다.

### 3.3 NVFP4의 물리 주소와 두 단계 스케일

전문가마다 gate·up은 `[512,2048]`, down은 `[2048,512]`가 논리 shape다. 각 행에서 입력축 16개마다 E4M3FN scale 한 개, projection마다 FP32 weight_scale_2와 input_scale 스칼라 한 개씩이다. `I:24-35`, `A/config.json:146-162,220-234`, `O/modelopt.py:1020-1098`, `O/utils/nvfp4_emulation_utils.py:25-52,306-361,368-382,405-437`.

```text
n = (weight[o,k//2] >> (4*(k%2))) & 15
f(n) = (-1)^(n>>3) · [0,.5,1,1.5,2,3,4,6][n&7]
W[o,k] = f(n) · float(weight_scale[o,k//16]) · weight_scale_2
```

**운영 FlashInfer CUTLASS의 변환**은 다음 순서를 따른다. `Log:85`, `O/modelopt.py:924-943,1125-1164`, `M/layers/fused_moe/oracle/nvfp4.py:71-88,598-624`, `O/utils/flashinfer_fp4_moe.py:473-506,546-565`, `O/utils/quant_utils.py:81-100`, `M/layers/fused_moe/experts/flashinfer_cutlass_moe.py:100-106,335-352,398-422`.

1. 각 층에서 `a13=max_{e,gate/up}(input_scale)`와 `a2=max_{e,down}(input_scale)`를 독립적으로 구한다. gate/up의 weight_scale_2가 같은지 검사한다. vLLM은 다르면 경고 후 gate 쪽 값을 채택한다. 로드 시 이 검사와 finite·양수 검사를 남긴다. 헤더만으로 동일성을 전제하지 않는다.
2. activation 행을 연속 16개로 나눠 각 묶음에서 `G=1/a`, `s=float(E4M3FN(clamp(G·(max|x|·(1/6)),0,448)))`, `q=E2M1(clamp(x·(G/s),−6,6))`로 양자화한다. s=0이면 q=0이다. 최근접 짝수로 반올림하며 경계 0.25,0.75,1.25,1.75,2.5,3.5,5의 양수 결과는 0,1,1,2,2,4,4다. 복원값은 `q·s·a`다. 첫 GEMM은 x와 a13, 두 번째는 SiLU(gate)⊙up과 a2다. `O/utils/nvfp4_emulation_utils.py:368-382,405-437`.
3. 블록별 dot에 activation 및 weight 블록 scale을 곱해 누적한다. GEMM별 최종 alpha는 `weight_scale_2[e]·a`다. 미리 복원한 W,X로 곱하는 기준 구현에는 이 alpha를 다시 곱하지 않는다. FlashInfer 전달용 물리 순서는 **up, gate**로 두 행 묶음과 그 scale을 함께 바꾼다. 수학식은 gate에 SiLU다.
4. scale 전용 swizzle은 `[E,M,K/16]`에서 뒤 두 축을 각각 128,4 배수로 zero-pad한 뒤 `reshape(E,Mp/128,4,32,Ksp/4,4).permute(0,1,4,3,2,5).contiguous()`다. TP=2에서 up+gate의 로컬 scale shape는 `[256,512,128]`, down은 `[256,2048,16]`라 추가 padding이 없다. `O/utils/nvfp4_utils.py:20-57`, `O/utils/flashinfer_fp4_moe.py:481-493,546-565`.

## 4. DFlash2 block_input과 검증

### 4.1 로더와 Inkling 대비

`D/config.json:2-88`, `D/README.md:17-35`, `M/models/registry.py:700-704`, `B:515-572`, `J/dflash2/config.py:6-11` 및 `Log:86,108-116`에 따라 이 파일은 `DFlash2Qwen3ForCausalLM`과 `DFlash2Speculator` 조합이다. 아래에서 QD는 `M/models/qwen3_dflash.py`, ID는 `/hdd/model/Inkling-2-Mini-DFlash2/config.json`이다. Inkling 값은 `ID:8-57`과 `inkling2-math-spec.md:42,731-745,753-759,804-818,840-848`로 대조했다.

|항목|Qwen4용 DFlash2|Inkling용 DFlash2|
|---|---|---|
|층·마스크|5층, causal SWA 2048, 블록 내부 하삼각|5층, non-causal SWA 2048, 블록 내부 양방향|
|폭·MLP·Q/KV·head_dim|2048 / 6144 / 16·2 / 128|2304 / 6912 / 32·8 / 128|
|NeoX RoPE θ|10⁷, 128 전체|10⁴, 128 전체|
|파일의 target_layer_ids|19,23,27,31,35|5,23,41,48|
|fc 입력|다음 층 attention HC의 read 5개, 10240|방문 직전 partial 3개와 final norm 1개, 9216|
|query ID·입력|anchor + 248077×7, 타깃 embedding|anchor + 200056×7, target embed_norm 적용|
|vocab / 유효 후보 ID 수|248320 / 248320|201024 / 200058|
|selector|rank 256, K=16, cap 없음|rank 256, K=16, 교정 후 30·tanh(score/30)|
|기본 제안|이 런처는 greedy, standard 검증|Inkling 명세 런처는 probabilistic, standard 검증|
|타깃 rollback|QSA KV·압축/미완성 index, GDN S·conv, PLE ID·conv|48방문 KV·4종 conv, AttnRes 임시값 폐기|

**캡처 번호** — 이 모델은 `aux_hidden_state="block_input"`이다. `J/eagle/eagle3_utils.py:18-33,49-60`에서 각 ID에 1을 더하고 `N/model.py:403-418,587-593,734-764`에서 0 기반 layer_idx와 그대로 비교한다. 따라서 `capture_set=(20,24,28,32,36)`이다. `Log:86`도 같은 값이다. 예컨대 19의 MLP write까지 반영한 **20의 attention HC mix 결과**를 잡는다. 19번의 self_attn 입력, 네 스트림 단순 평균, 최종 mixer 출력과 혼동하지 않는다. `D/config.json:53-64,87`, `N/model.py:679-682,785-801`.

### 4.2 확정 context와 임시 query

드래프트의 일반 RMSNorm은 `RN_w(x)=b(b(float(x)·rsqrt(mean(float(x)²)+10⁻⁶))⊙w)`다. `AddRN(y,r,w)`는 FP32 합 s=y+r에서 `(RN_w(s), b(s))`를 반환하는 native 기준이다. 최종 CUDA 경로에서의 반올림은 별도 대조한다. `V/ir/ops/layernorm.py:12-21,44-62`, `QD:300-329,387-397,532-538`, `D/config.json:10-17`.

1. **확정 입력 피처** — 시간 t에서 `A_t=concat(x²⁰,x²⁴,x²⁸,x³²,x³⁶)`를 BF16 10240개로 만들고 `C_t=RN_hidden_norm(L8_fc(A_t))`로 2048개를 얻는다. L8은 §3.2다. 모든 draft 층 j에 같은 C_t를 넣어 `[_,K⁰,V⁰]=L8_qkv,j(C_t)`를 얻는다. `Kctx_j=RotD(RN_k_norm,j(K⁰),t)`, `Vctx_j=V⁰`만 유효 slot에 BF16으로 쓴다. shape는 rank별 `[T,5,2,1,128]`다. 이 경로에서 draft block conv나 다섯 decoder를 순차 통과시키지 않는다. `J/dflash/speculator.py:448-492`, `QD:120-136,520-543,554-581,685-725,746-830,983-1004`.
2. **새 query** — 이미 계산한 타깃 길이를 b₀, 아직 미계산인 다음 토큰을 a라고 한다. 요청당 연속 8행의 ID는 `[a,248077,248077,248077,248077,248077,248077,248077]`, 위치는 `b₀…b₀+7`이다. 중간 prefill에서 a는 다음 prompt ID다. `sample_from_anchor=false`이므로 **1…7행만 그 위치 자체**의 후보를 낸다. `seq_len=min(b₀+8,max_len)`, 한계 밖 행은 위치를 clamp해도 쓰기와 발행은 금지한다. `Main:15-20`, `D/config.json:50-66`, `J/dflash/config.py:72-111`, `J/dflash/speculator.py:861-985`.
3. **embedding과 RoPE** — q=0…7일 때 `X[q]=target.embed_tokens[id[q]]`다. 별도 mask embedding 키가 없고 배율 기본값은 1이다. `RotD`는 절대 위치 p에 대해 i=0…63, `φ=p·10⁷^(−2i/128)`로 (i,i+64)쌍을 §2.5와 같은 부호로 회전한다. MRoPE 분할을 쓰지 않는다. `B:530-546`, `QD:256-261,361-384,487-505,545-552`, `D/config.json:28-44,52-65`, `D/model.safetensors:1`, `Log:108-109`.

### 4.3 5층의 query 계산

각 층의 attention_conv, mlp_conv는 각각 `base_kernel[2,2,2048]`와 `kernel_projection.weight[512,2048]`를 갖는다. group index는 `g=c//16`이다. 아래 i는 packed row이며 slot은 i%8이다. **동일한 prepare 입력**으로 두 side의 계수를 한 번 만든다. tap=0은 현재, 1은 이전 행이다. 다른 요청이나 이전 블록에서 가져오는 tap은 없다. `B:47-79,145-168,171-227,253-293`, `D/config.json:65-69`.

```text
Δ(Z) = reshape(L8_kernel_projection(Z),[rows,2,2,128])
conv_s(Y,Δ)[i,c] =
  b(Σ_{r=0..min(1,i%8)} (float(base[s,r,c])+float(Δ[i,s,r,c//16])) · Y[i-r,c])

h = X
res = None
for j in 0..4:
    if j == 0: z,res = RN_input_j(h), h
    else:      z,res = AddRN(h,res,input_layernorm_j.weight)
    Δ = Δ_attention_conv_j(z)
    u = conv_0(z,Δ)
    y = GQA_j(u, context_KV_j)
    h = conv_1(y,Δ)
    z,res = AddRN(h,res,post_attention_layernorm_j.weight)
    Δ = Δ_mlp_conv_j(z)
    u = conv_0(z,Δ)
    y = L8_down_j(silu(L8_gate_j(u)) ⊙ L8_up_j(u))
    h = conv_1(y,Δ)
Ydraft,_ = AddRN(h,res,norm.weight)
```

`GQA_j`는 `L8_qkv(u)`를 Q 16×128, K·V 각각 2×128로 분리한다. head별 Q,K에 일반 RN을 하고 RotD를 적용한다. 위치 p=b₀+i%8에서 같은 요청의 **max(0,p−2047) ≤ k ≤ p**만 허용한다. k<b₀은 context, 나머지는 이 층의 임시 query K,V다. `softmax_k(dot(Q_h,K_{k,h//8})/√128)`로 V를 합하고 16개 head를 이어 `L8_o`를 적용한다. output gate·sink·V 보정 계수는 없다. 명시된 `is_causal=true`가 기본 판정보다 우선한다. `QD:88-106,163-189,223-281,300-329,361-397,832-851`, `D/config.json:14-29,42-50,70-74`, `J/dflash/speculator.py:362-383,679-699`, `V/v1/attention/backends/flash_attn.py:1222-1227,1557-1567`.

### 4.4 selector와 채택

s=0…6, `H_s=Ydraft[8·req+1+s]`다. 코드북 P,S는 각각 predecessor, successor다. `B:317-352,440-512,555-572`, `J/dflash2/speculator.py:35-79,130-169,208-242,251-279`, `M/layers/logits_processor.py:49-53,270-332`.

```text
id[s,:], u[s,:] = top16_tokens(target.lm_head(H_s))  # unary raw logits
z_s = L_hidden_projection(H_s) [256]                 # BF16
pred(s,i) = a if s==0 else id[s-1,i]
edge[s,i,j] = dot_fp32(b(P[pred(s,i)] ⊙ z_s), S[id[s,j]])
score[s,i,j] = float(u[s,j]) + edge[s,i,j]          # [7,16,16]
prev = 0
for s = 0..6:
    l = score[s,prev,:]
    j = argmax(l)                                    # 운영 기본
    d_s = id[s,j]
    prev = j                                         # 후보 열 번호
```

unary는 어휘 경계 248320 밖만 마스킹한 뒤 rank별 top-16을 global ID로 바꿔 모으고 32개에서 다시 16개를 택한다. 두 단계 모두 점수 내림차순이다. FlashInfer는 `sorted=True, deterministic=True`이고 fallback은 torch.topk다. selector는 1/√256이나 tanh cap을 추가하지 않는다. 첫 pred는 코드북 범위로 clamp한다. `LOCAL_ARGMAX=1`이어도 selector 입력을 후보 한 개로 줄이지 않는다. `D/config.json:2-5,68-74`, `Log:108-116`, `B:323-352,449-464,557-572`, `M/layers/logits_processor.py:38-53,297-332`.

- `S/serve_vllm_opt.sh:58-65`는 샘플 방식을 덮어쓰지 않는다. `V/config/speculative.py:606-613,692-709`의 기본은 **standard rejection + greedy draft**라서 q_s는 d_s에 질량 1이다. `D/README.md:49-52`의 벤치마크는 별도 SGLang block verification이다.
- probabilistic으로 설정하면 실제 방문한 l을 저장하고 16개 후보에만 `q_s=softmax(l/Td)`, 그 외는 0이다. Td는 기본 타깃 온도다. Td=0이면 argmax다. 양수일 때 FP32 Gumbel argmax는 `l/Td − log(−log1p(−U))`의 최댓값을 택한다. U는 `murmur3_uniform32(seed XOR (int64(s)<<32),예측위치−1+2³⁰,후보의 전역 token ID)`다. 설치된 정수 혼합·FP32 근사는 `V/v1/worker/gpu/sample/gumbel.py:19,74-132,151-212`를 따른다. 캐시에는 온도 적용 전 FP32 logits을 남기며 이전 후보 slot은 −∞로 지운다. `J/dflash2/speculator.py:42-114,146-194,208-212`.
- 타깃이 `[a,d₀,…,d₆]`를 한 번 causal 검증한다. 행 s에서 d_s를 검사하고 행 7에서 보너스를 얻는다. p_s는 그 행까지의 prefix에 대해 타깃 logits processor, thinking budget, temperature, min-p, top-k/p를 적용한 분포다. T=0이면 타깃 argmax와 같은 동안 채택하고 첫 불일치에서 타깃 argmax를 낸다. T>0이면 독립 U∼Uniform(0,1)에 대해 `log p_s(d_s)>log U+log q_s(d_s)`일 때만 채택한다. 첫 기각 시 `max(p_s−q_s,0)`를 정규화해 한 개를 뽑는다. one-hot이면 해당 ID만 제외하고 p를 다시 정규화한다. 끝까지 채택하면 p₇에서 한 개를 뽑는다. `V/v1/worker/gpu/sample/sampler.py:231-275`, `J/rejection_sampler.py:268-316`, `J/rejection_sampler_utils.py:605-651,710-779,946-1025`.

### 4.5 rollback은 계산한 입력 경계를 따른다

b₀부터 anchor+제안 n개를 검증하고 k개를 연속 채택했다면 `num_rejected=n−k`, `num_accepted_tokens=1+k`, **`c=b₀+1+k`**다. 발행은 채택 k개와 correction 또는 bonus 한 개다. c의 새 anchor는 다음 forward에서 계산한다. 두 rank 모두 같은 c를 원자적으로 게시한다. 종료 ID나 길이 한계가 먼저 오면 거기서 발행을 자르고 이후 상태를 재사용하지 않는다. 샘플 없는 prefill은 입력 길이만큼 계산 길이를 늘린다. `V/v1/worker/gpu/input_batch.py:545-583,619-654`, `J/dflash/speculator.py:861-878,897-925`.

|상태|검증 중 staging과 c 확정 후의 처리|근거|
|---|---|---|
|타깃 QSA KV|길이 c 미만만 공개한다. 기존 공유 page는 copy-on-write, 거절 suffix와 그 prefix 색인은 폐기한다.|`N/qsa.py:467-493,998-1050`, `J/dflash/speculator.py:897-922`|
|QSA 인덱서|압축 행은 `[0,c//4)`만 유효하다. raw K·좌표는 `[4·floor(c/4),c)`를 되살린다. 거절된 행으로 완성했던 그룹은 다음에 다시 압축한다. 링 폭은 `pow2ceil(4+n)`, n=7이면 16이다.|`C/qsa_indexer.py:908-977`, `N/ops/qsa_prepare.py:398-479`|
|GDN S|층마다 각 검증 입력 **직후**의 FP32 S를 8개 slot에 둔다. 다음 시작은 slot k, 즉 num_accepted_tokens−1이다. 기각분을 역행렬로 빼지 않는다.|`G:2270-2325,2549-2555,3208-3234`, `F/fused_recurrent.py:103-121,152-165`, `V/v1/attention/backends/gdn_attn.py:928-942`|
|GDN conv|원시 P의 `[c−3,c)`를 취한다. 첫 anchor가 항상 계산되므로 직전 2행과 검증 8행, 총 10행이면 모든 k를 복구한다.|`M/layers/mamba/mamba_utils.py:280-303`, `M/layers/mamba/ops/causal_conv1d.py:858-872`, `G:2312-2325`|
|PLE|정규화된 Z의 `[c−9,c)`를 취한다. 과거 8+검증 8행에 시작 offset k를 적용한다. ID는 확정 입력의 마지막 2개를 다시 읽고 부족분은 248044다.|`C/ops/ple.py:490-534,551-581`, `N/model_state.py:75-97`|
|드래프트|유효 target 피처로 `[b₀,c)`의 context KV를 다시 투영해 query KV와 교체한다. 거절 slot은 PAD로 초기화한다. SWA 퇴거는 c 확정 뒤에 한다. draft conv, selector prev, HC residual은 블록을 넘어 유지하지 않는다.|`J/dflash/speculator.py:448-492,867-925`, `B:47-79`, `J/dflash2/speculator.py:38-79`|

설계 예로 b₀=101, n=7, k=1이면 c=103이다. 101,102만 새로 확정된다. 압축 K는 25개, 열린 그룹은 100…102, 검증하다 만든 100…103의 압축 키는 폐기한다. GDN 상태는 slot 1, P history는 100…102, PLE Z는 94…102, ID는 101,102다. 103의 교정 토큰은 다음 anchor다. 취소로 anchor조차 커밋하지 않을 수 있다면 검증 진입 스냅샷을 따로 두거나 요청 상태 전체를 버린다. prefix hit도 KV와 동일 경계의 S·양쪽 conv·raw 그룹·ID·draft 문맥이 모두 일치할 때만 허용한다. 위 표의 불변식에서 따른다.

## 5. TP=2 배치와 메모리 계약

### 5.1 rank별 배치

rank r=0,1에 대해 반분 축 [0,N)은 `[rN/2,(r+1)N/2)`로 자른다. 병합 projection은 **각 논리 조각을 먼저 분할**한다. column은 출력행 분할, row는 입력열 분할 후 SUM이다. 일반 TP이며 HC sequence parallel과 expert parallel은 끈다. `C/hyperconnection.py:41-46`, `S/serve_vllm_opt.sh:20-49`, `V/config/speculative.py:480-487,1717-1736`, `Log:32-40`.

|부분|rank 1개가 갖는 축·연산|근거|
|---|---|---|
|embedding·head|각 124160행. embedding은 비소유 ID를 0으로 두고 SUM, head는 local logits와 ID offset. target과 draft 공유|`M/layers/vocab_parallel_embedding.py:311-315,415-435,548-573,601-620`, `Log:108-109`|
|HC, PLE|4×2048 residual과 모든 HC 복제. PLE projection·conv·norm·해시 버퍼 복제. 128파트는 host에서 한 벌만 매핑|`N/hyperconnection.py:109-159`, `N/ple_layer.py:115-140`, `N/model.py:1039-1046`, §1.3|
|GDN|Q,K 8씩, V,z 16씩. qkvz=[1024,1024,2048,2048], ba=[16,16], conv 4096채널, A와 dt 16개, 출력 norm 128개 복제. out=[2048,2048] row|`G:888-938,960-995,1252-1320`|
|QSA|main Q 8, KV 1, gate 8, o=[2048,2048] row, index Q 4·K 1 복제. 각 rank 별도 선택 버퍼|`N/qsa.py:96-135,781-832,932-952`|
|MoE|router·shared gate 복제. 모든 256개 expert의 gate/up 256행씩, down 256열씩. shared도 I=256. 두 경로 합친 후 SUM|`M/models/qwen3_next.py:173-184,200-263`, `N/model.py:202-223`, §3.3|
|draft|각 층 Q 8, KV 1, o 입력 1024열, MLP gate/up 3072행, down 3072열. fc, norm, 두 conv, selector 전체 복제|`QD:223-253,387-397,520-538`, `B:187-203,479-494`|

한 토큰에서 타깃 attention out과 MoE에 총 80회, draft query 한 행에서 attention out과 MLP에 총 10회, 각각 BF16 2048개 = 4096 B의 SUM operand가 있다. 따라서 타깃 320 KiB/토큰, draft 320 KiB/8행 블록이다. 이는 embedding·어휘 통신과 프로토콜을 뺀 논리 입력량이다. context 투영의 K,V는 로컬이다. 작은 메시지의 비교 기준은 `hw-microbench.md:79-80`의 4 KiB 1-shot p50 4.480 μs와 2-shot p50 4.896/4.864 μs(GPU 0/1), 운영 dispatch는 `Log:39`다. 표의 횟수는 §2.1, §4.3의 루프에서 계산했다.

**barbatos의 rank별 주소 계약** — 아래 배열은 마지막 축이 연속이며 각 층은 독립된 주소를 가진다. 이는 §5.3의 전용 풀 설계다. 요청 ID와 물리 slot을 분리하고 모든 바이트 오프셋에는 checked u64를 사용한다. `N/qsa.py:467-490,680-691,980-995`, `N/ops/qsa.py:183-215`, `C/qsa_indexer.py:908-977`, `M/layers/mamba/mamba_utils.py:280-303`, `N/model.py:1027-1046`, `J/dflash/speculator.py:887-941`.

- QSA main은 `E4M3[page,1,128,2,256]`다. 위치 t의 물리 페이지 p는 `main_table[req,t//128]`이다. K의 시작은 `(128·p+t%128)·512` B, V는 +256 B다. 압축 키는 `E4M3[ipage,32,128]`다. g의 ipage u는 `index_table[req,g//32]`이고 시작은 `(32·u+g%32)·128` B다. raw는 링 slot `t%R`당 K 256 B 다음에 좌표 24 B를 둔다. g의 마지막 입력이 도착하면 과거를 먼저 읽고 풀링을 마친 뒤 한 작업자만 링을 갱신한다. 미할당·패딩 페이지에는 쓰지 않는다. `N/ops/qsa_prepare.py:324-345,398-420,479-522`.
- GDN은 `F32[slot,16,128,128]`, 별도 P는 `BF16[req,4096,3+n]`이다. PLE Z는 `BF16[req,8192,9+n]`다. 창의 마지막 축은 오래된 것부터 쓴다. vLLM의 PLE 문맥 ID는 int32 두 개이고 이 예산은 호스트 해시와 공유할 int64 두 개를 잡는다. `N/model_state.py:41-58,71-97`, `C/ops/ple.py:559-572`.
- draft의 층별 `BF16[req,2048+8,2,1,128]`는 직전 2048개 context를 `t%2048`에, 임시 query를 `2048+slot`에 둔다. 검증을 마친 뒤 §4.5대로 context를 재투영한다. 긴 prefill에서 같은 링 slot의 여러 위치를 동시에 쓰지 않도록 마지막 2048개만 저장한다. `QD:695-725,778-830`, `D/config.json:17-27,48-54`.

### 5.2 운영 정밀도의 상주 가중치

1 MiB=2²⁰ B, 1 GiB=2³⁰ B다. 아래는 §1.4의 t에 §3, §5.1을 적용한 **barbatos 패킹 설계값**이다. extra 열에는 per-channel FP32 scale, NVFP4의 alpha·역수, HC 정렬 패딩을 포함한다. PLE local에는 파일 6의 284 B도 들어간다. 원본 scale을 변환 뒤 해제하며 embedding과 head는 한 번만 센다.

|GPU당 MiB|데이터|extra|합계|
|---|---:|---:|---:|
|routed E2M1 U8|7680.000000|0.156250|7680.156250|
|routed E4M3 block scale|960.000000|0|960.000000|
|HC BF16|654.265625|15.000000|669.265625|
|embedding BF16|485.000000|0|485.000000|
|head FP8|242.500000|0.473633|242.973633|
|GDN FP8|481.875000|0.941162|482.816162|
|QSA와 index FP8|142.500000|0.278320|142.778320|
|shared FP8|60.000000|0.390625|60.390625|
|router와 shared gate BF16|40.156250|0|40.156250|
|기타 main norm, GDN conv·dt·A|0.962219|0|0.962219|
|PLE local|40.109646|0|40.109646|
|**장문형 11,329,453,404 B**|||**10,804.608730**|
|draft FP8|142.500000|0.247070|142.747070|
|draft BF16|243.705566|0|243.705566|
|**기본형 11,734,678,364 B**|||**11,191.061367**|

**운영 로그와의 차이** — `Log:117-118,121-124,135-138`은 11.33 GiB/GPU(약 11,601.92 MiB)와 KV 310,500토큰, `S/logs/vllm_kv6b_v4_3piece_u955.log:79-80,97`은 10.69 GiB(약 10,946.56 MiB)와 558,780토큰이다. 차이는 각각 약 410.86, 141.95 MiB다. 이 로그의 모델 로드 증분만으로 원인을 개별 allocation에 배부할 수 없다. 위 표는 파라미터와 명시한 패딩만 센다. 이후 승인 계산에서는 두 로그를 16 MiB 단위로 올려 **11,616 / 10,960 MiB**로 잡는다. `Main:20-23`, `Batch:14-17`의 기본 단일 요청 한도는 모두 131072다. 총 KV 용량을 그대로 한 요청의 한도로 쓰지 않는다.

```python
Mi=2**20
wgt,sc=Counter(),Counter()
for k,(s,d,w,n,o) in t.items():
    if k.startswith(("mtp.","model.visual.")) or "ngram_embedding.shard_" in k:
        continue
    if ".mlp.experts." in k:
        if d!="F32":
            wgt["MoE "+d]+=n//2
        continue
    if "hyper_connection" in k:
        wgt["HC"]+=n
        continue
    if ".ple." in k:
        wgt["PLE local"]+=n
        continue
    if k.endswith("embed_tokens.weight"):
        wgt["embed"]+=n//2
        continue
    if ".mlp.gate." in k or ".shared_expert_gate." in k:
        wgt["routers"]+=n
        continue
    if s==12 and (k.startswith("candidate_selector.") or "base_kernel" in k or len(w)==1):
        wgt["D BF16"]+=n
        continue
    if len(w)!=2:
        wgt["norm+conv+dt+A"]+=n//2 if ("conv1d" in k or "dt_bias" in k) else n
        # BF16[32] A_log -> F32[16], 같은 바이트
        continue
    assert d=="BF16"
    if s==12: name="D FP8"
    elif k=="lm_head.weight": name="head"
    elif ".linear_attn." in k: name="GDN"
    elif ".self_attn." in k: name="QSA"
    else:
        assert ".shared_expert." in k
        name="shared"
    replica=("indexer." in k or "kernel_projection" in k or k=="fc.weight")
    row=k.endswith(("out_proj.weight","o_proj.weight","down_proj.weight"))
    wgt[name]+=n//(2 if replica else 4)
    sc[name]+=4*w[0]//(1 if replica or row else 2)
sc["MoE U8"]=40*256*4*4  # expert별 alpha 2개와 복제한 G 2개
sc["HC"]=80*12*8192*2   # 260→272 패딩
base=sum(wgt[a]+sc[a] for a in wgt if not a.startswith("D "))
main=sum(wgt.values())+sum(sc.values())
for a in sorted(wgt):
    print(a,wgt[a]/Mi,sc[a]/Mi,(wgt[a]+sc[a])/Mi)
print(base,main,base/Mi,main/Mi,(main-base)/Mi)
```

### 5.3 길이별 캐시와 검증 작업공간

**활성 요청당, GPU당** 필요한 raw 크기다. L은 이미 확정한 계산 길이, n은 speculative token 수 7 또는 0이다. 표의 128토큰 페이지와 별도 상태 풀은 barbatos 설계다. vLLM 기본형의 2240토큰 공용 페이지 및 Mamba 1.45% padding은 `Log:121-124`에서 확인된다. 직접적인 용량 비교에는 해당 배치 차이를 반영해야 한다.

|고정 상태|바이트 식|기본형 MiB|장문형 MiB|
|---|---|---:|---:|
|GDN S|30·(1+n)·16·128²·4|240|30|
|GDN conv|30·(3+n)·4096·2|2.343750|0.703125|
|PLE Z + 마지막 두 ID|(9+n)·8192·2 + 16|0.250015|0.140640|
|index raw K, 좌표 3개|10·pow2ceil(4+n)·(128·2+3·8)|0.042725|0.010681|
|draft BF16 SWA + 임시 블록|5·(2048+8)·2·1·128·2 또는 0|5.019531|0|
|**합**||**247.656021**|**30.854446**|

GDN의 8개 S에는 anchor 이후 slot부터 모두 채운다. 과거 상태의 입력 slot은 필요한 타일을 읽고 난 뒤 재사용하며 별도 취소 복구 스냅샷은 넣지 않았다. raw ring은 장문 길이에 비례하지 않는다. 타깃 main KV는 **5120 B/토큰**, index 압축 K는 4토큰당 1280 B, 평균 **320 B/토큰**이다. 총 5440 B/토큰이다. 드래프트 5층의 전역 BF16 KV 5120 B/토큰은 TP로 반분하고 SWA로 제한한다. 근거는 `M/layers/mamba/mamba_utils.py:257-266,280-306`, `N/model.py:1017-1081`, `C/qsa_indexer.py:908-977`, `N/qsa_indexer.py:164-203`, `D/README.md:24-33`, §4.5다.

아래 한 요청은 `P=ceil((L+lookahead)/128)·128`까지 예약한다. 기본형은 8행, 장문형은 0행의 lookahead다. 합계는 고정 상태까지 더한 캐시다. VRAM 총량은 §5.2의 보수적 가중치와 별도 2,048 MiB 실행 예산을 더했다. 모든 수치는 MiB다.

|L|모드|FP8 KV|FP8 index|캐시 합계|VRAM 총량|16,311 대비 여유|
|---:|---|---:|---:|---:|---:|---:|
|131072|기본|640.625|40.039|928.320|14592.320|1718.680|
|262144|기본|1280.625|80.039|1608.320|15272.320|1038.680|
|393216|기본|1920.625|120.039|2288.320|15952.320|358.680|
|500000|기본|2441.875|152.617|2842.148|16506.148|−195.148|
|512000|기본|2500.625|156.289|2904.570|16568.570|−257.570|
|524288|기본|2560.625|160.039|2968.320|16632.320|−321.320|
|131072|장문|640|40|710.854|13718.854|2592.146|
|262144|장문|1280|80|1390.854|14398.854|1912.146|
|393216|장문|1920|120|2070.854|15078.854|1232.146|
|500000|장문|2441.875|152.617|2625.347|15633.347|677.653|
|512000|장문|2500|156.250|2687.104|15695.104|615.896|
|524288|장문|2560|160|2750.854|15758.854|552.146|

설계상 실행 여유 2048 MiB는 context·통신 512, graph·GEMM workspace 768, chunk 활성화·RoPE·selector·PLE staging 512, index logits 64, page metadata·단편화 192로 분배한다. 상한을 실측하고 초과 시 재산정한다. `S/serve_vllm_opt.sh:15,23-26`의 chunk 1024 및 index 제한 64 MiB를 참고했다. prefill에서 전체 vocab logits를 모든 행에 남기지 않는다. 131072 두 요청 기본형은 15520.640 MiB, 네 요청 장문형은 15851.418 MiB다. 요청별 길이를 따로 반올림하고 별도 prefix·스냅샷은 실제 보유량을 더한다. 첫 승인 기준은 `min(16311·0.955, 실제 사용 가능 상한)`이며 0.955는 두 런처의 정책이다. 따라서 **500K는 장문형에 배정**하고 500000의 15633.347 MiB도 0.955 한도 15577.005 MiB를 넘는다. 더 큰 한도나 더 작은 workspace를 실측 검증할 때까지 그 길이를 보장하지 않는다. 설정상 최대 1048576은 메모리 보장과 별개다. `README.md:3-8`, `A/config.json:76`, `Main:20-27`, `Batch:14-19`, `Log:135-138`.

**500K 단일 요청의 조건부 배치안** — `MAX_LEN`을 목표 길이로 올리고 장문형에서 그래프와 GEMM의 합산 상한을 768→512 MiB로 낮춰 실행 전체를 1792 MiB로 묶는다. 필요하면 capture 크기와 prefill chunk를 줄인다. 500000에서 허용되는 실행 전체의 최대치는 1991.658 MiB, 524288에서는 1866.151 MiB다. 1792 MiB 달성 시 각각 **15377.347 / 15502.854 MiB**, 정책 한도 안의 잔량 **199.658 / 74.151 MiB**가 된다. 같은 길이의 기본형에 허용되는 실행 전체는 각각 1118.857 / 992.685 MiB에 불과하다. 이 계산에는 추가 prefix 스냅샷이 없다. 실행 상한을 만족하지 못하면 승인 전에 최대 길이를 줄인다. `Batch:12-20`, `S/serve_vllm_opt.sh:23-31,42-53`, §5.2와 아래 계산이 근거다.

**작업공간 산정 범위** — 1024행의 5개 HC 탭은 합쳐 20 MiB다. 1024개 int32[512] 선택 행은 2 MiB이고 한 층씩 재사용한다. 1024행 전체 vocab FP32 logits는 970 MiB이므로 마지막 행·검증 행만 계산하거나 vocabulary 타일로 스트리밍한다. probabilistic 제안의 추가 dense draft logits는 요청당 `7·248320·4=6952960 B`다. 기본 greedy에는 없다. `N/qsa.py:950-952,1015-1033`, `J/dflash2/speculator.py:82-112,159-169,208-212`, `V/config/speculative.py:692-708`, `A/config.json:123`, `D/config.json:2-4,53-61`.

```python
def fixed(spec):
    a=7 if spec else 0
    ring=1 << (4+a-1).bit_length()
    return [30*(1+a)*16*128*128*4,30*(3+a)*4096*2,(9+a)*8192*2+2*8,
            10*ring*(128*2+3*8),5*(2048+8)*2*128*2 if spec else 0]
def budget(L,spec,B=1):
    n=((L+(8 if spec else 0)+127)//128)*128
    kv=n*10*2*256
    idx=n//4*10*128
    var=B*(kv+idx+sum(fixed(spec)))/Mi
    charge=11616 if spec else 10960
    return kv/Mi,idx/Mi,var,charge+var+2048,16311-charge-var-2048
for spec in [True,False]:
    print(spec,[v/Mi for v in fixed(spec)],sum(fixed(spec))/Mi)
    for L in [131072,262144,393216,500000,512000,524288]:
        print(L,*(round(x,3) for x in budget(L,spec)))
    for Bn in (2,4):
        print(Bn,*(round(x,3) for x in budget(131072,spec,Bn)))
cap=16311*0.955
for L in (500000,524288):
    for spec in (False,True):
        reserved=budget(L,spec)[3]-2048
        print(L,spec,cap-reserved,reserved+1792,cap-reserved-1792)
print([v/Mi for v in (1024*5*2048*2,1024*512*4,1024*248320*4,7*248320*4)])
ple_bytes=sum(n for k,(s,d,w,n,o) in t.items() if "ngram_embedding.shard_" in k)
print(1024*16*128*2/Mi,ple_bytes/2**30+11.33*2,main/2**30)
for charge in (main,base):
    print("restore from files MiB",2*charge/Mi-20480)
for U in (7168,16384,27648):
    backup=max(0,min(20480,27648-U))
    print(U,backup,U+backup,28*1024-U-backup)
```

### 5.4 NVMe mmap과 sleep(level=1)

**기존 경로 구분** — `S/serve_vllm_opt.sh:36,46-52`와 `Log:1,51-52`의 기본 PLE는 pinned CPU다. 런처가 로드하는 `/hdd/tools/worker-eval/results/vllm_qwen4_tp2/env_fix.sh:2-3,9-11`에서 rank당 약 9.54 GiB인 pin 할당의 올림을 제한하고 인덱서 임시 logits를 64 MiB로 설정한다. `S/serve_vllm_opt.sh:13-15`. disk_offload는 mmap view에서 파일·offset을 찾은 다음 중복을 제거하고 WILLNEED + preadv로 읽는다. `N/ngram_embedding.py:124-195,436-483`, `N/host_staged_embedding.py:54-104`. 기본형 로그는 sleep off다. CPU 테이블 19.074 GiB와 GPU 가중치 두 벌을 한꺼번에 CPU에 보관하면 산술상 약 **41.734 GiB**로, 다른 메모리를 빼도 cgroup 32 GiB를 넘는다. 기존 disk 실험은 sleep 중 GPU 961 MiB씩, free 출력의 메모리 사용 31,324 MiB, swap 511 MiB였다. 이 수치는 cgroup 통과의 증거로 쓸 수 없다. `S/logs/nvme_and_extreme_master.log:70-91,100-106,129-149`, `V/device_allocator/cumem.py:269-316,328-348`, `README.md:4-8`.

#### Ready 설계

1. **파일의 소유자 한 개** — `/data/model/...`의 §1.3 다섯 파일만 PLE 전용으로 read-only open, `mmap(PROT_READ,MAP_PRIVATE)`한다. 파일 기준 0부터 매핑하면 payload가 page-aligned일 필요가 없다. 디바이스·inode·크기·헤더와 세대 번호를 고정한다. 전체 체크포인트를 연 기존 로더는 모든 샤드를 map하므로 PLE 전용 매핑을 넘긴 뒤 원래 뷰와 그 소유자를 내려야 한다. `crates/barbatos-weights/src/lib.rs:126-151`, `crates/barbatos-weights/src/safetensors.rs:113-166`. 테이블 전체 mlock, cudaHostRegister, 익명 복사, 두 rank의 중복 pin을 금지한다. `MADV_RANDOM`으로 lookup 패턴을 알린다. HDD에는 이 정책을 적용하지 않는다. `README.md:7`, `crates/barbatos-weights/src/lib.rs:229-252`, `/usr/share/man/man2/mmap.2.gz:50-84,97-101,142-154`와 `madvise.2.gz:49-54,98-105`(압축 해제한 원문 줄).
2. **행 gather** — 확정 직전 두 ID와 이번 step의 입력으로 §2.3을 계산하고 (fd,offset)으로 정렬·중복 제거한다. 한 행이 두 페이지에 걸칠 수 있으므로 `[start,start+128)` 전체를 확인한다. 원래 (token,head) 순서로 복원해 최대 1024×16×128=2 MiB의 E4M3 staging에 넣는다. 두 슬롯 4 MiB를 두 GPU가 공유하고 양쪽 H2D 완료 이벤트 뒤에 재사용한다. 매핑 주소를 graph에 캡처하지 않는다. 0층과 prefetch를 겹치고 1층 진입에서 fence한다. `N/ngram_embedding.py:150-195,639-669`, `N/model.py:728-745`, `N/host_staged_embedding.py:57-94`.
3. **상한** — 매핑의 가상 길이는 19.074 GiB다. hot span 예산 16 GiB를 두고 사용하지 않는 페이지는 batch 경계에서 MADV_DONTNEED로 내린다. staging·프로세스·나머지 cgroup을 포함한 여유가 줄면 새 작업을 제한하고 eviction한다. mmap RSS가 줄어도 파일 캐시나 다른 프로세스의 charge가 남을 수 있어 실제 `memory.current`를 우선한다. `madvise.2.gz:111-137`, `posix_fadvise.2.gz:79-99`, `hw-microbench.md:259`.

#### Draining → Sleeping → Waking 설계

|항목|Sleeping 상한|근거·계산|
|---|---:|---|
|GPU별 물리 가중치, KV, GDN·PLE, graph 및 작업 풀|0 MiB|아래 unmap/release|
|GPU별 context·제어부 등 잔여|목표 512 MiB, hard gate 1024 MiB|`hw-microbench.md:239-250`의 137 MiB는 마이크로벤치 실측|
|CT211 PLE 매핑의 프로세스 RSS / staging|0 / 0 MiB|매핑·pin 해제. 잔존 파일 캐시는 다음 예산에 포함|
|CT211 익명 가중치 대피|최대 20480 MiB|두 rank 각 최대 10 GiB. 나머지는 NVMe 재로드|
|프로세스·기타 anon·kernel·file·기존 부하|20 GiB 대피 시 최대 7168 MiB|초과하면 대피량 축소|
|**CT211 합산 목표**|**27648 MiB = 27 GiB**|28 GiB까지 1024 MiB 여유, swap은 예산에서 제외|

1. 신규 요청을 차단하고 epoch를 올린다. 두 rank, PLE worker, prefetch와 모든 DMA를 drain한다. 참조 중인 slice·event가 0일 때만 단독 소유권을 획득한다. graph, IPC, KV·prefix 참조와 검증 scratch를 무효화한다. `README.md:8-14`, `V/v1/worker/gpu_worker.py:322-359`.
2. **가중치 대피 전** 5개 mmap 각각 전체 범위에 `madvise(base,len,MADV_DONTNEED)`를 즉시 호출한다. 부분 범위는 시작을 page 내림, 끝을 page 올림한 합집합으로 처리한다. 기존 Rust API는 `&mut self`로 범위를 내린다. 뒤이어 unmap하고 선택적으로 fd에 `POSIX_FADV_DONTNEED`를 요청해 닫는다. 전자는 호출 프로세스의 RSS를 내리고 후자는 캐시 회수 힌트다. 파일 캐시가 동기적으로 전부 사라진다고 가정하지 않는다. `crates/barbatos-weights/src/lib.rs:234-252`, `madvise.2.gz:49-54,111-137`, `posix_fadvise.2.gz:79-99`, `M/model_loader/weight_utils.py:910-915`.
3. 대피 직전 cgroup 실측을 U MiB라 할 때 `max(0,min(20480,27648−U))`까지만 대피한다. 복원 비용이 큰 변환 가중치부터 담고 나머지는 파일명·키·TP 범위·재패킹 방법만 보존한다. 두 rank가 공통 한도에서 청크별로 먼저 예약한다. 복사 사이에 사용량을 재확인하고 부족하면 호스트 복사본도 버려 재로드로 전환한다. 예컨대 U=16384면 대피 상한은 11264 MiB다. 20 GiB를 모두 대피해도 §5.2 설계값 기준 기본형 1902.123 MiB, 장문형 1129.217 MiB 상당의 GPU 상주 가중치를 파일에서 다시 구성해야 한다. KV·GDN 상태·PLE 이력·임시 activation은 폐기한다. VMM은 물리 `cuMemUnmap → cuMemRelease`까지 완료한다. `hw-microbench.md:239-259,341`, `README.md:6-14`.
4. **완료 판정** — 두 GPU의 장치 전체 사용량이 각각 1024 MiB 이하이고 CT211 `memory.current ≤ 28·2³⁰`이며 작업자가 모두 같은 epoch로 성공했을 때만 Sleeping과 성공 응답을 게시한다. 측정 실패, 상한 초과, 한 rank 실패 시 추가 해제 후 재측정한다. 계속 실패하면 Faulted와 사유를 보고한다. 호스트 전원 조작은 하지 않는다. wake는 파일 세대 재확인, 동일 VA 재매핑, 대피 청크별 복원과 즉시 반환, 누락 가중치 재로드·재변환, PLE 재매핑, 빈 상태·graph 재구축, 양쪽 준비 확인 순이다. `README.md:8-14`, `hw-microbench.md:239-250`. 이 설계의 목표치는 GPU 검증 전이다.


## 6. 토크나이저와 메시지 프로토콜

### 6.1 어휘와 바이트 경계

이 절에서 `TK=A/tokenization_qwen4.py`, `E=A/encoding_qwen4.py`, `TC=A/tokenizer_config.json`이다. 운영 경로는 `qwen4` native renderer와 `tokenize=True`다. 외부 Jinja와 `continue_final_message=True`는 거부한다. 호환용 Jinja는 tool 응답 순서와 세그먼트 경계에서 달라질 수 있다. `V/config/model.py:815-821`, `V/renderers/qwen4.py:66-122`, `TK:302-343`, `A/README-tokenizer.md:3-10,122-147`.

1. `A/tiktoken.model:1-248044`의 각 행은 base64 바이트열과 십진 rank다. 전수 집계상 rank는 행 번호−1, 단일 바이트 256개가 모두 있고 최대 길이는 128 B다. 호환 어휘도 byte-to-Unicode 표시로 대조했다. `A/tokenizer-compat/vocab.json:1-248046`과 `A/tokenizer-compat/tokenizer.json:345-248390`의 base vocab은 248044개, 후자의 `:248391-495979`와 `A/tokenizer-compat/merges.txt:1-247587`의 merge는 순서대로 247587개다. `TK:56-93`, `P/tiktoken/load.py:159-171`.
2. 정규화·prefix space 추가 없이 아래 패턴을 왼쪽부터 적용한다. 각 조각을 UTF-8로 바꿔 전체 바이트열의 rank가 있으면 바로 출력한다. 그 외에는 바이트 하나씩 시작하여 이어 붙인 바이트열의 rank가 존재하는 인접 쌍 중 최소 rank, 동점이면 가장 왼쪽 하나를 합친다. 더 이상 없을 때 각 조각의 rank를 반환한다. 조각 경계를 넘겨 합치지 않는다. 디코딩은 바이트를 먼저 연결한 뒤 UTF-8 errors=replace다. 스트리밍에서는 미완성 UTF-8 꼬리를 보류한다. `TK:32-40,170-203`, `TC:290-300`, `A/tokenizer-compat/tokenizer.json:304-344`, `P/tiktoken/_educational.py:83-116`, `P/tiktoken/core.py:275-287`.

```text
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

3. 나머지 276개는 ID 248044…248319다. 아래 각 줄 첫 ID부터 공백으로 구분해 1씩 증가한다. 248060…248065도 native special 사전에 포함된다. 248077…248319의 문자열은 `<|reserved_token_{십진ID}|>`다. 드래프트 설정의 `<|MASK|>`는 **ID 248077을 직접 입력**한다. `TC:3-267`, `TK:29-30,56-85`, `D/config.json:63-64`.

```text
248044 <|endoftext|> <|im_start|> <|im_end|>
248047 <|object_ref_start|> <|object_ref_end|> <|box_start|> <|box_end|> <|quad_start|> <|quad_end|>
248053 <|vision_start|> <|vision_end|> <|vision_pad|> <|image_pad|> <|video_pad|>
248058 <tool_call> </tool_call>
248060 <|fim_prefix|> <|fim_middle|> <|fim_suffix|> <|fim_pad|> <|repo_name|> <|file_sep|>
248066 <tool_response> </tool_response> <think> </think>
248070 <|audio_start|> <|audio_end|> <tts_pad> <tts_text_bos> <tts_text_eod> <tts_text_bos_single> <|audio_pad|>
```

4. tokenizer의 BOS·UNK는 null, 자동 BOS 추가는 false, pad는 248044, EOS는 248046이다. 모델 text config의 BOS·EOS는 둘 다 248044다. 생성 설정은 248046 또는 248044에서 멈추며 `do_sample=true, temperature=1, top_k=20, top_p=0.95`다. PLE의 경계는 §2.3을 따른다. 샘플링 요청 파라미터 및 §4.4의 draft 제안 정책과 구분한다. `TC:290-300`, `A/config.json:11-13`, `A/generation_config.json:1-12`.

### 6.2 프롬프트 생성

`S(x)`는 special을 모두 인식하는 세그먼트, `D(x)`는 special 인식을 끈 데이터 세그먼트다. 여기서만 S,D는 함수다. 각각 독립적으로 토큰화한 뒤 ID를 이어 붙인다. 빈 세그먼트는 0개 토큰이다. `encode(text)`의 기본값은 special 허용이므로 전체 문자열을 재인코딩하면 사용자 텍스트가 제어 ID로 바뀔 수 있다. `TK:170-184,242-249,302-343`, `E:353-367`.

- vLLM은 `thinking` 키가 있으면 `enable_thinking`을 덮고 문자열 `reasoning_effort="none"`을 `off`로 고친다. 이후 아래 표를 적용한다. 타입 오류·미지원 값·충돌은 요청 오류다. 항상 맨 앞에 `Reasoning effort is set to {effort}.`를 내용으로 갖는 별도 system을 삽입한다. 기존 system은 뒤에 그대로 둔다. tools는 이 첫 system에만 붙는다. `V/renderers/qwen4.py:97-122`, `E:120-150,170-197,255-318`.

|enable_thinking ＼ effort|미지정 또는 null|off|low|high|xhigh|
|---|---|---|---|---|---|
|미지정 또는 null|high|off|low|high|xhigh|
|false|off|off|오류|오류|오류|
|true|high|오류|low|high|xhigh|

- 원본을 복사하고 developer를 system으로 바꾼 뒤 system, user, assistant, tool만 허용한다. `reasoning_content` 키 부재 시 `reasoning`으로 채운다. `preserve_thinking`은 생략·null이면 true다. false일 때 **마지막 user보다 앞의 assistant**만 reasoning을 비운다. user가 없으면 그대로 둔다. 각 assistant에서 call id를 문자열로 바꾸어 첫 위치를 기록한다. 연속 tool 결과 구간의 모든 `tool_call_id`가 직전 assistant의 맵에 있으면 호출 순서로 안정 정렬한다. 키 부재 시에만 `id` 대체를 허용한다. 하나라도 미해결이면 구간 전체 순서를 유지한다. `E:199-253,485-561`, `V/renderers/qwen4.py:26-63`.
- 아래 `C`는 null이면 빈 열, 문자열이면 D 한 개, 배열이면 각 문자열 또는 text part마다 별도 D다. text 전용 구현은 미디어 요청을 입구에서 거부한다. assistant의 `trim(C)`는 최외곽 공백만 양끝에서 제거하고 내부 part는 보존한다. reasoning은 문자열과 text part를 구분자 없이 이어 붙여 strip한다. 비문자 값은 `json.dumps(v,ensure_ascii=False)` 규칙을 따른다. system·user·tool 내용은 trim하지 않는다. `E:369-453,607-638,688-717`, `S/serve_vllm_opt.sh:46`.

```text
system      S("<|im_start|>system\n") C [S("\n\n") Tools] S("<|im_end|>\n")
user        S("<|im_start|>user\n") C S("<|im_end|>\n")
tool        S("<|im_start|>tool\n") C S("\n<|im_end|>\n")
assistant   S("<|im_start|>assistant\n") S("<think>") D(reason.strip()) S("</think>")
            trim(C) Call* S("<|im_end|>") S("\n")
generation  S("<|im_start|>assistant\n") S("<think>") [S("</think>") iff off]
```

대괄호는 조건부다. Tools가 있고 앞 내용이 있을 때만 앞의 두 LF를 추가한다. tool에는 호출 ID나 `<tool_response>`를 쓰지 않는다. 과거 assistant는 빈 reasoning에도 태그 한 쌍을 쓴다. generation은 `add_generation_prompt=True`일 때만 붙이며 태그 뒤에 LF가 없다. `E:275-318,369-453`.

**ID 검산 벡터** — 실제 rank 파일과 위 규칙으로 Python에서 일반 조각을 병합해 계산했다. user 하나 `Hi`, tools 없음, generation 포함이다. `A/tiktoken.model:1-248044`, `TC:4-27,196-211`, `E:124-149,309-318`.

```text
high = [248045,8678,198,24342,286,4879,369,716,310,1496,13,248046,198,248045,846,198,12675,248046,198,248045,74455,198,248068]
off  = [248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,248045,846,198,12675,248046,198,248045,74455,198,248068,248069]
D("안녕하세요") = [148924,154982,88005]
D("<think>") = [13314,741,29]     S("<think>") = [248068]
D("<|im_end|>") = [27,91,316,6018,91,29]     S("<|im_end|>") = [248046]
```

### 6.3 도구 선언과 호출

`Tools`의 정확한 세그먼트 열은 아래와 같다. 각 t가 `type=function`이고 function 키가 있으면 t를 유지한다. 그 외 dict는 function 키의 값 또는 bare schema 자체를 `{"type":"function","function":…}`으로 감싼다. JSON 키 순서, 기본 구분자 `", "`와 `": "`, 비ASCII 문자를 보존한다. 예시의 중괄호도 리터럴이다. `E:640-685`.

```text
S("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
for t in tools_norm:
    D(json.dumps(t, ensure_ascii=False)) S("\n")
S("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
S("<tool_call>\n")
D("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")
S("</tool_call>")
```

`Call`은 중첩된 function dict가 있으면 거기서, 없으면 최상위에서 name과 arguments를 읽는다. arguments의 null·빈 문자열은 0쌍, 비어 있지 않은 문자열은 먼저 JSON 파싱한다. dict의 items 또는 dict 배열을 순서대로 평탄화한다. 배열의 중복 키를 보존한다. 잘못된 JSON·타입은 오류다. `text`는 문자열을 그대로 두고 나머지만 위와 같이 JSON 직렬화한다. XML escape를 추가하지 않는다. 본문 전체를 D 한 개로 처리해야 `<function=bash>`의 병합이 보존된다. `E:163-168,455-482,563-611`.

```text
body = "<function=" + name + ">\n"
for k,v in pairs:
    body += "<parameter=" + text(k) + ">\n" + text(v) + "\n</parameter>\n"
body += "</function>\n"
S("<tool_call>\n") D(body) S("</tool_call>")
```

### 6.4 생성 결과 파싱

**운영 API**는 `qwen4` reasoning·tool parser를 동시에 선택한다. ChatML turn 경계는 248045/248046이다. 요청에서 명시하지 않으면 `spaces_between_special_tokens=False`다. §4.5의 채택된 토큰만 순서대로 처리하고 parser가 제어 ID를 보기 전에 특수 토큰을 삭제하지 않는다. `S/serve_vllm_opt.sh:46-49`, `V/reasoning/qwen4_engine_reasoning_parser.py:4-6`, `V/tool_parsers/qwen4_engine_tool_parser.py:4-8`, `V/parser/engine/registered_adapters.py:98-105`, `V/parser/qwen4.py:29-70`, `V/parser/qwen3.py:42-51,195-249,345-350`.

|상태|입력과 전이|
|---|---|
|REASONING|off 이외의 초기 상태다. 보통 텍스트는 reasoning, 248068은 흡수, 248069는 reasoning 종료 후 CONTENT, 248058은 암묵적으로 reasoning을 닫고 호출 시작 후 PREAMBLE이다.|
|CONTENT|off의 초기 상태다. 보통 텍스트는 content, 중복 248069는 흡수한다. 오직 248058로 호출을 시작한다. 일반 바이트의 `<function=`만으로는 시작하지 않는다.|
|PREAMBLE|`<function=`에서 NAME, 248059에서 호출 종료 후 CONTENT다.|
|NAME|`>`까지 함수명, 이후 ARGS다. 조기 `</function>`이면 호출 종료 후 BETWEEN, 248059면 호출 종료 후 CONTENT다. 248058 또는 새 `<function=`이면 현 호출 종료 후 새 PREAMBLE 또는 NAME이다.|
|ARGS|parameter 태그와 값을 모은다. `</function>`에서 호출 종료 후 BETWEEN, 새 `<function=`에서 현 호출 종료 후 새 NAME이다.|
|BETWEEN|248059는 CONTENT, 새 248058은 PREAMBLE, 연속 `<function=`은 새 NAME이다.|

전이의 근거는 `V/parser/qwen3.py:199-330,384-391` 및 bare function 전이를 삭제한 `V/parser/qwen4.py:29-39`다. 인자의 완결 패턴은 DOTALL `<\s*parameter\s*=\s*([^>]*)>(.*?)(?:<\s*/\s*parameter\s*>|(?=<\s*parameter\s*=))`이다. 값의 처음·끝 LF를 각각 최대 한 번 제거하고 중복 키는 마지막 값으로 덮는다. 미완성 태그, 잘릴 수 있는 마지막 LF, UTF-8 꼬리는 보류한다. 인자는 처음에 JSON 문자열 값으로 모은다. 일치하는 스키마가 없으면 문자열을 유지한다. 일치하면 type·enum·anyOf/oneOf/allOf 및 별칭에서 가능한 타입을 모은다. `V/parser/qwen3.py:52-68,87-186,375-382`, `V/parser/engine/parser_engine.py:337-389,465-506`, `V/tool_parsers/utils.py:1111-1182`. 기본 `validate_tool_names=False`라 파서 성공은 등록된 이름이나 인자의 유효성을 보증하지 않는다. 도구를 실행하는 쪽에서 함수명·스키마를 확인한다. `V/parser/engine/parser_engine_config.py:139`, `V/parser/engine/parser_engine.py:508-513`.

- 허용 타입 중 null → integer → number → boolean → object → array → string 순서로 시도한다. null은 대소문자를 무시한 null, number는 정수 우선 후 유한 실수, boolean은 strip·소문자화한 true/1 또는 false/0, object·array는 유한 JSON이다. string이면 원문이다. 모두 실패하면 유한 JSON 파싱을 한 번 더 시도해 실패 시 원문을 둔다. 기존 dict·list에는 properties·items를 재귀 적용한다. 스키마가 있으면 문자열만 허용하는 값에 한해 닫히기 전의 안전한 접두부를 보낸다. `V/tool_parsers/utils.py:1184-1273`, `V/parser/engine/parser_engine.py:337-389,392-506`.
- **체크포인트 대조용** `parse_assistant_response_ids`에는 assistant 헤더를 빼고 미리 채운 think ID까지 포함한다. 처음 248046에서 자르고 선두 248068부터 248069 전까지를 reasoning_content로 분리한다. 시작 태그가 없으면 null이다. 첫 248058 전의 본문은 content 또는 null이다. 각 248058…248059 내부는 §6.3의 함수 형식에 fullmatch한다. CRLF도 허용한다. 닫는 ID 누락·잘못된 함수 외곽은 오류다. parameter는 정규식에 맞는 쌍만 추출하고 각 값을 `json.loads`한 뒤 실패 시 원문을 쓴다. 따라서 `75001`은 여기서 정수, 운영 API의 string 스키마에서는 문자열이다. 이 두 결과를 서로 다른 검산 기준으로 둔다. `E:720-814`, `A/README-tokenizer.md:122-141`.

## 7. 구현 함정 Top 10과 검산 기준

아래는 Phase 2에서 먼저 대조할 경계다. 각 항목의 기대 결과는 앞의 식과 해당 파일에서 도출했다. GPU에서 통과했다는 의미는 없다.

|순위|함정|최소 대조 항목과 근거|
|---:|---|---|
|1|PLE 층·파트 주소를 숫자 순서로 추측|층 1에서만 실행하고, p=2와 10, 81과 100, 파트의 마지막 행과 다음 첫 행을 헤더 주소로 대조한다. §1.3, `I:6199-6336`, `N/model.py:289-303`, `N/ngram_embedding.py:706-745`.|
|2|HC의 4개 스트림을 한 그룹으로 norm하거나 잘못된 injection을 사용|2048씩 네 번 norm, Wi는 같은 read의 n을 사용한다. T=32와 33의 Wu 반올림을 나누고 마지막 mixer의 Wi 부재를 확인한다. `C/hyperconnection.py:171-206,220-252`, `N/hyperconnection.py:235-286`, `N/ops/cute_dsl/hc_up_gate_mix_small_m.py:184-229`.|
|3|해시와 PLE conv 이력을 같은 길이로 저장|첫 두 ID를 248044로 채우고 중간의 248044와 248046을 따로 시험한다. 요청을 이어 붙여도 이전 요청이 해시에 섞이지 않아야 한다. Z의 impulse는 0,3,6,9에서만 기여한다. `C/ops/ple.py:50-105,373-423`, `N/model.py:1027-1046`.|
|4|GDN에서 S 축 전치, 감쇠 이중 적용, head 대응 오류|h=0,1은 K₀를 공유한다. 비대칭 [V,K]에 1,63,64,65행을 넣고 순차와 삼각계의 최종 S 및 출력을 비교한다. FlashInfer에 α를 한 번만 넘긴다. `F/fused_recurrent.py:123-162`, `G:565-590`, `H:350-449`.|
|5|QSA를 개별 토큰 Top-2048 또는 최근 2048로 처리|가시 길이 2048…2052의 선택 폭은 2048,2049,2050,2051,2048이다. 그룹 첫 좌표, head별 ReLU, 4의 배수에서 최신 그룹 탈락 가능성을 확인한다. `H:850-875`, `N/ops/qsa_indexer.py:236-286`.|
|6|FP8 패턴을 문자열로만 적용하거나 FP4 scale을 섞음|201→191, shared_expert_gate BF16, draft KV BF16을 확인한다. E2M1은 낮은 nibble부터 읽고 gate/up 행과 scale 순서를 함께 바꾼다. `Log:53,81-85,114-116`, `O/utils/nvfp4_emulation_utils.py:306-361`, `O/utils/flashinfer_fp4_moe.py:481-506`.|
|7|Inkling의 탭 번호·양방향 mask·softcap을 재사용|캡처는 20,24,28,32,36의 attention 직전이다. 마지막 mask 행의 입력만 바꿀 때 앞 7개 행은 그대로여야 한다. 첫 후보는 slot 1, 첫 predecessor는 anchor다. `D/config.json:17-29,50-74,87`, `Log:86`, `B:323-351`.|
|8|발행한 마지막 ID까지 KV에 들었다고 간주|b₀ mod 4의 4가지와 k=0…7을 교차한다. 단독 재생한 c행과 같은 KV, Kraw, S, P, Z, 두 ID, draft context가 남고 correction은 다음 입력이어야 한다. `C/qsa_indexer.py:939-961`, `F/fused_recurrent.py:103-121,152-165`, `J/dflash/speculator.py:897-941`, `C/ops/ple.py:490-534`.|
|9|CPU 대피 후에 PLE를 내리거나 RSS만 보고 sleep 성공|DMA를 비우고 mmap부터 해제한다. 대피 중 cgroup이 커지면 대피량을 줄인다. GPU 한쪽이 1025 MiB이거나 cgroup이 28 GiB를 넘으면 성공 응답을 막는다. `README.md:6-14`, `hw-microbench.md:239-259`, `madvise.2.gz:111-137`.|
|10|메시지 전체를 재토큰화하거나 XML처럼 보이는 평문을 호출로 처리|§6.2의 데이터·제어 벡터와 off prefix를 대조한다. 사용자 평문 `<tool_call>`은 제어 ID가 아니다. `75001`의 스키마 유무와 청크 중간에 잘린 태그도 비교한다. `TK:170-179,242-249`, `E:743-814`, `V/parser/qwen4.py:29-70`, `V/parser/engine/parser_engine.py:465-506`.|
