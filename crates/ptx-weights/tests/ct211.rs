//! Mandatory read-only header checks. Never skip a missing CT211 mount.
use ptx_weights::{Checkpoint, Format, Metadata};

#[test]
fn inkling2_mini() {
    let model =
        Checkpoint::open("/hdd/model/Inkling-2-Mini/model-00001-of-00001.safetensors").unwrap();
    assert_eq!(model.format(), Format::Safetensors);
    assert_eq!(model.tensors().len(), 1244);
    assert_eq!(model.metadata()["format"], Metadata::Text("pt".into()));
    let shard = model.shards().next().unwrap();
    assert_eq!(
        (shard.file_bytes, shard.data_offset),
        (19_526_019_168, 148_416)
    );
    assert!(model.tensor("model.llm.attn_res.attn_queries.0").is_ok());
}

#[test]
fn inkling2_dflash2() {
    let model = Checkpoint::open("/hdd/model/Inkling-2-Mini-DFlash2/model.safetensors").unwrap();
    assert_eq!(model.tensors().len(), 81);
    assert!(model.tensors().values().all(|t| t.dtype == "BF16"));
}

#[test]
fn qwen4_all_indexed_shards() {
    let model = Checkpoint::open("/data/model/Qwen4-35B-A3B-NVFP4-RadixArk-mlfix").unwrap();
    assert_eq!(
        model.shards().map(|s| s.tensors).collect::<Vec<_>>(),
        [27, 27, 27, 27, 20, 17624, 28646, 28335, 28299, 21230, 5]
    );
    assert_eq!(model.tensors().len(), 124_267);
    assert_eq!(model.tensor("lm_head.weight").unwrap().shard, 9);
}

#[test]
fn nemochonk_split_v3() {
    let model =
        Checkpoint::open("/hdd/model/NemoChonk-Nano-95B-A7B-Preview-GGUF-unsloth/UD-Q4_K_XL")
            .unwrap();
    assert_eq!(model.format(), Format::GgufV3);
    assert_eq!(
        model.shards().map(|s| s.tensors).collect::<Vec<_>>(),
        [952, 96]
    );
    assert_eq!(model.tensors().len(), 1048);
    let meta = model.metadata();
    assert_eq!(
        meta["general.architecture"],
        Metadata::Text("nemochonk".into())
    );
    for (key, value) in [
        ("nemochonk.block_count", 40),
        ("nemochonk.expert_count", 512),
        ("nemochonk.moe_latent_size", 768),
    ] {
        assert_eq!(meta[key].as_u64(), Some(value));
    }
    assert_eq!(model.tensor("output.weight").unwrap().bytes, 855_638_016);
    let experts = model.tensor("blk.36.ffn_down_exps.weight").unwrap();
    assert_eq!(experts.shape, [4096, 768, 512, 1]);
    assert_eq!(
        (experts.shard, experts.dtype.as_str(), experts.bytes),
        (1, "MXFP4", 855_638_016)
    );
    assert_eq!(
        model
            .tensors()
            .values()
            .filter(|t| t.dtype == "MXFP4")
            .count(),
        56
    );
}

#[test]
fn detect_inkling2_loop_visits_and_fp8_tail() {
    use ptx_weights::{ModelFamily, WeightPrecision::*, auto_detect_model};
    let p = auto_detect_model("/hdd/model/Inkling-2-Mini".as_ref()).unwrap();
    assert_eq!(p.family, ModelFamily::Inkling2);
    assert_eq!(
        (
            p.vocab_size,
            p.hidden_size,
            p.num_hidden_layers,
            p.num_attention_heads,
            p.num_key_value_heads,
            p.head_dim
        ),
        (201024, 2304, 24, 24, 8, 128)
    );
    assert_eq!(
        (p.global_kv_heads, p.sliding_kv_heads, p.sliding_window),
        (64, 320, 1024)
    );
    assert_eq!(p.dominant_precision, Nvfp4);
    assert_eq!(p.layer_precisions[&19], Nvfp4);
    assert_eq!(p.layer_precisions[&20], Fp8E4M3);
    assert!(p.features.dflash2 && p.features.mtp && !p.features.ple);
}
#[test]
fn detect_qwen4_mixed_ple_and_experts() {
    use ptx_weights::{ModelFamily, WeightPrecision::*, auto_detect_model};
    let p = auto_detect_model("/data/model/Qwen4-35B-A3B-NVFP4-RadixArk-mlfix".as_ref()).unwrap();
    assert_eq!(p.family, ModelFamily::Qwen4);
    assert_eq!(
        (
            p.vocab_size,
            p.hidden_size,
            p.num_hidden_layers,
            p.num_attention_heads,
            p.num_key_value_heads,
            p.head_dim
        ),
        (248320, 2048, 40, 16, 2, 256)
    );
    assert_eq!(p.global_kv_heads, 20);
    assert_eq!(p.dominant_precision, Nvfp4);
    assert_eq!(p.layer_precisions.len(), 40);
    assert!(p.features.ple && p.features.mtp && p.ple_bytes > 18 << 30);
    assert_eq!(p.tensor_bytes, p.precision_bytes.values().sum::<usize>());
}
#[test]
fn detect_nemochonk_array_and_mixed_preset() {
    use ptx_weights::{ModelFamily, WeightPrecision::*, auto_detect_model};
    let p = auto_detect_model(
        "/hdd/model/NemoChonk-Nano-95B-A7B-Preview-GGUF-unsloth/UD-Q4_K_XL".as_ref(),
    )
    .unwrap();
    assert_eq!(p.family, ModelFamily::NemoChonk);
    assert_eq!(
        (
            p.vocab_size,
            p.hidden_size,
            p.num_hidden_layers,
            p.num_attention_heads,
            p.num_key_value_heads,
            p.head_dim
        ),
        (262144, 3072, 40, 16, 1, 256)
    );
    assert_eq!(p.global_kv_heads, 8);
    assert_eq!(p.quantization, Int4Q4KXL);
    assert_eq!(p.dominant_precision, Mxfp4);
    assert_eq!(p.layer_precisions[&36], Mxfp4);
    assert_eq!(p.layer_precisions[&0], Int8Q8_0);
    assert!(p.features.cpu_offload);
}

#[test]
fn detect_muse_glimmer_mixed_modules() {
    use ptx_weights::{ModelFamily, WeightPrecision::*, auto_detect_model};
    let p = auto_detect_model("/hdd/model/Muse-Glimmer-NVFP4".as_ref()).unwrap();
    assert_eq!(p.family, ModelFamily::MuseGlimmer);
    assert_eq!(p.architecture, "muse_glimmer");
    assert_eq!(p.format, Format::Safetensors);
    assert_eq!(
        (
            p.vocab_size,
            p.hidden_size,
            p.num_hidden_layers,
            p.num_attention_heads,
            p.num_key_value_heads,
            p.head_dim
        ),
        (202048, 6656, 52, 32, 2, 128)
    );
    assert_eq!(p.max_position_embeddings, Some(131072));
    assert_eq!(
        (p.global_kv_heads, p.sliding_kv_heads, p.sliding_window),
        (26, 78, 2048)
    );
    assert!(!p.features.dflash2 && !p.features.mtp && !p.features.ple);
    assert_eq!((p.quantization, p.dominant_precision), (Mixed, Nvfp4));
    assert_eq!(p.tensor_bytes, 19_667_683_780);
    assert_eq!(
        p.precision_bytes,
        [
            (Nvfp4, 10_973_696_452),
            (Mxfp8, 8_513_995_776),
            (Bf16, 179_991_552),
        ]
        .into()
    );
    let modules = p.module_precisions;
    assert_eq!(modules.len(), 627);
    assert_eq!(modules["model.language_model.embed_tokens"], Nvfp4);
    assert_eq!(modules["model.language_model.norm"], Bf16);
    assert_eq!(modules["lm_head"], Mxfp8);
    for i in 0..52 {
        assert_eq!(p.layer_precisions[&i], Nvfp4);
        for (suffix, expected) in [
            ("self_attn.q_proj", Nvfp4),
            ("self_attn.k_proj", Nvfp4),
            ("self_attn.v_proj", Bf16),
            ("self_attn.gate_proj", Nvfp4),
            ("self_attn.o_proj", Nvfp4),
            ("mlp.gate_proj", Nvfp4),
            ("mlp.up_proj", Nvfp4),
            ("mlp.down_proj", Mxfp8),
            ("input_layernorm", Bf16),
            ("post_attention_layernorm", Bf16),
            ("pre_feedforward_layernorm", Bf16),
            ("post_feedforward_layernorm", Bf16),
        ] {
            let name = format!("model.language_model.layers.{i}.{suffix}");
            assert_eq!(modules[&name], expected, "{name}");
        }
    }
}

#[test]
fn detect_muse_qat_and_assistant() {
    let root = std::path::Path::new("/hdd/model/Muse-Glimmer-1.5-30B-NVFP4");
    let m = ptx_weights::auto_detect_model(root).unwrap();
    assert!(m.features.muse_qat && m.features.dflash2);
    assert_eq!(m.tensor_bytes, 17_401_086_400);
    assert_eq!((m.global_kv_heads, m.sliding_kv_heads), (26, 78));
    assert_eq!(m.max_position_embeddings, Some(1048576));
    ptx_weights::validate_muse_assistant(
        &root.with_file_name("Muse-Glimmer-1.5-30B-NVFP4-assistant"),
    )
    .unwrap();
}
