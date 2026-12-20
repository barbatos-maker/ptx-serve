use ptx_weights::{Checkpoint, GgmlType, Metadata, WeightError};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = PathBuf::from("/data/barbatos-serve/fixtures").join(format!(
            "weights-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, bytes).unwrap();
        path
    }
    fn safe(&self, json: &str, data: &[u8]) -> PathBuf {
        self.safe_part("model.safetensors", json, data)
    }
    fn safe_part(&self, name: &str, json: &str, data: &[u8]) -> PathBuf {
        self.write(
            name,
            &[
                &(json.len() as u64).to_le_bytes()[..],
                json.as_bytes(),
                data,
            ]
            .concat(),
        )
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn mapped_and_anonymous_lifetimes() {
    let dir = Fixture::new();
    let path=dir.safe(r#"{"__metadata__":{"format":"pt"},"ple":{"dtype":"U8","shape":[3],"data_offsets":[0,3]},"b":{"dtype":"BF16","shape":[],"data_offsets":[3,5]}}"#,b"abcde");
    let mut model = Checkpoint::open(path).unwrap();
    assert_eq!(model.data("ple").unwrap(), b"abc");
    model.madvise_dontneed("ple").unwrap();
    assert_eq!(model.data("ple").unwrap(), b"abc");
    assert!(matches!(
        model.load_anonymous_ram(&["ple", "b"], 4),
        Err(WeightError::Budget {
            requested: 5,
            limit: 4
        })
    ));
    assert!(model.load_anonymous_ram(&["bad"], 100).is_err());
    let ram = model.load_anonymous_ram(&["b", "ple"], 5).unwrap();
    drop(model);
    drop(dir);
    assert_eq!(ram.bytes(), 5);
    assert_eq!(ram.data("b").unwrap(), b"de");
    assert_eq!(ram.data("ple").unwrap(), b"abc");
}

#[test]
fn duplicate_ram_request_precedes_budget_check() {
    let dir = Fixture::new();
    let path = dir.safe(
        r#"{"ple":{"dtype":"U8","shape":[3],"data_offsets":[0,3]}}"#,
        b"abc",
    );
    let model = Checkpoint::open(path).unwrap();
    for limit in [0, 3, 5, 6, usize::MAX] {
        assert!(matches!(
            model.load_anonymous_ram(&["ple", "ple"], limit),
            Err(WeightError::Invalid(message)) if message == "duplicate RAM request: ple"
        ));
    }
}

#[test]
fn safetensors_keeps_late_metadata_and_per_shard_variations() {
    let dir = Fixture::new();
    dir.safe_part(
        "model-00001-of-00002.safetensors",
        r#"{"__metadata__":{"shared":"yes","part":"one"},"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
        &[1],
    );
    dir.safe_part(
        "model-00002-of-00002.safetensors",
        r#"{"b":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"__metadata__":{"format":"pt","shared":"yes","part":"two"}}"#,
        &[2],
    );
    let model = Checkpoint::open(&dir.0).unwrap();
    assert_eq!(model.tensors().len(), 2);
    assert_eq!(model.metadata()["format"], Metadata::Text("pt".into()));
    assert_eq!(model.metadata()["shared"], Metadata::Text("yes".into()));
    assert_eq!(model.metadata()["part"], Metadata::Text("one".into()));
    let mut shards = model.shards();
    assert!(shards.next().unwrap().metadata_overrides.is_empty());
    let overrides = &shards.next().unwrap().metadata_overrides;
    assert_eq!(overrides.len(), 1);
    assert_eq!(overrides["part"], Metadata::Text("two".into()));
}

#[test]
fn safetensors_rejects_corruption() {
    let dir = Fixture::new();
    for header in [
        r#"{"__metadata__":{},"__metadata__":{}}"#,
        r#"{"__metadata__":{"format":"pt","format":"tf"}}"#,
        r#"{"__metadata__":{"format":42}}"#,
    ] {
        assert!(Checkpoint::open(dir.safe(header, &[])).is_err(), "{header}");
    }
    for header in [
        r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#,
        r#"{"a":{"dtype":"F64","shape":[18446744073709551615],"data_offsets":[0,1]}}"#,
        r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#,
        r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"b":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
        r#"{"a":{"dtype":"U8","shape":[0],"data_offsets":[0,0]},"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
        r#"{"a":{"dtype":"bad","shape":[1],"data_offsets":[0,1]}}"#,
    ] {
        assert!(
            Checkpoint::open(dir.safe(header, &[0])).is_err(),
            "{header}"
        );
    }
    dir.write(
        "model.safetensors.index.json",
        br#"{"weight_map":{"x":"../other.safetensors"}}"#,
    );
    assert!(Checkpoint::open(&dir.0).is_err());
}

fn string(buf: &mut Vec<u8>, s: &str) {
    buf.extend((s.len() as u64).to_le_bytes());
    buf.extend(s.as_bytes());
}

fn gguf(name: &str, part: Option<u16>) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    b.extend(if part.is_some() { 3u64 } else { 1u64 }.to_le_bytes());
    string(&mut b, "general.alignment");
    b.extend(4u32.to_le_bytes());
    b.extend(64u32.to_le_bytes());
    if let Some(n) = part {
        for (k, v) in [("split.no", n), ("split.count", 2)] {
            string(&mut b, k);
            b.extend(2u32.to_le_bytes());
            b.extend(v.to_le_bytes());
        }
    }
    string(&mut b, name);
    b.extend(1u32.to_le_bytes());
    b.extend(32u64.to_le_bytes());
    b.extend(39u32.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    b.resize(b.len().next_multiple_of(64), 0);
    b.extend([7; 17]);
    b
}

#[test]
fn gguf_single_split_validation() {
    let dir = Fixture::new();
    let mut bytes = gguf("single", None);
    let model = Checkpoint::open(dir.write("single.gguf", &bytes)).unwrap();
    assert_eq!(model.data("single").unwrap(), [7; 17]);
    drop(model);
    bytes.pop();
    assert!(Checkpoint::open(dir.write("truncated.gguf", &bytes)).is_err());
    let second = dir.write("split-00002-of-00002.gguf", &gguf("b", Some(1)));
    assert!(Checkpoint::open(&second).is_err());
    let first = "split-00001-of-00002.gguf";
    dir.write(first, &gguf("b", Some(0)));
    assert!(Checkpoint::open(&second).is_err());
    dir.write(first, &gguf("a", Some(1)));
    assert!(Checkpoint::open(&second).is_err());
    dir.write(first, &gguf("a", Some(0)));
    let model = Checkpoint::open(second).unwrap();
    assert_eq!(model.tensor("a").unwrap().shard, 0);
    assert_eq!(model.tensor("b").unwrap().shard, 1);
    let ram = model.load_anonymous_ram(&["a", "b"], 34).unwrap();
    assert_eq!(ram.data("b").unwrap(), [7; 17]);
}

#[test]
fn ggml_block_geometry_and_checked_row_width() {
    for (id, expected) in [(0, 256), (1, 128), (30, 128), (8, 68), (39, 34)] {
        assert_eq!(
            GgmlType::try_from(id)
                .unwrap()
                .tensor_bytes(&[32, 2])
                .unwrap(),
            expected
        );
    }
    assert_eq!(GgmlType::Q4_K.tensor_bytes(&[256]).unwrap(), 144);
    assert!(GgmlType::MXFP4.tensor_bytes(&[16, 2]).is_err());
    assert!(GgmlType::F32.tensor_bytes(&[u64::MAX, 2]).is_err());
    assert!(GgmlType::try_from(99).is_err());
}

#[test]
fn duplicate_index_entries_are_not_silently_overwritten() {
    let dir = Fixture::new();
    dir.safe(
        r#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
        &[9],
    );
    dir.write(
        "model.safetensors.index.json",
        br#"{"weight_map":{"x":"other.safetensors","x":"model.safetensors"}}"#,
    );
    assert!(Checkpoint::open(&dir.0).is_err());
}

#[test]
fn precision_registry_and_generic_configs() {
    use ptx_weights::{
        ModelFamily,
        WeightPrecision::{self, *},
        auto_detect_model,
    };
    for (name, precision) in [
        ("bfloat16", Bf16),
        ("torch.float16", Fp16),
        ("FP8_E4M3", Fp8E4M3),
        ("F8_E5M2", Fp8E5M2),
        ("MXFP8", Mxfp8),
        ("NVFP4", Nvfp4),
        ("mxfp4", Mxfp4),
        ("int8-w8a8", Int8W8A8),
        ("W8A16", Int8W8A16),
        ("Q8_0", Int8Q8_0),
        ("AWQ", Int4Awq),
        ("GPTQ", Int4Gptq),
        ("Q4_0", Int4Q4_0),
        ("Q4_K_M", Int4Q4KM),
        ("UD-Q4_K_XL", Int4Q4KXL),
        ("mixed_precision", Mixed),
    ] {
        assert_eq!(WeightPrecision::classify(name), precision);
    }
    let dir = Fixture::new();
    let mut config = serde_json::json!({"model_type":"llama","torch_dtype":"float16","num_hidden_layers":1,"vocab_size":2048,"hidden_size":128,"num_attention_heads":4});
    let path = dir.write("config.json", config.to_string().as_bytes());
    let p = auto_detect_model(&path).unwrap();
    assert_eq!(
        (p.family, p.dominant_precision, p.head_dim),
        (ModelFamily::GenericDense, Fp16, 32)
    );
    config["num_local_experts"] = serde_json::json!(8);
    config["quantization_config"] = serde_json::json!({"quant_method":"gptq","bits":4});
    dir.write("config.json", config.to_string().as_bytes());
    dir.safe(
        r#"{"model.layers.0.mlp.qweight":{"dtype":"I32","shape":[1],"data_offsets":[0,4]}}"#,
        b"abcd",
    );
    let p = auto_detect_model(&dir.0).unwrap();
    assert_eq!(
        (p.family, p.dominant_precision),
        (ModelFamily::GenericMoe, Int4Gptq)
    );
}

#[test]
fn scale_headers_distinguish_microscaling_without_recipe_names() {
    use ptx_weights::{WeightPrecision::*, auto_detect_model};
    let dir = Fixture::new();
    dir.write("config.json",br#"{"model_type":"llama","vocab_size":32,"hidden_size":64,"num_attention_heads":2,"num_hidden_layers":3}"#);
    dir.safe(
        r#"{
        "model.layers.0.q.weight":{"dtype":"U8","shape":[16],"data_offsets":[0,16]},
        "model.layers.0.q.weight_scale":{"dtype":"F8_E8M0","shape":[1],"data_offsets":[16,17]},
        "model.layers.1.q.weight":{"dtype":"F8_E4M3","shape":[32],"data_offsets":[17,49]},
        "model.layers.1.q.weight_scale":{"dtype":"F8_E8M0","shape":[1],"data_offsets":[49,50]},
        "model.layers.2.q.weight":{"dtype":"U8","shape":[16],"data_offsets":[50,66]},
        "model.layers.2.q.weight_scale":{"dtype":"F8_E4M3","shape":[2],"data_offsets":[66,68]}
    }"#,
        &[0; 68],
    );
    let profile = auto_detect_model(&dir.0).unwrap();
    assert_eq!(
        profile
            .layer_precisions
            .values()
            .copied()
            .collect::<Vec<_>>(),
        [Mxfp4, Mxfp8, Nvfp4]
    );
    assert_eq!(profile.dominant_precision, Mxfp8);
}

#[test]
fn generic_gguf_dense_and_moe_use_header_geometry() {
    use ptx_weights::{ModelFamily, WeightPrecision, auto_detect_model};
    let dir = Fixture::new();
    for (experts, family) in [
        (0u32, ModelFamily::GenericDense),
        (8, ModelFamily::GenericMoe),
    ] {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(7u64.to_le_bytes());
        string(&mut bytes, "general.architecture");
        bytes.extend(8u32.to_le_bytes());
        string(&mut bytes, "llama");
        for (key, n) in [
            ("block_count", 1),
            ("embedding_length", 256),
            ("attention.head_count", 8),
            ("attention.head_count_kv", 2),
            ("expert_count", experts),
            ("vocab_size", 1024),
        ] {
            string(&mut bytes, &format!("llama.{key}"));
            bytes.extend(4u32.to_le_bytes());
            bytes.extend(n.to_le_bytes());
        }
        string(&mut bytes, "blk.0.ffn_up.weight");
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(256u64.to_le_bytes());
        bytes.extend(12u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(32) + 144, 0);
        let p = auto_detect_model(&dir.write("example-Q4_K_M.gguf", &bytes)).unwrap();
        assert_eq!(p.family, family);
        assert_eq!(p.dominant_precision, WeightPrecision::Int4Q4KM);
        assert_eq!((p.head_dim, p.global_kv_heads), (32, 2));
    }
}

#[test]
fn gguf_kv_head_arrays_respect_element_signedness() {
    use ptx_weights::auto_detect_model;
    let dir = Fixture::new();
    let detect = |element_type: u32, heads: [i32; 3]| {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes()); // Header-only checkpoint
        bytes.extend(6u64.to_le_bytes());
        string(&mut bytes, "general.architecture");
        bytes.extend(8u32.to_le_bytes());
        string(&mut bytes, "llama");
        for (key, n) in [
            ("block_count", 3u32),
            ("embedding_length", 256),
            ("attention.head_count", 8),
            ("vocab_size", 1024),
        ] {
            string(&mut bytes, &format!("llama.{key}"));
            bytes.extend(4u32.to_le_bytes());
            bytes.extend(n.to_le_bytes());
        }
        string(&mut bytes, "llama.attention.head_count_kv");
        bytes.extend(9u32.to_le_bytes()); // GGUF_TYPE_ARRAY
        bytes.extend(element_type.to_le_bytes());
        bytes.extend((heads.len() as u64).to_le_bytes());
        for n in heads {
            bytes.extend(n.to_le_bytes());
        }
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        auto_detect_model(&dir.write("heads.gguf", &bytes))
    };

    for element_type in [4, 5] {
        let p = detect(element_type, [2, 0, 1]).unwrap();
        assert_eq!((p.num_key_value_heads, p.global_kv_heads), (2, 3));
    }
    for negative in [-1, i32::MIN] {
        let err = detect(5, [2, negative, 0]).unwrap_err();
        assert!(matches!(err, WeightError::Invalid(msg) if msg == "invalid GGUF KV head array"));
    }
}

#[test]
fn muse_glimmer_sidecar_without_embedded_recipe() {
    use ptx_weights::{ModelFamily, WeightPrecision::*, auto_detect_model};
    let dir = Fixture::new();
    let config = dir.write("config.json", br#"{
        "architectures":["MuseGlimmerForConditionalGeneration"],
        "text_config":{"hidden_size":32,"vocab_size":1,"num_hidden_layers":1,"num_attention_heads":1}
    }"#);
    dir.write(
        "hf_quant_config.json",
        br#"{"quantization":{
        "quant_algo":"MIXED_PRECISION",
        "quantized_layers":{"lm_head":{"quant_algo":"MXFP8"}}
    }}"#,
    );
    dir.safe(
        r#"{
        "lm_head.weight":{"dtype":"F8_E4M3","shape":[1,32],"data_offsets":[0,32]},
        "lm_head.weight_scale_inv":{"dtype":"U8","shape":[1,1],"data_offsets":[32,33]}
    }"#,
        &[0; 33],
    );
    let p = auto_detect_model(&config).unwrap();
    assert_eq!(p.family, ModelFamily::MuseGlimmer);
    assert_eq!(p.quantization, Mixed);
    assert_eq!(p.precision_bytes, [(Mxfp8, 33)].into());
    dir.write(
        "hf_quant_config.json",
        br#"{"quantization":{
        "quant_algo":"MIXED_PRECISION",
        "quantized_layers":{"lm_head":{"quant_algo":"NVFP4","group_size":16}}
    }}"#,
    );
    assert!(
        auto_detect_model(&config)
            .unwrap_err()
            .to_string()
            .contains("lm_head.weight")
    );
    dir.write("config.json", br#"{
        "model_type":"muse_glimmer",
        "text_config":{"hidden_size":32,"vocab_size":1,"num_hidden_layers":1,"num_attention_heads":1},
        "quantization_config":{"quant_algo":"MIXED_PRECISION",
            "quantized_layers":{"lm_head":{"quant_algo":"MXFP8"}}}
    }"#);
    assert!(
        auto_detect_model(&config)
            .unwrap_err()
            .to_string()
            .contains("conflicting")
    );
    fs::remove_file(dir.0.join("hf_quant_config.json")).unwrap();
    let embedded = auto_detect_model(&config).unwrap();
    assert_eq!(embedded.family, p.family);
    assert_eq!(embedded.precision_bytes, p.precision_bytes);
    dir.write(
        "hf_quant_config.json",
        br#"{"quantization":{"quant_algo":"MIXED_PRECISION"}}"#,
    );
    assert!(auto_detect_model(&config).is_err());
    dir.write("hf_quant_config.json", b"[]");
    assert!(auto_detect_model(&config).is_err());
}
