//! Model discovery uses only validated headers and the adjacent HF configuration.
use super::*;
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, serde::Deserialize)]
pub enum WeightPrecision {
    Bf16,
    Fp16,
    Fp8E4M3,
    Fp8E5M2,
    Mxfp8,
    Nvfp4,
    Mxfp4,
    Int8W8A8,
    Int8W8A16,
    Int8Q8_0,
    Int4Awq,
    Int4Gptq,
    Int4Q4_0,
    Int4Q4KM,
    Int4Q4KXL,
    Mixed,
}

fn normalized(s: &str) -> String {
    s.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

impl WeightPrecision {
    /// Accept HF quantization algorithm names, native dtypes and GGUF presets.
    pub fn classify(name: &str) -> Self {
        use WeightPrecision::*;
        let s = normalized(name);
        if s.contains("q4kxl") {
            return Int4Q4KXL;
        }
        if s.contains("q4km") {
            return Int4Q4KM;
        }
        if s.contains("nvfp4") {
            return Nvfp4;
        }
        if s.contains("mxfp4") {
            return Mxfp4;
        }
        if s.contains("mxfp8") {
            return Mxfp8;
        }
        if s.contains("awq") {
            return Int4Awq;
        }
        if s.contains("gptq") {
            return Int4Gptq;
        }
        if s.contains("w8a8") {
            return Int8W8A8;
        }
        if s.contains("w8a16") {
            return Int8W8A16;
        }
        if s.contains("e5m2") {
            return Fp8E5M2;
        }
        if s.contains("e4m3") {
            return Fp8E4M3;
        }
        match s.as_str() {
            "bf16" | "bfloat16" | "torchbfloat16" => Bf16,
            "f16" | "fp16" | "float16" | "torchfloat16" | "half" => Fp16,
            "fp8" | "float8" | "f8" => Fp8E4M3,
            "int8" | "i8" | "u8" | "bitsandbytes8bit" => Int8W8A16,
            "q80" | "int8q80" => Int8Q8_0,
            "q40" | "int4q40" => Int4Q4_0,
            "q4k" => Int4Q4KM,
            _ => Mixed,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ModelFamily {
    Inkling2,
    Qwen4,
    NemoChonk,
    MuseGlimmer,
    GenericDense,
    GenericMoe,
}

#[derive(Debug, Default, Serialize)]
pub struct RuntimeFeatures {
    pub dflash2: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub muse_qat: bool,
    pub mtp: bool,
    pub ple: bool,
    pub cpu_offload: bool,
}

#[derive(Debug, Serialize)]
pub struct DetectedModelProfile {
    pub family: ModelFamily,
    pub format: Format,
    pub architecture: String,
    /// Export recipe. A mixed GGUF preset need not match its largest tensor type.
    pub quantization: WeightPrecision,
    /// Dominant by bytes of transformer weights, excluding host PLE tables.
    pub dominant_precision: WeightPrecision,
    pub layer_precisions: BTreeMap<usize, WeightPrecision>,
    /// Muse mixed-precision weights by checkpoint module (without `.weight`).
    /// A layer's dominant format cannot describe its individual Q/K/V projections.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub module_precisions: BTreeMap<String, WeightPrecision>,
    pub precision_bytes: BTreeMap<WeightPrecision, usize>,
    pub tensor_bytes: usize,
    pub ple_bytes: usize,
    /// Bytes by physical layer, excluding PLE tables.
    pub layer_bytes: BTreeMap<usize, usize>,
    /// Embedding rows may include padding. Token IDs use the unpadded bound.
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: Option<usize>,
    /// Repeated visits count separately. Recurrent-only layers have no KV.
    pub global_kv_heads: usize,
    pub sliding_kv_heads: usize,
    pub sliding_window: usize,
    /// (KV heads per visit, visit count) for heterogeneous GGUF models.
    pub global_head_counts: BTreeMap<usize, usize>,
    pub sliding_head_counts: BTreeMap<usize, usize>,
    pub features: RuntimeFeatures,
}

type Histogram = BTreeMap<WeightPrecision, usize>;
fn dominant(hist: &Histogram) -> WeightPrecision {
    hist.iter()
        .max_by_key(|(_, v)| *v)
        .map_or(WeightPrecision::Mixed, |(k, _)| *k)
}
fn layer_id(name: &str) -> Option<usize> {
    if name.starts_with("mtp.")
        || name.contains(".vision")
        || name.contains(".visual")
        || name.starts_with("vision.")
    {
        return None;
    }
    let mut parts = name.split('.');
    while let Some(key) = parts.next() {
        if matches!(key, "layers" | "blk" | "h" | "blocks") {
            return parts.next()?.parse().ok();
        }
    }
    None
}

fn algorithm(q: &Value) -> WeightPrecision {
    use WeightPrecision::*;
    if let Some(name) = q.as_str() {
        return WeightPrecision::classify(name);
    }
    for key in [
        "quant_algo",
        "quant_method",
        "quant_type",
        "format",
        "scheme",
        "dtype",
    ] {
        if let Some(name) = q[key].as_str() {
            let p = WeightPrecision::classify(name);
            if p != Mixed {
                return p;
            }
        }
    }
    let w = &q["weights"];
    match (w["type"].as_str(), w["num_bits"].as_u64()) {
        (Some("int"), Some(8)) if q["input_activations"]["num_bits"] == 8 => Int8W8A8,
        (Some("int"), Some(8)) => Int8W8A16,
        (Some("float"), Some(4)) if w["group_size"] == 16 => Nvfp4,
        (Some("float"), Some(4)) if w["group_size"] == 32 => Mxfp4,
        (Some("float"), Some(8)) if w["group_size"] == 32 => Mxfp8,
        (Some("float"), Some(8)) => Fp8E4M3,
        _ if q["load_in_8bit"] == true => Int8W8A16,
        _ => Mixed,
    }
}

fn tensor_precision(dtype: &str, recipe: WeightPrecision) -> WeightPrecision {
    use WeightPrecision::*;
    match (dtype, recipe) {
        ("Q4_K", Int4Q4KXL) => Int4Q4KXL,
        ("F8_E4M3" | "F8_E5M2" | "F8_E4M3FN", Mxfp8) => Mxfp8,
        (
            "I8" | "U8" | "I32" | "U32" | "I4" | "U4" | "F4" | "F4_E2M1",
            Nvfp4 | Mxfp4 | Int4Gptq | Int4Awq | Int8W8A8 | Int8W8A16 | Mxfp8,
        ) => recipe,
        _ => WeightPrecision::classify(dtype),
    }
}

fn gguf_config(model: &Checkpoint) -> Result<Value> {
    let meta = model.metadata();
    let Some(Metadata::Text(arch)) = meta.get("general.architecture") else {
        return Err(invalid("missing GGUF architecture"));
    };
    let num = |key: &str| {
        meta.get(&format!("{arch}.{key}"))
            .and_then(Metadata::as_u64)
    };
    let tokens = num("vocab_size").or_else(|| match meta.get("tokenizer.ggml.tokens") {
        Some(Metadata::Array { count, .. }) => Some(*count as u64),
        _ => model
            .tensor("token_embd.weight")
            .ok()?
            .shape
            .get(1)
            .copied(),
    });
    let mut config = serde_json::json!({
        "model_type":arch,"hidden_size":num("embedding_length"),"num_hidden_layers":num("block_count"),
        "vocab_size":tokens,"num_attention_heads":num("attention.head_count"),
        "num_key_value_heads":num("attention.head_count_kv"),"head_dim":num("attention.key_length"),
        "max_position_embeddings":num("context_length"),"num_experts":num("expert_count"),
        "sliding_window":num("attention.sliding_window"),
        "mtp_num_hidden_layers":num("nextn_predict_layers"),
    });
    let key = format!("{arch}.attention.head_count_kv");
    if let Some(Metadata::Array {
        element_type,
        count,
        ..
    }) = meta.get(&key)
    {
        if !matches!(element_type, 4 | 5) || Some(*count as u64) != num("block_count") {
            return Err(invalid("invalid GGUF KV head array"));
        }
        let heads = model
            .metadata_array_bytes(&key)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&bytes| {
                if *element_type == 5 {
                    u32::try_from(i32::from_le_bytes(bytes))
                        .map_err(|_| invalid("invalid GGUF KV head array"))
                } else {
                    Ok(u32::from_le_bytes(bytes))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        config["num_key_value_heads"] = heads.iter().max().copied().into();
        config["layer_kv_heads"] = heads.into();
    }
    Ok(config)
}

fn family(arch: &str, moe: bool) -> ModelFamily {
    let name = normalized(arch);
    if name.contains("inkling2") {
        ModelFamily::Inkling2
    } else if name.contains("qwen4") {
        ModelFamily::Qwen4
    } else if name.contains("nemochonk") {
        ModelFamily::NemoChonk
    } else if name.contains("museglimmer") {
        ModelFamily::MuseGlimmer
    } else if moe || name.contains("moe") || name.contains("mixtral") {
        ModelFamily::GenericMoe
    } else {
        ModelFamily::GenericDense
    }
}

// The RadixArk export stores the same ModelOpt map in two locations. Accept
// either one, but never silently mix the layout of two different exports.
fn muse_quantization(directory: &Path, embedded: &Value) -> Result<Value> {
    let path = directory.join("hf_quant_config.json");
    let q = if path.try_exists()? {
        let mut sidecar: Value = serde_json::from_reader(File::open(path)?)?;
        let q = sidecar
            .get_mut("quantization")
            .filter(|v| v.is_object())
            .ok_or_else(|| invalid("missing hf_quant_config.json quantization"))?
            .take();
        for key in ["quant_algo", "quantized_layers"] {
            if let Some(value) = embedded.get(key)
                && value != &q[key]
            {
                return Err(invalid(format!("conflicting Muse Glimmer {key}")));
            }
        }
        q
    } else {
        embedded.clone()
    };
    if q["quant_algo"] == "MIXED_PRECISION" {
        let layers = q["quantized_layers"]
            .as_object()
            .filter(|map| !map.is_empty())
            .ok_or_else(|| invalid("missing Muse Glimmer quantized_layers"))?;
        for (name, spec) in layers {
            match spec["quant_algo"].as_str() {
                Some("NVFP4" | "W4A16_NVFP4") if spec["group_size"] == 16 => {}
                Some("MXFP8") => {}
                _ => return Err(invalid(format!("unsupported quantization for {name}"))),
            }
        }
    }
    Ok(q)
}

fn validate_muse_qat(dir: &Path, q: &Value) -> Result<()> {
    let spec: Value = serde_json::from_reader(File::open(dir.join("qat_quantization_spec.json"))?)?;
    let kv = &spec["kv_cache"];
    if spec["schema_version"] != "muse_glimmer_1_5_qat_spec_v1"
        || spec["global_nope_layer_indices"]
            != serde_json::json!((3..52).step_by(4).collect::<Vec<_>>())
        || spec["sliding_window_layer_indices"]
            != serde_json::json!((0..52).filter(|i| i % 4 != 3).collect::<Vec<_>>())
        || kv["format"] != "nvfp4"
        || kv["block_size"] != 16
        || kv["block_scale_format"] != "fp8_e4m3fn"
        || !kv["global_scale"]
            .as_str()
            .is_some_and(|s| s.starts_with("unit (1.0 fixed"))
    {
        return Err(invalid("incompatible Muse 1.5 QAT KV specification"));
    }
    let map = &q["quantized_layers"];
    let expect = |name: &str, algo: &str| -> Result<()> {
        if map[name]["quant_algo"] != algo {
            return Err(invalid(format!("expected {algo} for {name}")));
        }
        Ok(())
    };
    expect("lm_head", "W4A16_NVFP4")?;
    for i in 0..52 {
        for n in ["q", "k", "v", "gate", "o"] {
            expect(
                &format!("model.language_model.layers.{i}.self_attn.{n}_proj"),
                "W4A16_NVFP4",
            )?;
        }
        for n in ["gate", "up", "down"] {
            expect(
                &format!("model.language_model.layers.{i}.mlp.{n}_proj"),
                "NVFP4",
            )?;
        }
    }
    Ok(())
}

pub fn validate_muse_assistant(path: &Path) -> Result<()> {
    let c: Value = serde_json::from_reader(File::open(path.join("config.json"))?)?;
    let q = muse_quantization(path, &c["quantization_config"])?;
    if c["architectures"][0] != "DFlash2DraftModel"
        || c["model_type"] != "qwen3"
        || c["dflash_config"]
            != serde_json::json!({"block_size":16,"mask_token_id":201818,
          "target_layer_ids":[1,13,25,37,49],"conv_kernel_size":2,"conv_group_size":16,
          "selector_rank":256,"selector_top_k":16})
        || c["is_causal"] != false
        || c["use_sliding_window"] != true
        || c["sliding_window"] != 2048
        || c["num_target_layers"] != 52
        || c["num_hidden_layers"] != 5
        || c["hidden_size"] != 6656
        || c["intermediate_size"] != 19968
        || c["num_attention_heads"] != 32
        || c["num_key_value_heads"] != 8
        || c["head_dim"] != 128
        || c["vocab_size"] != 202048
        || c["max_position_embeddings"] != 1048576
        || c["rope_parameters"]["rope_theta"].as_f64() != Some(500000.)
        || c["rms_norm_eps"] != 1e-5
        || c["layer_types"] != serde_json::json!(vec!["sliding_attention"; 5])
        || q["quant_algo"] != "W4A16_NVFP4"
        || q["group_size"] != 16
    {
        return Err(invalid("expected Muse 1.5 W4A16 DFlash2-16 assistant"));
    }
    Ok(())
}

fn muse_precision(module: &str, field: &str, q: &Value, dtype: &str) -> Result<WeightPrecision> {
    use WeightPrecision::*;
    // Only the lookup key changes. Keep original tensor names for the
    // index, headers and caller. The MLP's gate_proj needs no translation.
    let key = module
        .replacen("model.language_model.", "model.", 1)
        .replace(".self_attn.gate_proj", ".self_attn.output_gate_proj");
    let precision = match q["quantized_layers"]
        .get(module)
        .or_else(|| q["quantized_layers"].get(key))
    {
        Some(spec) => algorithm(spec),
        // v_proj and all norms are outside the quantization map.
        None => WeightPrecision::classify(dtype),
    };
    if field == "weight"
        && !matches!(
            (precision, dtype),
            (Nvfp4, "U8") | (Mxfp8, "F8_E4M3" | "F8_E4M3FN") | (Bf16, "BF16")
        )
    {
        return Err(invalid(format!(
            "Muse Glimmer quantization disagrees with {module}.weight ({dtype})"
        )));
    }
    Ok(precision)
}

fn recipe(model: Option<&Checkpoint>, q: &Value) -> WeightPrecision {
    if let Some(m) = model.filter(|m| m.format() == Format::GgufV3) {
        // Q4_K_M and Q4_K_XL are export presets, not distinct GGML type IDs.
        if let Some(name) = m.shards().next().and_then(|s| s.path.file_name()) {
            let preset = WeightPrecision::classify(&name.to_string_lossy());
            if preset != WeightPrecision::Mixed {
                return preset;
            }
        }
        return match m
            .metadata()
            .get("general.file_type")
            .and_then(Metadata::as_u64)
        {
            Some(2) => WeightPrecision::Int4Q4_0,
            Some(7) => WeightPrecision::Int8Q8_0,
            Some(15) => WeightPrecision::Int4Q4KM,
            _ => WeightPrecision::Mixed,
        };
    }
    let hint = algorithm(q);
    if hint == WeightPrecision::Mixed
        && let Some(groups) = q["config_groups"].as_object()
        && groups.len() == 1
    {
        return algorithm(groups.values().next().unwrap());
    }
    hint
}

fn precision_hint(
    m: &Checkpoint,
    name: &str,
    t: &TensorInfo,
    q: &Value,
    recipe: WeightPrecision,
) -> WeightPrecision {
    if let Some(overrides) = q["quantized_layers"].as_object() {
        let mut prefix = name;
        loop {
            if let Some(spec) = overrides.get(prefix) {
                return algorithm(spec);
            }
            let Some((parent, _)) = prefix.rsplit_once('.') else {
                break;
            };
            prefix = parent;
        }
    }
    // An E8M0 scale is the distinguishing header marker for MX formats.
    if name.ends_with("weight") && m.format() == Format::Safetensors {
        let scale = m
            .tensors()
            .get(&format!("{name}_scale"))
            .or_else(|| m.tensors().get(&format!("{name}_scale_inv")));
        match (t.dtype.as_str(), scale.map(|s| s.dtype.as_str())) {
            ("F8_E4M3" | "F8_E4M3FN" | "F8_E5M2", Some("F8_E8M0")) => {
                return WeightPrecision::Mxfp8;
            }
            ("U8" | "F4" | "F4_E2M1", Some("F8_E8M0")) => return WeightPrecision::Mxfp4,
            ("U8" | "F4" | "F4_E2M1", Some("F8_E4M3" | "F8_E4M3FN")) => {
                return WeightPrecision::Nvfp4;
            }
            _ => {}
        }
    }
    recipe
}

#[derive(Default)]
struct Inventory {
    precision_bytes: Histogram,
    module_precisions: BTreeMap<String, WeightPrecision>,
    core: Histogram,
    layers: BTreeMap<usize, Histogram>,
    layer_bytes: BTreeMap<usize, usize>,
    tensor_bytes: usize,
    ple_bytes: usize,
    moe: bool,
    mtp: bool,
    embedding: Option<(usize, usize)>,
}

fn inventory(m: &Checkpoint, q: &Value, recipe: WeightPrecision, muse: bool) -> Result<Inventory> {
    let mut stats = Inventory::default();
    for (name, t) in m.tensors() {
        stats.moe |= name.contains(".experts.") || name.contains("_exps.");
        stats.mtp |= name.starts_with("mtp.");
        if m.format() == Format::Safetensors
            && (name.ends_with("embed_tokens.weight")
                || name.ends_with("embed.weight")
                || name.ends_with("wte.weight"))
            && t.shape.len() == 2
        {
            stats.embedding = Some((t.shape[0] as usize, t.shape[1] as usize));
        }
        let precision = if muse
            && q["quant_algo"] == "MIXED_PRECISION"
            && let Some((module, field)) = name.rsplit_once('.')
        {
            // Charge all auxiliary scales to the module's format. A U8 may
            // be an MXFP8 exponent or a packed pair of NVFP4 values.
            let precision = muse_precision(module, field, q, &t.dtype)?;
            if field == "weight" {
                stats.module_precisions.insert(module.to_owned(), precision);
            }
            precision
        } else {
            tensor_precision(&t.dtype, precision_hint(m, name, t, q, recipe))
        };
        stats.tensor_bytes = stats
            .tensor_bytes
            .checked_add(t.bytes)
            .ok_or_else(overflow)?;
        *stats.precision_bytes.entry(precision).or_default() += t.bytes;
        if name.contains(".ple.ple_embedding.") || name.contains(".ngram_embedding.") {
            stats.ple_bytes += t.bytes;
            continue;
        }
        if let Some(i) = layer_id(name) {
            *stats.layer_bytes.entry(i).or_default() += t.bytes;
            *stats
                .layers
                .entry(i)
                .or_default()
                .entry(precision)
                .or_default() += t.bytes;
            *stats.core.entry(precision).or_default() += t.bytes;
        }
    }
    Ok(stats)
}

fn config_path(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join("config.json")
    } else {
        path.with_file_name("config.json")
    }
}

/// Accept a directory, shard, index, GGUF part or a standalone HF config.
/// A config without weights has a zero byte count and no measured histogram.
pub fn auto_detect_model(path: &Path) -> Result<DetectedModelProfile> {
    let config_file = config_path(path);
    let directory = config_file
        .parent()
        .ok_or_else(|| invalid("missing model directory"))?;
    let directory = if directory.as_os_str().is_empty() {
        Path::new(".")
    } else {
        directory
    };
    let source = if path == config_file { directory } else { path };
    let config_only = source.is_dir()
        && config_file.is_file()
        && !source.join("model.safetensors.index.json").try_exists()?
        && !fs::read_dir(source)?.any(|f| {
            f.is_ok_and(|f| {
                matches!(
                    f.path().extension().and_then(|s| s.to_str()),
                    Some("gguf" | "safetensors")
                )
            })
        });
    let model = if config_only {
        None
    } else {
        Some(Checkpoint::open(source)?)
    };
    let format = model
        .as_ref()
        .map_or(Format::Safetensors, Checkpoint::format);
    let config: Value = match model.as_ref() {
        Some(m) if format == Format::GgufV3 => gguf_config(m)?,
        _ if config_file.try_exists()? => serde_json::from_reader(File::open(&config_file)?)?,
        Some(m) => serde_json::to_value(m.metadata())?,
        None => return Err(invalid("no model configuration")),
    };
    let text = config
        .get("text_config")
        .filter(|c| c.is_object())
        .unwrap_or(&config);
    let num = |key: &str| {
        let value = text.get(key).unwrap_or(&config[key]);
        value
            .as_u64()
            .or_else(|| value.as_str()?.parse().ok())
            .map(|n| n as usize)
    };
    let arch = config["model_type"]
        .as_str()
        .or_else(|| config["architectures"][0].as_str())
        .or_else(|| text["model_type"].as_str())
        .unwrap_or("unknown");
    let moe = ["num_experts", "n_routed_experts", "num_local_experts"]
        .iter()
        .any(|k| num(k).unwrap_or(0) > 0);
    let q = config
        .get("quantization_config")
        .or_else(|| text.get("quantization_config"))
        .or_else(|| config.get("compression_config"))
        .unwrap_or(&Value::Null);
    let architecture = format!("{arch} {}", config["architectures"]);
    let muse = family(&architecture, moe) == ModelFamily::MuseGlimmer;
    let sidecar;
    let q = if muse {
        sidecar = muse_quantization(directory, q)?;
        &sidecar
    } else {
        q
    };

    let muse_qat = muse
        && num("max_position_embeddings") == Some(1_048_576)
        && q["quantized_layers"]["model.language_model.embed_tokens"]["quant_algo"]
            == "W4A16_NVFP4";
    if muse_qat && (!config_only || directory.join("qat_quantization_spec.json").is_file()) {
        validate_muse_qat(directory, q)?;
    }
    let mut recipe = recipe(model.as_ref(), q);
    let Inventory {
        precision_bytes,
        module_precisions,
        core,
        layers,
        layer_bytes,
        tensor_bytes,
        ple_bytes,
        moe: has_experts,
        mtp: has_mtp,
        embedding,
    } = model
        .as_ref()
        .map(|m| inventory(m, q, recipe, muse))
        .transpose()?
        .unwrap_or_default();
    let mtp = has_mtp
        || config["mtp_config"].is_object()
        || text["mtp"].is_object()
        || num("mtp_num_hidden_layers").unwrap_or(0) > 0
        || num("num_nextn_predict_layers").unwrap_or(0) > 0
        || directory.join("mtp.safetensors").is_file();
    let family = family(&architecture, moe || has_experts);
    let hidden_size = num("hidden_size")
        .or_else(|| num("n_embd"))
        .or_else(|| embedding.map(|e| e.1))
        .unwrap_or_default();
    let vocab_size = num("vocab_size")
        .or_else(|| embedding.map(|e| e.0))
        .unwrap_or_default();
    let num_hidden_layers = num("num_hidden_layers")
        .or_else(|| num("n_layer"))
        .or_else(|| layers.keys().next_back()?.checked_add(1))
        .unwrap_or_default();
    let num_attention_heads = num("num_attention_heads")
        .or_else(|| num("n_head"))
        .unwrap_or_default();
    let num_key_value_heads = num("num_key_value_heads")
        .or_else(|| num("num_kv_heads"))
        .unwrap_or(num_attention_heads);
    let head_dim = num("head_dim")
        .or_else(|| hidden_size.checked_div(num_attention_heads))
        .unwrap_or_default();
    if num_hidden_layers == 0
        || num_hidden_layers > 100_000
        || hidden_size == 0
        || vocab_size == 0
        || num_attention_heads == 0
        || num_key_value_heads == 0
        || head_dim == 0
        || (num("head_dim").is_none() && !hidden_size.is_multiple_of(num_attention_heads))
        || num("unpadded_vocab_size").is_some_and(|n| n == 0 || n > vocab_size)
    {
        return Err(invalid(
            "missing or invalid model geometry (config.json or GGUF metadata required)",
        ));
    }
    let sliding_window = num("sliding_window_size")
        .or_else(|| num("sliding_window"))
        .unwrap_or_default();
    let mut global_head_counts = BTreeMap::new();
    let mut sliding_head_counts = BTreeMap::new();
    let mut global_kv_heads = 0usize;
    let mut sliding_kv_heads = 0usize;
    let loops = &text["loop_config"];
    let start = loops["core_start"].as_u64().unwrap_or_default();
    let end = loops["core_end"].as_u64().unwrap_or_default();
    for i in 0..num_hidden_layers {
        let ty = text["layer_types"][i].as_str();
        if matches!(ty, Some("linear_attention" | "mamba" | "ssm" | "recurrent")) {
            continue;
        }
        let visits = if (start..end).contains(&(i as u64)) {
            loops["num_passes"].as_u64().unwrap_or(1) as usize
        } else {
            1
        };
        let local = sliding_window > 0
            && (ty == Some("sliding_attention")
                || text["local_layer_ids"]
                    .as_array()
                    .map_or(ty.is_none(), |a| a.contains(&Value::from(i))));
        let heads = text["layer_kv_heads"][i]
            .as_u64()
            .map(|n| n as usize)
            .unwrap_or(num_key_value_heads);
        if heads == 0 {
            continue;
        }
        let (count, hist) = if local {
            (&mut sliding_kv_heads, &mut sliding_head_counts)
        } else {
            (&mut global_kv_heads, &mut global_head_counts)
        };
        *hist.entry(heads).or_insert(0) += visits;
        *count = count
            .checked_add(heads.checked_mul(visits).ok_or_else(overflow)?)
            .ok_or_else(overflow)?;
    }
    let mut dominant_precision = dominant(if core.is_empty() {
        &precision_bytes
    } else {
        &core
    });
    if dominant_precision == WeightPrecision::Mixed && core.is_empty() {
        dominant_precision = recipe;
        if recipe == WeightPrecision::Mixed {
            dominant_precision = WeightPrecision::classify(
                text["torch_dtype"]
                    .as_str()
                    .or_else(|| text["dtype"].as_str())
                    .unwrap_or(""),
            );
        }
    }
    if recipe == WeightPrecision::Mixed && q["quant_algo"] != "MIXED_PRECISION" {
        recipe = dominant_precision
    }
    let layer_precisions = layers
        .iter()
        .map(|(&id, hist)| (id, dominant(hist)))
        .collect();
    Ok(DetectedModelProfile {
        family,
        format,
        architecture: arch.into(),
        quantization: recipe,
        dominant_precision,
        layer_precisions,
        module_precisions,
        precision_bytes,
        layer_bytes,
        tensor_bytes,
        ple_bytes,
        vocab_size,
        unpadded_vocab_size: num("unpadded_vocab_size").unwrap_or(vocab_size),
        hidden_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        global_kv_heads,
        sliding_kv_heads,
        sliding_window,
        sliding_head_counts,
        global_head_counts,
        max_position_embeddings: num("max_position_embeddings")
            .or_else(|| num("model_max_length"))
            .or_else(|| num("n_positions")),
        features: RuntimeFeatures {
            muse_qat,
            dflash2: muse_qat
                || matches!(family, ModelFamily::Inkling2 | ModelFamily::Qwen4)
                || config["dflash_config"].is_object(),
            mtp,
            ple: ple_bytes > 0
                || text["ple_layer_ids"]
                    .as_array()
                    .is_some_and(|ids| !ids.is_empty()),
            cpu_offload: true,
        },
    })
}
