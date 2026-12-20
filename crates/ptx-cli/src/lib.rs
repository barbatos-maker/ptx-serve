mod config;
mod plan;
pub use config::*;
pub use plan::plan;
pub mod inkling2_backend;
pub mod muse_glimmer_backend;
pub mod qwen4_backend;
mod worker;

use ptx_ffi::inkling2::loader;
use ptx_http::{
    ControlPlane, Ct211Telemetry, LoadedModelInfo, MockBackend, ModelFamily, bind,
};
use ptx_kv::BLOCK_TOKENS;
use ptx_weights::{Checkpoint, Format};
use clap::{Parser, Subcommand};
use inkling2_backend::InklingBackend;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    error::Error,
    io,
    net::SocketAddr,
    path::{Path, PathBuf},
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    time::timeout,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Parser)]
#[command(version, about = "ptx-serve control plane")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    /// Serve OpenAI chat completions and the CT211 lifecycle API.
    Serve(Serve),
    /// Print CT211 capacity and precision estimates without initializing CUDA.
    Plan(Serve),
    /// Validate headers and print a JSON summary without reading model payloads.
    Inspect { model_path: PathBuf },
    /// Query /v1/engine/state.
    Status {
        #[arg(long, alias = "bind", default_value = "127.0.0.1:8000")]
        addr: SocketAddr,
    },
}

impl Serve {
    async fn serve(self) -> Result<()> {
        let (c, profile) = self.resolve(false)?;
        let addr = SocketAddr::new(c.host, c.port);
        let (app, model) = match c.engine {
            EngineKind::Mock => {
                let model = (c.model_path.is_some() || c.served_model_name.is_some()).then(|| {
                    LoadedModelInfo {
                        id: c.served_model_name.unwrap_or_else(|| "mock".into()),
                        path: c.model_path.unwrap_or_else(|| "/mock".into()),
                        family: ModelFamily::Inkling2,
                        quant: "mock".into(),
                        revision_sha256: "0".repeat(64),
                    }
                });
                (ControlPlane::new(MockBackend, Ct211Telemetry), model)
            }
            EngineKind::Inkling2 => {
                if c.tp_size != 2
                    || c.kv.block_tokens != BLOCK_TOKENS
                    || c.cpu_offload_layers != 0
                    || c.hot_expert_cache_mb != 0
                    || c.max_num_seqs > 8
                    || !matches!(c.weight_dtype, WeightDtype::Auto | WeightDtype::Nvfp4)
                    || !matches!(c.draft_quantization, WeightDtype::Auto | WeightDtype::Bf16)
                    || c.draft_kv_cache_dtype != ptx_kv::KvDtype::Bf16
                    || c.spec_method == SpecMode::Mtp
                    || c.num_speculative_tokens > 8
                {
                    return Err("unsupported native Inkling settings (TP2, 16-token blocks, NVFP4 target, BF16 draft, DFlash2 or off, no CPU offload). Use plan for other layouts".into());
                }
                let profile = profile.as_ref().ok_or("missing model profile")?;
                let blocks = plan::capacity(&c, profile)?.max_blocks();
                if blocks == 0 {
                    return Err("insufficient VRAM budget for the target and KV".into());
                }
                let mut config = c.config();
                config.kv_blocks = config.kv_blocks.min(blocks);
                let mut path = c
                    .model_path
                    .ok_or("--model-path is required for inkling2")?;
                if path.is_file() {
                    path.pop();
                }
                let model = LoadedModelInfo {
                    id: c
                        .served_model_name
                        .unwrap_or_else(|| "Inkling-2-Mini".into()),
                    revision_sha256: manifest_revision(&path).await?,
                    path,
                    family: ModelFamily::Inkling2,
                    quant: format!("{:?}", profile.dominant_precision).to_ascii_uppercase(),
                };
                let backend = InklingBackend::configured(
                    config,
                    c.draft_path.unwrap_or_else(|| loader::DRAFT.into()),
                    c.spec_method == SpecMode::Dflash2,
                    c.enable_cudagraph,
                    c.num_speculative_tokens as usize,
                    c.max_num_batched_tokens as usize,
                )?;
                (ControlPlane::new(backend, Ct211Telemetry), Some(model))
            }
            EngineKind::Qwen4 => {
                let backend = qwen4_backend::Qwen4Backend::configured(&c)?;
                let mut path = c.model_path.ok_or("missing Qwen4 path")?;
                if path.is_file() {
                    path.pop();
                }
                let model = LoadedModelInfo {
                    id: c
                        .served_model_name
                        .unwrap_or_else(|| "Qwen4-35B-A3B".into()),
                    revision_sha256: manifest_revision(&path).await?,
                    path,
                    family: ModelFamily::Qwen4,
                    quant: "NVFP4".into(),
                };
                (ControlPlane::new(backend, Ct211Telemetry), Some(model))
            }
            EngineKind::MuseGlimmer => {
                let profile = profile.as_ref().ok_or("missing Muse-Glimmer profile")?;
                if plan::capacity(&c, profile)?.full_length_sequences() < c.max_num_seqs as usize {
                    return Err("insufficient VRAM budget for Muse-Glimmer weights and KV".into());
                }
                let backend = muse_glimmer_backend::MuseGlimmerBackend::configured(&c)?;
                let mut path = c.model_path.ok_or("missing Muse-Glimmer path")?;
                if path.is_file() {
                    path.pop();
                }
                let model = LoadedModelInfo {
                    id: c.served_model_name.unwrap_or_else(|| {
                        if profile.features.muse_qat {
                            "Muse-Glimmer-1.5-30B-NVFP4"
                        } else {
                            "Muse-Glimmer-NVFP4"
                        }
                        .into()
                    }),
                    revision_sha256: manifest_revision(&path).await?,
                    path,
                    family: ModelFamily::MuseGlimmer,
                    quant: if profile.features.muse_qat {
                        "W4A16_NVFP4/NVFP4"
                    } else {
                        "NVFP4/MXFP8/BF16"
                    }
                    .into(),
                };
                (ControlPlane::new(backend, Ct211Telemetry), Some(model))
            }
            _ => {
                let family = profile
                    .as_ref()
                    .map(|p| format!("{:?}", p.family))
                    .unwrap_or_default();
                return Err(format!("unsupported engine {family} for native generation in this build. Use plan to inspect the detected checkpoint").into());
            }
        };
        let app = app.with_sleep_policy(c.enable_sleep_mode, u64::from(c.max_sleep_ram_gb) * 1024);
        let listener = bind(addr)?;
        if let Some(model) = model {
            app.load_model(model).await?;
        }
        eprintln!(
            "ptx-serve {:?} listening on {} ({:?})",
            c.engine,
            listener.local_addr()?,
            app.snapshot().phase
        );
        app.serve(listener).await?;
        Ok(())
    }
}

// Identify the target manifest without reading the entire checkpoint twice.
async fn manifest_revision(path: &Path) -> Result<String> {
    let index = path.join("model.safetensors.index.json");
    let output = tokio::process::Command::new("sha256sum")
        .arg("--zero")
        .arg("--")
        .arg(&index)
        .output()
        .await?;
    if !output.status.success() {
        return Err(format!(
            "cannot read checkpoint manifest {}: {}",
            index.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    Ok(std::str::from_utf8(output.stdout.get(..64).ok_or("missing manifest digest")?)?.to_owned())
}

fn inspect(path: &Path) -> Result<Value> {
    let model = Checkpoint::open(path)?;
    let mut counts = BTreeMap::<&str, usize>::new();
    let mut total = 0u64;
    for tensor in model.tensors().values() {
        *counts.entry(&tensor.dtype).or_default() += 1;
        total = total
            .checked_add(tensor.bytes as u64)
            .ok_or("checkpoint size overflow")?;
    }
    let metadata = model
        .metadata()
        .iter()
        .filter(|(key, _)| {
            model.format() == Format::Safetensors
                || key.starts_with("general.")
                || key.starts_with("split.")
                || key.ends_with(".block_count")
                || key.ends_with(".expert_count")
                || key.ends_with(".moe_latent_size")
                || key.ends_with(".context_length")
        })
        .collect::<BTreeMap<_, _>>();
    Ok(json!({
        "format":model.format(),"tensor_count":model.tensors().len(),
        "tensor_bytes":total,"dtypes":counts,"metadata":metadata,
        "shard_count":model.shards().len(),"shards":model.shards().collect::<Vec<_>>()
    }))
}

async fn status(addr: SocketAddr) -> Result<Value> {
    let mut conn = TcpStream::connect(addr).await?;
    conn.write_all(
        format!("GET /v1/engine/state HTTP/1.0\r\nHost: {addr}\r\nConnection: close\r\n\r\n")
            .as_bytes(),
    )
    .await?;
    const MAX_RESPONSE: u64 = 4 * 1024 * 1024;
    let mut response = String::new();
    conn.take(MAX_RESPONSE + 1)
        .read_to_string(&mut response)
        .await?;
    if response.len() as u64 > MAX_RESPONSE {
        return Err("state response too large".into());
    }
    let (headers, body) = response
        .split_once("\r\n\r\n")
        .ok_or("malformed HTTP response")?;
    let status = headers.lines().next().ok_or("missing HTTP status")?;
    if status.split_whitespace().nth(1) != Some("200") {
        return Err(format!("{status}: {body}").into());
    }
    Ok(serde_json::from_str(body)?)
}

#[tokio::main(flavor = "current_thread")]
pub async fn run() -> Result<()> {
    let result = match Cli::parse().command {
        Command::Serve(options) => return options.serve().await,
        Command::Plan(options) => {
            let (config, profile) = options.resolve(true)?;
            plan(&config, &profile.ok_or("--model-path is required")?)?
        }
        Command::Inspect { model_path } => inspect(&model_path)?,
        Command::Status { addr } => timeout(Duration::from_secs(6), status(addr)).await??,
    };
    serde_json::to_writer_pretty(io::stdout().lock(), &result)?;
    println!();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inkling(args: &[&str]) -> ResolvedConfig {
        let cli = Cli::try_parse_from(
            [
                "ptx-serve",
                "serve",
                "--engine",
                "inkling2",
                "--model-path",
                "/target",
            ]
            .into_iter()
            .chain(args.iter().copied()),
        )
        .unwrap();
        let Command::Serve(options) = cli.command else {
            unreachable!()
        };
        options.merged().unwrap().resolve(None).unwrap()
    }

    #[test]
    fn inkling_defaults_and_overrides() {
        let opts = inkling(&[]);
        assert_eq!(opts.spec_method, SpecMode::Dflash2);
        assert_eq!(opts.config().kv, ptx_ffi::inkling2::DEFAULT_KV);
        let custom = inkling(&[
            "--k-cache-dtype",
            "int8",
            "--v-cache-dtype",
            "int4",
            "--k-cache-group-size",
            "128",
            "--v-cache-group-size",
            "16",
        ])
        .config()
        .kv;
        assert_eq!(custom.k_dtype, ptx_kv::KvDtype::Int8);
        assert_eq!(custom.v_dtype, ptx_kv::KvDtype::Int4);
        assert_eq!((custom.k_group_size, custom.v_group_size), (128, 16));
        assert_eq!(
            opts.draft_path.as_deref().unwrap(),
            Path::new(loader::DRAFT)
        );
        assert_eq!(opts.config().max_model_len, 500000);
        assert_eq!(opts.config().kv_blocks, 31250);
        assert_eq!(opts.config().host_l2_bytes, 12 << 30);
        let opts = inkling(&[
            "--draft-path",
            "/draft",
            "--spec-mode",
            "off",
            "--max-model-len",
            "4096",
            "--kv-blocks",
            "128",
            "--host-l2-gb",
            "0",
            "--served-model-name",
            "test",
        ]);
        assert_eq!(opts.spec_method, SpecMode::Off);
        assert_eq!(opts.draft_path.as_deref().unwrap(), Path::new("/draft"));
        assert_eq!(opts.served_model_name.as_deref(), Some("test"));
        assert_eq!(opts.config().max_model_len, 4096);
        assert_eq!(opts.config().kv_blocks, 128);
        assert_eq!(opts.config().host_l2_bytes, 0);
    }
}
