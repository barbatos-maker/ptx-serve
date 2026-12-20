//! Muse-Glimmer TP2. Both streaming paths prefill once and stop on the
//! current token when the receiver closes. Only the worker touches CUDA.
use crate::{
    EngineKind, ResolvedConfig, SpecMode, WeightDtype,
    inkling2_backend::structured::JsonConstraint,
    worker::{self, Events, NativeModel, Output, Worker},
};
use ptx_ffi::muse_glimmer::{Config, Engine, Result, Sampling};
use ptx_http::{
    BackendOutput, BackendResult, ChatRequest, InferenceBackend, LoadedModelInfo, LogitsProcessor,
    ModelFamily, TokenUsage,
};
use ptx_text::muse_glimmer::*;
use futures_util::future::BoxFuture;
use serde_json::{Value, json};

const UNLOADED: &str = "no Muse-Glimmer model loaded";

pub struct MuseGlimmerBackend {
    worker: Worker<Model>,
    config: Config,
    draft: Option<std::path::PathBuf>,
    max_prompt: usize,
}

struct Model {
    engine: Engine,
    dflash: bool,
    tok: MuseGlimmerTokenizer,
    grammar: Option<llguidance::ParserFactory>,
    context: usize,
    max_prompt: usize,
}

impl MuseGlimmerBackend {
    pub fn configured(c: &ResolvedConfig) -> crate::Result<Self> {
        c.validate(None)?;
        if c.engine != EngineKind::MuseGlimmer
            || c.tp_size != 2
            || c.cpu_offload_layers != 0
            || c.hot_expert_cache_mb != 0
            || c.enable_prefix_caching
            || c.ple_mmap_drop
            || !matches!(c.weight_dtype, WeightDtype::Auto | WeightDtype::Nvfp4)
        {
            return Err("Muse-Glimmer requires TP2 and native mixed NVFP4 weights without prefix caching, PLE or CPU offload".into());
        }
        c.kv.validate(128)?;
        Ok(Self {
            worker: Worker::new("MuseGlimmer")?,
            draft: c
                .draft_path
                .clone()
                .filter(|_| c.spec_method == SpecMode::Dflash2),
            config: Config {
                max_model_len: c.muse_context(),
                max_batch: c.max_num_seqs as usize,
                kv: c.kv,
                graphs: c.enable_cudagraph,
            },
            max_prompt: c.max_num_batched_tokens as usize,
        })
    }
}

impl InferenceBackend for MuseGlimmerBackend {
    fn native_family(&self) -> Option<ModelFamily> {
        Some(ModelFamily::MuseGlimmer)
    }

    fn load(&self, model: LoadedModelInfo) -> BoxFuture<'_, BackendResult<()>> {
        let config = self.config;
        let draft = self.draft.clone();
        let max_prompt = self.max_prompt;
        self.worker.transition(move |slot| {
            if model.family != ModelFamily::MuseGlimmer {
                return Err("expected Muse-Glimmer".into());
            }
            *slot = None;
            let tok = MuseGlimmerTokenizer::load(&model.path)?;
            let engine = Engine::open_pair(config, &model.path, draft.as_deref())?;
            *slot = Some(Model {
                engine,
                dflash: draft.is_some(),
                tok,
                grammar: None,
                context: config.max_model_len,
                max_prompt,
            });
            Ok(())
        })
    }

    fn sleep(&self) -> BoxFuture<'_, BackendResult<()>> {
        self.worker.transition(|slot| {
            // Engine checks both GPUs and the cgroup after VMM teardown.
            // ControlPlane takes a second sample under the configured limit.
            slot.as_mut().ok_or(UNLOADED)?.engine.sleep(1)?;
            Ok(())
        })
    }

    fn wake_up(&self) -> BoxFuture<'_, BackendResult<()>> {
        self.worker
            .transition(|slot| slot.as_mut().ok_or(UNLOADED)?.engine.wake_up())
    }

    fn generate(&self, request: ChatRequest) -> BackendResult<BackendOutput> {
        self.worker.generate(request)
    }
}

fn template(req: &ChatRequest) -> Value {
    let mut input = worker::template(req);
    input["chat_template_kwargs"] = req.chat_template_kwargs.clone();
    input["reasoning_strength"] = req
        .reasoning_strength
        .as_ref()
        .map_or_else(|| req.reasoning_effort.clone(), |s| json!(s));
    input["response_format"] = req.response_format.clone();
    input["deferred_render_mode"] = json!(req.deferred_render_mode);
    for (dst, m) in input["messages"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .zip(&req.messages)
    {
        dst["recipient"] = json!(m.recipient);
        dst["end_turn"] = json!(m.end_turn);
        dst["timestamp"] = json!(m.timestamp);
        dst["render_timestamp"] = json!(m.render_timestamp);
    }
    if req.tool_choice == "none" {
        input["tools"] = Value::Null;
    }
    // ATEM serializes both fields even for a function with no arguments.
    if let Some(tools) = input["tools"].as_array_mut() {
        for (tool, t) in tools.iter_mut().zip(req.tools.iter().flatten()) {
            if t.kind.as_deref() == Some("namespace") {
                *tool = json!({"type":"namespace","name":t.name,"description":t.description,"tools":t.tools,"defer_loading":t.defer_loading});
                continue;
            }
            let f = &mut tool["function"];
            if let Some(v) = t.function.defer_loading {
                f["defer_loading"] = json!(v);
            }
            if f["description"].is_null() {
                f["description"] = json!("");
            }
            if f["parameters"].is_null() {
                f["parameters"] = json!({"type":"object","properties":{}});
            }
        }
    }
    input
}

struct Prepared {
    prompt: Vec<u32>,
    limit: usize,
    parser: MuseGlimmerStreamParser,
    sampler: Option<LogitsProcessor>,
    grammar: Option<JsonConstraint>,
}

// The ATEM parser's reasoning_ended() indicates a tool handoff. Scores and
// JSON masks instead belong to the body after "to=user<|message|>". Keep
// just the recipient suffix across BPE splits, never the reasoning body.
#[derive(Default)]
struct UserChannel {
    suffix: [u8; b"to=user".len()],
    active: bool,
}

impl UserChannel {
    fn observe(&mut self, id: u32, bytes: &[u8]) {
        if id >= TEXT_VOCAB_SIZE {
            self.active = id == MESSAGE && self.suffix == *b"to=user";
            self.suffix.fill(0);
        } else {
            for &b in bytes {
                self.suffix.rotate_left(1);
                *self.suffix.last_mut().unwrap() = b;
            }
        }
    }
}

impl NativeModel for Model {
    type Prepared = Prepared;

    fn prepare(&mut self, req: &ChatRequest) -> BackendResult<Prepared> {
        if req
            .messages
            .iter()
            .filter_map(|m| m.content.as_array())
            .flatten()
            .any(|v| {
                matches!(
                    v["type"].as_str(),
                    Some(
                        "image"
                            | "video"
                            | "input_image"
                            | "input_video"
                            | "image_url"
                            | "video_url"
                    )
                )
            })
        {
            return Err("Muse-Glimmer is running in language-only mode".into());
        }
        // generation_config.json changed from greedy to top-k/nucleus sampling in 1.5.
        let mut normalized = req.clone();
        if self.tok.is_v15() {
            if *normalized.temperature.get_or_insert(1.) > 0. {
                normalized.top_k.get_or_insert(64);
                normalized.top_p.get_or_insert(0.95);
            }
        } else {
            normalized.temperature.get_or_insert(0.);
        }
        let req = &normalized;
        let input = template(req);
        let prompt = MuseGlimmerChatRenderer::new(&self.tok)
            .render(&input)
            .map_err(|e| e.to_string())?;
        let parser =
            MuseGlimmerStreamParser::for_tokenizer(&self.tok, &input).map_err(|e| e.to_string())?;
        if prompt.len() > self.max_prompt {
            return Err("prompt exceeds max-num-batched-tokens".into());
        }
        let room = self.context.saturating_sub(prompt.len());
        let limit = req.max_tokens.unwrap_or(room);
        if limit == 0 || limit > room {
            return Err(format!(
                "prompt and max_tokens exceed Muse-Glimmer context of {}",
                self.context
            ));
        }
        if req
            .logit_bias
            .as_ref()
            .is_some_and(|b| b.keys().any(|&id| id >= VOCAB_SIZE))
        {
            return Err("logit_bias token outside vocabulary".into());
        }
        let grammar = JsonConstraint::with_tokens(
            req,
            &mut self.grammar,
            (VOCAB_SIZE, TEXT_VOCAB_SIZE, EOT),
            None,
            |id| {
                let mut bytes = self
                    .tok
                    .token_bytes(id)
                    .map_err(|e| e.to_string())?
                    .to_vec();
                if id >= TEXT_VOCAB_SIZE {
                    bytes.insert(0, llguidance::toktrie::TokTrie::SPECIAL_TOKEN_MARKER);
                }
                Ok(bytes)
            },
        )?;
        let sampler = (req.requires_logits()
            || grammar.is_some()
            || req.temperature.unwrap_or_default() > 0.)
            .then(|| LogitsProcessor::new(req, &prompt, None))
            .transpose()?;
        Ok(Prepared {
            prompt,
            limit,
            parser,
            sampler,
            grammar,
        })
    }

    fn run(&mut self, req: &ChatRequest, p: Prepared, events: &Events) -> Result<()> {
        let Prepared {
            prompt,
            limit,
            mut parser,
            sampler,
            mut grammar,
        } = p;
        let mut output = Output::new(req, events);
        let mut usage = TokenUsage {
            prompt_tokens: prompt.len(),
            completion_tokens: 0,
        };
        let mut raw = Vec::new();
        let mut eos = false;
        let mut publish = |id, score, end: bool| -> Result<bool> {
            if events.is_closed() {
                return Ok(false);
            }
            usage.completion_tokens += 1;
            eos = end || EOS.contains(&id);
            if !req.stream && !EOS.contains(&id) {
                raw.push(id);
            }
            let delta = parser.push_token(&self.tok, id)?;
            Ok(output.emit(delta, score, false) && !eos)
        };
        if let Some(mut sampler) = sampler {
            let mut user = UserChannel::default();
            self.engine
                .stream_logits(&prompt, limit, self.dflash, |logits| {
                    if events.is_closed() {
                        return Ok(None);
                    }
                    if req.ignore_eos {
                        for id in EOS {
                            logits[id as usize] = f32::NEG_INFINITY;
                        }
                    }
                    let mut constraint = grammar.as_mut().filter(|_| user.active);
                    if let Some(g) = constraint.as_deref_mut() {
                        g.mask(logits)?;
                    }
                    let sample = sampler.sample(logits)?;
                    let id = sample.token;
                    let score = if user.active && id < TEXT_VOCAB_SIZE && req.logprobs == Some(true)
                    {
                        Some(sample.describe(|token| {
                            self.tok.token_bytes(token).map_err(|e| e.to_string())
                        })?)
                    } else {
                        None
                    };
                    let end = constraint
                        .map(|g| g.accept(id))
                        .transpose()?
                        .unwrap_or(false);
                    user.observe(id, self.tok.token_bytes(id)?);
                    Ok(publish(id, score, end)?.then_some(id))
                })?;
        } else {
            self.engine.generate_stream(
                &prompt,
                limit,
                Sampling {
                    dflash: self.dflash,
                    ..Sampling::default()
                },
                16,
                |id| publish(id, None, false),
            )?;
        }
        if events.is_closed() {
            return Ok(());
        }
        output.emit(parser.finish(), None, true);
        let complete = if req.stream {
            None
        } else {
            Some(
                MuseGlimmerStreamParser::for_tokenizer(&self.tok, &template(req))?
                    .parse_complete(&self.tok.decode(&raw, false)?),
            )
        };
        output.finish(complete, eos, usage);
        Ok(())
    }
}
