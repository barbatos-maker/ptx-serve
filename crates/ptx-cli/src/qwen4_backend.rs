//! Qwen4 native OpenAI adapter. The model, tokenizer, grammar factory and
//! both CUDA contexts stay on one worker, including on cancellation.
use crate::{
    ResolvedConfig, SpecMode, WeightDtype,
    inkling2_backend::structured::JsonConstraint,
    worker::{Events, NativeModel, Output, Worker, template},
};
use ptx_ffi::qwen4::{Config, Engine, Sampling, loader};
use ptx_http::{
    BackendOutput, BackendResult, ChatRequest, InferenceBackend, LoadedModelInfo, LogitsProcessor,
    ModelFamily, TokenUsage,
};
use ptx_text::qwen4::*;
use futures_util::future::BoxFuture;
use std::path::PathBuf;

const STOPPED: &str = "Qwen4 worker stopped";
pub struct Qwen4Backend {
    worker: Worker<Model>,
    config: Config,
    draft: PathBuf,
    max_prompt: usize,
}
struct Model {
    engine: Engine,
    tok: Qwen4Tokenizer,
    grammar: Option<llguidance::ParserFactory>,
    config: Config,
    max_prompt: usize,
}
impl Qwen4Backend {
    pub fn configured(c: &ResolvedConfig) -> crate::Result<Self> {
        if c.tp_size != 2
            || c.max_num_seqs > 8
            || c.cpu_offload_layers != 0
            || c.hot_expert_cache_mb != 0
            || c.enable_prefix_caching
            || !c.ple_mmap_drop
            || !matches!(c.weight_dtype, WeightDtype::Auto | WeightDtype::Nvfp4)
            || !matches!(
                (c.spec_method, c.num_speculative_tokens),
                (SpecMode::Off, 0) | (SpecMode::Dflash2, 7)
            )
            || c.draft_kv_cache_dtype != ptx_kv::KvDtype::Bf16
            || !matches!(c.draft_quantization, WeightDtype::Auto | WeightDtype::Fp8)
        {
            return Err("Qwen4 needs TP2, up to 8 sequences, NVFP4, PLE eviction, no prefix cache or CPU offload, and either spec off or seven DFlash2 tokens with FP8 draft and BF16 draft KV".into());
        }
        let mut max_model_len = c.max_model_len;
        if let Some(blocks) = c.kv_blocks {
            max_model_len = max_model_len
                .min((blocks as usize).saturating_mul(c.kv.block_tokens) / c.max_num_seqs as usize);
        }
        let config = Config {
            max_model_len,
            max_batch: c.max_num_seqs as usize,
            kv: c.kv,
            graphs: c.enable_cudagraph,
            draft: c.spec_method == SpecMode::Dflash2,
        };
        Ok(Self {
            worker: Worker::new("Qwen4")?,
            config,
            draft: c.draft_path.clone().unwrap_or_else(|| loader::DRAFT.into()),
            max_prompt: c.max_num_batched_tokens as usize,
        })
    }
}
impl InferenceBackend for Qwen4Backend {
    fn native_family(&self) -> Option<ModelFamily> {
        Some(ModelFamily::Qwen4)
    }
    fn load(&self, model: LoadedModelInfo) -> BoxFuture<'_, BackendResult<()>> {
        let config = self.config;
        let draft = self.draft.clone();
        let max_prompt = self.max_prompt;
        self.worker.transition(move |slot| {
            if model.family != ModelFamily::Qwen4 {
                return Err("expected Qwen4".into());
            }
            *slot = None;
            let tok = Qwen4Tokenizer::load(&model.path)?;
            let engine = Engine::open(config, &model.path, &draft)?;
            *slot = Some(Model {
                tok,
                engine,
                grammar: None,
                config,
                max_prompt,
            });
            Ok(())
        })
    }
    fn sleep(&self) -> BoxFuture<'_, BackendResult<()>> {
        self.worker.transition(|slot| {
            slot.as_mut().ok_or(STOPPED)?.engine.sleep(1)?;
            Ok(())
        })
    }
    fn wake_up(&self) -> BoxFuture<'_, BackendResult<()>> {
        self.worker
            .transition(|slot| slot.as_mut().ok_or(STOPPED)?.engine.wake_up())
    }
    fn generate(&self, req: ChatRequest) -> BackendResult<BackendOutput> {
        self.worker.generate(req)
    }
}

struct Prepared {
    prompt: Vec<u32>,
    limit: usize,
    parser: Qwen4StreamParser,
    sampler: Option<LogitsProcessor>,
    grammar: Option<JsonConstraint>,
}
impl NativeModel for Model {
    type Prepared = Prepared;
    fn prepare(&mut self, req: &ChatRequest) -> BackendResult<Prepared> {
        let input = template(req);
        let prompt = Qwen4ChatRenderer::new(&self.tok)
            .render(&input)
            .map_err(|e| e.to_string())?;
        let parser = Qwen4StreamParser::new(&input).map_err(|e| e.to_string())?;
        if prompt.len() > self.max_prompt {
            return Err("prompt exceeds max-num-batched-tokens".into());
        }
        let room = self.config.max_model_len.saturating_sub(prompt.len());
        let limit = req.max_tokens.unwrap_or(room);
        if limit == 0 || limit > room {
            return Err(format!(
                "prompt and max_tokens exceed Qwen4 context of {}",
                self.config.max_model_len
            ));
        }
        if req
            .logit_bias
            .as_ref()
            .is_some_and(|map| map.keys().any(|&k| k >= VOCAB_SIZE))
        {
            return Err("logit_bias token outside vocabulary".into());
        }
        let grammar = JsonConstraint::with_tokens(
            req,
            &mut self.grammar,
            (VOCAB_SIZE, END_OF_TEXT, IM_END),
            None,
            |id| {
                let mut bytes = self
                    .tok
                    .token_bytes(id)
                    .map_err(|e| e.to_string())?
                    .to_vec();
                if id >= END_OF_TEXT {
                    bytes.insert(0, llguidance::toktrie::TokTrie::SPECIAL_TOKEN_MARKER);
                }
                Ok(bytes)
            },
        )?;
        let sampler = (req.requires_logits()
            || grammar.is_some()
            || req.temperature.unwrap_or_default() > 0.)
            .then(|| LogitsProcessor::new(req, &prompt, Some(IM_END)))
            .transpose()?;
        Ok(Prepared {
            prompt,
            limit,
            parser,
            sampler,
            grammar,
        })
    }
    fn run(
        &mut self,
        req: &ChatRequest,
        p: Prepared,
        events: &Events,
    ) -> ptx_ffi::qwen4::Result<()> {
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
        let mut eos = false;
        let mut raw = Vec::new();
        let mut publish = |parser: &mut Qwen4StreamParser,
                           id,
                           score,
                           end: bool|
         -> ptx_ffi::qwen4::Result<bool> {
            if !req.stream && !matches!(id, END_OF_TEXT | IM_END) {
                raw.push(id);
            }
            let delta = parser.push_token(&self.tok, id)?;
            usage.completion_tokens += 1;
            eos = end || matches!(id, END_OF_TEXT | IM_END);
            Ok(output.emit(delta, score, false) && !eos)
        };
        if let Some(mut sampler) = sampler {
            self.engine
                .stream_logits(&prompt, limit, self.config.draft, |logits| {
                    if events.is_closed() {
                        return Ok(None);
                    }
                    if req.ignore_eos {
                        logits[END_OF_TEXT as usize] = f32::NEG_INFINITY;
                    }
                    let mut constraint = grammar.as_mut().filter(|_| parser.reasoning_ended());
                    if let Some(g) = constraint.as_deref_mut() {
                        g.mask(logits)?
                    }
                    let sample = sampler.sample(logits)?;
                    let id = sample.token;
                    let score = if req.logprobs == Some(true)
                        && parser.reasoning_ended()
                        && !parser.has_tool_calls()
                        && id < END_OF_TEXT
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
                    Ok(publish(&mut parser, id, score, end)?.then_some(id))
                })?;
        } else {
            let params = Sampling {
                dflash: self.config.draft,
                ..Default::default()
            };
            self.engine
                .generate_stream(&prompt, limit, params, 8, |id| {
                    publish(&mut parser, id, None, false)
                })?;
        }
        if events.is_closed() {
            return Ok(());
        }
        output.emit(parser.finish(), None, true);
        let complete = if raw.contains(&TOOL_START) {
            Some(
                Qwen4StreamParser::new(&template(req))?
                    .parse_complete(&self.tok.decode(&raw, false)?),
            )
        } else {
            None
        };
        output.finish(complete, eos, usage);
        Ok(())
    }
}
