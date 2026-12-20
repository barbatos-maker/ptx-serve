//! The TP pair and its native handle never leave their owning OS thread.
//! The bounded command queue also orders VMM operations after cancelled work
//! that may still be inside a synchronous Engine call.
mod output;
pub(crate) mod structured;
use ptx_ffi::inkling2::{Config, Engine, Sampling};
use ptx_http::LogitsProcessor;
use ptx_http::{
    BackendOutput, BackendResult, ChatEvent, ChatRequest, ChatStream, InferenceBackend,
    LoadedModelInfo, ModelFamily, StartError, TokenUsage,
};
use ptx_kv::BLOCK_TOKENS;
use ptx_text::{InklingChatRenderer, InklingStreamParser, InklingTokenizer, tokens::EOS};
use futures_util::future::BoxFuture;
use output::Output;
use std::{io, path::PathBuf, sync::Arc, thread};
use structured::JsonConstraint;
use tokio::sync::{mpsc, oneshot};

const STOPPED: &str = "Inkling worker stopped";

#[derive(Clone, Copy)]
struct DecodeSettings {
    dflash: bool,
    max_step_tokens: usize,
    max_batched_tokens: usize,
}

pub struct InklingBackend {
    commands: mpsc::Sender<Command>,
}

enum Transition {
    Load(LoadedModelInfo),
    Sleep,
    Wake,
}

enum Command {
    Transition(Transition, oneshot::Sender<BackendResult<()>>),
    Generate(Box<Job>),
}

struct Job {
    request: ChatRequest,
    ready: oneshot::Sender<Result<(), StartError>>,
    events: mpsc::Sender<BackendResult<ChatEvent>>,
}

// Only the factory crosses threads. In particular Generator need not be Send.
trait Generator {
    fn stream(
        &mut self,
        prompt: &[i32],
        count: usize,
        params: Sampling,
        max_step_tokens: usize,
        emit: impl FnMut(i32) -> BackendResult<bool>,
    ) -> BackendResult<()>;
    fn stream_logits(
        &mut self,
        prompt: &[i32],
        count: usize,
        select: impl FnMut(&mut [f32]) -> BackendResult<Option<i32>>,
    ) -> BackendResult<()>;
    fn sleep(&mut self) -> BackendResult<()>;
    fn wake_up(&mut self) -> BackendResult<()>;
}

impl Generator for Engine {
    fn stream(
        &mut self,
        prompt: &[i32],
        count: usize,
        params: Sampling,
        max_step_tokens: usize,
        mut emit: impl FnMut(i32) -> BackendResult<bool>,
    ) -> BackendResult<()> {
        self.generate_stream(prompt, count, params, max_step_tokens, |token| {
            Ok(emit(token)?)
        })
        .map_err(|e| e.to_string())
    }
    fn stream_logits(
        &mut self,
        prompt: &[i32],
        count: usize,
        mut select: impl FnMut(&mut [f32]) -> BackendResult<Option<i32>>,
    ) -> BackendResult<()> {
        Engine::stream_logits(self, prompt, count, |logits| Ok(select(logits)?))
            .map_err(|e| e.to_string())
    }
    fn sleep(&mut self) -> BackendResult<()> {
        Engine::sleep(self, 1)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }
    fn wake_up(&mut self) -> BackendResult<()> {
        Engine::wake_up(self).map_err(|e| e.to_string())
    }
}

struct Model<G> {
    tokenizer: Arc<InklingTokenizer>,
    engine: G,
}

impl InklingBackend {
    pub fn new(config: Config, draft: PathBuf, dflash: bool) -> io::Result<Self> {
        Self::configured(config, draft, dflash, true, 8, config.max_model_len)
    }

    pub(crate) fn configured(
        config: Config,
        draft: PathBuf,
        dflash: bool,
        graphs: bool,
        spec_tokens: usize,
        max_batched_tokens: usize,
    ) -> io::Result<Self> {
        let settings = DecodeSettings {
            dflash,
            max_step_tokens: if dflash { spec_tokens } else { 1 },
            max_batched_tokens,
        };
        Self::spawn_with(config, settings, move |model| {
            let tokenizer = InklingTokenizer::load(model.path.join("tokenizer.json"))
                .map_err(|e| format!("loading tokenizer from {}: {e}", model.path.display()))?;
            let mut engine = Engine::open(config, &model.path, &draft).map_err(|e| {
                format!(
                    "opening Inkling target {} and draft {}: {e}",
                    model.path.display(),
                    draft.display()
                )
            })?;
            if graphs {
                engine
                    .capture()
                    .map_err(|e| format!("capturing Inkling graphs: {e}"))?;
            }
            Ok(Model {
                tokenizer: Arc::new(tokenizer),
                engine,
            })
        })
    }

    #[cfg(test)]
    fn spawn<G: Generator>(
        config: Config,
        dflash: bool,
        open: impl Fn(&LoadedModelInfo) -> BackendResult<Model<G>> + Send + 'static,
    ) -> io::Result<Self> {
        Self::spawn_with(
            config,
            DecodeSettings {
                dflash,
                max_step_tokens: if dflash { 8 } else { 1 },
                max_batched_tokens: config.max_model_len,
            },
            open,
        )
    }

    fn spawn_with<G: Generator>(
        config: Config,
        settings: DecodeSettings,
        open: impl Fn(&LoadedModelInfo) -> BackendResult<Model<G>> + Send + 'static,
    ) -> io::Result<Self> {
        let (commands, mut inbox) = mpsc::channel(32);
        thread::Builder::new()
            .name("inkling2".into())
            .spawn(move || {
                let mut loaded: Option<Model<G>> = None;
                let mut grammar_factory = None;
                while let Some(command) = inbox.blocking_recv() {
                    match command {
                        Command::Transition(op, reply) => {
                            let result = match op {
                                Transition::Load(model) => {
                                    // Never have two TP allocations resident during replacement.
                                    loaded = None;
                                    grammar_factory = None;
                                    if model.family != ModelFamily::Inkling2 {
                                        Err("expected an Inkling2 model".into())
                                    } else {
                                        open(&model).map(|new| loaded = Some(new))
                                    }
                                }
                                Transition::Sleep | Transition::Wake => match loaded.as_mut() {
                                    None => Err("no Inkling model loaded".into()),
                                    Some(model) if matches!(op, Transition::Sleep) => {
                                        model.engine.sleep()
                                    }
                                    Some(model) => model.engine.wake_up(),
                                },
                            };
                            let _ = reply.send(result);
                        }
                        Command::Generate(job) if job.events.is_closed() => continue,
                        Command::Generate(job) => match loaded.as_mut() {
                            None => {
                                let _ = job.ready.send(Err(StartError::Unavailable(
                                    "no Inkling model loaded".into(),
                                )));
                            }
                            Some(model) => model.run(*job, config, settings, &mut grammar_factory),
                        },
                    }
                }
            })?;
        Ok(Self { commands })
    }

    fn transition(&self, op: Transition) -> BoxFuture<'_, BackendResult<()>> {
        Box::pin(async move {
            let (reply, result) = oneshot::channel();
            self.commands
                .send(Command::Transition(op, reply))
                .await
                .map_err(|_| STOPPED)?;
            result.await.map_err(|_| STOPPED)?
        })
    }
}

impl InferenceBackend for InklingBackend {
    fn native_family(&self) -> Option<ModelFamily> {
        Some(ModelFamily::Inkling2)
    }
    fn load(&self, model: LoadedModelInfo) -> BoxFuture<'_, BackendResult<()>> {
        self.transition(Transition::Load(model))
    }
    fn sleep(&self) -> BoxFuture<'_, BackendResult<()>> {
        self.transition(Transition::Sleep)
    }
    fn wake_up(&self) -> BoxFuture<'_, BackendResult<()>> {
        self.transition(Transition::Wake)
    }
    fn generate(&self, request: ChatRequest) -> BackendResult<BackendOutput> {
        let (ready, started) = oneshot::channel();
        let (events, mut rx) = mpsc::channel(8);
        self.commands
            .try_send(Command::Generate(Box::new(Job {
                request,
                ready,
                events,
            })))
            .map_err(|e| match e {
                mpsc::error::TrySendError::Full(_) => "Inkling request queue full",
                mpsc::error::TrySendError::Closed(_) => STOPPED,
            })?;
        Ok(BackendOutput::Chat(Box::pin(async move {
            started
                .await
                .map_err(|_| StartError::Unavailable(STOPPED.into()))??;
            // Dropping rx wakes a blocked sender, even before the first poll.
            let stream: ChatStream = Box::pin(async_stream::stream! {
                while let Some(event) = rx.recv().await {
                    yield event;
                }
            });
            Ok(stream)
        })))
    }
}

impl<G: Generator> Model<G> {
    fn run(
        &mut self,
        job: Job,
        config: Config,
        settings: DecodeSettings,
        grammar_factory: &mut Option<llguidance::ParserFactory>,
    ) {
        let Job {
            request,
            ready,
            events,
        } = job;
        let ids = match InklingChatRenderer::new(&self.tokenizer).render(&request) {
            Ok(ids) => ids,
            Err(e) => {
                let _ = ready.send(Err(StartError::Invalid(e.to_string())));
                return;
            }
        };
        if ids.len() > settings.max_batched_tokens {
            let _ = ready.send(Err(StartError::Invalid(
                "prompt exceeds max-num-batched-tokens".into(),
            )));
            return;
        }
        let capacity = config
            .max_model_len
            .min(config.kv_blocks.saturating_mul(BLOCK_TOKENS));
        let remaining = capacity.saturating_sub(ids.len());
        let limit = request.max_tokens.unwrap_or(remaining);
        if limit == 0 || limit > remaining {
            let _ = ready.send(Err(StartError::Invalid(format!(
                "prompt ({} tokens) and max_tokens exceed context capacity {capacity}",
                ids.len()
            ))));
            return;
        }
        if request
            .logit_bias
            .as_ref()
            .is_some_and(|b| b.keys().any(|&id| id >= ptx_text::tokens::VOCAB_SIZE))
        {
            let _ = ready.send(Err(StartError::Invalid(
                "logit_bias token outside vocabulary".into(),
            )));
            return;
        }
        let constraint = match JsonConstraint::new(&request, &self.tokenizer, grammar_factory) {
            Ok(c) => c,
            Err(e) => {
                let _ = ready.send(Err(StartError::Invalid(e)));
                return;
            }
        };
        let sampler = if request.requires_logits() || constraint.is_some() {
            match LogitsProcessor::new(&request, &ids, Some(EOS)) {
                Ok(s) => Some(s),
                Err(e) => {
                    let _ = ready.send(Err(StartError::Invalid(e)));
                    return;
                }
            }
        } else {
            None
        };
        if ready.send(Ok(())).is_err() {
            return;
        }
        let params = Sampling {
            dflash: settings.dflash,
            temperature: request.temperature.unwrap_or_default(),
            seed: request.seed.unwrap_or_default(),
        };
        let output = Output::new(&request, &ids, &events);
        let prefix = ids.into_iter().map(|id| id as i32).collect();
        let completion = Completion {
            output,
            sampler,
            constraint,
            prefix,
            limit,
            params,
            max_step_tokens: settings.max_step_tokens,
        };
        if let Err(e) = self.decode(completion) {
            let _ = events.blocking_send(Err(e));
        }
    }

    fn decode(&mut self, completion: Completion<'_>) -> BackendResult<()> {
        let Completion {
            mut output,
            mut sampler,
            mut constraint,
            prefix,
            limit,
            params,
            max_step_tokens,
        } = completion;
        if output.closed() {
            return Ok(());
        }
        let prompt_tokens = prefix.len();
        let mut decoder = self.tokenizer.decoder(false);
        let mut eos = false;
        let mut completion_tokens = 0;
        let mut emit = |token: i32, output: &mut Output<'_>, end: bool| -> BackendResult<bool> {
            if output.closed() {
                return Ok(false);
            }
            let id = u32::try_from(token).map_err(|_| "negative Inkling token")?;
            let mut text = String::new();
            decoder
                .push_into(id, &mut text)
                .map_err(|e| e.to_string())?;
            output.push(&text);
            completion_tokens += 1;
            eos = end || id == EOS;
            Ok(!eos && !output.stopped() && !output.closed())
        };
        if let Some(processor) = &mut sampler {
            self.engine.stream_logits(&prefix, limit, |logits| {
                if output.closed() {
                    return Ok(None);
                }
                if let Some(schema) = &mut constraint {
                    schema.mask(logits)?;
                }
                let sample = processor.sample(logits)?;
                output.record(&sample, &self.tokenizer)?;
                let end = match &mut constraint {
                    Some(schema) => schema.accept(sample.token)?,
                    None => false,
                };
                let id = sample.token as i32;
                Ok(emit(id, &mut output, end)?.then_some(id))
            })?;
        } else {
            self.engine
                .stream(&prefix, limit, params, max_step_tokens, |id| {
                    emit(id, &mut output, false)
                })?;
        }
        if output.closed() {
            return Ok(());
        }
        if !output.stopped() {
            output.push(&decoder.finish())
        }
        output.finish(
            eos,
            TokenUsage {
                prompt_tokens,
                completion_tokens,
            },
        );
        Ok(())
    }
}

struct Completion<'a> {
    output: Output<'a>,
    sampler: Option<LogitsProcessor>,
    constraint: Option<JsonConstraint>,
    prefix: Vec<i32>,
    limit: usize,
    params: Sampling,
    max_step_tokens: usize,
}

#[cfg(test)]
mod tests;
