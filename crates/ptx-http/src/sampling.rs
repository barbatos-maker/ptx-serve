use crate::{BackendResult, ChatRequest, StopSequenceMatcher};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};

impl ChatRequest {
    pub fn validate_sampling(&self) -> BackendResult<()> {
        if self.temperature.is_some_and(|x| !(0.0..=2.0).contains(&x)) {
            return Err("temperature must be in [0,2]".into());
        }
        if self.top_p.is_some_and(|x| !(x > 0. && x <= 1.)) {
            return Err("top_p must be in (0,1]".into());
        }
        if self.top_k.is_some_and(|k| k < 1 && k != -1) {
            return Err("top_k must be positive or -1".into());
        }
        if self.min_p.is_some_and(|x| !(0.0..=1.0).contains(&x)) {
            return Err("min_p must be in [0,1]".into());
        }
        if self
            .repetition_penalty
            .is_some_and(|x| !x.is_finite() || x <= 0.)
        {
            return Err("repetition_penalty must be finite and positive".into());
        }
        for (key, value) in [
            ("presence_penalty", self.presence_penalty),
            ("frequency_penalty", self.frequency_penalty),
        ] {
            if value.is_some_and(|x| !(-2.0..=2.0).contains(&x)) {
                return Err(format!("{key} must be in [-2,2]"));
            }
        }
        if self
            .top_logprobs
            .is_some_and(|k| k > 20 || self.logprobs != Some(true))
        {
            return Err("top_logprobs requires logprobs=true and must be in [0,20]".into());
        }
        if self
            .logit_bias
            .as_ref()
            .is_some_and(|bias| bias.values().any(|x| !(-100.0..=100.0).contains(x)))
        {
            return Err("logit_bias values must be in [-100,100]".into());
        }
        if let Some(stop) = &self.stop {
            let seqs = stop.as_slice();
            if !(1..=16).contains(&seqs.len()) || seqs.iter().any(String::is_empty) {
                return Err("stop must contain 1 to 16 nonempty strings".into());
            }
        }
        let format = &self.response_format;
        if !format.is_null() {
            match format["type"].as_str() {
                Some("text" | "json_object") => {}
                Some("json_schema") => {
                    let desc = &format["json_schema"];
                    if !desc["schema"].is_object()
                        || desc.get("strict").is_some_and(|v| !v.is_boolean())
                        || desc.get("name").is_some_and(|v| {
                            v.as_str().is_none_or(|s| {
                                s.is_empty()
                                    || s.len() > 64
                                    || !s.bytes().all(|b| {
                                        b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')
                                    })
                            })
                        })
                    {
                        return Err("invalid response_format.json_schema".into());
                    }
                    jsonschema::validator_for(&desc["schema"])
                        .map_err(|e| format!("invalid response schema: {e}"))?;
                }
                _ => {
                    return Err(
                        "response_format must specify type text, json_object or json_schema".into(),
                    );
                }
            }
        }
        Ok(())
    }

    pub fn stop_matcher(&self) -> StopSequenceMatcher {
        self.stop
            .as_ref()
            .map_or_else(StopSequenceMatcher::default, |s| {
                StopSequenceMatcher::new(s.as_slice())
            })
    }
    pub fn requires_logits(&self) -> bool {
        self.top_p.is_some()
            || self.top_k.is_some()
            || self.min_p.is_some()
            || self.repetition_penalty.is_some()
            || self.presence_penalty.is_some()
            || self.frequency_penalty.is_some()
            || self.logprobs == Some(true)
            || self.ignore_eos
            || self.logit_bias.is_some()
    }
}

#[derive(Debug, Serialize, Clone)]
pub struct TopLogprob {
    pub token: String,
    pub bytes: Vec<u8>,
    pub logprob: f64,
}

#[derive(Debug, Serialize, Clone)]
pub struct TokenLogprob {
    #[serde(flatten)]
    pub chosen: TopLogprob,
    pub top_logprobs: Vec<TopLogprob>,
}

#[derive(Debug, PartialEq)]
pub struct Sample {
    pub token: u32,
    pub logprob: f64,
    pub top_logprobs: Vec<(u32, f64)>,
}

impl Sample {
    pub fn describe<'a>(
        &self,
        bytes: impl Fn(u32) -> BackendResult<&'a [u8]>,
    ) -> BackendResult<TokenLogprob> {
        let entry = |id, logprob| -> BackendResult<_> {
            let raw = bytes(id)?;
            Ok(TopLogprob {
                token: String::from_utf8_lossy(raw).into_owned(),
                bytes: raw.to_vec(),
                logprob,
            })
        };
        Ok(TokenLogprob {
            chosen: entry(self.token, self.logprob)?,
            top_logprobs: self
                .top_logprobs
                .iter()
                .map(|&(id, p)| entry(id, p))
                .collect::<BackendResult<_>>()?,
        })
    }
}

/// Per-generation sampler. Repetition sees prompt and completion. Presence
/// and frequency see only the completion. Filtering and normalization use f64.
pub struct LogitsProcessor {
    history: HashMap<u32, usize>,
    bias: BTreeMap<u32, f32>,
    repetition: f64,
    presence: f64,
    frequency: f64,
    temperature: f64,
    min_p: f64,
    top_k: usize,
    top_p: f64,
    top_logprobs: usize,
    state: u64,
    masked_eos: Option<u32>,
}

impl LogitsProcessor {
    pub fn new(request: &ChatRequest, prompt: &[u32], eos: Option<u32>) -> BackendResult<Self> {
        request.validate_sampling()?;
        Ok(Self {
            history: prompt.iter().map(|&id| (id, 0)).collect(),
            bias: request.logit_bias.clone().unwrap_or_default(),
            repetition: request.repetition_penalty.unwrap_or(1.) as f64,
            presence: request.presence_penalty.unwrap_or_default() as f64,
            frequency: request.frequency_penalty.unwrap_or_default() as f64,
            temperature: request.temperature.unwrap_or(1.) as f64,
            min_p: request.min_p.unwrap_or_default() as f64,
            top_k: request.top_k.unwrap_or(-1) as usize,
            top_p: request.top_p.unwrap_or(1.) as f64,
            top_logprobs: request.top_logprobs.unwrap_or_default(),
            state: request.seed.unwrap_or_default(),
            masked_eos: eos.filter(|_| request.ignore_eos),
        })
    }

    // SplitMix64, one draw per sampled token, independent of batch boundaries.
    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Normalize after all filters. Temperature zero selects the best token
    /// deterministically while reporting its untempered distribution.
    pub fn sample(&mut self, logits: &[f32]) -> BackendResult<Sample> {
        if self
            .bias
            .keys()
            .next_back()
            .is_some_and(|&k| k as usize >= logits.len())
        {
            return Err("logit_bias token outside vocabulary".into());
        }
        let mut scores: Vec<f64> = logits.iter().map(|&x| x as f64).collect();
        for (&id, &count) in &self.history {
            if let Some(x) = scores.get_mut(id as usize) {
                *x = if *x < 0. {
                    *x * self.repetition
                } else {
                    *x / self.repetition
                };
                if count > 0 {
                    *x -= self.presence + self.frequency * count as f64
                }
            }
        }
        for (&id, &bias) in &self.bias {
            scores[id as usize] += bias as f64
        }
        if let Some(eos) = self.masked_eos
            && let Some(x) = scores.get_mut(eos as usize)
        {
            *x = f64::NEG_INFINITY
        }
        let mut candidates = Vec::with_capacity(scores.len());
        let mut max = f64::NEG_INFINITY;
        for (id, x) in scores.into_iter().enumerate() {
            if x == f64::NEG_INFINITY {
                continue;
            }
            if !x.is_finite() {
                return Err("non-finite logit".into());
            }
            let x = if self.temperature > 0. {
                x / self.temperature
            } else {
                x
            };
            max = max.max(x);
            candidates.push((id as u32, x));
        }
        if candidates.is_empty() {
            return Err("no eligible tokens".into());
        }
        let threshold = max + self.min_p.ln();
        candidates.retain(|&(_, x)| x >= threshold);
        let order =
            |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
        if candidates.len() > self.top_k {
            candidates.select_nth_unstable_by(self.top_k, order);
            candidates.truncate(self.top_k);
        }
        candidates.sort_unstable_by(order);
        let mut sum: f64 = candidates.iter().map(|&(_, x)| (x - max).exp()).sum();
        if self.top_p < 1. {
            let cutoff = sum * self.top_p;
            let mut mass = 0.;
            for (i, &(_, x)) in candidates.iter().enumerate() {
                mass += (x - max).exp();
                if mass >= cutoff {
                    candidates.truncate(i + 1);
                    sum = mass;
                    break;
                }
            }
        }
        let mut draw = if self.temperature == 0. {
            0.
        } else {
            self.uniform() * sum
        };
        let &(token, score) = candidates
            .iter()
            .find(|&&(_, x)| {
                draw -= (x - max).exp();
                draw < 0.
            })
            .unwrap_or_else(|| candidates.last().unwrap());
        let logprob = |x: f64| x - max - sum.ln();
        let top_logprobs = candidates
            .iter()
            .take(self.top_logprobs)
            .map(|&(id, x)| (id, logprob(x)))
            .collect();
        *self.history.entry(token).or_default() += 1;
        Ok(Sample {
            token,
            logprob: logprob(score),
            top_logprobs,
        })
    }
}
