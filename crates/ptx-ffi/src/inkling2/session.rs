use super::*;

impl Output {
    pub(super) fn first(
        &self,
        params: Sampling,
        i: usize,
        length: usize,
        scores: &mut [f32],
    ) -> Result<i32> {
        if params.temperature == 0. {
            return Ok(self.best[0].id);
        }
        for s in scores.iter_mut() {
            *s /= params.temperature;
        }
        Ok(sampling::verify(
            &[scores],
            &[],
            0.,
            false,
            params.seed.wrapping_add(i as u64),
            (length - 1) as u64,
        )?
        .tokens[0])
    }
    pub(super) fn extend_verified(
        &self,
        v: &mut Vec<i32>,
        input: &Input,
        i: usize,
        width: usize,
        logits: &mut [f32],
    ) -> Result<usize> {
        let mut n = 0;
        if input.temperature > 0. {
            let row = &mut logits[i * width * VOCAB..(i + 1) * width * VOCAB];
            for x in row.iter_mut() {
                *x /= input.temperature;
            }
            let steps: Vec<_> = (0..width - 1)
                .map(|j| {
                    let k = i * 7 + j;
                    sampling::DraftStep {
                        proposal: self.proposals[k],
                        ids: self.ids[k * 16..k * 16 + 16].try_into().unwrap(),
                        scores: self.scores[k * 16..k * 16 + 16].try_into().unwrap(),
                    }
                })
                .collect();
            let result = sampling::verify(
                &row.as_chunks::<VOCAB>()
                    .0
                    .iter()
                    .map(|r| r.as_slice())
                    .collect::<Vec<_>>(),
                &steps,
                input.temperature,
                false,
                input.seed.wrapping_add(i as u64),
                input.pos[i * width] as u64,
            )?;
            n = result.accepted;
            v.extend(result.tokens);
        } else {
            for j in 0..width {
                let id = self.best[i * width + j].id;
                v.push(id);
                if j == width - 1 || self.proposals[7 * i + j] != id {
                    break;
                }
                n += 1;
            }
        }

        Ok(n)
    }
}

/// Exclusive use of sequence zero until dropped. Dropping the session cancels
/// generation without launching another GPU step or publishing speculative rows.
pub struct InklingSession<'a> {
    engine: &'a mut Engine,
    params: Sampling,
    position: usize,
    remaining: usize,
    anchor: i32,
    pending_first: bool,
    tokens: Vec<i32>,
    steps: usize,
}

impl Engine {
    /// Prefill once. The first step returns the prefill prediction immediately.
    pub fn session(
        &mut self,
        prompt: &[i32],
        count: usize,
        params: Sampling,
    ) -> Result<InklingSession<'_>> {
        self.validate(prompt, count)?;
        if count == 0 || params.temperature < 0. || !params.temperature.is_finite() {
            return Err("invalid generation parameters".into());
        }
        let (out, mut logits) =
            self.prefill(prompt, 0, 0, params.dflash, params.temperature > 0., true)?;
        let anchor = out.first(params, 0, prompt.len(), &mut logits)?;
        Ok(InklingSession {
            engine: self,
            params,
            position: prompt.len(),
            remaining: count,
            anchor,
            pending_first: true,
            tokens: Vec::with_capacity(8),
            steps: 0,
        })
    }

    /// Emit verified tokens individually. Returning false stops even partway
    /// through an accepted draft, before the next GPU submission.
    pub fn generate_stream(
        &mut self,
        prompt: &[i32],
        count: usize,
        params: Sampling,
        max_step_tokens: usize,
        mut emit: impl FnMut(i32) -> Result<bool>,
    ) -> Result<()> {
        if max_step_tokens == 0 {
            return Err("empty step".into());
        }
        let mut session = self.session(prompt, count, params)?;
        while let Some(tokens) = session.step(max_step_tokens)? {
            for &token in tokens {
                if !emit(token)? {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// For grammar masks, logprobs and other custom distributions. The caller
    /// consumes the logits and returns the token to append, or None to cancel.
    pub fn stream_logits(
        &mut self,
        prompt: &[i32],
        count: usize,
        mut select: impl FnMut(&mut [f32]) -> Result<Option<i32>>,
    ) -> Result<()> {
        self.validate(prompt, count)?;
        if count == 0 {
            return Err("empty generation".into());
        }
        let (_, mut logits) = self.prefill(prompt, 0, 0, false, true, true)?;
        for i in 0..count {
            let Some(token) = select(&mut logits)? else {
                break;
            };
            if !(0..VOCAB as i32).contains(&token) {
                return Err("invalid selected token".into());
            }
            if i + 1 < count {
                let mut input = Input::new(0., 0);
                input.set(0, token, 0, prompt.len() + i, 0);
                (_, logits) = self.run(&input, 1, 1, 0, true)?;
            }
        }
        Ok(())
    }
}

impl InklingSession<'_> {
    /// Return at most one verified block. Only the returned prefix becomes
    /// visible to the next step, including when max_tokens clips the block.
    pub fn step(&mut self, max_tokens: usize) -> Result<Option<&[i32]>> {
        if self.remaining == 0 {
            return Ok(None);
        }
        if max_tokens == 0 {
            return Err("empty step".into());
        }
        self.tokens.clear();
        if self.pending_first {
            self.tokens.push(self.anchor);
            self.pending_first = false;
        } else {
            let cfg = self.engine.config;
            let spec = self.params.dflash
                && self.position + 8 <= cfg.max_model_len.min(cfg.kv_blocks * BLOCK_TOKENS);
            let width = if spec { 8 } else { 1 };
            let flags = if spec {
                SPEC | CONTEXT
            } else if self.params.dflash {
                CONTEXT
            } else {
                0
            };
            let mut input = Input::new(self.params.temperature, self.params.seed);
            for j in 0..width {
                input.set(
                    j,
                    if j == 0 { self.anchor } else { 200056 },
                    0,
                    self.position + j,
                    0,
                );
            }
            let (out, mut logits) =
                self.engine
                    .run(&input, 1, width, flags, self.params.temperature > 0.)?;
            self.steps += 1;
            out.extend_verified(&mut self.tokens, &input, 0, width, &mut logits)?;
            self.tokens.truncate(max_tokens.min(self.remaining));
            self.position += self.tokens.len();
            self.anchor = *self.tokens.last().unwrap();
        }
        self.remaining -= self.tokens.len();
        Ok(Some(&self.tokens))
    }

    /// Number of submitted decode or speculative verification steps.
    pub fn decode_steps(&self) -> usize {
        self.steps
    }
}
