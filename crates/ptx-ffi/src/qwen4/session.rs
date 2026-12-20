use super::*;
use std::time::Instant;

#[derive(Debug)]
pub struct Generation {
    pub tokens: Vec<Vec<u32>>,
    pub first_logits: Vec<Vec<f32>>,
    pub accepted: Vec<Vec<usize>>,
    pub prefill_s: f64,
    pub decode_s: f64,
}
struct Sequence {
    slot: usize,
    pos: usize,
    last: u32,
    previous: u32,
    anchor: u32,
    remaining: usize,
}
impl Sequence {
    fn history(&self) -> Result<History> {
        Ok(History::new(self.last, self.previous)?)
    }
    fn commit(&mut self, ids: &[u32]) {
        // Committed inputs are the old anchor and all but the last output.
        // The correction or bonus is still uncomputed.
        for &next in ids {
            self.previous = self.last;
            self.last = self.anchor;
            self.anchor = next;
            self.pos += 1;
            self.remaining -= 1;
        }
    }
}
struct Block {
    input: Input,
    output: Output,
    width: usize,
    logits: Vec<f32>,
}
impl Block {
    fn verify(
        &mut self,
        b: usize,
        limit: usize,
        mut select: impl FnMut(u32, &mut [f32]) -> Result<Option<u32>>,
    ) -> Result<Vec<u32>> {
        let mut tokens = Vec::with_capacity(self.width);
        for j in 0..self.width.min(limit) {
            let i = b * self.width + j;
            let row = if self.logits.is_empty() {
                &mut [][..]
            } else {
                &mut self.logits[i * VOCAB..(i + 1) * VOCAB]
            };
            let Some(token) = select(self.output.best[i].id as u32, row)? else {
                break;
            };
            if token >= VOCAB_SIZE {
                return Err("sample outside Qwen4 vocabulary".into());
            }
            tokens.push(token);
            // For a one-hot drafter, drawing p directly and accepting iff it
            // equals d has acceptance p(d). Given rejection, this very draw
            // has the normalized residual distribution p conditioned on !d.
            if j + 1 == self.width || token != self.input.ids[i + 1] {
                break;
            }
        }
        Ok(tokens)
    }
}
fn sample(params: Sampling, pos: usize, best: u32, scores: &mut [f32]) -> Result<u32> {
    if params.temperature == 0. {
        return Ok(best);
    }
    for x in scores.iter_mut() {
        *x /= params.temperature
    }
    Ok(crate::sampling::pick(scores, params.seed, pos as u64, false)? as u32)
}
impl Engine {
    fn prefill(
        &mut self,
        prompt: &[u32],
        slot: usize,
        count: usize,
        params: Sampling,
        read: bool,
    ) -> Result<(Sequence, Vec<f32>)> {
        if prompt.is_empty()
            || prompt.len().saturating_add(count) > self.config.max_model_len
            || params.dflash && !self.config.draft
            || !params.temperature.is_finite()
            || params.temperature < 0.
            || prompt.iter().any(|&id| id >= VOCAB_SIZE)
        {
            return Err("invalid Qwen4 prompt, context, draft or temperature".into());
        }
        let mut seq = Sequence {
            slot,
            pos: 0,
            last: END_OF_TEXT,
            previous: END_OF_TEXT,
            anchor: 0,
            remaining: count,
        };
        for chunk in prompt.chunks(64) {
            let mut input = Input::default();
            input.seq[0] = slot as i32;
            input.pos[0] = seq.pos as i32;
            input.ids[..chunk.len()].copy_from_slice(chunk);
            let last = seq.pos + chunk.len() == prompt.len();
            let flags =
                PREFILL | if params.dflash { CONTEXT } else { 0 } | if last { 0 } else { NO_HEAD };
            let (out, mut scores) = self.run(
                &input,
                &[seq.history()?],
                chunk.len(),
                flags,
                last && (read || params.temperature != 0.),
            )?;
            for &id in chunk {
                seq.previous = seq.last;
                seq.last = id;
                seq.pos += 1;
            }
            if last {
                let mut scaled;
                let sampling_scores = if read && params.temperature != 0. {
                    scaled = scores.clone();
                    &mut scaled
                } else {
                    &mut scores
                };
                seq.anchor = sample(params, seq.pos - 1, out.best[0].id as u32, sampling_scores)?;
                return Ok((seq, scores));
            }
        }
        unreachable!()
    }
    fn decode(&mut self, seqs: &[&Sequence], draft: bool, read: bool) -> Result<Block> {
        let speculate = draft && seqs.iter().all(|s| s.pos + 8 <= self.config.max_model_len);
        let width = if speculate { 8 } else { 1 };
        let mut input = Input::default();
        let mut history = Vec::with_capacity(seqs.len());
        for (i, s) in seqs.iter().enumerate() {
            input.seq[i] = s.slot as i32;
            input.pos[i] = s.pos as i32;
            input.ids[i * width] = s.anchor;
            history.push(s.history()?);
        }
        if speculate {
            let (out, _) = self.run(&input, &history, 8, PROPOSE, false)?;
            for i in 0..seqs.len() {
                input.ids[i * 8 + 1..i * 8 + 8].copy_from_slice(&out.proposals[i * 7..i * 7 + 7]);
            }
        }
        let (output, logits) = self.run(
            &input,
            &history,
            width,
            if draft { CONTEXT } else { 0 },
            read,
        )?;
        Ok(Block {
            input,
            output,
            width,
            logits,
        })
    }
    pub fn forward(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        Ok(self.prefill(prompt, 0, 0, Sampling::default(), true)?.1)
    }
    pub fn generate(
        &mut self,
        prompts: &[&[u32]],
        count: usize,
        params: Sampling,
        read_first: bool,
    ) -> Result<Generation> {
        if count == 0 || prompts.is_empty() || prompts.len() > self.config.max_batch {
            return Err("invalid Qwen4 batch or token count".into());
        }
        let start = Instant::now();
        let mut seqs = vec![];
        let mut first_logits = vec![];
        let mut tokens = vec![];
        for (slot, prompt) in prompts.iter().enumerate() {
            let (mut seq, row) = self.prefill(
                prompt,
                slot,
                count,
                Sampling {
                    seed: params.seed.wrapping_add(slot as u64),
                    ..params
                },
                read_first,
            )?;
            tokens.push(vec![seq.anchor]);
            seq.remaining -= 1;
            if read_first {
                first_logits.push(row);
            }
            seqs.push(seq);
        }
        let prefill_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut accepted = vec![];
        while seqs.iter().any(|s| s.remaining != 0) {
            let active: Vec<_> = seqs.iter().filter(|s| s.remaining != 0).collect();
            let mut block = self.decode(&active, params.dflash, params.temperature != 0.)?;
            let mut step = vec![];
            for (i, s) in seqs.iter_mut().filter(|s| s.remaining != 0).enumerate() {
                let mut pos = s.pos;
                let par = Sampling {
                    seed: params.seed.wrapping_add(s.slot as u64),
                    ..params
                };
                let ids = block.verify(i, 8, |best, row| {
                    let tok = sample(par, pos, best, row)?;
                    pos += 1;
                    Ok(Some(tok))
                })?;
                step.push(ids.len() - 1);
                let published = &ids[..ids.len().min(s.remaining)];
                tokens[s.slot].extend_from_slice(published);
                s.commit(published);
            }
            accepted.push(step);
        }
        Ok(Generation {
            tokens,
            accepted,
            first_logits,
            prefill_s,
            decode_s: start.elapsed().as_secs_f64(),
        })
    }
    pub fn session(
        &mut self,
        prompt: &[u32],
        count: usize,
        params: Sampling,
    ) -> Result<Qwen4Session<'_>> {
        if count == 0 {
            return Err("empty generation".into());
        }
        let (seq, _) = self.prefill(prompt, 0, count, params, false)?;
        Ok(Qwen4Session {
            engine: self,
            seq,
            params,
            first: true,
            steps: 0,
            tokens: vec![],
        })
    }
    pub fn generate_stream(
        &mut self,
        prompt: &[u32],
        count: usize,
        params: Sampling,
        max_step_tokens: usize,
        mut emit: impl FnMut(u32) -> Result<bool>,
    ) -> Result<()> {
        let mut session = self.session(prompt, count, params)?;
        while let Some(ids) = session.step(max_step_tokens)? {
            for &id in ids {
                if !emit(id)? {
                    return Ok(());
                }
            }
        }
        Ok(())
    }
    /// Invoke the request's logits processor only for reachable prefixes.
    /// Returning None cancels without publishing the unvisited verification rows.
    pub fn stream_logits(
        &mut self,
        prompt: &[u32],
        count: usize,
        draft: bool,
        mut select: impl FnMut(&mut [f32]) -> Result<Option<u32>>,
    ) -> Result<()> {
        if count == 0 {
            return Err("empty generation".into());
        }
        let (mut seq, mut scores) = self.prefill(
            prompt,
            0,
            count,
            Sampling {
                dflash: draft,
                ..Default::default()
            },
            true,
        )?;
        let Some(first) = select(&mut scores)? else {
            return Ok(());
        };
        if first >= VOCAB_SIZE {
            return Err("selected ID out of range".into());
        }
        seq.anchor = first;
        seq.remaining -= 1;
        while seq.remaining > 0 {
            let mut block = self.decode(&[&seq], draft, true)?;
            let mut stop = false;
            let ids = block.verify(0, seq.remaining, |_, row| {
                let x = select(row)?;
                stop = x.is_none();
                Ok(x)
            })?;
            if stop {
                break;
            }
            seq.commit(&ids);
        }
        Ok(())
    }
}

pub struct Qwen4Session<'a> {
    engine: &'a mut Engine,
    seq: Sequence,
    params: Sampling,
    first: bool,
    steps: usize,
    tokens: Vec<u32>,
}
impl Qwen4Session<'_> {
    pub fn decode_steps(&self) -> usize {
        self.steps
    }
    pub fn step(&mut self, max_tokens: usize) -> Result<Option<&[u32]>> {
        if max_tokens == 0 {
            return Err("empty step".into());
        }
        if self.seq.remaining == 0 {
            return Ok(None);
        }
        self.tokens.clear();
        if self.first {
            self.first = false;
            self.tokens.push(self.seq.anchor);
            self.seq.remaining -= 1;
        } else {
            let mut block = self.engine.decode(
                &[&self.seq],
                self.params.dflash,
                self.params.temperature != 0.,
            )?;
            let mut pos = self.seq.pos;
            self.tokens = block.verify(0, max_tokens.min(self.seq.remaining), |best, row| {
                let id = sample(self.params, pos, best, row)?;
                pos += 1;
                Ok(Some(id))
            })?;
            self.steps += 1;
            self.seq.commit(&self.tokens);
        }
        Ok(Some(&self.tokens))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn correction_commits_only_verified_inputs() {
        let mut seq = Sequence {
            slot: 0,
            pos: 4,
            last: 12,
            previous: 11,
            anchor: 13,
            remaining: 16,
        };
        let mut input = Input::default();
        input.ids[..8].copy_from_slice(&[13, 14, END_OF_TEXT, 16, 17, 18, 19, 20]);
        let mut block = Block {
            input,
            output: Output {
                best: [bs_candidate_t { score: 0., id: 0 }; 64],
                proposals: [0; 56],
            },
            width: 8,
            logits: vec![],
        };
        let mut answers = [14, END_OF_TEXT, 42].into_iter();
        let ids = block
            .verify(0, 8, |_, _| Ok(Some(answers.next().unwrap())))
            .unwrap();
        assert_eq!(ids, [14, END_OF_TEXT, 42]);
        seq.commit(&ids);
        assert_eq!((seq.anchor, seq.pos, seq.remaining), (42, 7, 13));
        assert_eq!(seq.history().unwrap(), History::default());
        seq.commit(&[90]);
        assert_eq!(
            seq.history().unwrap(),
            History::new(42, END_OF_TEXT).unwrap()
        );
    }

    #[test]
    fn cancellation_and_clipping_do_not_sample_suffix() {
        let mut input = Input::default();
        input.ids[8..16].copy_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7]);
        let mut block = Block {
            input,
            output: Output {
                best: [bs_candidate_t { score: 0., id: 1 }; 64],
                proposals: [0; 56],
            },
            width: 8,
            logits: vec![],
        };
        let mut n = 0;
        assert_eq!(
            block
                .verify(1, 8, |_, _| {
                    n += 1;
                    Ok((n < 3).then_some(n))
                })
                .unwrap(),
            [1, 2]
        );
        assert_eq!(n, 3);
        let mut n = 0;
        assert_eq!(
            block
                .verify(1, 1, |_, _| {
                    n += 1;
                    Ok(Some(n))
                })
                .unwrap(),
            [1]
        );
        assert_eq!(n, 1);
    }
}
