use super::*;
use std::time::Instant;

#[derive(Debug, Serialize)]
pub struct Generation {
    pub tokens: Vec<Vec<u32>>,
    pub first_logits: Vec<Vec<f32>>,
    pub accepted: Vec<Vec<usize>>,
    pub prefill_s: f64,
    pub decode_s: f64,
}

/// Return stable global top-20 logprobs from a gathered vocabulary row.
pub fn top20(logits: &[f32]) -> Result<Vec<(u32, f64)>> {
    if logits.len() != VOCAB || !logits.iter().all(|x| x.is_finite()) {
        return Err("expected one finite Muse vocabulary row".into());
    }
    let z = logsumexp(logits);
    let mut best: Vec<(u32, f64)> = Vec::with_capacity(21);
    for (id, &x) in logits.iter().enumerate() {
        let lp = x as f64 - z;
        if best.len() == 20 && lp <= best[19].1 {
            continue;
        }
        let j = best.partition_point(|&(_, v)| v >= lp);
        best.insert(j, (id as u32, lp));
        best.truncate(20);
    }
    Ok(best)
}
fn sample(params: Sampling, slot: usize, pos: usize, best: u32, row: &[f32]) -> Result<u32> {
    if params.temperature == 0. {
        return Ok(best);
    }
    let scaled: Vec<_> = row.iter().map(|x| x / params.temperature).collect();
    Ok(crate::sampling::pick(
        &scaled,
        params.seed.wrapping_add(slot as u64),
        pos as u64,
        false,
    )? as u32)
}
#[derive(Clone, Copy)]
struct Sequence {
    slot: usize,
    prompt: usize,
    pos: usize,
    token: u32,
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
            || (params.dflash && self.draft.is_none())
            || !params.temperature.is_finite()
            || params.temperature < 0.
            || prompt.iter().any(|&v| v as usize >= VOCAB)
        {
            return Err("invalid Muse prompt, context or sampling parameters".into());
        }
        let mut input = Input::default();
        input.seq[0] = slot as i32;
        let chunk_size = if self.qat { ROWS } else { 128 };
        for (chunk_no, chunk) in prompt.chunks(chunk_size).enumerate() {
            let pos = chunk_no * chunk_size;
            input.pos[0] = pos as i32;
            input.ids[..chunk.len()].copy_from_slice(chunk);
            input.pitch = (pos + chunk.len()) as i32;
            let last = pos + chunk.len() == prompt.len();
            let (out, logits) = self.run(
                &input,
                1,
                chunk.len(),
                i32::from(params.dflash),
                last,
                last && (read || params.temperature != 0.),
            )?;
            if last {
                let token = sample(
                    params,
                    slot,
                    prompt.len() - 1,
                    out.best[0].id as u32,
                    &logits,
                )?;
                return Ok((
                    Sequence {
                        slot,
                        prompt: prompt.len(),
                        pos: prompt.len(),
                        token,
                    },
                    logits,
                ));
            }
        }
        unreachable!()
    }
    fn decode(&mut self, seqs: &[Sequence], read: bool) -> Result<(Output, Vec<f32>)> {
        let mut input = Input::default();
        for (j, s) in seqs.iter().enumerate() {
            input.seq[j] = s.slot as i32;
            input.ids[j] = s.token;
            input.pos[j] = s.pos as i32;
            // Match eager B=1's prompt + 512 attention pitch. Grow in
            // slabs so graph reuse is independent of the current position.
            let pitch = if self.qat {
                (s.pos + 16).next_multiple_of(384)
            } else if seqs.len() == 1 {
                s.prompt + (s.pos + 1 - s.prompt).next_multiple_of(512)
            } else {
                (s.pos + 1).next_multiple_of(512)
            };
            input.pitch = input
                .pitch
                .max(pitch.min(self.config.max_model_len.next_multiple_of(128)) as i32);
        }
        self.run(&input, seqs.len(), 1, 0, true, read)
    }
    fn block(
        &mut self,
        seqs: &[Sequence],
        params: Sampling,
        read: bool,
    ) -> Result<(Output, Vec<f32>)> {
        let mut input = Input {
            seed: params.seed,
            temperature: params.temperature,
            ..Input::default()
        };
        for (j, s) in seqs.iter().enumerate() {
            input.seq[j] = s.slot as i32;
            input.pos[j] = s.pos as i32;
            input.ids[16 * j] = s.token;
            input.ids[16 * j + 1..16 * (j + 1)].fill(201818);
            let pitch = (s.pos + 16).next_multiple_of(384);
            input.pitch = input
                .pitch
                .max(pitch.min(self.config.max_model_len.next_multiple_of(128)) as i32);
        }
        self.run(&input, seqs.len(), 16, 2, true, read)
    }

    fn advance(&mut self, seqs: &[Sequence], params: Sampling) -> Result<Vec<Vec<u32>>> {
        let read = params.temperature > 0.;
        let spec = params.dflash && seqs.iter().all(|s| s.pos + 16 <= self.config.max_model_len);
        let (out, mut logits) = if spec {
            self.block(seqs, params, read)?
        } else {
            self.decode(seqs, read)?
        };
        seqs.iter()
            .enumerate()
            .map(|(j, s)| {
                if !spec {
                    let row = if read {
                        &logits[j * VOCAB..(j + 1) * VOCAB]
                    } else {
                        &[]
                    };
                    return Ok(vec![sample(
                        params,
                        s.slot,
                        s.pos,
                        out.best[j].id as u32,
                        row,
                    )?]);
                }
                let first = j * 15;
                if !read {
                    let mut tokens = Vec::with_capacity(16);
                    for i in 0..16 {
                        let id = out.best[j * 16 + i].id as u32;
                        tokens.push(id);
                        if i == 15 || id != out.proposals[first + i] {
                            break;
                        }
                    }
                    return Ok(tokens);
                }
                let steps: Vec<_> = (first..first + 15)
                    .map(|i| {
                        let row = &out.conditional[16 * i..16 * (i + 1)];
                        crate::sampling::DraftStep {
                            proposal: out.proposals[i] as i32,
                            ids: std::array::from_fn(|k| row[k].id),
                            scores: std::array::from_fn(|k| row[k].score),
                        }
                    })
                    .collect();
                let rows = &mut logits[j * 16 * VOCAB..(j + 1) * 16 * VOCAB];
                for x in rows.iter_mut() {
                    *x /= params.temperature;
                }
                let verified = crate::sampling::verify(
                    &rows
                        .as_chunks::<VOCAB>()
                        .0
                        .iter()
                        .map(|v| v.as_slice())
                        .collect::<Vec<_>>(),
                    &steps,
                    params.temperature,
                    false,
                    params.seed.wrapping_add(s.slot as u64),
                    s.pos as u64,
                )?;
                Ok(verified.tokens.into_iter().map(|x| x as u32).collect())
            })
            .collect()
    }

    /// Replay a fixed prefix, returning each greedy prediction before
    /// replacing its input with the supplied reference continuation.
    pub fn teacher_force(
        &mut self,
        prompt: &[u32],
        tokens: &[u32],
    ) -> Result<(Vec<f32>, Vec<u32>)> {
        if tokens.is_empty() || tokens.iter().any(|&x| x as usize >= VOCAB) {
            return Err("invalid continuation".into());
        }
        let (mut seq, logits) = self.prefill(prompt, 0, tokens.len(), Sampling::default(), true)?;
        let mut ids = vec![seq.token];
        for &token in &tokens[..tokens.len() - 1] {
            seq.token = token;
            ids.push(self.decode(std::slice::from_ref(&seq), false)?.0.best[0].id as u32);
            seq.pos += 1;
        }
        Ok((logits, ids))
    }
    /// Compute a prompt's top-20 without transferring the vocabulary to the host.
    pub fn next_token_top_logprobs(&mut self, prompt: &[u32]) -> Result<Vec<(u32, f64)>> {
        self.prefill(prompt, 0, 0, Sampling::default(), false)?;
        self.last_top20(0)
    }
    fn last_top20(&mut self, row: usize) -> Result<Vec<(u32, f64)>> {
        let mut c = [bs_candidate_t { score: 0., id: 0 }; 40];
        let mut sums = [0.0_f32; 2];
        // SAFETY: exclusive access following a batch-one head. Two complete
        // rank records are copied before this call returns.
        check(unsafe { bs_muse_top20(self.raw, row as i32, c.as_mut_ptr(), sums.as_mut_ptr()) })?;
        let max = f64::from(c[0].score.max(c[20].score));
        let z = max
            + (0..2)
                .map(|i| f64::from(sums[i]) * (f64::from(c[i * 20].score) - max).exp())
                .sum::<f64>()
                .ln();
        c.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.id.cmp(&b.id))
        });
        Ok(c[..20]
            .iter()
            .map(|v| (v.id as u32, f64::from(v.score) - z))
            .collect())
    }
    pub fn forward(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        Ok(self.prefill(prompt, 0, 0, Sampling::default(), true)?.1)
    }
    /// Fixed-length generation, including EOS. Streaming callers can stop
    /// on either text EOS via the callback without another decode step.
    pub fn generate(
        &mut self,
        prompts: &[&[u32]],
        count: usize,
        params: Sampling,
        read_first: bool,
    ) -> Result<Generation> {
        if prompts.is_empty() || prompts.len() > self.config.max_batch || count == 0 {
            return Err("invalid Muse batch or token count".into());
        }
        let start = Instant::now();
        let mut seqs: Vec<Sequence> = vec![];
        let mut first_logits: Vec<Vec<f32>> = vec![];
        let mut tokens = vec![];
        for (i, prompt) in prompts.iter().enumerate() {
            // Identical prompts within a batch can share prefill. They have
            // independent target pages and draft rings throughout decode.
            let previous = prompts[..i]
                .iter()
                .position(|p| p == prompt)
                .filter(|_| self.qat && params.temperature == 0.);
            let (seq, logits) = if let Some(src) = previous {
                // SAFETY: src was prefilled above. Both indices are within
                // max_batch and the native copy completes on both streams.
                if let Err(err) = check(unsafe {
                    bs_muse_fork(
                        self.raw,
                        src as i32,
                        i as i32,
                        prompt.len() as i32,
                        params.dflash.into(),
                    )
                }) {
                    self.state = State::Faulted;
                    return Err(err.into());
                }
                (
                    Sequence {
                        slot: i,
                        ..seqs[src]
                    },
                    if read_first {
                        first_logits[src].clone()
                    } else {
                        vec![]
                    },
                )
            } else {
                self.prefill(prompt, i, count, params, read_first)?
            };
            tokens.push(vec![seq.token]);
            seqs.push(seq);
            if read_first {
                first_logits.push(logits);
            }
        }
        let prefill_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut accepted = vec![];
        let mut params = params;
        while count > 1 && !seqs.is_empty() {
            // Compact work rows without moving the two KV caches or changing
            // the per-sequence RNG. Once we stop projecting draft context
            // near a capacity boundary, finish the batch on target alone.
            params.dflash &= seqs.iter().all(|s| s.pos + 16 <= self.config.max_model_len);
            let mut step = vec![0; tokens.len()];
            let round = self.advance(&seqs, params)?;
            for (s, next) in seqs.iter_mut().zip(round) {
                let ids = &mut tokens[s.slot];
                let take = next.len().min(count - ids.len());
                step[s.slot] = next.len() - 1;
                ids.extend_from_slice(&next[..take]);
                s.pos += take;
                s.token = next[take - 1];
            }
            seqs.retain(|s| tokens[s.slot].len() < count);
            accepted.push(step);
        }
        Ok(Generation {
            tokens,
            first_logits,
            prefill_s,
            decode_s: start.elapsed().as_secs_f64(),
            accepted,
        })
    }
    pub fn session(
        &mut self,
        prompt: &[u32],
        count: usize,
        params: Sampling,
    ) -> Result<Session<'_>> {
        if count == 0 {
            return Err("empty generation".into());
        }
        let (seq, _) = self.prefill(prompt, 0, count, params, false)?;
        Ok(Session {
            engine: self,
            seq,
            params,
            remaining: count,
            first: true,
            published: Vec::new(),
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
        let (mut seq, mut row) = self.prefill(
            prompt,
            0,
            count,
            Sampling {
                dflash: draft,
                ..Sampling::default()
            },
            true,
        )?;
        let Some(id) = select(&mut row)? else {
            return Ok(());
        };
        if id as usize >= VOCAB {
            return Err("selected ID out of range".into());
        }
        seq.token = id;
        let mut left = count - 1;
        while left > 0 {
            // Arbitrary stateful logits processors own the target sampling
            // law. Only visit rows whose hypothetical prefix is still valid.
            let spec = draft && seq.pos + 16 <= self.config.max_model_len;
            let (out, mut scores) = if spec {
                self.block(std::slice::from_ref(&seq), Sampling::default(), true)?
            } else {
                self.decode(std::slice::from_ref(&seq), true)?
            };
            for (i, row) in scores
                .as_chunks_mut::<VOCAB>()
                .0
                .iter_mut()
                .take(left)
                .enumerate()
            {
                let Some(id) = select(row)? else {
                    return Ok(());
                };
                if id as usize >= VOCAB {
                    return Err("selected ID out of range".into());
                }
                seq.pos += 1;
                seq.token = id;
                left -= 1;
                if !spec || i == 15 || out.proposals[i] != id {
                    break;
                }
            }
        }
        Ok(())
    }
}
/// Sequence zero stays resident across calls. Drop cancels immediately.
pub struct Session<'a> {
    engine: &'a mut Engine,
    seq: Sequence,
    params: Sampling,
    remaining: usize,
    first: bool,
    published: Vec<u32>,
}
impl Session<'_> {
    /// Scores associated with the next prediction or the last emitted token.
    pub fn top_logprobs(&mut self) -> Result<Vec<(u32, f64)>> {
        self.engine
            .last_top20(self.published.len().saturating_sub(1))
    }
    pub fn decode_steps(&self) -> usize {
        self.seq.pos - self.seq.prompt
    }
    pub fn step(&mut self, max_tokens: usize) -> Result<Option<&[u32]>> {
        if max_tokens == 0 {
            return Err("empty step".into());
        }
        if self.remaining == 0 {
            return Ok(None);
        }
        if self.first {
            self.first = false;
            self.published.push(self.seq.token);
        } else {
            let mut ids = self
                .engine
                .advance(std::slice::from_ref(&self.seq), self.params)?
                .remove(0);
            ids.truncate(max_tokens.min(self.remaining));
            // Both caches are addressed by this absolute position. Rejected
            // suffixes remain private and are overwritten before being read.
            self.seq.pos += ids.len();
            self.seq.token = *ids.last().unwrap();
            self.published = ids;
        }
        self.remaining -= self.published.len();
        Ok(Some(&self.published))
    }
}
