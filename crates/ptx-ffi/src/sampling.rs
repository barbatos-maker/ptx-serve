//! Sparse DFlash2 verification on the host. The target supplies one processed
//! logit row per hypothetical prefix, including the final bonus row. Target
//! temperature and filters have already been applied.

use super::{BS_INVALID_ARGUMENT, Error};

#[derive(Clone, Debug)]
pub struct DraftStep {
    pub proposal: i32,
    pub ids: [i32; 16],
    /// The selector's actual conditional row before temperature.
    pub scores: [f32; 16],
}

#[derive(Debug, PartialEq, Eq)]
pub struct Verification {
    pub accepted: usize,
    /// Accepted prefix followed by a replacement or bonus. Commit exactly
    /// accepted + 1 inputs including the old anchor. Stop checks are external.
    pub tokens: Vec<i32>,
}

fn uniform(seed: u64, position: u64) -> f32 {
    let (mut x, mut y, mut z, mut w) = (position as u32, (position >> 32) as u32, 0, 0);
    let (mut a, mut b) = (seed as u32, (seed >> 32) as u32);
    for _ in 0..10 {
        let lo = 0xd2511f53u64 * u64::from(x);
        let hi = 0xcd9e8d57u64 * u64::from(z);
        (x, y, z, w) = (
            (hi >> 32) as u32 ^ y ^ a,
            hi as u32,
            (lo >> 32) as u32 ^ w ^ b,
            lo as u32,
        );
        a = a.wrapping_add(0x9e3779b9);
        b = b.wrapping_add(0xbb67ae85);
    }
    let bits = if x >> 31 == 0 { x } else { !x };
    (bits as f32).max(1.) * 4.656_612_7e-10
}

fn gumbel(seed: u64, position: u64, id: u32) -> f32 {
    let mut h = 0u32;
    for word in [seed as u32, (seed >> 32) as u32, position as u32, id] {
        let k = word
            .wrapping_mul(0xcc9e2d51)
            .rotate_left(15)
            .wrapping_mul(0x1b873593);
        h = (h ^ k)
            .rotate_left(13)
            .wrapping_mul(5)
            .wrapping_add(0xe6546b64);
    }
    h ^= 16;
    h = (h ^ (h >> 16)).wrapping_mul(0x85ebca6b);
    h = (h ^ (h >> 13)).wrapping_mul(0xc2b2ae35);
    h ^= h >> 16;
    let u = (h >> 16) as f32 / 65536. + ((h & 65535) as f32 + 0.5) / 4294967296.;
    let neglog = if u < 0.25 {
        let mut poly = 1f32 / 8.;
        for i in (1..8).rev() {
            poly = poly.mul_add(u, 1. / i as f32);
        }
        u * poly
    } else {
        -(1. - u).max(1. / 16777216.).ln()
    };
    -neglog.ln()
}

fn lse(row: &[f32]) -> Result<f32, Error> {
    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !m.is_finite() || row.iter().any(|v| v.is_nan()) {
        return Err(Error(BS_INVALID_ARGUMENT));
    }
    Ok(m + row.iter().map(|v| (v - m).exp()).sum::<f32>().ln())
}

pub(crate) fn pick(row: &[f32], seed: u64, pos: u64, greedy: bool) -> Result<i32, Error> {
    let mut best = f32::NEG_INFINITY;
    let mut id = None;
    for (i, &v) in row.iter().enumerate() {
        if v == f32::NEG_INFINITY {
            continue;
        }
        if !v.is_finite() {
            return Err(Error(BS_INVALID_ARGUMENT));
        }
        let value = if greedy {
            v
        } else {
            v + gumbel(seed, pos, i as u32)
        };
        if value > best {
            best = value;
            id = Some(i as i32);
        }
    }
    id.ok_or(Error(BS_INVALID_ARGUMENT))
}

/// Validate up to fifteen drafts. Use zero draft temperature for a deterministic
/// proposal. Set greedy_target for target argmax verification. A placeholder
/// proposal of -1 samples its target row directly.
pub fn verify(
    target: &[&[f32]],
    draft: &[DraftStep],
    draft_temperature: f32,
    greedy_target: bool,
    seed: u64,
    start: u64,
) -> Result<Verification, Error> {
    let bad = Error(BS_INVALID_ARGUMENT);
    if draft.len() > 15
        || target.len() != draft.len() + 1
        || !draft_temperature.is_finite()
        || draft_temperature < 0.
        || start.checked_add(draft.len() as u64).is_none()
    {
        return Err(bad);
    }
    let mut tokens = Vec::with_capacity(draft.len() + 1);
    for (step, &row) in target.iter().enumerate() {
        let pos = start + step as u64;
        if row.len() != target[0].len() || row.len() > 202048 {
            return Err(bad);
        }
        let proposal = draft.get(step).map_or(-1, |d| d.proposal);
        if proposal < -1 || proposal >= row.len() as i32 {
            return Err(bad);
        }
        if proposal == -1 || greedy_target {
            let token = pick(row, seed, pos, greedy_target)?;
            tokens.push(token);
            if token == proposal {
                continue;
            }
        } else {
            let d = &draft[step];
            let col = d.ids.iter().position(|&i| i == proposal).ok_or(bad)?;
            for (j, &id) in d.ids.iter().enumerate() {
                if id < 0 || id >= row.len() as i32 || d.ids[..j].contains(&id) {
                    return Err(bad);
                }
            }
            let mut q = [f32::NEG_INFINITY; 16];
            if draft_temperature == 0. {
                q[col] = 0.;
            } else {
                q = d.scores.map(|x| x / draft_temperature);
                let z = lse(&q)?;
                for v in &mut q {
                    *v -= z;
                }
            }
            if !q[col].is_finite() {
                return Err(bad);
            }
            let z = lse(row)?;
            if row[proposal as usize] - z > uniform(seed, pos).ln() + q[col] {
                tokens.push(proposal);
                continue;
            }
            // Keep the full vocabulary outside the 16 sparse entries.
            let mut correction: Vec<_> = row.iter().map(|v| v - z).collect();
            for (&id, &lq) in d.ids.iter().zip(&q) {
                let lp = &mut correction[id as usize];
                *lp = if lq < *lp {
                    *lp + (-(lq - *lp).exp()).ln_1p()
                } else {
                    f32::NEG_INFINITY
                };
            }
            // Rounded probabilities can exhaust the positive residual.
            let weights = if correction.iter().all(|&x| x == f32::NEG_INFINITY) {
                row
            } else {
                &correction
            };
            tokens.push(pick(weights, seed, pos, false)?);
        }
        return Ok(Verification {
            accepted: step,
            tokens,
        });
    }
    unreachable!("the bonus row ends verification")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounded_away_residual_samples_target() {
        // Identical uniform laws. The large additive constant makes f32
        // logsumexp round ln(16) up to 3, so rejection is reachable.
        let row = [4194304.; 16];
        let d = DraftStep {
            proposal: 0,
            ids: std::array::from_fn(|i| i as i32),
            scores: [0.; 16],
        };
        let seed = (0..100).find(|&s| uniform(s, 0) > 0.9).unwrap();
        let result = verify(&[&row, &row], &[d], 1., false, seed, 0).unwrap();
        assert_eq!(result.accepted, 0);
        assert_eq!(result.tokens, [pick(&row, seed, 0, false).unwrap()]);
    }
}
