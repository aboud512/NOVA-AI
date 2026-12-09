//! Seeded sampling over the logits path — Phase 6, unit P6-W4.
//!
//! Executes `INFERENCE_ENGINE_SPEC.md` §7 (Sampling) **literally**. The
//! strategies, in the canonical order the spec fixes — because a different
//! order yields a different token from the same logits — are:
//!
//! ```text
//! 1) repetition_penalty — applied to the logits first
//!    (logit ≥ 0 ⇒ logit /= penalty; logit < 0 ⇒ logit *= penalty; ≥ 1.0);
//! 2) temperature       — division after the penalty (== 0.0 ⇒ greedy;
//!    first-max tie-break — the lead ruling of 2026-11-14, mirroring
//!    `reduce.argmax`); < 0.0 refused;
//! 3) softmax           — shift-by-max, stable;
//! 4) top-k             — keep the k highest ids (0 = disabled);
//! 5) top-p             — keep the smallest prefix whose cumulative
//!    probability reaches p (1.0 = disabled);
//! 6) min-p             — drop every token with prob < min_p × p_max
//!    (0.0 = disabled);
//! 7) selection         — multinomial over the surviving weights via the
//!    seeded RNG, or argmax at temperature == 0.0.
//! ```
//!
//! # The seeded RNG
//!
//! An explicit seed is **always required** — there is no seedless path.
//! The stream is `splitmix64(seed)`, the same algorithm backing
//! `nova-vm`'s `rand.*` ops (see `crates/nova-vm/src/ops.rs`); it is
//! documented here as **nova-sampling-v1** and is part of the
//! reproducibility contract: same seed, same stream, same logits, same
//! reduction order ⇒ same token sequence. Nothing in this module reads the
//! OS, the clock, or any ambient randomness.
//!
//! # Refusals
//!
//! | Condition | Code |
//! |---|---|
//! | `repetition_penalty < 1.0` (or non-finite) | `NOVA2002` `value_out_of_range` |
//! | `temperature < 0.0` (or non-finite) | `NOVA2002` |
//! | `top_p` outside `(0, 1.0]` (or non-finite) | `NOVA2002` |
//! | `min_p` outside `[0, 1)` (or non-finite) | `NOVA2002` |
//! | `logits` empty | `NOVA2104` |
//! | any `NaN` / `Inf` in `logits` | `NOVA7011` `numeric_trap` |
//! | any `seen_ids` id ≥ `logits.len()` | `NOVA2104` |
//!
//! # Determinism
//!
//! No hash-map ordering anywhere (survivor sets are built with sorting keys
//! that include the index); no iteration over unordered collections; no
//! external randomness. The output is a pure function of the seed, the
//! logits bytes, the `seen_ids` and the configuration.
//!
//! # Integration note (recorded, not resolved here)
//!
//! The synthetic model's vocabulary is `64` while the synthetic tokenizer's
//! alphabet is `262` — a full text→ids→model path is constrained to ids
//! `< 64` and will be recorded at P6-W6. **This unit operates on logits
//! directly; no tokenizer appears on this path.**

use nova_errors::Diagnostic;

/// The sampling configuration, in the canonical §7 field order.
///
/// `Default`: penalty 1.0 · temperature 1.0 · `top_k = 0` (disabled) ·
/// `top_p = 1.0` (disabled) · `min_p = 0.0` (disabled).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingConfig {
    /// Repetition penalty, applied first to the logits of observed ids. `≥ 1.0`; `1.0` disables.
    pub repetition_penalty: f32,
    /// Softmax temperature. `≥ 0.0`; `0.0` selects greedily; default `1.0`.
    pub temperature: f32,
    /// Keep the `k` highest ids after the temperature step. `0` disables.
    pub top_k: u32,
    /// Nucleus: keep the smallest prefix whose cumulative probability reaches `p`. `(0, 1.0]`; `1.0` disables.
    pub top_p: f32,
    /// Keep every token with probability `≥ min_p × p_max`. `[0, 1)`; `0.0` disables.
    pub min_p: f32,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        SamplingConfig {
            repetition_penalty: 1.0,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        }
    }
}

impl SamplingConfig {
    fn validate(&self) -> Result<(), Diagnostic> {
        if !(self.repetition_penalty.is_finite() && self.repetition_penalty >= 1.0) {
            return Err(Diagnostic::new(
                "NOVA2002",
                format!("repetition_penalty {} is outside the permitted range (finite, ≥ 1.0)", self.repetition_penalty),
            ));
        }
        if !(self.temperature.is_finite() && self.temperature >= 0.0) {
            return Err(Diagnostic::new(
                "NOVA2002",
                format!("temperature {} is outside the permitted range (finite, ≥ 0.0)", self.temperature),
            ));
        }
        if !(self.top_p.is_finite() && self.top_p > 0.0 && self.top_p <= 1.0) {
            return Err(Diagnostic::new(
                "NOVA2002",
                format!("top_p {} is outside the permitted range (0, 1.0]", self.top_p),
            ));
        }
        if !(self.min_p.is_finite() && self.min_p >= 0.0 && self.min_p < 1.0) {
            return Err(Diagnostic::new(
                "NOVA2002",
                format!("min_p {} is outside the permitted range [0, 1)", self.min_p),
            ));
        }
        Ok(())
    }
}

/// SplitMix64 — the seeded generator backing the sampling path.
///
/// The same algorithm as `nova-vm`'s `rand.*` ops, documented at the call
/// site as **nova-sampling-v1**. Uniform draws are taken from the high 53
/// bits, in `[0, 1)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// A stream seeded with `seed`. Any `u64` is a valid seed.
    pub fn new(seed: u64) -> Self {
        SplitMix64 { state: seed }
    }

    /// The next `u64` of the stream.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform draw in `[0, 1)`.
    pub fn uniform_open01(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }
}

/// The seeded sampler. **A seed is always required**; there is no seedless
/// path and no ambient source of randomness.
pub struct Sampler {
    seed: u64,
    rng: SplitMix64,
}

impl Sampler {
    /// A sampler drawing from the `splitmix64(seed)` stream (nova-sampling-v1).
    pub fn from_seed(seed: u64) -> Self {
        Sampler {
            seed,
            rng: SplitMix64::new(seed),
        }
    }

    /// The seed this sampler draws from.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Sample one token id from `logits`, applying the §7 canonical order.
    ///
    /// See the module documentation for the exact sequence and the refusal
    /// codes. Never panics; every arithmetic step is checked.
    pub fn sample(
        &mut self,
        logits: &[f32],
        seen_ids: &[u32],
        cfg: &SamplingConfig,
    ) -> Result<u32, Diagnostic> {
        cfg.validate()?;
        if logits.is_empty() {
            return Err(Diagnostic::new(
                "NOVA2104",
                "sampling requires at least one logit",
            ));
        }
        for (position, &value) in logits.iter().enumerate() {
            if !value.is_finite() {
                return Err(Diagnostic::new(
                    "NOVA7011",
                    format!("logit at position {position} is {value}; NaN and Inf are not permitted"),
                ));
            }
        }
        for &id in seen_ids {
            if id as usize >= logits.len() {
                return Err(Diagnostic::new(
                    "NOVA2104",
                    format!("seen id {id} is outside the logits range ({})", logits.len()),
                ));
            }
        }

        let mut work = logits.to_vec();

        // 1) repetition_penalty — first, logits of observed ids only.
        if cfg.repetition_penalty != 1.0 {
            for &id in seen_ids {
                let value = &mut work[id as usize];
                if *value >= 0.0 {
                    *value /= cfg.repetition_penalty;
                } else {
                    *value *= cfg.repetition_penalty;
                }
            }
        }

        // 2) temperature — after the penalty. == 0.0 selects greedy.
        if cfg.temperature == 0.0 {
            return Ok(argmax_first(&work) as u32);
        }
        for value in work.iter_mut() {
            *value /= cfg.temperature;
        }

        // 3) softmax — shift by the maximum, stable.
        let maximum = work.iter().copied().fold(f32::MIN, f32::max);
        let mut probs: Vec<f32> = work.iter().map(|v| (v - maximum).exp()).collect();
        let sum: f32 = probs.iter().sum();
        for p in probs.iter_mut() {
            *p /= sum;
        }

        // 4) top-k — keep the k highest ids; ties cut by index order.
        if cfg.top_k > 0 && (cfg.top_k as usize) < probs.len() {
            let keep = top_k_keep_mask(&probs, cfg.top_k as usize);
            for (i, p) in probs.iter_mut().enumerate() {
                if !keep[i] {
                    *p = 0.0;
                }
            }
        }

        // 5) top-p — smallest prefix whose cumulative probability reaches p.
        if cfg.top_p < 1.0 {
            let keep = top_p_keep_mask(&probs, cfg.top_p);
            for (i, p) in probs.iter_mut().enumerate() {
                if !keep[i] {
                    *p = 0.0;
                }
            }
        }

        // 6) min-p — drop every token with prob < min_p × p_max (survivors).
        if cfg.min_p > 0.0 {
            let p_max = probs.iter().copied().fold(0.0f32, f32::max);
            let floor = cfg.min_p * p_max;
            for p in probs.iter_mut() {
                if *p < floor {
                    *p = 0.0;
                }
            }
        }

        // 7) selection — multinomial over the surviving weights.
        // The total is positive: the surviving set always contains the
        // running maximum (its weight is at least any floor below it).
        let total: f64 = probs.iter().map(|p| f64::from(*p)).sum();
        let draw = self.rng.uniform_open01() * total;
        let mut accumulated = 0.0f64;
        for (i, p) in probs.iter().enumerate() {
            accumulated += f64::from(*p);
            if draw < accumulated {
                return Ok(i as u32);
            }
        }
        // Numerical edge: draw == total lands on the last survivor.
        Ok((probs.len() - 1) as u32)
    }
}

/// First index of the maximum value — ties resolve to the first occurrence
/// (the lead ruling of 2026-11-14, mirroring `reduce.argmax`).
fn argmax_first(logits: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    best
}

/// The `k` highest-probability indices, ties cut by lower index.
fn top_k_keep_mask(probs: &[f32], k: usize) -> Vec<bool> {
    let mut indexed: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    let mut keep = vec![false; probs.len()];
    for &(i, _) in indexed.iter().take(k) {
        keep[i] = true;
    }
    keep
}

/// The smallest prefix (by descending probability, ties by lower index)
/// whose cumulative probability reaches `p`.
fn top_p_keep_mask(probs: &[f32], p: f32) -> Vec<bool> {
    let mut indexed: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    let mut keep = vec![false; probs.len()];
    let mut cumulative = 0.0f32;
    for &(i, probability) in &indexed {
        cumulative += probability;
        keep[i] = true;
        if cumulative >= p {
            break;
        }
    }
    keep
}
