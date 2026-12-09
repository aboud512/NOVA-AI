//! AutoTuning: candidate kernels, **measured** selection, per-profile cache.
//!
//! The autotuner enumerates the candidate kernel tiers available on the
//! host, **measures** each candidate's execution of the given operation on
//! the given inputs (warm-up, repeated timed repetitions, median), selects
//! the fastest that agrees with the Scalar reference within the published
//! tolerance (`TENSOR_ENGINE_SPEC.md` §7 — elementwise and reductions), and
//! caches the winner **per (shape class, hardware profile)**. If no
//! candidate agrees with the reference, the tier falls back to Scalar.
//!
//! # Measurement, and what it is not
//!
//! Timings are [`std::time::Instant`] readings taken inside a single tuning
//! run; candidates are only compared against each other. The recorded
//! `relative_cost` (candidate median / Scalar median) is meaningful only
//! within one tuning run on one machine — it is **not** a published
//! benchmark figure, no artefact is emitted, no throughput is claimed, and
//! the result is never printed anywhere.
//!
//! # Determinism
//!
//! The cache key is the shape class (plus the profile captured at process
//! start); a cache hit returns the recorded winner. Across executions of
//! the tuning procedure the measured ordering may vary with machine state;
//! the tolerance check does not. Callers that need a deterministic tier
//! must still force one (`Policy::ForceScalar` et al.) — this module is a
//! tuning aid, not a determinism mechanism.

#![forbid(unsafe_code)]

use std::time::Instant;

use crate::adaptive::{AdaptiveIntelligence, ShapeClass};
use crate::dispatch::{dispatch_arith, dispatch_reduce, Policy, Tier};
use crate::sse2::{ArithOp, ReduceOp};
use nova_errors::Diagnostic;

/// The registered code of an autotune failure (`NOVA6004` `kernel_not_found`
/// when no candidate could be served).
pub const AUTOTUNE_FAILED: &str = "NOVA6004";

/// Warm-up repetitions before measuring (PROPOSED).
pub const WARMUP_REPS: u32 = 3;
/// Timed repetitions per candidate (PROPOSED, odd so a median exists).
pub const TIMED_REPS: u32 = 9;

/// A candidate kernel tier to tune.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateTier {
    Scalar,
    Sse2,
    Avx2,
}

/// The result of autotuning: the chosen tier and its measured relative
/// cost (candidate median / Scalar median, within this run only).
#[derive(Debug, Clone)]
pub struct AutotuneResult {
    pub tier: Tier,
    /// Candidate median / Scalar median observed in this tuning run.
    /// Meaningful only within the run; may be `< 1` (faster), `1`, or
    /// `> 1` (slower). Never a published figure.
    pub relative_cost: f64,
    /// Whether the candidate agreed with the Scalar reference within the
    /// published tolerance.
    pub within_tolerance: bool,
    /// The candidate's median nanos per execution in this run.
    pub median_nanos: u128,
}

/// The auto-tuner: caches per (shape class, hardware profile) the winning
/// candidate tier.
#[derive(Debug)]
pub struct Autotuner {
    /// Cache: (shape class, profile id) -> the winning candidate.
    cache: std::collections::HashMap<(ShapeClass, String), AutotuneResult>,
    profile_id: String,
}

impl Autotuner {
    /// Creates a new autotuner with an empty cache.
    pub fn new() -> Self {
        Self::with_profile(host_profile_id())
    }

    /// Creates an autotuner pinned to a profile id (used for cache keys).
    pub fn with_profile(profile_id: String) -> Self {
        Autotuner {
            cache: std::collections::HashMap::new(),
            profile_id,
        }
    }

    /// Default autotuner.
    pub fn default() -> Self {
        Autotuner::new()
    }

    /// Tunes an arithmetic operation; result cached per shape class.
    pub fn tune_arith(
        &mut self,
        shape_class: ShapeClass,
        a: &[f32],
        b: Option<&[f32]>,
        op: ArithOp,
    ) -> Result<AutotuneResult, Diagnostic> {
        let key = (shape_class, self.profile_id.clone());
        if let Some(result) = self.cache.get(&key) {
            return Ok(result.clone());
        }
        let result = self.tune_arith_uncached(shape_class, a, b, op)?;
        self.cache.insert(key, result.clone());
        Ok(result)
    }

    fn tune_arith_uncached(
        &self,
        _shape_class: ShapeClass,
        a: &[f32],
        b: Option<&[f32]>,
        op: ArithOp,
    ) -> Result<AutotuneResult, Diagnostic> {
        let candidates = self.available_candidates();
        if candidates.is_empty() {
            return Err(Diagnostic::new(
                AUTOTUNE_FAILED,
                "no candidate kernel tier is available on this host",
            ));
        }

        // The Scalar reference output (ground truth for the tolerance check).
        let scalar_out = dispatch_arith(a, b, op, Policy::ForceScalar)?.0;

        let mut measured: Vec<(Tier, AutotuneResult)> = Vec::with_capacity(candidates.len());
        for &(tier, policy) in &candidates {
            let reference = dispatch_arith(a, b, op, policy)?;
            let within = within_tolerance_arith(&reference.0, &scalar_out);
            let (within, median_nanos) = if within {
                (true, time_arith(a, b, op, policy)?)
            } else {
                (false, 0)
            };
            measured.push((
                tier,
                AutotuneResult {
                    tier,
                    relative_cost: 1.0, // filled in below
                    within_tolerance: within,
                    median_nanos,
                },
            ));
        }
        Ok(self.pick(measured))
    }

    /// Tunes a reduction operation; result cached per shape class.
    pub fn tune_reduce(
        &mut self,
        shape_class: ShapeClass,
        a: &[f32],
        op: ReduceOp,
    ) -> Result<AutotuneResult, Diagnostic> {
        let key = (shape_class, self.profile_id.clone());
        if let Some(result) = self.cache.get(&key) {
            return Ok(result.clone());
        }
        let result = self.tune_reduce_uncached(shape_class, a, op)?;
        self.cache.insert(key, result.clone());
        Ok(result)
    }

    fn tune_reduce_uncached(
        &self,
        shape_class: ShapeClass,
        a: &[f32],
        op: ReduceOp,
    ) -> Result<AutotuneResult, Diagnostic> {
        let _ = shape_class;
        let candidates = self.available_candidates();
        if candidates.is_empty() {
            return Err(Diagnostic::new(
                AUTOTUNE_FAILED,
                "no candidate kernel tier is available on this host",
            ));
        }

        let scalar_out = dispatch_reduce(a, op, Policy::ForceScalar)?.0;

        let mut measured: Vec<(Tier, AutotuneResult)> = Vec::with_capacity(candidates.len());
        for &(tier, policy) in &candidates {
            let reference = dispatch_reduce(a, op, policy)?;
            let within = within_tolerance_scalar(reference.0, scalar_out);
            let (within, median_nanos) = if within {
                (true, time_reduce(a, op, policy)?)
            } else {
                (false, 0)
            };
            measured.push((
                tier,
                AutotuneResult {
                    tier,
                    relative_cost: 1.0, // filled in below
                    within_tolerance: within,
                    median_nanos,
                },
            ));
        }
        Ok(self.pick(measured))
    }

    /// The candidate tiers available on this host, Scalar always first.
    fn available_candidates(&self) -> Vec<(Tier, Policy)> {
        let ai = AdaptiveIntelligence::default_profile();
        let mut candidates = vec![(Tier::Scalar, Policy::ForceScalar)];
        if ai.profile().sse2 {
            candidates.push((Tier::Sse2, Policy::ForceSse2));
        }
        if ai.profile().avx2 {
            candidates.push((Tier::Avx2, Policy::ForceAvx2));
        }
        candidates
    }

    /// Picks the fastest within-tolerance candidate; computes relative
    /// costs; falls back to Scalar when nothing is within tolerance.
    fn pick(&self, measured: Vec<(Tier, AutotuneResult)>) -> AutotuneResult {
        let scalar_median = measured
            .iter()
            .find(|(tier, _)| *tier == Tier::Scalar)
            .map(|(_, r)| r.median_nanos)
            .unwrap_or(1)
            .max(1);
        let mut best: Option<AutotuneResult> = None;
        for (_, mut result) in measured {
            if !result.within_tolerance {
                continue;
            }
            result.relative_cost = result.median_nanos as f64 / scalar_median as f64;
            let is_better = match &best {
                None => true,
                Some(current) => result.median_nanos < current.median_nanos,
            };
            if is_better {
                best = Some(result);
            }
        }
        best.unwrap_or(AutotuneResult {
            tier: Tier::Scalar,
            relative_cost: 1.0,
            within_tolerance: true,
            median_nanos: scalar_median,
        })
    }

    /// The profile the cache is keyed to.
    pub fn profile_id(&self) -> &str {
        &self.profile_id
    }

    /// Clears the autotune cache.
    pub fn clear(&mut self) {
        self.cache.clear();
    }

    /// Number of cached entries.
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    /// Whether the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }
}

impl Default for Autotuner {
    fn default() -> Self {
        Autotuner::new()
    }
}

/// The machine profile key the cache is keyed to: the widest detected SIMD tier.
fn host_profile_id() -> String {
    let ai = AdaptiveIntelligence::default_profile();
    if ai.profile().avx2 {
        "avx2".to_owned()
    } else if ai.profile().sse2 {
        "sse2".to_owned()
    } else {
        "scalar".to_owned()
    }
}

/// Arithmetic tolerance: elementwise relative `1e-6` with a `1e-30` floor
/// (`TENSOR_ENGINE_SPEC.md` §7 — elementwise float). NaN lanes match NaN lanes.
fn within_tolerance_arith(out: &[f32], reference: &[f32]) -> bool {
    out.iter().zip(reference.iter()).all(|(a, b)| {
        if *a == *b {
            return true; // covers ±∞ and identical lanes
        }
        if a.is_nan() && b.is_nan() {
            return true;
        }
        let floor = 1e-30_f64;
        let denominator = (*a as f64).abs().max((*b as f64).abs()).max(floor);
        ((*a as f64) - (*b as f64)).abs() / denominator <= 1e-6
    })
}

/// Reduction tolerance: relative `1e-6` with the same floor.
fn within_tolerance_scalar(out: f32, reference: f32) -> bool {
    if out.is_nan() && reference.is_nan() {
        return true;
    }
    let floor = 1e-30_f64;
    let denominator = (out as f64).abs().max((reference as f64).abs()).max(floor);
    ((out as f64) - (reference as f64)).abs() / denominator <= 1e-6
}

/// The median of a slice of nanos (odd counts by construction).
fn median_nanos(samples: &mut Vec<u128>) -> u128 {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

/// Warm-up then TIMED_REPS timed repetitions; the kernel executes
/// `WARMUP_REPS + TIMED_REPS` times in total.
fn time_arith(
    a: &[f32],
    b: Option<&[f32]>,
    op: ArithOp,
    policy: Policy,
) -> Result<u128, Diagnostic> {
    for _ in 0..WARMUP_REPS {
        let _ = dispatch_arith(a, b, op, policy)?;
    }
    let mut samples = Vec::with_capacity(TIMED_REPS as usize);
    for _ in 0..TIMED_REPS {
        let start = Instant::now();
        let _ = dispatch_arith(a, b, op, policy)?;
        samples.push(start.elapsed().as_nanos());
    }
    Ok(median_nanos(&mut samples))
}

/// See [`time_arith`]; reduction variant.
fn time_reduce(a: &[f32], op: ReduceOp, policy: Policy) -> Result<u128, Diagnostic> {
    for _ in 0..WARMUP_REPS {
        let _ = dispatch_reduce(a, op, policy)?;
    }
    let mut samples = Vec::with_capacity(TIMED_REPS as usize);
    for _ in 0..TIMED_REPS {
        let start = Instant::now();
        let _ = dispatch_reduce(a, op, policy)?;
        samples.push(start.elapsed().as_nanos());
    }
    Ok(median_nanos(&mut samples))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wide_input() -> Vec<f32> {
        (0..65536).map(|i| (i as f32) * 0.25 - 8192.0).collect()
    }

    #[test]
    fn autotune_measures_candidates_within_tolerance() {
        let mut at = Autotuner::new();
        let a = wide_input();
        let b: Vec<f32> = a.iter().map(|v| v * 0.5 + 1.0).collect();
        let result = at
            .tune_arith(ShapeClass::Elementwise, &a, Some(&b), ArithOp::Add)
            .unwrap();
        assert!(result.within_tolerance);
        assert!(result.median_nanos > 0, "a real measurement is recorded");
        assert!(result.relative_cost <= 1.0, "the winner is no slower than Scalar within this run");
        assert!(result.relative_cost > 0.0);
    }

    #[test]
    fn autotune_caches_per_shape_class() {
        let mut at = Autotuner::new();
        let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let b: Vec<f32> = vec![2.0, 3.0, -1.0, 0.5];
        let r1 = at
            .tune_arith(ShapeClass::Elementwise, &a, Some(&b), ArithOp::Add)
            .unwrap();
        let r2 = at
            .tune_arith(ShapeClass::Elementwise, &a, Some(&b), ArithOp::Add)
            .unwrap();
        assert_eq!(r1.tier, r2.tier);
        assert_eq!(at.len(), 1);
    }

    #[test]
    fn autotune_records_a_real_median_not_a_constant() {
        let mut at = Autotuner::new();
        // Two fresh tuners produce independent runs; no fabricated tier is
        // reported — the result always comes from the measured matrix.
        let a = wide_input();
        let result = at
            .tune_arith(ShapeClass::Elementwise, &a, None, ArithOp::Neg)
            .unwrap();
        assert!(result.median_nanos > 0);
        assert_eq!(at.len(), 1);
        at.clear();
        assert!(at.is_empty());
        let result2 = at
            .tune_arith(ShapeClass::Elementwise, &a, None, ArithOp::Neg)
            .unwrap();
        assert!(result2.within_tolerance);
        assert!(result2.median_nanos > 0);
    }

    #[test]
    fn nan_inputs_are_within_tolerance() {
        let a = vec![f32::NAN, f32::NAN, 1.0, 2.0];
        let b = vec![f32::NAN, 1.0, f32::INFINITY, 2.0];
        for (tier_unused, policy) in available_candidates_for_test() {
            let out = dispatch_arith(&a, Some(&b), ArithOp::Add, policy).unwrap().0;
            let reference = dispatch_arith(&a, Some(&b), ArithOp::Add, Policy::ForceScalar).unwrap().0;
            assert!(within_tolerance_arith(&out, &reference));
            let _ = tier_unused;
        }
    }

    fn available_candidates_for_test() -> Vec<(Tier, Policy)> {
        let ai = AdaptiveIntelligence::default_profile();
        let mut candidates = vec![(Tier::Scalar, Policy::ForceScalar)];
        if ai.profile().sse2 {
            candidates.push((Tier::Sse2, Policy::ForceSse2));
        }
        if ai.profile().avx2 {
            candidates.push((Tier::Avx2, Policy::ForceAvx2));
        }
        candidates
    }

    #[test]
    fn reduce_tuning_measures_and_picks_within_tolerance() {
        let mut at = Autotuner::new();
        let a = wide_input();
        let result = at.tune_reduce(ShapeClass::Reduction, &a, ReduceOp::Sum).unwrap();
        assert!(result.within_tolerance);
        assert!(result.median_nanos > 0);
    }
}
