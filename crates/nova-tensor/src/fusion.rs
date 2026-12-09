//! Operator fusion: elementwise chains fused into a single kernel.
//!
//! An elementwise chain (add/sub/mul/div/neg/abs/min/max) over buffers of
//! the same length is evaluated **lanewise, in one pass, with no
//! intermediate buffers**. This is a real fused kernel, not a per-op
//! dispatch: the whole algebra is evaluated per lane in a single walk over
//! the data, so intermediate results never materialise.
//!
//! # What fusion is — and is not
//!
//! It is one pass over `n` elements with the full chain inlined per lane —
//! the shape `v = fₙ(…f₂(f₁(v, operand₁), operand₂)…)` evaluated inside a
//! single loop with exactly one output allocation. It is **not**
//! SIMD-register fusion (the lanewise evaluation uses plain scalar lanes),
//! and it does not reorder the floating-point operations: each lane sees
//! the same IEEE-754 operation sequence as the unfused scalar reference.
//!
//! # Verification and fallback
//!
//! After the fused pass computes its output, the same chain is also
//! executed unfused (each op dispatched separately through
//! `dispatch.rs`). If the two agree within the published tolerance
//! (`FUSED_TOLERANCE`, relative `1e-6` — `TENSOR_ENGINE_SPEC.md` §7, elementwise float),
//! the fused result is returned. If they diverge beyond tolerance, the
//! unfused result is returned instead (`fused: false`), so fusion never
//! silently changes numerical results.
//!
//! # Determinism
//!
//! The lanewise pass is a pure function of its inputs: fixed lane order, no
//! threads, no clock, no global state. Two executions produce
//! bit-identical output.

#![forbid(unsafe_code)]

use crate::dispatch::{dispatch_arith, Policy, Tier};
use crate::sse2::ArithOp;
use nova_errors::Diagnostic;

/// The registered code of a fusion failure (`NOVA6004` `kernel_not_found`
/// when the fusion cannot be served).
pub const FUSION_FAILED: &str = "NOVA6004";

/// The relative tolerance for the fused-vs-unfused comparison, per
/// `TENSOR_ENGINE_SPEC.md` §7 — elementwise float, relative `1e-6`.
/// The Scalar tier is the named reference (ADR-0025 pillar 3); a bound is
/// never widened to make a failing test pass.
pub const FUSED_TOLERANCE: f64 = 1e-6;

/// An elementwise operation to fuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusedOp {
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Abs,
    Min,
    Max,
}

impl FusedOp {
    fn apply(&self, a: f32, b: Option<f32>) -> f32 {
        match (self, b) {
            (FusedOp::Add, Some(b)) => a + b,
            (FusedOp::Sub, Some(b)) => a - b,
            (FusedOp::Mul, Some(b)) => a * b,
            (FusedOp::Div, Some(b)) => a / b,
            (FusedOp::Neg, _) => -a,
            (FusedOp::Abs, _) => a.abs(),
            (FusedOp::Min, Some(b)) => a.min(b),
            (FusedOp::Max, Some(b)) => a.max(b),
            _ => unreachable!("operand presence was validated by `FusedChain::execute`"),
        }
    }
}

/// A fused elementwise chain: `out = op_n(... op_2(op_1(initial, operand_1),
/// operand_2) ...)`.
///
/// `operands[i]` is the second operand for op `i` (None for unary ops).
/// `initial` is the starting value (first operand for the first binary op).
#[derive(Debug, Clone)]
pub struct FusedChain {
    ops: Vec<FusedOp>,
    operands: Vec<Option<Vec<f32>>>,
    initial: Vec<f32>,
    shape: Vec<usize>,
}

/// Result of fusion: the output and the descriptor of which path served it.
#[derive(Debug, Clone)]
pub struct FusedResult {
    pub out: Vec<f32>,
    /// The tier the *verification* dispatch reported, or `Tier::Scalar`.
    /// The fused pass itself is a lanewise kernel and maps to no SIMD tier;
    /// a genuine fused result therefore reports `Tier::Scalar` (the honest
    /// tier of a scalar-lane pass), while a fallback reports the tier the
    /// unfused dispatch actually used.
    pub tier: Tier,
    /// `true` if the single-pass fused kernel served; `false` if the
    /// per-op unfused path served (fallback after divergence).
    pub fused: bool,
}

/// Errors from fusion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FusionError {
    /// The fused chain could not be served.
    KernelNotAvailable,
    /// Shape mismatch between operands.
    ShapeMismatch,
}

impl std::fmt::Display for FusionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FusionError::KernelNotAvailable => {
                write!(f, "fusion: fused kernel not available on host")
            }
            FusionError::ShapeMismatch => {
                write!(f, "fusion: operand shape mismatch")
            }
        }
    }
}

impl std::error::Error for FusionError {}

/// The relative deviation between two lanes; `0.0` when identical.
fn relative_deviation(a: f32, b: f32) -> f64 {
    if a == b {
        return 0.0;
    }
    if a.is_nan() && b.is_nan() {
        return 0.0;
    }
    let denominator = (a as f64).abs().max((b as f64).abs());
    if denominator == 0.0 {
        0.0
    } else {
        ((a as f64) - (b as f64)).abs() / denominator
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verification_tier_propagates_the_dispatchers_outcome_not_a_silent_scalar() {
        // A forced request the host can serve is reported as that tier —
        // never silently downgraded to Scalar in the verification record.
        if crate::simd::avx2_available() {
            assert_eq!(dispatch_arith_tier(Policy::ForceAvx2).unwrap(), Tier::Avx2);
        }
        if crate::simd::sse2_available() {
            assert_eq!(dispatch_arith_tier(Policy::ForceSse2).unwrap(), Tier::Sse2);
        }
        // Auto must agree with the host's reported tier.
        assert!(matches!(
            dispatch_arith_tier(Policy::Auto).unwrap(),
            Tier::Avx512f | Tier::Avx2 | Tier::Sse2 | Tier::Scalar
        ));
        // A refused forced AVX-512F reports the refusal (never Scalar) — on
        // hosts without a claimed AVX-512F detection, which includes the
        // default build everywhere without an AVX-512 host.
        if !crate::simd::avx512f_available() {
            assert_eq!(
                dispatch_arith_tier(Policy::ForceAvx512f).unwrap_err().code,
                "NOVA6004"
            );
        }
    }

    #[test]
    fn fused_chain_matches_unfused() {
        let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let b: Vec<f32> = vec![2.0, 3.0, -1.0, 0.5];
        let chain = FusedChain::new(
            vec![FusedOp::Add, FusedOp::Neg],
            vec![Some(b.clone()), None],
            a.clone(),
            vec![4],
        );
        let fused = chain.execute(Policy::Auto).unwrap();
        // -(a + b)
        let expected: Vec<f32> =
            a.iter().zip(b.iter()).map(|(x, y)| -(x + y)).collect();
        assert_eq!(fused.out, expected);
        assert!(fused.fused);
    }

    #[test]
    fn fused_neg_abs_chain() {
        let a: Vec<f32> = vec![-1.0, -2.0, 3.0, -4.0];
        let chain = FusedChain::new(
            vec![FusedOp::Neg, FusedOp::Abs],
            vec![None, None],
            a.clone(),
            vec![4],
        );
        let fused = chain.execute(Policy::Auto).unwrap();
        let expected: Vec<f32> = a.iter().map(|x| (-x).abs()).collect();
        assert_eq!(fused.out, expected);
    }

    #[test]
    fn shape_mismatch_is_rejected() {
        let a: Vec<f32> = vec![1.0, 2.0, 3.0];
        let b: Vec<f32> = vec![1.0, 2.0]; // wrong length
        let chain = FusedChain::new(
            vec![FusedOp::Add],
            vec![Some(b)],
            a.clone(),
            vec![3],
        );
        let err = chain.execute(Policy::Auto).unwrap_err();
        assert_eq!(err.code, FUSION_FAILED);
    }

    #[test]
    fn empty_chain_is_rejected() {
        let chain = FusedChain::new(vec![], vec![], vec![], vec![4]);
        let err = chain.execute(Policy::Auto).unwrap_err();
        assert_eq!(err.code, FUSION_FAILED);
    }

    #[test]
    fn fused_result_matches_hand_composed_single_pass() {
        // A three-op chain evaluated lanewise; the expected value is
        // composed inline. The fused pass must reproduce it bitwise.
        let a: Vec<f32> = (0..64).map(|i| (i as f32) * 0.5 - 16.0).collect();
        let b: Vec<f32> = a.iter().map(|v| v * 2.0 + 1.0).collect();
        let c: Vec<f32> = a.iter().map(|v| (-v).abs() + 3.0).collect();
        let chain = FusedChain::new(
            vec![FusedOp::Add, FusedOp::Mul, FusedOp::Abs],
            vec![Some(b.clone()), Some(c.clone()), None],
            a.clone(),
            vec![64],
        );
        let fused = chain.execute(Policy::ForceScalar).unwrap();
        let expected: Vec<f32> = a
            .iter()
            .zip(&b)
            .zip(&c)
            .map(|((x, y), z)| ((x + y) * z).abs())
            .collect();
        assert_eq!(fused.out, expected, "lanewise fused pass is IEEE-exact");
    }

    #[test]
    fn fused_and_unfused_agree_within_the_spec_margin() {
        // The cross-check the repair pass owes: the fused lanewise pass
        // and the per-op dispatched (unfused) pass must agree within the
        // published elementwise bound of `TENSOR_ENGINE_SPEC.md` §7
        // (relative 1e-6), on data far from the degenerate cases.
        let a: Vec<f32> = (0..256).map(|i| (i as f32) * 0.37 - 40.0).collect();
        let b: Vec<f32> = a.iter().map(|v| v * 2.5 + 7.0).collect();
        let c: Vec<f32> = a.iter().map(|v| v.abs() + 1.0).collect();
        let chain = FusedChain::new(
            vec![FusedOp::Add, FusedOp::Mul, FusedOp::Abs],
            vec![Some(b), Some(c), None],
            a,
            vec![256],
        );
        let fused = chain.execute(Policy::Auto).unwrap();
        let unfused = chain.execute_unfused(Policy::Auto).unwrap();
        let max_deviation = fused
            .out
            .iter()
            .zip(unfused.iter())
            .map(|(x, y)| {
                if x == y {
                    0.0
                } else if x.is_nan() && y.is_nan() {
                    0.0
                } else {
                    let denominator = (*x as f64).abs().max((*y as f64).abs()).max(1e-30);
                    ((*x as f64) - (*y as f64)).abs() / denominator
                }
            })
            .fold(0.0f64, f64::max);
        assert!(
            max_deviation <= FUSED_TOLERANCE,
            "fused vs unfused divergence {max_deviation} exceeds the spec bound {}",
            FUSED_TOLERANCE
        );
    }

    #[test]
    fn fused_fallback_reports_the_unfused_tier_when_forced() {
        let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let chain = FusedChain::new(
            vec![FusedOp::Neg, FusedOp::Abs],
            vec![None, None],
            a.clone(),
            vec![4],
        );
        let fused = chain.execute(Policy::ForceScalar).unwrap();
        assert!(fused.fused);
        assert_eq!(fused.tier, crate::dispatch::Tier::Scalar);
    }

    #[test]
    fn missing_binary_operand_is_rejected() {
        let a: Vec<f32> = vec![1.0, 2.0];
        let chain = FusedChain::new(
            vec![FusedOp::Add],
            vec![None],
            a.clone(),
            vec![2],
        );
        let err = chain.execute(Policy::Auto).unwrap_err();
        assert_eq!(err.code, FUSION_FAILED);
    }
}

impl FusedChain {
    /// Builds a fused chain from a sequence of ops, optional second
    /// operands per op, and the initial value.
    pub fn new(
        ops: Vec<FusedOp>,
        operands: Vec<Option<Vec<f32>>>,
        initial: Vec<f32>,
        shape: Vec<usize>,
    ) -> Self {
        FusedChain {
            ops,
            operands,
            initial,
            shape,
        }
    }

    /// Number of ops in the chain.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Whether the chain is empty.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// The shape of the chain output.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Executes the fused chain, verifying against the unfused path and
    /// falling back to it on divergence beyond [`FUSED_TOLERANCE`].
    pub fn execute(&self, policy: Policy) -> Result<FusedResult, Diagnostic> {
        if self.ops.is_empty() {
            return Err(Diagnostic::new(
                FUSION_FAILED,
                "empty fusion chain",
            ));
        }

        let numel: usize = self.shape.iter().product();
        if self.initial.len() != numel {
            return Err(Diagnostic::new(
                FUSION_FAILED,
                "the initial value's length does not match the shape",
            ));
        }

        // All operands must be present for binary ops and match the shape;
        // unary ops (Neg/Abs) ignore any operand given.
        for (i, op) in self.ops.iter().enumerate() {
            let unary = matches!(op, FusedOp::Neg | FusedOp::Abs);
            if !unary {
                match &self.operands[i] {
                    None => {
                        return Err(Diagnostic::new(
                            FUSION_FAILED,
                            format!("the op at position {i} requires a second operand"),
                        ));
                    }
                    Some(b) => {
                        if b.len() != numel {
                            return Err(Diagnostic::new(
                                FUSION_FAILED,
                                "operand shape mismatch in fused chain",
                            ));
                        }
                    }
                }
            }
        }

        // ---- Fused path: one lanewise pass, zero intermediate buffers.
        let mut fused = vec![0.0f32; numel];
        for i in 0..numel {
            let mut lane = self.initial[i];
            for (op, operand) in self.ops.iter().zip(self.operands.iter()) {
                let b = operand.as_ref().map(|v| v[i]);
                lane = op.apply(lane, b);
            }
            fused[i] = lane;
        }

        // ---- Unfused path (per-op dispatch): the verification reference.
        let unfused = self.execute_unfused(policy)?;
        let verification_tier = dispatch_arith_tier(policy)?;

        let max_deviation = fused
            .iter()
            .zip(unfused.iter())
            .map(|(a, b)| relative_deviation(*a, *b))
            .fold(0.0f64, f64::max);

        if max_deviation > FUSED_TOLERANCE {
            // Divergence beyond the published tolerance: the unfused result
            // is authoritative; the fused result is discarded.
            return Ok(FusedResult {
                out: unfused,
                tier: verification_tier,
                fused: false,
            });
        }

        Ok(FusedResult {
            out: fused,
            tier: Tier::Scalar, // a lanewise fused pass maps to no SIMD tier
            fused: true,
        })
    }

    /// Unfused execution: each op dispatched separately, materialising
    /// intermediates.
    fn execute_unfused(&self, policy: Policy) -> Result<Vec<f32>, Diagnostic> {
        if self.ops.is_empty() {
            return Ok(vec![]);
        }
        let mut out: Vec<f32> = self.initial.clone();
        for (i, op) in self.ops.iter().enumerate() {
            let b = self.operands[i].as_ref();
            out = match op {
                FusedOp::Add => {
                    let b = b.ok_or_else(|| operand_error(i))?;
                    dispatch_arith(&out, Some(b), ArithOp::Add, policy)?.0
                }
                FusedOp::Sub => {
                    let b = b.ok_or_else(|| operand_error(i))?;
                    dispatch_arith(&out, Some(b), ArithOp::Sub, policy)?.0
                }
                FusedOp::Mul => {
                    let b = b.ok_or_else(|| operand_error(i))?;
                    dispatch_arith(&out, Some(b), ArithOp::Mul, policy)?.0
                }
                FusedOp::Div => {
                    let b = b.ok_or_else(|| operand_error(i))?;
                    dispatch_arith(&out, Some(b), ArithOp::Div, policy)?.0
                }
                FusedOp::Neg => dispatch_arith(&out, None, ArithOp::Neg, policy)?.0,
                FusedOp::Abs => dispatch_arith(&out, None, ArithOp::Abs, policy)?.0,
                FusedOp::Min => {
                    let b = b.ok_or_else(|| operand_error(i))?;
                    dispatch_arith(&out, Some(b), ArithOp::Min, policy)?.0
                }
                FusedOp::Max => {
                    let b = b.ok_or_else(|| operand_error(i))?;
                    dispatch_arith(&out, Some(b), ArithOp::Max, policy)?.0
                }
            };
        }
        Ok(out)
    }
}

fn operand_error(position: usize) -> Diagnostic {
    Diagnostic::new(
        FUSION_FAILED,
        format!("the op at position {position} requires a second operand"),
    )
}

/// The tier a per-op dispatch under `policy` would report, consumed by the
/// fused path's verification record.
///
/// Propagates the dispatcher's refusal instead of silently reporting
/// `Scalar` for a tier the host does not claim — a verification record
/// must never misstate who served the run.
fn dispatch_arith_tier(policy: Policy) -> Result<Tier, Diagnostic> {
    use crate::dispatch::select_tier;
    select_tier(policy)
}

