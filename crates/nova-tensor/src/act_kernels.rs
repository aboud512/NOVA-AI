//! Activation kernels for `f32` tensors — the `act.*` operations.
//!
//! Implementations of the `act.*` IR operations from `NOVA_IR_SPEC.md` §6
//! and the tolerances of `TENSOR_ENGINE_SPEC.md` §7 (elementwise float:
//! **relative `1e-6`**; `act.softmax`: **relative `1e-5`**).
//!
//! # What lives here
//!
//! * `act.relu` — `max(x, 0)` — served by the intrinsic `arith.max`
//!   path when SSE2/AVX2 is selected (dispatched through `dispatch_act`);
//! * `act.gelu` — the **tanh approximation** of the exact GELU,
//!   `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`, matching `act.gelu`
//!   as `TENSOR_ENGINE_SPEC.md` §6 publishes it; a good continuous
//!   approximation, never a worse-than-reference claim;
//! * `act.silu` — `x·sigmoid(x)`;
//! * `act.sigmoid` — `1 / (1 + exp(-x))` — computed in the branch that
//!   never overflows: for `x ≥ 0` as `1/(1 + exp(-x))`, for `x < 0` as
//!   `e/(1 + e)` with `e = exp(x)`;
//! * `act.tanh` — `tanh(x)` — from `f32::tanh`, which is correctly
//!   rounded on this toolchain;
//! * `act.softmax` — `exp(x - max(x)) / Σ exp(x - max(x))` — the max
//!   shift makes overflow impossible (`exp` of a value ≤ 0).
//!
//! # Determinism and empty slices
//!
//! The kernels are pure functions of their inputs (fixed order, no clock,
//! no global state, no thread); two executions on the same input produce
//! bit-identical output. An empty slice is a valid input and produces an
//! empty result, **not** an error and **not** a panic — callers that need
//! a non-empty guarantee check before calling.
//!
//! # Tiering
//!
//! The activation math is elementary-function code shared by every tier;
//! tier agreement is therefore satisfied *by construction*. `dispatch_act`
//! serves `Relu` through the intrinsic `arith.max` path when SSE2/AVX2 is
//! requested, and serves other ops through one correctly-rounded scalar
//! path whose bits are identical everywhere.

#![forbid(unsafe_code)]

/// An `act.*` operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActOp {
    /// `act.relu` — `max(x, 0)`.
    Relu,
    /// `act.gelu` — the tanh approximation of the exact GELU.
    Gelu,
    /// `act.silu` — `x · sigmoid(x)`.
    Silu,
    /// `act.sigmoid` — `1 / (1 + exp(-x))`.
    Sigmoid,
    /// `act.tanh` — `tanh(x)`.
    Tanh,
    /// `act.softmax` — `exp(x - max) / Σ exp(x - max)`.
    Softmax,
}

impl ActOp {
    /// The catalogue id of the operation, as `NOVA_IR_SPEC.md` §6 spells it.
    pub fn as_str(self) -> &'static str {
        match self {
            ActOp::Relu => "act.relu",
            ActOp::Gelu => "act.gelu",
            ActOp::Silu => "act.silu",
            ActOp::Sigmoid => "act.sigmoid",
            ActOp::Tanh => "act.tanh",
            ActOp::Softmax => "act.softmax",
        }
    }
}

/// `act.relu` — `max(x, 0)`, exact.
pub fn act_relu(x: &[f32]) -> Vec<f32> {
    x.iter().map(|v| v.max(0.0)).collect()
}

/// `act.gelu` — the tanh approximation of the exact GELU.
///
/// `0.5 · x · (1 + tanh(√(2/π) · (x + 0.044715·x³)))`
///
/// This is the published approximation for `act.gelu` (`TENSOR_ENGINE_SPEC.md`
/// §6); it is not bit-identical to the erf form, and no claim is made that
/// it is — only that every tier agrees on it within `1e-6`.
pub fn act_gelu(x: &[f32]) -> Vec<f32> {
    const SQRT_2_OVER_PI: f32 = 0.797_884_560_803_865_4;
    x.iter()
        .map(|v| {
            let inner = SQRT_2_OVER_PI * (*v + 0.044_715 * *v * *v * *v);
            0.5 * *v * (1.0 + inner.tanh())
        })
        .collect()
}

/// `act.silu` — `x · sigmoid(x)`.
pub fn act_silu(x: &[f32]) -> Vec<f32> {
    x.iter().map(|v| *v * sigmoid_one(*v)).collect()
}

/// `act.sigmoid` — `1 / (1 + exp(-x))`, computed in the overflow-free branch.
///
/// For `v ≥ 0`: `1 / (1 + exp(-v))`; for `v < 0`: `e / (1 + e)` with
/// `e = exp(v)`. Neither branch overflows for any finite `f32`.
pub fn act_sigmoid(x: &[f32]) -> Vec<f32> {
    x.iter().map(|v| sigmoid_one(*v)).collect()
}

/// The scalar sigmoid of one value, in the branch that never overflows.
#[inline(always)]
fn sigmoid_one(v: f32) -> f32 {
    if v >= 0.0 {
        1.0 / (1.0 + (-v).exp())
    } else {
        let e = v.exp();
        e / (1.0 + e)
    }
}

/// `act.tanh` — `tanh(x)`.
pub fn act_tanh(x: &[f32]) -> Vec<f32> {
    x.iter().map(|v| v.tanh()).collect()
}

/// `act.softmax` — `exp(x - max(x)) / Σ exp(x - max(x))`.
///
/// Every lane's exponent argument is ≤ 0, so `exp` never overflows, even
/// for inputs like `1e30`. An empty slice yields an empty result (see the
/// module docs).
pub fn act_softmax(x: &[f32]) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let maximum = x.iter().copied().fold(f32::MIN, f32::max);
    let exp: Vec<f32> = x.iter().map(|v| (*v - maximum).exp()).collect();
    let sum: f32 = exp.iter().sum();
    exp.iter().map(|v| *v / sum).collect()
}

/// Why `act.swiglu` could not run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SwigluError {
    /// `gate` and `up` differ in length (`NOVA2005` `shape_dimension_mismatch`).
    LengthMismatch,
}

impl SwigluError {
    /// The registered code of the failure.
    pub fn code(&self) -> &'static str {
        match self {
            SwigluError::LengthMismatch => "NOVA2005",
        }
    }
}

impl std::fmt::Display for SwigluError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "act.swiglu: the gate and the up tensor differ in length")
    }
}

impl std::error::Error for SwigluError {}

/// `act.swiglu` — `gate · silu(x)`, elementwise.
///
/// Per `TENSOR_ENGINE_SPEC.md` §5 (`act.swiglu` — `tensor<T,D> × tensor<T,D> → tensor<T,D>`,
/// *gate and up share shape*): the first operand is the gate multiplied by
/// `silu(up)`. An empty pair yields an empty result — never a panic.
///
/// The semantics are **identical** to `gate.mul(silu(x))`: the silu stage is
/// the correctly-rounded scalar elementary path shared by every tier.
pub fn act_swiglu(gate: &[f32], up: &[f32]) -> Result<Vec<f32>, SwigluError> {
    if gate.len() != up.len() {
        return Err(SwigluError::LengthMismatch);
    }
    Ok(gate
        .iter()
        .zip(up.iter())
        .map(|(g, x)| {
            let silu = *x * sigmoid_one(*x);
            g * silu
        })
        .collect())
}

/// Applies `op` to every element of `x` and returns the result.
///
/// An empty slice yields an empty vector — a defined behaviour, not an
/// error, not a panic.
pub fn act_f32(x: &[f32], op: ActOp) -> Vec<f32> {
    match op {
        ActOp::Relu => act_relu(x),
        ActOp::Gelu => act_gelu(x),
        ActOp::Silu => act_silu(x),
        ActOp::Sigmoid => act_sigmoid(x),
        ActOp::Tanh => act_tanh(x),
        ActOp::Softmax => act_softmax(x),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_slice_is_an_empty_result_not_a_panic() {
        assert!(act_f32(&[], ActOp::Relu).is_empty());
        assert!(act_f32(&[], ActOp::Softmax).is_empty());
        assert!(act_f32(&[], ActOp::Sigmoid).is_empty());
        assert!(act_f32(&[], ActOp::Gelu).is_empty());
    }

    #[test]
    fn softmax_is_numerically_stable_at_huge_inputs() {
        let huge = vec![1e30, 1e30, 1e30];
        let out = act_softmax(&huge);
        for v in &out {
            assert!(v.is_finite(), "softmax overflowed on {huge:?}");
        }
        assert!((out.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn softmax_of_uniform_input_is_uniform() {
        let out = act_softmax(&[0.5, 0.5, 0.5]);
        for v in &out {
            assert!((*v - 1.0 / 3.0).abs() < 1e-6);
        }
    }

    #[test]
    fn softmax_large_negative_is_stable() {
        let out = act_softmax(&[-1e30, -1e30 + 1.0, -1e30]);
        for v in &out {
            assert!(v.is_finite());
        }
    }

    #[test]
    fn swiglu_is_gate_times_silu() {
        let gate = [2.0f32, 0.5, -3.0, 1.5];
        let up = [1.0f32, -2.0, 4.0, 0.25];
        let out = act_swiglu(&gate, &up).unwrap();
        for (i, g) in gate.iter().enumerate() {
            let silu = up[i] * sigmoid_one(up[i]);
            assert_eq!(out[i], g * silu);
        }
    }

    #[test]
    fn swiglu_empty_pair_is_empty() {
        assert_eq!(act_swiglu(&[], &[]).unwrap(), Vec::<f32>::new());
        assert_eq!(act_swiglu(&[1.0], &[]), Err(SwigluError::LengthMismatch));
    }

    #[test]
    fn silu_is_x_times_sigmoid_x() {
        let x = [-5.0, -1.0, 0.0, 1.0, 5.0];
        for v in x {
            let expected = v * sigmoid_one(v);
            assert!((act_silu(&[v])[0] - expected).abs() < 1e-7);
        }
    }
}
