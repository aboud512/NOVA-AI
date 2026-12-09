//! Quantisation kernels — `quant.quantize` / `quant.dequantize`.
//!
//! **Scheme: symmetric absmax `int8_sym`** — the same `Int8Sym` scheme the
//! quantisation calibration module implements (`scale = max|x| / 127`, zero
//! point `0`), the natural partner of the calibrated scales. The spec's
//! §7 row `quant.*` carries "per scheme, see §8.3"; §8.3 is a procedure, not
//! a bound, and the table is untouched by this module.
//!
//! Quantisation is inexact **by construction**. The contract this module
//! publishes is the round-trip bound: for any finite input, the decoded
//! values lie within half a scale step of the original (`|x − deq(q(x))| ≤
//! scale/2`), which is what the tests assert. The §7 `int8_sym` accuracy is
//! evaluated, never asserted, against the float reference of the same values;
//! that remains a measurement question, not a unit-test question, and stays
//! open exactly where §8.3 says it lives.
//!
//! # Empty input, zeros and overflow
//!
//! * an empty slice produces empty output (never a panic);
//! * an all-zero slice produces all-zero `q` with `scale = 1.0` (never a
//!   divide by zero);
//! * `dequantize_symmetric` refuses non-finite or non-positive scales with
//!   `NOVA2002`;
//! * `i8` saturates at `±127` (never wraps).
//!
//! # Determinism
//!
//! Pure functions of their inputs (fixed order, no global state).

#![forbid(unsafe_code)]

use std::fmt;

/// Why a quantisation could not run.
#[derive(Debug, Clone, PartialEq)]
pub enum QuantError {
    /// `dequantize_symmetric` refused a non-finite or non-positive scale.
    BadScale,
}

impl QuantError {
    /// The registered code of the failure.
    pub fn code(&self) -> &'static str {
        match self {
            QuantError::BadScale => "NOVA2002",
        }
    }
}

impl fmt::Display for QuantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QuantError::BadScale => write!(f, "quant: scale must be finite and strictly positive"),
        }
    }
}

impl std::error::Error for QuantError {}

/// `quant.quantize` — symmetric absmax `int8_sym`.
///
/// Returns `(q, scale)` with `q = clamp(round(x / scale), -127, 127)` and
/// `scale = max|x| / 127`. Empty input yields `([], 1.0)`.
pub fn quantize_symmetric_int8(x: &[f32]) -> (Vec<i8>, f32) {
    if x.is_empty() {
        return (Vec::new(), 1.0);
    }
    let abs_max = x.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    if abs_max == 0.0 {
        return (vec![0i8; x.len()], 1.0);
    }
    let scale = abs_max / 127.0;
    let q = x
        .iter()
        .map(|v| (v / scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (q, scale)
}

/// `quant.dequantize` — decode an `int8_sym` payload back to float.
///
/// Refuses a non-finite or non-positive `scale` with `NOVA2002`.
pub fn dequantize_symmetric_int8(q: &[i8], scale: f32) -> Result<Vec<f32>, QuantError> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(QuantError::BadScale);
    }
    Ok(q.iter().map(|v| *v as f32 * scale).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_within_half_a_step() {
        let x = [0.1f32, -0.7, 3.5, -12.25, 100.0, -3.75, 0.0, 42.5];
        let (q, scale) = quantize_symmetric_int8(&x);
        let decoded = dequantize_symmetric_int8(&q, scale).unwrap();
        let step_bound = scale / 2.0 + 1e-6;
        for (xi, di) in x.iter().zip(&decoded) {
            assert!(
                (xi - di).abs() <= step_bound,
                "round trip diverged: {xi} vs {di} (bound {step_bound})"
            );
        }
    }

    #[test]
    fn zeros_and_empty() {
        let (q, scale) = quantize_symmetric_int8(&[0.0, 0.0, 0.0]);
        assert_eq!(q, vec![0, 0, 0]);
        assert_eq!(scale, 1.0);
        assert_eq!(quantize_symmetric_int8(&[]), (Vec::new(), 1.0));
        assert_eq!(dequantize_symmetric_int8(&[], 1.0).unwrap(), Vec::<f32>::new());
    }

    #[test]
    fn extrema_saturate_not_wrap() {
        let (q, _) = quantize_symmetric_int8(&[f32::MAX, -f32::MAX]);
        assert_eq!(q[0], 127);
        assert_eq!(q[1], -127);
    }

    #[test]
    fn bad_scale_is_refused_with_registered_code() {
        assert_eq!(dequantize_symmetric_int8(&[0], 0.0), Err(QuantError::BadScale));
        assert_eq!(dequantize_symmetric_int8(&[0], -1.0), Err(QuantError::BadScale));
        assert_eq!(dequantize_symmetric_int8(&[0], f32::NAN), Err(QuantError::BadScale));
        assert_eq!(dequantize_symmetric_int8(&[0], f32::INFINITY), Err(QuantError::BadScale));
        assert_eq!(dequantize_symmetric_int8(&[1], 0.0).unwrap_err().code(), "NOVA2002");
    }

    #[test]
    fn deterministic_bitwise() {
        let x = [1.25f32, -3.5, 7.0, 0.125];
        let (a_q, a_s) = quantize_symmetric_int8(&x);
        let (b_q, b_s) = quantize_symmetric_int8(&x);
        assert_eq!(a_q, b_q);
        assert_eq!(a_s, b_s);
        let d1 = dequantize_symmetric_int8(&a_q, a_s).unwrap();
        let d2 = dequantize_symmetric_int8(&a_q, a_s).unwrap();
        assert_eq!(d1, d2);
    }
}
