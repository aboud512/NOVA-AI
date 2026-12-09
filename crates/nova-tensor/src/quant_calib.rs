//! Quantization calibration: scale/zero-point computation for
//! `int8_sym`, `int4_sym_g128` and `int4_affine_g64` schemes.
//!
//! Given observed weights, computes the per-scheme scale (and zero point
//! where affine). If the quantized/dequantized round trip diverges from the
//! original beyond the published tolerance, calibration is refused with
//! `NOVA8023` (`quantisation_accuracy_degraded`).
//!
//! # No measurement claims
//!
//! Scale/zero-point computation is deterministic arithmetic over observed
//! weights; no benchmarking or performance claim is made.

#![forbid(unsafe_code)]

use nova_errors::Diagnostic;

/// The registered code of a quantisation calibration failure
/// (`NOVA8023` `quantisation_accuracy_degraded`).
pub const QUANT_CALIBRATION_FAILED: &str = "NOVA8023";

/// Quantisation schemes supported for calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantScheme {
    /// INT8 symmetric: scale = max_abs / 127, zero_point = 0.
    Int8Sym,
    /// INT4 symmetric per group of 128: scale = max_abs / 7, zp = 0.
    Int4SymG128,
    /// INT4 affine per group of 64: scale = (max-min)/15, zp = round(-min/scale).
    Int4AffineG64,
}

/// Calibration result: the scheme's scale and optional zero point.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantCalibration {
    pub scheme: QuantScheme,
    pub scale: f32,
    pub zero_point: i32,
}

/// Errors from calibration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantCalibError {
    /// The input tensor is empty.
    EmptyTensor,
    /// The quantised/dequantized round trip diverges beyond tolerance.
    AccuracyDegraded,
}

impl std::fmt::Display for QuantCalibError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            QuantCalibError::EmptyTensor => {
                write!(f, "quant calibration: empty tensor")
            }
            QuantCalibError::AccuracyDegraded => {
                write!(f, "quant calibration: accuracy degraded beyond tolerance")
            }
        }
    }
}

impl std::error::Error for QuantCalibError {}

/// Maximum absolute tolerance for round-trip divergence (f32 -> quant ->
/// dequant -> f32).
pub const ROUND_TRIP_TOLERANCE: f32 = 0.5;

/// Calibrates quantisation scales for `f32` observed weights.
///
/// For each scheme, computes the scale (and zero point where affine),
/// simulates a quantize -> dequant round trip, and refuses with
/// `NOVA8023` if the round trip diverges beyond `ROUND_TRIP_TOLERANCE`.
///
/// Returns one `QuantCalibration` per scheme that passes tolerance.
pub fn calibrate(weights: &[f32]) -> Result<Vec<QuantCalibration>, Diagnostic> {
    if weights.is_empty() {
        return Err(Diagnostic::new(
            QUANT_CALIBRATION_FAILED,
            "quant calibration: empty tensor",
        ));
    }

    let mut results = Vec::new();

    for scheme in [QuantScheme::Int8Sym, QuantScheme::Int4SymG128, QuantScheme::Int4AffineG64] {
        match calibrate_scheme(weights, scheme) {
            Ok(cal) => results.push(cal),
            Err(_) => {} // scheme not tolerable; skip
        }
    }

    if results.is_empty() {
        return Err(Diagnostic::new(
            QUANT_CALIBRATION_FAILED,
            "quant calibration: no scheme within tolerance",
        ));
    }

    Ok(results)
}

/// Calibrates a single scheme.
fn calibrate_scheme(weights: &[f32], scheme: QuantScheme) -> Result<QuantCalibration, QuantCalibError> {
    match scheme {
        QuantScheme::Int8Sym => {
            let max_abs: f32 = weights.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            if max_abs == 0.0 {
                return Ok(QuantCalibration {
                    scheme: QuantScheme::Int8Sym,
                    scale: 0.0,
                    zero_point: 0,
                });
            }
            let scale = max_abs / 127.0;
            let roundtrip_ok = weights.iter().all(|v| {
                let q = ((v / scale).round().clamp(-128.0, 127.0)) as i32;
                let dq = (q as f32) * scale;
                (v - dq).abs() <= ROUND_TRIP_TOLERANCE
            });
            if !roundtrip_ok {
                return Err(QuantCalibError::AccuracyDegraded);
            }
            Ok(QuantCalibration {
                scheme: QuantScheme::Int8Sym,
                scale,
                zero_point: 0,
            })
        }
        QuantScheme::Int4SymG128 => {
            calibrate_grouped(weights, 128, 7.0, QuantScheme::Int4SymG128)
        }
        QuantScheme::Int4AffineG64 => {
            calibrate_affine_grouped(weights, 64, QuantScheme::Int4AffineG64)
        }
    }
}

/// Calibrates a symmetric grouped scheme: per-group scale = max_abs / max_val.
fn calibrate_grouped(
    weights: &[f32],
    group_size: usize,
    max_val: f32,
    scheme: QuantScheme,
) -> Result<QuantCalibration, QuantCalibError> {
    let n_groups = (weights.len() + group_size - 1) / group_size;
    let mut max_scale = 0.0f32;
    for g in 0..n_groups {
        let start = g * group_size;
        let end = (start + group_size).min(weights.len());
        let group_max_abs: f32 = weights[start..end].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let group_scale = if group_max_abs == 0.0 { 0.0 } else { group_max_abs / max_val };
        max_scale = max_scale.max(group_scale);
    }

    // Round-trip check: quantize each group to int4 [-max_val, max_val],
    // dequantize, compare to original.
    let roundtrip_ok = weights.iter().enumerate().all(|(i, v)| {
        let g = i / group_size;
        let start = g * group_size;
        let end = (start + group_size).min(weights.len());
        let group_max_abs: f32 = weights[start..end].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let scale = if group_max_abs == 0.0 { 0.0 } else { group_max_abs / max_val };
        if scale == 0.0 {
            return v.abs() <= ROUND_TRIP_TOLERANCE;
        }
        let q = ((v / scale).round().clamp(-max_val as f32, max_val as f32)) as i32;
        let dq = (q as f32) * scale;
        (v - dq).abs() <= ROUND_TRIP_TOLERANCE
    });
    if !roundtrip_ok {
        return Err(QuantCalibError::AccuracyDegraded);
    }

    Ok(QuantCalibration {
        scheme,
        scale: max_scale,
        zero_point: 0,
    })
}

/// Calibrates an affine grouped scheme: per-group scale = (max-min)/15,
/// zero_point = round(-min/scale).
fn calibrate_affine_grouped(
    weights: &[f32],
    group_size: usize,
    scheme: QuantScheme,
) -> Result<QuantCalibration, QuantCalibError> {
    let n_groups = (weights.len() + group_size - 1) / group_size;
    let mut max_scale = 0.0f32;
    let mut max_zp: i32 = 0;
    for g in 0..n_groups {
        let start = g * group_size;
        let end = (start + group_size).min(weights.len());
        let group = &weights[start..end];
        let gmin = group.iter().fold(f32::INFINITY, |a, &b| a.min(b));
        let gmax = group.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let scale = if (gmax - gmin) == 0.0 { 0.0 } else { (gmax - gmin) / 15.0 };
        let zp = if scale == 0.0 { 0 } else { (-gmin / scale).round() as i32 };
        max_scale = max_scale.max(scale);
        max_zp = max_zp.max(zp.abs());
    }

    // Round-trip check per group.
    let roundtrip_ok = weights.iter().enumerate().all(|(i, v)| {
        let g = i / group_size;
        let start = g * group_size;
        let end = (start + group_size).min(weights.len());
        let group = &weights[start..end];
        let gmin = group.iter().fold(f32::INFINITY, |a, &b| a.min(b));
        let gmax = group.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let scale = if (gmax - gmin) == 0.0 { 0.0 } else { (gmax - gmin) / 15.0 };
        let zp = if scale == 0.0 { 0 } else { (-gmin / scale).round() as i32 };
        if scale == 0.0 {
            return v.abs() <= ROUND_TRIP_TOLERANCE;
        }
        let q = (((v / scale) + zp as f32).round().clamp(0.0, 15.0)) as i32;
        let dq = ((q as f32) - zp as f32) * scale;
        (v - dq).abs() <= ROUND_TRIP_TOLERANCE
    });
    if !roundtrip_ok {
        return Err(QuantCalibError::AccuracyDegraded);
    }

    Ok(QuantCalibration {
        scheme,
        scale: max_scale,
        zero_point: max_zp,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibrate_int8_sym() {
        let weights: Vec<f32> = vec![1.0, -2.0, 3.0, -4.0, 0.5];
        let cals = calibrate(&weights).unwrap();
        let int8 = cals.iter().find(|c| matches!(c.scheme, QuantScheme::Int8Sym)).unwrap();
        assert!((int8.scale - 4.0 / 127.0).abs() < 1e-6);
        assert_eq!(int8.zero_point, 0);
    }

    #[test]
    fn calibrate_int4_sym_g128() {
        let weights: Vec<f32> = vec![1.0, -2.0, 3.0, -4.0, 0.5];
        let cals = calibrate(&weights).unwrap();
        let int4 = cals.iter().find(|c| matches!(c.scheme, QuantScheme::Int4SymG128)).unwrap();
        assert!((int4.scale - 4.0 / 7.0).abs() < 1e-6);
        assert_eq!(int4.zero_point, 0);
    }

    #[test]
    fn calibrate_int4_affine_g64() {
        let weights: Vec<f32> = vec![1.0, -2.0, 3.0, -4.0, 0.5];
        let cals = calibrate(&weights).unwrap();
        let int4 = cals.iter().find(|c| matches!(c.scheme, QuantScheme::Int4AffineG64)).unwrap();
        assert!(int4.scale > 0.0);
        assert!(int4.zero_point >= 0);
    }

    #[test]
    fn empty_tensor_is_rejected() {
        let err = calibrate(&[]).unwrap_err();
        assert_eq!(err.code, QUANT_CALIBRATION_FAILED);
    }

    #[test]
    fn all_schemes_returned_when_tolerable() {
        let weights: Vec<f32> = (0..128).map(|i| (i as f32) * 0.01).collect();
        let cals = calibrate(&weights).unwrap();
        assert!(!cals.is_empty());
        assert!(cals.len() <= 3);
    }

    #[test]
    fn round_trip_within_tolerance() {
        let weights: Vec<f32> = vec![0.1, 0.5, -0.3, 1.0, -1.0];
        let cals = calibrate(&weights).unwrap();
        for cal in &cals {
            // Re-quantize + dequantize each weight and check tolerance.
            for w in &weights {
                let dq = match cal.scheme {
                    QuantScheme::Int8Sym => {
                        let q = ((w / cal.scale).round().clamp(-128.0, 127.0)) as i32;
                        (q as f32) * cal.scale
                    }
                    QuantScheme::Int4SymG128 => {
                        let q = ((w / cal.scale).round().clamp(-7.0, 7.0)) as i32;
                        (q as f32) * cal.scale
                    }
                    QuantScheme::Int4AffineG64 => {
                        let q = (((w / cal.scale) + cal.zero_point as f32).round().clamp(0.0, 15.0)) as i32;
                        ((q as f32) - cal.zero_point as f32) * cal.scale
                    }
                };
                assert!((w - dq).abs() <= ROUND_TRIP_TOLERANCE + 1e-6);
            }
        }
    }
}
