//! `quant.quantize` / `quant.dequantize` conformance.
//!
//! Scheme: symmetric absmax `int8_sym` (see the module docs). The round-trip
//! bound is what §7's `quant.*` row delegates to the scheme; the row is
//! untouched here and the §8.3 measurement method remains a measurement
//! matter. Tests cover the round trip within half a step, extremes, zeros,
//! empty inputs, `NOVA2002` on bad scales, and bitwise determinism.

use nova_tensor::quant_kernels::{dequantize_symmetric_int8, quantize_symmetric_int8, QuantError};

const X: [f32; 12] = [0.1, -0.7, 3.5, -12.25, 100.0, -3.75, 0.0, 42.5, 1.5, -9.25, 7.0, -0.001];

#[test]
fn round_trip_within_half_a_step() {
    let (q, scale) = quantize_symmetric_int8(&X);
    let decoded = dequantize_symmetric_int8(&q, scale).unwrap();
    let step = scale / 2.0 + 1e-6;
    for (x, d) in X.iter().zip(&decoded) {
        assert!((x - d).abs() <= step, "round trip: {x} vs {d} (bound {step})");
    }
}

#[test]
fn quantise_is_defined_at_extremes_and_zeros() {
    let (q, _) = quantize_symmetric_int8(&[f32::MAX, -f32::MAX, 1.5e36]);
    assert_eq!(q[0], 127);
    assert_eq!(q[1], -127);
    assert_eq!(q[2], 1);
    let (q, scale) = quantize_symmetric_int8(&[0.0, 0.0]);
    assert_eq!(q, vec![0, 0]);
    assert_eq!(scale, 1.0);
    assert_eq!(quantize_symmetric_int8(&[]), (Vec::new(), 1.0));
}

#[test]
fn dequantize_refuses_bad_scales_with_registered_code() {
    for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
        let err = dequantize_symmetric_int8(&[1, -1], bad).unwrap_err();
        assert_eq!(err, QuantError::BadScale);
        assert_eq!(err.code(), "NOVA2002");
    }
}

#[test]
fn dequantize_is_exact_inverse_when_scale_is_exact_power_of_two() {
    // scale = 0.125 exactly: dequant(q) = q/8 — exact.
    let q = [-8i8, -1, 0, 1, 7];
    let decoded = dequantize_symmetric_int8(&q, 0.125).unwrap();
    for (d, v) in decoded.iter().zip(&q) {
        assert_eq!(d.to_bits(), (*v as f32 * 0.125f32).to_bits());
    }
}

#[test]
fn quantize_saturates_never_wraps() {
    let (q, _) = quantize_symmetric_int8(&[1e30, -1e30]);
    assert_eq!(q[0], 127);
    assert_eq!(q[1], -127);
}

#[test]
fn deterministic_bitwise_across_calls() {
    let a = quantize_symmetric_int8(&X);
    let b = quantize_symmetric_int8(&X);
    assert_eq!(a.0, b.0);
    assert_eq!(a.1.to_bits(), b.1.to_bits());
    let d1 = dequantize_symmetric_int8(&a.0, a.1).unwrap();
    let d2 = dequantize_symmetric_int8(&a.0, a.1).unwrap();
    assert_eq!(d1, d2);
}
