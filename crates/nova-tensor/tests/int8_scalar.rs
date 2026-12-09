//! B-6 — INT8-symmetric scalar kernel conformance.
//!
//! Tests symmetric INT8 quantisation kernels:
//!
//! * `quantize_symmetric_int8_rowwise` — per-row quantisation
//! * `dequantize_symmetric_int8_rowwise` — per-row dequantisation
//! * `scalar_int8_sym_gemv_f32` — INT8 GEMV vs decode-then-F32 reference
//! * `scalar_int8_sym_gemm_f32` — INT8 GEMM vs decode-then-F32 reference
//!
//! Every assertion uses `to_bits()` bitwise comparison per the project's
//! rule that equivalence is bitwise, never "close enough".

use nova_tensor::blocking::{gemm_blocked, ReduceOrder};
use nova_tensor::int8_scalar::{
    dequantize_symmetric_int8_rowwise, quantize_symmetric_int8_rowwise,
    scalar_int8_sym_gemv_f32, scalar_int8_sym_gemm_f32,
};

fn f32_activations(count: usize) -> Vec<f32> {
    (0..count).map(|i| (i as f32) * 0.13 - 7.0).collect()
}

fn f32_weights(k: usize, n: usize) -> Vec<f32> {
    (0..(k * n)).map(|i| (i as f32) * 0.09 + 2.0).collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn shapes() -> &'static [(usize, usize, usize)] {
    &[
        (1, 1, 1),
        (1, 3, 5),
        (2, 4, 3),
        (1, 254, 254),
        (1, 256, 256),
        (1, 258, 258),
        (3, 300, 257),
        (2, 1024, 64),
        (1, 2, 7),
        (1, 2, 8),
        (5, 7, 6),
    ]
}

/// --- Quantisation --------------------------------------------------------

#[test]
fn quantize_sym_int8_rowwise_positive_and_negative() {
    let x = vec![1.0f32, -2.0, 3.0, -4.0, 0.5];
    let (q, scales) = quantize_symmetric_int8_rowwise(&x, 1, 5).unwrap();
    assert_eq!(q.len(), 5);
    assert_eq!(scales.len(), 1);
    assert!((scales[0] - 4.0 / 127.0).abs() < 1e-6);
}

#[test]
fn quantize_sym_int8_rowwise_multiple_rows() {
    let x = vec![1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0];
    let (q, scales) = quantize_symmetric_int8_rowwise(&x, 2, 3).unwrap();
    assert_eq!(q.len(), 6);
    assert_eq!(scales.len(), 2);
    assert!((scales[0] - 3.0 / 127.0).abs() < 1e-6);
    assert!((scales[1] - 20.0 / 127.0).abs() < 1e-6);
}

#[test]
fn quantize_sym_int8_all_zeros() {
    let x = vec![0.0f32, 0.0, 0.0];
    let (q, scales) = quantize_symmetric_int8_rowwise(&x, 1, 3).unwrap();
    assert_eq!(q, vec![0, 0, 0]);
    assert_eq!(scales, vec![1.0]);
}

#[test]
fn quantize_sym_int8_extreme_values() {
    let x = vec![f32::MAX, -f32::MAX];
    let (q, scales) = quantize_symmetric_int8_rowwise(&x, 1, 2).unwrap();
    assert_eq!(q[0], 127);
    assert_eq!(q[1], -127);
    assert!((scales[0] - f32::MAX / 127.0).abs() < f32::MAX * 1e-6);
}

#[test]
fn dequantize_rowwise_test() {
    let q = vec![1i8, -2, 3, -4];
    let scales = vec![0.5f32];
    let mut dst = vec![0.0f32; 4];
    dequantize_symmetric_int8_rowwise(&q, &scales, 1, 4, &mut dst).unwrap();
    assert_eq!(dst, vec![0.5, -1.0, 1.5, -2.0]);
}

#[test]
fn dequantize_rowwise_bad_scale() {
    let q = vec![1i8];
    let scales = vec![0.0f32];
    let mut dst = vec![0.0f32; 1];
    assert!(dequantize_symmetric_int8_rowwise(&q, &scales, 1, 1, &mut dst).is_err());
}

#[test]
fn dequantize_rowwise_buffer_too_small() {
    let q = vec![1i8, 2, 3];
    let scales = vec![0.5f32];
    let mut dst = vec![0.0f32; 2];
    assert!(dequantize_symmetric_int8_rowwise(&q, &scales, 1, 3, &mut dst).is_err());
}

/// --- GEMV vs decode-then-F32 reference ----------------------------------

#[test]
fn gemv_matches_decode_then_f32_reference() {
    for &(m, k, n) in shapes() {
        if m != 1 {
            continue;
        }
        let a = f32_activations(k);
        let weights = f32_weights(k, n);
        let (q, scales) = quantize_symmetric_int8_rowwise(&weights, k, n).unwrap();

        let mut decoded_b = vec![0.0f32; k * n];
        for r in 0..k {
            for c in 0..n {
                decoded_b[r * n + c] = q[r * n + c] as f32 * scales[r];
            }
        }
        let mut reference = vec![0.0f32; n];
        gemm_blocked(1, k, n, &a, &decoded_b, &mut reference, ReduceOrder::Deterministic)
            .unwrap();
        let mut scalar_reference = vec![0.0f32; n];
        scalar_int8_sym_gemv_f32(&a, &q, &scales, &mut scalar_reference, k, n).unwrap();
        assert_eq!(
            bits(&scalar_reference),
            bits(&reference),
            "shape m={m} k={k} n={n}: INT8 GEMV diverges from decode-then-F32 GEMV bitwise"
        );
    }
}

#[test]
fn gemm_matches_decode_then_f32_reference() {
    for &(m, k, n) in shapes() {
        let a = f32_activations(m * k);
        let weights = f32_weights(k, n);
        let (q, scales) = quantize_symmetric_int8_rowwise(&weights, k, n).unwrap();

        let mut decoded_b = vec![0.0f32; k * n];
        for r in 0..k {
            for c in 0..n {
                decoded_b[r * n + c] = q[r * n + c] as f32 * scales[r];
            }
        }
        let mut reference = vec![0.0f32; m * n];
        gemm_blocked(m, k, n, &a, &decoded_b, &mut reference, ReduceOrder::Deterministic)
            .unwrap();
        let mut scalar_reference = vec![0.0f32; m * n];
        scalar_int8_sym_gemm_f32(&a, &q, &scales, &mut scalar_reference, m, k, n).unwrap();
        assert_eq!(
            bits(&scalar_reference),
            bits(&reference),
            "shape m={m} k={k} n={n}: INT8 GEMM diverges from decode-then-F32 GEMM bitwise"
        );
    }
}

#[test]
fn exotic_patterns_match_on_gemv() {
    let k = 300;
    let n = 130;
    let a = f32_activations(k);
    let weights = f32_weights(k, n);
    let (q, scales) = quantize_symmetric_int8_rowwise(&weights, k, n).unwrap();
    let mut decoded_b = vec![0.0f32; k * n];
    for r in 0..k {
        for c in 0..n {
            decoded_b[r * n + c] = q[r * n + c] as f32 * scales[r];
        }
    }
    let mut scalar_reference = vec![0.0f32; n];
    scalar_int8_sym_gemv_f32(&a, &q, &scales, &mut scalar_reference, k, n).unwrap();
    let mut reference = vec![0.0f32; n];
    gemm_blocked(1, k, n, &a, &decoded_b, &mut reference, ReduceOrder::Deterministic).unwrap();
    assert_eq!(bits(&scalar_reference), bits(&reference));
}

#[test]
fn exotic_patterns_match_on_gemm() {
    let m = 3;
    let k = 300;
    let n = 130;
    let a = f32_activations(m * k);
    let weights = f32_weights(k, n);
    let (q, scales) = quantize_symmetric_int8_rowwise(&weights, k, n).unwrap();
    let mut decoded_b = vec![0.0f32; k * n];
    for r in 0..k {
        for c in 0..n {
            decoded_b[r * n + c] = q[r * n + c] as f32 * scales[r];
        }
    }
    let mut scalar_reference = vec![0.0f32; m * n];
    scalar_int8_sym_gemm_f32(&a, &q, &scales, &mut scalar_reference, m, k, n).unwrap();
    let mut reference = vec![0.0f32; m * n];
    gemm_blocked(m, k, n, &a, &decoded_b, &mut reference, ReduceOrder::Deterministic).unwrap();
    assert_eq!(bits(&scalar_reference), bits(&reference));
}

#[test]
fn buffer_too_small_is_rejected() {
    let weights = f32_weights(8, 8);
    let a = f32_activations(8);
    let (q, scales) = quantize_symmetric_int8_rowwise(&weights, 8, 8).unwrap();
    let mut short = vec![0.0f32; 4];
    let mut full = vec![0.0f32; 8];
    assert!(scalar_int8_sym_gemv_f32(&a[..4], &q, &scales, &mut full, 8, 8).is_err());
    assert!(scalar_int8_sym_gemv_f32(&a, &q[..32], &scales, &mut full, 8, 8).is_err());
    assert!(scalar_int8_sym_gemv_f32(&a, &q, &scales, &mut short, 8, 8).is_err());
}

#[test]
fn dimension_overflow_is_rejected() {
    let empty: Vec<i8> = Vec::new();
    let scales: Vec<f32> = Vec::new();
    let mut full = vec![0.0f32; 8];
    let huge = usize::MAX / 4;
    assert!(scalar_int8_sym_gemv_f32(&[], &empty, &scales, &mut full, huge, huge).is_err());
}
