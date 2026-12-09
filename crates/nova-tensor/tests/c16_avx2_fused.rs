//! DART-C16 — AVX2 fused INT8 GEMV correctness vs scalar reference.

use nova_tensor::int8_fused::apply_int8_residual_gemv_f32;
use nova_tensor::int8_fused_avx2::{apply_int8_residual_gemv_f32_auto, fused_dispatch_outcomes, fused_dispatch_reset};
#[cfg(not(feature = "legacy-mode"))]
use nova_tensor::int8_fused_avx2::{apply_int8_residual_gemv_f32_avx2, apply_int8_residual_gemv_f32_fma};
use nova_tensor::simd::avx2_available;
#[cfg(not(feature = "legacy-mode"))]
use nova_tensor::simd::fma_available;

fn make_case(k_len: usize, n_len: usize, block: usize) -> (Vec<f32>, Vec<u8>, Vec<f32>) {
    let x: Vec<f32> = (0..k_len).map(|i| ((i as f32) * 0.031 - 0.5) * 0.01).collect();
    let codes: Vec<u8> = (0..k_len * n_len)
        .map(|i| (((i * 37 + 11) % 251) as i8) as u8)
        .collect();
    let scales: Vec<f32> = (0..(k_len * n_len).div_ceil(block))
        .map(|i| 0.001 + (i % 17) as f32 * 0.0005)
        .collect();
    (x, codes, scales)
}

#[cfg(not(feature = "legacy-mode"))]
fn run_case(k_len: usize, n_len: usize, block: usize, n: usize) {
    let (x, codes, scales) = make_case(k_len, n_len, block);
    let base = vec![0.0f32; n];
    let mut scalar = base.clone();
    apply_int8_residual_gemv_f32(&mut scalar, &codes, &scales, &x, 0, k_len, 0, n_len, n, block)
        .unwrap();
    let mut avx2 = base.clone();
    apply_int8_residual_gemv_f32_avx2(&mut avx2, &codes, &scales, &x, 0, k_len, 0, n_len, n, block)
        .unwrap();
    let mut auto = base.clone();
    apply_int8_residual_gemv_f32_auto(&mut auto, &codes, &scales, &x, 0, k_len, 0, n_len, n, block)
        .unwrap();
    let mut max = 0.0f32;
    for i in 0..n {
        max = max.max((avx2[i] - scalar[i]).abs());
    }
    assert_eq!(avx2, auto, "auto must select AVX2 on this host");
    assert!(max <= 1e-6, "k={k_len} n={n_len} max={max}");
    if fma_available() {
        let mut fma = base;
        apply_int8_residual_gemv_f32_fma(&mut fma, &codes, &scales, &x, 0, k_len, 0, n_len, n, block)
            .unwrap();
        let fmax = fma.iter().zip(&avx2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(fmax < 1e-6, "FMA vs AVX2 max={fmax}");
    }
}

#[cfg(not(feature = "legacy-mode"))]
#[test]
fn avx2_matches_scalar_across_shapes_and_tails() {
    assert!(avx2_available(), "this test requires AVX2 hardware");
    fused_dispatch_reset();
    for (k, n, block) in [
        (1, 8, 256), (1, 9, 256), (1, 64, 256), (4, 64, 256),
        (64, 64, 256), (64, 65, 256), (7, 23, 256), (3, 17, 64),
        (1, 1, 256), (2, 16, 256),
    ] {
        run_case(k, n, block, n.max(64));
    }
    let (avx2, fma, scalar, tails) = fused_dispatch_outcomes();
    assert!(avx2 >= 10, "expected AVX2 dispatch, got {avx2}");
    assert_eq!(scalar, 0, "no scalar fallback expected on AVX2 host");
    assert!(tails > 0, "expected at least one scalar tail case");
    let _ = fma;
}

#[cfg(not(feature = "legacy-mode"))]
#[test]
fn extreme_codes_scales_and_invalid_inputs() {
    assert!(avx2_available());
    let x = vec![1.0f32, -1.0];
    let codes = vec![0x80u8, 0x7f, 0x00, 0xff, 0x01, 0x81, 0x7e, 0x82];
    let scales = vec![1.0f32, 1e-9, 1e9];
    let mut sv = vec![0f32; 8];
    let mut av = vec![0f32; 8];
    apply_int8_residual_gemv_f32(&mut sv, &codes, &scales, &x, 0, 1, 0, 8, 8, 4).unwrap();
    apply_int8_residual_gemv_f32_avx2(&mut av, &codes, &scales, &x, 0, 1, 0, 8, 8, 4).unwrap();
    let e = sv.iter().zip(&av).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(e < 1e-3, "extreme max={e}");
    assert!(sv.iter().all(|v| v.is_finite()) && av.iter().all(|v| v.is_finite()));

    // Invalid block / bad scale / truncated codes must be refused.
    let mut y = vec![0f32; 8];
    assert!(apply_int8_residual_gemv_f32_avx2(&mut y, &codes, &scales, &x, 0, 1, 0, 8, 8, 0).is_err());
    let bad_scales = vec![f32::NAN; 3];
    assert!(apply_int8_residual_gemv_f32_avx2(&mut y, &codes, &bad_scales, &x, 0, 1, 0, 8, 8, 4).is_err());
    assert!(apply_int8_residual_gemv_f32_avx2(&mut y, &codes[..2], &scales, &x, 0, 1, 0, 8, 8, 4).is_err());
}

/// Legacy mode exercises the portable scalar path without masking an actual
/// no-AVX2 host. The AVX2-only tests above remain compiled for other modes.
#[cfg(feature = "legacy-mode")]
#[test]
fn scalar_matches_auto_dispatch_and_input_validation() {
    assert!(!avx2_available(), "legacy-mode must not report AVX2 support");
    let (x, codes, scales) = make_case(4, 8, 4);
    let mut expected = vec![0.0f32; 8];
    apply_int8_residual_gemv_f32(&mut expected, &codes, &scales, &x, 0, 4, 0, 8, 8, 4)
        .unwrap();

    fused_dispatch_reset();
    let mut actual = vec![0.0f32; 8];
    apply_int8_residual_gemv_f32_auto(&mut actual, &codes, &scales, &x, 0, 4, 0, 8, 8, 4)
        .unwrap();
    assert_eq!(actual, expected, "auto scalar fallback must match the scalar reference");

    let (avx2_ops, fma_ops, scalar_ops, _) = fused_dispatch_outcomes();
    assert_eq!(avx2_ops, 0, "legacy-mode must not execute AVX2");
    assert_eq!(fma_ops, 0, "legacy-mode must not execute FMA");
    assert!(scalar_ops >= 1, "the scalar fallback was not executed");

    let zero_codes = vec![0u8; 32];
    let mut zero = vec![0.0f32; 8];
    apply_int8_residual_gemv_f32(&mut zero, &zero_codes, &scales, &x, 0, 4, 0, 8, 8, 4)
        .unwrap();
    assert!(zero.iter().all(|value| *value == 0.0), "zero codes must produce zero contributions");

    let mut invalid = vec![0.0f32; 8];
    assert!(apply_int8_residual_gemv_f32(&mut invalid, &codes, &scales, &x, 0, 4, 0, 8, 8, 0)
        .is_err(), "a zero block size must be rejected");
}
