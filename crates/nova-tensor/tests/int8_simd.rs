//! C5 — SIMD INT8 kernel equivalence and microbenchmark.

use std::time::Instant;

use nova_tensor::dispatch::{Policy, Tier};
use nova_tensor::int8_scalar::{scalar_int8_sym_gemm_f32, scalar_int8_sym_gemv_f32};
use nova_tensor::int8_simd::{dispatch_int8_sym_gemm_f32, dispatch_int8_sym_gemv_f32};

fn fixture(k: usize, n: usize) -> (Vec<f32>, Vec<i8>, Vec<f32>) {
    let x: Vec<f32> = (0..k).map(|i| ((i % 37) as f32 - 18.0) * 0.01).collect();
    let b: Vec<i8> = (0..k * n)
        .map(|i| (((i * 17 + 11) % 211) as i16 - 105) as i8)
        .collect();
    let s: Vec<f32> = (0..k).map(|i| 0.001 + (i % 13) as f32 * 0.0005).collect();
    (x, b, s)
}

fn assert_bitwise(a: &[f32], b: &[f32], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{label}: lane {i} differs");
    }
}

#[test]
fn simd_gemv_is_bitwise_equal_to_scalar() {
    for (k, n) in [(7usize, 19usize), (64, 130), (1536, 8960)] {
        let (x, b, s) = fixture(k, n);
        let mut scalar = vec![0.0f32; n];
        let mut simd = vec![0.0f32; n];
        scalar_int8_sym_gemv_f32(&x, &b, &s, &mut scalar, k, n).unwrap();
        let tier = dispatch_int8_sym_gemv_f32(
            &x, &b, &s, &mut simd, k, n, Policy::Auto,
        )
        .unwrap();
        #[cfg(not(feature = "legacy-mode"))]
        assert_eq!(tier, Tier::Avx2, "expected AVX2 on this host");
        #[cfg(feature = "legacy-mode")]
        assert_eq!(tier, Tier::Scalar);
        assert_bitwise(&scalar, &simd, "gemv");
    }
}

#[test]
fn simd_gemm_is_bitwise_equal_to_scalar() {
    let (m, k, n) = (3usize, 64usize, 130usize);
    let (_, b, s) = fixture(k, n);
    let a: Vec<f32> = (0..m * k).map(|i| (i % 29) as f32 * 0.01).collect();
    let mut scalar = vec![0.0f32; m * n];
    let mut simd = vec![0.0f32; m * n];
    scalar_int8_sym_gemm_f32(&a, &b, &s, &mut scalar, m, k, n).unwrap();
    let tier = dispatch_int8_sym_gemm_f32(&a, &b, &s, &mut simd, m, k, n, Policy::Auto).unwrap();
    #[cfg(not(feature = "legacy-mode"))]
    assert_eq!(tier, Tier::Avx2);
    #[cfg(feature = "legacy-mode")]
    assert_eq!(tier, Tier::Scalar);
    assert_bitwise(&scalar, &simd, "gemm");
}

#[test]
fn forced_scalar_fallback_and_overflow_safety() {
    let (k, n) = (32usize, 40usize);
    let (x, b, s) = fixture(k, n);
    let mut y = vec![0.0f32; n];
    let tier = dispatch_int8_sym_gemv_f32(&x, &b, &s, &mut y, k, n, Policy::ForceScalar).unwrap();
    assert_eq!(tier, Tier::Scalar);
    let mut bad = s.clone();
    bad[3] = -0.1;
    assert!(dispatch_int8_sym_gemv_f32(&x, &b, &bad, &mut y, k, n, Policy::Auto).is_err());
}

#[test]
#[ignore = "microbenchmark — run explicitly with --ignored --nocapture"]
fn int8_simd_microbenchmark() {
    let (k, n) = (1536usize, 8960usize);
    let (x, b, s) = fixture(k, n);
    let mut y = vec![0.0f32; n];
    let iterations = 5;
    let started = Instant::now();
    for _ in 0..iterations {
        scalar_int8_sym_gemv_f32(&x, &b, &s, &mut y, k, n).unwrap();
    }
    let scalar_ms = started.elapsed().as_secs_f64() * 1000.0;
    let started = Instant::now();
    for _ in 0..iterations {
        let _ = dispatch_int8_sym_gemv_f32(&x, &b, &s, &mut y, k, n, Policy::Auto).unwrap();
    }
    let simd_ms = started.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "gemv scalar={scalar_ms:.1}ms simd={simd_ms:.1}ms iterations={iterations} k={k} n={n}"
    );
    assert!(simd_ms < scalar_ms * 4.0);
}
