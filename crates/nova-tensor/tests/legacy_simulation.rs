//! HP-LEGACY simulation suite (`BENCHMARK_PLAN.md` §3, ADR-0025 pillar 4).
//!
//! `HP-LEGACY` is the SSE2-only class of machine (Core 2 / early Core i3).
//! This suite is only meaningful with the crate built as
//! `--features legacy-mode`, which reports AVX2 as unavailable on any host
//! and caps the auto-selected tier at SSE2 — the same guarantee a physical
//! SSE2-only host gives, without claiming the host is one. Every test here
//! is a no-op (compiles to zero tests) in the default build.
//!
//! Run with: `cargo test --offline -p nova-tensor --features legacy-mode`

#![cfg(feature = "legacy-mode")]
#![forbid(unsafe_code)]

use nova_tensor::dispatch::{dispatch_arith, dispatch_reduce, Policy, Tier, KERNEL_NOT_FOUND};
use nova_tensor::simd::{avx2_available, host_tier, SimdTier};
use nova_tensor::{ArithOp, ReduceOp};

#[test]
fn legacy_mode_reports_no_avx2() {
    assert!(!avx2_available());
    assert_ne!(host_tier(), SimdTier::Avx2);
}

#[test]
fn legacy_mode_refuses_forced_avx2_with_nova6004() {
    let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let b: Vec<f32> = vec![2.0; 4];
    let err = dispatch_arith(&a, Some(&b), ArithOp::Add, Policy::ForceAvx2)
        .expect_err("AVX2 must be refused under legacy-mode");
    assert_eq!(err.code, KERNEL_NOT_FOUND);
    assert_eq!(err.code, "NOVA6004");
}

#[test]
fn legacy_mode_auto_selects_the_best_sse2_tier() {
    let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let b: Vec<f32> = vec![2.0; 4];
    let (out, tier) = dispatch_arith(&a, Some(&b), ArithOp::Add, Policy::Auto)
        .expect("auto policy must select a tier");
    assert_eq!(tier, Tier::Sse2);
    assert_eq!(out, vec![3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn legacy_mode_arith_agrees_with_scalar_reference() {
    let a: Vec<f32> = (0..64).map(|i| (i as f32) * 0.25 - 8.0).collect();
    let b: Vec<f32> = a.iter().map(|v| v * 1.5 + 0.5).collect();
    for op in [
        ArithOp::Add,
        ArithOp::Sub,
        ArithOp::Mul,
        ArithOp::Div,
        ArithOp::Min,
        ArithOp::Max,
    ] {
        let (legacy, tier) = dispatch_arith(&a, Some(&b), op, Policy::Auto).unwrap();
        assert_eq!(tier, Tier::Sse2);
        let (reference, _) = dispatch_arith(&a, Some(&b), op, Policy::ForceScalar).unwrap();
        for (x, y) in legacy.iter().zip(reference.iter()) {
            assert!(
                (x - y).abs() <= 1e-6 * x.abs().max(y.abs()).max(1e-30),
                "op {op:?} diverged: legacy={x} scalar={y}"
            );
        }
    }
}

#[test]
fn legacy_mode_reduction_agrees_with_scalar_reference() {
    let a: Vec<f32> = (0..64).map(|i| (i as f32) * 0.1).collect();
    let (legacy, tier) = dispatch_reduce(&a, ReduceOp::Sum, Policy::Auto).unwrap();
    assert_eq!(tier, Tier::Sse2);
    let (reference, _) = dispatch_reduce(&a, ReduceOp::Sum, Policy::ForceScalar).unwrap();
    assert!((legacy - reference).abs() <= 1e-6 * reference.abs().max(1e-30));
}

#[test]
fn legacy_mode_fallback_chain_ends_at_scalar_or_sse2() {
    // HP-LEGACY: AVX2 → SSE2 (not AVX2 → SSE2 → Scalar via AVX2 first).
    assert_ne!(host_tier(), SimdTier::Avx2);
    assert!(matches!(host_tier(), SimdTier::Sse2 | SimdTier::Scalar));
}
