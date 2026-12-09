//! HP-MODERN simulation suite (`BENCHMARK_PLAN.md` §3, ADR-0025 pillar 4 and
//! ADR-0027 "AVX-512 — an optional future target").
//!
//! `HP-MODERN` is the AVX-512-optional class of machine (Intel 12th+ / Zen 3+).
//! **No AVX-512 kernel exists in this crate**: this suite simulates the
//! HP-MODERN *detection landscape* only — `--features modern-mode` reports
//! AVX-512F as available on any host, and the whole AVX2 kernel path serves
//! the `Avx512f` tier. Nothing here ever executes an AVX-512 instruction,
//! and the simulation carries no performance meaning: no benchmark artefact
//! has been or should be produced from a `modern-mode` build without
//! relabelling it `simulated`.
//!
//! `legacy-mode` and `modern-mode` are mutually exclusive — the crate root
//! is `compile_error!`-gated on the combination.
//!
//! The suite is meaningful with the crate built as `--features modern-mode`;
//! without it, only the configuration tests run.
//!
//! Run with: `cargo test --offline -p nova-tensor --features modern-mode`

#![forbid(unsafe_code)]

#[cfg(feature = "modern-mode")]
use nova_tensor::dispatch::{dispatch_arith, dispatch_reduce, Policy, Tier};
#[cfg(not(feature = "modern-mode"))]
use nova_tensor::dispatch::{dispatch_arith, KERNEL_NOT_FOUND, Policy};
#[cfg(feature = "modern-mode")]
use nova_tensor::simd::{avx2_available, avx512f_available, host_tier, SimdTier};
#[cfg(not(feature = "modern-mode"))]
use nova_tensor::simd::avx512f_available;
#[cfg(feature = "modern-mode")]
use nova_tensor::{ArithOp, ReduceOp};
#[cfg(not(feature = "modern-mode"))]
use nova_tensor::ArithOp;

#[test]
fn legacy_mode_and_modern_mode_are_mutually_exclusive() {
    // A build cannot simulate two contradictory host classes at once;
    // the crate root carries a `compile_error!` for the combination.
    // This test documents the invariant for every single-feature build.
    assert!(
        !(cfg!(feature = "legacy-mode") && cfg!(feature = "modern-mode")),
        "legacy-mode and modern-mode were enabled in one build"
    );
}

#[cfg(not(feature = "modern-mode"))]
#[test]
fn force_avx512f_is_refused_with_nova6004_when_not_claimed() {
    // No modern-mode build: AVX-512F is not claimed (this host has none;
    // this build does not simulate one) — forcing it is refused honestly.
    assert!(!avx512f_available());
    let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let b: Vec<f32> = vec![2.0; 4];
    let err = dispatch_arith(&a, Some(&b), ArithOp::Add, Policy::ForceAvx512f)
        .expect_err("AVX-512F must be refused when the host does not claim it");
    assert_eq!(err.code, KERNEL_NOT_FOUND);
    assert_eq!(err.code, "NOVA6004");
}

#[cfg(feature = "modern-mode")]
#[test]
fn modern_mode_reports_avx512f() {
    assert!(avx512f_available());
    assert_eq!(host_tier(), SimdTier::Avx512f);
}

#[cfg(feature = "modern-mode")]
#[test]
fn auto_tier_prefers_avx512f_on_modern_mode() {
    let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let b: Vec<f32> = vec![2.0; 4];
    let (out, tier) = dispatch_arith(&a, Some(&b), ArithOp::Add, Policy::Auto)
        .expect("auto policy must select a tier under modern-mode");
    assert_eq!(tier, Tier::Avx512f);
    assert_eq!(out, vec![3.0, 4.0, 5.0, 6.0]);
    // Host tier prefers AVX-512F over AVX2 — that is the whole simulation.
    assert_eq!(host_tier(), SimdTier::Avx512f);
    // AVX2 is still forced-capable and still serves its own tier.
    let (_, avx2_tier) = dispatch_arith(&a, Some(&b), ArithOp::Add, Policy::ForceAvx2).unwrap();
    assert_eq!(avx2_tier, Tier::Avx2);
    let (_, sse2_tier) = dispatch_arith(&a, Some(&b), ArithOp::Add, Policy::ForceSse2).unwrap();
    assert_eq!(sse2_tier, Tier::Sse2);
}

#[cfg(feature = "modern-mode")]
#[test]
fn tier_consistency_vs_scalar_under_modern_mode() {
    // The Avx512f tier is served by the AVX2 kernels; both must agree with
    // the Scalar reference within the elementwise bound (§7, 1e-6).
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
        let (modern, tier) = dispatch_arith(&a, Some(&b), op, Policy::Auto).unwrap();
        assert_eq!(tier, Tier::Avx512f);
        let (reference, _) = dispatch_arith(&a, Some(&b), op, Policy::ForceScalar).unwrap();
        for (x, y) in modern.iter().zip(reference.iter()) {
            assert!(
                (x - y).abs() <= 1e-6 * x.abs().max(y.abs()).max(1e-30),
                "op {op:?} diverged: modern={x} scalar={y}"
            );
        }
    }
    let sum_a: Vec<f32> = (0..64).map(|i| (i as f32) * 0.1).collect();
    let (modern, tier) = dispatch_reduce(&sum_a, ReduceOp::Sum, Policy::Auto).unwrap();
    assert_eq!(tier, Tier::Avx512f);
    let (reference, _) = dispatch_reduce(&sum_a, ReduceOp::Sum, Policy::ForceScalar).unwrap();
    assert!((modern - reference).abs() <= 1e-6 * reference.abs().max(1e-30));
}

#[cfg(feature = "modern-mode")]
#[test]
fn forced_avx512f_serves_the_avx2_kernels_bitwise() {
    // The simulation contract: forcing AVX-512F under modern-mode serves
    // the AVX2 kernels — identical bits to forcing AVX2, never a fake
    // AVX-512 execution. (Only meaningful on an AVX2 host; modern-mode
    // claims detection, not silicon.)
    if !avx2_available() {
        return;
    }
    let a: Vec<f32> = (0..32).map(|i| (i as f32) * 1.25 - 10.0).collect();
    let b: Vec<f32> = a.iter().map(|v| v * 2.0 + 1.0).collect();
    for op in [ArithOp::Add, ArithOp::Sub, ArithOp::Mul, ArithOp::Div, ArithOp::Min, ArithOp::Max] {
        let (via_sim, sim_tier) = dispatch_arith(&a, Some(&b), op, Policy::ForceAvx512f).unwrap();
        assert_eq!(sim_tier, Tier::Avx512f);
        let (via_avx2, avx2_tier) = dispatch_arith(&a, Some(&b), op, Policy::ForceAvx2).unwrap();
        assert_eq!(avx2_tier, Tier::Avx2);
        assert_eq!(via_sim, via_avx2, "op {op:?} diverged under modern-mode");
    }
}
