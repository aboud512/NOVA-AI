//! Tests for AVX2 kernels and the three-tier dispatch (P5-W3).
//!
//! Covers: AVX2 availability detection, AVX2 vs Scalar consistency, the
//! fallback chain (AVX2 → SSE2 → Scalar), refusal with `NOVA6004` when
//! AVX2 is forced but unavailable, and determinism. No AVX-512, no GPU,
//! no engine.

use nova_errors::Diagnostic;
use nova_tensor::dispatch::{dispatch_arith, dispatch_reduce, KERNEL_NOT_FOUND, Policy, Tier};
use nova_tensor::sse2::{ArithOp, ReduceOp};
use nova_tensor::simd::{host_tier, avx2_available, sse2_available};

#[test]
fn cpu_feature_detection_reports_avx2_accurately() {
    #[cfg(not(feature = "legacy-mode"))]
    assert_eq!(
        avx2_available(),
        std::arch::is_x86_feature_detected!("avx2")
    );
    // Under `--features legacy-mode`, AVX2 is reported unavailable by design
    // (HP-LEGACY simulation); the host's own detection is unchanged.
    #[cfg(feature = "legacy-mode")]
    assert!(!avx2_available());
    let expected = if nova_tensor::avx512f_available() {
        nova_tensor::simd::SimdTier::Avx512f
    } else if avx2_available() {
        nova_tensor::simd::SimdTier::Avx2
    } else if sse2_available() {
        nova_tensor::simd::SimdTier::Sse2
    } else {
        nova_tensor::simd::SimdTier::Scalar
    };
    assert_eq!(host_tier(), expected);
}

#[test]
fn fallback_chain_uses_best_available_tier() {
    let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let (_, tier) =
        dispatch_arith(&a, Some(&a[..]), ArithOp::Add, Policy::Auto).unwrap();
    assert_eq!(
        tier,
        if nova_tensor::avx512f_available() {
            Tier::Avx512f
        } else if avx2_available() {
            Tier::Avx2
        } else if sse2_available() {
            Tier::Sse2
        } else {
            Tier::Scalar
        }
    );
}

#[test]
fn sse2_avx2_fallback_chain() {
    // AVX2 request must not fall back silently to SSE2/Scalar:
    // ForceAvx2 on a host without AVX2 is refused with NOVA6004.
    if avx2_available() {
        // On an AVX2 host, ForceAvx2 serves AVX2; ForceSse2 serves SSE2.
        let (avx2_out, avx2_tier) =
            dispatch_arith(&[1.0, 2.0], Some(&[3.0, 4.0]), ArithOp::Add, Policy::ForceAvx2)
                .unwrap();
        assert_eq!(avx2_tier, Tier::Avx2);
        assert_eq!(avx2_out, vec![4.0, 6.0]);

        let (sse2_out, sse2_tier) =
            dispatch_arith(&[1.0, 2.0], Some(&[3.0, 4.0]), ArithOp::Add, Policy::ForceSse2)
                .unwrap();
        assert_eq!(sse2_tier, Tier::Sse2);
        assert_eq!(sse2_out, vec![4.0, 6.0]);
    } else {
        // On a non-AVX2 host, ForceAvx2 is refused with NOVA6004.
        let err: Diagnostic = dispatch_arith(
            &[1.0f32],
            Some(&[1.0f32]),
            ArithOp::Add,
            Policy::ForceAvx2,
        )
        .unwrap_err();
        assert_eq!(err.code, KERNEL_NOT_FOUND);
        assert_eq!(err.code, "NOVA6004");

        // Scalar still serves (SSE2 too if available).
        let (out, tier) = dispatch_arith(&[1.0, 2.0], Some(&[3.0, 4.0]), ArithOp::Add, Policy::Auto).unwrap();
        assert_eq!(out, vec![4.0, 6.0]);
        assert!(tier == Tier::Sse2 || tier == Tier::Scalar);
    }
}

#[test]
fn avx2_arith_matches_scalar_reference_when_available() {
    if !avx2_available() {
        return;
    }
    let a: Vec<f32> = vec![1.0, -2.0, 3.0, -4.0, 5.0, 0.0, 100.0, -100.0];
    let b: Vec<f32> = vec![2.0, 3.0, -1.0, 2.0, -1.0, 7.0, 0.5, -0.5];

    for op in [
        ArithOp::Add,
        ArithOp::Sub,
        ArithOp::Mul,
        ArithOp::Div,
        ArithOp::Neg,
        ArithOp::Abs,
        ArithOp::Min,
        ArithOp::Max,
    ] {
        let b_ref: Option<&[f32]> = match op {
            ArithOp::Neg | ArithOp::Abs => None,
            _ => Some(&b[..]),
        };
        let (avx2, avx2_tier) =
            dispatch_arith(&a, b_ref, op, Policy::ForceAvx2).expect("AVX2 must serve when forced");
        assert_eq!(avx2_tier, Tier::Avx2);
        let (scalar, scalar_tier) =
            dispatch_arith(&a, b_ref, op, Policy::ForceScalar).expect("Scalar must always serve");
        assert_eq!(scalar_tier, Tier::Scalar);

        for i in 0..a.len() {
            let diff = (avx2[i] - scalar[i]).abs();
            assert!(
                diff < 1e-6,
                "op {:?} index {}: avx2={} scalar={} diff={}",
                op,
                i,
                avx2[i],
                scalar[i],
                diff
            );
        }
    }
}

#[test]
fn avx2_reduce_matches_scalar_reference_when_available() {
    if !avx2_available() {
        return;
    }
    let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0];

    let (avx2_sum, tier) = dispatch_reduce(&a, ReduceOp::Sum, Policy::ForceAvx2)
        .expect("AVX2 reduce sum must serve when forced");
    assert_eq!(tier, Tier::Avx2);
    let (scalar_sum, _) = dispatch_reduce(&a, ReduceOp::Sum, Policy::ForceScalar).unwrap();
    assert!((avx2_sum - scalar_sum).abs() < 1e-6);

    let (avx2_mean, tier) = dispatch_reduce(&a, ReduceOp::Mean, Policy::ForceAvx2)
        .expect("AVX2 reduce mean must serve when forced");
    assert_eq!(tier, Tier::Avx2);
    let (scalar_mean, _) = dispatch_reduce(&a, ReduceOp::Mean, Policy::ForceScalar).unwrap();
    assert!((avx2_mean - scalar_mean).abs() < 1e-6);
}

#[test]
fn force_avx2_is_refused_with_nova6004_when_unavailable() {
    if avx2_available() {
        return;
    }
    let err: Diagnostic = dispatch_arith(
        &[1.0f32],
        Some(&[1.0f32]),
        ArithOp::Add,
        Policy::ForceAvx2,
    )
    .unwrap_err();
    assert_eq!(err.code, KERNEL_NOT_FOUND);
    assert_eq!(err.code, "NOVA6004");

    let err: Diagnostic = dispatch_reduce(&[1.0f32], ReduceOp::Sum, Policy::ForceAvx2)
        .unwrap_err();
    assert_eq!(err.code, "NOVA6004");
}

#[test]
fn avx2_determinism_same_input_same_output() {
    if !avx2_available() {
        return;
    }
    let a: Vec<f32> = vec![1.5, -2.5, 3.5, -4.5, 0.0];
    let policy = Policy::ForceAvx2;
    let (r1, _) = dispatch_arith(&a, Some(&a[..]), ArithOp::Mul, policy).unwrap();
    let (r2, _) = dispatch_arith(&a, Some(&a[..]), ArithOp::Mul, policy).unwrap();
    assert_eq!(r1, r2);

    let (m1, _) = dispatch_reduce(&a, ReduceOp::Mean, policy).unwrap();
    let (m2, _) = dispatch_reduce(&a, ReduceOp::Mean, policy).unwrap();
    assert_eq!(m1, m2);
}

#[test]
fn avx2_remainder_tail_matches_scalar_bitwise() {
    if !avx2_available() {
        return; // AVX2 not reported (e.g. legacy-mode): nothing to check
    }
    // Length 19: 2 full __m256 blocks + one __m128 block + a 3-lane tail.
    let a: Vec<f32> = (0..19).map(|i| (i as f32) * 1.25 - 10.0).collect();
    let b: Vec<f32> = a.iter().map(|v| v * 2.0 + 1.0).collect();
    for op in [ArithOp::Add, ArithOp::Sub, ArithOp::Mul, ArithOp::Div, ArithOp::Min, ArithOp::Max] {
        let (avx2, tier) = dispatch_arith(&a, Some(&b), op, Policy::ForceAvx2).unwrap();
        assert_eq!(tier, Tier::Avx2);
        let (scalar, _) = dispatch_arith(&a, Some(&b), op, Policy::ForceScalar).unwrap();
        assert_eq!(avx2, scalar, "op {op:?} diverged on the remainder tail");
    }
}

#[test]
fn avx2_reduction_remainder_matches_scalar_within_tolerance() {
    if !avx2_available() {
        return; // AVX2 not reported (e.g. legacy-mode): nothing to check
    }
    let a: Vec<f32> = (0..19).map(|i| (i as f32) * 3.0 + 0.5).collect();
    let (avx2, tier) = dispatch_reduce(&a, ReduceOp::Sum, Policy::ForceAvx2).unwrap();
    assert_eq!(tier, Tier::Avx2);
    let (scalar, _) = dispatch_reduce(&a, ReduceOp::Sum, Policy::ForceScalar).unwrap();
    assert!((avx2 - scalar).abs() <= 1e-6 * scalar.abs().max(1e-30));
}
