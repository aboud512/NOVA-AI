//! Tests for SSE2 kernels and the dispatch table (P5-W2).
//!
//! Covers: SSE2 availability detection, SSE2 vs Scalar consistency,
//! automatic fallback to Scalar when SSE2 is unavailable, refusal with
//! `NOVA6004` when SSE2 is forced but unavailable, and determinism.
//! No AVX2, no GPU, no engine.

use nova_errors::Diagnostic;
use nova_tensor::dispatch::{dispatch_arith, dispatch_reduce, KERNEL_NOT_FOUND, Policy, Tier};
use nova_tensor::sse2::{ArithOp, ReduceOp};
use nova_tensor::simd::{host_tier, avx2_available, sse2_available};

#[test]
fn sse2_availability_matches_host_feature_detection() {
    assert_eq!(
        sse2_available(),
        std::arch::is_x86_feature_detected!("sse2")
    );
    #[cfg(not(feature = "legacy-mode"))]
    assert_eq!(
        avx2_available(),
        std::arch::is_x86_feature_detected!("avx2")
    );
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
fn sse2_arith_matches_scalar_reference_when_available() {
    if !sse2_available() {
        // Cannot test what the host lacks; the fallback path is covered
        // elsewhere.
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
        let (sse2, sse2_tier) =
            dispatch_arith(&a, b_ref, op, Policy::ForceSse2).expect("SSE2 must serve when forced");
        assert_eq!(sse2_tier, Tier::Sse2, "SSE2 tier must be selected");
        let (scalar, scalar_tier) =
            dispatch_arith(&a, b_ref, op, Policy::ForceScalar).expect("Scalar must always serve");
        assert_eq!(scalar_tier, Tier::Scalar, "Scalar tier must be selected");

        // Results must agree within the published tolerance.
        for i in 0..a.len() {
            let diff = (sse2[i] - scalar[i]).abs();
            assert!(
                diff < 1e-6,
                "op {:?} index {}: sse2={} scalar={} diff={}",
                op,
                i,
                sse2[i],
                scalar[i],
                diff
            );
        }
    }
}

#[test]
fn sse2_reduce_matches_scalar_reference_when_available() {
    if !sse2_available() {
        return;
    }
    let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0];

    let (sse2_sum, tier) = dispatch_reduce(&a, ReduceOp::Sum, Policy::ForceSse2)
        .expect("SSE2 reduce sum must serve when forced");
    assert_eq!(tier, Tier::Sse2);
    let (scalar_sum, _) = dispatch_reduce(&a, ReduceOp::Sum, Policy::ForceScalar).unwrap();
    assert!((sse2_sum - scalar_sum).abs() < 1e-6);

    let (sse2_mean, tier) = dispatch_reduce(&a, ReduceOp::Mean, Policy::ForceSse2)
        .expect("SSE2 reduce mean must serve when forced");
    assert_eq!(tier, Tier::Sse2);
    let (scalar_mean, _) = dispatch_reduce(&a, ReduceOp::Mean, Policy::ForceScalar).unwrap();
    assert!((sse2_mean - scalar_mean).abs() < 1e-6);
}

#[test]
fn auto_policy_uses_best_available_tier() {
    let a: Vec<f32> = vec![1.0, 2.0, 3.0];
    let (_, tier) = dispatch_arith(&a, Some(&a[..]), ArithOp::Add, Policy::Auto).unwrap();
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
    let (result, _) = dispatch_arith(&a, Some(&a[..]), ArithOp::Add, Policy::Auto).unwrap();
    assert_eq!(result, vec![2.0, 4.0, 6.0]);
}

#[test]
fn force_sse2_is_refused_with_nova6004_when_unavailable() {
    if sse2_available() {
        // Cannot test refusal on a host that has SSE2.
        return;
    }
    let err: Diagnostic = dispatch_arith(
        &[1.0f32],
        Some(&[1.0f32]),
        ArithOp::Add,
        Policy::ForceSse2,
    )
    .unwrap_err();
    assert_eq!(err.code, KERNEL_NOT_FOUND);
    assert_eq!(err.code, "NOVA6004");

    let err: Diagnostic = dispatch_reduce(&[1.0f32], ReduceOp::Sum, Policy::ForceSse2)
        .unwrap_err();
    assert_eq!(err.code, "NOVA6004");
}

#[test]
fn force_scalar_always_works() {
    let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let (result, tier) =
        dispatch_arith(&a, Some(&a[..]), ArithOp::Mul, Policy::ForceScalar).unwrap();
    assert_eq!(tier, Tier::Scalar);
    assert_eq!(result, vec![1.0, 4.0, 9.0, 16.0]);
}

#[test]
fn determinism_same_input_same_output() {
    let a: Vec<f32> = vec![1.5, -2.5, 3.5, -4.5, 0.0];
    let policy = if sse2_available() { Policy::ForceSse2 } else { Policy::ForceScalar };
    let (r1, _) = dispatch_arith(&a, Some(&a[..]), ArithOp::Mul, policy).unwrap();
    let (r2, _) = dispatch_arith(&a, Some(&a[..]), ArithOp::Mul, policy).unwrap();
    assert_eq!(r1, r2);

    let (m1, _) = dispatch_reduce(&a, ReduceOp::Mean, policy).unwrap();
    let (m2, _) = dispatch_reduce(&a, ReduceOp::Mean, policy).unwrap();
    assert_eq!(m1, m2);
}

#[test]
fn empty_reduce_mean_is_refused() {
    let a: Vec<f32> = vec![];
    let err: Diagnostic = dispatch_reduce(&a, ReduceOp::Mean, Policy::Auto).unwrap_err();
    assert_eq!(err.code, KERNEL_NOT_FOUND);
}

#[test]
fn sse2_remainder_tail_matches_scalar_bitwise() {
    // Length 13: 3 full __m128 blocks + a 1-lane remainder.
    let a: Vec<f32> = (0..13).map(|i| (i as f32) * 1.5 - 9.0).collect();
    let b: Vec<f32> = a.iter().map(|v| v + 3.0).collect();
    for op in [ArithOp::Add, ArithOp::Sub, ArithOp::Mul, ArithOp::Div, ArithOp::Min, ArithOp::Max] {
        let (sse2, tier) = dispatch_arith(&a, Some(&b), op, Policy::ForceSse2).unwrap();
        assert_eq!(tier, Tier::Sse2);
        let (scalar, _) = dispatch_arith(&a, Some(&b), op, Policy::ForceScalar).unwrap();
        assert_eq!(sse2, scalar, "op {op:?} diverged on the remainder tail");
    }
}

#[test]
fn sse2_reduction_remainder_matches_scalar_within_tolerance() {
    let a: Vec<f32> = (0..13).map(|i| (i as f32) * 2.0 + 1.0).collect();
    let (sse2, tier) = dispatch_reduce(&a, ReduceOp::Sum, Policy::ForceSse2).unwrap();
    assert_eq!(tier, Tier::Sse2);
    let (scalar, _) = dispatch_reduce(&a, ReduceOp::Sum, Policy::ForceScalar).unwrap();
    assert!((sse2 - scalar).abs() <= 1e-6 * scalar.abs().max(1e-30));
}
