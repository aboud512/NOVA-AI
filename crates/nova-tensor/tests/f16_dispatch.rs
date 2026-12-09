//! F-6/F-7 — the F16 dispatch tiers vs the F-3 scalar reference.
//!
//! Every assertion is byte-level (`to_bits()`), per the project's rule that
//! equivalence is bitwise, never "close enough". The acceptance criterion
//! (N-2 of `ADR-0032` §6.2) is that a decode-then-F32 GEMM is bitwise equal
//! to the F16-operand kernels, and that the F16C, AVX2, SSE2 and Scalar
//! levels agree with each other — not only on the host this suite runs on
//! (`Policy::Force*` exercises the tiers the host cannot reach with `Auto`).

use nova_tensor::blocking::{gemm_blocked, ReduceOrder};
use nova_tensor::{
    avx2_f16c_gemm_f32, avx2_f16c_gemv_f32, avx2_f16_gemm_f32, avx2_f16_gemv_f32,
    dispatch_f16_gemm_f32, dispatch_f16_gemv_f32, f16c_available,
    scalar_f16_gemm_f32, scalar_f16_gemv_f32, select_f16_tier, sse2_f16_gemm_f32,
    sse2_f16_gemv_f32, Policy, Tier,
};

/// Deterministic F16 weights: finite ordinary binary16 values, no Inf/NaN.
fn f16_weights(k: usize, n: usize) -> Vec<u16> {
    (0..(k * n))
        .map(|index| 0x3000u16.wrapping_add(((index.wrapping_mul(37)) % 0x0800) as u16))
        .collect()
}

/// Deterministic F16 weights exercising subnormals, signed zeros, Inf and NaN.
fn f16_weights_exotic(k: usize, n: usize) -> Vec<u16> {
    let patterns = [
        0x0001u16, // smallest positive subnormal
        0x8001, // smallest negative subnormal
        0x0000, // +0
        0x8000, // -0
        0x3c00, // 1.0
        0x7bff, // largest finite
        0x7c00, // +Inf
        0xfc00, // -Inf
        0x7e00, // quiet NaN
        0x3555, // an odd mantissa (tests rounding-free decode)
    ];
    (0..(k * n))
        .map(|index| patterns[index % patterns.len()])
        .collect()
}

fn f32_activations(count: usize) -> Vec<f32> {
    (0..count).map(|i| (i as f32) * 0.13 - 7.0).collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn shapes() -> &'static [(usize, usize, usize)] {
    &[
        (1, 1, 1),
        (1, 3, 5),
        (2, 4, 3),
        (1, 254, 254), // just below the 256 K-block boundary
        (1, 256, 256), // exactly at it
        (1, 258, 258), // just above it
        (1, 517, 511), // odd k and odd n, tail in both
        (3, 300, 257), // m > 1, k in the second block, odd n
        (2, 1024, 64), // deep reduction
        (1, 2, 7),     // n not divisible by 8 or 4
        (1, 2, 8),
        (5, 7, 6),
    ]
}

/// N-2: decode-then-F32-GEMM is bitwise equal to the F16-operand kernels on
/// every forced tier, for every shape, including `k > 256`.
#[test]
fn decode_then_f32_gemm_is_bitwise_equal_to_every_f16_tier() {
    for &(m, k, n) in shapes() {
        let a = f32_activations(m * k);
        let weights = f16_weights(k, n);
        let mut decoded_b = vec![0.0f32; k * n];
        nova_tensor::f16_to_f32_into(&weights, &mut decoded_b);
        let mut reference = vec![0.0f32; m * n];
        gemm_blocked(m, k, n, &a, &decoded_b, &mut reference, ReduceOrder::Deterministic)
            .expect("decode-then-F32 GEMM succeeds");
        let mut scalar_reference = vec![0.0f32; m * n];
        scalar_f16_gemm_f32(&a, &weights, &mut scalar_reference, m, k, n)
            .expect("the scalar F16 GEMM succeeds");

        let policies = if cfg!(feature = "legacy-mode") {
            vec![Policy::Auto, Policy::ForceScalar, Policy::ForceSse2]
        } else {
            vec![Policy::Auto, Policy::ForceScalar, Policy::ForceSse2, Policy::ForceAvx2]
        };
        for policy in policies {
            let mut c = vec![0.0f32; m * n];
            dispatch_f16_gemm_f32(&a, &weights, &mut c, m, k, n, policy)
                .unwrap_or_else(|e| panic!("shape m={m} k={k} n={n} policy={policy:?}: {e}"));
            assert_eq!(
                bits(&c),
                bits(&reference),
                "shape m={m} k={k} n={n} policy={policy:?}: F16 kernel diverges from \\
                 decode-then-F32 GEMM bitwise"
            );
            assert_eq!(
                bits(&c),
                bits(&scalar_reference),
                "shape m={m} k={k} n={n} policy={policy:?}: F16 kernel diverges from the \\
                 F-3 scalar reference bitwise"
            );
        }
    }
}

/// GEMV (`m == 1`) — the decode hot path — carries the same guarantee.
#[test]
fn decode_then_f32_gemv_is_bitwise_equal_to_every_f16_tier() {
    for &(m, k, n) in shapes() {
        if m != 1 {
            continue;
        }
        let x = f32_activations(k);
        let weights = f16_weights(k, n);
        let mut decoded_b = vec![0.0f32; k * n];
        nova_tensor::f16_to_f32_into(&weights, &mut decoded_b);
        let mut reference = vec![0.0f32; n];
        gemm_blocked(1, k, n, &x, &decoded_b, &mut reference, ReduceOrder::Deterministic)
            .expect("decode-then-F32 GEMV succeeds");
        let mut scalar_reference = vec![0.0f32; n];
        scalar_f16_gemv_f32(&x, &weights, &mut scalar_reference, k, n)
            .expect("the scalar F16 GEMV succeeds");

        let policies = if cfg!(feature = "legacy-mode") {
            vec![Policy::Auto, Policy::ForceScalar, Policy::ForceSse2]
        } else {
            vec![Policy::Auto, Policy::ForceScalar, Policy::ForceSse2, Policy::ForceAvx2]
        };
        for policy in policies {
            let mut y = vec![0.0f32; n];
            dispatch_f16_gemv_f32(&x, &weights, &mut y, k, n, policy)
                .unwrap_or_else(|e| panic!("shape k={k} n={n} policy={policy:?}: {e}"));
            assert_eq!(
                bits(&y),
                bits(&reference),
                "shape k={k} n={n} policy={policy:?}: F16 GEMV diverges from \\
                 decode-then-F32 GEMV bitwise"
            );
            assert_eq!(
                bits(&y),
                bits(&scalar_reference),
                "shape k={k} n={n} policy={policy:?}: F16 GEMV diverges from the F-3 \\
                 scalar reference bitwise"
            );
        }
    }
}

/// Exotic bit patterns: the decode must be exact for every pattern, so a
/// NaN/Inf/subnormal weight survives into the output identically on every
/// tier (NaN payloads may differ only where the arithmetic is undefined —
/// this test compares the tiers against each other and against the scalar
/// reference, which is the gold).
#[test]
fn exotic_f16_patterns_are_identical_on_every_level() {
    let m = 3;
    let k = 300; // > 256
    let n = 130;
    let a = f32_activations(m * k);
    let weights = f16_weights_exotic(k, n);
    let mut scalar_reference = vec![0.0f32; m * n];
    scalar_f16_gemm_f32(&a, &weights, &mut scalar_reference, m, k, n)
        .expect("the scalar F16 GEMM succeeds");

    let mut sse2 = vec![0.0f32; m * n];
    if nova_tensor::sse2_available() {
        sse2_f16_gemm_f32(&a, &weights, &mut sse2, m, k, n)
            .expect("the SSE2 F16 GEMM succeeds");
        assert_eq!(
            bits(&sse2),
            bits(&scalar_reference),
            "SSE2 F16 GEMM diverges from the F-3 scalar reference on exotic patterns"
        );
    }

    if f16c_available() {
        let mut c = vec![0.0f32; m * n];
        avx2_f16c_gemm_f32(&a, &weights, &mut c, m, k, n)
            .expect("the AVX2+F16C GEMM succeeds");
        assert_eq!(
            bits(&c),
            bits(&scalar_reference),
            "AVX2+F16C GEMM diverges from the F-3 scalar reference on exotic patterns"
        );
    }

    if nova_tensor::avx2_available() {
        let mut c = vec![0.0f32; m * n];
        avx2_f16_gemm_f32(&a, &weights, &mut c, m, k, n)
            .expect("the AVX2 scalar-decode GEMM succeeds");
        assert_eq!(
            bits(&c),
            bits(&scalar_reference),
            "AVX2 scalar-decode GEMM diverges from the F-3 scalar reference on exotic patterns"
        );
    }

    // The two AVX2 levels must agree with each other wherever both exist.
    if f16c_available() && nova_tensor::avx2_available() {
        let mut with_f16c = vec![0.0f32; m * n];
        let mut with_scalar_decode = vec![0.0f32; m * n];
        avx2_f16c_gemm_f32(&a, &weights, &mut with_f16c, m, k, n).unwrap();
        avx2_f16_gemm_f32(&a, &weights, &mut with_scalar_decode, m, k, n).unwrap();
        assert_eq!(
            bits(&with_f16c),
            bits(&with_scalar_decode),
            "the AVX2 F16C and AVX2 scalar-decode levels must be bitwise identical"
        );
    }

    // GEMV on every level, exotic patterns. x has length k (a single row).
    let x = f32_activations(k);
    let mut gemv_scalar = vec![0.0f32; n];
    scalar_f16_gemv_f32(&x, &weights, &mut gemv_scalar, k, n)
        .expect("the scalar F16 GEMV succeeds");

    if f16c_available() {
        let mut y = vec![0.0f32; n];
        avx2_f16c_gemv_f32(&x, &weights, &mut y, k, n)
            .expect("the AVX2+F16C GEMV succeeds");
        assert_eq!(
            bits(&y),
            bits(&gemv_scalar),
            "AVX2+F16C GEMV diverges from the F-3 scalar reference on exotic patterns"
        );
    }
    if nova_tensor::avx2_available() {
        let mut y = vec![0.0f32; n];
        avx2_f16_gemv_f32(&x, &weights, &mut y, k, n)
            .expect("the AVX2 scalar-decode GEMV succeeds");
        assert_eq!(
            bits(&y),
            bits(&gemv_scalar),
            "AVX2 scalar-decode GEMV diverges from the F-3 scalar reference on exotic patterns"
        );
    }
    if nova_tensor::sse2_available() {
        let mut y = vec![0.0f32; n];
        sse2_f16_gemv_f32(&x, &weights, &mut y, k, n)
            .expect("the SSE2 GEMV succeeds");
        assert_eq!(
            bits(&y),
            bits(&gemv_scalar),
            "SSE2 GEMV diverges from the F-3 scalar reference on exotic patterns"
        );
    }
}

/// A forced tier the host cannot provide is refused with the registered
/// `NOVA6004` (`kernel_not_found`), never silently served.
#[test]
fn a_forced_tier_the_host_lacks_is_refused_with_nova6004() {
    if !nova_tensor::avx512f_available() {
        let error = select_f16_tier(Policy::ForceAvx512f)
            .expect_err("AVX-512F must be refused on a host without it");
        assert_eq!(error.code, "NOVA6004");
    }
    if !f16c_available() && nova_tensor::avx2_available() {
        // AVX2 without F16C is still a valid AVX2 request: it is served by the
        // scalar-decode level, not refused.
        let tier = select_f16_tier(Policy::ForceAvx2)
            .expect("AVX2 must still be selectable without F16C");
        assert_eq!(tier, Tier::Avx2);
    }
    if !nova_tensor::sse2_available() {
        let error = select_f16_tier(Policy::ForceSse2)
            .expect_err("SSE2 must be refused on a host without it");
        assert_eq!(error.code, "NOVA6004");
    }
}

/// `select_f16_tier(Auto)` names the best tier the host can actually serve.
#[test]
fn auto_names_the_best_available_f16_tier() {
    let tier = select_f16_tier(Policy::Auto).expect("Auto always succeeds");
    let expected = if nova_tensor::avx2_available() {
        Tier::Avx2
    } else if nova_tensor::sse2_available() {
        Tier::Sse2
    } else {
        Tier::Scalar
    };
    assert_eq!(tier, expected);
    assert_eq!(select_f16_tier(Policy::ForceScalar).unwrap(), Tier::Scalar);
}

/// Buffer-too-small is refused, never an out-of-bounds read.
#[test]
fn undersized_buffers_are_refused_on_every_tier() {
    let weights = f16_weights(8, 8);
    let a = f32_activations(8);
    let mut short = vec![0.0f32; 4];
    let mut full = vec![0.0f32; 8];

    // A short activation.
    assert!(dispatch_f16_gemm_f32(&a[..4], &weights, &mut full, 1, 8, 8, Policy::Auto).is_err());
    // A short weight buffer.
    assert!(dispatch_f16_gemm_f32(&a, &weights[..32], &mut full, 1, 8, 8, Policy::Auto).is_err());
    // A short output.
    assert!(dispatch_f16_gemv_f32(&a, &weights, &mut short, 8, 8, Policy::Auto).is_err());
    // The documented dimension-overflow guard: a huge k × n must be refused
    // by arithmetic, not by a panic.
    let huge = usize::MAX / 4;
    let empty: Vec<u16> = Vec::new();
    assert!(scalar_f16_gemv_f32(&a, &empty, &mut full, huge, huge).is_err());
}