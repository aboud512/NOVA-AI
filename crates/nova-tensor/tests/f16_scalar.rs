//! F-3 — the scalar F16 reference kernels vs the F32 reference paths.
//!
//! Every numerical assertion in this suite is **bitwise** (`to_bits()`) —
//! the project's rule: equivalence is never "close enough". The error metrics
//! (max absolute difference, max relative difference, RMS error) are
//! reported as well, and they are all exactly zero because the bitwise
//! comparison passes.
//!
//! Three references are used:
//!
//! 1. `naive_gemm` / `naive_gemv` — the in-test scalar triple loop, the same
//!    traversal order as the engine's `naive_gemm`
//!    (`nova-engine/src/real_forward.rs`): `i` outer, `j` middle, `k`
//!    ascending inner, one F32 accumulator per output element.
//! 2. The **whole F16 weight decoded to F32 first** (through the F-2
//!    primitive `f16_to_f32_into`), then the F32 kernel — the contract's
//!    literal F-3 acceptance criterion.
//! 3. The AVX2/SSE2 F32 kernels, when the host reports them available — the
//!    production path on this host, and the path the F-1 golden baseline was
//!    produced with.
//!
//! The F16 fixtures are generated, not copied from the container: a
//! pseudo-random generator produces finite, moderate-magnitude binary16
//! patterns, and the special-value cases (NaN, infinity, subnormal, signed
//! zero, extremes) are injected explicitly.

use std::path::Path;

use nova_tensor::blocking::{gemm_blocked, ReduceOrder};
use nova_tensor::f16_convert::f16_to_f32_into;
use nova_tensor::f16_scalar::{scalar_f16_gemv_f32, scalar_f16_gemm_f32, ScalarF16Error};
use nova_tensor::resident::{ResidentLayout, ResidentTensor, WeightOwner, WeightRole};

// ---------------------------------------------------------------------------
// References
// ---------------------------------------------------------------------------

/// The engine's scalar reference (`naive_gemm` in `real_forward.rs`): one F32
/// accumulator per output element, `k` ascending, output written.
fn naive_gemm(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += a[i * k + kk] * b[kk * n + j];
            }
            c[i * n + j] = acc;
        }
    }
    c
}

/// The engine's scalar reference for the single-row case.
fn naive_gemv(x: &[f32], b: &[f32], k: usize, n: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; n];
    for j in 0..n {
        let mut acc = 0.0f32;
        for kk in 0..k {
            acc += x[kk] * b[kk * n + j];
        }
        y[j] = acc;
    }
    y
}

/// The whole F16 weight decoded to F32 through the F-2 primitive — the
/// contract's "decode whole B, then run the F32 kernel" reference.
fn decode_whole(b_f16: &[u16]) -> Vec<f32> {
    let mut decoded = vec![0.0f32; b_f16.len()];
    f16_to_f32_into(b_f16, &mut decoded);
    decoded
}

/// The 256-wide K-blocked reduction of `blocking.rs`'s tile path — used only
/// to *document* the order sensitivity (see
/// `the_k_accumulation_is_ascending_and_not_k_blocked`).
fn tiled_reference_k_blocked(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    const K_BLOCK: usize = 256;
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut total = 0.0f32;
            let mut kk = 0;
            while kk < k {
                let k1 = (kk + K_BLOCK).min(k);
                let mut block = 0.0f32;
                for step in kk..k1 {
                    block += a[i * k + step] * b[step * n + j];
                }
                total += block;
                kk = k1;
            }
            c[i * n + j] = total;
        }
    }
    c
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn assert_bits_eq(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(
        bits(actual),
        bits(expected),
        "{label}: the F16 kernel diverges from its F32 reference bitwise"
    );
}

/// The numerical error metrics the F-3 report has to carry.
#[derive(Debug)]
struct Metrics {
    max_abs_diff: f64,
    max_rel_diff: f64,
    rms_error: f64,
    bitwise_mismatches: usize,
}

fn metrics(actual: &[f32], expected: &[f32]) -> Metrics {
    assert_eq!(actual.len(), expected.len(), "metric inputs differ in length");
    let mut max_abs_diff = 0.0f64;
    let mut max_rel_diff = 0.0f64;
    let mut sum_of_squares = 0.0f64;
    let mut bitwise_mismatches = 0usize;
    for (got, want) in actual.iter().zip(expected.iter()) {
        if got.to_bits() != want.to_bits() {
            bitwise_mismatches += 1;
        }
        let absolute = (*got as f64 - *want as f64).abs();
        let denominator = want.abs() as f64;
        let relative = if denominator == 0.0 { 0.0 } else { absolute / denominator };
        if absolute > max_abs_diff {
            max_abs_diff = absolute;
        }
        if relative > max_rel_diff {
            max_rel_diff = relative;
        }
        sum_of_squares += absolute * absolute;
    }
    let rms_error = (sum_of_squares / actual.len().max(1) as f64).sqrt();
    Metrics {
        max_abs_diff,
        max_rel_diff,
        rms_error,
        bitwise_mismatches,
    }
}

// ---------------------------------------------------------------------------
// Fixture generators
// ---------------------------------------------------------------------------

/// A deterministic 64-bit LCG — no external dependency, reproducible runs.
fn next_u32(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 33) as u32
}

/// A pseudo-random, finite, moderate-magnitude binary16 pattern: random sign,
/// exponent 5..=15 (so the value sits in 2⁻²² … 2¹⁶), random 10-bit
/// mantissa. No NaN, no infinity, no subnormal.
fn random_f16_bits(state: &mut u64) -> u16 {
    let sign = (next_u32(state) & 1) << 15;
    let exponent = 5 + (next_u32(state) % 11);
    let mantissa = next_u32(state) & 0x03ff;
    (sign | (exponent << 10) | mantissa) as u16
}

/// A pseudo-random F32 activation in a moderate range.
fn random_f32(state: &mut u64) -> f32 {
    (next_u32(state) as f32 / u32::MAX as f32) * 8.0 - 4.0
}

fn random_f16_tensor(state: &mut u64, elements: usize) -> Vec<u16> {
    (0..elements).map(|_| random_f16_bits(state)).collect()
}

fn random_f32_tensor(state: &mut u64, elements: usize) -> Vec<f32> {
    (0..elements).map(|_| random_f32(state)).collect()
}

/// The dimensional matrix the contract names: 1 / 7 / 8 / 16 / 33.
const CONTRACT_DIMS: [usize; 5] = [1, 7, 8, 16, 33];

/// The widths that exercise the future SIMD kernels' tails (8 lanes for AVX2,
/// 4 for SSE2) — the F-3 reference is scalar end to end, so every one of
/// these is a "tail" case for it.
const TAIL_WIDTHS: [usize; 11] = [1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33];

// ---------------------------------------------------------------------------
// The contract's acceptance criterion (d) — decode the whole B, then GEMM
// ---------------------------------------------------------------------------

#[test]
fn gemm_matches_the_decoded_f32_reference_bitwise() {
    let mut state = 0x5eed_1234_9abc_def0u64;
    let shapes = [
        (1usize, 1usize, 1usize),
        (1, 7, 8),
        (2, 16, 33),
        (3, 33, 7),
        (4, 8, 16),
        (2, 64, 40),
        (1, 128, 129),
        (3, 256, 17),
    ];
    for (m, k, n) in shapes {
        let a = random_f32_tensor(&mut state, m * k);
        let b_f16 = random_f16_tensor(&mut state, k * n);
        let b_f32 = decode_whole(&b_f16);
        let expected = naive_gemm(&a, &b_f32, m, k, n);

        let mut actual = vec![0.0f32; m * n];
        scalar_f16_gemm_f32(&a, &b_f16, &mut actual, m, k, n).expect("the kernel accepts the shape");

        assert_bits_eq(&actual, &expected, &format!("GEMM m={m} k={k} n={n}"));
    }
}

#[test]
fn gemv_matches_the_decoded_f32_reference_bitwise() {
    let mut state = 0xfeed_0f16_5ca1_0001u64;
    let shapes = [
        (1usize, 1usize),
        (7, 8),
        (16, 33),
        (33, 7),
        (64, 40),
        (128, 129),
        (256, 17),
    ];
    for (k, n) in shapes {
        let x = random_f32_tensor(&mut state, k);
        let b_f16 = random_f16_tensor(&mut state, k * n);
        let b_f32 = decode_whole(&b_f16);
        let expected = naive_gemv(&x, &b_f32, k, n);

        let mut actual = vec![0.0f32; n];
        scalar_f16_gemv_f32(&x, &b_f16, &mut actual, k, n).expect("the kernel accepts the shape");

        assert_bits_eq(&actual, &expected, &format!("GEMV k={k} n={n}"));
    }
}

/// The contract's criterion (d) literally: decode the whole `B` to F32, run
/// `gemm_blocked` on it, and compare against the F16 kernel. The shapes stay
/// inside a single 256-wide K-block, so the comparison holds on the F32 tile
/// path and on the AVX2/SSE2 dispatch path alike.
#[test]
fn gemm_matches_gemm_blocked_on_the_decoded_weight() {
    let mut state = 0x1111_2222_3333_4444u64;
    for (m, k, n) in [(1usize, 1usize, 1usize), (2, 32, 40), (3, 64, 17), (1, 256, 9)] {
        let a = random_f32_tensor(&mut state, m * k);
        let b_f16 = random_f16_tensor(&mut state, k * n);
        let b_f32 = decode_whole(&b_f16);

        let mut expected = vec![0.0f32; m * n];
        gemm_blocked(m, k, n, &a, &b_f32, &mut expected, ReduceOrder::Deterministic)
            .expect("gemm_blocked accepts the shape");

        let mut actual = vec![0.0f32; m * n];
        scalar_f16_gemm_f32(&a, &b_f16, &mut actual, m, k, n).expect("the kernel accepts the shape");

        assert_bits_eq(&actual, &expected, &format!("gemm_blocked m={m} k={k} n={n}"));
    }
}

// ---------------------------------------------------------------------------
// Shape coverage
// ---------------------------------------------------------------------------

#[test]
fn the_contract_shape_matrix_is_bitwise_identical() {
    let mut state = 0xabcd_ef01_2345_6789u64;
    for &m in &CONTRACT_DIMS {
        for &k in &CONTRACT_DIMS {
            for &n in &[1usize, 8, 33] {
                let a = random_f32_tensor(&mut state, m * k);
                let b_f16 = random_f16_tensor(&mut state, k * n);
                let b_f32 = decode_whole(&b_f16);
                let expected = naive_gemm(&a, &b_f32, m, k, n);

                let mut actual = vec![0.0f32; m * n];
                scalar_f16_gemm_f32(&a, &b_f16, &mut actual, m, k, n).expect("shape accepted");

                assert_bits_eq(&actual, &expected, &format!("m={m} k={k} n={n}"));
            }
        }
    }
}

#[test]
fn the_contract_shape_matrix_is_bitwise_identical_for_gemv() {
    let mut state = 0x0f0f_0f0f_0f0f_0f0fu64;
    for &k in &CONTRACT_DIMS {
        for &n in &CONTRACT_DIMS {
            let x = random_f32_tensor(&mut state, k);
            let b_f16 = random_f16_tensor(&mut state, k * n);
            let b_f32 = decode_whole(&b_f16);
            let expected = naive_gemv(&x, &b_f32, k, n);

            let mut actual = vec![0.0f32; n];
            scalar_f16_gemv_f32(&x, &b_f16, &mut actual, k, n).expect("shape accepted");

            assert_bits_eq(&actual, &expected, &format!("k={k} n={n}"));
        }
    }
}

#[test]
fn every_simd_tail_width_is_bitwise_identical() {
    let mut state = 0x7777_8888_9999_aaaau64;
    for &n in &TAIL_WIDTHS {
        let (m, k) = (3usize, 17usize);
        let a = random_f32_tensor(&mut state, m * k);
        let b_f16 = random_f16_tensor(&mut state, k * n);
        let b_f32 = decode_whole(&b_f16);

        let mut expected = vec![0.0f32; m * n];
        gemm_blocked(m, k, n, &a, &b_f32, &mut expected, ReduceOrder::Deterministic)
            .expect("gemm_blocked accepts the shape");

        let mut actual = vec![0.0f32; m * n];
        scalar_f16_gemm_f32(&a, &b_f16, &mut actual, m, k, n).expect("shape accepted");

        assert_bits_eq(&actual, &expected, &format!("tail width n={n}"));
    }
}

// ---------------------------------------------------------------------------
// Accumulation order
// ---------------------------------------------------------------------------

/// The accumulation is one F32 chain per output element, `k` ascending — not
/// 256-blocked and not reversed.
///
/// Two fixtures pin the order down. In binary32, `1e20 + 1.0 == 1e20`: the
/// small add is absorbed by the large magnitude, so the *position* of the
/// small values decides whether they survive.
///
/// Fixture A — `[1e20, 1.0 ×255, -1e20, 1.0 ×255]`:
/// * ascending, one accumulator → the 255 small adds are absorbed, the
///   `-1e20` cancels exactly, and the **last** 255 adds survive → **255.0**;
/// * 256-blocked → block 0 = `1e20`, block 1 = `-1e20` → **0.0**;
/// * descending → the `-1e20` cancels first and the small adds are absorbed
///   → **0.0**.
///
/// Fixture B — `[1e20, -1e20, 1.0 ×510]`:
/// * ascending, one accumulator → the big pair cancels, then the 510 small
///   adds survive → **510.0**;
/// * descending → the small adds are absorbed by the big magnitudes → **0.0**.
#[test]
fn the_k_accumulation_is_ascending_and_not_k_blocked() {
    let k = 512usize;
    let n = 1usize;
    let b_f16 = vec![0x3c00u16; k * n]; // 1.0 in binary16
    let b_f32 = decode_whole(&b_f16);

    // --- Fixture A -------------------------------------------------------
    let mut x = vec![0.0f32; k];
    x[0] = 1.0e20;
    for value in x.iter_mut().take(256).skip(1) {
        *value = 1.0;
    }
    x[256] = -1.0e20;
    for value in x.iter_mut().take(512).skip(257) {
        *value = 1.0;
    }

    let mut actual = vec![f32::NAN; n];
    scalar_f16_gemv_f32(&x, &b_f16, &mut actual, k, n).expect("shape accepted");
    assert_eq!(
        actual[0].to_bits(),
        255.0f32.to_bits(),
        "fixture A: the kernel must accumulate in one ascending chain"
    );

    let tiled = tiled_reference_k_blocked(&x, &b_f32, 1, k, n);
    assert_eq!(
        tiled[0].to_bits(),
        0.0f32.to_bits(),
        "fixture A: the 256-blocked order must differ — this is what the kernel does not do"
    );

    let reversed = reversed_reference(&x, &b_f32, k, n);
    assert_eq!(
        reversed[0].to_bits(),
        0.0f32.to_bits(),
        "fixture A: the descending order must differ — this is what the kernel does not do"
    );

    // --- Fixture B -------------------------------------------------------
    let mut x = vec![1.0f32; k];
    x[0] = 1.0e20;
    x[1] = -1.0e20;

    let mut actual = vec![f32::NAN; n];
    scalar_f16_gemv_f32(&x, &b_f16, &mut actual, k, n).expect("shape accepted");
    assert_eq!(
        actual[0].to_bits(),
        510.0f32.to_bits(),
        "fixture B: the kernel must accumulate in one ascending chain"
    );

    let reversed = reversed_reference(&x, &b_f32, k, n);
    assert_eq!(
        reversed[0].to_bits(),
        0.0f32.to_bits(),
        "fixture B: the descending order must differ — this is what the kernel does not do"
    );
}

/// The same reduction with `k` descending — the alternative order the kernel
/// must not use.
fn reversed_reference(x: &[f32], b: &[f32], k: usize, n: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; n];
    for j in 0..n {
        let mut acc = 0.0f32;
        for kk in (0..k).rev() {
            acc += x[kk] * b[kk * n + j];
        }
        y[j] = acc;
    }
    y
}

/// Beyond one 256-wide K-block the F32 *tile* path and the F32 *SIMD* path
/// round differently. The F-3 reference follows the SIMD path — the one the
/// production engine uses on this host and the one the F-1 golden baseline
/// was produced with — so the two must agree bitwise.
#[test]
fn the_kernel_matches_the_production_f32_simd_path_beyond_one_k_block() {
    let mut state = 0x9999_aaaa_bbbb_ccccu64;
    let (m, k, n) = (2usize, 512usize, 40usize);
    let a = random_f32_tensor(&mut state, m * k);
    let b_f16 = random_f16_tensor(&mut state, k * n);
    let b_f32 = decode_whole(&b_f16);

    let mut actual = vec![0.0f32; m * n];
    scalar_f16_gemm_f32(&a, &b_f16, &mut actual, m, k, n).expect("shape accepted");

    if nova_tensor::avx2_available() {
        let mut expected = vec![0.0f32; m * n];
        nova_tensor::avx2::avx2_gemm_f32(&a, &b_f32, &mut expected, m, k, n)
            .expect("avx2 is available on this host");
        assert_bits_eq(&actual, &expected, "AVX2 F32 path at k=512");
    } else if nova_tensor::sse2_available() {
        let mut expected = vec![0.0f32; m * n];
        nova_tensor::sse2::sse2_gemm_f32(&a, &b_f32, &mut expected, m, k, n)
            .expect("sse2 is available on this host");
        assert_bits_eq(&actual, &expected, "SSE2 F32 path at k=512");
    } else {
        // No SIMD on this host: the F32 tile path is the only reference and
        // it rounds differently beyond one K-block — nothing to compare.
        assert!(
            actual.iter().all(|value| value.is_finite()),
            "the kernel must still produce finite values"
        );
    }
}

// ---------------------------------------------------------------------------
// Special values
// ---------------------------------------------------------------------------

/// NaN, infinity, subnormal, signed zero and the extremes are injected
/// explicitly; the kernel must stay bitwise equal to the decoded reference.
#[test]
fn special_values_are_bitwise_identical_to_the_reference() {
    let special: [u16; 16] = [
        0x0000, // +0
        0x8000, // -0
        0x0001, // smallest positive subnormal (2^-24)
        0x8001, // smallest negative subnormal
        0x03ff, // largest positive subnormal
        0x7bff, // largest finite (65504)
        0xfbff, // largest negative finite
        0x7c00, // +infinity
        0xfc00, // -infinity
        0x7c01, // signalling NaN (payload 1)
        0x7e55, // quiet NaN (payload 0x55)
        0xfc55, // negative quiet NaN
        0x0400, // smallest normal (2^-14)
        0x3c00, // 1.0
        0xbc00, // -1.0
        0x4900, // 10.0
    ];
    let k = special.len();
    let n = special.len();
    let mut state = 0x4242_4242_4242_4242u64;
    let a = random_f32_tensor(&mut state, k);
    // The weight is a k × n matrix; every row carries the special patterns.
    let mut b_f16 = Vec::with_capacity(k * n);
    for _ in 0..k {
        b_f16.extend_from_slice(&special);
    }
    let b_f32 = decode_whole(&b_f16);
    let expected = naive_gemm(&a, &b_f32, 1, k, n);

    let mut actual = vec![0.0f32; n];
    scalar_f16_gemv_f32(&a, &b_f16, &mut actual, k, n).expect("shape accepted");

    assert_bits_eq(&actual, &expected, "special values");
}

#[test]
fn nan_and_infinity_are_propagated() {
    // A single NaN weight with a finite activation.
    let a = [1.0f32];
    let b_f16 = [0x7e55u16]; // quiet NaN
    let mut y = [0.0f32];
    scalar_f16_gemv_f32(&a, &b_f16, &mut y, 1, 1).expect("shape accepted");
    assert!(y[0].is_nan(), "a NaN weight must produce a NaN output");

    // A single infinity weight.
    let b_f16 = [0x7c00u16]; // +infinity
    let mut y = [0.0f32];
    scalar_f16_gemv_f32(&a, &b_f16, &mut y, 1, 1).expect("shape accepted");
    assert!(y[0].is_infinite() && y[0] > 0.0, "+inf must stay +inf");

    // +inf and -inf in the same reduction cancel into a NaN, as in IEEE-754.
    let x = [1.0f32, 1.0f32];
    let b_f16 = [0x7c00u16, 0xfc00u16];
    let mut y = [0.0f32];
    scalar_f16_gemv_f32(&x, &b_f16, &mut y, 2, 1).expect("shape accepted");
    assert!(y[0].is_nan(), "+inf + (-inf) must be NaN");
}

#[test]
fn the_smallest_subnormal_survives_the_decode() {
    let a = [1.0f32];
    let b_f16 = [0x0001u16]; // 2^-24
    let mut y = [0.0f32];
    scalar_f16_gemv_f32(&a, &b_f16, &mut y, 1, 1).expect("shape accepted");
    assert_eq!(
        y[0].to_bits(),
        5.960_464_477_539_063e-8f32.to_bits(),
        "the smallest binary16 subnormal must decode exactly"
    );
}

#[test]
fn the_largest_f16_is_exact() {
    let a = [1.0f32];
    let b_f16 = [0x7bffu16]; // 65504
    let mut y = [0.0f32];
    scalar_f16_gemv_f32(&a, &b_f16, &mut y, 1, 1).expect("shape accepted");
    assert_eq!(y[0].to_bits(), 65504.0f32.to_bits(), "65504 must decode exactly");
}

#[test]
fn large_products_do_not_overflow_to_infinity() {
    let a = [65504.0f32, 65504.0f32];
    let b_f16 = [0x7bffu16, 0x7bffu16]; // 65504 × 65504
    let mut y = [0.0f32];
    scalar_f16_gemv_f32(&a, &b_f16, &mut y, 2, 1).expect("shape accepted");
    assert!(
        y[0].is_finite(),
        "65504 × 65504 is finite in binary32 and must not overflow"
    );
    assert_eq!(y[0].to_bits(), 8_581_548_032.0f32.to_bits());
}

#[test]
fn small_products_do_not_flush_to_zero() {
    let a = [0.5f32];
    let b_f16 = [0x0001u16]; // 2^-24
    let mut y = [0.0f32];
    scalar_f16_gemv_f32(&a, &b_f16, &mut y, 1, 1).expect("shape accepted");
    assert_eq!(
        y[0].to_bits(),
        2.980_232_238_769_531_5e-8f32.to_bits(),
        "no flush-to-zero: 2^-24 × 0.5 is exactly representable in binary32"
    );
}

#[test]
fn zero_weights_and_zero_activations_produce_exact_zeroes() {
    let a = [0.0f32; 4];
    let b_f16 = [0x3c00u16; 4]; // 1.0 weights
    let mut y = [1.0f32];
    scalar_f16_gemv_f32(&a, &b_f16, &mut y, 4, 1).expect("shape accepted");
    assert_eq!(y[0].to_bits(), 0.0f32.to_bits(), "0 × 1 must be +0.0");

    let a = [1.0f32; 4];
    let b_f16 = [0x0000u16; 4]; // +0 weights
    let mut y = [1.0f32];
    scalar_f16_gemv_f32(&a, &b_f16, &mut y, 4, 1).expect("shape accepted");
    assert_eq!(y[0].to_bits(), 0.0f32.to_bits(), "1 × +0 must be +0.0");
}

/// Every one of the 65,536 binary16 patterns, through the kernel, against the
/// F2 bulk decode followed by the scalar F32 reduction — the kernel's decode
/// must be the F-2 decode, bit for bit, including NaN payloads and signed
/// zeros.
///
/// The one place where the kernel's result differs from the *raw* decoded
/// value is the negative zero: the accumulator starts at `+0.0`, and
/// `+0.0 + (-0.0) == +0.0` in IEEE-754 round-to-nearest. The F32 reference
/// path performs the very same addition, so the two agree — which is what
/// this test asserts.
#[test]
fn every_binary16_pattern_survives_the_kernel_bitwise() {
    let mut mismatches = 0usize;
    let mut raw_decode_differences = Vec::new();
    for pattern in 0u32..=0xffff {
        let bits = pattern as u16;
        let a = [1.0f32];
        let b_f16 = [bits];
        let mut y = [0.0f32];
        scalar_f16_gemv_f32(&a, &b_f16, &mut y, 1, 1).expect("shape accepted");

        let mut decoded = [0.0f32];
        f16_to_f32_into(&b_f16, &mut decoded);

        // The F32 reference: decode first, then the scalar F32 reduction.
        let expected = naive_gemv(&a, &decoded, 1, 1);
        if y[0].to_bits() != expected[0].to_bits() {
            mismatches += 1;
        }
        if y[0].to_bits() != decoded[0].to_bits() {
            raw_decode_differences.push(bits);
        }
    }
    assert_eq!(mismatches, 0, "the kernel must equal the decode-then-F32 reference");
    assert_eq!(
        raw_decode_differences,
        vec![0x8000u16],
        "only the negative zero may differ from the raw decode (+0.0 + -0.0 == +0.0)"
    );
}

// ---------------------------------------------------------------------------
// The reported error metrics
// ---------------------------------------------------------------------------

#[test]
fn the_reported_error_metrics_are_all_zero() {
    let mut state = 0x0bad_c0de_0bad_c0deu64;
    let (m, k, n) = (4usize, 129usize, 70usize);
    let a = random_f32_tensor(&mut state, m * k);
    let b_f16 = random_f16_tensor(&mut state, k * n);
    let b_f32 = decode_whole(&b_f16);
    let expected = naive_gemm(&a, &b_f32, m, k, n);

    let mut actual = vec![0.0f32; m * n];
    scalar_f16_gemm_f32(&a, &b_f16, &mut actual, m, k, n).expect("shape accepted");

    let report = metrics(&actual, &expected);
    assert_eq!(report.bitwise_mismatches, 0, "bitwise equality");
    assert_eq!(report.max_abs_diff, 0.0, "max absolute difference");
    assert_eq!(report.max_rel_diff, 0.0, "max relative difference");
    assert_eq!(report.rms_error, 0.0, "RMS error");
}

// ---------------------------------------------------------------------------
// Output conventions
// ---------------------------------------------------------------------------

#[test]
fn the_output_buffer_is_written_not_accumulated() {
    let mut state = 0x1234_5678_9abc_def0u64;
    let (m, k, n) = (2usize, 8usize, 4usize);
    let a = random_f32_tensor(&mut state, m * k);
    let b_f16 = random_f16_tensor(&mut state, k * n);
    let b_f32 = decode_whole(&b_f16);
    let expected = naive_gemm(&a, &b_f32, m, k, n);

    // A pre-filled output must be overwritten, exactly as the AVX2/SSE2
    // kernels overwrite theirs.
    let mut actual = vec![1.0e30f32; m * n];
    scalar_f16_gemm_f32(&a, &b_f16, &mut actual, m, k, n).expect("shape accepted");
    assert_bits_eq(&actual, &expected, "pre-filled output");
}

/// Writing the result and accumulating it into a zeroed buffer are the same
/// operation, bit for bit — including for signed zero and NaN payloads.
#[test]
fn writing_and_accumulating_into_zero_are_bitwise_identical() {
    let mut state = 0xfeed_face_dead_beefu64;
    let special: [u16; 8] = [
        0x0000, 0x8000, 0x0001, 0x7c00, 0xfc00, 0x7e55, 0x3c00, 0xbc00,
    ];
    let k = special.len();
    let n = 3usize;
    let a = random_f32_tensor(&mut state, k);
    let mut b_f16 = special.to_vec();
    b_f16.extend(random_f16_tensor(&mut state, (k * n) - k));

    let b_f32 = decode_whole(&b_f16);
    let expected = naive_gemm(&a, &b_f32, 1, k, n);

    let mut written = vec![0.0f32; n];
    scalar_f16_gemv_f32(&a, &b_f16, &mut written, k, n).expect("shape accepted");

    let mut accumulated = vec![0.0f32; n];
    for (slot, value) in accumulated.iter_mut().zip(expected.iter()) {
        *slot = 0.0f32 + *value;
    }

    assert_bits_eq(&written, &accumulated, "write vs accumulate into zero");
}

#[test]
fn gemm_with_one_row_agrees_with_gemv() {
    let mut state = 0xabcd_0000_1111_2222u64;
    let (k, n) = (37usize, 19usize);
    let a = random_f32_tensor(&mut state, k);
    let b_f16 = random_f16_tensor(&mut state, k * n);

    let mut from_gemv = vec![0.0f32; n];
    scalar_f16_gemv_f32(&a, &b_f16, &mut from_gemv, k, n).expect("shape accepted");

    let mut from_gemm = vec![0.0f32; n];
    scalar_f16_gemm_f32(&a, &b_f16, &mut from_gemm, 1, k, n).expect("shape accepted");

    assert_bits_eq(&from_gemm, &from_gemv, "GEMM(m=1) vs GEMV");
}

#[test]
fn the_kernel_is_deterministic_across_repeated_calls() {
    let mut state = 0x5a5a_5a5a_5a5a_5a5au64;
    let (m, k, n) = (3usize, 64usize, 33usize);
    let a = random_f32_tensor(&mut state, m * k);
    let b_f16 = random_f16_tensor(&mut state, k * n);

    let mut first = vec![0.0f32; m * n];
    let mut second = vec![0.0f32; m * n];
    scalar_f16_gemm_f32(&a, &b_f16, &mut first, m, k, n).expect("shape accepted");
    scalar_f16_gemm_f32(&a, &b_f16, &mut second, m, k, n).expect("shape accepted");

    assert_bits_eq(&first, &second, "repeated calls");
}

// ---------------------------------------------------------------------------
// Memory, ownership and safety
// ---------------------------------------------------------------------------

#[test]
fn the_inputs_are_never_mutated() {
    let mut state = 0x1357_9bdf_2468_ace0u64;
    let (m, k, n) = (2usize, 16usize, 8usize);
    let a = random_f32_tensor(&mut state, m * k);
    let b_f16 = random_f16_tensor(&mut state, k * n);
    let a_before: Vec<u32> = a.iter().map(|value| value.to_bits()).collect();
    let b_before = b_f16.clone();

    let mut c = vec![0.0f32; m * n];
    scalar_f16_gemm_f32(&a, &b_f16, &mut c, m, k, n).expect("shape accepted");

    let a_after: Vec<u32> = a.iter().map(|value| value.to_bits()).collect();
    assert_eq!(a_before, a_after, "the activation buffer must not be touched");
    assert_eq!(b_before, b_f16, "the F16 weight buffer must not be touched");
}

/// An RR-1 resident F16 weight can be consumed by the F-3 kernel without any
/// ownership or lifetime change: the kernel only borrows the payload.
#[test]
fn a_resident_f16_weight_is_consumed_without_ownership_change() {
    let mut state = 0x2468_ace0_1357_9bdfu64;
    let (k, n) = (8usize, 4usize);
    let payload = random_f16_tensor(&mut state, k * n);
    let resident = ResidentTensor::new_f16(
        "layers.0.q.weight",
        WeightRole::GemmOperand,
        WeightOwner::Container,
        ResidentLayout::PreTransposed,
        vec![k, n],
        payload.clone(),
    )
    .expect("the resident tensor is well formed");

    let bytes_before = resident.resident_bytes();
    let x = random_f32_tensor(&mut state, k);
    let mut y = vec![0.0f32; n];
    scalar_f16_gemv_f32(
        &x,
        resident.as_f16().expect("the weight is F16-resident"),
        &mut y,
        k,
        n,
    )
    .expect("shape accepted");

    assert_eq!(resident.resident_bytes(), bytes_before, "resident bytes changed");
    assert_eq!(resident.as_f16().expect("still F16"), &payload[..]);
    assert_eq!(resident.name(), "layers.0.q.weight");
    assert_eq!(resident.role(), WeightRole::GemmOperand);
}

/// The module allocates nothing: no `Vec`, no `vec!`, no `to_vec`, no
/// `collect`. A full F32 copy of the weight tensor is therefore structurally
/// impossible — there is nowhere to put it. The scan reads the **code only**;
/// the prose may talk about vectors.
#[test]
fn the_module_allocates_nothing_and_holds_no_f32_weight_buffer() {
    let source = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/f16_scalar.rs"),
    )
    .expect("the module source is readable");
    let code = strip_comments(&source);

    for forbidden in [
        "vec![",
        "Vec<",
        "to_vec",
        ".collect(",
        "Box::",
        "String::",
        "Vec::",
    ] {
        assert!(
            !code.contains(forbidden),
            "the F-3 module must not allocate — found `{forbidden}`"
        );
    }
    assert!(
        !code.contains("f16_to_f32_into"),
        "the F-3 module must decode element-wise, never in bulk into an F32 buffer"
    );
}

/// Drop line comments and doc comments — prose must never trip a code scan.
fn strip_comments(source: &str) -> String {
    let mut body = String::with_capacity(source.len());
    for line in source.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("//") {
            continue;
        }
        if let Some(index) = line.find("//") {
            body.push_str(&line[..index]);
        } else {
            body.push_str(line);
        }
        body.push('\n');
    }
    body
}

/// The module is safe Rust: no `unsafe` block, no `unsafe fn`.
#[test]
fn the_module_declares_no_unsafe() {
    let source = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/f16_scalar.rs"),
    )
    .expect("the module source is readable");

    assert!(!source.contains("unsafe {"), "the F-3 module must contain no unsafe block");
    assert!(!source.contains("unsafe fn"), "the F-3 module must contain no unsafe fn");
    assert!(
        source.contains("#![forbid(unsafe_code)]"),
        "the F-3 module must forbid unsafe code"
    );
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[test]
fn short_buffers_are_rejected() {
    // GEMM: m=2, k=2, n=2 → `a` needs 4, `b` needs 4, `c` needs 4 elements.
    let a = [1.0f32; 4];
    let b_f16 = [0x3c00u16; 4];
    let mut c = [0.0f32; 4];

    assert_eq!(
        scalar_f16_gemm_f32(&a[..3], &b_f16, &mut c, 2, 2, 2),
        Err(ScalarF16Error::BufferTooSmall)
    );
    assert_eq!(
        scalar_f16_gemm_f32(&a, &b_f16[..3], &mut c, 2, 2, 2),
        Err(ScalarF16Error::BufferTooSmall)
    );
    assert_eq!(
        scalar_f16_gemm_f32(&a, &b_f16, &mut c[..3], 2, 2, 2),
        Err(ScalarF16Error::BufferTooSmall)
    );

    // GEMV: k=4, n=1 → `x` needs 4, `b` needs 4, `y` needs 1 element.
    let x = [1.0f32; 4];
    let mut y = [0.0f32; 4];
    assert_eq!(
        scalar_f16_gemv_f32(&x[..3], &b_f16, &mut y, 4, 1),
        Err(ScalarF16Error::BufferTooSmall)
    );
    assert_eq!(
        scalar_f16_gemv_f32(&x, &b_f16[..3], &mut y, 4, 1),
        Err(ScalarF16Error::BufferTooSmall)
    );
    assert_eq!(
        scalar_f16_gemv_f32(&x, &b_f16, &mut y[..0], 4, 1),
        Err(ScalarF16Error::BufferTooSmall)
    );
}

#[test]
fn a_rejected_call_leaves_the_output_untouched() {
    let a = [1.0f32; 4];
    let b_f16 = [0x3c00u16; 4];
    let mut c = [7.0f32; 4];
    assert_eq!(
        scalar_f16_gemm_f32(&a[..3], &b_f16, &mut c, 2, 2, 2),
        Err(ScalarF16Error::BufferTooSmall)
    );
    assert_eq!(c, [7.0f32; 4], "a refused call must not write into the output");
}

#[test]
fn oversized_dimensions_are_rejected_without_panicking() {
    let a: [f32; 1] = [1.0];
    let b_f16: [u16; 1] = [0x3c00];
    let mut c: [f32; 1] = [0.0];

    // m * k overflows usize.
    assert_eq!(
        scalar_f16_gemm_f32(&a, &b_f16, &mut c, usize::MAX, usize::MAX, 1),
        Err(ScalarF16Error::DimensionOverflow)
    );
    // k * n overflows usize.
    assert_eq!(
        scalar_f16_gemm_f32(&a, &b_f16, &mut c, 1, usize::MAX, usize::MAX),
        Err(ScalarF16Error::DimensionOverflow)
    );
    // m * n overflows usize.
    assert_eq!(
        scalar_f16_gemm_f32(&a, &b_f16, &mut c, usize::MAX, 1, usize::MAX),
        Err(ScalarF16Error::DimensionOverflow)
    );
    // the GEMV path overflows on k * n as well.
    assert_eq!(
        scalar_f16_gemv_f32(&a, &b_f16, &mut c, usize::MAX, usize::MAX),
        Err(ScalarF16Error::DimensionOverflow)
    );
}

#[test]
fn empty_output_dimensions_are_a_noop() {
    // m = 0 → no output row; the weight buffer is still validated.
    let b_f16 = [0x3c00u16; 16];
    let mut c = [7.0f32; 4];
    assert!(scalar_f16_gemm_f32(&[], &b_f16, &mut c, 0, 4, 4).is_ok());
    assert_eq!(c, [7.0f32; 4], "no output row means no write");

    // n = 0 → no output element.
    let a = [1.0f32; 8];
    let mut c = [7.0f32; 4];
    assert!(scalar_f16_gemm_f32(&a, &[], &mut c, 2, 4, 0).is_ok());
    assert_eq!(c, [7.0f32; 4], "no output element means no write");

    // GEMV with n = 0.
    let x = [1.0f32; 4];
    let mut y = [7.0f32; 4];
    assert!(scalar_f16_gemv_f32(&x, &[], &mut y, 4, 0).is_ok());
    assert_eq!(y, [7.0f32; 4], "no output element means no write");
}

#[test]
fn a_zero_k_writes_zeroes() {
    let a: [f32; 0] = [];
    let b_f16: [u16; 0] = [];
    let mut y = [1.0f32; 3];
    assert!(scalar_f16_gemv_f32(&a, &b_f16, &mut y, 0, 3).is_ok());
    for value in y {
        assert_eq!(value.to_bits(), 0.0f32.to_bits(), "an empty reduction is +0.0");
    }
}
