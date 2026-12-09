//! B-5 — exhaustive BF16 scalar kernel conformance.
//!
//! Every one of the 65,536 brain floating-point bit patterns (`0x0000..=0xFFFF`)
//! is converted and checked at bit level against an independent integer
//! reference derived from the IEEE-754-2019 BF16 layout.
//!
//! GEMV/GEMM results are compared bit-for-bit against a decode-then-F32-GEMM
//! reference built with `gemm_blocked`.

use nova_tensor::blocking::{gemm_blocked, ReduceOrder};
use nova_tensor::bf16_scalar::{
    bf16_to_f32_into, decode_bf16, scalar_bf16_gemv_f32, scalar_bf16_gemm_f32,
};

const PATTERN_COUNT: usize = 1 << 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bf16Class {
    PositiveZero, NegativeZero, Normal, Subnormal,
    PositiveInfinity, NegativeInfinity, QuietNaN, SignalingNaN,
}

fn classify(bits: u16) -> Bf16Class {
    let sign = bits >> 15;
    let exp = (bits >> 7) & 0xff;
    let mant = bits & 0x7f;
    if exp == 0 {
        if mant == 0 { if sign == 0 { Bf16Class::PositiveZero } else { Bf16Class::NegativeZero } }
        else { Bf16Class::Subnormal }
    } else if exp == 0xff {
        if mant == 0 { if sign == 0 { Bf16Class::PositiveInfinity } else { Bf16Class::NegativeInfinity } }
        else { if mant & 0x40 != 0 { Bf16Class::QuietNaN } else { Bf16Class::SignalingNaN } }
    } else { Bf16Class::Normal }
}

fn reference_bits(bits: u16) -> u32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 7) & 0xff) as u32;
    let mant = (bits & 0x7f) as u32;
    let sign_bits = sign << 31;
    match exp {
        0 => if mant == 0 { sign_bits } else { sign_bits | (mant << 16) },
        0xff => if mant == 0 { sign_bits | 0x7f80_0000 } else { sign_bits | 0x7fc0_0000 | (mant << 16) },
        _ => sign_bits | (exp << 23) | (mant << 16),
    }
}

fn nan_semantics_hold(bits: u16, out: u32) -> bool {
    let sign = ((bits >> 15) & 1) as u32;
    let mant = (bits & 0x7f) as u32;
    (out & 0x7f80_0000) == 0x7f80_0000 && (out & 0x007f_ffff) != 0 && (out >> 31) == sign
        && ((out >> 16) & 0x7f) == mant && (out & 0x0000_ffff) == 0
}

fn is_finite_bits(bits: u32) -> bool {
    bits & 0x7f80_0000 != 0x7f80_0000
}

fn reference_value_f64(bits: u16) -> f64 {
    let sign = if bits >> 15 == 1 { -1.0f64 } else { 1.0f64 };
    let exp = (bits >> 7) & 0xff;
    let mant = (bits & 0x7f) as u64;
    match exp {
        0 => if mant == 0 { 0.0f64 * sign } else { (mant as f64) * 2f64.powi(-133) * sign },
        0xff => f64::NAN,
        _ => ((128 + mant) as f64) * 2f64.powi(exp as i32 - 134) * sign,
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn f32_activations(count: usize) -> Vec<f32> {
    (0..count).map(|i| (i as f32) * 0.13 - 7.0).collect()
}

fn shapes() -> &'static [(usize, usize, usize)] {
    &[
        (1, 1, 1), (1, 3, 5), (2, 4, 3), (1, 254, 254), (1, 256, 256), (1, 258, 258),
        (3, 300, 257), (2, 1024, 64), (1, 2, 7), (1, 2, 8), (5, 7, 6),
    ]
}

#[test]
fn every_pattern_is_classified_and_converted() {
    let mut counts = [0usize; 8];
    for bits in 0u16..=0xffff {
        let class = classify(bits);
        let out = decode_bf16(bits).to_bits();
        let idx = match class {
            Bf16Class::PositiveZero => 0,
            Bf16Class::NegativeZero => 1,
            Bf16Class::Normal => 2,
            Bf16Class::Subnormal => 3,
            Bf16Class::PositiveInfinity => 4,
            Bf16Class::NegativeInfinity => 5,
            Bf16Class::QuietNaN => 6,
            Bf16Class::SignalingNaN => 7,
        };
        counts[idx] += 1;
        let sign = ((bits >> 15) & 1) as u32;
        let exp = ((bits >> 7) & 0xff) as u32;
        let mant = (bits & 0x7f) as u32;
        match class {
            Bf16Class::PositiveZero => assert_eq!(out, 0x0000_0000),
            Bf16Class::NegativeZero => assert_eq!(out, 0x8000_0000),
            Bf16Class::Normal => { assert_eq!(out >> 31, sign); assert_eq!((out >> 23) & 0xff, exp); assert_eq!(out & 0x007f_ffff, mant << 16); }
            Bf16Class::Subnormal => { assert_eq!(out >> 31, sign); assert_ne!(out & 0x7fff_ffff, 0); assert_eq!((out >> 23) & 0xff, 0); assert_eq!(out & 0x007f_ffff, mant << 16); }
            Bf16Class::PositiveInfinity | Bf16Class::NegativeInfinity => { assert_eq!(out & 0x7fff_ffff, 0x7f80_0000); assert_eq!(out >> 31, sign); }
            Bf16Class::QuietNaN | Bf16Class::SignalingNaN => assert!(nan_semantics_hold(bits, out)),
        }
    }
    assert_eq!(counts, [1, 1, 65024, 254, 1, 1, 128, 126]);
    assert_eq!(counts.iter().sum::<usize>(), PATTERN_COUNT);
}

#[test]
fn finite_and_infinite_patterns_match_independent_reference_bit_for_bit() {
    let mut checked = 0usize;
    for bits in 0u16..=0xffff {
        if matches!(classify(bits), Bf16Class::QuietNaN | Bf16Class::SignalingNaN) { continue; }
        assert_eq!(decode_bf16(bits).to_bits(), reference_bits(bits), "mismatch for {bits:#06x}");
        checked += 1;
    }
    assert_eq!(checked, 65282);
}

#[test]
fn finite_values_are_exact_in_binary64() {
    let mut checked = 0usize;
    for bits in 0u16..=0xffff {
        let class = classify(bits);
        if matches!(class, Bf16Class::PositiveInfinity | Bf16Class::NegativeInfinity | Bf16Class::QuietNaN | Bf16Class::SignalingNaN) { continue; }
        let value = decode_bf16(bits);
        assert!(is_finite_bits(value.to_bits()), "finite {bits:#06x} not finite");
        assert_eq!((value as f64).to_bits(), reference_value_f64(bits).to_bits(), "exactness for {bits:#06x}");
        checked += 1;
    }
    assert_eq!(checked, 65280);
}

#[test]
fn subnormals_are_preserved_without_flush_to_zero() {
    let mut checked = 0usize;
    for bits in 0u16..=0xffff {
        if classify(bits) != Bf16Class::Subnormal { continue; }
        let out = decode_bf16(bits).to_bits();
        assert_ne!(out & 0x7fff_ffff, 0, "subnormal {bits:#06x} flushed");
        assert!(is_finite_bits(out));
        assert_eq!(out, reference_bits(bits), "subnormal {bits:#06x}");
        checked += 1;
    }
    assert_eq!(checked, 254);
}

#[test]
fn infinities_are_preserved() {
    assert_eq!(decode_bf16(0x7f80).to_bits(), 0x7f80_0000);
    assert_eq!(decode_bf16(0xff80).to_bits(), 0xff80_0000);
    assert!(!is_finite_bits(decode_bf16(0x7f80).to_bits()));
}

#[test]
fn nan_classification_and_payload_behaviour_are_documented() {
    let mut quiet_inputs=0usize; let mut signaling_inputs=0usize; let mut payload_preserved=0usize;
    for bits in 0u16..=0xffff {
        let class = classify(bits);
        if !matches!(class, Bf16Class::QuietNaN | Bf16Class::SignalingNaN) { continue; }
        let out = decode_bf16(bits).to_bits();
        assert!(nan_semantics_hold(bits, out));
        let mant = bits & 0x7f;
        if mant & 0x40 != 0 { quiet_inputs += 1; } else { signaling_inputs += 1; }
        assert_eq!((out >> 16) & 0x7f, mant as u32);
        payload_preserved += 1;
    }
    assert_eq!(quiet_inputs, 128); assert_eq!(signaling_inputs, 126); assert_eq!(payload_preserved, 254);
}

#[test]
fn no_finite_pattern_produces_a_non_finite_result() {
    for bits in 0u16..=0xffff {
        let class = classify(bits);
        if matches!(class, Bf16Class::PositiveInfinity | Bf16Class::NegativeInfinity | Bf16Class::QuietNaN | Bf16Class::SignalingNaN) { continue; }
        assert!(is_finite_bits(decode_bf16(bits).to_bits()), "finite {bits:#06x} not finite");
    }
}

#[test]
fn bulk_conversion_matches_element_wise_for_all_patterns() {
    let src: Vec<u16> = (0u16..=0xffff).collect();
    let mut dst = vec![0.0f32; src.len()];
    bf16_to_f32_into(&src, &mut dst).unwrap();
    for (bits, value) in src.iter().zip(dst.iter()) {
        let element = decode_bf16(*bits).to_bits();
        assert_eq!(value.to_bits(), element, "mismatch for {bits:#06x}");
        if !matches!(classify(*bits), Bf16Class::QuietNaN | Bf16Class::SignalingNaN) {
            assert_eq!(value.to_bits(), reference_bits(*bits));
        } else { assert!(nan_semantics_hold(*bits, value.to_bits())); }
    }
}

#[test]
fn bulk_conversion_handles_boundary_lengths() {
    for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 4096] {
        let src: Vec<u16> = (0..len).map(|i| (i as u16).wrapping_mul(2_657).wrapping_add(7)).collect();
        let mut dst = vec![0.0f32; len];
        bf16_to_f32_into(&src, &mut dst).unwrap();
        for (bits, value) in src.iter().zip(dst.iter()) {
            assert_eq!(value.to_bits(), decode_bf16(*bits).to_bits(), "length {len} mismatch {bits:#06x}");
        }
    }
}

#[test]
fn bulk_conversion_rejects_mismatched_lengths() {
    let src = [0x3f80u16, 0x4000];
    let mut dst = vec![0.0f32; 1];
    assert!(bf16_to_f32_into(&src, &mut dst).is_err());
}

fn finite_bf16_weights(k: usize, n: usize) -> Vec<u16> {
    // Produce only finite BF16 patterns: exponent 1..=254 (never all-1s which
    // would be NaN/Inf). Mask keeps bit 15 (sign) and bits 14..7 (exponent,
    // clamped to 1..=254) and all mantissa bits.
    (0..(k * n))
        .map(|i| {
            let bits = (i as u16).wrapping_add(0x3000);
            let exp = ((bits >> 7) & 0xff) as u16;
            let exp = if exp == 0 { 1 } else { exp.min(254) };
            (bits & 0x807f) | (exp << 7)
        })
        .collect()
}

#[test]
fn gemv_matches_decode_then_f32_reference() {
    for &(m, k, n) in shapes() {
        if m != 1 { continue; }
        let a = f32_activations(k);
        let weights: Vec<u16> = finite_bf16_weights(k, n);
        let mut decoded_b = vec![0.0f32; k * n];
        bf16_to_f32_into(&weights, &mut decoded_b).unwrap();
        let mut reference = vec![0.0f32; n];
        gemm_blocked(1, k, n, &a, &decoded_b, &mut reference, ReduceOrder::Deterministic).unwrap();
        let mut scalar_reference = vec![0.0f32; n];
        scalar_bf16_gemv_f32(&a, &weights, &mut scalar_reference, k, n).unwrap();
        assert_eq!(
            bits(&scalar_reference),
            bits(&reference),
            "shape m={m} k={k} n={n}: BF16 GEMV diverges from decode-then-F32 GEMV bitwise"
        );
    }
}

#[test]
fn gemm_matches_decode_then_f32_reference() {
    for &(m, k, n) in shapes() {
        let a = f32_activations(m * k);
        let weights: Vec<u16> = finite_bf16_weights(k, n);
        let mut decoded_b = vec![0.0f32; k * n];
        bf16_to_f32_into(&weights, &mut decoded_b).unwrap();
        let mut reference = vec![0.0f32; m * n];
        gemm_blocked(m, k, n, &a, &decoded_b, &mut reference, ReduceOrder::Deterministic).unwrap();
        let mut scalar_reference = vec![0.0f32; m * n];
        scalar_bf16_gemm_f32(&a, &weights, &mut scalar_reference, m, k, n).unwrap();
        assert_eq!(
            bits(&scalar_reference),
            bits(&reference),
            "shape m={m} k={k} n={n}: BF16 GEMM diverges from decode-then-F32 GEMM bitwise"
        );
    }
}

#[test]
fn exotic_patterns_match_on_gemv() {
    let k = 300; let n = 130;
    let a = f32_activations(k);
    let weights: Vec<u16> = (0..(k * n)).map(|i| (i as u16).wrapping_add(0x3000)).collect();
    let mut decoded_b = vec![0.0f32; k * n];
    bf16_to_f32_into(&weights, &mut decoded_b).unwrap();
    let mut scalar_reference = vec![0.0f32; n];
    scalar_bf16_gemv_f32(&a, &weights, &mut scalar_reference, k, n).unwrap();
    let mut reference = vec![0.0f32; n];
    gemm_blocked(1, k, n, &a, &decoded_b, &mut reference, ReduceOrder::Deterministic).unwrap();
    assert_eq!(bits(&scalar_reference), bits(&reference));
}

#[test]
fn exotic_patterns_match_on_gemm() {
    let m = 3; let k = 300; let n = 130;
    let a = f32_activations(m * k);
    let weights: Vec<u16> = (0..(k * n)).map(|i| (i as u16).wrapping_add(0x3000)).collect();
    let mut decoded_b = vec![0.0f32; k * n];
    bf16_to_f32_into(&weights, &mut decoded_b).unwrap();
    let mut scalar_reference = vec![0.0f32; m * n];
    scalar_bf16_gemm_f32(&a, &weights, &mut scalar_reference, m, k, n).unwrap();
    let mut reference = vec![0.0f32; m * n];
    gemm_blocked(m, k, n, &a, &decoded_b, &mut reference, ReduceOrder::Deterministic).unwrap();
    assert_eq!(bits(&scalar_reference), bits(&reference));
}

#[test]
fn buffer_too_small_is_rejected() {
    let weights: Vec<u16> = (0..64).map(|i| (i as u16).wrapping_add(0x3000)).collect();
    let a: Vec<f32> = (0..8).map(|i| (i as f32) * 0.13 - 7.0).collect();
    let mut short = vec![0.0f32; 4];
    let mut full = vec![0.0f32; 8];
    assert!(scalar_bf16_gemv_f32(&a[..4], &weights, &mut full, 8, 8).is_err());
    assert!(scalar_bf16_gemv_f32(&a, &weights[..32], &mut full, 8, 8).is_err());
    assert!(scalar_bf16_gemv_f32(&a, &weights, &mut short, 8, 8).is_err());
}

#[test]
fn dimension_overflow_is_rejected() {
    let empty: Vec<u16> = Vec::new();
    let mut full = vec![0.0f32; 8];
    let huge = usize::MAX / 4;
    assert!(scalar_bf16_gemv_f32(&[], &empty, &mut full, huge, huge).is_err());
}
