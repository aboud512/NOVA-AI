//! F-2 — exhaustive IEEE-754 binary16 → binary32 conversion conformance.
//!
//! Every one of the 65,536 binary16 bit patterns (`0x0000..=0xFFFF`) is
//! converted and checked at bit level against an **independent** integer
//! reference derived from IEEE 754-2008 §6.2 (binary16 → binary32 is always
//! exact; no rounding is allowed).
//!
//! Rules honoured by this suite:
//!
//! * NaN is **never** compared with floating-point equality. Every NaN check
//!   is performed on the raw `u32` bit pattern (`to_bits()`), and NaN
//!   classification is done by inspecting the exponent/mantissa fields.
//! * Finite patterns must match the reference bit-for-bit.
//! * NaN patterns are checked semantically (class, sign, payload preservation,
//!   quiet-bit behaviour) and additionally locked to the current engine
//!   behaviour, so a future change cannot pass silently.
//! * The bulk path `f16_to_f32_into` is proven bit-identical to the
//!   element-wise `F16::to_f32` for the whole 16-bit space.

use nova_tensor::dtype::F16;
use nova_tensor::f16_convert::f16_to_f32_into;

const PATTERN_COUNT: usize = 1 << 16;

/// IEEE-754 binary16 classification of a raw bit pattern.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum F16Class {
    PositiveZero,
    NegativeZero,
    Normal,
    Subnormal,
    PositiveInfinity,
    NegativeInfinity,
    QuietNaN,
    SignalingNaN,
}

fn classify(bits: u16) -> F16Class {
    let sign = bits >> 15;
    let exp = (bits >> 10) & 0x1f;
    let mant = bits & 0x03ff;
    if exp == 0 {
        return if mant == 0 {
            if sign == 0 {
                F16Class::PositiveZero
            } else {
                F16Class::NegativeZero
            }
        } else {
            F16Class::Subnormal
        };
    }
    if exp == 0x1f {
        if mant == 0 {
            return if sign == 0 {
                F16Class::PositiveInfinity
            } else {
                F16Class::NegativeInfinity
            };
        }
        return if mant & 0x0200 != 0 {
            F16Class::QuietNaN
        } else {
            F16Class::SignalingNaN
        };
    }
    F16Class::Normal
}

fn convert(bits: u16) -> f32 {
    F16(bits.to_le_bytes()).to_f32()
}

/// Independent reference for the binary16 → binary32 bit mapping.
///
/// Derived from the field layout, not from the engine implementation:
///
/// * zero      → ±0
/// * subnormal → value = mant · 2⁻²⁴, normalised into binary32
/// * normal    → exponent rebias 15 → 127 (`exp + 112`), mantissa widened
///   10 → 23 bits (`mant << 13`)
/// * infinity  → exponent field all ones, mantissa zero
///
/// NaN is handled separately (`nan_semantics_hold`): the engine is allowed to
/// quiet a signaling NaN, so no single bit pattern is "the" IEEE answer.
fn reference_bits(bits: u16) -> u32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    let sign_bits = sign << 31;
    match exp {
        0 => {
            if mant == 0 {
                sign_bits
            } else {
                // value = mant · 2⁻²⁴; k = index of the highest set bit.
                let k = 31 - mant.leading_zeros(); // 0..=9
                let exp32 = 103 + k; // 127 + (k - 24)
                let mant32 = (mant << (23 - k)) & 0x007f_ffff;
                sign_bits | (exp32 << 23) | mant32
            }
        }
        0x1f => {
            if mant == 0 {
                sign_bits | 0x7f80_0000
            } else {
                sign_bits | 0x7fc0_0000 | (mant << 13)
            }
        }
        _ => sign_bits | ((exp + 112) << 23) | (mant << 13),
    }
}

/// Exact mathematical value of a finite binary16 pattern, in binary64
/// (binary64 represents every binary16 value exactly).
fn reference_value_f64(bits: u16) -> f64 {
    let sign = if bits >> 15 == 1 { -1.0f64 } else { 1.0f64 };
    let exp = (bits >> 10) & 0x1f;
    let mant = (bits & 0x03ff) as u64;
    match exp {
        0 => {
            if mant == 0 {
                0.0f64 * sign // preserves -0.0
            } else {
                (mant as f64) * 2f64.powi(-24) * sign
            }
        }
        0x1f => f64::NAN,
        _ => ((1024 + mant) as f64) * 2f64.powi(exp as i32 - 25) * sign,
    }
}

/// True when the produced binary32 is a well-formed NaN derived from `bits`:
/// exponent all ones, mantissa non-zero, sign preserved, the quiet bit set,
/// the nine low payload bits preserved, and the thirteen padding bits zero.
fn nan_semantics_hold(bits: u16, out: u32) -> bool {
    let sign = ((bits >> 15) & 1) as u32;
    let mant = (bits & 0x03ff) as u32;
    (out & 0x7f80_0000) == 0x7f80_0000 // exponent all ones
        && (out & 0x007f_ffff) != 0 // mantissa non-zero => still NaN, not infinity
        && (out >> 31) == sign // sign preserved
        && (out & 0x0040_0000) != 0 // quiet bit set
        && ((out >> 13) & 0x01ff) == (mant & 0x01ff) // low payload bits preserved
        && (out & 0x0000_1fff) == 0 // padding bits zero
}

/// Bit pattern the engine currently produces for a NaN input: sign preserved,
/// quiet bit forced, ten payload bits carried into binary32 bits 22..13.
fn current_nan_bits(bits: u16) -> u32 {
    let sign = ((bits >> 15) & 1) as u32;
    let mant = (bits & 0x03ff) as u32;
    (sign << 31) | 0x7fc0_0000 | (mant << 13)
}

fn is_finite_bits(bits: u32) -> bool {
    bits & 0x7f80_0000 != 0x7f80_0000
}

#[test]
fn every_pattern_is_classified_and_converted() {
    let mut counts = [0usize; 8];
    for bits in 0u16..=0xffff {
        let class = classify(bits);
        let out = convert(bits).to_bits();
        let idx = match class {
            F16Class::PositiveZero => 0,
            F16Class::NegativeZero => 1,
            F16Class::Normal => 2,
            F16Class::Subnormal => 3,
            F16Class::PositiveInfinity => 4,
            F16Class::NegativeInfinity => 5,
            F16Class::QuietNaN => 6,
            F16Class::SignalingNaN => 7,
        };
        counts[idx] += 1;

        let sign = ((bits >> 15) & 1) as u32;
        let exp = ((bits >> 10) & 0x1f) as u32;
        let mant = (bits & 0x03ff) as u32;
        match class {
            F16Class::PositiveZero => assert_eq!(out, 0x0000_0000, "+0 for {bits:#06x}"),
            F16Class::NegativeZero => assert_eq!(out, 0x8000_0000, "-0 for {bits:#06x}"),
            F16Class::Normal => {
                assert_eq!(out >> 31, sign, "sign for {bits:#06x}");
                assert_eq!(
                    (out >> 23) & 0xff,
                    exp + 112,
                    "exponent mapping for {bits:#06x}"
                );
                assert_eq!(
                    out & 0x007f_ffff,
                    mant << 13,
                    "mantissa mapping for {bits:#06x}"
                );
            }
            F16Class::Subnormal => {
                let k = 31 - mant.leading_zeros();
                assert_eq!(out >> 31, sign, "sign for {bits:#06x}");
                assert_ne!(
                    (out >> 23) & 0xff,
                    0,
                    "subnormal {bits:#06x} must not be flushed to zero"
                );
                assert_eq!(
                    (out >> 23) & 0xff,
                    103 + k,
                    "normalised exponent for {bits:#06x}"
                );
                assert_eq!(
                    out & 0x007f_ffff,
                    (mant << (23 - k)) & 0x007f_ffff,
                    "normalised mantissa for {bits:#06x}"
                );
            }
            F16Class::PositiveInfinity | F16Class::NegativeInfinity => {
                assert_eq!(out & 0x7fff_ffff, 0x7f80_0000, "infinity for {bits:#06x}");
                assert_eq!(out >> 31, sign, "infinity sign for {bits:#06x}");
            }
            F16Class::QuietNaN | F16Class::SignalingNaN => {
                assert!(nan_semantics_hold(bits, out), "NaN semantics for {bits:#06x}");
            }
        }
    }

    assert_eq!(counts[0], 1, "positive zero");
    assert_eq!(counts[1], 1, "negative zero");
    assert_eq!(counts[2], 61_440, "normal numbers");
    assert_eq!(counts[3], 2_046, "subnormal numbers");
    assert_eq!(counts[4], 1, "positive infinity");
    assert_eq!(counts[5], 1, "negative infinity");
    assert_eq!(counts[6], 1_024, "quiet NaN inputs");
    assert_eq!(counts[7], 1_022, "signaling NaN inputs");
    assert_eq!(
        counts.iter().sum::<usize>(),
        PATTERN_COUNT,
        "every binary16 pattern must be classified"
    );
}

#[test]
fn finite_and_infinite_patterns_match_independent_reference_bit_for_bit() {
    let mut checked = 0usize;
    for bits in 0u16..=0xffff {
        if matches!(
            classify(bits),
            F16Class::QuietNaN | F16Class::SignalingNaN
        ) {
            continue;
        }
        let out = convert(bits).to_bits();
        assert_eq!(
            out,
            reference_bits(bits),
            "reference mismatch for {bits:#06x} (out {out:#010x})"
        );
        checked += 1;
    }
    assert_eq!(checked, 63_490, "all non-NaN patterns are reference-checked");
}

#[test]
fn finite_values_are_exact_in_binary64() {
    let mut checked = 0usize;
    for bits in 0u16..=0xffff {
        let class = classify(bits);
        if matches!(
            class,
            F16Class::PositiveInfinity
                | F16Class::NegativeInfinity
                | F16Class::QuietNaN
                | F16Class::SignalingNaN
        ) {
            continue;
        }
        let value = convert(bits);
        assert!(
            is_finite_bits(value.to_bits()),
            "finite input {bits:#06x} must stay finite"
        );
        assert_eq!(
            (value as f64).to_bits(),
            reference_value_f64(bits).to_bits(),
            "exact representability for {bits:#06x}"
        );
        checked += 1;
    }
    assert_eq!(checked, 63_488, "all finite patterns are exactness-checked");
}

#[test]
fn subnormals_are_preserved_without_flush_to_zero() {
    let mut checked = 0usize;
    for bits in 0u16..=0xffff {
        if classify(bits) != F16Class::Subnormal {
            continue;
        }
        let out = convert(bits).to_bits();
        assert_ne!(out & 0x7fff_ffff, 0, "subnormal {bits:#06x} flushed to zero");
        assert!(is_finite_bits(out), "subnormal {bits:#06x} became non-finite");
        assert_eq!(out, reference_bits(bits), "subnormal {bits:#06x}");
        checked += 1;
    }
    assert_eq!(checked, 2_046, "every subnormal pattern is preserved");
}

#[test]
fn infinities_are_preserved() {
    let pos = convert(0x7c00).to_bits();
    let neg = convert(0xfc00).to_bits();
    assert_eq!(pos, 0x7f80_0000, "+infinity");
    assert_eq!(neg, 0xff80_0000, "-infinity");
    assert!(!is_finite_bits(pos) && !is_finite_bits(neg));
}

#[test]
fn nan_classification_and_payload_behaviour_are_documented() {
    let mut quiet_inputs = 0usize;
    let mut signaling_inputs = 0usize;
    let mut quieted = 0usize;
    let mut payload_preserved = 0usize;
    for bits in 0u16..=0xffff {
        let class = classify(bits);
        if !matches!(class, F16Class::QuietNaN | F16Class::SignalingNaN) {
            continue;
        }
        let out = convert(bits).to_bits();
        assert!(nan_semantics_hold(bits, out), "NaN semantics for {bits:#06x}");
        assert_eq!(
            out,
            current_nan_bits(bits),
            "current NaN behaviour changed for {bits:#06x}"
        );
        let mant = bits & 0x03ff;
        if mant & 0x0200 != 0 {
            quiet_inputs += 1;
        } else {
            signaling_inputs += 1;
            // A signaling NaN input is quieted by the conversion (quiet bit
            // forced); this is the documented, intentional bit difference.
            assert_ne!(out & 0x0040_0000, 0, "signaling NaN {bits:#06x} quieted");
            quieted += 1;
        }
        assert_eq!(
            (out >> 13) & 0x01ff,
            (mant & 0x01ff) as u32,
            "payload preservation for {bits:#06x}"
        );
        payload_preserved += 1;
    }
    assert_eq!(quiet_inputs, 1_024);
    assert_eq!(signaling_inputs, 1_022);
    assert_eq!(quieted, 1_022);
    assert_eq!(payload_preserved, 2_046);
}

#[test]
fn no_finite_pattern_produces_a_non_finite_result() {
    for bits in 0u16..=0xffff {
        let class = classify(bits);
        if matches!(
            class,
            F16Class::PositiveInfinity
                | F16Class::NegativeInfinity
                | F16Class::QuietNaN
                | F16Class::SignalingNaN
        ) {
            continue;
        }
        assert!(
            is_finite_bits(convert(bits).to_bits()),
            "finite {bits:#06x} produced a non-finite value"
        );
    }
}

#[test]
fn bulk_conversion_matches_the_element_wise_path_for_all_patterns() {
    let src: Vec<u16> = (0u16..=0xffff).collect();
    let mut dst = vec![0.0f32; src.len()];
    f16_to_f32_into(&src, &mut dst);
    for (bits, value) in src.iter().zip(dst.iter()) {
        let element = convert(*bits).to_bits();
        assert_eq!(
            value.to_bits(),
            element,
            "bulk conversion differs from element-wise for {bits:#06x}"
        );
        if !matches!(
            classify(*bits),
            F16Class::QuietNaN | F16Class::SignalingNaN
        ) {
            assert_eq!(
                value.to_bits(),
                reference_bits(*bits),
                "bulk conversion differs from reference for {bits:#06x}"
            );
        } else {
            assert!(nan_semantics_hold(*bits, value.to_bits()));
        }
    }
}

#[test]
fn bulk_conversion_handles_short_and_boundary_lengths() {
    for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 4096] {
        let src: Vec<u16> = (0..len).map(|i| (i as u16).wrapping_mul(2_657).wrapping_add(7)).collect();
        let mut dst = vec![0.0f32; len];
        f16_to_f32_into(&src, &mut dst);
        for (bits, value) in src.iter().zip(dst.iter()) {
            assert_eq!(
                value.to_bits(),
                convert(*bits).to_bits(),
                "length {len}: mismatch for {bits:#06x}"
            );
        }
    }
}

#[test]
fn bulk_conversion_leaves_nothing_unwritten() {
    let src = [0x0000u16, 0x3c00, 0x7c00, 0x7e00, 0x8000, 0xffff];
    let mut dst = vec![f32::NAN; src.len()];
    f16_to_f32_into(&src, &mut dst);
    for (bits, value) in src.iter().zip(dst.iter()) {
        assert_eq!(value.to_bits(), convert(*bits).to_bits());
    }
}

#[test]
#[should_panic(expected = "lengths differ")]
fn bulk_conversion_rejects_mismatched_lengths() {
    let src = [0x3c00u16, 0x4000];
    let mut dst = [0.0f32; 1];
    f16_to_f32_into(&src, &mut dst);
}
