//! Phase B — DART numeric equivalence lock. Only compiled with `dart-backend`.
//! The F16 default path is untouched; this test measures the representation
//! error of INT8 base + F16 residual against the original F16-decoded values.

#![cfg(feature = "dart-backend")]

use nova_dart::representation::ProgressiveWeights;
use nova_tensor::f16_to_f32_into;

#[test]
fn dart_full_residual_matches_f16_within_1e_3() {
    let k = 64usize;
    let n = 64usize;
    // Direct IEEE binary16 bit patterns in [0.5, 2) — no encoder needed.
    let bits: Vec<u16> = (0..k * n)
        .map(|i| {
            let exponent = 14u16 + ((i as u16) % 2);
            let mantissa = (i as u16).wrapping_mul(73) & 0x03ff;
            (exponent << 10) | mantissa
        })
        .collect();
    let mut original = vec![0.0f32; k * n];
    f16_to_f32_into(&bits, &mut original);

    let progressive =
        ProgressiveWeights::from_f32(&original, k, n).expect("progressive representation builds");
    let decoded = progressive.decode_to_f32().expect("full residual decode");

    let max_abs_error = decoded
        .iter()
        .zip(original.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("max_abs_error_vs_f16={max_abs_error}");
    assert!(max_abs_error < 1e-3, "max_abs_error {max_abs_error} >= 1e-3");
}
