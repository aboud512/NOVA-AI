//! Normalization-kernel conformance (R1).
//!
//! `norm.rms`, `norm.layer` and `norm.batch` are exercised through
//! `dispatch_rms_norm` / `dispatch_layer_norm` / `dispatch_batch_norm`
//! (Scalar, SSE2, AVX2 where the host has it) and against the standalone
//! reference kernels `nova_tensor::{rms_norm, layer_norm, batch_norm}`.
//! Tolerance: the `TENSOR_ENGINE_SPEC.md` §7 bound for `norm.*`
//! (**relative `1e-5`**).

use nova_tensor::dispatch::{
    dispatch_batch_norm, dispatch_layer_norm, dispatch_rms_norm, Policy, Tier,
};
use nova_tensor::simd::avx2_available;
use nova_tensor::{batch_norm, layer_norm, rms_norm, NormError};

const X: [f32; 16] = [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
    -1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0,
];

fn assert_close(a: &[f32], reference: &[f32], bound: f64, what: &str) {
    assert_eq!(a.len(), reference.len(), "{what}: length differs");
    for (index, (x, r)) in a.iter().zip(reference).enumerate() {
        let denominator = (*x as f64).abs().max((*r as f64).abs()).max(1e-30);
        let rel = ((*x as f64) - (*r as f64)).abs() / denominator;
        assert!(
            *x == *r || rel <= bound,
            "{what} lane {index}: got {x}, reference {r}, relative deviation {rel} (bound {bound})"
        );
    }
}

#[test]
fn rms_norm_matches_the_scalar_reference() {
    let reference = rms_norm(&X, 4, 4, &[1.0, 0.5, 2.0, 1.0], 1e-5).unwrap();
    let (out, _) =
        dispatch_rms_norm(&X, 4, 4, &[1.0, 0.5, 2.0, 1.0], 1e-5, Policy::Auto).unwrap();
    assert_close(&out, &reference, 1e-5, "rms_norm");
}

#[test]
fn layer_norm_matches_the_scalar_reference() {
    let scale = [1.0, 0.5, 2.0, 1.0];
    let shift = [0.0, 1.0, -1.0, 0.5];
    let reference = layer_norm(&X, 4, 4, &scale, &shift, 1e-5).unwrap();
    let (out, _) =
        dispatch_layer_norm(&X, 4, 4, &scale, &shift, 1e-5, Policy::Auto).unwrap();
    assert_close(&out, &reference, 1e-5, "layer_norm");
}

#[test]
fn rms_norm_all_three_tiers_agree() {
    for policy in [Policy::ForceScalar, Policy::ForceSse2, Policy::ForceAvx2, Policy::Auto] {
        match dispatch_rms_norm(&X, 4, 4, &[1.0, 0.5, 2.0, 1.0], 1e-5, policy) {
            Ok((out, tier)) => {
                let reference = rms_norm(&X, 4, 4, &[1.0, 0.5, 2.0, 1.0], 1e-5).unwrap();
                assert_close(&out, &reference, 1e-5, &format!("policy {policy:?}"));
                match policy {
                    Policy::ForceScalar => assert_eq!(tier, Tier::Scalar),
                    Policy::ForceSse2 => assert_eq!(tier, Tier::Sse2),
                    Policy::ForceAvx2 | Policy::ForceAvx512f => assert!(matches!(tier, Tier::Avx2 | Tier::Avx512f)),
                    Policy::Auto => assert!(matches!(tier, Tier::Avx2 | Tier::Avx512f | Tier::Sse2 | Tier::Scalar)),
                }
            }
            Err(err) => {
                // Only ForceAvx2 can refuse, and only on legacy-mode hosts.
                assert_eq!(policy, Policy::ForceAvx2);
                assert!(!avx2_available());
                assert_eq!(err.code, "NOVA6004");
            }
        }
    }
    let (scalar, _) = dispatch_rms_norm(&X, 4, 4, &[1.0, 0.5, 2.0, 1.0], 1e-5, Policy::ForceScalar)
        .unwrap();
    let (sse2, _) = dispatch_rms_norm(&X, 4, 4, &[1.0, 0.5, 2.0, 1.0], 1e-5, Policy::ForceSse2)
        .unwrap();
    assert_close(&scalar, &sse2, 1e-5, "scalar vs sse2");
    if avx2_available() {
        let (avx2, _) = dispatch_rms_norm(&X, 4, 4, &[1.0, 0.5, 2.0, 1.0], 1e-5, Policy::ForceAvx2)
            .unwrap();
        assert_close(&scalar, &avx2, 1e-5, "scalar vs avx2");
        assert_close(&sse2, &avx2, 1e-5, "sse2 vs avx2");
    } else {
        let err = dispatch_rms_norm(&X, 4, 4, &[1.0, 0.5, 2.0, 1.0], 1e-5, Policy::ForceAvx2)
            .unwrap_err();
        assert_eq!(err.code, "NOVA6004");
    }
}

#[test]
fn layer_norm_all_three_tiers_agree() {
    let scale = [1.0, 0.5, 2.0, 1.0];
    let shift = [0.0, 1.0, -1.0, 0.5];
    let reference = layer_norm(&X, 4, 4, &scale, &shift, 1e-5).unwrap();
    let (scalar, _) =
        dispatch_layer_norm(&X, 4, 4, &scale, &shift, 1e-5, Policy::ForceScalar).unwrap();
    assert_close(&scalar, &reference, 1e-5, "scalar");
    let (sse2, _) =
        dispatch_layer_norm(&X, 4, 4, &scale, &shift, 1e-5, Policy::ForceSse2).unwrap();
    assert_close(&sse2, &reference, 1e-5, "sse2");
    if avx2_available() {
        let (avx2, _) =
            dispatch_layer_norm(&X, 4, 4, &scale, &shift, 1e-5, Policy::ForceAvx2).unwrap();
        assert_close(&avx2, &reference, 1e-5, "avx2");
        assert_close(&sse2, &avx2, 1e-5, "sse2 vs avx2");
    } else {
        let err =
            dispatch_layer_norm(&X, 4, 4, &scale, &shift, 1e-5, Policy::ForceAvx2).unwrap_err();
        assert_eq!(err.code, "NOVA6004");
    }
}

#[test]
fn shape_and_eps_guards_refuse_bad_inputs() {
    assert_eq!(
        rms_norm(&[1.0, 2.0], 1, 3, &[1.0; 3], 1e-5),
        Err(NormError::DimMismatch)
    );
    assert_eq!(
        rms_norm(&[1.0, 2.0, 3.0, 4.0], 1, 4, &[1.0; 2], 1e-5),
        Err(NormError::DimMismatch)
    );
    assert_eq!(
        layer_norm(&[1.0; 4], 1, 4, &[1.0; 4], &[1.0; 2], 1e-5),
        Err(NormError::DimMismatch)
    );
    assert_eq!(
        rms_norm(&[1.0; 4], 1, 4, &[1.0; 4], 0.0),
        Err(NormError::BadEps)
    );
    assert_eq!(
        rms_norm(&[1.0; 4], 1, 4, &[1.0; 4], -1e-5),
        Err(NormError::BadEps)
    );
    // Empty is refused, never a panic and never a silent zero.
    assert_eq!(
        rms_norm(&[], 0, 4, &[1.0; 4], 1e-5),
        Err(NormError::DimMismatch)
    );
    assert_eq!(
        rms_norm(&[], 2, 0, &[], 1e-5),
        Err(NormError::DimMismatch)
    );
    // The codes are the registered codes, verbatim.
    assert_eq!(rms_norm(&[], 0, 4, &[1.0; 4], 1e-5).unwrap_err().code(), "NOVA2005");
    assert_eq!(rms_norm(&[1.0; 4], 1, 4, &[1.0; 4], 0.0).unwrap_err().code(), "NOVA2002");
}

#[test]
fn dispatch_refuses_bad_inputs_with_registered_codes() {
    let err = dispatch_rms_norm(&[1.0, 2.0], 1, 3, &[1.0; 3], 1e-5, Policy::Auto).unwrap_err();
    assert_eq!(err.code, "NOVA2005");
    let err = dispatch_layer_norm(&[1.0; 4], 1, 4, &[1.0; 4], &[1.0; 4], 0.0, Policy::Auto)
        .unwrap_err();
    assert_eq!(err.code, "NOVA2002");
}

#[test]
fn identical_input_bitwise_identical_output_across_calls() {
    let a = rms_norm(&X, 4, 4, &[1.0, 0.5, 2.0, 1.0], 1e-5).unwrap();
    let b = rms_norm(&X, 4, 4, &[1.0, 0.5, 2.0, 1.0], 1e-5).unwrap();
    assert_eq!(a, b);
    let a = layer_norm(&X, 4, 4, &[1.0, 0.5, 2.0, 1.0], &[0.0, 1.0, -1.0, 0.5], 1e-5).unwrap();
    let b = layer_norm(&X, 4, 4, &[1.0, 0.5, 2.0, 1.0], &[0.0, 1.0, -1.0, 0.5], 1e-5).unwrap();
    assert_eq!(a, b);
}

#[test]
fn constant_row_layer_norm_centers_to_zero() {
    let out = layer_norm(&[5.0, 5.0, 5.0, 5.0], 1, 4, &[1.0, 1.0, 1.0, 1.0], &[0.0; 4], 1e-5)
        .unwrap();
    for v in &out {
        assert!(v.abs() < 1e-6);
    }
}

#[test]
fn batch_norm_matches_the_scalar_reference() {
    let reference = batch_norm(
        &X,
        4,
        4,
        &[1.0, 0.5, 2.0, 1.0],
        &[0.0, 1.0, -1.0, 0.5],
        1e-5,
    )
    .unwrap();
    let (out, _) =
        dispatch_batch_norm(&X, 4, 4, &[1.0, 0.5, 2.0, 1.0], &[0.0, 1.0, -1.0, 0.5], 1e-5, Policy::Auto)
            .unwrap();
    assert_close(&out, &reference, 1e-5, "batch_norm");
}

#[test]
fn batch_norm_column_statistics_not_row_statistics() {
    // LayerNorm would pass variance along each row; batchnorm must not.
    let out = batch_norm(
        &[1.0f32, 10.0, 3.0, 20.0],
        2,
        2,
        &[1.0, 1.0],
        &[0.0, 0.0],
        1e-5,
    )
    .unwrap();
    // Column 0 stats: mean 2, var 1 ⇒ out col0 = ±(1/√1)…
    assert_eq!(out[0], (1.0 - 2.0) / (1.0f32 + 1e-5).sqrt());
    assert_eq!(out[2], (3.0 - 2.0) / (1.0f32 + 1e-5).sqrt());
    // Column 1 stats: mean 15, var 25 ⇒ out col1 = ±(5/√25)= ±1
    assert_eq!(out[1], (10.0 - 15.0) / (25.0f32 + 1e-5).sqrt());
    assert_eq!(out[3], (20.0 - 15.0) / (25.0f32 + 1e-5).sqrt());
}

#[test]
fn batch_norm_all_three_tiers_agree() {
    let scale = [1.0, 0.5, 2.0, 1.0];
    let shift = [0.0, 1.0, -1.0, 0.5];
    let reference = batch_norm(&X, 4, 4, &scale, &shift, 1e-5).unwrap();
    let (scalar, tier) =
        dispatch_batch_norm(&X, 4, 4, &scale, &shift, 1e-5, Policy::ForceScalar).unwrap();
    assert_eq!(tier, Tier::Scalar);
    assert_close(&scalar, &reference, 1e-5, "batch_norm scalar");
    let (sse2, tier) =
        dispatch_batch_norm(&X, 4, 4, &scale, &shift, 1e-5, Policy::ForceSse2).unwrap();
    assert_eq!(tier, Tier::Sse2);
    assert_close(&sse2, &reference, 1e-5, "batch_norm sse2");
    if avx2_available() {
        let (avx2, tier) =
            dispatch_batch_norm(&X, 4, 4, &scale, &shift, 1e-5, Policy::ForceAvx2).unwrap();
        assert_eq!(tier, Tier::Avx2);
        assert_close(&avx2, &reference, 1e-5, "batch_norm avx2");
        assert_close(&sse2, &avx2, 1e-5, "batch_norm sse2 vs avx2");
    } else {
        let err =
            dispatch_batch_norm(&X, 4, 4, &scale, &shift, 1e-5, Policy::ForceAvx2).unwrap_err();
        assert_eq!(err.code, "NOVA6004");
    }
}

#[test]
fn batch_norm_dispatch_refuses_bad_inputs_with_registered_codes() {
    let err = dispatch_batch_norm(&[1.0, 2.0], 1, 3, &[1.0; 3], &[1.0; 3], 1e-5, Policy::Auto)
        .unwrap_err();
    assert_eq!(err.code, "NOVA2005");
    let err = dispatch_batch_norm(&[1.0; 4], 2, 2, &[1.0; 2], &[1.0; 2], 0.0, Policy::Auto)
        .unwrap_err();
    assert_eq!(err.code, "NOVA2002");
    // Zero batch is refused, never a panic and never a silent zero.
    let err = dispatch_batch_norm(&[], 0, 2, &[1.0; 2], &[1.0; 2], 1e-5, Policy::Auto)
        .unwrap_err();
    assert_eq!(err.code, "NOVA2005");
    let err = dispatch_batch_norm(&[], 2, 0, &[], &[], 1e-5, Policy::Auto).unwrap_err();
    assert_eq!(err.code, "NOVA2005");
    assert_eq!(
        batch_norm(&[], 0, 2, &[1.0; 2], &[1.0; 2], 1e-5),
        Err(NormError::DimMismatch)
    );
}

#[test]
fn batch_norm_is_deterministic_and_empty_mean_free() {
    let a = batch_norm(&X, 4, 4, &[1.0, 0.5, 2.0, 1.0], &[0.0, 1.0, -1.0, 0.5], 1e-5).unwrap();
    let b = batch_norm(&X, 4, 4, &[1.0, 0.5, 2.0, 1.0], &[0.0, 1.0, -1.0, 0.5], 1e-5).unwrap();
    assert_eq!(a, b);
    // A batch whose features are all equal per column centers to ~0.
    let out = batch_norm(&[7.0f32; 8], 2, 4, &[1.0; 4], &[0.0; 4], 1e-5).unwrap();
    for v in &out {
        assert!(v.abs() < 1e-6);
    }
}
