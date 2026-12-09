//! Rotary-embedding conformance (R3).
//!
//! `rope.apply` and `rope.rotate_half` are exercised through
//! `dispatch_rope_apply` / `dispatch_rope_rotate_half` (Scalar on every host;
//! `ForceSse2`/`ForceAvx2` refused with `NOVA6004`) and against the kernels
//! directly. Tolerances: `TENSOR_ENGINE_SPEC.md` §7 — `rope.apply` relative
//! `1e-6`; `rope.rotate_half` is an exact permutation (bitwise).

use nova_tensor::rope_kernels::{rope_apply, rope_rotate_half, RopeError};
use nova_tensor::dispatch::{
    dispatch_rope_apply, dispatch_rope_rotate_half, KERNEL_NOT_FOUND, Policy, Tier,
};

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

const X: [f32; 8] = [0.5, -1.25, 3.75, 2.0, 9.5, -0.25, 1e-6, 64.0];

#[test]
fn rotate_half_matches_the_expected_vector() {
    let out = rope_rotate_half(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(out, vec![-3.0, -4.0, 1.0, 2.0]);
    let out6 = rope_rotate_half(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    assert_eq!(out6, vec![-4.0, -5.0, -6.0, 1.0, 2.0, 3.0]);
}

#[test]
fn rotate_half_is_exact_bitwise() {
    let x = [-0.0f32, 1.0, f32::INFINITY, -2.5, 0.125, -1e-6, 7.0, -8.0];
    let out = rope_rotate_half(&x).unwrap();
    // out = cat(-x[4..], x[..4]) = [-0.125, 1e-6, -7.0, 8.0, -0.0, 1.0, INFINITY, -2.5]
    assert_eq!(out[0], -0.125);
    assert_eq!(out[1], 1e-6);
    assert_eq!(out[2], -7.0);
    assert_eq!(out[3], 8.0);
    assert_eq!(out[4], -0.0);
    assert_eq!(out[5], 1.0);
    assert_eq!(out[6], f32::INFINITY);
    assert_eq!(out[7], -2.5);
}

#[test]
fn rope_apply_with_zero_angles_is_bitwise_identity() {
    // cos(0) = 1, sin(0) = 0 — the identity setup, bitwise.
    let out = rope_apply(&X, &[0.0; 4]).unwrap();
    assert_eq!(out, X);
}

#[test]
fn rope_apply_matches_the_scalar_reference_within_the_spec_bound() {
    let angles = [0.25f32, -1.1, 2.4, 0.8];
    let bound = 1e-6;
    // Reference computed directly from the definition (independent expression).
    let mut reference = Vec::with_capacity(X.len());
    for pair in 0..4 {
        let angle = angles[pair];
        let (cosine, sine) = (angle.cos(), angle.sin());
        let x0 = X[2 * pair];
        let x1 = X[2 * pair + 1];
        reference.push(x0 * cosine - x1 * sine);
        reference.push(x0 * sine + x1 * cosine);
    }
    let out = rope_apply(&X, &angles).unwrap();
    assert_close(&out, &reference, bound, "rope_apply");
}

#[test]
fn every_rotation_preserves_the_pair_norm() {
    // For each pair: |x'| == |x| (rotation preserves norms) within elementary bound.
    let angles = [0.7f32, -2.2, 1.9, 3.1];
    let out = rope_apply(&X, &angles).unwrap();
    for pair in 0..4 {
        let before = (X[2 * pair] * X[2 * pair] + X[2 * pair + 1] * X[2 * pair + 1]).sqrt();
        let after = (out[2 * pair] * out[2 * pair] + out[2 * pair + 1] * out[2 * pair + 1]).sqrt();
        let rel = ((after as f64) - (before as f64)).abs() / (before as f64).max(1e-30);
        assert!(rel <= 1e-6, "pair {pair}: norm drift {rel}");
    }
}

#[test]
fn dispatch_rope_apply_and_rotate_half_refuse_forced_simd() {
    let (out, tier) = dispatch_rope_apply(&X, &[0.5; 4], Policy::Auto).unwrap();
    assert_eq!(tier, Tier::Scalar);
    assert_eq!(out, rope_apply(&X, &[0.5; 4]).unwrap());
    let (out, tier) = dispatch_rope_rotate_half(&X, Policy::Auto).unwrap();
    assert_eq!(tier, Tier::Scalar);
    assert_eq!(out, rope_rotate_half(&X).unwrap());
    let (out, tier) = dispatch_rope_apply(&X, &[0.5; 4], Policy::ForceScalar).unwrap();
    assert_eq!(tier, Tier::Scalar);
    assert_eq!(out, rope_apply(&X, &[0.5; 4]).unwrap());
    for policy in [Policy::ForceSse2, Policy::ForceAvx2] {
        assert_eq!(dispatch_rope_apply(&X, &[0.5; 4], policy).unwrap_err().code, KERNEL_NOT_FOUND);
        assert_eq!(dispatch_rope_rotate_half(&X, policy).unwrap_err().code, KERNEL_NOT_FOUND);
    }
}

#[test]
fn empty_slices_are_empty_results() {
    assert_eq!(rope_apply(&[], &[]).unwrap(), Vec::<f32>::new());
    assert_eq!(rope_rotate_half(&[]).unwrap(), Vec::<f32>::new());
    assert_eq!(dispatch_rope_apply(&[], &[], Policy::Auto).unwrap().0, Vec::<f32>::new());
    assert_eq!(dispatch_rope_rotate_half(&[], Policy::Auto).unwrap().0, Vec::<f32>::new());
}

#[test]
fn length_mismatches_are_refused_with_registered_codes() {
    assert_eq!(rope_apply(&[1.0, 2.0], &[0.5, 0.5]), Err(RopeError::DimMismatch));
    assert_eq!(rope_apply(&[1.0, 2.0, 3.0], &[]), Err(RopeError::DimMismatch));
    assert_eq!(rope_rotate_half(&[1.0]), Err(RopeError::DimMismatch));
    let err = dispatch_rope_apply(&[1.0, 2.0], &[], Policy::Auto).unwrap_err();
    assert_eq!(err.code, "NOVA2005");
    let err = dispatch_rope_rotate_half(&[1.0], Policy::Auto).unwrap_err();
    assert_eq!(err.code, "NOVA2005");
}

#[test]
fn deterministic_same_input_same_output() {
    let a = rope_apply(&X, &[0.3; 4]).unwrap();
    let b = rope_apply(&X, &[0.3; 4]).unwrap();
    assert_eq!(a, b);
    let c = rope_rotate_half(&X).unwrap();
    let d = rope_rotate_half(&X).unwrap();
    assert_eq!(c, d);
}
