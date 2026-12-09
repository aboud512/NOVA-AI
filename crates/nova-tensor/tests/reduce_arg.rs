//! `reduce.argmax` / `reduce.argmin` conformance (R7).
//!
//! First-max / first-min on ties — strict `>` / `<` comparisons, matching
//! the `nova-vm` reference fold bit-for-bit. IEEE NaN semantics: comparisons
//! with NaN are false, so an incumbent NaN at index 0 stays; a later NaN
//! never replaces a finite incumbent; an all-NaN input yields index 0.
//!
//! The fold is served by the Scalar reference everywhere (there is no SIMD
//! kernel in this crate); a forced SIMD request is refused with `NOVA6004`.
//! The empty case is refused with `NOVA7011` (verbatim spec message).

use nova_tensor::dispatch::{
    dispatch_reduce_argmin, dispatch_reduce_argmax, KERNEL_NOT_FOUND, Policy, Tier,
};

const TIES: [f32; 8] = [9.0, 1.0, 9.0, 4.0, 9.0, 0.5, 2.0, 3.0];

#[test]
fn argmax_and_argmin_pick_the_first_best_on_ties() {
    let (argmax, tier) = dispatch_reduce_argmax(&TIES, Policy::Auto).unwrap();
    assert_eq!(argmax, 0);
    assert_eq!(tier, Tier::Scalar);
    let (argmin, tier) = dispatch_reduce_argmin(&TIES, Policy::Auto).unwrap();
    assert_eq!(argmin, 5);
    assert_eq!(tier, Tier::Scalar);
    // Multiple adjacent ties elsewhere in the fixture.
    let (argmax, _) = dispatch_reduce_argmax(&[2.0f32, 9.0, 9.0, 1.0], Policy::Auto).unwrap();
    assert_eq!(argmax, 1);
    let (argmin, _) = dispatch_reduce_argmin(&[5.0f32, 1.0, 1.0, 2.0], Policy::Auto).unwrap();
    assert_eq!(argmin, 1);
}

#[test]
fn nan_incumbent_at_index_zero_stays() {
    let (argmax, _) = dispatch_reduce_argmax(&[f32::NAN, 1.0, 99.0, f32::NAN], Policy::Auto).unwrap();
    assert_eq!(argmax, 0);
    let (argmin, _) = dispatch_reduce_argmin(&[f32::NAN, 1.0, 99.0], Policy::Auto).unwrap();
    assert_eq!(argmin, 0);
}

#[test]
fn nan_later_never_replaces_a_finite_incumbent() {
    let (argmax, _) = dispatch_reduce_argmax(&[1.0f32, 42.0, f32::NAN, 3.0], Policy::Auto).unwrap();
    assert_eq!(argmax, 1);
    let (argmin, _) = dispatch_reduce_argmin(&[1.0f32, 42.0, f32::NAN, 0.25], Policy::Auto).unwrap();
    assert_eq!(argmin, 3);
}

#[test]
fn all_nan_yields_index_zero() {
    let (argmax, _) =
        dispatch_reduce_argmax(&[f32::NAN, f32::NAN, f32::NAN], Policy::Auto).unwrap();
    assert_eq!(argmax, 0);
    let (argmin, _) =
        dispatch_reduce_argmin(&[f32::NAN, f32::NAN, f32::NAN], Policy::Auto).unwrap();
    assert_eq!(argmin, 0);
}

#[test]
fn negative_zero_and_infinities_compare_normally() {
    let (argmax, _) = dispatch_reduce_argmax(&[-1.0f32, f32::INFINITY, -5.0], Policy::Auto).unwrap();
    assert_eq!(argmax, 1);
    let (argmin, _) = dispatch_reduce_argmin(&[1.0f32, f32::NEG_INFINITY, 5.0], Policy::Auto).unwrap();
    assert_eq!(argmin, 1);
    // -0.0 == 0.0 in IEEE — neither replaces the other on the first encounter.
    let (argmax, _) = dispatch_reduce_argmax(&[-0.0f32, 0.0], Policy::Auto).unwrap();
    assert_eq!(argmax, 0);
    let (argmin, _) = dispatch_reduce_argmin(&[0.0f32, -0.0], Policy::Auto).unwrap();
    assert_eq!(argmin, 0);
}

#[test]
fn the_empty_input_is_refused_with_nova7011() {
    let err = dispatch_reduce_argmax(&[], Policy::Auto).unwrap_err();
    assert_eq!(err.code, "NOVA7011");
    assert_eq!(err.message, "arg* over an empty tensor is undefined");
    let err = dispatch_reduce_argmin(&[], Policy::Auto).unwrap_err();
    assert_eq!(err.code, "NOVA7011");
    assert_eq!(err.message, "arg* over an empty tensor is undefined");
}

#[test]
fn forced_simd_is_refused_with_nova6004() {
    for policy in [Policy::ForceSse2, Policy::ForceAvx2, Policy::ForceAvx512f] {
        let err = dispatch_reduce_argmax(&TIES, policy).unwrap_err();
        assert_eq!(err.code, KERNEL_NOT_FOUND);
        assert_eq!(err.code, "NOVA6004");
        let err = dispatch_reduce_argmin(&TIES, policy).unwrap_err();
        assert_eq!(err.code, KERNEL_NOT_FOUND);
        assert_eq!(err.code, "NOVA6004");
    }
}

#[test]
fn auto_and_force_scalar_serve_scalar() {
    let (index, tier) = dispatch_reduce_argmax(&TIES, Policy::ForceScalar).unwrap();
    assert_eq!(index, 0);
    assert_eq!(tier, Tier::Scalar);
}

#[test]
fn deterministic_bitwise_across_calls() {
    let a = dispatch_reduce_argmax(&TIES, Policy::Auto).unwrap().0;
    let b = dispatch_reduce_argmax(&TIES, Policy::Auto).unwrap().0;
    assert_eq!(a, b);
    let a = dispatch_reduce_argmin(&TIES, Policy::Auto).unwrap().0;
    let b = dispatch_reduce_argmin(&TIES, Policy::Auto).unwrap().0;
    assert_eq!(a, b);
}

#[test]
fn matches_the_nova_vm_reference_fold_first_max_first_min() {
    // The `nova-vm` reference semantics, restated: first best, strict
    // comparisons. This fixture pins the identical choice the reference
    // makes so the two cannot drift apart.
    let x = [3.0f32, 1.0, 2.0, 9.0];
    assert_eq!(dispatch_reduce_argmax(&x, Policy::Auto).unwrap().0, 3);
    assert_eq!(dispatch_reduce_argmin(&x, Policy::Auto).unwrap().0, 1);
}

// An input longer than one SIMD width, deterministically ordered.
#[test]
fn long_fixture_first_max_wins() {
    let mut v = vec![0.5f32; 257];
    v[128] = 99.0;
    v[129] = 99.0;
    v[9] = 1.0;
    assert_eq!(dispatch_reduce_argmax(&v, Policy::Auto).unwrap().0, 128);
    assert_eq!(dispatch_reduce_argmin(&v, Policy::Auto).unwrap().0, 0);
}
