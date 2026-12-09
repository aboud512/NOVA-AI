//! `reduce.max` / `reduce.min` conformance.
//!
//! These ops are IEEE-exact folds; this crate serves them from the Scalar
//! reference on every host (no SIMD kernel exists — a forced request is
//! refused with `NOVA6004`, never mislabeled). `max`/`min` are exact for
//! integer-valued inputs of any order; the empty case is refused as
//! `NOVA7011` (a reduction over an empty tensor is undefined — the same
//! convention as the reference interpreter).

use nova_tensor::dispatch::{dispatch_reduce, KERNEL_NOT_FOUND, Policy, Tier};
use nova_tensor::ReduceOp;

const FIXTURE: [f32; 16] = [
    3.0, -1.5, 7.25, 0.0, 2.5, -8.0, 4.5, 1.0,
    -2.0, 6.75, 9.5, 0.25, -0.75, 3.5, 11.0, -4.25,
];

#[test]
fn max_and_min_match_direct_fold() {
    let expected_max = FIXTURE.iter().copied().fold(f32::MIN, f32::max);
    let expected_min = FIXTURE.iter().copied().fold(f32::MAX, f32::min);
    let (max, tier) = dispatch_reduce(&FIXTURE, ReduceOp::Max, Policy::Auto).unwrap();
    assert_eq!(tier, Tier::Scalar);
    assert_eq!(max, expected_max);
    assert_eq!(max, 11.0);
    let (min, tier) = dispatch_reduce(&FIXTURE, ReduceOp::Min, Policy::Auto).unwrap();
    assert_eq!(tier, Tier::Scalar);
    assert_eq!(min, expected_min);
    assert_eq!(min, -8.0);
}

#[test]
fn integer_valued_fixtures_are_exact_under_any_tier() {
    let ints = [3.0f32, 17.0, 5.0, 91.0, 42.0];
    for policy in [Policy::Auto, Policy::ForceScalar] {
        let (max, _) = dispatch_reduce(&ints, ReduceOp::Max, policy).unwrap();
        assert_eq!(max, 91.0);
        let (min, _) = dispatch_reduce(&ints, ReduceOp::Min, policy).unwrap();
        assert_eq!(min, 3.0);
    }
}

#[test]
fn forced_simd_is_refused_with_nova6004() {
    for policy in [Policy::ForceSse2, Policy::ForceAvx2, Policy::ForceAvx512f] {
        let err = dispatch_reduce(&FIXTURE, ReduceOp::Max, policy).unwrap_err();
        assert_eq!(err.code, KERNEL_NOT_FOUND);
        assert_eq!(err.code, "NOVA6004");
        let err = dispatch_reduce(&FIXTURE, ReduceOp::Min, policy).unwrap_err();
        assert_eq!(err.code, KERNEL_NOT_FOUND);
    }
}

#[test]
fn empty_reduction_is_refused() {
    let err = dispatch_reduce(&[], ReduceOp::Max, Policy::Auto).unwrap_err();
    assert_eq!(err.code, "NOVA7011");
    let err = dispatch_reduce(&[], ReduceOp::Min, Policy::Auto).unwrap_err();
    assert_eq!(err.code, "NOVA7011");
}

#[test]
fn deterministic_same_input_same_output() {
    let a = dispatch_reduce(&FIXTURE, ReduceOp::Max, Policy::Auto).unwrap().0;
    let b = dispatch_reduce(&FIXTURE, ReduceOp::Max, Policy::Auto).unwrap().0;
    assert_eq!(a, b);
    assert_eq!(
        dispatch_reduce(&FIXTURE, ReduceOp::Min, Policy::Auto).unwrap().0,
        dispatch_reduce(&FIXTURE, ReduceOp::Min, Policy::Auto).unwrap().0
    );
}

#[test]
fn sum_and_mean_are_unaffected_by_the_new_variants() {
    let (sum, tier) = dispatch_reduce(&[1.0f32, 2.0, 3.0, 4.0], ReduceOp::Sum, Policy::Auto).unwrap();
    assert_eq!(sum, 10.0);
    assert!(matches!(tier, Tier::Avx2 | Tier::Avx512f | Tier::Sse2 | Tier::Scalar));
    let (mean, _) = dispatch_reduce(&[1.0f32, 2.0, 3.0, 4.0], ReduceOp::Mean, Policy::Auto).unwrap();
    assert_eq!(mean, 2.5);
}
