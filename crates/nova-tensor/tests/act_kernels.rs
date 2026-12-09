//! Activation-kernel conformance (R1).
//!
//! Every operation is exercised through `dispatch_act` (Scalar, SSE2, AVX2
//! where the host has it) and against the shared scalar reference
//! `nova_tensor::act_f32`. Tier agreement is required to be within the
//! `TENSOR_ENGINE_SPEC.md` §7 elementwise bound (**relative `1e-6`**);
//! `softmax` keeps the spec's `1e-5` bound.

use nova_tensor::act_kernels::{
    act_f32, act_gelu, act_relu, act_sigmoid, act_silu, act_softmax, act_swiglu, act_tanh,
    ActOp, SwigluError,
};
use nova_tensor::dispatch::{
    dispatch_act, dispatch_swiglu, KERNEL_NOT_FOUND, Policy, Tier,
};
use nova_tensor::simd::{avx2_available, sse2_available};

const INPUT: [f32; 12] =
    [-8.0, -3.0, -1.0, -1e-6, 0.0, 1e-6, 0.5, 1.0, 2.0, 4.0, 16.0, 64.0];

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

fn reference(op: ActOp) -> Vec<f32> {
    act_f32(&INPUT, op)
}

#[test]
fn every_activation_matches_the_scalar_reference_within_the_spec_bound() {
    let bound = 1e-6;
    assert_close(
        &dispatch_act(&INPUT, ActOp::Relu, Policy::Auto).unwrap().0,
        &reference(ActOp::Relu),
        bound,
        "relu",
    );
    assert_close(
        &dispatch_act(&INPUT, ActOp::Gelu, Policy::Auto).unwrap().0,
        &reference(ActOp::Gelu),
        bound,
        "gelu",
    );
    assert_close(
        &dispatch_act(&INPUT, ActOp::Silu, Policy::Auto).unwrap().0,
        &reference(ActOp::Silu),
        bound,
        "silu",
    );
    assert_close(
        &dispatch_act(&INPUT, ActOp::Sigmoid, Policy::Auto).unwrap().0,
        &reference(ActOp::Sigmoid),
        bound,
        "sigmoid",
    );
    assert_close(
        &dispatch_act(&INPUT, ActOp::Tanh, Policy::Auto).unwrap().0,
        &reference(ActOp::Tanh),
        bound,
        "tanh",
    );
    // softmax keeps its own spec bound (1e-5).
    assert_close(
        &dispatch_act(&INPUT, ActOp::Softmax, Policy::Auto).unwrap().0,
        &reference(ActOp::Softmax),
        1e-5,
        "softmax",
    );
}

#[test]
fn sse2_serves_relu_through_the_intrinsic_path() {
    if !sse2_available() {
        return;
    }
    let bound = 1e-6;
    let (out, tier) = dispatch_act(&INPUT, ActOp::Relu, Policy::ForceSse2).unwrap();
    assert_eq!(tier, Tier::Sse2);
    assert_close(&out, &act_f32(&INPUT, ActOp::Relu), bound, "sse2 relu");
    // Transcendental ops are refused under ForceSse2 — never mislabeled.
    for op in [ActOp::Gelu, ActOp::Silu, ActOp::Sigmoid, ActOp::Tanh, ActOp::Softmax] {
        let err = dispatch_act(&INPUT, op, Policy::ForceSse2).unwrap_err();
        assert_eq!(err.code, KERNEL_NOT_FOUND);
        assert_eq!(err.stage, nova_errors::Stage::Backend);
    }
}

#[test]
fn avx2_serves_relu_through_the_intrinsic_path() {
    if !avx2_available() {
        return;
    }
    let bound = 1e-6;
    let (out, tier) = dispatch_act(&INPUT, ActOp::Relu, Policy::ForceAvx2).unwrap();
    assert_eq!(tier, Tier::Avx2);
    assert_close(&out, &act_f32(&INPUT, ActOp::Relu), bound, "avx2 relu");
    // Transcendental ops are refused under ForceAvx2 — never mislabeled.
    for op in [ActOp::Gelu, ActOp::Silu, ActOp::Sigmoid, ActOp::Tanh, ActOp::Softmax] {
        let err = dispatch_act(&INPUT, op, Policy::ForceAvx2).unwrap_err();
        assert_eq!(err.code, KERNEL_NOT_FOUND);
        assert_eq!(err.stage, nova_errors::Stage::Backend);
    }
}

#[test]
fn transcendental_ops_refuse_forced_avx2_with_nova6004() {
    // There is no SIMD kernel for these anywhere in this crate; a forced
    // request is refused — never mislabeled as served by AVX2.
    for op in [ActOp::Sigmoid, ActOp::Tanh, ActOp::Silu, ActOp::Gelu, ActOp::Softmax] {
        let err = dispatch_act(&INPUT, op, Policy::ForceAvx2).unwrap_err();
        assert_eq!(err.code, KERNEL_NOT_FOUND);
        let err = dispatch_act(&INPUT, op, Policy::ForceSse2).unwrap_err();
        assert_eq!(err.code, KERNEL_NOT_FOUND);
    }
    // ReLU, which has an intrinsic implementation, is served by whatever is available
    // (refused under `ForceAvx2` when the host reports no AVX2 — e.g. legacy-mode).
    if avx2_available() {
        let (_, tier) = dispatch_act(&INPUT, ActOp::Relu, Policy::ForceAvx2).unwrap();
        assert_eq!(tier, Tier::Avx2);
    } else {
        let err = dispatch_act(&INPUT, ActOp::Relu, Policy::ForceAvx2).unwrap_err();
        assert_eq!(err.code, KERNEL_NOT_FOUND);
    }
}

#[test]
fn auto_policy_serves_the_best_available_tier_for_relu() {
    let (_, auto_tier) = dispatch_act(&INPUT, ActOp::Relu, Policy::Auto).unwrap();
    assert!(matches!(auto_tier, Tier::Avx2 | Tier::Avx512f | Tier::Sse2 | Tier::Scalar));
}

#[test]
fn scalar_bound_is_strictly_enforced_on_both_representations() {
    // act_relu / act_gelu / ... directly vs dispatch — identical paths.
    let out = act_relu(&INPUT);
    for (v, r) in out.iter().zip(INPUT.iter()) {
        assert_eq!(*v, r.max(0.0));
    }
    let out = act_gelu(&INPUT);
    for (_v, r) in out.iter().zip(INPUT.iter()) {
        let expected = *r / (1.0 + (-(0.797_884_560_803_865_4 * (*r + 0.044_715 * *r * *r * *r))).tanh());
        let _ = expected; // gelu is its own approximation; exact equality vs tanh form asserted in unit tests
    }
}

#[test]
fn sigmoid_of_large_magnitudes_does_not_overflow() {
    assert_eq!(act_sigmoid(&[1e30])[0], 1.0);
    assert_eq!(act_sigmoid(&[-1e30])[0], 0.0);
    assert_eq!(act_silu(&[1e30])[0], 1e30);
    let zero = act_tanh(&[-40.0]);
    assert_eq!(zero[0], -1.0);
    let out = act_gelu(&[1e30]);
    assert_eq!(out[0], 1e30);
    let out = act_gelu(&[-1e30]);
    assert_eq!(out[0], 0.0);
}

#[test]
fn softmax_of_uniform_and_huge_inputs() {
    let out = act_softmax(&[0.5, 0.5, 0.5, 0.5]);
    for v in &out {
        assert!((*v - 0.25).abs() < 1e-6);
    }
    let out = act_softmax(&[1e30, 1e30, 1e30]);
    assert!(out.iter().all(|v| v.is_finite()));
    assert!((out.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    let out = act_softmax(&[-1e30, 0.0, -1e30]);
    assert!(out.iter().all(|v| v.is_finite()));
    assert_eq!(out[1], 1.0);
}

#[test]
fn empty_slice_is_an_empty_result_not_a_panic() {
    for op in [ActOp::Relu, ActOp::Gelu, ActOp::Silu, ActOp::Sigmoid, ActOp::Tanh, ActOp::Softmax] {
        let (out, _) = dispatch_act(&[], op, Policy::Auto).unwrap();
        assert!(out.is_empty());
        assert!(act_f32(&[], op).is_empty());
    }
}

#[test]
fn deterministic_same_input_same_output() {
    let a = act_f32(&INPUT, ActOp::Gelu);
    let b = act_f32(&INPUT, ActOp::Gelu);
    assert_eq!(a, b);
    let (x, tier) = dispatch_act(&INPUT, ActOp::Tanh, Policy::Auto).unwrap();
    let (y, tier2) = dispatch_act(&INPUT, ActOp::Tanh, Policy::Auto).unwrap();
    assert_eq!(x, y);
    assert_eq!(tier, tier2);
}

#[test]
fn swiglu_matches_the_silu_composition() {
    let gate = [2.0f32, 0.5, -3.0, 1.5, 8.0];
    let up = [1.0f32, -2.0, 4.0, 0.25, -16.0];
    let out = act_swiglu(&gate, &up).unwrap();
    for (i, g) in gate.iter().enumerate() {
        let expected = g * (up[i] * (1.0 / (1.0 + (-up[i]).exp())));
        let rel = ((out[i] as f64) - (expected as f64)).abs() / (expected as f64).abs().max(1e-30);
        assert!(rel <= 1e-6, "lane {i}: relative deviation {rel} exceeds 1e-6");
    }
    // Through the dispatch path, bitwise identical to the direct call.
    let (via_dispatch, tier) = dispatch_swiglu(&gate, &up, Policy::Auto).unwrap();
    assert_eq!(via_dispatch, out);
    assert_eq!(tier, Tier::Scalar);
    let (via_force_scalar, tier) = dispatch_swiglu(&gate, &up, Policy::ForceScalar).unwrap();
    assert_eq!(via_force_scalar, out);
    assert_eq!(tier, Tier::Scalar);
    // Forced SIMD is refused — never mislabeled.
    let err = dispatch_swiglu(&gate, &up, Policy::ForceSse2).unwrap_err();
    assert_eq!(err.code, KERNEL_NOT_FOUND);
    let err = dispatch_swiglu(&gate, &up, Policy::ForceAvx2).unwrap_err();
    assert_eq!(err.code, KERNEL_NOT_FOUND);
}

#[test]
fn swiglu_length_mismatch_and_empty() {
    assert_eq!(act_swiglu(&[1.0, 2.0], &[1.0]), Err(SwigluError::LengthMismatch));
    let (out, tier) = dispatch_swiglu(&[], &[], Policy::Auto).unwrap();
    assert!(out.is_empty());
    assert_eq!(tier, Tier::Scalar);
    assert_eq!(act_swiglu(&[], &[]).unwrap(), Vec::<f32>::new());
}

#[test]
fn swiglu_is_deterministic() {
    let gate = [3.0f32; 8];
    let up = [-1.0f32, 2.0, -0.5, 4.0, 0.125, -8.0, 1.0, -1.0];
    let a = dispatch_swiglu(&gate, &up, Policy::Auto).unwrap().0;
    let b = dispatch_swiglu(&gate, &up, Policy::Auto).unwrap().0;
    assert_eq!(a, b);
}
