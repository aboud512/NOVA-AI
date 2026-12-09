//! Attention-kernel conformance (R3).
//!
//! `attn.scaled_dot_product`, `attn.causal_mask` and `attn.grouped` are exercised
//! through `dispatch_*` (Scalar on every host; `ForceSse2`/`ForceAvx2` refused with
//! `NOVA6004`) and against the kernels directly.
//!
//! §7 carries the `attn.*` rows (added by unit R5, 2026-11-14):
//! `attn.scaled_dot_product` and `attn.grouped` are bounded by the `act.softmax` class
//! (relative `1e-5`); `attn.causal_mask` is exact. This suite applies the published `1e-5` bound.

use nova_tensor::attn_kernels::{causal_mask, grouped_attention, scaled_dot_product, AttnError};
use nova_tensor::dispatch::{
    dispatch_causal_mask, dispatch_grouped_attention, dispatch_scaled_dot_product, KERNEL_NOT_FOUND,
    Policy, Tier,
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

const Q: [f32; 8] = [1.0, 0.5, 0.0, 1.0, -0.5, 0.25, 1.5, -0.75];
const K: [f32; 8] = [0.5, -0.5, 1.0, 0.0, 0.75, 0.25, -1.0, 1.25];
const V: [f32; 8] = [10.0, 20.0, 1.0, 3.0, -4.0, 5.0, 2.0, -1.0];

/// The independent scalar reference: q·kᵀ/√d, causal, row softmax, @v.
fn scalar_attention_reference(q: &[f32], k: &[f32], v: &[f32], seq: usize, d: usize) -> Vec<f32> {
    let scale = 1.0 / (d as f32).sqrt();
    let mut out = vec![0.0f32; seq * d];
    for i in 0..seq {
        let mut scores = Vec::with_capacity(i + 1);
        for j in 0..=i {
            let mut dot = 0.0f32;
            for t in 0..d {
                dot += q[i * d + t] * k[j * d + t];
            }
            scores.push(dot * scale);
        }
        let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut weights = Vec::with_capacity(i + 1);
        let mut sum = 0.0f32;
        for s in &scores {
            let e = (s - maximum).exp();
            weights.push(e);
            sum += e;
        }
        for e in weights.iter_mut() {
            *e /= sum;
        }
        for j in 0..=i {
            for t in 0..d {
                out[i * d + t] += weights[j] * v[j * d + t];
            }
        }
    }
    out
}

#[test]
fn causal_mask_produces_neg_inf_beyond_the_diagonal() {
    let mask = causal_mask(4).unwrap();
    for row in 0..4 {
        for column in 0..4 {
            if column <= row {
                assert_eq!(mask[row * 4 + column], 0.0);
            } else {
                assert_eq!(mask[row * 4 + column], f32::NEG_INFINITY);
            }
        }
    }
    let (out, tier) = dispatch_causal_mask(4, Policy::Auto).unwrap();
    assert_eq!(tier, Tier::Scalar);
    assert_eq!(out, mask);
    let (empty, tier) = dispatch_causal_mask(0, Policy::Auto).unwrap();
    assert!(empty.is_empty());
    assert_eq!(tier, Tier::Scalar);
    for policy in [Policy::ForceSse2, Policy::ForceAvx2] {
        assert_eq!(
            dispatch_causal_mask(4, policy).unwrap_err().code,
            KERNEL_NOT_FOUND
        );
    }
}

#[test]
fn scaled_dot_product_matches_the_scalar_reference() {
    let out = scaled_dot_product(&Q, &K, &V, 2, 4).unwrap();
    let reference = scalar_attention_reference(&Q, &K, &V, 2, 4);
    // The published `attn.*` bound from §7 — the `act.softmax` class (1e-5).
    assert_close(&out, &reference, 1e-5, "scaled_dot_product");
    // And through dispatch, bitwise.
    let (via_dispatch, tier) = dispatch_scaled_dot_product(&Q, &K, &V, 2, 4, Policy::Auto).unwrap();
    assert_eq!(tier, Tier::Scalar);
    assert_eq!(via_dispatch, out);
}

#[test]
fn scaled_dot_product_is_numerically_stable_at_huge_magnitudes() {
    let big = [1e18f32, 0.0, 0.0, 1e18];
    let out = scaled_dot_product(&big, &big, &[500.0f32, 600.0, 700.0, 800.0], 2, 2).unwrap();
    assert!(out.iter().all(|v| v.is_finite()));
    // Row 0 attends only itself ⇒ v[0]; row 1 attends both, row 1 dominates.
    assert!((out[0] - 500.0).abs() < 1e-3);
}

#[test]
fn scaled_dot_product_refuses_bad_shapes() {
    assert_eq!(
        scaled_dot_product(&[1.0], &[1.0], &[1.0], 1, 2),
        Err(AttnError::DimMismatch)
    );
    assert_eq!(
        scaled_dot_product(&[], &[], &[], 0, 0),
        Err(AttnError::DimMismatch)
    );
    let err = dispatch_scaled_dot_product(&[1.0], &[1.0], &[1.0], 1, 2, Policy::Auto).unwrap_err();
    assert_eq!(err.code, "NOVA2005");
}

#[test]
fn grouped_attention_matches_per_head_concatenation() {
    // n_heads = 2, n_kv_heads = 1 (MQA), seq = 2, head_dim = 2.
    let q = [1.0f32, 0.5, 2.0, -0.5, 0.25, 1.5, -1.0, 0.75];   // [seq=2][heads=2][d=2]
    let k = [0.5f32, -0.5, 1.0, 0.25];                          // [seq=2][kv=1][d=2]
    let v = [10.0f32, 20.0, 1.0, 3.0];
    let out = grouped_attention(&q, &k, &v, 2, 2, 2, 1).unwrap();
    // Head 0 and head 1 both read kv head 0; they differ only in q.
    let head0 = scaled_dot_product(&[1.0, 0.5, 0.25, 1.5], &[0.5, -0.5, 1.0, 0.25], &v, 2, 2).unwrap();
    let head1 = scaled_dot_product(&[2.0, -0.5, -1.0, 0.75], &[0.5, -0.5, 1.0, 0.25], &v, 2, 2).unwrap();
    let mut expected = vec![0.0f32; out.len()];
    for row in 0..2 {
        expected[row * 4 + 0] = head0[row * 2 + 0];
        expected[row * 4 + 1] = head0[row * 2 + 1];
        expected[row * 4 + 2] = head1[row * 2 + 0];
        expected[row * 4 + 3] = head1[row * 2 + 1];
    }
    assert_close(&out, &expected, 1e-5, "grouped_attention");
    // And through dispatch, bitwise.
    let (via_dispatch, tier) =
        dispatch_grouped_attention(&q, &k, &v, 2, 2, 2, 1, Policy::Auto).unwrap();
    assert_eq!(tier, Tier::Scalar);
    assert_eq!(via_dispatch, out);
}

#[test]
fn grouped_attention_gqa_2_kv_heads_matches_multi_head() {
    // n_heads = 4, n_kv_heads = 2 ⇒ group_size = 2; heads 0,1 read kv 0; heads 2,3 read kv 1.
    let seq = 2;
    let head_dim = 2;
    let q = [
        1.0f32, 0.5, 0.25, 0.75, -0.5, 1.0, 0.0, -1.0,
        1.5, -0.25, -1.0, 0.5, 0.5, 0.5, 1.25, -0.75,
    ];
    let k = [
        0.5f32, -0.5, 1.0, 0.25,
        0.75, 0.75, -1.0, 1.0,
    ];
    let v = [
        10.0f32, 20.0, 1.0, 3.0,
        -4.0, 5.0, 2.0, -1.0,
    ];
    let out = grouped_attention(&q, &k, &v, seq, head_dim, 4, 2).unwrap();
    let hq = |h: usize| -> [f32; 4] {
        [
            q[0 * 8 + h * 2],
            q[0 * 8 + h * 2 + 1],
            q[1 * 8 + h * 2],
            q[1 * 8 + h * 2 + 1],
        ]
    };
    let hkv = |kv: usize, src: &[f32]| -> [f32; 4] {
        [
            src[0 * 4 + kv * 2],
            src[0 * 4 + kv * 2 + 1],
            src[1 * 4 + kv * 2],
            src[1 * 4 + kv * 2 + 1],
        ]
    };
    for h in 0..4 {
        let kv = h / 2;
        let head = scaled_dot_product(
            &hq(h),
            &hkv(kv, &k),
            &hkv(kv, &v),
            seq,
            head_dim,
        )
        .unwrap();
        for row in 0..2 {
            for t in 0..2 {
                assert_eq!(out[row * 8 + h * 2 + t], head[row * 2 + t], "head {h} row {row}");
            }
        }
    }
}

#[test]
fn grouped_attention_refuses_invalid_grouping() {
    let q = [0.0f32; 16];
    let k = [0.0f32; 8];
    let v = [0.0f32; 8];
    // n_heads not a multiple of n_kv_heads.
    assert_eq!(
        grouped_attention(&q, &k, &v, 2, 2, 3, 2),
        Err(AttnError::DimMismatch)
    );
    // Zero heads.
    assert_eq!(
        grouped_attention(&q, &k, &v, 2, 2, 0, 1),
        Err(AttnError::DimMismatch)
    );
    // head_dim zero.
    assert_eq!(
        grouped_attention(&q, &k, &v, 2, 0, 2, 1),
        Err(AttnError::DimMismatch)
    );
    let err = dispatch_grouped_attention(&q, &k, &v, 2, 2, 3, 2, Policy::Auto).unwrap_err();
    assert_eq!(err.code, "NOVA2005");
}

#[test]
fn grouped_attention_forced_simd_is_refused() {
    let q = [0.0f32; 8];
    let k = [0.0f32; 4];
    let v = [0.0f32; 4];
    for policy in [Policy::ForceSse2, Policy::ForceAvx2] {
        assert_eq!(
            dispatch_scaled_dot_product(&[0.0f32; 4], &[0.0f32; 4], &[0.0f32; 4], 2, 2, policy)
                .unwrap_err()
                .code,
            KERNEL_NOT_FOUND
        );
        assert_eq!(
            dispatch_grouped_attention(&q, &k, &v, 1, 2, 2, 1, policy)
                .unwrap_err()
                .code,
            KERNEL_NOT_FOUND
        );
    }
}

#[test]
fn empty_slices_are_empty_results() {
    assert_eq!(
        scaled_dot_product(&[], &[], &[], 0, 2).unwrap(),
        Vec::<f32>::new()
    );
    assert_eq!(
        grouped_attention(&[], &[], &[], 0, 2, 2, 1).unwrap(),
        Vec::<f32>::new()
    );
    assert_eq!(causal_mask(0).unwrap(), Vec::<f32>::new());
}

#[test]
fn deterministic_same_input_same_output() {
    let a = scaled_dot_product(&Q, &K, &V, 2, 4).unwrap();
    let b = scaled_dot_product(&Q, &K, &V, 2, 4).unwrap();
    assert_eq!(a, b);
    let a = grouped_attention(&[1.0f32; 8], &[0.5f32; 4], &[0.25f32; 4], 2, 2, 2, 1).unwrap();
    let b = grouped_attention(&[1.0f32; 8], &[0.5f32; 4], &[0.25f32; 4], 2, 2, 2, 1).unwrap();
    assert_eq!(a, b);
}
