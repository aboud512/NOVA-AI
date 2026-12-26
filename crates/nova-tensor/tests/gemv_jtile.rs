//! E-1 — the blocked-column AVX2+F16C GEMV is bitwise identical to the
//! reference chains on every shape, including shapes that cross the new
//! `GEMV_J_TILE` (32-column) group boundary.
//!
//! The project rule for kernel changes: equivalence is byte-level
//! (`to_bits()`), never "close enough". This suite pins the exact contract
//! ADR-0032 §3.3 established for the F16 kernels — one F32 accumulator per
//! output lane, `k` ascending, mul and add separate, no FMA — against the
//! widened inner loop in `avx2_f16.rs`, so a future regression that alters
//! the reduction order fails here even when the host's `Auto` tier would
//! serve the call.

use nova_tensor::f16_scalar::{scalar_f16_gemv_accumulate_f32, scalar_f16_gemv_f32};
use nova_tensor::dispatch::{dispatch_f16_gemv_accumulate_f32, Policy};
use nova_tensor::{avx2_f16c_gemv_f32, f16c_available};

/// Deterministic finite weights (same generator family as `f16_dispatch.rs`).
fn f16_weights(k: usize, n: usize) -> Vec<u16> {
    (0..(k * n))
        .map(|index| 0x3000u16.wrapping_add(((index.wrapping_mul(37)) % 0x0800) as u16))
        .collect()
}

fn f32_activations(count: usize) -> Vec<f32> {
    (0..count).map(|i| (i as f32) * 0.13 - 7.0).collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Shapes chosen to hit every region of the widened kernel: pure 32-groups,
/// groups plus an 8-block remainder, groups plus a scalar tail (< 8), and
/// k deep enough that the extra accumulators actually pipeline.
fn shapes() -> &'static [(usize, usize)] {
    &[
        (1, 1),         // all-scalar tail
        (8, 8),         // single 8-block, no group
        (64, 32),       // exactly one 32-group
        (100, 96),      // two groups + 8-blocks
        (256, 40),      // one group + one 8-block
        (512, 39),      // one group + tail straddling 8-block and scalar
        (1024, 33),     // group + scalar tail of 1
        (300, 130),     // four groups + remainder blocks
        (2048, 64),     // deep k, L2-exceeding weight stream
    ]
}

#[test]
fn gemv_blocked_columns_match_the_scalar_reference_bitwise() {
    if !(nova_tensor::avx2_available() && f16c_available()) {
        eprintln!("host lacks AVX2+F16C; the level is still compile-checked");
        return;
    }
    for &(k, n) in shapes() {
        let x = f32_activations(k);
        let weights = f16_weights(k, n);

        let mut reference = vec![0.0f32; n];
        scalar_f16_gemv_f32(&x, &weights, &mut reference, k, n).expect("scalar GEMV");

        let mut y = vec![0.0f32; n];
        avx2_f16c_gemv_f32(&x, &weights, &mut y, k, n).expect("AVX2+F16C GEMV");
        assert_eq!(
            bits(&y),
            bits(&reference),
            "shape k={k} n={n}: the 32-column-group GEMV diverges from the \
             F-3 scalar reference bitwise"
        );
    }
}

/// Accumulate mode carries the same guarantee, and pre-seeded `y` must be
/// included in each lane's chain start exactly like the scalar path.
#[test]
fn gemv_accumulate_matches_and_stays_tiled_composable() {
    if !(nova_tensor::avx2_available() && f16c_available()) {
        eprintln!("host lacks AVX2+F16C; the level is still compile-checked");
        return;
    }
    for &(k, n) in shapes() {
        let x = f32_activations(k);
        let weights = f16_weights(k, n);

        // Pre-seeded accumulator state, deterministic and nonzero.
        let seed: Vec<f32> = (0..n).map(|j| (j as f32) * 0.07 + 0.5).collect();

        let mut ref_acc = seed.clone();
        scalar_f16_gemv_accumulate_f32(&x, &weights, &mut ref_acc, k, n)
            .expect("scalar accumulate");

        let mut simd_acc = seed.clone();
        dispatch_f16_gemv_accumulate_f32(&x, &weights, &mut simd_acc, k, n, Policy::Auto)
            .expect("AVX2+F16C accumulate");
        assert_eq!(
            bits(&simd_acc),
            bits(&ref_acc),
            "shape k={k} n={n}: accumulate-mode GEMV diverges bitwise"
        );

        // K-tiling composition: splitting k into ascending tiles through the
        // accumulate entry must reproduce the full-call bits exactly (the
        // engine's resident-weight tile loop relies on this).
        let tile = (k / 3).max(1);
        let mut tiled = vec![0.0f32; n];
        let mut off = 0usize;
        while off < k {
            let len = tile.min(k - off);
            dispatch_f16_gemv_accumulate_f32(
                &x[off..off + len],
                &weights[off * n..off * n + len * n],
                &mut tiled,
                len,
                n,
                Policy::Auto,
            )
            .expect("tiled accumulate");
            off += len;
        }
        let mut full = vec![0.0f32; n];
        avx2_f16c_gemv_f32(&x, &weights, &mut full, k, n).expect("full gemv");
        assert_eq!(
            bits(&tiled),
            bits(&full),
            "shape k={k} n={n}: ascending-K tiling through the widened kernel \
             must remain bitwise equal to the full call"
        );
    }
}
