//! R-3-B / R-3-B-FIX-001 test suite — `dispatch_rms_norm_into` / `RmsNormScratch`.
//!
//! Pins the properties R-3-A/R-3-B rely on:
//!
//! 1. **Bitwise equivalence** — `dispatch_rms_norm_into` produces exactly
//!    the same bytes as `dispatch_rms_norm` on the same input (same
//!    arithmetic sequence, same kernels, same tier selection; helper
//!    buffers are reused).
//! 2. **No temporary vectors** — the output is written directly into the
//!    caller's buffer: its capacity and pointer are stable across calls.
//! 3. **Capacity growth semantics** — growth happens only when needed, and
//!    shrinks never deallocate.
//! 4. **Dirty-buffer safety** — previously-written output elements are
//!    fully overwritten; no result depends on stale data.
//!
//! Nothing in `src/` was changed to make this test pass; it is a black-box
//! verification of the public API.

use nova_tensor::{dispatch_rms_norm, dispatch_rms_norm_into, Policy, RmsNormScratch};

fn sample_x(rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols).map(|i| ((i as f32) * 0.37 - 40.0).sin()).collect()
}

fn sample_scale(cols: usize) -> Vec<f32> {
    (0..cols).map(|i| 1.0 + (i as f32) * 0.013).collect()
}

/// A wider sweep: positive/negative, near-zero and large-magnitude inputs.
fn wide_sweep_x(rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|i| match i % 5 {
            0 => (i as f32) * 1e-6 - 1e-3,
            1 => -((i as f32) * 13.7 + 1.0),
            2 => (i as f32) * 61.3,
            3 => 1.0 / (1.0 + i as f32 * 0.01),
            _ => -1.0 / (1.0 + i as f32 * 0.02),
        })
        .collect()
}

#[test]
fn into_variant_is_bitwise_identical_to_reference() {
    for &(rows, cols) in &[(1usize, 1536usize), (1, 64), (2, 256), (1, 8960), (4, 512)] {
        let x = sample_x(rows, cols);
        let scale = sample_scale(cols);
        let eps = 1e-6f32;
        let (reference, ref_tier) =
            dispatch_rms_norm(&x, rows, cols, &scale, eps, Policy::Auto).expect("reference norm");

        let mut scratch = RmsNormScratch::new();
        let mut out = Vec::new();
        let into_tier =
            dispatch_rms_norm_into(&x, rows, cols, &scale, eps, Policy::Auto, &mut scratch, &mut out)
                .expect("into norm");

        assert_eq!(reference.len(), out.len());
        assert_eq!(ref_tier, into_tier, "tier selection must match");
        for (i, (a, b)) in reference.iter().zip(out.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "element {i} differs in bits");
        }
    }
}

#[test]
fn into_variant_is_bitwise_identical_over_wide_value_sweep() {
    for &(rows, cols) in &[(1usize, 1536usize), (2, 128)] {
        let x = wide_sweep_x(rows, cols);
        let scale = sample_scale(cols);
        let (reference, _) =
            dispatch_rms_norm(&x, rows, cols, &scale, 1e-6, Policy::Auto).expect("reference");
        let mut scratch = RmsNormScratch::new();
        let mut out = Vec::new();
        dispatch_rms_norm_into(&x, rows, cols, &scale, 1e-6, Policy::Auto, &mut scratch, &mut out)
            .expect("into");
        for (i, (a, b)) in reference.iter().zip(out.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "wide sweep element {i} differs");
        }
    }
}

#[test]
fn into_variant_is_bitwise_identical_to_reference_forced_scalar() {
    let rows = 1usize;
    let cols = 1536usize;
    let x = sample_x(rows, cols);
    let scale = sample_scale(cols);
    let (reference, _) =
        dispatch_rms_norm(&x, rows, cols, &scale, 1e-6, Policy::ForceScalar).expect("reference");
    let mut scratch = RmsNormScratch::new();
    let mut out = Vec::new();
    dispatch_rms_norm_into(&x, rows, cols, &scale, 1e-6, Policy::ForceScalar, &mut scratch, &mut out)
        .expect("into");
    for (i, (a, b)) in reference.iter().zip(out.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "element {i} differs in bits");
    }
}

#[test]
fn broadcast_workspace_keeps_capacity_across_calls() {
    let rows = 1usize;
    let cols = 1536usize;
    let x = sample_x(rows, cols);
    let scale = sample_scale(cols);
    let mut scratch = RmsNormScratch::new();
    let mut out = Vec::new();

    dispatch_rms_norm_into(&x, rows, cols, &scale, 1e-6, Policy::Auto, &mut scratch, &mut out)
        .expect("first call");
    let after_first = scratch.capacity();
    assert!(after_first >= 2 * rows * cols, "broadcast buffers fill on first use");

    for _ in 0..8 {
        dispatch_rms_norm_into(&x, rows, cols, &scale, 1e-6, Policy::Auto, &mut scratch, &mut out)
            .expect("repeat call");
    }
    assert_eq!(
        scratch.capacity(),
        after_first,
        "repeated calls must not grow the broadcast workspace"
    );
}

/// Test A — same shape repeated calls: the output buffer's capacity and
/// pointer must be stable, proving no temporary `Vec` replaces it.
#[test]
fn out_buffer_capacity_and_address_are_stable_across_calls() {
    let rows = 1usize;
    let cols = 1536usize;
    let x = sample_x(rows, cols);
    let scale = sample_scale(cols);
    let mut scratch = RmsNormScratch::new();
    let mut out: Vec<f32> = Vec::with_capacity(cols + 512); // extra headroom on purpose
    let capacity_before = out.capacity();

    dispatch_rms_norm_into(&x, rows, cols, &scale, 1e-6, Policy::Auto, &mut scratch, &mut out)
        .expect("first call");
    assert_eq!(out.capacity(), capacity_before, "same-shape calls must not replace the buffer");
    let ptr_after_first = out.as_ptr();

    for _ in 0..4 {
        dispatch_rms_norm_into(&x, rows, cols, &scale, 1e-6, Policy::Auto, &mut scratch, &mut out)
            .expect("repeat call");
        assert_eq!(out.capacity(), capacity_before);
        assert_eq!(out.as_ptr(), ptr_after_first, "output buffer must not be swapped out");
    }
}

/// Test B — larger output shape: capacity grows on demand, then stabilises.
#[test]
fn out_buffer_grows_when_required_and_then_stabilises() {
    let cols = 1536usize;
    let small = sample_x(1, 64);
    let large = sample_x(1, cols);
    let scale_small = sample_scale(64);
    let scale_large = sample_scale(cols);
    let mut scratch = RmsNormScratch::new();
    let mut out = Vec::new(); // starts empty

    dispatch_rms_norm_into(&small, 1, 64, &scale_small, 1e-6, Policy::Auto, &mut scratch, &mut out)
        .expect("small call");
    let small_capacity = out.capacity();
    assert!(small_capacity >= 64);

    dispatch_rms_norm_into(&large, 1, cols, &scale_large, 1e-6, Policy::Auto, &mut scratch, &mut out)
        .expect("large call");
    let large_capacity = out.capacity();
    assert!(large_capacity >= cols, "output must grow for the larger shape");
    assert_eq!(out.len(), cols);

    dispatch_rms_norm_into(&large, 1, cols, &scale_large, 1e-6, Policy::Auto, &mut scratch, &mut out)
        .expect("repeat large call");
    assert_eq!(out.capacity(), large_capacity, "repeated same-shape call must not grow further");
}

/// Test C — smaller output shape: length shrinks correctly, capacity is kept.
#[test]
fn out_buffer_shrinks_in_length_but_keeps_capacity() {
    let mut scratch = RmsNormScratch::new();
    let large = sample_x(2, 1536);
    let scale_large = sample_scale(1536);
    let mut out = Vec::with_capacity(4096);

    dispatch_rms_norm_into(&large, 2, 1536, &scale_large, 1e-6, Policy::Auto, &mut scratch, &mut out)
        .expect("large call");
    let large_capacity = out.capacity();
    assert_eq!(out.len(), 2 * 1536);

    let small = sample_x(1, 128);
    let scale_small = sample_scale(128);
    dispatch_rms_norm_into(&small, 1, 128, &scale_small, 1e-6, Policy::Auto, &mut scratch, &mut out)
        .expect("small call");
    assert_eq!(out.len(), 128, "length must reflect the smaller shape");
    assert_eq!(out.capacity(), large_capacity, "capacity must not shrink");
    // No stale tail data may leak into the result:
    let (reference, _) =
        dispatch_rms_norm(&small, 1, 128, &scale_small, 1e-6, Policy::Auto).expect("reference");
    for (i, (a, b)) in reference.iter().zip(out.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "shrink element {i} differs");
    }
}

/// Test D — dirty buffer: sentinel garbage is fully overwritten.
#[test]
fn dirty_out_buffer_is_fully_overwritten() {
    let rows = 2usize;
    let cols = 512usize;
    let x = sample_x(rows, cols);
    let scale = sample_scale(cols);
    let mut scratch = RmsNormScratch::new();
    let mut out = vec![1234.5678f32; rows * cols];
    dispatch_rms_norm_into(&x, rows, cols, &scale, 1e-6, Policy::Auto, &mut scratch, &mut out)
        .expect("into");
    assert_eq!(out.len(), rows * cols);
    assert!(out.iter().all(|&v| v != 1234.5678 && v.is_finite()));
    let (reference, _) =
        dispatch_rms_norm(&x, rows, cols, &scale, 1e-6, Policy::Auto).expect("reference");
    for (i, (a, b)) in reference.iter().zip(out.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "dirty element {i} differs");
    }
}

/// Test E — boundary/error behaviour is unchanged vs the reference.
#[test]
fn invalid_shapes_error_exactly_like_the_reference() {
    let x = sample_x(1, 64);
    let scale = sample_scale(64);
    let mut scratch = RmsNormScratch::new();
    let mut out = Vec::new();

    let into_err = dispatch_rms_norm_into(&x, 0, 64, &scale, 1e-6, Policy::Auto, &mut scratch, &mut out)
        .expect_err("zero rows must be refused");
    let ref_err = dispatch_rms_norm(&x, 0, 64, &scale, 1e-6, Policy::Auto)
        .expect_err("zero rows must be refused by the reference too");
    assert_eq!(into_err.code, ref_err.code);

    let into_err = dispatch_rms_norm_into(&x, 1, 64, &scale, 0.0, Policy::Auto, &mut scratch, &mut out)
        .expect_err("zero epsilon must be refused");
    let ref_err = dispatch_rms_norm(&x, 1, 64, &scale, 0.0, Policy::Auto)
        .expect_err("zero epsilon must be refused by the reference too");
    assert_eq!(into_err.code, ref_err.code);
}

#[test]
fn out_buffer_receives_full_result_every_call() {
    let rows = 2usize;
    let cols = 128usize;
    let x = sample_x(rows, cols);
    let scale = sample_scale(cols);
    let mut scratch = RmsNormScratch::new();
    let mut out = vec![999.0f32; 8]; // pre-existing garbage must be fully replaced
    dispatch_rms_norm_into(&x, rows, cols, &scale, 1e-6, Policy::Auto, &mut scratch, &mut out)
        .expect("into norm");
    assert_eq!(out.len(), rows * cols);
    assert!(out.iter().all(|&v| v.is_finite()));
    let first = out.clone();
    dispatch_rms_norm_into(&x, rows, cols, &scale, 1e-6, Policy::Auto, &mut scratch, &mut out)
        .expect("second call");
    for (a, b) in first.iter().zip(out.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}
