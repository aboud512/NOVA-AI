//! C5 — safe runtime dispatch for INT8-symmetric GEMV/GEMM.
//!
//! AVX2 is used only after a runtime feature check; every call has a Scalar
//! fallback, so the same binary runs on AVX2 and on older CPUs. This module
//! contains no `unsafe`: the kernels live in `avx2.rs`, where the unsafe
//! boundary is already confined and documented. Future ARM NEON kernels can
//! be added here as another dispatch arm without touching callers.

#![forbid(unsafe_code)]

use crate::avx2;
use crate::dispatch::{Policy, Tier};
use crate::int8_scalar::{
    scalar_int8_sym_gemv_f32, scalar_int8_sym_gemm_f32, ScalarInt8SymError,
};
use crate::simd::avx2_available;

fn validate(
    a_len: usize,
    b_len: usize,
    scale_len: usize,
    out_len: usize,
    expected_a: usize,
    expected_b: usize,
    expected_out: usize,
    k: usize,
    scales: &[f32],
) -> Result<(), ScalarInt8SymError> {
    if a_len < expected_a || b_len < expected_b || scale_len < k || out_len < expected_out {
        return Err(ScalarInt8SymError::BufferTooSmall);
    }
    for scale in scales.iter().take(k) {
        if !scale.is_finite() || *scale <= 0.0 {
            return Err(ScalarInt8SymError::BadScale);
        }
    }
    Ok(())
}

fn use_avx2(policy: Policy) -> Result<bool, ScalarInt8SymError> {
    match policy {
        Policy::ForceScalar => Ok(false),
        Policy::ForceAvx2 if !avx2_available() => Err(ScalarInt8SymError::Unavailable),
        Policy::ForceSse2 | Policy::ForceAvx512f => Ok(false), // Scalar fallback
        _ => Ok(avx2_available()),
    }
}

/// Dispatch INT8 GEMV. Returns the tier actually used.
pub fn dispatch_int8_sym_gemv_f32(
    x: &[f32],
    b_i8: &[i8],
    b_scale: &[f32],
    y: &mut [f32],
    k: usize,
    n: usize,
    policy: Policy,
) -> Result<Tier, ScalarInt8SymError> {
    let weight_elements = k
        .checked_mul(n)
        .ok_or(ScalarInt8SymError::DimensionOverflow)?;
    validate(
        x.len(),
        b_i8.len(),
        b_scale.len(),
        y.len(),
        k,
        weight_elements,
        n,
        k,
        b_scale,
    )?;
    if use_avx2(policy)? {
        avx2::avx2_int8_sym_gemv_f32(x, b_i8, b_scale, y, k, n).map_err(|error| match error {
            avx2::Avx2Error::Unavailable => ScalarInt8SymError::Unavailable,
            _ => ScalarInt8SymError::BufferTooSmall,
        })?;
        Ok(Tier::Avx2)
    } else {
        scalar_int8_sym_gemv_f32(x, b_i8, b_scale, y, k, n)?;
        Ok(Tier::Scalar)
    }
}

/// Dispatch INT8 GEMM. Returns the tier actually used.
pub fn dispatch_int8_sym_gemm_f32(
    a: &[f32],
    b_i8: &[i8],
    b_scale: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    policy: Policy,
) -> Result<Tier, ScalarInt8SymError> {
    let activation_elements = m
        .checked_mul(k)
        .ok_or(ScalarInt8SymError::DimensionOverflow)?;
    let weight_elements = k
        .checked_mul(n)
        .ok_or(ScalarInt8SymError::DimensionOverflow)?;
    let output_elements = m
        .checked_mul(n)
        .ok_or(ScalarInt8SymError::DimensionOverflow)?;
    validate(
        a.len(),
        b_i8.len(),
        b_scale.len(),
        c.len(),
        activation_elements,
        weight_elements,
        output_elements,
        k,
        b_scale,
    )?;
    if use_avx2(policy)? {
        avx2::avx2_int8_sym_gemm_f32(a, b_i8, b_scale, c, m, k, n).map_err(|error| match error {
            avx2::Avx2Error::Unavailable => ScalarInt8SymError::Unavailable,
            _ => ScalarInt8SymError::BufferTooSmall,
        })?;
        Ok(Tier::Avx2)
    } else {
        scalar_int8_sym_gemm_f32(a, b_i8, b_scale, c, m, k, n)?;
        Ok(Tier::Scalar)
    }
}
