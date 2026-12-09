//! F-7 — SSE2 kernels for F16-resident weights with F32 accumulation.
//!
//! Level (iii) of ADR-0032 §3.3: an SSE2-only host has neither AVX2 nor
//! F16C, so the eight-way AVX2 decode is unavailable. This module decodes the
//! four binary16 weights of a lane group with the exact scalar `F16::to_f32`
//! logic into a stack array and then runs the identical lane-wise SSE2
//! `mul`/`add` sequence. The result is **bitwise identical** to the F16C and
//! AVX2 levels and to the F-3 scalar reference — only the decode differs.
//!
//! The operand layout, the ascending-`k` single-accumulator contract, the
//! no-FMA rule and the `n % 4` scalar tail mirror [`crate::avx2_f16`] and
//! [`crate::sse2`].
//!
//! # Safety boundary
//!
//! Authorised by ADR-0032 §3.4, like [`crate::avx2_f16`]. Every public entry
//! point checks `sse2_available()` before any `unsafe` block runs.

use crate::dtype::F16;
use crate::simd::sse2_available;
use std::arch::x86_64::*;

/// Why an SSE2 F16 kernel could not run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Sse2F16Error {
    /// The host does not report SSE2 support.
    Unavailable,
    /// A buffer is shorter than the requested dimensions require.
    LengthMismatch,
    /// A dimension product overflowed `usize`.
    DimensionOverflow,
}

impl std::fmt::Display for Sse2F16Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Sse2F16Error::Unavailable => {
                write!(f, "sse2_f16: the host does not report SSE2 support")
            }
            Sse2F16Error::LengthMismatch => {
                write!(f, "sse2_f16: buffer too small for the requested dimensions")
            }
            Sse2F16Error::DimensionOverflow => {
                write!(f, "sse2_f16: the requested dimensions overflow usize")
            }
        }
    }
}

impl std::error::Error for Sse2F16Error {}

/// Decode one binary16 bit pattern with the exact `F16::to_f32` logic.
#[inline]
fn decode_f16(bits: u16) -> f32 {
    F16(bits.to_le_bytes()).to_f32()
}

/// SSE2 GEMV (`m == 1`): `y[j] = Σ_k x[k] * decode(b_f16[k, j])`.
///
/// `k` ascending per output lane, no FMA, `n % 4` tail scalar.
pub fn sse2_f16_gemv_f32(
    x: &[f32],
    b_f16: &[u16],
    y: &mut [f32],
    k: usize,
    n: usize,
) -> Result<(), Sse2F16Error> {
    sse2_f16_gemv_mode(x, b_f16, y, k, n, false)
}

/// The same SSE2 GEMV in accumulate mode: adds into the existing `y`.
pub fn sse2_f16_gemv_accumulate_f32(
    x: &[f32],
    b_f16: &[u16],
    y: &mut [f32],
    k: usize,
    n: usize,
) -> Result<(), Sse2F16Error> {
    sse2_f16_gemv_mode(x, b_f16, y, k, n, true)
}

fn sse2_f16_gemv_mode(
    x: &[f32],
    b_f16: &[u16],
    y: &mut [f32],
    k: usize,
    n: usize,
    accumulate: bool,
) -> Result<(), Sse2F16Error> {
    if !sse2_available() {
        return Err(Sse2F16Error::Unavailable);
    }
    let weight_elements = k
        .checked_mul(n)
        .ok_or(Sse2F16Error::DimensionOverflow)?;
    if x.len() < k || b_f16.len() < weight_elements || y.len() < n {
        return Err(Sse2F16Error::LengthMismatch);
    }
    // SAFETY: availability checked above; every index is bounded by the
    // validated element counts; `loadu`/`storeu` accept unaligned addresses.
    unsafe { gemv_row(x, b_f16, y, k, n, accumulate) };
    Ok(())
}

/// SSE2 GEMM on `[k, n]` row-major F16 B: `C[i, j] = Σ_k A[i, k] *
/// decode(B[k, j])`. Rows are independent; each output element owns one
/// accumulator.
pub fn sse2_f16_gemm_f32(
    a: &[f32],
    b_f16: &[u16],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), Sse2F16Error> {
    if !sse2_available() {
        return Err(Sse2F16Error::Unavailable);
    }
    let activation_elements = m
        .checked_mul(k)
        .ok_or(Sse2F16Error::DimensionOverflow)?;
    let weight_elements = k
        .checked_mul(n)
        .ok_or(Sse2F16Error::DimensionOverflow)?;
    let output_elements = m
        .checked_mul(n)
        .ok_or(Sse2F16Error::DimensionOverflow)?;
    if a.len() < activation_elements
        || b_f16.len() < weight_elements
        || c.len() < output_elements
    {
        return Err(Sse2F16Error::LengthMismatch);
    }
    // SAFETY: availability checked above; pointer arithmetic stays in bounds
    // by the loop construction; `loadu`/`storeu` accept unaligned addresses.
    unsafe { gemm_rows(a, b_f16, c, m, k, n) };
    Ok(())
}

/// Row-wise SSE2 kernel — one row of A times `[k, n]` F16 B.
#[target_feature(enable = "sse2")]
unsafe fn gemm_rows(a: &[f32], b_f16: &[u16], c: &mut [f32], m: usize, k: usize, n: usize) {
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        gemv_row(a_row, b_f16, c_row, k, n, false);
    }
}

/// The single-row SSE2 kernel used by both GEMM (per row) and GEMV.
#[target_feature(enable = "sse2")]
unsafe fn gemv_row(x: &[f32], b_f16: &[u16], y: &mut [f32], k: usize, n: usize, accumulate: bool) {
    let mut j0 = 0;
    while j0 + 4 <= n {
        let mut acc = if accumulate { _mm_loadu_ps(y.as_ptr().add(j0)) } else { _mm_setzero_ps() };
        for kk in 0..k {
            let a_bcast = _mm_set1_ps(x[kk]);
            // Exact scalar decode of the four weights into a stack array.
            let mut weights = [0.0f32; 4];
            for lane in 0..4 {
                weights[lane] = decode_f16(b_f16[kk * n + j0 + lane]);
            }
            let weights = _mm_loadu_ps(weights.as_ptr());
            acc = _mm_add_ps(acc, _mm_mul_ps(a_bcast, weights));
        }
        _mm_storeu_ps(y.as_mut_ptr().add(j0), acc);
        j0 += 4;
    }
    // Tail: fewer than 4 outputs left — scalar, lane-for-lane.
    for j in j0..n {
        let mut acc = if accumulate { y[j] } else { 0.0f32 };
        for kk in 0..k {
            acc += x[kk] * decode_f16(b_f16[kk * n + j]);
        }
        y[j] = acc;
    }
}
