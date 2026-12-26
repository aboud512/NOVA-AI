//! F-6 — AVX2 / F16C kernels for F16-resident weights with F32 accumulation.
//!
//! This is the vectorised half of ADR-0032 §3.3. The operand is the same
//! R-1 `[k, n]` row-major weight the F-3 scalar reference consumes, carried
//! as raw binary16 bit patterns (`&[u16]`); the activation and the output are
//! `f32`. Every output element is produced by **one** F32 accumulator over
//! ascending `k`, one multiply and one add per step, **no FMA** — bitwise
//! identical to [`crate::f16_scalar`], lane for lane.
//!
//! # The two levels in this file
//!
//! * [`avx2_f16c_gemm_f32`] / [`avx2_f16c_gemv_f32`] — level (i): AVX2 **and**
//!   F16C. Eight binary16 weights (16 bytes) are loaded with `loadu_si128`
//!   and decoded to eight `f32` lanes with `_mm256_cvtph_ps` in one step.
//! * [`avx2_f16_gemm_f32`] / [`avx2_f16_gemv_f32`] — level (ii): AVX2 without
//!   F16C. The same eight weights are decoded with the exact scalar
//!   `F16::to_f32` logic into a stack array and loaded with `loadu_ps`; the
//!   arithmetic is the identical AVX2 lane-wise `mul`/`add` sequence.
//!
//! Both levels produce the same bits; only the decode differs. The tails
//! (`n % 8`) are scalar per lane, exactly as in [`crate::avx2`].
//!
//! # Safety boundary
//!
//! This is one of the two modules (`avx2_f16.rs`, `sse2_f16.rs`) authorised
//! by ADR-0032 §3.4 to carry `unsafe`. Every public entry point checks CPU
//! availability **before** any `unsafe` block runs, so a host without the
//! required feature always sees [`Avx2F16Error::Unavailable`]. No `unsafe`
//! exists anywhere else in the crate (`tests/unsafe_boundary.rs`).

use crate::dtype::F16;
use crate::simd::{avx2_available, f16c_available};
use std::arch::x86_64::*;

/// Why an AVX2 F16 kernel could not run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Avx2F16Error {
    /// The host does not report the required CPU feature.
    Unavailable,
    /// A buffer is shorter than the requested dimensions require.
    LengthMismatch,
    /// A dimension product overflowed `usize`.
    DimensionOverflow,
}

impl std::fmt::Display for Avx2F16Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Avx2F16Error::Unavailable => {
                write!(f, "avx2_f16: the host does not report the required CPU feature")
            }
            Avx2F16Error::LengthMismatch => {
                write!(f, "avx2_f16: buffer too small for the requested dimensions")
            }
            Avx2F16Error::DimensionOverflow => {
                write!(f, "avx2_f16: the requested dimensions overflow usize")
            }
        }
    }
}

impl std::error::Error for Avx2F16Error {}

/// Decode one binary16 bit pattern with the exact `F16::to_f32` logic.
#[inline]
fn decode_f16(bits: u16) -> f32 {
    F16(bits.to_le_bytes()).to_f32()
}

/// AVX2 + F16C GEMV (`m == 1`): `y[j] = Σ_k x[k] * decode(b_f16[k, j])`.
///
/// Requires AVX2 **and** F16C; refuses with [`Avx2F16Error::Unavailable`]
/// otherwise. `k` ascending per output lane, no FMA, `n % 8` tail scalar.
pub fn avx2_f16c_gemv_f32(
    x: &[f32],
    b_f16: &[u16],
    y: &mut [f32],
    k: usize,
    n: usize,
) -> Result<(), Avx2F16Error> {
    avx2_f16c_gemv_mode(x, b_f16, y, k, n, false)
}

/// The same AVX2+F16C GEMV in accumulate mode: adds into the existing `y`.
pub fn avx2_f16c_gemv_accumulate_f32(
    x: &[f32],
    b_f16: &[u16],
    y: &mut [f32],
    k: usize,
    n: usize,
) -> Result<(), Avx2F16Error> {
    avx2_f16c_gemv_mode(x, b_f16, y, k, n, true)
}

fn avx2_f16c_gemv_mode(
    x: &[f32],
    b_f16: &[u16],
    y: &mut [f32],
    k: usize,
    n: usize,
    accumulate: bool,
) -> Result<(), Avx2F16Error> {
    if !(avx2_available() && f16c_available()) {
        return Err(Avx2F16Error::Unavailable);
    }
    let weight_elements = k
        .checked_mul(n)
        .ok_or(Avx2F16Error::DimensionOverflow)?;
    if x.len() < k || b_f16.len() < weight_elements || y.len() < n {
        return Err(Avx2F16Error::LengthMismatch);
    }
    // SAFETY: availability checked above; every index is bounded by the
    // validated element counts; `loadu`/`storeu` accept unaligned addresses.
    unsafe { gemv_row_f16c(x, b_f16, y, k, n, accumulate) };
    Ok(())
}

/// AVX2 + F16C GEMM on `[k, n]` row-major F16 B: `C[i, j] = Σ_k A[i, k] *
/// decode(B[k, j])`. Rows are independent; each output element owns one
/// accumulator. Same contract as [`avx2_f16c_gemv_f32`].
pub fn avx2_f16c_gemm_f32(
    a: &[f32],
    b_f16: &[u16],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), Avx2F16Error> {
    if !(avx2_available() && f16c_available()) {
        return Err(Avx2F16Error::Unavailable);
    }
    let activation_elements = m
        .checked_mul(k)
        .ok_or(Avx2F16Error::DimensionOverflow)?;
    let weight_elements = k
        .checked_mul(n)
        .ok_or(Avx2F16Error::DimensionOverflow)?;
    let output_elements = m
        .checked_mul(n)
        .ok_or(Avx2F16Error::DimensionOverflow)?;
    if a.len() < activation_elements
        || b_f16.len() < weight_elements
        || c.len() < output_elements
    {
        return Err(Avx2F16Error::LengthMismatch);
    }
    // SAFETY: availability checked above; pointer arithmetic stays in bounds
    // by the loop construction; `loadu`/`storeu` accept unaligned addresses.
    unsafe { gemm_rows_f16c(a, b_f16, c, m, k, n) };
    Ok(())
}

/// AVX2 (no F16C) GEMV: the same lane-wise arithmetic, with the eight weights
/// decoded by the exact scalar `F16::to_f32` logic into a stack array.
pub fn avx2_f16_gemv_f32(
    x: &[f32],
    b_f16: &[u16],
    y: &mut [f32],
    k: usize,
    n: usize,
) -> Result<(), Avx2F16Error> {
    avx2_f16_gemv_mode(x, b_f16, y, k, n, false)
}

/// The same AVX2 (scalar-decode) GEMV in accumulate mode.
pub fn avx2_f16_gemv_accumulate_f32(
    x: &[f32],
    b_f16: &[u16],
    y: &mut [f32],
    k: usize,
    n: usize,
) -> Result<(), Avx2F16Error> {
    avx2_f16_gemv_mode(x, b_f16, y, k, n, true)
}

fn avx2_f16_gemv_mode(
    x: &[f32],
    b_f16: &[u16],
    y: &mut [f32],
    k: usize,
    n: usize,
    accumulate: bool,
) -> Result<(), Avx2F16Error> {
    if !avx2_available() {
        return Err(Avx2F16Error::Unavailable);
    }
    let weight_elements = k
        .checked_mul(n)
        .ok_or(Avx2F16Error::DimensionOverflow)?;
    if x.len() < k || b_f16.len() < weight_elements || y.len() < n {
        return Err(Avx2F16Error::LengthMismatch);
    }
    // SAFETY: availability checked above; every index is bounded by the
    // validated element counts; `loadu`/`storeu` accept unaligned addresses.
    unsafe { gemv_row_f16_scalar_decode(x, b_f16, y, k, n, accumulate) };
    Ok(())
}

/// AVX2 (no F16C) GEMM: see [`avx2_f16_gemv_f32`].
pub fn avx2_f16_gemm_f32(
    a: &[f32],
    b_f16: &[u16],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), Avx2F16Error> {
    if !avx2_available() {
        return Err(Avx2F16Error::Unavailable);
    }
    let activation_elements = m
        .checked_mul(k)
        .ok_or(Avx2F16Error::DimensionOverflow)?;
    let weight_elements = k
        .checked_mul(n)
        .ok_or(Avx2F16Error::DimensionOverflow)?;
    let output_elements = m
        .checked_mul(n)
        .ok_or(Avx2F16Error::DimensionOverflow)?;
    if a.len() < activation_elements
        || b_f16.len() < weight_elements
        || c.len() < output_elements
    {
        return Err(Avx2F16Error::LengthMismatch);
    }
    // SAFETY: availability checked above; pointer arithmetic stays in bounds
    // by the loop construction; `loadu`/`storeu` accept unaligned addresses.
    unsafe { gemm_rows_f16_scalar_decode(a, b_f16, c, m, k, n) };
    Ok(())
}

/// Row-wise F16C kernel — one row of A times `[k, n]` F16 B.
#[target_feature(enable = "avx2", enable = "f16c")]
unsafe fn gemm_rows_f16c(a: &[f32], b_f16: &[u16], c: &mut [f32], m: usize, k: usize, n: usize) {
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        gemv_row_f16c(a_row, b_f16, c_row, k, n, false);
    }
}

/// How many output columns one weight pass of the blocked GEMV covers.
///
/// The inner loop of [`gemv_row_f16c`] streams the whole `[k, n]` weight once
/// per group of `GEMV_J_TILE` columns with `k`-ascending F32 accumulation
/// (bitwise-safe). Widening this group adds independent accumulator chains —
/// more memory-level parallelism against the DRAM-latency-bound weight
/// stream — without changing any chain's addition sequence.
pub(crate) const GEMV_J_TILE: usize = 32;

/// The single-row F16C kernel used by both GEMM (per row) and GEMV.
///
/// Performance shape (E-1): the `[k, n]` weight is streamed **once** per
/// `GEMV_J_TILE`-column group instead of once per 8-column block. Within a
/// group, each `k` step decodes `GEMV_J_TILE / 8` independent vector
/// accumulators, so several 16-byte weight loads are in flight at once.
///
/// Bitwise contract (unchanged): every output element is still produced by
/// exactly **one** F32 accumulator over ascending `k`, one multiply and one
/// add per step, no FMA — the extra registers lengthen instruction-level
/// parallelism, never the reduction order. The result is bit-for-bit
/// identical to the previous 8-column-per-pass form and to
/// [`crate::f16_scalar`] on every tier.
#[target_feature(enable = "avx2", enable = "f16c")]
unsafe fn gemv_row_f16c(x: &[f32], b_f16: &[u16], y: &mut [f32], k: usize, n: usize, accumulate: bool) {
    let mut j0 = 0;
    while j0 + GEMV_J_TILE <= n {
        let mut acc0 = if accumulate { _mm256_loadu_ps(y.as_ptr().add(j0)) } else { _mm256_setzero_ps() };
        let mut acc1 = if accumulate { _mm256_loadu_ps(y.as_ptr().add(j0 + 8)) } else { _mm256_setzero_ps() };
        let mut acc2 = if accumulate { _mm256_loadu_ps(y.as_ptr().add(j0 + 16)) } else { _mm256_setzero_ps() };
        let mut acc3 = if accumulate { _mm256_loadu_ps(y.as_ptr().add(j0 + 24)) } else { _mm256_setzero_ps() };
        for kk in 0..k {
            // Broadcast the scalar activation for this k step to all 8 lanes.
            let a_bcast = _mm256_set1_ps(x[kk]);
            let base = b_f16.as_ptr().add(kk * n + j0);
            // Four adjacent binary16 groups (4 × 16 bytes) → four f32 vectors.
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(base as *const __m128i));
            let w1 = _mm256_cvtph_ps(_mm_loadu_si128(base.add(8) as *const __m128i));
            let w2 = _mm256_cvtph_ps(_mm_loadu_si128(base.add(16) as *const __m128i));
            let w3 = _mm256_cvtph_ps(_mm_loadu_si128(base.add(24) as *const __m128i));
            // Lane-wise mul then add — same rounding as scalar `acc += x * b`.
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(a_bcast, w0));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(a_bcast, w1));
            acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(a_bcast, w2));
            acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(a_bcast, w3));
        }
        _mm256_storeu_ps(y.as_mut_ptr().add(j0), acc0);
        _mm256_storeu_ps(y.as_mut_ptr().add(j0 + 8), acc1);
        _mm256_storeu_ps(y.as_mut_ptr().add(j0 + 16), acc2);
        _mm256_storeu_ps(y.as_mut_ptr().add(j0 + 24), acc3);
        j0 += GEMV_J_TILE;
    }
    // Remainder: fewer than GEMV_J_TILE outputs left — the original
    // 8-column-block path, unchanged.
    while j0 + 8 <= n {
        let mut acc = if accumulate { _mm256_loadu_ps(y.as_ptr().add(j0)) } else { _mm256_setzero_ps() };
        for kk in 0..k {
            let a_bcast = _mm256_set1_ps(x[kk]);
            let halfs = _mm_loadu_si128(b_f16.as_ptr().add(kk * n + j0) as *const __m128i);
            let weights = _mm256_cvtph_ps(halfs);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(a_bcast, weights));
        }
        _mm256_storeu_ps(y.as_mut_ptr().add(j0), acc);
        j0 += 8;
    }
    // Tail: fewer than 8 outputs left — scalar, lane-for-lane.
    for j in j0..n {
        let mut acc = if accumulate { y[j] } else { 0.0f32 };
        for kk in 0..k {
            acc += x[kk] * decode_f16(b_f16[kk * n + j]);
        }
        y[j] = acc;
    }
}

/// Row-wise AVX2 kernel with scalar F16 decode (level (ii)).
#[target_feature(enable = "avx2")]
unsafe fn gemm_rows_f16_scalar_decode(
    a: &[f32],
    b_f16: &[u16],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        gemv_row_f16_scalar_decode(a_row, b_f16, c_row, k, n, false);
    }
}

/// The single-row AVX2 kernel with scalar F16 decode.
#[target_feature(enable = "avx2")]
unsafe fn gemv_row_f16_scalar_decode(x: &[f32], b_f16: &[u16], y: &mut [f32], k: usize, n: usize, accumulate: bool) {
    let mut j0 = 0;
    while j0 + 8 <= n {
        let mut acc = if accumulate { _mm256_loadu_ps(y.as_ptr().add(j0)) } else { _mm256_setzero_ps() };
        for kk in 0..k {
            let a_bcast = _mm256_set1_ps(x[kk]);
            // Exact scalar decode of the eight weights into a stack array.
            let mut weights = [0.0f32; 8];
            for lane in 0..8 {
                weights[lane] = decode_f16(b_f16[kk * n + j0 + lane]);
            }
            let weights = _mm256_loadu_ps(weights.as_ptr());
            acc = _mm256_add_ps(acc, _mm256_mul_ps(a_bcast, weights));
        }
        _mm256_storeu_ps(y.as_mut_ptr().add(j0), acc);
        j0 += 8;
    }
    for j in j0..n {
        let mut acc = if accumulate { y[j] } else { 0.0f32 };
        for kk in 0..k {
            acc += x[kk] * decode_f16(b_f16[kk * n + j]);
        }
        y[j] = acc;
    }
}
