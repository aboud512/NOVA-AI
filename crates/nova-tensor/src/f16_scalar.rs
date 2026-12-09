//! F-3 — scalar reference kernels for F16-resident weights with F32
//! accumulation.
//!
//! This is the **numerical reference** of ADR-0032: the first computational
//! path in NOVA AI that consumes F16-resident weights. Its only purpose is to
//! be *obviously* correct, so that every future vectorised kernel (F-6
//! AVX2+F16C, F-7 SSE2) can be proven **bitwise** identical to it.
//!
//! # The contract this file implements
//!
//! * **Weights** are F16, carried as raw binary16 bit patterns in `&[u16]`.
//!   The layout is **R-1**: `[k, n]` row-major — the pre-transposed layout
//!   the engine already uses for its F32 weights. `b_f16[kk * n + j]` is the
//!   weight of input `kk` for output `j`.
//! * **Activations** are F32 (`&[f32]`); **outputs** are F32 (`&mut [f32]`).
//! * **Accumulation** is F32, in **one chain per output element**, `k`
//!   ascending: `acc = acc + (a * decode(b))`, with the multiply and the add
//!   as two separate IEEE-754 binary32 operations. **No FMA.**
//! * **The F16 weight is decoded at the point of use** — one element at a
//!   time through [`F16::to_f32`], the same decode the F-2 primitive
//!   (`f16_to_f32_into`) performs element-wise. **No F32 copy of the weight
//!   tensor is ever built**: this module allocates nothing at all.
//! * **The output is written, not accumulated into** — the same convention as
//!   the AVX2/SSE2 kernels (`avx2.rs`, `sse2.rs`) and the engine's scalar
//!   reference (`naive_gemm` in `nova-engine/src/real_forward.rs`). Every
//!   caller in the engine zeroes its accumulator first, and under a zeroed
//!   accumulator "write" and "accumulate into zero" are bitwise identical.
//!
//! # Why one accumulator and no K-blocking
//!
//! The contract text carries two statements that pull in opposite directions
//! for `k > 256`:
//!
//! * F-3's file list says "the same structure as the current scalar path
//!   (k ascending; 256-wide tiles where applicable)", and §4.3 says the
//!   scalar level "reproduces the 256-tile structure" of the existing scalar
//!   path;
//! * the same contract's acceptance criterion (d) — "decode the whole `B` to
//!   F32, then run `gemm_blocked`; the results must match 100%" — and N-2
//!   (the future SIMD kernels must be bitwise equal to decode-then-F32-GEMM)
//!   can only hold on this host for `k > 256` if this kernel uses a **single
//!   accumulator**, because `gemm_blocked` dispatches to the AVX2/SSE2
//!   kernels on this host, and those kernels keep **one** accumulator per
//!   output lane with **no** tiles.
//!
//! The acceptance criteria are the normative ones, and they are also the only
//! choice that keeps the F-1 golden baseline reproducible: the golden logits
//! were produced by the AVX2 path (one accumulator, `k` ascending). A
//! 256-blocked reduction rounds differently and would move the end-to-end
//! logits away from the accepted baseline.
//!
//! So this module implements the **AVX2/SSE2 per-lane chain** in scalar form:
//! one F32 accumulator per output element, `k` ascending, no tiles, no
//! scratch, no allocation. The 256-tile structure remains where it already
//! lives — in `blocking.rs`, for the F32 tile path — and is left untouched.
//!
//! # Scope
//!
//! Public functions only: **no dispatch, no SIMD, no engine wiring**, no
//! change to any existing F32 kernel. F-4/F-5/F-6/F-7 own those.

#![forbid(unsafe_code)]

use crate::dtype::F16;

/// Decode one F16 bit pattern at the point of use.
///
/// Bit-for-bit the same decode the F-2 primitive (`f16_to_f32_into`)
/// performs element-wise: every binary16 pattern is exactly representable in
/// binary32, so no rounding occurs and NaN/Inf/subnormal/zero survive
/// unchanged.
#[inline]
fn decode_f16(bits: u16) -> f32 {
    F16(bits.to_le_bytes()).to_f32()
}

/// Errors from the scalar F16 reference kernels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScalarF16Error {
    /// One of the buffers is shorter than the requested dimensions require.
    BufferTooSmall,
    /// The requested dimensions overflow `usize` when turned into element
    /// counts — the call is refused before any index is computed.
    DimensionOverflow,
}

impl std::fmt::Display for ScalarF16Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ScalarF16Error::BufferTooSmall => {
                write!(f, "scalar_f16: buffer too small for the requested dimensions")
            }
            ScalarF16Error::DimensionOverflow => {
                write!(f, "scalar_f16: the requested dimensions overflow usize")
            }
        }
    }
}

impl std::error::Error for ScalarF16Error {}

/// Scalar F16-operand GEMV with F32 accumulation.
///
/// Computes `y[j] = Σ_{kk=0..k} x[kk] * decode(b_f16[kk * n + j])`.
///
/// * `x` — F32 activations, `k` elements.
/// * `b_f16` — F16 weights as raw binary16 bit patterns, **`[k, n]`
///   row-major** (the R-1 pre-transposed layout).
/// * `y` — F32 output, `n` elements; **written**, not accumulated into.
///
/// The accumulation is a single F32 chain per output element, `k` ascending,
/// one multiply and one add per step, **no FMA** — bitwise identical to the
/// AVX2/SSE2 F32 kernels and to the engine's scalar reference for the same
/// operands.
///
/// # Errors
///
/// * [`ScalarF16Error::BufferTooSmall`] — `x` holds fewer than `k` elements,
///   `b_f16` fewer than `k * n`, or `y` fewer than `n`.
/// * [`ScalarF16Error::DimensionOverflow`] — `k * n` overflows `usize`.
///
/// # Panics
///
/// Never: every index is bounded by the validated element counts.
pub fn scalar_f16_gemv_f32(
    x: &[f32],
    b_f16: &[u16],
    y: &mut [f32],
    k: usize,
    n: usize,
) -> Result<(), ScalarF16Error> {
    scalar_f16_gemv_mode(x, b_f16, y, k, n, false)
}

/// The same GEMV in accumulate mode: `y[j] = y[j] + Σ_k x[k]·decode(b_f16[k,j])`.
///
/// Starts each output accumulator from the existing `y[j]`, so a tiled caller
/// processing `k` ascending reproduces the single-chain result exactly: the
/// addition sequence per output is identical.
pub fn scalar_f16_gemv_accumulate_f32(
    x: &[f32],
    b_f16: &[u16],
    y: &mut [f32],
    k: usize,
    n: usize,
) -> Result<(), ScalarF16Error> {
    scalar_f16_gemv_mode(x, b_f16, y, k, n, true)
}

fn scalar_f16_gemv_mode(
    x: &[f32],
    b_f16: &[u16],
    y: &mut [f32],
    k: usize,
    n: usize,
    accumulate: bool,
) -> Result<(), ScalarF16Error> {
    let weight_elements = k
        .checked_mul(n)
        .ok_or(ScalarF16Error::DimensionOverflow)?;
    if x.len() < k || b_f16.len() < weight_elements || y.len() < n {
        return Err(ScalarF16Error::BufferTooSmall);
    }

    for j in 0..n {
        let mut acc = if accumulate { y[j] } else { 0.0f32 };
        for kk in 0..k {
            // One F32 accumulator, `k` ascending: the multiply and the add
            // are separate IEEE-754 operations (no FMA), and the F16 weight
            // is decoded here, at the point of use.
            let product = x[kk] * decode_f16(b_f16[kk * n + j]);
            acc = acc + product;
        }
        y[j] = acc;
    }

    Ok(())
}

/// Scalar F16-operand GEMM with F32 accumulation.
///
/// Computes `c[i, j] = Σ_{kk=0..k} a[i, kk] * decode(b_f16[kk * n + j])`.
///
/// * `a` — F32 activations, `m × k` row-major.
/// * `b_f16` — F16 weights as raw binary16 bit patterns, **`[k, n]`
///   row-major** (the R-1 pre-transposed layout).
/// * `c` — F32 output, `m × n` row-major; **written**, not accumulated into.
///
/// The accumulation is a single F32 chain per output element, `k` ascending,
/// one multiply and one add per step, **no FMA** — bitwise identical to the
/// AVX2/SSE2 F32 kernels and to the engine's scalar reference for the same
/// operands. Rows are independent; each output element owns one accumulator.
///
/// # Errors
///
/// * [`ScalarF16Error::BufferTooSmall`] — `a` holds fewer than `m * k`
///   elements, `b_f16` fewer than `k * n`, or `c` fewer than `m * n`.
/// * [`ScalarF16Error::DimensionOverflow`] — `m * k`, `k * n` or `m * n`
///   overflows `usize`.
///
/// # Panics
///
/// Never: every index is bounded by the validated element counts.
pub fn scalar_f16_gemm_f32(
    a: &[f32],
    b_f16: &[u16],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), ScalarF16Error> {
    let activation_elements = m
        .checked_mul(k)
        .ok_or(ScalarF16Error::DimensionOverflow)?;
    let weight_elements = k
        .checked_mul(n)
        .ok_or(ScalarF16Error::DimensionOverflow)?;
    let output_elements = m
        .checked_mul(n)
        .ok_or(ScalarF16Error::DimensionOverflow)?;
    if a.len() < activation_elements
        || b_f16.len() < weight_elements
        || c.len() < output_elements
    {
        return Err(ScalarF16Error::BufferTooSmall);
    }

    for i in 0..m {
        let a_row = &a[i * k..i * k + k];
        let c_row = &mut c[i * n..i * n + n];
        for j in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                // One F32 accumulator, `k` ascending: the multiply and the
                // add are separate IEEE-754 operations (no FMA), and the F16
                // weight is decoded here, at the point of use.
                let product = a_row[kk] * decode_f16(b_f16[kk * n + j]);
                acc = acc + product;
            }
            c_row[j] = acc;
        }
    }

    Ok(())
}
