//! B-5 — scalar reference kernels for BF16-resident weights with F32
//! accumulation.
//!
//! This is the **numerical reference** for BF16-resident weights. Its only
//! purpose is to be *obviously* correct, so that every future vectorised
//! kernel can be proven **bitwise** identical to it.
//!
//! # The contract this file implements
//!
//! * **Weights** are BF16, carried as raw brain floating-point bit patterns
//!   in `&[u16]`. The layout is **R-1**: `[k, n]` row-major — the
//!   pre-transposed layout the engine already uses for its F32 weights.
//!   `b_bf16[kk * n + j]` is the weight of input `kk` for output `j`.
//! * **Activations** are F32 (`&[f32]`); **outputs** are F32 (`&mut [f32]`).
//! * **Accumulation** is F32, in **one chain per output element**, `k`
//!   ascending: `acc = acc + (a * decode(b))`, with the multiply and the add
//!   as two separate IEEE-754 binary32 operations. **No FMA.**
//! * **The BF16 weight is decoded at the point of use** — one element at a
//!   time through [`decode_bf16`]. **No F32 copy of the weight tensor is ever
//!   built**: this module allocates nothing at all.
//! * **The output is written, not accumulated into** — the same convention as
//!   the F16 kernels (`f16_scalar.rs`) and the AVX2/SSE2 kernels. Every
//!   caller zeroes its accumulator first, and under a zeroed accumulator
//!   "write" and "accumulate into zero" are bitwise identical.
//!
//! # BF16 → F32 decode
//!
//! BF16 shares the exponent bias with binary32 (127), so decoding is exact:
//! the 16-bit pattern is widened by shifting left 16 bits (sign → bit 31,
//! exponent → bits 30..23, mantissa → bits 22..16; low mantissa bits →
//! zero). No rounding occurs and NaN/Inf/subnormal/zero survive unchanged.
//!
//! # Scope
//!
//! Public functions only: **no dispatch, no SIMD, no engine wiring**, no
//! change to any existing F16/F32 kernel. BF16 dispatch and engine wiring
//! are later units.
//!
//! This module does **not** change the NVM model format, does not touch the
//! model loader, and does not enable BF16 weights in the engine. It is the
//! tensor-kernel layer only.

#![forbid(unsafe_code)]

/// Decode one BF16 bit pattern at the point of use.
///
/// BF16 shares the exponent bias with binary32, so every pattern is exactly
/// representable: the 16-bit pattern is widened by shifting left 16 bits
/// (sign → bit 31, exponent → bits 30..23, mantissa → bits 22..16; low
/// mantissa bits → zero). No rounding occurs and NaN/Inf/subnormal/zero
/// survive unchanged.
#[inline]
pub fn decode_bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Errors from the scalar BF16 reference kernels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScalarBf16Error {
    /// One of the buffers is shorter than the requested dimensions require.
    BufferTooSmall,
    /// The requested dimensions overflow `usize` when turned into element
    /// counts — the call is refused before any index is computed.
    DimensionOverflow,
}

impl std::fmt::Display for ScalarBf16Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ScalarBf16Error::BufferTooSmall => {
                write!(f, "scalar_bf16: buffer too small for the requested dimensions")
            }
            ScalarBf16Error::DimensionOverflow => {
                write!(f, "scalar_bf16: the requested dimensions overflow usize")
            }
        }
    }
}

impl std::error::Error for ScalarBf16Error {}

/// Convert every BF16 bit pattern in `src` to `f32` in `dst`.
///
/// `src` and `dst` must have the same length. Every element is decoded by
/// [`decode_bf16`], so the result is bit-identical to the element-wise path.
/// No rounding, no flush-to-zero, and no NaN canonicalisation beyond what
/// `decode_bf16` itself does.
///
/// # Errors
///
/// * [`ScalarBf16Error::BufferTooSmall`] — `src` and `dst` lengths differ.
pub fn bf16_to_f32_into(src: &[u16], dst: &mut [f32]) -> Result<(), ScalarBf16Error> {
    if src.len() != dst.len() {
        return Err(ScalarBf16Error::BufferTooSmall);
    }
    for (bits, out) in src.iter().zip(dst.iter_mut()) {
        *out = decode_bf16(*bits);
    }
    Ok(())
}

/// Scalar BF16-operand GEMV with F32 accumulation.
///
/// Computes `y[j] = Σ_{kk=0..k} x[kk] * decode(b_bf16[kk * n + j])`.
///
/// * `x` — F32 activations, `k` elements.
/// * `b_bf16` — BF16 weights as raw bit patterns, **`[k, n]` row-major**
///   (the R-1 pre-transposed layout).
/// * `y` — F32 output, `n` elements; **written**, not accumulated into.
///
/// The accumulation is a single F32 chain per output element, `k` ascending,
/// one multiply and one add per step, **no FMA** — bitwise identical to the
/// engine's scalar reference for the same operands.
///
/// # Errors
///
/// * [`ScalarBf16Error::BufferTooSmall`] — `x` holds fewer than `k` elements,
///   `b_bf16` fewer than `k * n`, or `y` fewer than `n`.
/// * [`ScalarBf16Error::DimensionOverflow`] — `k * n` overflows `usize`.
///
/// # Panics
///
/// Never: every index is bounded by the validated element counts.
pub fn scalar_bf16_gemv_f32(
    x: &[f32],
    b_bf16: &[u16],
    y: &mut [f32],
    k: usize,
    n: usize,
) -> Result<(), ScalarBf16Error> {
    let weight_elements = k
        .checked_mul(n)
        .ok_or(ScalarBf16Error::DimensionOverflow)?;
    if x.len() < k || b_bf16.len() < weight_elements || y.len() < n {
        return Err(ScalarBf16Error::BufferTooSmall);
    }

    for j in 0..n {
        let mut acc = 0.0f32;
        for kk in 0..k {
            // One F32 accumulator, `k` ascending: the multiply and the add
            // are separate IEEE-754 operations (no FMA), and the BF16 weight
            // is decoded here, at the point of use.
            let product = x[kk] * decode_bf16(b_bf16[kk * n + j]);
            acc = acc + product;
        }
        y[j] = acc;
    }

    Ok(())
}

/// Scalar BF16-operand GEMM with F32 accumulation.
///
/// Computes `c[i, j] = Σ_{kk=0..k} a[i, kk] * decode(b_bf16[kk * n + j])`.
///
/// * `a` — F32 activations, `m × k` row-major.
/// * `b_bf16` — BF16 weights as raw bit patterns, **`[k, n]` row-major**
///   (the R-1 pre-transposed layout).
/// * `c` — F32 output, `m × n` row-major; **written**, not accumulated into.
///
/// The accumulation is a single F32 chain per output element, `k` ascending,
/// one multiply and one add per step, **no FMA** — bitwise identical to the
/// engine's scalar reference for the same operands. Rows are independent;
/// each output element owns one accumulator.
///
/// # Errors
///
/// * [`ScalarBf16Error::BufferTooSmall`] — `a` holds fewer than `m * k`
///   elements, `b_bf16` fewer than `k * n`, or `c` fewer than `m * n`.
/// * [`ScalarBf16Error::DimensionOverflow`] — `m * k`, `k * n` or `m * n`
///   overflows `usize`.
///
/// # Panics
///
/// Never: every index is bounded by the validated element counts.
pub fn scalar_bf16_gemm_f32(
    a: &[f32],
    b_bf16: &[u16],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), ScalarBf16Error> {
    let activation_elements = m
        .checked_mul(k)
        .ok_or(ScalarBf16Error::DimensionOverflow)?;
    let weight_elements = k
        .checked_mul(n)
        .ok_or(ScalarBf16Error::DimensionOverflow)?;
    let output_elements = m
        .checked_mul(n)
        .ok_or(ScalarBf16Error::DimensionOverflow)?;
    if a.len() < activation_elements
        || b_bf16.len() < weight_elements
        || c.len() < output_elements
    {
        return Err(ScalarBf16Error::BufferTooSmall);
    }

    for i in 0..m {
        let a_row = &a[i * k..i * k + k];
        let c_row = &mut c[i * n..i * n + n];
        for j in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                // One F32 accumulator, `k` ascending: the multiply and the
                // add are separate IEEE-754 operations (no FMA), and the BF16
                // weight is decoded here, at the point of use.
                let product = a_row[kk] * decode_bf16(b_bf16[kk * n + j]);
                acc = acc + product;
            }
            c_row[j] = acc;
        }
    }

    Ok(())
}
