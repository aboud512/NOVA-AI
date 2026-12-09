//! B-6 — scalar reference kernels for INT8-symmetric quantised weights with
//! F32 accumulation.
//!
//! This is the **numerical reference** for INT8-symmetric quantised weights.
//! Its only purpose is to be *obviously* correct, so that every future
//! vectorised kernel can be proven bitwise identical to it.
//!
//! # The contract this file implements
//!
//! * **Weights** are INT8-symmetric, carried as raw `i8` bit patterns in
//!   `&[i8]`. The layout is **R-1**: `[k, n]` row-major — the pre-transposed
//!   layout the engine already uses for its F32 weights.
//!   `b_i8[kk * n + j]` is the quantised weight of input `kk` for output `j`.
//! * **Per-row scale**: each row of the weight matrix has its own F32 scale
//!   in `b_scale: &[f32]` of length `k`. The dequantised weight is
//!   `decode(b_i8[kk * n + j]) = b_i8[kk * n + j] as f32 * b_scale[kk]`.
//! * **Activations** are F32 (`&[f32]`); **outputs** are F32 (`&mut [f32]`).
//! * **Accumulation** is F32, in **one chain per output element**, `k`
//!   ascending: `acc = acc + a * decode(b)`, with the multiply and the add
//!   as two separate IEEE-754 binary32 operations. **No FMA.**
//! * **The INT8 weight is decoded at the point of use** — one element at a
//!   time through [`decode_i8_sym`]. **No F32 copy of the weight tensor is
//!   ever built**: this module allocates nothing at all.
//! * **The output is written, not accumulated into** — the same convention as
//!   the F16 kernels (`f16_scalar.rs`) and the AVX2/SSE2 kernels. Every
//!   caller zeroes its accumulator first, and under a zeroed accumulator
//!   "write" and "accumulate into zero" are bitwise identical.
//!
//! # Quantisation contract
//!
//! Symmetric INT8: `q = clamp(round(w / scale), -127, 127)`, `scale =
//! max|w| / 127`, zero point 0. Dequantisation: `\hat{w} = q * scale`. See
//! [`quant_kernels::quantize_symmetric_int8`] for the production quantiser.
//! This module only *consumes* pre-quantised `&[i8]` weights and their
//! per-row scales; it does not quantise.
//!
//! # Scope
//!
//! Public functions only: **no dispatch, no SIMD, no engine wiring**, no
//! change to any existing F16/F32/BF16 kernel. Dispatch and engine wiring
//! are later units.
//!
//! # Safety boundary
//!
//! No `unsafe`, no `libc`, no external crate.

#![forbid(unsafe_code)]

/// Decode one INT8-symmetric quantised weight at the point of use.
///
/// `decode(b) = b as f32 * scale`. Exact for every representable pattern:
/// every `i8` value maps to an exact `f32` multiple of `scale`.
#[inline]
fn decode_i8_sym(bits: i8, scale: f32) -> f32 {
    bits as f32 * scale
}

/// Errors from the scalar INT8-symmetric reference kernels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScalarInt8SymError {
    /// One of the buffers is shorter than the requested dimensions require.
    BufferTooSmall,
    /// The requested dimensions overflow `usize` when turned into element
    /// counts — the call is refused before any index is computed.
    DimensionOverflow,
    /// A scale is not finite and strictly positive.
    BadScale,
    /// A forced AVX2 kernel was requested on a host without AVX2.
    Unavailable,
}

impl std::fmt::Display for ScalarInt8SymError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ScalarInt8SymError::BufferTooSmall => {
                write!(f, "scalar_int8_sym: buffer too small for the requested dimensions")
            }
            ScalarInt8SymError::DimensionOverflow => {
                write!(f, "scalar_int8_sym: the requested dimensions overflow usize")
            }
            ScalarInt8SymError::BadScale => {
                write!(f, "scalar_int8_sym: scale must be finite and strictly positive")
            }
            ScalarInt8SymError::Unavailable => {
                write!(f, "int8_sym: the requested SIMD tier is unavailable")
            }
        }
    }
}

impl std::error::Error for ScalarInt8SymError {}

/// Quantise a matrix of F32 weights to symmetric INT8, per-row scale.
///
/// `x` holds `rows * cols` elements in row-major order. Each row is
/// quantised independently with `scale = max|row| / 127`; an all-zero row
/// gets `scale = 1.0` and all-zero quantised values (never a divide by
/// zero).
///
/// Returns `(q, scales)` where `q` is the quantised `i8` matrix (same
/// layout as `x`) and `scales` holds one `f32` scale per row.
///
/// # Errors
///
/// * [`ScalarInt8SymError::BadScale`] — if any computed scale is not
///   finite and strictly positive (should not happen for finite input).
pub fn quantize_symmetric_int8_rowwise(
    x: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(Vec<i8>, Vec<f32>), ScalarInt8SymError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or(ScalarInt8SymError::DimensionOverflow)?;
    if x.len() != expected {
        return Err(ScalarInt8SymError::BufferTooSmall);
    }

    let mut q = Vec::with_capacity(x.len());
    let mut scales = Vec::with_capacity(rows);

    for r in 0..rows {
        let row_start = r * cols;
        let row_end = row_start + cols;
        let row = &x[row_start..row_end];

        let abs_max: f32 = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let scale = if abs_max == 0.0 { 1.0 } else { abs_max / 127.0 };

        if !scale.is_finite() || scale <= 0.0 {
            return Err(ScalarInt8SymError::BadScale);
        }

        for &v in row {
            q.push(((v / scale).round().clamp(-127.0, 127.0)) as i8);
        }
        scales.push(scale);
    }

    Ok((q, scales))
}

/// Dequantise one row of INT8-symmetric weights at the point of use.
///
/// `q` holds `rows * cols` elements in row-major order; `scales` holds one
/// scale per row. Writes the dequantised F32 values into `dst` (same
/// length as `q`).
///
/// # Errors
///
/// * [`ScalarInt8SymError::BufferTooSmall`] — `q`, `scales`, or `dst`
///   lengths are inconsistent.
/// * [`ScalarInt8SymError::BadScale`] — a scale is not finite and strictly
///   positive.
pub fn dequantize_symmetric_int8_rowwise(
    q: &[i8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    dst: &mut [f32],
) -> Result<(), ScalarInt8SymError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or(ScalarInt8SymError::DimensionOverflow)?;
    if q.len() != expected || dst.len() != expected || scales.len() != rows {
        return Err(ScalarInt8SymError::BufferTooSmall);
    }

    for r in 0..rows {
        let scale = scales[r];
        if !scale.is_finite() || scale <= 0.0 {
            return Err(ScalarInt8SymError::BadScale);
        }
        let row_start = r * cols;
        let row_end = row_start + cols;
        for (c_in, out) in q[row_start..row_end]
            .iter()
            .zip(dst[row_start..row_end].iter_mut())
        {
            *out = (*c_in as f32) * scale;
        }
    }

    Ok(())
}

/// Scalar INT8-symmetric-operand GEMV with F32 accumulation.
///
/// Computes `y[j] = Σ_{kk=0..k} x[kk] * decode(b_i8[kk * n + j], b_scale[kk])`.
///
/// * `x` — F32 activations, `k` elements.
/// * `b_i8` — INT8 weights as raw bit patterns, **`[k, n]` row-major**
///   (the R-1 pre-transposed layout).
/// * `b_scale` — per-row F32 scale, length `k`.
/// * `y` — F32 output, `n` elements; **written**, not accumulated into.
///
/// The accumulation is a single F32 chain per output element, `k`
/// ascending, one multiply and one add per step, **no FMA** — bitwise
/// identical to the decode-then-F32-GEMV reference for the same operands.
///
/// # Errors
///
/// * [`ScalarInt8SymError::BufferTooSmall`] — `x` holds fewer than `k`
///   elements, `b_i8` fewer than `k * n`, `b_scale` fewer than `k`, or
///   `y` fewer than `n`.
/// * [`ScalarInt8SymError::DimensionOverflow`] — `k * n` overflows
///   `usize`.
/// * [`ScalarInt8SymError::BadScale`] — a weight scale is not finite and
///   strictly positive.
///
/// # Panics
///
/// Never: every index is bounded by the validated element counts.
pub fn scalar_int8_sym_gemv_f32(
    x: &[f32],
    b_i8: &[i8],
    b_scale: &[f32],
    y: &mut [f32],
    k: usize,
    n: usize,
) -> Result<(), ScalarInt8SymError> {
    let weight_elements = k
        .checked_mul(n)
        .ok_or(ScalarInt8SymError::DimensionOverflow)?;
    if x.len() < k
        || b_i8.len() < weight_elements
        || b_scale.len() < k
        || y.len() < n
    {
        return Err(ScalarInt8SymError::BufferTooSmall);
    }

    // Validate all scales up front (fail fast, before any computation).
    for s in b_scale.iter().take(k) {
        if !s.is_finite() || *s <= 0.0 {
            return Err(ScalarInt8SymError::BadScale);
        }
    }

    for j in 0..n {
        let mut acc = 0.0f32;
        for kk in 0..k {
            // One F32 accumulator, `k` ascending: the multiply and the add
            // are separate IEEE-754 operations (no FMA), and the INT8 weight
            // is decoded here, at the point of use.
            let product = x[kk] * decode_i8_sym(b_i8[kk * n + j], b_scale[kk]);
            acc = acc + product;
        }
        y[j] = acc;
    }

    Ok(())
}

/// Scalar INT8-symmetric-operand GEMM with F32 accumulation.
///
/// Computes `c[i, j] = Σ_{kk=0..k} a[i, kk] * decode(b_i8[kk * n + j],
/// b_scale[kk])`.
///
/// * `a` — F32 activations, `m × k` row-major.
/// * `b_i8` — INT8 weights as raw bit patterns, **`[k, n]` row-major**
///   (the R-1 pre-transposed layout).
/// * `b_scale` — per-row F32 scale, length `k`.
/// * `c` — F32 output, `m × n` row-major; **written**, not accumulated into.
///
/// The accumulation is a single F32 chain per output element, `k`
/// ascending, one multiply and one add per step, **no FMA** — bitwise
/// identical to the decode-then-F32-GEMM reference for the same operands.
/// Rows are independent; each output element owns one accumulator.
///
/// # Errors
///
/// * [`ScalarInt8SymError::BufferTooSmall`] — `a` holds fewer than `m * k`
///   elements, `b_i8` fewer than `k * n`, `b_scale` fewer than `k`, or
///   `c` fewer than `m * n`.
/// * [`ScalarInt8SymError::DimensionOverflow`] — `m * k`, `k * n` or
///   `m * n` overflows `usize`.
/// * [`ScalarInt8SymError::BadScale`] — a weight scale is not finite and
///   strictly positive.
///
/// # Panics
///
/// Never: every index is bounded by the validated element counts.
pub fn scalar_int8_sym_gemm_f32(
    a: &[f32],
    b_i8: &[i8],
    b_scale: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), ScalarInt8SymError> {
    let activation_elements = m
        .checked_mul(k)
        .ok_or(ScalarInt8SymError::DimensionOverflow)?;
    let weight_elements = k
        .checked_mul(n)
        .ok_or(ScalarInt8SymError::DimensionOverflow)?;
    let output_elements = m
        .checked_mul(n)
        .ok_or(ScalarInt8SymError::DimensionOverflow)?;
    if a.len() < activation_elements
        || b_i8.len() < weight_elements
        || b_scale.len() < k
        || c.len() < output_elements
    {
        return Err(ScalarInt8SymError::BufferTooSmall);
    }

    // Validate all scales up front (fail fast, before any computation).
    for s in b_scale.iter().take(k) {
        if !s.is_finite() || *s <= 0.0 {
            return Err(ScalarInt8SymError::BadScale);
        }
    }

    for i in 0..m {
        let a_row = &a[i * k..i * k + k];
        let c_row = &mut c[i * n..i * n + n];
        for j in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                // One F32 accumulator, `k` ascending: the multiply and the
                // add are separate IEEE-754 operations (no FMA), and the INT8
                // weight is decoded here, at the point of use.
                let product = a_row[kk] * decode_i8_sym(b_i8[kk * n + j], b_scale[kk]);
                acc = acc + product;
            }
            c_row[j] = acc;
        }
    }

    Ok(())
}
