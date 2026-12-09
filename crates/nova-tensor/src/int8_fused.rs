//! DART-C14 — fused INT8 residual contribution (experimental).
//!
//! Applies the block-scaled INT8 residual directly into an F32 accumulator:
//!
//! ```text
//! y[c] += x[r] * (i8(codes[i]) * scales[i / block])
//! ```
//!
//! No BF16 reconstruction buffer, no `Vec<f32>` dequantised tile and no
//! second byte payload are created. This module is inert unless a caller
//! explicitly uses the function; the default DART path is unchanged.

#![forbid(unsafe_code)]

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusedInt8Error {
    BufferTooSmall,
    BadScale,
    InvalidBlock,
    Unavailable,
}

/// Apply one tile's INT8 block-scaled residual to `y` in place.
///
/// `codes` and `scales` are the raw v2Experiment payload and scale arrays for
/// the tile, laid out row-major over `[k0,k1) × [n0,n1)`. `block` is the
/// quantisation block size (256 in DART v2Experiment).
pub fn apply_int8_residual_gemv_f32(
    y: &mut [f32],
    codes: &[u8],
    scales: &[f32],
    x: &[f32],
    k0: usize,
    k1: usize,
    n0: usize,
    n1: usize,
    n: usize,
    block: usize,
) -> Result<(), FusedInt8Error> {
    if block == 0 || k1 <= k0 || n1 <= n0 || k1 > x.len() || n1 > n {
        return Err(FusedInt8Error::BufferTooSmall);
    }
    let k_len = k1 - k0;
    let n_len = n1 - n0;
    let count = k_len
        .checked_mul(n_len)
        .ok_or(FusedInt8Error::BufferTooSmall)?;
    if codes.len() < count {
        return Err(FusedInt8Error::BufferTooSmall);
    }
    let blocks = count.div_ceil(block);
    if scales.len() < blocks {
        return Err(FusedInt8Error::BufferTooSmall);
    }
    for scale in scales.iter().take(blocks) {
        if !scale.is_finite() {
            return Err(FusedInt8Error::BadScale);
        }
    }

    for row in 0..k_len {
        let activation = x[k0 + row];
        let row_offset = row * n_len;
        for col in 0..n_len {
            let index = row_offset + col;
            let scale = scales[index / block];
            let code = codes[index] as i8 as f32;
            y[n0 + col] += activation * (code * scale);
        }
    }
    Ok(())
}
