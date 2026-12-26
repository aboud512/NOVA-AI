//! Block-wise 4-bit quantization (`Q4_0` style, 32 weights per block).
//!
//! Zero external dependencies (`std` only, ADR-0010), zero `unsafe`.
//!
//! Note: This module is intentionally staged standalone until `crates/nova-tensor/src/lib.rs`
//! is updated to expose `pub mod q4_0;`.
//!
//! Layout per block (`20 bytes` for `32` weights = `5.0 bits/weight`, `3.20x` smaller than F16):
//! - `scale: f32` (4 bytes) — symmetric scale `max(|w|) / 7.0`.
//! - `qs: [u8; 16]` (16 bytes) — packed 4-bit unsigned nibbles offset by `+8` (representing `[-8, 7]`):
//!   - low nibble (`qs[i] & 0x0F`) stores element `i` (`0..16`).
//!   - high nibble (`qs[i] >> 4`) stores element `i + 16` (`16..32`).

/// Number of weights packed into one [`Q4_0Block`].
pub const Q4_0_BLOCK_SIZE: usize = 32;

/// Number of packed bytes per [`Q4_0Block`] (two 4-bit weights per byte).
pub const Q4_0_PACKED_BYTES: usize = Q4_0_BLOCK_SIZE / 2;

/// Errors returned by `Q4_0` quantization and kernel entry points.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Q4Error {
    /// Input length is not a multiple of [`Q4_0_BLOCK_SIZE`].
    UnalignedLength { got: usize },
    /// Block count does not match the activation vector length.
    ShapeMismatch { expected: usize, got: usize },
}

/// One quantized block of 32 weights (`20 bytes` total).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct Q4_0Block {
    /// Symmetric quantization scale (`max_abs / 7.0`, or `0.0` for an all-zero block).
    pub scale: f32,
    /// Packed 4-bit weights with `+8` bias (`0..=15` maps to `-8..=7`).
    pub qs: [u8; Q4_0_PACKED_BYTES],
}

impl Q4_0Block {
    /// All-zero block.
    pub const ZERO: Self = Self {
        scale: 0.0,
        qs: [0x88; Q4_0_PACKED_BYTES],
    };
}

#[inline]
fn quantize_nibble(value: f32, inv_scale: f32) -> u8 {
    let q = (value * inv_scale).round();
    let clamped = q.clamp(-8.0, 7.0) as i32;
    (clamped + 8) as u8
}

/// Quantize exactly 32 `f32` weights into a single [`Q4_0Block`].
pub fn quantize_f32_block(src: &[f32; Q4_0_BLOCK_SIZE]) -> Q4_0Block {
    let mut max_abs = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        return Q4_0Block::ZERO;
    }

    let scale = max_abs / 7.0;
    let inv_scale = 1.0 / scale;
    let mut qs = [0u8; Q4_0_PACKED_BYTES];
    for (i, byte) in qs.iter_mut().enumerate() {
        let lo = quantize_nibble(src[i], inv_scale);
        let hi = quantize_nibble(src[i + 16], inv_scale);
        *byte = (lo & 0x0F) | ((hi & 0x0F) << 4);
    }
    Q4_0Block { scale, qs }
}

/// Dequantize a single [`Q4_0Block`] back into 32 `f32` weights.
pub fn dequantize_block(block: &Q4_0Block, dst: &mut [f32; Q4_0_BLOCK_SIZE]) {
    let s = block.scale;
    for (i, &byte) in block.qs.iter().enumerate() {
        let q0 = ((byte & 0x0F) as i32 - 8) as f32;
        let q1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
        dst[i] = q0 * s;
        dst[i + 16] = q1 * s;
    }
}

/// Quantize a contiguous slice whose length is a multiple of [`Q4_0_BLOCK_SIZE`].
pub fn quantize_slice(src: &[f32]) -> Result<Vec<Q4_0Block>, Q4Error> {
    if src.len() % Q4_0_BLOCK_SIZE != 0 {
        return Err(Q4Error::UnalignedLength { got: src.len() });
    }
    let blocks = src.len() / Q4_0_BLOCK_SIZE;
    let mut out = Vec::with_capacity(blocks);
    for chunk in src.chunks_exact(Q4_0_BLOCK_SIZE) {
        let mut buf = [0.0f32; Q4_0_BLOCK_SIZE];
        buf.copy_from_slice(chunk);
        out.push(quantize_f32_block(&buf));
    }
    Ok(out)
}

/// Fused scalar `Q4_0 · f32` dot product with zero temporary heap allocation.
///
/// Accumulates `x[i] * q0 + x[i + 16] * q1` in ascending order inside each block
/// and multiplies the block sum by `block.scale` once per 32 weights.
pub fn dot_q4_0_f32_scalar(blocks: &[Q4_0Block], x: &[f32]) -> Result<f32, Q4Error> {
    let expected = blocks.len() * Q4_0_BLOCK_SIZE;
    if x.len() != expected {
        return Err(Q4Error::ShapeMismatch {
            expected,
            got: x.len(),
        });
    }
    let mut total = 0.0f32;
    for (block, x_chunk) in blocks.iter().zip(x.chunks_exact(Q4_0_BLOCK_SIZE)) {
        if block.scale == 0.0 {
            continue;
        }
        let mut sum = 0.0f32;
        for (i, &byte) in block.qs.iter().enumerate() {
            let q0 = ((byte & 0x0F) as i32 - 8) as f32;
            let q1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
            sum += x_chunk[i] * q0 + x_chunk[i + 16] * q1;
        }
        total += sum * block.scale;
    }
    Ok(total)
}

/// Row-major `Q4_0` matrix-vector multiply: `y[row] = dot(weights[row], x)`.
///
/// - `k` must be a multiple of [`Q4_0_BLOCK_SIZE`].
/// - `weights` holds `n` contiguous rows of `k / 32` blocks (`n * k / 32` total).
/// - `x.len() == k` and `y.len() == n`.
pub fn gemv_q4_0_f32_scalar(
    x: &[f32],
    weights: &[Q4_0Block],
    y: &mut [f32],
    k: usize,
    n: usize,
) -> Result<(), Q4Error> {
    if k % Q4_0_BLOCK_SIZE != 0 {
        return Err(Q4Error::UnalignedLength { got: k });
    }
    if x.len() != k {
        return Err(Q4Error::ShapeMismatch {
            expected: k,
            got: x.len(),
        });
    }
    if y.len() != n {
        return Err(Q4Error::ShapeMismatch {
            expected: n,
            got: y.len(),
        });
    }
    let blocks_per_row = k / Q4_0_BLOCK_SIZE;
    let expected_blocks = n * blocks_per_row;
    if weights.len() != expected_blocks {
        return Err(Q4Error::ShapeMismatch {
            expected: expected_blocks,
            got: weights.len(),
        });
    }
    for (out, row) in y.iter_mut().zip(weights.chunks_exact(blocks_per_row)) {
        *out = dot_q4_0_f32_scalar(row, x)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_block_round_trips_exactly() {
        let src = [0.0f32; Q4_0_BLOCK_SIZE];
        let blk = quantize_f32_block(&src);
        assert_eq!(blk, Q4_0Block::ZERO);
        let mut dst = [1.0f32; Q4_0_BLOCK_SIZE];
        dequantize_block(&blk, &mut dst);
        assert!(dst.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn round_trip_error_is_bounded_by_half_step() {
        let mut src = [0.0f32; Q4_0_BLOCK_SIZE];
        for (i, v) in src.iter_mut().enumerate() {
            *v = ((i as f32) * 0.37).sin() * 2.5;
        }
        let blk = quantize_f32_block(&src);
        let mut dst = [0.0f32; Q4_0_BLOCK_SIZE];
        dequantize_block(&blk, &mut dst);
        for (a, b) in src.iter().zip(dst.iter()) {
            assert!(
                (a - b).abs() <= blk.scale * 0.5001,
                "error {} exceeded half-step {}",
                (a - b).abs(),
                blk.scale * 0.5
            );
        }
    }

    #[test]
    fn fused_dot_matches_dequantized_reference() {
        let src: Vec<f32> = (0..64).map(|i| (i as f32 * 0.31).sin() * 1.7).collect();
        let x: Vec<f32> = (0..64).map(|i| (i as f32 * 0.19).cos()).collect();
        let blocks = quantize_slice(&src).expect("aligned length");
        let fused = dot_q4_0_f32_scalar(&blocks, &x).expect("matching length");

        let mut ref_dot = 0.0f32;
        for (blk, x_chunk) in blocks.iter().zip(x.chunks_exact(Q4_0_BLOCK_SIZE)) {
            let mut deq = [0.0f32; Q4_0_BLOCK_SIZE];
            dequantize_block(blk, &mut deq);
            for (w, xi) in deq.iter().zip(x_chunk.iter()) {
                ref_dot += w * xi;
            }
        }
        assert!((fused - ref_dot).abs() < 1e-4, "fused={fused} ref={ref_dot}");
    }

    #[test]
    fn rejects_unaligned_and_mismatched_shapes() {
        assert_eq!(
            quantize_slice(&[0.0; 31]),
            Err(Q4Error::UnalignedLength { got: 31 })
        );
        let blocks = vec![Q4_0Block::ZERO; 2];
        assert_eq!(
            dot_q4_0_f32_scalar(&blocks, &[0.0; 32]),
            Err(Q4Error::ShapeMismatch {
                expected: 64,
                got: 32
            })
        );
    }
}
