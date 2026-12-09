//! C10 — independent residual quantization prototype.
//!
//! NOT wired into the production DART path. Encoding is deterministic and
//! integer-only apart from the per-block F32 scale. Both schemes keep a
//! Scalar decoder; every candidate must prove bitwise/numeric equivalence
//! against its own reference before being considered for integration.

use crate::error::DartError;
use nova_tensor::avx2::decode_int8_block_avx2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantScheme {
    Int8Sym,
    Int4Sym,
}

#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedResidual {
    pub scheme: QuantScheme,
    pub block: usize,
    pub k: usize,
    pub n: usize,
    /// INT8: one byte per value. INT4: two signed nibbles per byte (offset 8).
    pub codes: Vec<u8>,
    /// One F32 scale per block.
    pub scales: Vec<f32>,
}

impl QuantizedResidual {
    pub fn encoded_bytes(&self) -> usize {
        self.codes.len() + self.scales.len() * 4
    }

    pub fn encode(values: &[f32], k: usize, n: usize, block: usize, scheme: QuantScheme) -> Result<Self, DartError> {
        if k == 0 || n == 0 || values.len() != k * n || block == 0 {
            return Err(DartError::BufferTooSmall);
        }
        let blocks = values.len().div_ceil(block);
        let mut scales = Vec::with_capacity(blocks);
        let mut codes = Vec::with_capacity(if scheme == QuantScheme::Int4Sym {
            values.len().div_ceil(2)
        } else {
            values.len()
        });
        for (block_index, chunk) in values.chunks(block).enumerate() {
            let _ = block_index;
            let max_abs = chunk.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
            let (scale, bound) = match scheme {
                QuantScheme::Int8Sym => (max_abs / 127.0, 127i32),
                QuantScheme::Int4Sym => (max_abs / 7.0, 7i32),
            };
            if !scale.is_finite() {
                return Err(DartError::BadScale);
            }
            scales.push(scale);
            let base = block_index * block;
            for (within, &value) in chunk.iter().enumerate() {
                let q = if scale == 0.0 {
                    0i32
                } else {
                    (value / scale).round().clamp(-bound as f32, bound as f32) as i32
                };
                match scheme {
                    QuantScheme::Int8Sym => codes.push((q as i8) as u8),
                    QuantScheme::Int4Sym => {
                        let nibble = (q + 8) as u8 & 0x0f;
                        let index = base + within;
                        if index % 2 == 0 {
                            codes.push(nibble);
                        } else if let Some(last) = codes.last_mut() {
                            *last |= nibble << 4;
                        }
                    }
                }
            }
        }
        Ok(Self { scheme, block, k, n, codes, scales })
    }

    /// Runtime-dispatched decode: AVX2 for INT8 when available, Scalar
    /// otherwise. INT4 uses the Scalar path in this prototype.
    pub fn decode_auto(&self) -> Result<Vec<f32>, DartError> {
        if self.scheme != QuantScheme::Int8Sym {
            return self.decode_scalar();
        }
        let total = self.k.checked_mul(self.n).ok_or(DartError::DimensionOverflow)?;
        let mut out = vec![0.0f32; total];
        for (block_index, chunk) in self.codes.chunks(self.block).enumerate() {
            let scale = *self.scales.get(block_index).ok_or(DartError::InvalidTileMetadata)?;
            let start = block_index * self.block;
            let end = (start + chunk.len()).min(total);
            if !decode_int8_block_avx2(chunk, scale, &mut out[start..end]) {
                for (offset, &code) in chunk.iter().enumerate() {
                    out[start + offset] = (code as i8) as f32 * scale;
                }
            }
        }
        Ok(out)
    }

    pub fn decode_scalar(&self) -> Result<Vec<f32>, DartError> {
        let total = self.k.checked_mul(self.n).ok_or(DartError::DimensionOverflow)?;
        let mut out = Vec::with_capacity(total);
        match self.scheme {
            QuantScheme::Int8Sym => {
                for (block_index, chunk) in self.codes.chunks(self.block).enumerate() {
                    let scale = *self.scales.get(block_index).ok_or(DartError::InvalidTileMetadata)?;
                    for &code in chunk {
                        out.push((code as i8) as f32 * scale);
                    }
                }
            }
            QuantScheme::Int4Sym => {
                for index in 0..total {
                    let scale = *self
                        .scales
                        .get(index / self.block)
                        .ok_or(DartError::InvalidTileMetadata)?;
                    let byte = *self.codes.get(index / 2).ok_or(DartError::InvalidTileMetadata)?;
                    let nibble = if index % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                    out.push((nibble as i32 - 8) as f32 * scale);
                }
            }
        }
        if out.len() != self.k * self.n {
            return Err(DartError::BufferTooSmall);
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ErrorMetrics {
    pub max_abs: f32,
    pub rmse: f32,
    pub relative: f32,
    pub cosine: f32,
}

pub fn error_metrics(original: &[f32], decoded: &[f32]) -> Result<ErrorMetrics, DartError> {
    if original.len() != decoded.len() || original.is_empty() {
        return Err(DartError::BufferTooSmall);
    }
    let mut max_abs = 0.0f32;
    let mut squared = 0.0f32;
    let mut original_sq = 0.0f32;
    let mut decoded_sq = 0.0f32;
    let mut dot = 0.0f32;
    let mut original_abs = 0.0f32;
    for (a, b) in original.iter().zip(decoded.iter()) {
        let error = (a - b).abs();
        max_abs = max_abs.max(error);
        squared += error * error;
        original_abs += a.abs();
        original_sq += a * a;
        decoded_sq += b * b;
        dot += a * b;
    }
    let denominator = (original_sq.sqrt() * decoded_sq.sqrt()).max(f32::MIN_POSITIVE);
    Ok(ErrorMetrics {
        max_abs,
        rmse: (squared / original.len() as f32).sqrt(),
        relative: squared.sqrt() / original_abs.max(f32::MIN_POSITIVE),
        cosine: dot / denominator,
    })
}
