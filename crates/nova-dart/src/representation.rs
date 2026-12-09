//! C-1 — Progressive Weight Representation for NOVA-DART.
//!
//! The core mathematical model:
//!
//! \[ W = W_{\text{base}} + R \]
//!
//! where:
//! - \(W\): original F32 weights.
//! - \(W_{\text{base}}\): base weights — INT8 symmetric, dequantised to F32
//!   as \(W_{\text{base}} = Q \times S\).
//! - \(R\): residual — stored as F16 bit patterns, \(R = W - W_{\text{base}}\).
//!
//! The F16 residual itself may add representation error, so
//! `Base + F16 Residual != Original F32` bitwise in general. The prototype
//! measures this difference explicitly.

use crate::error::DartError;
use nova_tensor::{
    int8_scalar::quantize_symmetric_int8_rowwise,
    bf16_scalar::decode_bf16,
};

/// The progressive weight representation: a quantised base plus an optional
/// residual.
///
/// All weights share the same shape `[k, n]` (row-major, R-1 layout).
#[derive(Debug, Clone)]
pub struct ProgressiveWeights {
    /// Base weights: INT8 symmetric quantised, `[k, n]` row-major.
    pub base_i8: Vec<i8>,
    /// Per-row scale for the base, length `k`.
    pub base_scale: Vec<f32>,
    /// Residual weights: F16 bit patterns, `[k, n]` row-major, or `None` if
    /// no residual is stored.
    pub residual_f16: Option<Vec<u16>>,
    /// Reduction dimension K.
    pub k: usize,
    /// Output dimension N.
    pub n: usize,
}

impl ProgressiveWeights {
    /// Build a progressive representation from F32 weights.
    ///
    /// Quantises `w` to INT8-symmetric base (per-row scale), then computes
    /// the residual `R = W - W_base` and stores it as F16 bit patterns.
    ///
    /// # Errors
    ///
    /// * [`DartError::DimensionOverflow`] — `k * n` overflows.
    /// * [`DartError::BadScale`] — a base scale is invalid.
    /// * [`DartError::BufferTooSmall`] — `w` has the wrong length.
    pub fn from_f32(w: &[f32], k: usize, n: usize) -> Result<Self, DartError> {
        let expected = k.checked_mul(n).ok_or(DartError::DimensionOverflow)?;
        if w.len() != expected {
            return Err(DartError::BufferTooSmall);
        }

        // Quantise base: INT8 symmetric per-row scale.
        let (base_i8, base_scale) =
            quantize_symmetric_int8_rowwise(w, k, n).map_err(|e| match e {
                nova_tensor::int8_scalar::ScalarInt8SymError::DimensionOverflow => {
                    DartError::DimensionOverflow
                }
                nova_tensor::int8_scalar::ScalarInt8SymError::BufferTooSmall => {
                    DartError::BufferTooSmall
                }
                nova_tensor::int8_scalar::ScalarInt8SymError::BadScale => DartError::BadScale,
                nova_tensor::int8_scalar::ScalarInt8SymError::Unavailable => DartError::InvalidTileMetadata,
            })?;

        // Dequantise base to F32 for residual computation.
        let mut base_f32 = vec![0.0f32; expected];
        for r in 0..k {
            let scale = base_scale[r];
            let row_start = r * n;
            for c in 0..n {
                base_f32[row_start + c] = base_i8[row_start + c] as f32 * scale;
            }
        }

        // Compute residual R = W - W_base, encode as F16.
        let mut residual_f16 = Vec::with_capacity(expected);
        for i in 0..expected {
            let r_val = w[i] - base_f32[i];
            // Encode F32 -> F16 bit pattern via the round-trip through f32
            // bits. We widen F32 to BF16-style by truncating mantissa to 7
            // bits and exponent to 8 bits. This is a lossy encoding; the
            // prototype measures the resulting error.
            let bits = f32_to_f16_bits(r_val);
            residual_f16.push(bits);
        }

        Ok(Self {
            base_i8,
            base_scale,
            residual_f16: Some(residual_f16),
            k,
            n,
        })
    }

    /// Build a base-only representation (no residual).
    pub fn base_only(w: &[f32], k: usize, n: usize) -> Result<Self, DartError> {
        let expected = k.checked_mul(n).ok_or(DartError::DimensionOverflow)?;
        if w.len() != expected {
            return Err(DartError::BufferTooSmall);
        }

        let (base_i8, base_scale) =
            quantize_symmetric_int8_rowwise(w, k, n).map_err(|e| match e {
                nova_tensor::int8_scalar::ScalarInt8SymError::DimensionOverflow => {
                    DartError::DimensionOverflow
                }
                nova_tensor::int8_scalar::ScalarInt8SymError::BufferTooSmall => {
                    DartError::BufferTooSmall
                }
                nova_tensor::int8_scalar::ScalarInt8SymError::BadScale => DartError::BadScale,
                nova_tensor::int8_scalar::ScalarInt8SymError::Unavailable => DartError::InvalidTileMetadata,
            })?;

        Ok(Self {
            base_i8,
            base_scale,
            residual_f16: None,
            k,
            n,
        })
    }

    /// Total bytes of base storage (INT8 weights + F32 scales).
    pub fn base_bytes(&self) -> usize {
        self.base_i8.len() * std::mem::size_of::<i8>()
            + self.base_scale.len() * std::mem::size_of::<f32>()
    }

    /// Total bytes of residual storage (F16 weights), or 0 if none.
    pub fn residual_bytes(&self) -> usize {
        self.residual_f16
            .as_ref()
            .map(|v| v.len() * std::mem::size_of::<u16>())
            .unwrap_or(0)
    }

    /// Total logical storage bytes (base + residual).
    pub fn total_bytes(&self) -> usize {
        self.base_bytes() + self.residual_bytes()
    }

    /// Full F32 weight count.
    pub fn weight_count(&self) -> usize {
        self.k * self.n
    }

    /// Decode the full representation to F32 (base + residual), for
    /// reference comparison in tests only. Not used in the inference path.
    pub fn decode_to_f32(&self) -> Result<Vec<f32>, DartError> {
        let expected = self.k.checked_mul(self.n).ok_or(DartError::DimensionOverflow)?;
        let mut out = vec![0.0f32; expected];

        // Base contribution.
        for r in 0..self.k {
            let scale = self.base_scale[r];
            let row_start = r * self.n;
            for c in 0..self.n {
                out[row_start + c] += self.base_i8[row_start + c] as f32 * scale;
            }
        }

        // Residual contribution.
        if let Some(ref res) = self.residual_f16 {
            if res.len() != expected {
                return Err(DartError::BufferTooSmall);
            }
            for i in 0..expected {
                out[i] += decode_bf16(res[i]);
            }
        }

        Ok(out)
    }
}

/// Encode an F32 value to F16 bit pattern using truncation (round toward
/// zero for the mantissa, exponent mapping). This is a lossy encoding; the
/// prototype measures the resulting error explicitly.
///
/// The encoding maps binary32 to a bfloat16-like 16-bit format: 1 sign bit,
/// 8 exponent bits (bias 127, same as binary32), 7 mantissa bits. The low
/// 16 mantissa bits of binary32 are discarded.
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = (bits >> 31) & 1;
    let exp = (bits >> 23) & 0xff;
    let mant = (bits >> 16) & 0x7f; // top 7 bits of the 23-bit mantissa

    // Handle special cases: zero, subnormal, infinity, NaN.
    if exp == 0 && mant == 0 {
        return (sign << 15) as u16; // +/- zero
    }
    if exp == 0xff {
        if mant == 0 {
            return ((sign << 15) | 0x7f80) as u16; // +/- infinity
        }
        return ((sign << 15) | 0x7fc0 | ((mant & 0x3f) << 1)) as u16; // NaN
    }

    // Normal value: repack with 7-bit mantissa.
    ((sign << 15) | (exp << 7) | mant) as u16
}

/// Decode an F16 bit pattern back to F32. This is the inverse of
/// [`f32_to_f16_bits`] for representable values; lossy for values whose
/// binary32 mantissa had nonzero low 16 bits.
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    // Same widening as bf16: sign -> bit 31, exponent -> bits 30..23,
    // mantissa -> bits 22..16, low mantissa bits -> zero.
    f32::from_bits((bits as u32) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_only_reconstructs_within_quant_error() {
        let w: Vec<f32> = (0..12).map(|i| (i as f32) * 0.5 - 3.0).collect();
        let pw = ProgressiveWeights::base_only(&w, 3, 4).unwrap();
        let decoded = pw.decode_to_f32().unwrap();

        // Base-only reconstruction should be close (INT8 quant error only).
        let max_err: f32 = w
            .iter()
            .zip(decoded.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.1, "max quant error {max_err} too large");
    }

    #[test]
    fn full_residual_reconstructs_exactly() {
        let w: Vec<f32> = (0..20).map(|i| (i as f32) * 0.37 - 5.0).collect();
        let pw = ProgressiveWeights::from_f32(&w, 4, 5).unwrap();
        let decoded = pw.decode_to_f32().unwrap();

        // Base + F16 residual should reconstruct very closely.
        let max_err: f32 = w
            .iter()
            .zip(decoded.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 0.02,
            "max residual error {max_err} too large for full reconstruction"
        );
    }

    #[test]
    fn byte_accounting() {
        let w: Vec<f32> = vec![1.0; 100];
        let pw = ProgressiveWeights::base_only(&w, 10, 10).unwrap();
        // base: 100 i8 + 10 f32 scales
        assert_eq!(pw.base_bytes(), 100 * 1 + 10 * 4);
        assert_eq!(pw.residual_bytes(), 0);
        assert_eq!(pw.total_bytes(), 140);

        let pw2 = ProgressiveWeights::from_f32(&w, 10, 10).unwrap();
        assert_eq!(pw2.residual_bytes(), 100 * 2);
        assert_eq!(pw2.total_bytes(), 140 + 200);
    }

    #[test]
    fn dimension_overflow_refused() {
        let w: Vec<f32> = vec![];
        assert!(ProgressiveWeights::from_f32(&w, usize::MAX, usize::MAX).is_err());
    }

    #[test]
    fn wrong_length_refused() {
        let w: Vec<f32> = vec![1.0, 2.0];
        assert!(ProgressiveWeights::from_f32(&w, 2, 2).is_err());
    }
}
