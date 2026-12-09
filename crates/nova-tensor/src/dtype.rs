//! Data types supported by the Nova Tensor engine.
//!
//! `TensorElement` is the trait every storable element type implements.
//! Supported element types: `f32`, `f16`, `bf16`, `i8`, `u8`, `i32`, `f64`.
//!
//! `f16` and `bf16` are **storage-only**: arithmetic on them is performed in
//! `f32` and the result is rounded back on store (`NOVA_IR_SPEC.md` §4.2).

#![forbid(unsafe_code)]

/// A storable element type for a Nova tensor.
///
/// Every supported scalar type implements this trait. It carries no methods
/// — it is a marker that pairs a Rust type with a published `DataType`.
pub trait TensorElement: Copy + Clone + Debug + Send + Sync {
    /// The published data type of this element.
    const DATA_TYPE: DataType;
}

use std::fmt::Debug;

/// The published data type of a tensor's elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DataType {
    /// 32-bit IEEE-754 binary32.
    F32,
    /// 16-bit IEEE-754 binary16, storage-only.
    F16,
    /// Brain floating point, storage-only.
    Bf16,
    /// Signed 8-bit integer.
    I8,
    /// Unsigned 8-bit integer.
    U8,
    /// Signed 32-bit integer.
    I32,
    /// 64-bit IEEE-754 binary64.
    F64,
}

impl DataType {
    /// Every supported data type, in the order the discovery document lists them.
    pub const ALL: [DataType; 7] = [
        DataType::F32,
        DataType::F16,
        DataType::Bf16,
        DataType::I8,
        DataType::U8,
        DataType::I32,
        DataType::F64,
    ];

    /// The element size in bytes.
    pub const fn size_of(self) -> usize {
        match self {
            DataType::F32 => 4,
            DataType::F16 => 2,
            DataType::Bf16 => 2,
            DataType::I8 => 1,
            DataType::U8 => 1,
            DataType::I32 => 4,
            DataType::F64 => 8,
        }
    }

    /// The type's name as it appears in a document.
    pub const fn as_str(self) -> &'static str {
        match self {
            DataType::F32 => "f32",
            DataType::F16 => "f16",
            DataType::Bf16 => "bf16",
            DataType::I8 => "i8",
            DataType::U8 => "u8",
            DataType::I32 => "i32",
            DataType::F64 => "f64",
        }
    }
}

impl TensorElement for f32 {
    const DATA_TYPE: DataType = DataType::F32;
}

impl TensorElement for f64 {
    const DATA_TYPE: DataType = DataType::F64;
}

impl TensorElement for i8 {
    const DATA_TYPE: DataType = DataType::I8;
}

impl TensorElement for u8 {
    const DATA_TYPE: DataType = DataType::U8;
}

impl TensorElement for i32 {
    const DATA_TYPE: DataType = DataType::I32;
}

// f16 and bf16 are storage-only: no native Rust type exists for them, so they
// are represented by `[u8; 2]` bit patterns. Arithmetic is performed in f32.

impl TensorElement for [u8; 2] {
    const DATA_TYPE: DataType = DataType::F16;
}

/// A 16-bit floating-point storage cell (`f16`, storage-only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct F16(pub [u8; 2]);

impl F16 {
    /// Decode an IEEE-754 binary16 bit pattern into `f32`.
    ///
    /// Exact for every 16-bit pattern: ±0, subnormals, infinities and NaN are
    /// preserved (NaN stays NaN). No rounding is involved — every `f16` is
    /// exactly representable in `f32`.
    pub fn to_f32(self) -> f32 {
        let bits = u16::from_le_bytes(self.0);
        let sign = (bits >> 15) & 1;
        let exponent = (bits >> 10) & 0x1f;
        let mantissa = bits & 0x03ff;
        let sign_bits = (sign as u32) << 31;
        match exponent {
            0 => {
                if mantissa == 0 {
                    f32::from_bits(sign_bits)
                } else {
                    // Subnormal: value = mantissa × 2^(−10−14) = mantissa × 2^−24.
                    // Both factors are exact in f32 and their product is exact.
                    let value = (mantissa as f32) * 5.960_464_477_539_063e-8;
                    if sign == 1 { -value } else { value }
                }
            }
            0x1f => {
                if mantissa == 0 {
                    f32::from_bits(sign_bits | 0x7f80_0000)
                } else {
                    // NaN: keep it a NaN (payload carried where it fits).
                    f32::from_bits(sign_bits | 0x7fc0_0000 | ((mantissa as u32) << 13))
                }
            }
            _ => {
                // Normal: rebias the exponent (15 → 127) and widen the mantissa (10 → 23 bits).
                let exp32 = (exponent as u32) + 112;
                f32::from_bits(sign_bits | (exp32 << 23) | ((mantissa as u32) << 13))
            }
        }
    }
}

impl TensorElement for F16 {
    const DATA_TYPE: DataType = DataType::F16;
}

/// A brain floating-point storage cell (`bf16`, storage-only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Bf16(pub [u8; 2]);

impl TensorElement for Bf16 {
    const DATA_TYPE: DataType = DataType::Bf16;
}

impl std::fmt::Display for DataType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(test)]
mod f16_tests {
    use super::F16;

    fn f16(bits: u16) -> f32 {
        F16(bits.to_le_bytes()).to_f32()
    }

    #[test]
    fn known_patterns_are_exact() {
        assert_eq!(f16(0x0000), 0.0);
        assert_eq!(f16(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16(0x3c00), 1.0);
        assert_eq!(f16(0xc000), -2.0);
        assert_eq!(f16(0x3555), 0.333251953125);
        assert_eq!(f16(0x7bff), 65504.0); // largest finite f16
        assert_eq!(f16(0x0001), 5.960_464_477_539_063e-8); // smallest subnormal = 2^-24
        assert!(f16(0x7c00).is_infinite() && f16(0x7c00).is_sign_positive());
        assert!(f16(0xfc00).is_infinite() && f16(0xfc00).is_sign_negative());
        assert!(f16(0x7e00).is_nan());
        assert!(f16(0xfe00).is_nan());
        assert_eq!(f16(0x3e00), 1.5);
        assert_eq!(f16(0x2c00), 0.0625);
        assert_eq!(f16(0x3800), 0.5);
    }

    #[test]
    fn positives_are_monotone() {
        let mut previous = 0.0f32;
        for bits in 0x0000u16..=0x7bff {
            let value = f16(bits);
            assert!(value >= previous || value == previous, "bits {bits:#06x} broke monotonicity");
            previous = value;
        }
    }

    #[test]
    fn every_pattern_decodes_without_panic() {
        for bits in 0u16..=u16::MAX {
            let value = f16(bits);
            // Any non-NaN result stays finite or infinite; NaN stays NaN.
            let _ = value;
        }
    }

    #[test]
    fn subnormals_match_their_definition() {
        // 1023 × 2^-24 is the largest subnormal f16.
        assert_eq!(f16(0x03ff), 1023.0 * 5.960_464_477_539_063e-8);
        // 1 × 2^-14 is the smallest normal f16.
        assert_eq!(f16(0x0400), 6.103515625e-5);
    }
}
