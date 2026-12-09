//! F16 → F32 conversion into a caller-provided buffer (F-2).
//!
//! This module is a thin, allocation-free loop over [`F16::to_f32`]; it adds
//! no numerical logic of its own. The exhaustive conformance test lives in
//! `tests/f16_convert.rs`.

#![forbid(unsafe_code)]

use crate::dtype::F16;

/// Convert every F16 bit pattern in `src` to `f32` in `dst`.
///
/// `src` and `dst` must have the same length. Every element is decoded by
/// [`F16::to_f32`], so the result is bit-identical to the element-wise path.
/// No rounding, no flush-to-zero, and no NaN canonicalisation beyond what
/// `F16::to_f32` itself does.
///
/// # Panics
///
/// Panics if `src.len() != dst.len()`.
pub fn f16_to_f32_into(src: &[u16], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len(),
        "f16_to_f32_into: src and dst lengths differ ({} vs {})",
        src.len(),
        dst.len()
    );
    for (bits, out) in src.iter().zip(dst.iter_mut()) {
        *out = F16(bits.to_le_bytes()).to_f32();
    }
}
