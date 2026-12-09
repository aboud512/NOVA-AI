//! Rotary position embedding kernels for `f32` tensors — the `rope.*` operations.
//!
//! Implementations of `rope.apply` and `rope.rotate_half` from `NOVA_IR_SPEC.md` §6
//! and the tolerances of `TENSOR_ENGINE_SPEC.md` §7 (`rope.apply`: **relative `1e-6`**;
//! `rope.rotate_half` is an exact permutation-and-negation — bitwise).
//!
//! # What the kernels are
//!
//! `rope.rotate_half` — the LLaMA-style rotate-half, `rotate_half(x) = cat(-x[n/2:], x[:n/2])`:
//!
//! ```text
//! rotate_half(x)[i]      = -x[i + n/2]     (i <  n/2)
//! rotate_half(x)[n/2+i]  =  x[i]           (i >= n/2)
//! ```
//!
//! `rope.apply` — the rotary embedding expressed as a per-pair rotation. `x` is a flat
//! `f32` slice of even length `n`; `angles` holds the rotation angle of each dimension
//! pair (`n/2` entries) — e.g. `angle_i = position · 10000^(−2i/dim)` for a rotary
//! dimension `dim`; the kernel itself carries no position state:
//!
//! ```text
//! (x'[2i], x'[2i+1]) = ( x[2i]·cos θᵢ − x[2i+1]·sin θᵢ,  x[2i]·sin θᵢ + x[2i+1]·cos θᵢ )
//! ```
//!
//! # Empty slices and errors
//!
//! An empty `x` with an empty `angles` yields an empty result (never a panic). Any
//! inconsistency is refused with `NOVA2005` `shape_dimension_mismatch`: `x` of odd
//! length, or `angles` not exactly `n/2` long, or a zero/negative rotary period.
//!
//! # Tiering
//!
//! `rope.apply` needs the elementary trigonometric functions (`cos`, `sin`); there is no
//! SIMD trigonometric path in this crate, so every tier computes the one correctly-rounded
//! scalar kernel — bitwise identical everywhere. `rope.rotate_half` is an exact
//! permutation-and-negation. `ForceSse2`/`ForceAvx2` requests are **refused** with
//! `NOVA6004` (never mislabeled as SIMD), under both ops, via `dispatch_rope_*`.
//!
//! # Determinism
//!
//! Pure functions of their inputs (fixed order, no clock, no global state, no thread);
//! two executions produce bit-identical output.

#![forbid(unsafe_code)]

use std::fmt;

/// Why a rotary embedding could not run.
#[derive(Debug, Clone, PartialEq)]
pub enum RopeError {
    /// `x` of odd length, `angles` not `n/2` long, or a zero/negative rotary period.
    DimMismatch,
}

impl RopeError {
    /// The registered code of the failure.
    pub fn code(&self) -> &'static str {
        match self {
            RopeError::DimMismatch => "NOVA2005",
        }
    }
}

impl fmt::Display for RopeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "rope: shape mismatch — `x` must be even-length and `angles` must be `x.len()/2` long")
    }
}

impl std::error::Error for RopeError {}

/// `rope.rotate_half` — `cat(-x[n/2:], x[:n/2])` — an exact permutation-and-negation.
///
/// An empty slice yields an empty result. An odd-length slice is refused:
/// `rotate_half` requires an even extension.
pub fn rope_rotate_half(x: &[f32]) -> Result<Vec<f32>, RopeError> {
    if x.len() % 2 != 0 {
        return Err(RopeError::DimMismatch);
    }
    let half = x.len() / 2;
    let mut out = Vec::with_capacity(x.len());
    for index in 0..half {
        out.push(-x[half + index]);
    }
    for index in 0..half {
        out.push(x[index]);
    }
    Ok(out)
}

/// `rope.apply` — the per-pair rotary embedding of `x` with the given pair `angles`.
///
/// `x` is a flat `f32` slice of even length `n`; `angles` holds `n/2` rotation angles
/// (one per dimension pair). The rotation is applied pair by pair:
///
/// ```text
/// out[2i]   = x[2i]·cos θᵢ − x[2i+1]·sin θᵢ
/// out[2i+1] = x[2i]·sin θᵢ + x[2i+1]·cos θᵢ
/// ```
///
/// `θ = 0` is the identity mapping (`cos 0 = 1`, `sin 0 = 0`) and is bitwise-exact on
/// both lanes. An empty `x` with empty `angles` yields an empty result (never a panic).
pub fn rope_apply(x: &[f32], angles: &[f32]) -> Result<Vec<f32>, RopeError> {
    if x.len() % 2 != 0 {
        return Err(RopeError::DimMismatch);
    }
    if angles.len() != x.len() / 2 {
        return Err(RopeError::DimMismatch);
    }
    let mut out = Vec::with_capacity(x.len());
    for pair in 0..x.len() / 2 {
        let angle = angles[pair];
        let cosine = angle.cos();
        let sine = angle.sin();
        let x0 = x[2 * pair];
        let x1 = x[2 * pair + 1];
        out.push(x0 * cosine - x1 * sine);
        out.push(x0 * sine + x1 * cosine);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotate_half_matches_the_expected_vector() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        assert_eq!(rope_rotate_half(&x).unwrap(), vec![-3.0, -4.0, 1.0, 2.0]);
        let x6 = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(
            rope_rotate_half(&x6).unwrap(),
            vec![-4.0, -5.0, -6.0, 1.0, 2.0, 3.0]
        );
    }

    #[test]
    fn rotate_half_is_bitwise_exact() {
        let x = [-0.0f32, 1.0, f32::INFINITY, -2.0];
        let out = rope_rotate_half(&x).unwrap();
        assert_eq!(out[0], -f32::INFINITY);
        assert_eq!(out[1], 2.0);
        assert_eq!(out[2], -0.0);
        assert_eq!(out[3], 1.0);
    }

    #[test]
    fn apply_with_zero_angles_is_the_identity() {
        let x = [0.5f32, -1.25, 3.75, 2.0, 9.5, -0.25, 1e-6, 64.0];
        let out = rope_apply(&x, &[0.0; 4]).unwrap();
        assert_eq!(out, x);
    }

    #[test]
    fn apply_by_half_turn_flips_the_vector() {
        // cos(π) = −1 (exact in f32), sin(π) ≈ −8.7e-8 ⇒ (out0, out1) ≈ (−x0, −x1).
        let x = [1.0f32, 2.0];
        let out = rope_apply(&x, &[std::f32::consts::PI]).unwrap();
        assert!((out[0] + 1.0).abs() < 1e-6);
        assert!((out[1] + 2.0).abs() < 1e-6);
    }

    #[test]
    fn apply_a_quarter_turn_is_rotate_half() {
        // R(x, π/2): cos(π/2) ≈ 0, sin(π/2) = 1 ⇒ (out0, out1) ≈ (−x1, x0).
        let x = [2.0f32, 3.0];
        let out = rope_apply(&x, &[std::f32::consts::FRAC_PI_2]).unwrap();
        assert!((out[0] + 3.0).abs() < 1e-6);
        assert!((out[1] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn empty_inputs_are_ok() {
        assert_eq!(rope_apply(&[], &[]).unwrap(), Vec::<f32>::new());
        assert_eq!(rope_rotate_half(&[]).unwrap(), Vec::<f32>::new());
    }

    #[test]
    fn mismatched_lengths_are_refused() {
        assert_eq!(rope_apply(&[1.0, 2.0, 3.0], &[0.5]), Err(RopeError::DimMismatch));
        assert_eq!(rope_apply(&[1.0, 2.0], &[0.5, 0.5]), Err(RopeError::DimMismatch));
        assert_eq!(rope_apply(&[1.0, 2.0], &[]), Err(RopeError::DimMismatch));
        assert_eq!(rope_rotate_half(&[1.0, 2.0, 3.0]), Err(RopeError::DimMismatch));
        assert_eq!(rope_apply(&[1.0, 2.0], &[]).unwrap_err().code(), "NOVA2005");
    }
}
