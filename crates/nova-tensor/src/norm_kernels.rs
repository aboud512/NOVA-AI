//! Normalization kernels for `f32` tensors — the `norm.*` operations.
//!
//! Implementations of `norm.rms` and `norm.layer` from `NOVA_IR_SPEC.md`
//! §6 and the tolerances of `TENSOR_ENGINE_SPEC.md` §7 (**relative `1e-5`**).
//!
//! * `norm.rms` — `x / sqrt(mean(x²) + ε) · scale`
//! * `norm.layer` — `(x - mean(x)) / sqrt(var(x) + ε) · scale + shift` —
//!   the variance is the **population** variance (`/ n`), as `norm.layer`
//!   is specified against the feeding reduction;
//! * `norm.batch` — `(x - mean_col) / sqrt(var_col + ε) · scale + shift` —
//!   the variance is the **population** variance (`/ n`), computed **per
//!   feature column across the batch** (batch-specific), not per row —
//!   the defining difference from `norm.layer`.
//!
//! # Input shape
//!
//! The input is a flat `&[f32]` carrying `rows × cols` row-major
//! elements; each row is normalised independently, and `scale` (and, for
//! `norm.layer`, `shift`) are broadcast per column. Rank and extent
//! mismatches are refused — never silently reshaped.
//!
//! # Errors
//!
//! * `DimMismatch` (`NOVA2005` `shape_dimension_mismatch`) — the input
//!   does not hold `rows × cols` elements, or `scale`/`shift` is not
//!   `cols` long, or a dimension is zero.
//! * `BadEps` (`NOVA2002` `value_out_of_range`) — `eps` is not finite or
//!   not strictly positive (a zero or negative `eps` makes the
//!   denominator meaningless).
//!
//! # Determinism
//!
//! The kernels are pure functions of their inputs (fixed order, no clock,
//! no global state, no thread); two executions produce bit-identical
//! output.

#![forbid(unsafe_code)]

use std::fmt;

/// Why a normalisation could not run.
#[derive(Debug, Clone, PartialEq)]
pub enum NormError {
    /// `rows × cols` does not hold, `scale`/`shift` is not `cols` long, or
    /// a dimension is zero.
    DimMismatch,
    /// `eps` is not finite and strictly positive.
    BadEps,
}

impl NormError {
    /// The registered code of the failure.
    pub fn code(&self) -> &'static str {
        match self {
            NormError::DimMismatch => "NOVA2005",
            NormError::BadEps => "NOVA2002",
        }
    }
}

impl fmt::Display for NormError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NormError::DimMismatch => {
                write!(f, "norm: shape mismatch — need rows × cols elements and a cols-long scale")
            }
            NormError::BadEps => write!(f, "norm: eps must be finite and strictly positive"),
        }
    }
}

impl std::error::Error for NormError {}

/// Shared validation for the row-major `rows × cols` layout with a
/// per-column `scale` (and optional `shift`). Shared by the reference
/// kernel and by the dispatch tier.
pub(crate) fn validate_rows(
    x: &[f32],
    rows: usize,
    cols: usize,
    scale: &[f32],
    shift: Option<&[f32]>,
    eps: f32,
) -> Result<(), NormError> {
    if rows == 0 || cols == 0 {
        return Err(NormError::DimMismatch);
    }
    let Some(expected) = rows.checked_mul(cols) else {
        return Err(NormError::DimMismatch);
    };
    if x.len() != expected {
        return Err(NormError::DimMismatch);
    }
    if scale.len() != cols {
        return Err(NormError::DimMismatch);
    }
    if let Some(shift) = shift {
        if shift.len() != cols {
            return Err(NormError::DimMismatch);
        }
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(NormError::BadEps);
    }
    Ok(())
}

/// `norm.rms` — `x / sqrt(mean(x²) + ε) · scale`, row by row.
///
/// `x` is `rows × cols` row-major elements; `scale` is broadcast per
/// column; each row is normalised independently.
pub fn rms_norm(
    x: &[f32],
    rows: usize,
    cols: usize,
    scale: &[f32],
    eps: f32,
) -> Result<Vec<f32>, NormError> {
    validate_rows(x, rows, cols, scale, None, eps)?;
    let mut out = vec![0.0f32; x.len()];
    let slice = |row: usize| &x[row * cols..(row + 1) * cols];
    for row in 0..rows {
        let slice = slice(row);
        let sum_sq: f32 = slice.iter().map(|v| v * v).sum();
        let mean_sq = sum_sq / cols as f32;
        let denom = (mean_sq + eps).sqrt();
        for col in 0..cols {
            out[row * cols + col] = slice[col] * scale[col] / denom;
        }
    }
    Ok(out)
}

/// `norm.layer` — `(x - mean(x)) / sqrt(var(x) + ε) · scale + shift`, row by row.
///
/// `var` is the population variance (`/ n`), as `norm.layer` is defined.
/// `x` is `rows × cols` row-major elements; `scale` and `shift` are
/// broadcast per column; each row is normalised independently.
pub fn layer_norm(
    x: &[f32],
    rows: usize,
    cols: usize,
    scale: &[f32],
    shift: &[f32],
    eps: f32,
) -> Result<Vec<f32>, NormError> {
    validate_rows(x, rows, cols, scale, Some(shift), eps)?;
    let mut out = vec![0.0f32; x.len()];
    let slice = |row: usize| &x[row * cols..(row + 1) * cols];
    for row in 0..rows {
        let slice = slice(row);
        let mean = slice.iter().sum::<f32>() / cols as f32;
        let var: f32 = slice
            .iter()
            .map(|v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            / cols as f32;
        let denom = (var + eps).sqrt();
        for col in 0..cols {
            out[row * cols + col] = (slice[col] - mean) / denom * scale[col] + shift[col];
        }
    }
    Ok(out)
}

/// `norm.batch` — `(x − mean) / sqrt(var + ε) · scale + shift`, column statistics.
///
/// `x` is `batch × features` row-major elements; each **feature column** is
/// normalized independently **across the batch** (population variance,
/// `/ batch`). `scale` (γ) and `shift` (β) are broadcast per column. A
/// batch of zero rows is refused (`NOVA2005`); `ε` must be finite and
/// positive (`NOVA2002`).
///
/// This is the classic batch-normalization forward pass of the inference
/// stack, with no running statistics state — the per-batch statistics of
/// the current call only (as `norm.batch` is specified against the feeding
/// reduction).
pub fn batch_norm(
    x: &[f32],
    batch: usize,
    features: usize,
    scale: &[f32],
    shift: &[f32],
    eps: f32,
) -> Result<Vec<f32>, NormError> {
    validate_rows(x, batch, features, scale, Some(shift), eps)?;
    let mut out = vec![0.0f32; x.len()];
    for col in 0..features {
        let mean: f32 = (0..batch)
            .map(|row| x[row * features + col])
            .sum::<f32>()
            / batch as f32;
        let var: f32 = (0..batch)
            .map(|row| {
                let d = x[row * features + col] - mean;
                d * d
            })
            .sum::<f32>()
            / batch as f32;
        let denom = (var + eps).sqrt();
        for row in 0..batch {
            out[row * features + col] =
                (x[row * features + col] - mean) / denom * scale[col] + shift[col];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mismatched_row_count_is_refused() {
        let x = [1.0f32; 3];
        assert_eq!(
            rms_norm(&x, 1, 4, &[1.0; 4], 1e-5),
            Err(NormError::DimMismatch)
        );
        assert_eq!(
            rms_norm(&x, 1, 2, &[1.0; 2], 1e-5),
            Err(NormError::DimMismatch)
        );
    }

    #[test]
    fn scale_wrong_length_is_refused() {
        let x = [1.0f32; 4];
        assert_eq!(
            rms_norm(&x, 1, 4, &[1.0; 3], 1e-5),
            Err(NormError::DimMismatch)
        );
        assert_eq!(
            layer_norm(&x, 1, 4, &[1.0; 4], &[1.0; 3], 1e-5),
            Err(NormError::DimMismatch)
        );
    }

    #[test]
    fn zero_rows_or_cols_is_refused() {
        assert_eq!(
            rms_norm(&[], 0, 4, &[1.0; 4], 1e-5),
            Err(NormError::DimMismatch)
        );
        assert_eq!(
            rms_norm(&[], 2, 0, &[], 1e-5),
            Err(NormError::DimMismatch)
        );
    }

    #[test]
    fn non_positive_or_nan_eps_is_refused() {
        let x = [1.0f32; 4];
        assert_eq!(
            rms_norm(&x, 1, 4, &[1.0; 4], 0.0),
            Err(NormError::BadEps)
        );
        assert_eq!(
            rms_norm(&x, 1, 4, &[1.0; 4], -1e-5),
            Err(NormError::BadEps)
        );
        assert_eq!(
            rms_norm(&x, 1, 4, &[1.0; 4], f32::NAN),
            Err(NormError::BadEps)
        );
    }

    #[test]
    fn constant_row_rms_norm_is_one_over_norm_times_scale() {
        // x = [3, 4]; mean(x²) = 12.5; denom = sqrt(12.5 + 1e-5) ≈ 3.5355…
        let out = rms_norm(&[3.0, 4.0], 1, 2, &[2.0, 2.0], 1e-5).unwrap();
        let denom = (12.5f32 + 1e-5).sqrt();
        assert_eq!(out[0], 3.0 * 2.0 / denom);
        assert_eq!(out[1], 4.0 * 2.0 / denom);
    }

    #[test]
    fn batch_norm_column_statistics_not_row_statistics() {
        // batch = 2, features = 2; col 0 = [1, 3], col 1 = [10, 20].
        let x = [1.0f32, 10.0, 3.0, 20.0];
        let out = batch_norm(&x, 2, 2, &[1.0, 1.0], &[0.0, 0.0], 1e-5).unwrap();
        let mean0 = 2.0f32;
        let var0 = ((1.0 - mean0) * (1.0 - mean0) + (3.0 - mean0) * (3.0 - mean0)) / 2.0;
        let denom0 = (var0 + 1e-5).sqrt();
        let mean1 = 15.0f32;
        let var1 = (25.0f32 + 25.0) / 2.0;
        let denom1 = (var1 + 1e-5).sqrt();
        assert_eq!(out[0], (1.0 - mean0) / denom0 * 1.0 + 0.0);
        assert_eq!(out[1], (10.0 - mean1) / denom1 * 1.0 + 0.0);
        assert_eq!(out[2], (3.0 - mean0) / denom0 * 1.0 + 0.0);
        assert_eq!(out[3], (20.0 - mean1) / denom1 * 1.0 + 0.0);
    }

    #[test]
    fn batch_norm_zero_batch_is_refused_not_a_panic() {
        assert_eq!(
            batch_norm(&[], 0, 4, &[1.0, 1.0, 1.0, 1.0], &[0.0, 0.0, 0.0, 0.0], 1e-5),
            Err(NormError::DimMismatch)
        );
        assert_eq!(
            batch_norm(&[], 2, 0, &[], &[], 1e-5),
            Err(NormError::DimMismatch)
        );
        assert_eq!(
            batch_norm(&[1.0; 4], 2, 2, &[1.0; 4], &[0.0; 4], 1e-5),
            Err(NormError::DimMismatch) // scale wrong length (4 vs features=2)
        );
        assert_eq!(
            batch_norm(&[1.0; 4], 2, 2, &[1.0; 2], &[0.0; 2], 0.0),
            Err(NormError::BadEps)
        );
        assert_eq!(
            batch_norm(&[1.0; 4], 2, 2, &[1.0; 2], &[0.0; 2], -1e-5).unwrap_err().code(),
            "NOVA2002"
        );
    }

    #[test]
    fn layer_norm_of_constant_row_centers_to_zero() {
        let out = layer_norm(&[7.0, 7.0, 7.0, 7.0], 1, 4, &[1.0; 4], &[0.0; 4], 1e-5).unwrap();
        for v in &out {
            assert!(v.abs() < 1e-6, "row should normalise to ~0, got {v}");
        }
    }
}
