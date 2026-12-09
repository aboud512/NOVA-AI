//! Batched matrix multiplication — `matmul.bmm`.
//!
//! `batch` copies of `A_i × B_i` with `A_i` `(m × k)` and `B_i` `(k × n)`;
//! the output is `(batch × m × n)`, row-major contiguous. The leading batch
//! dimension is explicit — leading dims need not "broadcast" (§5 says
//! *leading dims broadcast*; this kernel implements the equal-extent case,
//! which is the only case expressible without extra shape math, and is the
//! one the engine consumes).
//!
//! The blocked path (`blocking::gemm_blocked`, 64×64 tiles, K-blocked at
//! 256) is used for every batch copy — one deterministic reduction order
//! over the whole operation, bitwise stable across executions and thread
//! counts. No `unsafe`, no SIMD intrinsic — every path is the blocked
//! reference path.
//!
//! # Errors and empty inputs
//!
//! * `DimMismatch` (`NOVA2005` `shape_dimension_mismatch`) — inconsistent
//!   buffer lengths.
//! * `batch == 0` or `m == 0` or `n == 0` → an **empty** result, never a
//!   panic.
//! * `k == 0` (zero inner extent) → `Ok` with a **zero matrix** — the
//!   accumulation over the empty `k` is the zero product, exactly how the
//!   blocked path behaves.
//!
//! # Tolerance
//!
//! §7 `matmul.gemm/bmm/gemv` — relative `1e-4` (the blocked accumulation
//! order); bitwise vs the direct reference for integer-valued fixtures.
//!
//! # Determinism
//!
//! Pure function of the inputs (fixed order, no clock, no global state;
//! the thread pool's deterministic reduce order).

#![forbid(unsafe_code)]

use std::fmt;

use crate::blocking::{gemm_blocked, ReduceOrder};

/// Why `matmul.bmm` could not run.
#[derive(Debug, Clone, PartialEq)]
pub enum BmmError {
    /// Inconsistent buffer lengths.
    DimMismatch,
}

impl BmmError {
    /// The registered code of the failure.
    pub fn code(&self) -> &'static str {
        match self {
            BmmError::DimMismatch => "NOVA2005",
        }
    }
}

impl fmt::Display for BmmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "matmul.bmm: shape mismatch — a must hold batch × m × k, b batch × k × n"
        )
    }
}

impl std::error::Error for BmmError {}

/// `matmul.bmm` — batched `C_i = A_i × B_i + C_i` (C starts at zero).
///
/// `a` is `[batch, m, k]`, `b` is `[batch, k, n]`; all indexing is
/// row-major contiguous, back to back. Returns `[batch, m, n]`.
pub fn bmm(
    a: &[f32],
    b: &[f32],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Result<Vec<f32>, BmmError> {
    let Some(a_expected) = batch.checked_mul(m).and_then(|v| v.checked_mul(k)) else {
        return Err(BmmError::DimMismatch);
    };
    let Some(b_expected) = batch.checked_mul(k).and_then(|v| v.checked_mul(n)) else {
        return Err(BmmError::DimMismatch);
    };
    let Some(out_expected) = batch.checked_mul(m).and_then(|v| v.checked_mul(n)) else {
        return Err(BmmError::DimMismatch);
    };
    if a.len() != a_expected || b.len() != b_expected {
        return Err(BmmError::DimMismatch);
    }
    if batch == 0 || m == 0 || n == 0 {
        return Ok(Vec::new());
    }
    if k == 0 {
        return Ok(vec![0.0f32; out_expected]);
    }
    let mut out = vec![0.0f32; out_expected];
    for batch_index in 0..batch {
        let a_start = batch_index * m * k;
        let b_start = batch_index * k * n;
        let c_start = batch_index * m * n;
        let a_slice = &a[a_start..a_start + m * k];
        let b_slice = &b[b_start..b_start + k * n];
        let c_slice = &mut out[c_start..c_start + m * n];
        // gemm_blocked's only failure mode is a buffer-too-small condition,
        // which cannot occur given the validated lengths — map defensively.
        gemm_blocked(m, k, n, a_slice, b_slice, c_slice, ReduceOrder::Deterministic)
            .map_err(|_| BmmError::DimMismatch)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_batch_and_zero_extents_are_empty_results() {
        assert_eq!(bmm(&[], &[], 0, 2, 2, 2).unwrap(), Vec::<f32>::new());
        assert_eq!(bmm(&[], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 1, 0, 2, 3).unwrap(), Vec::<f32>::new());
        assert_eq!(bmm(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[], 1, 2, 3, 0).unwrap(), Vec::<f32>::new());
    }

    #[test]
    fn zero_inner_k_yields_a_zero_matrix() {
        let out = bmm(&[], &[], 2, 2, 0, 3).unwrap();
        assert_eq!(out, vec![0.0; 2 * 2 * 3]);
    }

    #[test]
    fn mismatched_buffers_are_refused() {
        assert_eq!(bmm(&[1.0, 2.0], &[1.0], 1, 2, 2, 2), Err(BmmError::DimMismatch));
        assert_eq!(bmm(&[1.0], &[1.0], 2, 1, 1, 1), Err(BmmError::DimMismatch));
    }

    #[test]
    fn integer_fixtures_are_exact() {
        // a = [[2, 1], [0, 3]], b = [[1, 4], [5, 6]] → c = [[7, 14], [15, 18]]
        let a = [2.0f32, 1.0, 0.0, 3.0];
        let b = [1.0f32, 4.0, 5.0, 6.0];
        let out = bmm(&a, &b, 1, 2, 2, 2).unwrap();
        assert_eq!(out, vec![7.0, 14.0, 15.0, 18.0]);
        // Two batches, identical → duplicated result.
        let out2 = bmm(&[2.0f32, 1.0, 0.0, 3.0, 2.0, 1.0, 0.0, 3.0], &[1.0f32, 4.0, 5.0, 6.0, 1.0, 4.0, 5.0, 6.0], 2, 2, 2, 2).unwrap();
        assert_eq!(out2, vec![7.0, 14.0, 15.0, 18.0, 7.0, 14.0, 15.0, 18.0]);
    }
}
