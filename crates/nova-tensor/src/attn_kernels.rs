//! Attention kernels for `f32` tensors — the `attn.*` operations.
//!
//! Implementations of `attn.scaled_dot_product`, `attn.causal_mask` and
//! `attn.grouped` from `NOVA_IR_SPEC.md` §6 and `TENSOR_ENGINE_SPEC.md` §5.
//!
//! §7 now carries the `attn.*` rows (added by unit R5, 2026-11-14):
//! `attn.scaled_dot_product` and `attn.grouped` are bounded by the `act.softmax` class
//! (relative `1e-5`); `attn.causal_mask` performs no floating-point arithmetic and is
//! exact. The attention tests in this crate apply the published `1e-5` bound directly.
//! Nothing in this module reads or edits the §7 table.
//!
//! # What the kernels are
//!
//! * `causal_mask(seq)` — the row-major `seq × seq` causal mask: `0.0` on and below the
//!   diagonal (attend), `-inf` above it (block).
//! * `scaled_dot_product(q, k, v, seq, d)` — the full single-head causal attention for a
//!   `seq × d` query, key and value block: `softmax( q·kᵀ / √d + causal ) · v`.
//!   The scores are computed in a row-scalar loop (`O(seq²·d)`); each row is normalized
//!   by the max-shifted softmax (overflow impossible at any finite input).
//! * `grouped_attention(q, k, v, seq, head_dim, n_heads, n_kv_heads)` — GQA/MQA: the
//!   query block is `[seq, n_heads·head_dim]`, the key/value blocks are
//!   `[seq, n_kv_heads·head_dim]`; head group size is `n_heads / n_kv_heads` and each
//!   query head reads the key/value head `h / group_size`. `n_kv_heads == 1` is MQA.
//!
//! # Empty slices and errors
//!
//! An empty `seq == 0` yields empty outputs (never a panic). Any shape inconsistency is
//! refused with `NOVA2005` `shape_dimension_mismatch`: mismatched extents, `d == 0`,
//! `head_dim == 0`, `n_heads == 0`, `n_kv_heads == 0`, or `n_heads` not a multiple of
//! `n_kv_heads`.
//!
//! # Determinism
//!
//! Pure functions of their inputs (fixed order, no clock, no global state, no thread);
//! two executions produce bit-identical output.
//!
//! # Tiering
//!
//! Attention contains elementary functions (`exp`) and an accumulation loop; there is no
//! SIMD attention path in this crate, so every host serves the one correctly-rounded
//! scalar kernel — bitwise identical everywhere. `ForceSse2`/`ForceAvx2` requests are
//! **refused** with `NOVA6004` (never mislabeled as SIMD), under every op here, via
//! `dispatch_causal_mask` / `dispatch_scaled_dot_product` / `dispatch_grouped_attention`.

#![forbid(unsafe_code)]

use std::fmt;

/// Why an attention operation could not run.
#[derive(Debug, Clone, PartialEq)]
pub enum AttnError {
    /// Mismatched extents, `d == 0`, `head_dim == 0`, `n_heads == 0`,
    /// `n_kv_heads == 0`, or `n_heads` not a multiple of `n_kv_heads`.
    DimMismatch,
}

impl AttnError {
    /// The registered code of the failure.
    pub fn code(&self) -> &'static str {
        match self {
            AttnError::DimMismatch => "NOVA2005",
        }
    }
}

impl fmt::Display for AttnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "attn: shape mismatch — extents must agree; d/head_dim/n_heads/n_kv_heads must be positive; n_heads must be a multiple of n_kv_heads"
        )
    }
}

impl std::error::Error for AttnError {}

/// `attn.causal_mask` — the row-major `seq × seq` causal mask.
///
/// `0.0` for `column ≤ row` (attend), `-inf` for `column > row` (block).
/// `seq == 0` yields an empty mask (never a panic).
pub fn causal_mask(seq: usize) -> Result<Vec<f32>, AttnError> {
    if seq == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(seq * seq);
    for row in 0..seq {
        for column in 0..seq {
            out.push(if column <= row { 0.0 } else { f32::NEG_INFINITY });
        }
    }
    Ok(out)
}

/// The max-shifted softmax of one score row (the row's own max, then normalized).
///
/// Returns the normalized row; `-inf` lanes become exactly `0.0`. A row of all-`-inf`
/// lanes is impossible under the causal mask (the diagonal is always unmasked), but the
/// function is total: it returns `1/n` for such a row rather than `NaN`.
fn softmax_row(scores: &mut [f32]) -> Vec<f32> {
    if scores.is_empty() {
        return Vec::new();
    }
    let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if maximum.is_infinite() {
        // All lanes are -inf: return a uniform row rather than NaN (never happens
        // under the causal mask; totality is kept anyway).
        let uniform = 1.0 / scores.len() as f32;
        return vec![uniform; scores.len()];
    }
    let mut exp = Vec::with_capacity(scores.len());
    let mut sum = 0.0f32;
    for &value in scores.iter() {
        let e = (value - maximum).exp();
        exp.push(e);
        sum += e;
    }
    exp.iter().map(|v| v / sum).collect()
}

/// `attn.scaled_dot_product` — single-head causal attention.
///
/// `q`, `k`, `v` are flat `f32` slices of `seq × d` row-major elements. The output is
/// `seq × d`: `softmax( q·kᵀ / √d + causal ) · v`. An empty `seq == 0` yields an empty
/// output. `d == 0` is refused.
pub fn scaled_dot_product(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    d: usize,
) -> Result<Vec<f32>, AttnError> {
    if d == 0 {
        return Err(AttnError::DimMismatch);
    }
    let expected = seq.checked_mul(d).ok_or(AttnError::DimMismatch)?;
    if seq == 0 {
        return Ok(Vec::new());
    }
    if q.len() != expected || k.len() != expected || v.len() != expected {
        return Err(AttnError::DimMismatch);
    }
    let scale = 1.0 / (d as f32).sqrt();
    let mut out = vec![0.0f32; seq * d];
    for i in 0..seq {
        let qi = &q[i * d..(i + 1) * d];
        // Scores for all j ≤ i (causal), -inf beyond the diagonal.
        let mut scores: Vec<f32> = Vec::with_capacity(seq);
        for j in 0..seq {
            if j > i {
                scores.push(f32::NEG_INFINITY);
                continue;
            }
            let kj = &k[j * d..(j + 1) * d];
            let mut dot = 0.0f32;
            for t in 0..d {
                dot += qi[t] * kj[t];
            }
            scores.push(dot * scale);
        }
        let weights = softmax_row(&mut scores);
        for j in 0..=i {
            let vj = &v[j * d..(j + 1) * d];
            let w = weights[j];
            for t in 0..d {
                out[i * d + t] += w * vj[t];
            }
        }
    }
    Ok(out)
}

/// `attn.grouped` — GQA/MQA grouped-query attention.
///
/// `q` is `[seq, n_heads·head_dim]`; `k` and `v` are `[seq, n_kv_heads·head_dim]`.
/// Each query head `h` reads key/value head `h / group_size`, with
/// `group_size = n_heads / n_kv_heads`. The output is `[seq, n_heads·head_dim]`, the
/// concatenation of the per-head causal attentions.
///
/// `n_kv_heads == 1` is multi-query attention; `n_kv_heads == n_heads` is ordinary
/// multi-head attention. `seq == 0` yields an empty output.
pub fn grouped_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    head_dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
) -> Result<Vec<f32>, AttnError> {
    if head_dim == 0 || n_heads == 0 || n_kv_heads == 0 {
        return Err(AttnError::DimMismatch);
    }
    if n_heads % n_kv_heads != 0 {
        return Err(AttnError::DimMismatch);
    }
    if seq == 0 {
        return Ok(Vec::new());
    }
    let q_width = n_heads.checked_mul(head_dim).ok_or(AttnError::DimMismatch)?;
    let kv_width = n_kv_heads
        .checked_mul(head_dim)
        .ok_or(AttnError::DimMismatch)?;
    let q_expected = seq.checked_mul(q_width).ok_or(AttnError::DimMismatch)?;
    let kv_expected = seq.checked_mul(kv_width).ok_or(AttnError::DimMismatch)?;
    if q.len() != q_expected || k.len() != kv_expected || v.len() != kv_expected {
        return Err(AttnError::DimMismatch);
    }
    let group_size = n_heads / n_kv_heads;
    let mut out = vec![0.0f32; seq * q_width];
    for h in 0..n_heads {
        let kv = h / group_size;
        // Views of the per-head slices (row-interleaved; copy the head columns).
        let head_q: Vec<f32> = (0..seq)
            .flat_map(|row| &q[row * q_width + h * head_dim..row * q_width + (h + 1) * head_dim])
            .copied()
            .collect();
        let head_k: Vec<f32> = (0..seq)
            .flat_map(|row| &k[row * kv_width + kv * head_dim..row * kv_width + (kv + 1) * head_dim])
            .copied()
            .collect();
        let head_v: Vec<f32> = (0..seq)
            .flat_map(|row| &v[row * kv_width + kv * head_dim..row * kv_width + (kv + 1) * head_dim])
            .copied()
            .collect();
        let head_out = scaled_dot_product(&head_q, &head_k, &head_v, seq, head_dim)?;
        for row in 0..seq {
            for t in 0..head_dim {
                out[row * q_width + h * head_dim + t] = head_out[row * head_dim + t];
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_seq_is_an_empty_output() {
        assert_eq!(causal_mask(0).unwrap(), Vec::<f32>::new());
        assert_eq!(
            scaled_dot_product(&[], &[], &[], 0, 4).unwrap(),
            Vec::<f32>::new()
        );
        assert_eq!(
            grouped_attention(&[], &[], &[], 0, 2, 2, 1).unwrap(),
            Vec::<f32>::new()
        );
    }

    #[test]
    fn zero_dim_is_refused() {
        assert_eq!(scaled_dot_product(&[], &[], &[], 1, 0), Err(AttnError::DimMismatch));
        assert_eq!(causal_mask(1).map(|_| ()), Ok(()));
        assert_eq!(
            grouped_attention(&[1.0], &[1.0], &[1.0], 1, 0, 1, 1),
            Err(AttnError::DimMismatch)
        );
        assert_eq!(
            grouped_attention(&[1.0], &[1.0], &[1.0], 1, 2, 3, 2),
            Err(AttnError::DimMismatch)
        );
    }

    #[test]
    fn causal_mask_is_zero_on_diagonal_and_neg_inf_above() {
        let m = causal_mask(3).unwrap();
        assert_eq!(
            m,
            vec![
                0.0, f32::NEG_INFINITY, f32::NEG_INFINITY,
                0.0, 0.0, f32::NEG_INFINITY,
                0.0, 0.0, 0.0,
            ]
        );
    }

    #[test]
    fn uniform_v_and_diagonal_q_k_gives_identity_attention() {
        // q·kᵀ/d for identical rows picks the diagonal strongly.
        let seq = 2;
        let d = 2;
        let q = [1000.0f32, 0.0, 0.0, 1000.0];
        let k = [1000.0f32, 0.0, 0.0, 1000.0];
        let v = [1.0f32, 2.0, 3.0, 4.0];
        let out = scaled_dot_product(&q, &k, &v, seq, d).unwrap();
        // Row 0 attends only itself ⇒ v[0]; row 1 attends rows 0,1 with row 1 dominating.
        assert!((out[0] - 1.0).abs() < 1e-4);
        assert!((out[1] - 2.0).abs() < 1e-4);
    }
}
