//! C7 — safe dispatch for DART residual application.
//!
//! Applies `y[c] += activation(r) * bf16_decode(payload[r, c])` over one tile,
//! reading the F16 payload directly from its on-disk byte representation.
//! AVX2 processes 8 adjacent outputs per vector; the scalar loop is the
//! fallback and the bitwise reference.

use crate::avx2::apply_residual_gemv_avx2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidualPolicy {
    Auto,
    ForceScalar,
}

/// Apply one tile's residual contribution.
pub fn apply_residual_gemv(
    y: &mut [f32],
    bytes: &[u8],
    x: &[f32],
    k0: usize,
    k1: usize,
    n0: usize,
    n1: usize,
    n: usize,
    policy: ResidualPolicy,
) -> Result<(), ()> {
    if k1 > k0 && n1 > n0 {
        if bytes.len() < (k1 - k0) * (n1 - n0) * 2 || x.len() < k1 || y.len() < n {
            return Err(());
        }
    }
    if policy == ResidualPolicy::Auto
        && apply_residual_gemv_avx2(y, bytes, x, k0, k1, n0, n1, n)
    {
        return Ok(());
    }
    let mut index = 0usize;
    for r in k0..k1 {
        let activation = x[r];
        for c in n0..n1 {
            let bits = u16::from_le_bytes([bytes[index * 2], bytes[index * 2 + 1]]);
            let decoded = f32::from_bits((bits as u32) << 16);
            y[c] += activation * decoded;
            index += 1;
        }
    }
    Ok(())
}
