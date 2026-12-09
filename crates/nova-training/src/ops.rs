//! Primitive tensor operations and their local derivatives — mirrors of
//! the kernels in `nova-tensor`, written scalar-wise or through the same
//! dispatchers, in the same operation order.
//!
//! Every primitive has its **local** derivative next to it; the chain rule
//! that wires them into the §4-shaped graph lives in [`crate::backward`].
//! Layouts are row-major flat `f32` throughout. No allocation of temporary
//! workspaces is guaranteed; all sizes here are tiny (≤ a few thousand
//! elements per op on this corpus).

use nova_tensor::{dispatch_arith, gemm_blocked, ArithOp, Policy, ReduceOrder};

// ---------- matmul ----------

/// `a (m×k) · b (k×n)` → `m×n`, row-major, deterministic tile fold.
pub(crate) fn matmul_forward(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    gemm_blocked(m, k, n, a, b, &mut c, ReduceOrder::Deterministic)
        .expect("shape contract upheld by the caller");
    c
}

/// `f(a) = a·b` → `dL/da = dOut·bᵀ`. `dout` is `m×n`, `b` is `k×n`.
#[allow(dead_code)]
/// Mandated mirror op — present for completeness and for the finite-difference suite's reach;
/// the §4 graph lowers its softmax/gate paths to the same arithmetic inline on the causal windows.
pub(crate) fn matmul_grad_a(dout: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let b_t = transpose(b, k, n); // [n, k]
    matmul_forward(dout, &b_t, m, n, k)
}

/// `f(b) = a·b` → `dL/db = aᵀ·dOut`. `dout` is `m×n`, `a` is `m×k`.
#[allow(dead_code)]
/// Mandated mirror op — present for completeness and for the finite-difference suite's reach;
/// the §4 graph lowers its softmax/gate paths to the same arithmetic inline on the causal windows.
pub(crate) fn matmul_grad_b(dout: &[f32], a: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let a_t = transpose(a, m, k); // [k, m]
    matmul_forward(&a_t, dout, k, m, n)
}

/// Transpose a row-major matrix. Pure data movement.
pub(crate) fn transpose(input: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; input.len()];
    for row in 0..rows {
        for col in 0..cols {
            out[col * rows + row] = input[row * cols + col];
        }
    }
    out
}

/// Gather rows of `table` by `indices` — the embedding lookup. Pure data movement.
pub(crate) fn gather_rows(table: &[f32], rows: usize, row_width: usize, indices: &[u32]) -> Vec<f32> {
    let mut out = vec![0.0f32; indices.len() * row_width];
    for (out_row, &index) in indices.iter().enumerate() {
        let src = index as usize * row_width;
        out[out_row * row_width..(out_row + 1) * row_width]
            .copy_from_slice(&table[src..src + row_width]);
    }
    let _ = rows;
    out
}

/// Gradient of `gather_rows` — scatter-add the row gradients back into a
/// `table`-shaped buffer. `dtable[id] += dout[i]` for each gathered index `i`.
pub(crate) fn gather_rows_grad(dtable: &mut [f32], row_width: usize, dout: &[f32], indices: &[u32]) {
    for (out_row, &index) in indices.iter().enumerate() {
        let dst = index as usize * row_width;
        for col in 0..row_width {
            dtable[dst + col] += dout[out_row * row_width + col];
        }
    }
}

// ---------- elementwise rows ----------

/// `a + b` elementwise (row-major). Gradient wrt each operand is `dOut`.
pub(crate) fn add_rows(a: &[f32], b: &[f32]) -> Vec<f32> {
    let (out, _) = dispatch_arith(a, Some(b), ArithOp::Add, Policy::Auto).expect("shape contract");
    out
}

/// `x * y` elementwise. Gradients: `dL/dx = dOut·y`, `dL/dy = dOut·x`.
pub(crate) fn mul_rows(a: &[f32], b: &[f32]) -> Vec<f32> {
    let (out, _) = dispatch_arith(a, Some(b), ArithOp::Mul, Policy::Auto).expect("shape contract");
    out
}

/// `alpha * x` elementwise. Gradient: `dL/dx = alpha * dOut`.
pub(crate) fn scale_rows(x: &[f32], alpha: f32) -> Vec<f32> {
    let alpha_v = vec![alpha; x.len()];
    let (out, _) = dispatch_arith(x, Some(&alpha_v), ArithOp::Mul, Policy::Auto).expect("shape contract");
    out
}

// ---------- RMSNorm (scale only; same order as nova-tensor) ----------

/// `y = x * scale / denom`, `denom = sqrt(mean(row squares) + eps)`.
/// Returns `(out, denoms)` — `denoms` carries one `sqrt` per row, reused by the gradient.
pub(crate) fn rmsnorm_fwd(x: &[f32], rows: usize, cols: usize, scale: &[f32], eps: f32) -> (Vec<f32>, Vec<f32>) {
    let mut out = vec![0.0f32; x.len()];
    let mut denoms = Vec::with_capacity(rows);
    for row in 0..rows {
        let slice = &x[row * cols..(row + 1) * cols];
        let sum_sq: f32 = slice.iter().map(|v| v * v).sum();
        let denom = (sum_sq / cols as f32 + eps).sqrt();
        denoms.push(denom);
        for col in 0..cols {
            out[row * cols + col] = slice[col] * scale[col] / denom;
        }
    }
    (out, denoms)
}

/// Gradient of RMSNorm wrt `x` and wrt `scale`. Returns `(dx, dscale)`.
pub(crate) fn rmsnorm_grad(
    g: &[f32],
    x: &[f32],
    scale: &[f32],
    denoms: &[f32],
    rows: usize,
    cols: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut dx = vec![0.0f32; x.len()];
    let mut dscale = vec![0.0f32; cols];
    for row in 0..rows {
        let xs = &x[row * cols..(row + 1) * cols];
        let gs = &g[row * cols..(row + 1) * cols];
        let denom = denoms[row];
        let mut dot = 0.0f32;
        for col in 0..cols {
            dot += xs[col] * scale[col] * gs[col];
        }
        for col in 0..cols {
            let w_g = scale[col] * gs[col];
            dx[row * cols + col] = w_g / denom - xs[col] * dot / (cols as f32 * denom * denom * denom);
            dscale[col] += gs[col] * xs[col] / denom;
        }
    }
    (dx, dscale)
}

// ---------- softmax (rows) ----------

/// Row-wise softmax over whole rows. Same max-fold and exp order as `nova-tensor`.
#[allow(dead_code)]
/// Mandated mirror op — present for completeness and for the finite-difference suite's reach;
/// the §4 graph lowers its softmax/gate paths to the same arithmetic inline on the causal windows.
pub(crate) fn softmax_rows(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for row in 0..rows {
        let slice = &x[row * cols..(row + 1) * cols];
        let maximum = slice.iter().copied().fold(f32::MIN, f32::max);
        let exp: Vec<f32> = slice.iter().map(|v| (*v - maximum).exp()).collect();
        let sum: f32 = exp.iter().sum();
        for col in 0..cols {
            out[row * cols + col] = exp[col] / sum;
        }
    }
    out
}

/// `dL/dx` given `p = softmax(x)` and `dL/dp`.
#[allow(dead_code)]
/// Mandated mirror op — present for completeness and for the finite-difference suite's reach;
/// the §4 graph lowers its softmax/gate paths to the same arithmetic inline on the causal windows.
pub(crate) fn softmax_grad_rows(p: &[f32], gout: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dx = vec![0.0f32; p.len()];
    for row in 0..rows {
        let ps = &p[row * cols..(row + 1) * cols];
        let gs = &gout[row * cols..(row + 1) * cols];
        let dot: f32 = ps.iter().zip(gs).map(|(p, g)| p * g).sum();
        for col in 0..cols {
            dx[row * cols + col] = ps[col] * (gs[col] - dot);
        }
    }
    dx
}

// ---------- activations ----------

/// The scalar sigmoid, branch-free (never overflows). Mirrors `nova-tensor`'s correctly-rounded scalar path.
#[inline(always)]
fn sigmoid_one(v: f32) -> f32 {
    if v >= 0.0 {
        1.0 / (1.0 + (-v).exp())
    } else {
        let e = v.exp();
        e / (1.0 + e)
    }
}

/// `silu(x) = x * sigmoid(x)`. Local derivative: `sigmoid(x) * (1 + x * (1 - sigmoid(x)))`.
pub(crate) fn silu(x: &[f32]) -> Vec<f32> {
    let s: Vec<f32> = x.iter().map(|&v| sigmoid_one(v)).collect();
    mul_rows(x, &s)
}

/// `silu'(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x)))`.
pub(crate) fn silu_grad(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let s = sigmoid_one(v);
            s * (1.0 + v * (1.0 - s))
        })
        .collect()
}

/// `gelu(x)` — tanh approximation (mirrors `nova-tensor` `act.gelu`).
#[allow(dead_code)]
/// Mandated mirror op — present for completeness and for the finite-difference suite's reach;
/// the §4 graph lowers its softmax/gate paths to the same arithmetic inline on the causal windows.
pub(crate) fn gelu_tanh(x: &[f32]) -> Vec<f32> {
    const SQRT_2_OVER_PI: f32 = 0.797_884_560_803_865_4;
    x.iter()
        .map(|&v| {
            let inner = SQRT_2_OVER_PI * (v + 0.044_715 * v * v * v);
            0.5 * v * (1.0 + inner.tanh())
        })
        .collect()
}

/// SwiGLU: `gate * silu(up)`, elementwise. Mirrors `nova-tensor` `act.swiglu`.
pub(crate) fn swiglu_forward(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter().zip(up).map(|(&g, &u)| g * u * sigmoid_one(u)).collect()
}

// ---------- RoPE ----------

/// The per-pair RoPE rotation (same arithmetic as `rope_apply`).
pub(crate) fn rope_apply(x: &[f32], angles: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for pair in 0..x.len() / 2 {
        let angle = angles[pair];
        let cos = angle.cos();
        let sin = angle.sin();
        let x0 = x[2 * pair];
        let x1 = x[2 * pair + 1];
        out.push(x0 * cos - x1 * sin);
        out.push(x0 * sin + x1 * cos);
    }
    out
}

/// The inverse rotation (`rope_apply` with the angle negated):
/// `[x0*cos + x1*sin, -x0*sin + x1*cos]` per pair.
pub(crate) fn rope_inverse_apply(x: &[f32], angles: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for pair in 0..x.len() / 2 {
        let angle = angles[pair];
        let cos = angle.cos();
        let sin = angle.sin();
        let x0 = x[2 * pair];
        let x1 = x[2 * pair + 1];
        out.push(x0 * cos + x1 * sin);
        out.push(-x0 * sin + x1 * cos);
    }
    out
}

/// The per-pair RoPE angles for one position — derivation lives in code.
pub(crate) fn rope_angles(position: usize, head_dim: usize, theta: f32) -> Vec<f32> {
    let pairs = head_dim / 2;
    (0..pairs)
        .map(|index| {
            let exponent = -2.0 * index as f32 / head_dim as f32;
            position as f32 * theta.powf(exponent)
        })
        .collect()
}

// ---------- sanity tests ----------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_applies_and_inverts_roundtrip() {
        let x = vec![1.0f32, -2.0, 3.0, 4.0, -5.0, 6.0, 7.0, 8.0];
        let angles = rope_angles(3, 8, 10000.0);
        let rotated = rope_apply(&x, &angles);
        let back = rope_inverse_apply(&rotated, &angles);
        for (a, b) in x.iter().zip(back.iter()) {
            assert!((a - b).abs() < 1e-4, "rope roundtrip drifted: {a} vs {b}");
        }
    }

    #[test]
    fn swiglu_matches_gate_times_silu() {
        let gate = vec![2.0f32, 0.5, -3.0, 1.5];
        let up = vec![0.25f32, -1.0, 2.0, 1.0];
        let out = swiglu_forward(&gate, &up);
        let sigmoid = |v: f32| 1.0f32 / (1.0f32 + (-v).exp());
        for i in 0..gate.len() {
            assert!((out[i] - gate[i] * up[i] * sigmoid(up[i])).abs() < 1e-6 * gate[i].abs().max(1.0));
        }
    }

    #[test]
    fn rmsnorm_grad_matches_finite_difference() {
        let x = vec![1.0f32, -2.0, 3.0, 0.5, -0.25, 1.5, 2.0, -1.0];
        let scale = vec![0.7f32, 1.3, 0.9, 1.1, 0.6, 1.6, 0.8, 1.2];
        let (_, denoms) = rmsnorm_fwd(&x, 2, 4, &scale, 1e-6);
        let g = vec![0.11f32, -0.23, 0.45, 0.09, -0.31, 0.17, 0.28, -0.04];
        let (dx, _) = rmsnorm_grad(&g, &x, &scale, &denoms, 2, 4);
        let eps = 1e-2f32;
        for i in 0..x.len() {
            let mut xp = x.clone();
            xp[i] += eps;
            let (fp, _) = rmsnorm_fwd(&xp, 2, 4, &scale, 1e-6);
            let up_loss: f32 = fp.iter().zip(g.iter()).map(|(a, b)| a * b).sum();
            xp[i] -= 2.0 * eps;
            let (fm, _) = rmsnorm_fwd(&xp, 2, 4, &scale, 1e-6);
            let dn_loss: f32 = fm.iter().zip(g.iter()).map(|(a, b)| a * b).sum();
            let numeric = (up_loss - dn_loss) / (2.0 * eps);
            assert!(
                (dx[i] - numeric).abs() < 5e-2 * dx[i].abs().max(1e-2),
                "rmsnorm grad mismatch at {i}: analytic {} numeric {numeric}",
                dx[i]
            );
        }
    }
}
