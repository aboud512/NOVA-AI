//! The chain rule, written out by hand for the §4-shaped architecture
//! (id `2`).
//!
//! **No tape, no generic graph, no dynamic dispatch.** The forward pass
//! stores the exact intermediates the backward equations reference, and the
//! backward equations mirror `real_forward`'s construction order in reverse.
//! Every step is a matrix identity the reader can verify against the
//! elementary ops in [`crate::ops`]. Cross-checks against central finite
//! differences live in `tests/training.rs`.
//!
//! # The graph (forward)
//!
//! ```text
//! h ← embed[ids]                                        (data movement)
//! for L in {0, 1, 2, 3}:
//!     hn    = rmsnorm(h, norm_attn[L], eps)              (save hn, denoms_attn)
//!     q     = hn · W_qᵀ ; k = hn · W_kᵀ ; v = hn · W_vᵀ  (Q/K/V projections)
//!     q_r   = rope(q) ; k_r = rope(k)                   (RoPE on q, k per head)
//!     per head: scores = q_r·k_rᵀ · 0.25                  (causal row windows)
//!     p     = softmax(scores)                            (save p)
//!     a     = p · v ; o = concat(a) · W_oᵀ                (output projection)
//!     h     = h + o                                       (residual)
//!     hn2   = rmsnorm(h, norm_ffn[L], eps)               (save hn2, denoms_ffn)
//!     gate  = hn2 · W_gateᵀ ; up = hn2 · W_upᵀ
//!     z     = swiglu(gate, up) = gate · silu(up)
//!     down  = z · W_downᵀ ; h = h + down                  (residual)
//! h_f       = rmsnorm(h, final_norm, eps)                (save h_f, denoms_fj)
//! logits    = h_f · embedᵀ                                 (tied)
//! ```
//!
//! The backward equations below traverse the graph in exactly the mirror
//! order. `dW` for each matrix is `dOutᵀ · input`, the embedded literal.

use nova_errors::Diagnostic;

use crate::loss::cross_entropy_with_logits;
use crate::ops::{
    add_rows, matmul_forward, rmsnorm_fwd, rmsnorm_grad, rope_angles, rope_apply, rope_inverse_apply,
    swiglu_forward, transpose, silu, silu_grad,
};
use crate::train::{
    FFN_WIDTH, HEAD_DIM, HEADS, HIDDEN, KV_HEADS, KV_WIDTH, LAYERS, RMSNORM_EPS, ROPE_THETA,
    VOCAB, TrainParams,
};

/// The full gradient vector, laid out exactly like [`TrainParams`] (the
/// fixed order both Adam state and the parameter buffers use).
#[derive(Debug, Clone)]
pub struct ParamsGrad {
    pub embed: Vec<f32>,
    pub final_norm: Vec<f32>,
    pub norm_attn: [Vec<f32>; LAYERS],
    pub norm_ffn: [Vec<f32>; LAYERS],
    pub q: [Vec<f32>; LAYERS],
    pub k: [Vec<f32>; LAYERS],
    pub v: [Vec<f32>; LAYERS],
    pub o: [Vec<f32>; LAYERS],
    pub gate: [Vec<f32>; LAYERS],
    pub up: [Vec<f32>; LAYERS],
    pub down: [Vec<f32>; LAYERS],
}

impl ParamsGrad {
    /// A zeroed optimiser state — the initial Adam moments of a fresh run.
    /// Public so checkpoint writers/readers can reconstruct resume state
    /// in tests and in the resume path; the training loop creates its own
    /// internally and never exposes it from `train()`.
    pub fn zeros() -> Self {
        Self {
            embed: vec![0.0; VOCAB * HIDDEN],
            final_norm: vec![0.0; HIDDEN],
            norm_attn: std::array::from_fn(|_| vec![0.0; HIDDEN]),
            norm_ffn: std::array::from_fn(|_| vec![0.0; HIDDEN]),
            q: std::array::from_fn(|_| vec![0.0; HIDDEN * HIDDEN]),
            k: std::array::from_fn(|_| vec![0.0; KV_WIDTH * HIDDEN]),
            v: std::array::from_fn(|_| vec![0.0; KV_WIDTH * HIDDEN]),
            o: std::array::from_fn(|_| vec![0.0; HIDDEN * HIDDEN]),
            gate: std::array::from_fn(|_| vec![0.0; FFN_WIDTH * HIDDEN]),
            up: std::array::from_fn(|_| vec![0.0; FFN_WIDTH * HIDDEN]),
            down: std::array::from_fn(|_| vec![0.0; HIDDEN * FFN_WIDTH]),
        }
    }

    /// The fixed iteration order of parameter blocks — same order as [`crate::train::for_each_param_block`].
    pub(crate) fn blocks(&self) -> Vec<&[f32]> {
        let mut blocks: Vec<&[f32]> = Vec::with_capacity(52);
        blocks.push(&self.embed);
        blocks.push(&self.final_norm);
        for layer in 0..LAYERS {
            blocks.push(&self.norm_attn[layer]);
            blocks.push(&self.norm_ffn[layer]);
            blocks.push(&self.q[layer]);
            blocks.push(&self.k[layer]);
            blocks.push(&self.v[layer]);
            blocks.push(&self.o[layer]);
            blocks.push(&self.gate[layer]);
            blocks.push(&self.up[layer]);
            blocks.push(&self.down[layer]);
        }
        blocks
    }

    /// Mutable half of `blocks` — the same order, for Adam's update.
    pub(crate) fn blocks_mut(&mut self) -> Vec<&mut [f32]> {
        let mut blocks: Vec<&mut [f32]> = Vec::with_capacity(38);
        blocks.push(&mut self.embed);
        blocks.push(&mut self.final_norm);
        let mut norm_attn = self.norm_attn.iter_mut();
        let mut norm_ffn = self.norm_ffn.iter_mut();
        let mut q = self.q.iter_mut();
        let mut k = self.k.iter_mut();
        let mut v = self.v.iter_mut();
        let mut o = self.o.iter_mut();
        let mut gate = self.gate.iter_mut();
        let mut up = self.up.iter_mut();
        let mut down = self.down.iter_mut();
        for _ in 0..LAYERS {
            blocks.push(norm_attn.next().expect("layers match"));
            blocks.push(norm_ffn.next().expect("layers match"));
            blocks.push(q.next().expect("layers match"));
            blocks.push(k.next().expect("layers match"));
            blocks.push(v.next().expect("layers match"));
            blocks.push(o.next().expect("layers match"));
            blocks.push(gate.next().expect("layers match"));
            blocks.push(up.next().expect("layers match"));
            blocks.push(down.next().expect("layers match"));
        }
        blocks
    }
}

/// Loss and gradient for one window. `targets` are the right-shifted
/// `ids`; `ids` are the window inputs.
#[doc(hidden)]
pub fn loss_and_grads(
    params: &TrainParams,
    ids: &[u32],
    targets: &[u32],
) -> Result<(f32, ParamsGrad), Diagnostic> {
    if ids.len() != targets.len() {
        return Err(Diagnostic::new(
            "NOVA2005",
            format!("ids and targets differ in length ({} vs {})", ids.len(), targets.len()),
        ));
    }
    let n = ids.len();
    if n == 0 {
        return Err(Diagnostic::new("NOVA2104", "the training window must contain at least one token"));
    }
    let group = HEADS / KV_HEADS; // 2

    let mut h = crate::ops::gather_rows(&params.embed, VOCAB, HIDDEN, ids);

    let mut h_layers: Vec<Vec<f32>> = Vec::with_capacity(LAYERS + 1);
    let mut h_res1_all: Vec<Vec<f32>> = Vec::with_capacity(LAYERS);
    let mut hn_v: Vec<Vec<f32>> = Vec::with_capacity(LAYERS);
    let mut hn2_v: Vec<Vec<f32>> = Vec::with_capacity(LAYERS);
    let mut denom_attn: Vec<Vec<f32>> = Vec::with_capacity(LAYERS);
    let mut denom_ffn: Vec<Vec<f32>> = Vec::with_capacity(LAYERS);
    let mut q_rope_v: Vec<Vec<f32>> = Vec::with_capacity(LAYERS);
    let mut k_rope_v: Vec<Vec<f32>> = Vec::with_capacity(LAYERS);
    let mut v_proj_v: Vec<Vec<f32>> = Vec::with_capacity(LAYERS);
    let mut p_heads_v: Vec<Vec<Vec<f32>>> = Vec::with_capacity(LAYERS);
    let mut attn_out_v: Vec<Vec<f32>> = Vec::with_capacity(LAYERS);
    let mut gate_v: Vec<Vec<f32>> = Vec::with_capacity(LAYERS);
    let mut up_v: Vec<Vec<f32>> = Vec::with_capacity(LAYERS);
    let mut z_v: Vec<Vec<f32>> = Vec::with_capacity(LAYERS);

    h_layers.push(h.clone());

    for layer in 0..LAYERS {
        // ---- pre-norm (attention) ----
        let (hn, d_attn) = rmsnorm_fwd(&h, n, HIDDEN, &params.norm_attn[layer], RMSNORM_EPS);
        let q = matmul_forward(&hn, &transpose(&params.q[layer], HIDDEN, HIDDEN), n, HIDDEN, HIDDEN);
        let k = matmul_forward(&hn, &transpose(&params.k[layer], KV_WIDTH, HIDDEN), n, HIDDEN, KV_WIDTH);
        let v = matmul_forward(&hn, &transpose(&params.v[layer], KV_WIDTH, HIDDEN), n, HIDDEN, KV_WIDTH);

        // ---- RoPE (q, k per head) ----
        let mut q_rope = vec![0.0f32; n * HIDDEN];
        let mut k_rope = vec![0.0f32; n * KV_WIDTH];
        for row in 0..n {
            let angles = rope_angles(row, HEAD_DIM, ROPE_THETA);
            for head in 0..HEADS {
                let start = row * HIDDEN + head * HEAD_DIM;
                let rotated = rope_apply(&q[start..start + HEAD_DIM], &angles);
                q_rope[start..start + HEAD_DIM].copy_from_slice(&rotated);
            }
            for kv_head in 0..KV_HEADS {
                let start = row * KV_WIDTH + kv_head * HEAD_DIM;
                let rotated = rope_apply(&k[start..start + HEAD_DIM], &angles);
                k_rope[start..start + HEAD_DIM].copy_from_slice(&rotated);
            }
        }

        // ---- grouped-query attention, causal ----
        let mut attn_out = vec![0.0f32; n * HIDDEN];
        let mut p_heads = Vec::with_capacity(HEADS);
        for head in 0..HEADS {
            let kv = head / group;
            let mut p_head = vec![0.0f32; n * n];
            for row in 0..n {
                let mut s_row = vec![0.0f32; row + 1];
                for j in 0..=row {
                    let mut dot = 0.0f32;
                    for t in 0..HEAD_DIM {
                        let qs = row * HIDDEN + head * HEAD_DIM + t;
                        let ks = j * KV_WIDTH + kv * HEAD_DIM + t;
                        dot += q_rope[qs] * k_rope[ks];
                    }
                    s_row[j] = dot; // scaled below by the mandated 0.25 via scale_rows
                }
                let s_row = crate::ops::scale_rows(&s_row, 0.25f32); // sqrt(16) == 4 exactly
                let mut scores = vec![0.0f32; row + 1];
                let maximum = s_row.iter().copied().fold(f32::MIN, f32::max);
                let exp: Vec<f32> = s_row.iter().map(|v| (*v - maximum).exp()).collect();
                let sum: f32 = exp.iter().sum();
                for col in 0..=row {
                    scores[col] = exp[col] / sum;
                }
                p_head[row * n..row * n + row + 1].copy_from_slice(&scores);
            }
            // a = p_head · v_kv ; head outputs written into the concat buffer
            let mut a = vec![0.0f32; n * HEAD_DIM];
            for i in 0..n {
                for d in 0..HEAD_DIM {
                    let mut acc = 0.0f32;
                    for j in 0..=i {
                        let w = p_head[i * n + j];
                        if w != 0.0 {
                            acc += w * v[j * KV_WIDTH + kv * HEAD_DIM + d];
                        }
                    }
                    a[i * HEAD_DIM + d] = acc;
                }
            }
            for i in 0..n {
                let w = &a[i * HEAD_DIM..(i + 1) * HEAD_DIM];
                let dst = row_offset(i, HIDDEN) + head * HEAD_DIM;
                attn_out[dst..dst + HEAD_DIM].copy_from_slice(w);
            }
            p_heads.push(p_head);
        }

        let o = matmul_forward(&attn_out, &transpose(&params.o[layer], HIDDEN, HIDDEN), n, HIDDEN, HIDDEN);
        let h_res1 = add_rows(&h, &o);

        // ---- pre-norm (feed-forward) ----
        let (hn2, d_ffn) = rmsnorm_fwd(&h_res1, n, HIDDEN, &params.norm_ffn[layer], RMSNORM_EPS);
        let gate = matmul_forward(&hn2, &transpose(&params.gate[layer], FFN_WIDTH, HIDDEN), n, HIDDEN, FFN_WIDTH);
        let up = matmul_forward(&hn2, &transpose(&params.up[layer], FFN_WIDTH, HIDDEN), n, HIDDEN, FFN_WIDTH);
        let z = swiglu_forward(&gate, &up);
        let down = matmul_forward(&z, &transpose(&params.down[layer], HIDDEN, FFN_WIDTH), n, FFN_WIDTH, HIDDEN);
        let h_next = add_rows(&h_res1, &down);

        hn_v.push(hn);
        denom_attn.push(d_attn);
        hn2_v.push(hn2);
        denom_ffn.push(d_ffn);
        q_rope_v.push(q_rope);
        k_rope_v.push(k_rope);
        v_proj_v.push(v);
        p_heads_v.push(p_heads);
        attn_out_v.push(attn_out);
        gate_v.push(gate);
        up_v.push(up);
        z_v.push(z);
        h_res1_all.push(h_res1);
        h = h_next;
        h_layers.push(h.clone());
    }

    // ---- final norm, tied output projection ----
    let (h_f, denom_fj) = rmsnorm_fwd(&h, n, HIDDEN, &params.final_norm, RMSNORM_EPS);
    let logits = matmul_forward(&h_f, &transpose(&params.embed, VOCAB, HIDDEN), n, HIDDEN, VOCAB);

    let (loss, dlogits) = cross_entropy_with_logits(&logits, targets, n, VOCAB);

    // ==================== BACKWARD ====================
    let mut grads = ParamsGrad::zeros();

    // logits = h_f · embedᵀ  (tied embeddings)
    let dh_f = matmul_forward(&dlogits, &params.embed, n, VOCAB, HIDDEN);
    let d_embed_head = matmul_forward(&transpose(&dlogits, n, VOCAB), &h_f, VOCAB, n, HIDDEN);
    grads.embed.iter_mut().zip(d_embed_head.iter()).for_each(|(dst, src)| *dst += src);

    // Final RMSNorm backward
    let (dh_out4, d_final_norm) = rmsnorm_grad(&dh_f, &h, &params.final_norm, &denom_fj, n, HIDDEN);
    grads.final_norm.iter_mut().zip(d_final_norm.iter()).for_each(|(dst, src)| *dst += src);
    let mut dh = dh_out4;

    for layer in (0..LAYERS).rev() {
        // ---- residual from h_res1 + down: a share of `dh` flows straight to h_res1 ----
        let dh_res1 = dh.clone();
        // ---- down = z·W_downᵀ backward ----
        let dz = matmul_forward(&dh, &params.down[layer], n, HIDDEN, FFN_WIDTH);
        let d_down = matmul_forward(&transpose(&dh, n, HIDDEN), &z_v[layer], HIDDEN, n, FFN_WIDTH);
        grads.down[layer].iter_mut().zip(d_down.iter()).for_each(|(dst, src)| *dst += src);

        // ---- z = gate · silu(up) backward ----
        let sig = silu(&up_v[layer]);
        let dgate = dz.iter().zip(sig.iter()).map(|(&d, &s)| d * s).collect::<Vec<f32>>();
        let silu_g = silu_grad(&up_v[layer]);
        let dup = dz.iter().zip(gate_v[layer].iter()).zip(silu_g.iter()).map(|((&d, &g), &sg)| d * g * sg).collect::<Vec<f32>>();

        // ---- gate/up projections ----
        let d_gate_proj = matmul_forward(&transpose(&dgate, n, FFN_WIDTH), &hn2_v[layer], FFN_WIDTH, n, HIDDEN);
        let d_up_proj = matmul_forward(&transpose(&dup, n, FFN_WIDTH), &hn2_v[layer], FFN_WIDTH, n, HIDDEN);
        grads.gate[layer].iter_mut().zip(d_gate_proj.iter()).for_each(|(dst, src)| *dst += src);
        grads.up[layer].iter_mut().zip(d_up_proj.iter()).for_each(|(dst, src)| *dst += src);
        let dhn2 = add_rows(
            &matmul_forward(&dgate, &params.gate[layer], n, FFN_WIDTH, HIDDEN),
            &matmul_forward(&dup, &params.up[layer], n, FFN_WIDTH, HIDDEN),
        );

        // ---- RMSNorm backward (ffn branch) ----
        let (d_h_res1_total, d_norm_ffn) = rmsnorm_grad(&dhn2, &h_res1_all[layer], &params.norm_ffn[layer], &denom_ffn[layer], n, HIDDEN);
        grads.norm_ffn[layer].iter_mut().zip(d_norm_ffn.iter()).for_each(|(dst, src)| *dst += src);
        let dh_res1_total = add_rows(&d_h_res1_total, &dh_res1); // residual share from the h_out edge

        // ---- o = concat·W_oᵀ backward ----
        let d_attn_out = matmul_forward(&dh_res1_total, &params.o[layer], n, HIDDEN, HIDDEN);
        let d_o = matmul_forward(&transpose(&dh_res1_total, n, HIDDEN), &attn_out_v[layer], HIDDEN, n, HIDDEN);
        grads.o[layer].iter_mut().zip(d_o.iter()).for_each(|(dst, src)| *dst += src);

        // ---- per-head: dv from pᵀ·da; ds via softmax backward; dq/dk from q·k ----
        let group = HEADS / KV_HEADS;
        let mut dq_rope = vec![0.0f32; n * HIDDEN];
        let mut dk_rope = vec![0.0f32; n * KV_WIDTH];
        let mut dv = vec![0.0f32; n * KV_WIDTH];
        for head in 0..HEADS {
            let kv = head / group;
            // da: this head's slice of d(attn_out)
            let mut da = vec![0.0f32; n * HEAD_DIM];
            for i in 0..n {
                let src = i * HIDDEN + head * HEAD_DIM;
                da[i * HEAD_DIM..(i + 1) * HEAD_DIM].copy_from_slice(&d_attn_out[src..src + HEAD_DIM]);
            }
            // dv (kv head): dL/dv_j = Σ_i p_ij · da_i (every query i that attends to j)
            for i in 0..n {
                for j in 0..=i {
                    for d in 0..HEAD_DIM {
                        dv[j * KV_WIDTH + kv * HEAD_DIM + d] +=
                            p_heads_v[layer][head][i * n + j] * da[i * HEAD_DIM + d];
                    }
                }
            }
            for i in 0..n {
                // dp_ij = da_i · v_j (j ≤ i)
                let mut dp = vec![0.0f32; i + 1];
                for (j, dp_j) in dp.iter_mut().enumerate() {
                    let mut dot = 0.0f32;
                    for d in 0..HEAD_DIM {
                        dot += da[i * HEAD_DIM + d] * v_proj_v[layer][j * KV_WIDTH + kv * HEAD_DIM + d];
                    }
                    *dp_j = dot;
                }
                // softmax backward on the causal window: ds_j = p_j·(dp_j − Σ_k p_k·dp_k)
                let p_vec = &p_heads_v[layer][head][i * n..i * n + i + 1];
                let dot_pd: f32 = p_vec.iter().zip(dp.iter()).map(|(p, g)| p * g).sum();
                // s = q·kᵀ·0.25 → dq = 0.25·ds @ k_j ; dk = 0.25·dsᵀ @ q_i (accumulated per group)
                for j in 0..=i {
                    let ds_ij = p_vec[j] * (dp[j] - dot_pd);
                    for d in 0..HEAD_DIM {
                        let qi = i * HIDDEN + head * HEAD_DIM + d;
                        let ki = j * KV_WIDTH + kv * HEAD_DIM + d;
                        dq_rope[qi] += 0.25 * ds_ij * k_rope_v[layer][ki];
                        dk_rope[ki] += 0.25 * ds_ij * q_rope_v[layer][qi];
                    }
                }
            }
        }

        // The residual from this layer's input (h_in) to h_res1: dh_in carries dh_res1_total
        let mut dh_in = dh_res1_total.clone();

        // ---- RoPE inverse on dq/dk ----
        let mut dq = vec![0.0f32; n * HIDDEN];
        let mut dk = vec![0.0f32; n * KV_WIDTH];
        for row in 0..n {
            let angles = rope_angles(row, HEAD_DIM, ROPE_THETA);
            for head in 0..HEADS {
                let src = row * HIDDEN + head * HEAD_DIM;
                let rotated = rope_inverse_apply(&dq_rope[src..src + HEAD_DIM], &angles);
                dq[src..src + HEAD_DIM].copy_from_slice(&rotated);
            }
            for kv_head in 0..KV_HEADS {
                let src = row * KV_WIDTH + kv_head * HEAD_DIM;
                let rotated = rope_inverse_apply(&dk_rope[src..src + HEAD_DIM], &angles);
                dk[src..src + HEAD_DIM].copy_from_slice(&rotated);
            }
        }

        // ---- q/k/v projection backward ----
        let d_q = matmul_forward(&transpose(&dq, n, HIDDEN), &hn_v[layer], HIDDEN, n, HIDDEN);
        let d_k = matmul_forward(&transpose(&dk, n, KV_WIDTH), &hn_v[layer], KV_WIDTH, n, HIDDEN);
        let d_v = matmul_forward(&transpose(&dv, n, KV_WIDTH), &hn_v[layer], KV_WIDTH, n, HIDDEN);
        grads.q[layer].iter_mut().zip(d_q.iter()).for_each(|(dst, src)| *dst += src);
        grads.k[layer].iter_mut().zip(d_k.iter()).for_each(|(dst, src)| *dst += src);
        grads.v[layer].iter_mut().zip(d_v.iter()).for_each(|(dst, src)| *dst += src);
        let dhn = add_rows(
            &add_rows(
                &matmul_forward(&dq, &params.q[layer], n, HIDDEN, HIDDEN),
                &matmul_forward(&dk, &params.k[layer], n, KV_WIDTH, HIDDEN),
            ),
            &matmul_forward(&dv, &params.v[layer], n, KV_WIDTH, HIDDEN),
        );

        // ---- RMSNorm backward (attention branch) ----
        let (d_h_in_norm, d_norm_attn) = rmsnorm_grad(&dhn, &h_layers[layer], &params.norm_attn[layer], &denom_attn[layer], n, HIDDEN);
        grads.norm_attn[layer].iter_mut().zip(d_norm_attn.iter()).for_each(|(dst, src)| *dst += src);
        dh_in = add_rows(&dh_in, &d_h_in_norm);

        dh = dh_in;
    }

    // ---- embedding backward (input path) ----
    crate::ops::gather_rows_grad(&mut grads.embed, HIDDEN, &dh, ids);

    Ok((loss, grads))
}

#[inline]
fn row_offset(row: usize, cols: usize) -> usize {
    row * cols
}
