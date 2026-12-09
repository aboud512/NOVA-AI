//! `DecodeScratch` — the reusable per-session workspace for the decode hot path.
//!
//! # What it replaces
//!
//! Before this unit, every token of an autoregressive decode allocated a fresh
//! set of small `Vec`s inside `step_position`:
//! the hidden-state rows, the projections, the RoPE rotations, the gathered
//! attention slices, the score/probability matrices, the RMSNorm broadcasts,
//! every bias expansion and every residual output. Static call-site analysis
//! puts the count in the thousands per token; the values themselves are tiny.
//!
//! # The design
//!
//! One workspace is created per generation session (`generate_real`), passed
//! by `&mut` through the position loop, and dropped when the session ends.
//! All buffers keep their capacity once they grow, so a warmed-up session
//! performs **zero heap allocations per token on these buffers** (the
//! softmax output, the SwiGLU output and the sampler's logits still return
//! fresh vectors — see the report's limitations).
//!
//! Every buffer is fully rewritten by the code that fills it before it is
//! read: the residual chain accumulates in place into `h_a` (each element is
//! read once and written once, index-aligned), projections are produced by
//! GEMM into a zeroed buffer, gathered slices are copied element-by-element.
//! No stale byte from a previous token is ever consumed: after a `resize`,
//! every element in `0..len` is written before any read.
//!
//! # Ownership and concurrency
//!
//! `DecodeScratch` is an ordinary owned value. It is never `static`, never
//! shared across sessions, and no thread synchronization is used anywhere in
//! it. Two sessions running in two threads own two independent workspaces;
//! the decode path itself is single-threaded by design (R-2 dispatch is
//! capability-gated and does its own work inline). Buffer capacity is
//! monotonic per session (it never shrinks), so memory held by a workspace
//! plateaus and is released on drop.
//!
//! # Numeric guarantee
//!
//! This unit changes **no equation**. The RoPE rotate-half and the residual
//! adds are evaluated with the same per-element IEEE-754 operations in the
//! same order as the dispatched path they replace; the GEMM/GEMV kernels,
//! the softmax, the RMSNorm reductions and the KV-cache discipline are
//! untouched. Results are bitwise identical to the pre-R-3-A decode path on
//! the same host (see the report — greedy EN/AR ids and the KV-cache
//! equivalence suite are unchanged).

/// The model geometry the workspace is shaped for. Passing it explicitly
/// (rather than discovering it inside a hot function) keeps `for_geometry`
/// cheap and honest: buffer capacities start at zero and grow on first use.
#[derive(Debug, Clone, Copy)]
pub struct DecodeGeometry {
    /// Hidden size (`hidden`).
    pub hidden: usize,
    /// Key/value width (`kv_heads * head_dim`).
    pub kv_width: usize,
    /// Attention head dimension (`head_dim`).
    pub head_dim: usize,
    /// Feed-forward width.
    pub ffn_width: usize,
    /// Number of attention heads (used only to document buffer roles).
    pub heads: usize,
    /// Number of key/value heads.
    pub kv_heads: usize,
}

/// Reusable buffers for the decode path. See module docs.
///
/// All fields are `Vec<f32>`; capacities are retained across tokens. A
/// buffer whose length is 0 has never been used yet; a buffer whose length
/// is > 0 holds exactly the data of its last use and is overwritten in
/// full before the next use.
pub struct DecodeScratch {
    /// Hidden state `h` — carried across layers of one position; the residual
    /// adds are evaluated in-place (single pass, one rounding per element).
    pub h_a: Vec<f32>,
    /// Pre-norm output for the attention path (`hn`).
    pub hn: Vec<f32>,
    /// Pre-norm output for the FFN path (`hn2`).
    pub hn2: Vec<f32>,
    /// Final-norm output feeding the LM head.
    pub h_f: Vec<f32>,
    /// Q projection / attention scores GEMV output.
    pub q: Vec<f32>,
    /// K projection output.
    pub k: Vec<f32>,
    /// V projection output.
    pub v: Vec<f32>,
    /// Rotated Q (post-RoPE, per head).
    pub q_rope: Vec<f32>,
    /// Rotated K (post-RoPE, per head).
    pub k_rope: Vec<f32>,
    /// Per-position RoPE angles (`theta^-2i/head_dim * position`).
    pub rope_angles: Vec<f32>,
    /// Per-position RoPE `cos`.
    pub rope_cos: Vec<f32>,
    /// Per-position RoPE `sin`.
    pub rope_sin: Vec<f32>,
    /// Scratch for one rotate-half result (one head at a time).
    pub rotate_half: Vec<f32>,
    /// Concatenated attention output `[t, hidden]`.
    pub attn_out: Vec<f32>,
    /// O projection output.
    pub o: Vec<f32>,
    /// Gathered Q slice for one head (`[head_dim]` in decode).
    pub qh: Vec<f32>,
    /// Gathered K rows for one head (`[(position+1) * head_dim]`).
    pub kh: Vec<f32>,
    /// Gathered V rows for one head (`[(position+1) * head_dim]`).
    pub vh: Vec<f32>,
    /// Transposed gathered K (`[head_dim, position+1]` row-major).
    pub kh_t: Vec<f32>,
    /// Raw attention scores `q · k_t`.
    pub s_raw: Vec<f32>,
    /// Scaled attention scores.
    pub s_scaled: Vec<f32>,
    /// Per-head attention result row (`[head_dim]`).
    pub a_head: Vec<f32>,
    /// FFN gate projection.
    pub gate: Vec<f32>,
    /// FFN up projection.
    pub up: Vec<f32>,
    /// FFN down projection output.
    pub down: Vec<f32>,
    /// Broadcast buffers reused by `nova_tensor::dispatch_rms_norm_into`.
    pub rms: nova_tensor::RmsNormScratch,
}

impl DecodeScratch {
    /// Create an empty workspace. Buffers allocate on first use and keep
    /// their capacity afterwards; there is no up-front copy and no bound on
    /// context length beyond the buffers' monotonic growth.
    pub fn new() -> Self {
        Self {
            h_a: Vec::new(),
            hn: Vec::new(),
            hn2: Vec::new(),
            h_f: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            q_rope: Vec::new(),
            k_rope: Vec::new(),
            rope_angles: Vec::new(),
            rope_cos: Vec::new(),
            rope_sin: Vec::new(),
            rotate_half: Vec::new(),
            attn_out: Vec::new(),
            o: Vec::new(),
            qh: Vec::new(),
            kh: Vec::new(),
            vh: Vec::new(),
            kh_t: Vec::new(),
            s_raw: Vec::new(),
            s_scaled: Vec::new(),
            a_head: Vec::new(),
            gate: Vec::new(),
            up: Vec::new(),
            down: Vec::new(),
            rms: nova_tensor::RmsNormScratch::new(),
        }
    }

    /// Create a workspace with capacities hinted for `geometry`. The hint
    /// applies to the fixed-size buffers; the context-dependent buffers
    /// (`kh`, `vh`, `kh_t`, `s_raw`, `s_scaled`) still start at 0 and grow
    /// monotonically with the sequence length.
    pub fn for_geometry(geometry: DecodeGeometry) -> Self {
        let mut scratch = Self::new();
        let hidden = geometry.hidden;
        let ffn = geometry.ffn_width;
        scratch.h_a.reserve(hidden);
        scratch.hn.reserve(hidden);
        scratch.hn2.reserve(hidden);
        scratch.h_f.reserve(hidden);
        scratch.q.reserve(hidden);
        scratch.k.reserve(geometry.kv_width);
        scratch.v.reserve(geometry.kv_width);
        scratch.q_rope.reserve(hidden);
        scratch.k_rope.reserve(geometry.kv_width);
        scratch.rope_angles.reserve(geometry.head_dim / 2);
        scratch.rope_cos.reserve(geometry.head_dim / 2);
        scratch.rope_sin.reserve(geometry.head_dim / 2);
        scratch.rotate_half.reserve(geometry.head_dim);
        scratch.attn_out.reserve(hidden);
        scratch.o.reserve(hidden);
        scratch.qh.reserve(geometry.head_dim);
        scratch.a_head.reserve(geometry.head_dim);
        scratch.gate.reserve(ffn);
        scratch.up.reserve(ffn);
        scratch.down.reserve(hidden);
        scratch
    }

    /// Reset a buffer to `len` zeroed elements, keeping capacity. The
    /// caller must fully overwrite the buffer before any read.
    #[inline]
    pub fn zero_to_len(buffer: &mut Vec<f32>, len: usize) {
        buffer.clear();
        buffer.resize(len, 0.0);
    }

    /// Total f32 capacity owned by this workspace — useful to audit the
    /// workspace's memory cost in tests and reports.
    pub fn capacity_elements(&self) -> usize {
        [
            &self.h_a, &self.hn, &self.hn2, &self.h_f,
            &self.q, &self.k, &self.v, &self.q_rope, &self.k_rope,
            &self.rope_angles, &self.rope_cos, &self.rope_sin, &self.rotate_half,
            &self.attn_out, &self.o, &self.qh, &self.kh, &self.vh, &self.kh_t,
            &self.s_raw, &self.s_scaled, &self.a_head, &self.gate, &self.up, &self.down,
        ]
        .iter()
        .map(|buffer| buffer.capacity())
        .sum::<usize>()
        + self.rms.capacity()
    }

    /// Total bytes of capacity owned by this workspace.
    pub fn capacity_bytes(&self) -> usize {
        self.capacity_elements() * std::mem::size_of::<f32>()
    }
}

impl Default for DecodeScratch {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn for_geometry_reserves_and_capacity_bytes_is_monotonic() {
        let scratch = DecodeScratch::for_geometry(DecodeGeometry {
            hidden: 1536,
            kv_width: 256,
            head_dim: 128,
            ffn_width: 8960,
            heads: 12,
            kv_heads: 2,
        });
        assert!(scratch.capacity_elements() >= 1536 + 2 * 8960 + 1536 * 4);
        assert_eq!(scratch.capacity_bytes(), scratch.capacity_elements() * 4);
    }

    #[test]
    fn zero_to_len_overwrites_and_keeps_capacity() {
        let mut scratch = DecodeScratch::new();
        scratch.gate.reserve(8960);
        DecodeScratch::zero_to_len(&mut scratch.gate, 8960);
        assert_eq!(scratch.gate.len(), 8960);
        assert!(scratch.gate.capacity() >= 8960);
        DecodeScratch::zero_to_len(&mut scratch.gate, 10);
        assert_eq!(scratch.gate.len(), 10);
        assert!(scratch.gate.capacity() >= 8960); // capacity never shrinks
    }

    #[test]
    fn fresh_workspace_holds_no_bytes() {
        let scratch = DecodeScratch::new();
        assert_eq!(scratch.capacity_bytes(), 0);
    }
}
