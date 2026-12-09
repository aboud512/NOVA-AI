//! The synthetic forward pass — **synthetic and provisional semantics**,
//! fixed by the project lead (2026-11-14). Nothing here is a decoder-only
//! Transformer, and nothing here is a supported architecture.
//!
//! # The synthetic contract (literal) — amended 2026-11-14 by the lead's P6-W5.1 ruling («توحيد العقد»)
//!
//! For every non-empty sequence of token ids (`T >= 1`):
//!
//! ```text
//! h      = embed[ids]                          # [T, 16] f32
//! for block L in {0, 1}:
//!     q  = h · attn_L^T                         # [T, 16]      — the ONLY projection
//!     s  = (q · q^T) / sqrt(16)                 # [T, T] — CAUSAL rows: row i covers j <= i only
//!     p  = softmax(s, last axis, row-causal)   # [T, T]
//!     a  = p · q                                # [T, 16]      — V == q (unified contract)
//!     h  = h + a                                 # residual; no norm inside the block
//!     z  = gelu(h · ffn_L^T)                    # [T, 32]  (tanh approximation)
//!     h  = h + z · ffn_L                         # [T, 16]  — same matrix down as up
//! h      = rmsnorm(h, final_norm.weight)        # scale only; no mean subtraction
//! logits = h · lm_head^T                        # [T, 64]
//! ```
//!
//! **Causal, one projection.** The P6-W3 full-square attention is superseded
//! by the lead's P6-W5.1 ruling (2026-11-14): rows attend only to j <= i
//! (row-causal softmax), and the single projection `q` serves both the key
//! and the value roles — `K == V == q`. `forward()` is bitwise identical to
//! the P6-W5 generate-path position by position; `forward_scalar_reference`
//! was changed in the same way so the bitwise proof is preserved.
//!
//! * `RoPE` is recorded in the fixture's `ARCH_DESC` but has **no tensors**
//!   in this path and **is not applied** — recorded explicitly, not silently.
//! * `RMSNORM_EPS` is `1e-6` — the synthetic contract fixes no epsilon; this
//!   one is provisional, documented here, and used consistently by both the
//!   dispatched path and the reference.
//! * `sqrt(16) == 4` exactly, so the `/ sqrt(16)` step is a single multiply
//!   by `0.25` (exact in f32).
//! * Row-major everything; tensor payloads are `f32` little-endian.
//!
//! # Refusals
//!
//! Construction (`load` / `from_bytes`):
//! * the container declares external-reference mode (no embedded payloads)
//!   ⇒ `NOVA8009` (this loader supports embedded weights only);
//! * a mandatory tensor is absent from the directory ⇒ `NOVA8009`;
//! * a tensor is present but declares any other dtype, shape, layout or
//!   strides than the synthetic contract ⇒ `NOVA8007` (the architecture is
//!   not the one this loader supports);
//! * anything the `.nvm` reader itself rejects propagates unchanged
//!   (`NOVA8001`…`NOVA8010`).
//!
//! Execution (`forward`):
//! * empty ids ⇒ `NOVA2104` (`operand_type_mismatch` — registered);
//! * any id ≥ 64 ⇒ `NOVA2104`;
//! * `nova-tensor` refusals propagate unchanged.
//!
//! No arithmetic happens in direct loops in this path; every operation goes
//! through `nova-tensor` (`Policy::Auto`, `ReduceOrder::Deterministic`).
//! [`forward_scalar_reference`] is a plain-Rust transcription of the same
//! semantics for bitwise comparison in the test suite; it is **test-only**
//! and is never called by the production path.

use std::fs;
use std::path::Path;

use nova_errors::Diagnostic;
use nova_models::nvm::{ModelInventory, ReaderConfig as NvmReaderConfig, TensorDType};
use nova_models::FormatError;
use nova_tensor::{
    act_kernels::ActOp, dispatch_act, dispatch_arith, dispatch_rms_norm, gemm_blocked, ArithOp,
    Policy, ReduceOrder,
};

/// The hidden width of the synthetic architecture.
pub const SYNTHETIC_HIDDEN: usize = 16;
/// The number of blocks in the synthetic architecture.
pub const SYNTHETIC_LAYERS: usize = 2;
/// The feed-forward width of the synthetic architecture.
pub const SYNTHETIC_FFN_WIDTH: usize = 32;
/// The vocabulary size of the synthetic architecture.
pub const SYNTHETIC_VOCAB: usize = 64;
/// The epsilon of the synthetic RMSNorm (provisional — see module docs).
pub const RMSNORM_EPS: f32 = 1e-6;

/// The loaded synthetic model: raw `f32` row-major payloads.
///
/// Nothing is quantised, nothing is paged, and no payload byte is kept
/// beyond the seven tensors below. The fields are crate-internal — the
/// P6-W5 generate path reads them directly.
pub struct SyntheticModel {
    pub(crate) embed: Vec<f32>,      // SYNTHETIC_VOCAB * SYNTHETIC_HIDDEN
    pub(crate) lm_head: Vec<f32>,    // SYNTHETIC_VOCAB * SYNTHETIC_HIDDEN
    pub(crate) final_norm: Vec<f32>, // SYNTHETIC_HIDDEN
    pub(crate) attn: [Vec<f32>; SYNTHETIC_LAYERS], // each SYNTHETIC_HIDDEN * SYNTHETIC_HIDDEN
    pub(crate) ffn: [Vec<f32>; SYNTHETIC_LAYERS],  // each SYNTHETIC_FFN_WIDTH * SYNTHETIC_HIDDEN
    /// Content-hash prefix registry shared across generations of this
    /// instance — the P6-W5 prefix-sharing mechanism.
    pub(crate) prefix_cache: std::cell::RefCell<crate::generate::PrefixCache>,
    /// Weights fingerprint computed at load time — FNV-1a-64 over the
    /// payload bytes of every tensor in the directory order. Folded into
    /// the KV prefix key; see [`crate::weights_fingerprint`].
    pub(crate) fingerprint: u64,
}

impl SyntheticModel {
    /// Load a synthetic `.nvm` container from `path`.
    ///
    /// Reads exactly the one file named; the `.nvm` reader validates CRCs
    /// before any byte is used. The container must declare embedded weights
    /// and the exact synthetic layout — anything else is refused (see the
    /// module documentation for codes).
    pub fn load(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let bytes = fs::read(path.as_ref())?;
        Self::from_bytes(&bytes)
    }

    /// Validate a container image and build the model from it.
    /// Exposed for tests and for in-memory callers; `load` is the normal path.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        let inventory = ModelInventory::from_bytes(bytes, &NvmReaderConfig::default())?;
        if !inventory.embedded_weights {
            return Err(FormatError {
                code: "NOVA8009",
                message: "the container declares external-reference mode (EMBEDDED_WEIGHTS is clear); this loader supports embedded weights only".to_string(),
            });
        }
        let fingerprint = crate::weights_fingerprint(&inventory, bytes);
        let embed = tensor_f32(&inventory, bytes, "embed.weight", &[SYNTHETIC_VOCAB as u64, SYNTHETIC_HIDDEN as u64])?;
        let lm_head = tensor_f32(&inventory, bytes, "lm_head.weight", &[SYNTHETIC_VOCAB as u64, SYNTHETIC_HIDDEN as u64])?;
        let final_norm = tensor_f32(&inventory, bytes, "final_norm.weight", &[SYNTHETIC_HIDDEN as u64])?;
        let attn0 = tensor_f32(&inventory, bytes, "layers.0.attn.weight", &[SYNTHETIC_HIDDEN as u64, SYNTHETIC_HIDDEN as u64])?;
        let attn1 = tensor_f32(&inventory, bytes, "layers.1.attn.weight", &[SYNTHETIC_HIDDEN as u64, SYNTHETIC_HIDDEN as u64])?;
        let ffn0 = tensor_f32(&inventory, bytes, "layers.0.ffn.weight", &[SYNTHETIC_FFN_WIDTH as u64, SYNTHETIC_HIDDEN as u64])?;
        let ffn1 = tensor_f32(&inventory, bytes, "layers.1.ffn.weight", &[SYNTHETIC_FFN_WIDTH as u64, SYNTHETIC_HIDDEN as u64])?;
        Ok(SyntheticModel {
            fingerprint,
            embed,
            lm_head,
            final_norm,
            attn: [attn0, attn1],
            ffn: [ffn0, ffn1],
            prefix_cache: std::cell::RefCell::new(crate::generate::PrefixCache::default()),
        })
    }

    /// The weights fingerprint computed at load time (see
    /// [`crate::weights_fingerprint`]) — FNV-1a-64 over the payload bytes of
    /// every tensor in the directory order. Folded into the KV prefix key;
    /// used by the test suites.
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// Run the synthetic forward pass. `ids` must be non-empty and every id
    /// must be below `SYNTHETIC_VOCAB`; the logits are `[T, 64]` f32,
    /// row-major.
    pub fn forward(&self, ids: &[u32]) -> Result<Vec<f32>, Diagnostic> {
        if ids.is_empty() {
            return Err(Diagnostic::new(
                "NOVA2104",
                "a forward pass requires at least one token id",
            ));
        }
        for (position, &id) in ids.iter().enumerate() {
            if id as usize >= SYNTHETIC_VOCAB {
                return Err(Diagnostic::new(
                    "NOVA2104",
                    format!("token id {id} at position {position} is outside the synthetic vocabulary ({SYNTHETIC_VOCAB})"),
                ));
            }
        }
        let t = ids.len();

        // h = embed[ids]
        let mut h = vec![0.0f32; t * SYNTHETIC_HIDDEN];
        for (row, &id) in ids.iter().enumerate() {
            let start = id as usize * SYNTHETIC_HIDDEN;
            h[row * SYNTHETIC_HIDDEN..(row + 1) * SYNTHETIC_HIDDEN]
                .copy_from_slice(&self.embed[start..start + SYNTHETIC_HIDDEN]);
        }

        for layer in 0..SYNTHETIC_LAYERS {
            // q = h · attn^T
            let attn_t = transpose_f32(&self.attn[layer], SYNTHETIC_HIDDEN, SYNTHETIC_HIDDEN);
            let q = gemm_f32(t, SYNTHETIC_HIDDEN, SYNTHETIC_HIDDEN, &h, &attn_t)?;

            // s = (q · q^T) / sqrt(16) — sqrt(16) == 4 exactly, so × 0.25
            let q_t = transpose_f32(&q, t, SYNTHETIC_HIDDEN);
            let s_raw = gemm_f32(t, SYNTHETIC_HIDDEN, t, &q, &q_t)?;
            let quarter = vec![0.25f32; s_raw.len()];
            let (s, _) = dispatch_arith(&s_raw, Some(&quarter), ArithOp::Mul, Policy::Auto)?;

            // p = softmax(s, last axis) — CAUSAL: row i covers j <= i; the rest stays zero
            let mut p = vec![0.0f32; t * t];
            for row in 0..t {
                let (out, _) = dispatch_act(&s[row * t..row * t + row + 1], ActOp::Softmax, Policy::Auto)?;
                p[row * t..row * t + row + 1].copy_from_slice(&out);
            }

            // a = p · q
            let a = gemm_f32(t, t, SYNTHETIC_HIDDEN, &p, &q)?;

            // h = h + a  (residual; no norm inside the block)
            let (h1, _) = dispatch_arith(&h, Some(&a), ArithOp::Add, Policy::Auto)?;
            h = h1;

            // z = gelu(h · ffn^T)
            let ffn_t = transpose_f32(&self.ffn[layer], SYNTHETIC_FFN_WIDTH, SYNTHETIC_HIDDEN);
            let z_pre = gemm_f32(t, SYNTHETIC_HIDDEN, SYNTHETIC_FFN_WIDTH, &h, &ffn_t)?;
            let (z, _) = dispatch_act(&z_pre, ActOp::Gelu, Policy::Auto)?;

            // h = h + z · ffn  — the same matrix serves as the down projection
            let down = gemm_f32(t, SYNTHETIC_FFN_WIDTH, SYNTHETIC_HIDDEN, &z, &self.ffn[layer])?;
            let (h2, _) = dispatch_arith(&h, Some(&down), ArithOp::Add, Policy::Auto)?;
            h = h2;
        }

        // h = rmsnorm(h, final_norm.weight) — scale only; no mean subtraction
        let (h3, _) = dispatch_rms_norm(&h, t, SYNTHETIC_HIDDEN, &self.final_norm, RMSNORM_EPS, Policy::Auto)?;

        // logits = h · lm_head^T  — [T, 64]
        let lm_head_t = transpose_f32(&self.lm_head, SYNTHETIC_VOCAB, SYNTHETIC_HIDDEN);
        gemm_f32(t, SYNTHETIC_HIDDEN, SYNTHETIC_VOCAB, &h3, &lm_head_t)
    }

    /// **Test-only scalar reference.** A plain-Rust transcription of the
    /// same semantics in the same operation order. Used by the suite to
    /// check the dispatched path bitwise; never used in production.
    pub fn forward_scalar_reference(&self, ids: &[u32]) -> Result<Vec<f32>, Diagnostic> {
        if ids.is_empty() || ids.iter().any(|&id| id as usize >= SYNTHETIC_VOCAB) {
            return Err(Diagnostic::new(
                "NOVA2104",
                "the scalar reference accepts only non-empty, in-range id sequences",
            ));
        }
        let t = ids.len();

        let mut h = vec![0.0f32; t * SYNTHETIC_HIDDEN];
        for (row, &id) in ids.iter().enumerate() {
            let start = id as usize * SYNTHETIC_HIDDEN;
            h[row * SYNTHETIC_HIDDEN..(row + 1) * SYNTHETIC_HIDDEN]
                .copy_from_slice(&self.embed[start..start + SYNTHETIC_HIDDEN]);
        }

        for layer in 0..SYNTHETIC_LAYERS {
            let q = naive_gemm(&h, &self.attn[layer], t, SYNTHETIC_HIDDEN, SYNTHETIC_HIDDEN, true);
            let s_raw = naive_gemm(&q, &q, t, SYNTHETIC_HIDDEN, t, true);
            let s: Vec<f32> = s_raw.iter().map(|v| v * 0.25f32).collect();
            let mut p = vec![0.0f32; t * t];
            for row in 0..t {
                let window = &s[row * t..row * t + row + 1];
                let outcome = scalar_softmax(window);
                p[row * t..row * t + row + 1].copy_from_slice(&outcome);
            }
            let a = naive_gemm(&p, &q, t, t, SYNTHETIC_HIDDEN, false);
            h = h.iter().zip(a.iter()).map(|(x, y)| x + y).collect();
            let z_pre = naive_gemm(&h, &self.ffn[layer], t, SYNTHETIC_HIDDEN, SYNTHETIC_FFN_WIDTH, true);
            let z: Vec<f32> = z_pre.iter().map(scalar_gelu).collect();
            let down = naive_gemm(&z, &self.ffn[layer], t, SYNTHETIC_FFN_WIDTH, SYNTHETIC_HIDDEN, false);
            h = h.iter().zip(down.iter()).map(|(x, y)| x + y).collect();
        }

        // rmsnorm — scale only, same two-step order as dispatch_rms_norm
        let mut normed = vec![0.0f32; h.len()];
        for row in 0..t {
            let slice = &h[row * SYNTHETIC_HIDDEN..(row + 1) * SYNTHETIC_HIDDEN];
            let sum_sq: f32 = slice.iter().map(|v| v * v).sum();
            let denom = (sum_sq / SYNTHETIC_HIDDEN as f32 + RMSNORM_EPS).sqrt();
            for col in 0..SYNTHETIC_HIDDEN {
                normed[row * SYNTHETIC_HIDDEN + col] = (slice[col] * self.final_norm[col]) / denom;
            }
        }
        h = normed;
        Ok(naive_gemm(&h, &self.lm_head, t, SYNTHETIC_HIDDEN, SYNTHETIC_VOCAB, true))
    }
}

/// Extract one tensor's payload as `f32`, verifying dtype and shape against
/// the synthetic contract.
fn tensor_f32(
    inventory: &ModelInventory,
    bytes: &[u8],
    name: &str,
    expected_shape: &[u64],
) -> Result<Vec<f32>, FormatError> {
    let tensor = inventory
        .tensors
        .iter()
        .find(|tensor| tensor.name == name)
        .ok_or_else(|| {
            FormatError { code: "NOVA8009", message: format!("mandatory tensor {name:?} is absent from the directory").to_string() }
        })?;
    // The synthetic contract pins every dtype to f32; anything else, and any
    // other shape/layout/strides, means this is not the supported synthetic
    // architecture at all.
    if tensor.dtype != TensorDType::F32 {
        return Err(FormatError { code: "NOVA8007", message: format!("tensor {name:?} declares dtype {}; the synthetic path requires f32", tensor.dtype.name()).to_string() });
    }
    if tensor.shape != expected_shape {
        return Err(FormatError { code: "NOVA8007", message: format!(
                "tensor {name:?} declares shape {:?}; this loader supports only the synthetic shape {expected_shape:?}",
                tensor.shape
            ).to_string() });
    }
    if tensor.layout != 0 {
        return Err(FormatError {
            code: "NOVA8007",
            message: format!("tensor {name:?} declares layout {}; the synthetic path requires layout 0 (row-major contiguous)", tensor.layout),
        });
    }
    let element_count: usize = tensor
        .shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim as usize))
        .ok_or_else(|| FormatError { code: "NOVA8006", message: format!("tensor {name:?} shape volume overflowed").to_string() })?;
    let expected_bytes = element_count
        .checked_mul(4)
        .ok_or_else(|| FormatError { code: "NOVA8006", message: format!("tensor {name:?} byte-size arithmetic overflowed").to_string() })?;
    if tensor.size != expected_bytes as u64 {
        return Err(FormatError { code: "NOVA8007", message: format!("tensor {name:?} declares size {} but shape volume × f32 width gives {expected_bytes}", tensor.size).to_string() });
    }
    // The reader already verified the payload CRC before any byte was used;
    // this only reinterprets the (verified) bytes.
    let start = tensor.offset as usize;
    let end = start
        .checked_add(tensor.size as usize)
        .ok_or_else(|| FormatError { code: "NOVA8006", message: format!("tensor {name:?} payload offset + size overflowed").to_string() })?;
    let payload = bytes
        .get(start..end)
        .ok_or_else(|| FormatError { code: "NOVA8003", message: format!("tensor {name:?} payload falls outside the file").to_string() })?;
    Ok(payload
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("chunks_exact(4) yields 4 bytes")))
        .collect())
}

/// Transpose a row-major matrix. Pure data movement — no arithmetic.
fn transpose_f32(input: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; input.len()];
    for row in 0..rows {
        for col in 0..cols {
            out[col * rows + row] = input[row * cols + col];
        }
    }
    out
}

/// GEMM into a zero accumulator. `a · b` with `b` row-major `k × n`,
/// `ReduceOrder::Deterministic`.
fn gemm_f32(m: usize, k: usize, n: usize, a: &[f32], b: &[f32]) -> Result<Vec<f32>, Diagnostic> {
    let mut c = vec![0.0f32; m * n];
    gemm_blocked(m, k, n, a, b, &mut c, ReduceOrder::Deterministic).map_err(|error| {
        Diagnostic::new(
            "NOVA2104",
            format!("the synthetic GEMM refused its operands: {error}"),
        )
    })?;
    Ok(c)
}

/// Naive triple-loop GEMM with the same traversal order as `gemm_blocked`
/// inside a single tile (`k` ascending). Test-only, via the reference.
fn naive_gemm(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, b_is_transposed: bool) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                let b_value = if b_is_transposed {
                    // b is stored [n, k] row-major and used as b^T
                    b[j * k + kk]
                } else {
                    b[kk * n + j]
                };
                acc += a[i * k + kk] * b_value;
            }
            c[i * n + j] = acc;
        }
    }
    c
}

fn scalar_softmax(row: &[f32]) -> Vec<f32> {
    if row.is_empty() {
        return Vec::new();
    }
    let maximum = row.iter().copied().fold(f32::MIN, f32::max);
    let exp: Vec<f32> = row.iter().map(|v| (*v - maximum).exp()).collect();
    let sum: f32 = exp.iter().sum();
    exp.iter().map(|v| *v / sum).collect()
}

fn scalar_gelu(x: &f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_560_803_865_4;
    let inner = SQRT_2_OVER_PI * (*x + 0.044_715 * *x * *x * *x);
    0.5 * *x * (1.0 + inner.tanh())
}
