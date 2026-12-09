//! The §4 real forward pass (Phase 6, unit P6-A2 — Addendum to Phase 6,
//! 2026-11-14).
//!
//! # What this is — and what it is not
//!
//! A **path sample** over the §4-shaped random fixture built by
//! [`nova_models::fixture::build_real_model`] (architecture id `2`; the
//! fixture's dims — read from the container's `ARCH_DESC` at load: hidden
//! **64** = heads × head_dim, **4** pre-norm blocks, **4** attention heads,
//! **2** key/value heads — grouped-query attention; head dimension **16**;
//! FFN width **256**; vocabulary **262**; tied embeddings; seed 20260813).
//! The weights are **random**; the computation is
//! **not a model**, **not a capability**, **not a release** and **never a
//! benchmark claim**. It is the first exercise of the §4 shape — nothing
//! about correctness, quality or scale is claimed.
//!
//! **Dimensions are derived at load time, never fixed.** `hidden` is not a
//! field of `ARCH_DESC` (the 40-byte descriptor layout is unchanged); it is
//! derived as `head_count × head_dim`. Every other dimension is read from
//! the descriptor directly: `layers` ← `block_count`, `heads` ←
//! `head_count`, `kv_heads` ← `kv_head_count`, `head_dim`, `ffn_width`,
//! `vocab` ← `vocab_size`, plus `tying_flags`, `position_type`,
//! `norm_type` and `quant_scheme_id`. The tensor-directory shapes are then
//! checked against those derived values — a container whose tensors do not
//! match its descriptor is refused (`NOVA8007`). The id-2 fixture resolves
//! to hidden 64, layers 4, heads 4, kv_heads 2, head_dim 16, ffn 256,
//! vocab 262, tying bit 0 set, RoPE (`position_type` 1), RMSNorm
//! (`norm_type` 1).
//!
//! # The §4 contract (literal) — from `INFERENCE_ENGINE_SPEC.md` §4
//!
//! For every non-empty sequence of token ids (`T >= 1`); row-major `[out, in]`
//! weights:
//!
//! ```text
//! h      = embed[ids]                          # [T, hidden] f32
//! for block L in {0 .. block_count-1}:
//!     hn  = rmsnorm(h, norm[L].attn.weight, eps = 1e-6)   # pre-norm; scale only; no mean subtraction
//!     q   = hn · W_q^T                          # [T, hidden]
//!     k   = hn · W_k^T                          # [T, kv_width]
//!     v   = hn · W_v^T                          # [T, kv_width]
//!     # RoPE on q and k only — per head, per dimension pair (2i, 2i+1):
//!     #   angle = position · theta^{-2i / head_dim}, theta = 10000.0 (provisional)
//!     # v is never rotated. The angle derivation is code, not spec:
//!     # `MODEL_FORMAT_SPEC.md`/`INFERENCE_ENGINE_SPEC.md` carry no numeric
//!     # RoPE parameter table, so this value is provisional.
//!     # GQA mapping (explicit): q heads 0,1 → kv_head 0; q heads 2,3 → kv_head 1
//!     #   scores_h = q_h · k_{kv(h)}^T · (1/sqrt(head_dim))   # row i covers j <= i only (causal)
//!     #   p_h      = softmax(scores_h, last axis)      # lower-triangular
//!     #   a_h      = p_h · v_{kv(h)}                   # [T, 16]
//!     #   concat heads in order → [T, hidden]
//!     #   o        = concat · W_o^T                    # [T, hidden]
//!     h   = h + o                                   # residual; no norm here
//!     hn2 = rmsnorm(h, norm[L].ffn.weight, eps = 1e-6) # pre-norm
//!     gate = hn2 · W_gate^T                          # [T, ffn_width]
//!     up   = hn2 · W_up^T                            # [T, ffn_width]
//!     z    = swiglu(gate, up)                        # = gate · silu(up), as in nova-tensor act.swiglu
//!     down = z · W_down^T                            # [T, hidden]
//!     h    = h + down                                # residual
//! h      = rmsnorm(h, final_norm.weight, eps = 1e-6) # scale only
//! logits = h · embed^T                              # [T, vocab] — tied embeddings serve the LM head
//! ```
//!
//! `RMSNORM_EPS` is `1e-6` — the same value the synthetic path uses; `theta`
//! is `10000.0`. Both are provisional and documented here; neither is taken
//! from a ratified specification.
//!
//! # Refusals
//!
//! Construction (`load` / `from_bytes`):
//! * the container declares external-reference mode (no embedded payloads)
//!   ⇒ `NOVA8009`;
//! * the container is not architecture id `2` or `3`
//!   ⇒ `NOVA8007` (id `1` is the synthetic tiny architecture — refused here);
//! * a mandatory tensor is absent from the directory ⇒ `NOVA8009`;
//! * a tensor is present but declares any other dtype, shape, layout or
//!   size than the derived contract (descriptor-consistent) ⇒ `NOVA8007`;
//! * the descriptor declares a norm_type/position_type this path does not
//!   implement (1 = RMSNorm / 1 = RoPE), embedding tying bit 0 clear, or
//!   degenerate geometry (a zero dimension; odd head_dim; heads not a
//!   multiple of kv_heads) ⇒ `NOVA8007`;
//! * anything the `.nvm` reader itself rejects propagates unchanged
//!   (`NOVA8001`…`NOVA8010`).
//!
//! Execution (`forward`):
//! * empty ids ⇒ `NOVA2104` (`operand_type_mismatch` — registered);
//! * any id ≥ vocab ⇒ `NOVA2104`.
//!
//! Arithmetic is delegated to `nova-tensor`. Most operations use its
//! `Policy::Auto` dispatch. Weight GEMMs are typed explicitly: F16 weights use
//! the F-6/F-7 unified F16 dispatch (F16C/AVX2 → AVX2 → SSE2 → Scalar), while
//! F32 weights retain `gemm_blocked(..., ReduceOrder::Deterministic)`.
//! The attention block composes the primitives (GEMM + row-window softmax via
//! `dispatch_act`) with an explicit causal window per row, the same idiom the
//! synthetic path uses — this keeps the causal guarantee local and visible.
//! (`attn.grouped` also exists in `nova-tensor` and implements the same GQA
//! mapping; it is tested there. This path does not use it so the per-row
//! causal window is explicit.)
//! [`forward_scalar_reference`] is a plain-Rust transcription of the same
//! semantics and is **test-only**; it is never called by the production path.
//!
//! # F16-resident weights
//!
//! F-4/F-5 keep the big projection families and both embedding copies in
//! their source F16 representation when the container is F16, while small
//! tensors remain F32-resident. Projections are transposed once into R-1;
//! activations, the KV cache and accumulators remain F32. No full F32 copy of
//! an F16 weight is made.
//!
//! # Reduction order — unified
//!
//! Every weight GEMM path uses one F32 accumulator per output element, `k`
//! ascending, no FMA: the F16 dispatch (F-6/F-7) and the F32
//! [`gemm_blocked`] AVX2/SSE2 kernels always did, and the F32 scalar tile
//! fallback now accumulates directly instead of folding 256-wide K-block
//! partials. Decode-first F32 parity is therefore **bitwise on every host**,
//! including scalar-only hosts and weight `K > 256`. The F-3 scalar reference
//! remains the gold for the F16 kernels.
//!
//! # Limits
//!
//! Sequence length `T` and a weight's reduction dimension `K` are distinct.
//! The F16/F32 reduction-order boundary above concerns weight `K`; it is not a
//! bound on the number of sequence positions. The other F32 operations retain
//! their existing deterministic ordering. The tests exercise `T <= 64`; the
//! logits are computed in fp32 — no claim is made about any other precision
//! or host.

use std::io::{Read, Seek};
use std::path::Path;

use nova_budget::{BudgetLevel, BudgetPath, ResourceEnvelope};
use nova_tensor::dispatch::dispatch_f16_gemv_accumulate_f32;
/// Re-exported so entry points (the CLI) can create the shared budget without
/// adding a new dependency.
pub use nova_budget::MemoryBudget;
use nova_budget::{MemoryCategory, MemoryReservation};
use nova_errors::Diagnostic;
use nova_mem::{
    guard::BudgetReservationGuard, streaming::StreamingTensorReader, ResidencyLedger,
    ResidencyPolicy, ResidencyTier,
};
use nova_models::nvm::{ModelInventory, ReaderConfig as NvmReaderConfig, TensorDType};
use nova_models::FormatError;
use nova_tensor::{
    act_kernels::ActOp, dispatch_act, dispatch_arith, dispatch_f16_gemm_f32,
    dispatch_f16_gemv_f32, dispatch_rope_apply, dispatch_rms_norm, dispatch_swiglu, f16_convert::f16_to_f32_into,
    gemm_blocked, ArithOp, F16, Policy, ReduceOrder,
};

// DART backend — entirely gated, so a default build cannot see this code.
#[cfg(feature = "dart-backend")]
use nova_dart::{
    budget::AccuracyBudget, cache_adapter::ResidualCacheAdapter,
    file_backed_gemm::nova_dart_file_gemm_f32, file_backed_gemv::nova_dart_file_gemv_f32,
    file_store::ResidualFileStore, prefetch_adapter::ResidualPrefetchAdapter,
    representation::ProgressiveWeights, tile::TileMetadata, SharedResidualIndex,
};
#[cfg(feature = "dart-int8-experimental")]
use nova_dart::experimental_format::ExperimentalResidualIndex;
#[cfg(feature = "dart-backend")]
use std::cell::RefCell;
#[cfg(feature = "dart-backend")]
use std::rc::Rc;
#[cfg(feature = "dart-backend")]
use std::sync::{Arc, Mutex};
#[cfg(feature = "dart-backend")]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "dart-int8-fused-experimental")]
use std::sync::atomic::AtomicBool;
#[cfg(feature = "dart-backend")]
use std::time::Instant;
#[cfg(feature = "dart-backend")]
use nova_events::EventStream;

/// The KV page size fixed by the project lead (2026-11-14): 4 tokens per page.
/// This is a **cache parameter, not an architecture dimension** — it is not
/// read from `ARCH_DESC` and does not vary with the container; the derived
/// page geometry (`kv_elems_per_token`, `kv_elems_per_page`,
/// `kv_page_bytes`) **is** computed at load time from the descriptor dims.
pub(crate) const KV_PAGE_TOKENS: u32 = 4;
/// Byte width of one stored KV element — this path stores K/V as fp32,
/// unquantised, and never quantised (`INFERENCE_ENGINE_SPEC.md` §6).
pub(crate) const KV_ELEMENT_BYTES: u64 = 4;

/// The epsilon of the RMSNorm steps (provisional — see module docs).
pub const REAL_RMSNORM_EPS: f32 = 1e-6;
/// The RoPE base θ for architecture id `2` (provisional — see module docs).
pub const REAL_ROPE_THETA: f32 = 10000.0;
/// The RoPE base θ for architecture id `3` (Qwen2.5 — `config.json` `rope_parameters.rope_theta`, 1e6).
pub const QWEN_ROPE_THETA: f32 = 1_000_000.0;

/// Reader limits for the containers this loader serves.
///
/// `MODEL_FORMAT_SPEC.md` §3.2 sets no section-size limit; the 1 GiB default
/// in [`NvmReaderConfig`] is a reader-side cap sized for the §4-small
/// fixtures. The Qwen2.5-1.5B container carries a 2.88 GB `WEIGHTS` section,
/// so this loader raises the *reader policy* (not the format) to 8 GiB.
fn reader_config() -> NvmReaderConfig {
    NvmReaderConfig {
        max_file_bytes: 8 * 1024 * 1024 * 1024,
        max_declared_section_bytes: 8 * 1024 * 1024 * 1024,
        max_section_count: 1024,
        max_tensor_count: 1_000_000,
        max_producer_toolchain_bytes: 4096,
    }
}

/// The loaded §4-shaped model: resident weights keep their source dtype.
///
/// Big matrices and the tied embedding are stored in an explicit
/// [`WeightStorage`] so an F16 payload remains raw binary16 data while an
/// F32 payload keeps the historical F32 representation. Small tensors remain
/// ordinary F32 vectors. Nothing is quantised, nothing is paged, nothing is
/// KV-cached, and no payload byte is kept beyond the contract tensors. There
/// is no `lm_head.weight`: the tied `embed.weight` serves both the embedding
/// lookup and the output projection.
///
/// **Every dimension is derived at load time from the container's
/// `ARCH_DESC`** (P6-A10): `hidden` as `head_count × head_dim`, `layers`
/// from `block_count`, `heads` from `head_count`, `kv_heads` from
/// `kv_head_count`, `head_dim` and `ffn_width` directly, `vocab` from
/// `vocab_size`, plus `tying_flags`, `position_type`, `norm_type` and
/// `quant_scheme_id`. `kv_width` is derived (`kv_heads × head_dim`) and is
/// internal; `kv_page_bytes` / `kv_elems_per_token` / `kv_elems_per_page`
/// are computed at load from the same dims and the page geometry this
/// path fixes. The id-2 fixture resolves to hidden 64, layers 4, heads 4,
/// kv_heads 2, head_dim 16, ffn 256, vocab 262, tying bit 0 set.
///
/// The fields are `pub(crate)` — the P6-A4 generate path
/// (`real_generate`) reads them directly, exactly as the synthetic
/// generate path reads `SyntheticModel`'s fields. Visibility only; no
/// semantic change.
pub struct RealModel {
    /// The architecture id recorded at load time — `2` (§4-small fixture) or `3` (Qwen2.5-1.5B, provisional).
    pub(crate) architecture_id: u32,
    /// Q projection biases (`[layers][hidden]`), when the container carries them.
    pub(crate) q_bias: Option<Vec<Vec<f32>>>,
    /// K projection biases (`[layers][kv_width]`), when the container carries them.
    pub(crate) k_bias: Option<Vec<Vec<f32>>>,
    /// V projection biases (`[layers][kv_width]`), when the container carries them.
    pub(crate) v_bias: Option<Vec<Vec<f32>>>,
    pub(crate) embed: WeightStorage,     // [vocab, hidden] row-major — used for the token lookup only
    /// `[hidden, vocab]` row-major (`embed.weight^T`) — used by the tied LM-head GEMM. Built once at load (R-1); never transposed per forward call again.
    pub(crate) embed_t: WeightStorage,
    pub(crate) final_norm: Vec<f32>,      // hidden
    pub(crate) norm_attn: Vec<Vec<f32>>,  // len = layers, each hidden
    pub(crate) norm_ffn: Vec<Vec<f32>>,   // len = layers, each hidden
    /// len = layers; each `[hidden, hidden]` row-major, **pre-transposed at load** (R-1) — the GEMM call passes it directly as operand `b` (`[k, n]`).
    pub(crate) q: Vec<WeightStorage>,
    /// len = layers; each `[hidden, kv_width]` row-major, pre-transposed.
    pub(crate) k: Vec<WeightStorage>,
    /// len = layers; each `[hidden, kv_width]` row-major, pre-transposed.
    pub(crate) v: Vec<WeightStorage>,
    /// len = layers; each `[hidden, hidden]` row-major, pre-transposed.
    pub(crate) o: Vec<WeightStorage>,
    /// len = layers; each `[hidden, ffn_width]` row-major, pre-transposed.
    pub(crate) gate: Vec<WeightStorage>,
    /// len = layers; each `[hidden, ffn_width]` row-major, pre-transposed.
    pub(crate) up: Vec<WeightStorage>,
    /// len = layers; each `[ffn_width, hidden]` row-major, pre-transposed.
    pub(crate) down: Vec<WeightStorage>,
    /// Hidden width — derived at load as `heads × head_dim` (P6-A10).
    pub(crate) hidden: usize,
    /// Number of pre-norm blocks — from `ARCH_DESC.block_count`.
    pub(crate) layers: usize,
    /// Number of attention heads — from `ARCH_DESC.head_count`.
    pub(crate) heads: usize,
    /// Number of key/value heads (grouped-query attention).
    pub(crate) kv_heads: usize,
    /// Head dimension — from `ARCH_DESC.head_dim`.
    pub(crate) head_dim: usize,
    /// SwiGLU feed-forward width — from `ARCH_DESC.ffn_width`.
    pub(crate) ffn_width: usize,
    /// Vocabulary size — from `ARCH_DESC.vocab_size` (tied LM head).
    pub(crate) vocab: usize,
    /// K/V row width — derived (`kv_heads × head_dim`).
    pub(crate) kv_width: usize,
    /// Embedding-tying flags — from `ARCH_DESC.tying_flags` (bit 0 = tied).
    /// Recorded at load; consulted only by the load-time validation and the
    /// P6-A10 unit tests.
    #[allow(dead_code)]
    pub(crate) tying_flags: u32,
    /// Position-encoding type id — from `ARCH_DESC.position_type` (1 = RoPE).
    /// Recorded at load; consulted only by the load-time validation and the
    /// P6-A10 unit tests.
    #[allow(dead_code)]
    pub(crate) position_type: u16,
    /// Normalisation type id — from `ARCH_DESC.norm_type` (1 = RMSNorm).
    /// Recorded at load; consulted only by the load-time validation and the
    /// P6-A10 unit tests.
    #[allow(dead_code)]
    pub(crate) norm_type: u16,
    /// Quantisation scheme id — from the header (recorded in the descriptor; must match).
    /// Recorded at load; consulted only by the load-time validation and the
    /// P6-A10 unit tests.
    #[allow(dead_code)]
    pub(crate) quant_scheme_id: u16,
    /// K/V elements per token — derived at load (`2 × layers × kv_heads × head_dim`).
    pub(crate) kv_elems_per_token: usize,
    /// K/V elements per page — derived at load (`kv_elems_per_token × page_tokens`).
    pub(crate) kv_elems_per_page: usize,
    /// Bytes per page — derived at load (f32 elements × 4). Computed from
    /// `layers`, `kv_heads`, `head_dim`, the fp32 element width and the
    /// lead-fixed page-token geometry; asserted by the P6-A10 unit tests.
    /// Not yet consumed by the fp32 runtime path.
    #[allow(dead_code)]
    pub(crate) kv_page_bytes: u64,
    /// Content-hash prefix registry shared across generations of this
    /// instance — the P6-A4 prefix-sharing mechanism (mirrors the synthetic
    /// path's `PrefixCache`).
    pub(crate) prefix_cache: std::cell::RefCell<crate::real_generate::PrefixCache>,
    /// Weights fingerprint computed at load time — FNV-1a-64 over the
    /// payload bytes of every tensor in the directory order. Folded into
    /// the KV prefix key; see [`crate::weights_fingerprint`].
    pub(crate) fingerprint: u64,
    /// Charge for the resident weight set against the shared memory budget,
    /// when one was supplied at load. Lives exactly as long as the weights.
    #[allow(dead_code)]
    weight_reservation: Option<MemoryReservation>,
}

/// Resident storage for one model weight.
///
/// The dtype is part of the type, never inferred from an ambiguous byte
/// vector. F16 weights are kept as raw binary16 bit patterns and decoded only
/// at their point of use; F32 weights retain the historical representation.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum WeightStorage {
    /// Raw binary16 values, row-major.
    F16(Vec<u16>),
    /// Binary32 values, row-major.
    F32(Vec<f32>),
    /// INT8 base resident, F16 residual streamed from disk. Gated by the
    /// `dart-backend` feature; never produced by the default `load` path.
    #[cfg(feature = "dart-backend")]
    Dart(Rc<RefCell<DartResident>>),
}

/// All mutable DART collaborators for one weight matrix. Interior mutability
/// is required because the GEMM entry points take `&WeightStorage`.
#[cfg(feature = "dart-backend")]
pub(crate) struct DartResident {
    weights: ProgressiveWeights,
    tiles: Vec<TileMetadata>,
    store: ResidualFileStore,
    cache: Arc<Mutex<ResidualCacheAdapter>>,
    prefetch: Option<ResidualPrefetchAdapter>,
    budget: AccuracyBudget,
    /// Previous cumulative cache stats, to report per-call deltas (not sums).
    cache_prev: (u64, u64, u64),
    /// Charge for the resident INT8 base weights (model lifetime). Held for
    /// its Drop; never read.
    #[allow(dead_code)]
    base_reservation: Option<MemoryReservation>,
}

#[cfg(feature = "dart-backend")]
impl std::fmt::Debug for DartResident {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DartResident")
            .field("k", &self.weights.k)
            .field("n", &self.weights.n)
            .field("tiles", &self.tiles.len())
            .finish()
    }
}

#[cfg(feature = "dart-backend")]
impl PartialEq for DartResident {
    fn eq(&self, other: &Self) -> bool {
        self.weights.base_i8 == other.weights.base_i8
            && self.weights.base_scale == other.weights.base_scale
    }
}

impl WeightStorage {
    /// Convert a resident tensor into F32.
    ///
    /// This is used only for small tensors. Big families never take this path:
    /// an F16 big weight must remain raw F16 until the scalar kernel decodes
    /// it at the point of use.
    pub(crate) fn into_small_f32(self) -> Vec<f32> {
        match self {
            Self::F16(values) => {
                let mut decoded = vec![0.0f32; values.len()];
                f16_to_f32_into(&values, &mut decoded);
                decoded
            }
            Self::F32(values) => values,
            #[cfg(feature = "dart-backend")]
            Self::Dart(cell) => {
                // DART is only used for big matrices, which never take this
                // path. Decode the resident INT8 base rather than panic.
                let state = cell.borrow();
                let w = &state.weights;
                let mut out = vec![0.0f32; w.k * w.n];
                for row in 0..w.k {
                    for col in 0..w.n {
                        out[row * w.n + col] = w.base_i8[row * w.n + col] as f32 * w.base_scale[row];
                    }
                }
                out
            }
        }
    }

    /// The allocated bytes held by the F16 variant, or zero for an F32 tensor.
    pub(crate) fn allocated_f16_bytes(&self) -> usize {
        match self {
            Self::F16(values) => values.capacity() * std::mem::size_of::<u16>(),
            Self::F32(_) => 0,
            #[cfg(feature = "dart-backend")]
            Self::Dart(_) => 0,
        }
    }

    /// The allocated bytes held by the F32 variant, or zero for an F16 tensor.
    pub(crate) fn allocated_f32_bytes(&self) -> usize {
        match self {
            Self::F16(_) => 0,
            Self::F32(values) => values.capacity() * std::mem::size_of::<f32>(),
            #[cfg(feature = "dart-backend")]
            Self::Dart(cell) => {
                let w = &cell.borrow().weights;
                w.base_i8.len() + w.base_scale.len() * std::mem::size_of::<f32>()
            }
        }
    }

    /// Borrow F16 weights as raw binary16 values.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn as_f16(&self) -> Option<&[u16]> {
        match self {
            Self::F16(values) => Some(values),
            Self::F32(_) => None,
            #[cfg(feature = "dart-backend")]
            Self::Dart(_) => None,
        }
    }

    /// Borrow F32 weights.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn as_f32(&self) -> Option<&[f32]> {
        match self {
            Self::F16(_) => None,
            Self::F32(values) => Some(values),
            #[cfg(feature = "dart-backend")]
            Self::Dart(_) => None,
        }
    }

    /// Decode one embedding row into an F32 destination.
    pub(crate) fn decode_embedding_row_into(
        &self,
        row: usize,
        width: usize,
        destination: &mut [f32],
    ) -> Result<(), Diagnostic> {
        if destination.len() != width {
            return Err(Diagnostic::new(
                "NOVA2104",
                format!(
                    "embedding row destination has {} elements; expected {width}",
                    destination.len()
                ),
            ));
        }
        match self {
            Self::F16(values) => {
                let start = row.checked_mul(width).ok_or_else(|| {
                    Diagnostic::new("NOVA2104", "embedding row offset overflowed")
                })?;
                let end = start.checked_add(width).ok_or_else(|| {
                    Diagnostic::new("NOVA2104", "embedding row end overflowed")
                })?;
                let source = values.get(start..end).ok_or_else(|| {
                    Diagnostic::new(
                        "NOVA2104",
                        format!("embedding row {row} is outside the resident tensor"),
                    )
                })?;
                f16_to_f32_into(source, destination);
                Ok(())
            }
            Self::F32(values) => {
                let start = row.checked_mul(width).ok_or_else(|| {
                    Diagnostic::new("NOVA2104", "embedding row offset overflowed")
                })?;
                let end = start.checked_add(width).ok_or_else(|| {
                    Diagnostic::new("NOVA2104", "embedding row end overflowed")
                })?;
                let source = values.get(start..end).ok_or_else(|| {
                    Diagnostic::new(
                        "NOVA2104",
                        format!("embedding row {row} is outside the resident tensor"),
                    )
                })?;
                destination.copy_from_slice(source);
                Ok(())
            }
            #[cfg(feature = "dart-backend")]
            Self::Dart(cell) => {
                let state = cell.borrow();
                let w = &state.weights;
                let start = row
                    .checked_mul(width)
                    .ok_or_else(|| Diagnostic::new("NOVA2104", "embedding row offset overflowed"))?;
                let end = start.checked_add(width).ok_or_else(|| {
                    Diagnostic::new("NOVA2104", "embedding row end overflowed")
                })?;
                if end > w.base_i8.len() {
                    return Err(Diagnostic::new(
                        "NOVA2104",
                        format!("embedding row {row} is outside the DART base"),
                    ));
                }
                for (index, value) in destination.iter_mut().enumerate() {
                    *value = w.base_i8[start + index] as f32 * w.base_scale[row];
                }
                Ok(())
            }
        }
    }
}

/// The converter (Phase A) stores every 2-D F16 tensor; only these per-layer
/// matrices are swapped to DART. Embeddings, norms and biases stay F16/F32.
#[cfg(feature = "dart-backend")]
/// Aggregate DART kernel statistics for the C3 performance report.
#[cfg(feature = "dart-backend")]
static DART_CALLS: AtomicU64 = AtomicU64::new(0);

/// C15: opt-in runtime switch for fused INT8 execution. Off by default even
/// when the feature is compiled in; enabled only by an explicit caller.
#[cfg(feature = "dart-int8-fused-experimental")]
static FUSED_ENABLED: AtomicBool = AtomicBool::new(false);

/// Enable/disable fused INT8 execution at runtime. Does not affect BF16 or
/// the legacy INT8 decode path.
#[cfg(feature = "dart-int8-fused-experimental")]
pub fn set_fused_int8(enabled: bool) {
    FUSED_ENABLED.store(enabled, Ordering::Relaxed);
    nova_dart::cache_adapter::fused_outcomes_reset();
}

/// Whether fused INT8 execution is currently enabled.
#[cfg(feature = "dart-int8-fused-experimental")]
pub fn fused_int8_enabled() -> bool {
    FUSED_ENABLED.load(Ordering::Relaxed)
}
#[cfg(feature = "dart-backend")]
static DART_GEMM_NS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "dart-backend")]
static DART_TILES_LOADED: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "dart-backend")]
static DART_TILES_CACHED: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "dart-backend")]
static DART_TILES_SKIPPED: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "dart-backend")]
static DART_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "dart-backend")]
static DART_CACHE_MISSES: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "dart-backend")]
static DART_CACHE_EVICTIONS: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "dart-backend")]
pub fn dart_perf_snapshot() -> (u64, u64, u64, u64, u64, u64, u64, u64) {
    (
        DART_CALLS.load(Ordering::Relaxed),
        DART_GEMM_NS.load(Ordering::Relaxed),
        DART_TILES_LOADED.load(Ordering::Relaxed),
        DART_TILES_CACHED.load(Ordering::Relaxed),
        DART_TILES_SKIPPED.load(Ordering::Relaxed),
        DART_CACHE_HITS.load(Ordering::Relaxed),
        DART_CACHE_MISSES.load(Ordering::Relaxed),
        DART_CACHE_EVICTIONS.load(Ordering::Relaxed),
    )
}

#[cfg(feature = "dart-backend")]
pub fn dart_perf_reset() {
    DART_CALLS.store(0, Ordering::Relaxed);
    DART_GEMM_NS.store(0, Ordering::Relaxed);
    DART_TILES_LOADED.store(0, Ordering::Relaxed);
    DART_TILES_CACHED.store(0, Ordering::Relaxed);
    DART_TILES_SKIPPED.store(0, Ordering::Relaxed);
    DART_CACHE_HITS.store(0, Ordering::Relaxed);
    DART_CACHE_MISSES.store(0, Ordering::Relaxed);
    DART_CACHE_EVICTIONS.store(0, Ordering::Relaxed);
    nova_dart::dart_io_reset();
    nova_dart::profile::reset();
}

#[cfg(feature = "dart-backend")]
fn cache_delta(prev: &mut (u64, u64, u64), current: (u64, u64, u64)) -> (u64, u64, u64) {
    let delta = (
        current.0.saturating_sub(prev.0),
        current.1.saturating_sub(prev.1),
        current.2.saturating_sub(prev.2),
    );
    *prev = current;
    delta
}

/// Opt-in stage profiler. Active only when `NOVA_DART_STAGES` is set; the
/// default build and default runtime path are unaffected.
#[cfg(feature = "dart-backend")]
fn dart_stage(label: &str) {
    if nova_core::env::var("NOVA_DART_STAGES").is_some() {
        if let Some(bytes) = nova_core::procfs::vmrss_bytes() {
            eprintln!("[DART-STAGE] {label}: {} MiB", bytes / (1024 * 1024));
        }
    }
}

#[cfg(feature = "dart-backend")]
fn is_dart_matrix(name: &str) -> bool {
    name.starts_with("layers.")
        && name.ends_with(".weight")
        && !name.contains(".norm.")
        && (name.contains(".attn.") || name.contains(".ffn."))
}

impl RealModel {
    /// Load a §4-shaped `.nvm` container from `path`.
    ///
    /// Reads exactly the one file named; the `.nvm` reader validates CRCs
    /// before any byte is used. The container must declare embedded weights and a
    /// supported architecture id (`2` §4-small, `3` Qwen2.5-1.5B provisional) as
    /// well as the exact tensor contract — anything else is refused (see the
    /// module documentation for codes).
    ///
    /// **Two-pass design.** Pass A validates the whole image in memory
    /// (`fs::read` → `ModelInventory::from_bytes` → weights fingerprint) and
    /// then drops it; pass B streams each tensor's byte range straight from a
    /// second file handle. The image is never co-resident with the resident
    /// model, which keeps the 1.5B-parameter case inside a 16 GB machine.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        Self::load_impl(path, false, None).map(|(model, _)| model)
    }

    /// As [`Self::load`], charging the load to an existing shared
    /// [`MemoryBudget`] (the same handle used by DART and KV).
    ///
    /// The image buffer is reserved before it is read and released before any
    /// resident weight is allocated; resident weights are reserved as one set
    /// whose lifetime equals the model's. Without a budget, behaviour is
    /// exactly that of [`Self::load`].
    pub fn load_with_budget(
        path: impl AsRef<Path>,
        memory_budget: Option<MemoryBudget>,
    ) -> Result<Self, FormatError> {
        Self::load_impl(path, false, memory_budget).map(|(model, _)| model)
    }

    /// As [`Self::load`], but also returns the verified directory so a DART
    /// load does not have to read the multi-gigabyte image a second time.
    fn load_impl(
        path: impl AsRef<Path>,
        skip_dart_matrices: bool,
        memory_budget: Option<MemoryBudget>,
    ) -> Result<(Self, ModelInventory), FormatError> {
        // The image is charged before it is read: its exact file length comes
        // from metadata and is checked again against the bytes returned.
        let image_bytes = nova_core::fs::open(path.as_ref())
            .and_then(|file| file.len())
            .map_err(|e| FormatError {
                code: "NOVA8003",
                message: format!("the model file cannot be inspected: {e}"),
            })?;
        let image_reservation = match &memory_budget {
            Some(budget) => Some(
                budget
                    .try_reserve(MemoryCategory::LoaderInputBuffer, image_bytes)
                    .map_err(|error| FormatError {
                        code: error.code(),
                        message: error.to_string(),
                    })?,
            ),
            None => None,
        };
        let bytes = nova_core::fs::read(path.as_ref()).map_err(|e| FormatError {
            code: "NOVA8003",
            message: format!("the model file cannot be read: {e}"),
        })?;
        if bytes.len() as u64 != image_bytes {
            return Err(FormatError {
                code: "NOVA8003",
                message: format!(
                    "the model file changed while reading: metadata declared {image_bytes} B, read {} B",
                    bytes.len()
                ),
            });
        }
        let inventory = ModelInventory::from_bytes(&bytes, &reader_config())?;
        if !inventory.embedded_weights {
            return Err(FormatError {
                code: "NOVA8009",
                message: "the container declares external-reference mode (EMBEDDED_WEIGHTS is clear); this loader supports embedded weights only".to_string(),
            });
        }
        // R-4-U2: the folded fingerprint is produced during the single
        // verification pass when the directory order is file-offset monotone;
        // otherwise fall back to the standalone pass (unchanged behaviour).
        let fingerprint = inventory
            .weights_fnv
            .unwrap_or_else(|| crate::weights_fingerprint(&inventory, &bytes));
        // The whole image is released before any resident weight allocation
        // happens; the image reservation ends with it.
        drop(bytes);
        drop(image_reservation);

        let mut file = nova_core::fs::open(path.as_ref()).map_err(|e| FormatError {
            code: "NOVA8003",
            message: format!("the model file cannot be re-opened for the payload pass: {e}"),
        })?;
        let inventory_for_caller = inventory.clone();
        let model = Self::from_validated(inventory, fingerprint, move |tensor| {
            let mut buffer = vec![0u8; tensor.size as usize];
            file.seek(std::io::SeekFrom::Start(tensor.offset)).map_err(|e| FormatError {
                code: "NOVA8003",
                message: format!("cannot seek the payload of tensor {:?}: {e}", tensor.name),
            })?;
            file.read_exact(&mut buffer).map_err(|e| FormatError {
                code: "NOVA8003",
                message: format!("cannot read the payload of tensor {:?}: {e}", tensor.name),
            })?;
            Ok(buffer)
        }, skip_dart_matrices, memory_budget)?;
        Ok((model, inventory_for_caller))
    }

    /// Load a model whose large weight matrices come from a DART v2 container.
    ///
    /// The `.nvm` path still supplies the architecture, CRC verification,
    /// small tensors and embeddings — the `.dart` format carries no ARCH_DESC.
    /// Only the big 2-D weight families are replaced; the INT8 base is resident,
    /// the F16 residual stays on disk and is streamed by the DART kernels.
    /// Disabled unless the `dart-backend` feature is enabled.
    #[cfg(feature = "dart-backend")]
    pub fn load_dart(model_path: &str, dart_path: &str) -> Result<Self, Diagnostic> {
        Self::load_dart_impl(model_path, dart_path, None, None)
    }

    /// As [`Self::load_dart`], charging DART storage to an existing shared
    /// [`MemoryBudget`] (the same handle used by KV and other components).
    ///
    /// No budget is created here: without one, behaviour is unchanged.
    #[cfg(feature = "dart-backend")]
    pub fn load_dart_with_budget(
        model_path: &str,
        dart_path: &str,
        memory_budget: Option<MemoryBudget>,
    ) -> Result<Self, Diagnostic> {
        Self::load_dart_impl(model_path, dart_path, None, memory_budget)
    }

    /// Load DART weights whose residual tiles come from a v2Experiment
    /// INT8 block-scaled file. BF16 `.dart` still supplies the INT8 base and
    /// architecture; the experimental file supplies only the residual.
    #[cfg(feature = "dart-int8-experimental")]
    pub fn load_dart_int8(
        model_path: &str,
        dart_path: &str,
        int8_path: &str,
    ) -> Result<Self, Diagnostic> {
        Self::load_dart_impl(model_path, dart_path, Some(int8_path), None)
    }

    #[cfg(feature = "dart-backend")]
    fn load_dart_impl(
        model_path: &str,
        dart_path: &str,
        int8_path: Option<&str>,
        memory_budget: Option<MemoryBudget>,
    ) -> Result<Self, Diagnostic> {
        #[cfg(not(feature = "dart-int8-experimental"))]
        let _ = int8_path;
        dart_stage("load_dart:enter");
        // Streaming validation: no 3 GB container image is ever materialised.
        let inventory = ModelInventory::validate_streaming(Path::new(model_path), &reader_config())
            .map_err(|e| Diagnostic::new(e.code, e.message))?;
        dart_stage("after validate_streaming");
        let fingerprint = inventory.weights_fnv.unwrap_or(0);
        let inventory_for_loop = inventory.clone();
        let mut payload_file = nova_core::fs::open(Path::new(model_path)).map_err(|e| {
            Diagnostic::new(
                "NOVA8003",
                format!("the model file cannot be re-opened for the payload pass: {e}"),
            )
        })?;
        let mut model = Self::from_validated(inventory, fingerprint, move |tensor| {
            let mut buffer = vec![0u8; tensor.size as usize];
            payload_file.seek(std::io::SeekFrom::Start(tensor.offset))
                .map_err(|e| FormatError {
                    code: "NOVA8003",
                    message: format!("cannot seek the payload of tensor {:?}: {e}", tensor.name),
                })?;
            payload_file.read_exact(&mut buffer)
                .map_err(|e| FormatError {
                    code: "NOVA8003",
                    message: format!("cannot read the payload of tensor {:?}: {e}", tensor.name),
                })?;
            Ok(buffer)
        }, true, memory_budget.clone()).map_err(|e| Diagnostic::new(e.code, e.message))?;
        dart_stage("after from_validated (big F16 matrices skipped)");
        // Parse the .dart tile index ONCE for the whole model. Every tensor
        // receives a lightweight projection over this shared index instead of
        // rebuilding the complete BTreeMap for each matrix.
        let shared = SharedResidualIndex::open_with_budget(Path::new(dart_path), memory_budget.clone())
            .map_err(|e| Diagnostic::new("NOVA8003", format!("DART container cannot be opened: {e}")))?;
        dart_stage(&format!("after shared index open: tiles={}", shared.tile_count()));
        #[cfg(feature = "dart-int8-experimental")]
        let int8_index = match int8_path {
            Some(path) => Some(Arc::new(Mutex::new(
                ExperimentalResidualIndex::open(Path::new(path)).map_err(|e| {
                    Diagnostic::new(
                        "NOVA8003",
                        format!("v2Experiment residual container cannot be opened: {e}"),
                    )
                })?,
            ))),
            None => None,
        };
        #[cfg(feature = "dart-int8-experimental")]
        dart_stage(&format!(
            "int8_experimental={}",
            int8_index.as_ref().map(|index| index.lock().unwrap().tile_count()).unwrap_or(0)
        ));
        // Bounded per-tensor cache. The default 8 MiB keeps generation RSS
        // under 4 GiB. C9 experiments may override it with NOVA_DART_CACHE_MIB.
        let dart_cache_bytes: u64 = nova_core::env::var("NOVA_DART_CACHE_MIB")
            .and_then(|value| value.parse::<u64>().ok())
            .map(|mib| mib.saturating_mul(1024 * 1024))
            .unwrap_or(8 * 1024 * 1024);
        dart_stage(&format!("cache_budget_mib={}", dart_cache_bytes / (1024 * 1024)));
        let mut tensor_index = 0u64; // the converter numbers all 2-D F16 tensors sequentially
        let mut dart_replacements = 0usize;
        for tensor in inventory_for_loop
            .tensors
            .iter()
            .filter(|t| t.dtype == TensorDType::F16 && t.shape.len() == 2)
        {
            if is_dart_matrix(&tensor.name) {
                let mut store = shared.store_for(tensor_index).map_err(|e| {
                    Diagnostic::new("NOVA8003", format!("DART tile view cannot be opened: {e}"))
                })?;
                // INT8 experimental path: transparently decode residual tiles
                // from the v2Experiment container inside `store.read_tile`.
                #[cfg(feature = "dart-int8-experimental")]
                if let Some(index) = int8_index.as_ref() {
                    store.attach_int8_source(Arc::clone(index));
                }
                // The converter stores per-layer matrices transposed (the
                // layout the engine's GEMM actually consumes), so the
                // effective [k, n] is the reverse of the raw directory shape.
                let (k, n) = if is_dart_matrix(&tensor.name) {
                    (tensor.shape[1] as usize, tensor.shape[0] as usize)
                } else {
                    (tensor.shape[0] as usize, tensor.shape[1] as usize)
                };
                // P1-02-W2R: the INT8 base stays resident for the model
                // lifetime, so its bytes are charged to the shared budget
                // before the allocation. The guard lives in DartResident.
                let base_reservation = match &memory_budget {
                    Some(budget) => Some(
                        budget
                            .try_reserve(
                                MemoryCategory::DartBaseWeights,
                                (k as u64)
                                    .saturating_mul(n as u64)
                                    .saturating_add((k as u64).saturating_mul(4)),
                            )
                            .map_err(|e| Diagnostic::new(e.code(), e.to_string()))?,
                    ),
                    None => None,
                };
                let (base_i8, base_scale) = store.read_base(tensor_index).map_err(|e| {
                    Diagnostic::new("NOVA8003", format!("DART base cannot be read: {e}"))
                })?;
                if base_i8.len() != k * n || base_scale.len() != k {
                    return Err(Diagnostic::new(
                        "NOVA8007",
                        format!("DART base for {} has inconsistent geometry", tensor.name),
                    ));
                }
                let weights = ProgressiveWeights {
                    base_i8,
                    base_scale,
                    residual_f16: None, // residual stays on disk
                    k,
                    n,
                };
                #[cfg(feature = "dart-int8-experimental")]
                let tiles: Vec<TileMetadata> = match int8_index.as_ref() {
                    Some(index) => index
                        .lock()
                        .map_err(|_| Diagnostic::new("NOVA7008", "INT8 index lock poisoned"))?
                        .tiles_for(tensor_index)
                        .into_iter()
                        .map(|view| TileMetadata {
                            tile_id: view.tile_id,
                            tensor_id: view.tensor_id,
                            k_start: view.k_start,
                            k_end: view.k_end,
                            n_start: view.n_start,
                            n_end: view.n_end,
                            residual_offset: 0,
                            // The decoded residual handed to the kernel is a
                            // binary16-style bit pattern (2 bytes/element),
                            // identical in size to the BF16 residual payload.
                            residual_size_bytes: (view.k_end - view.k_start)
                                * (view.n_end - view.n_start)
                                * 2,
                            max_abs_residual: 0.0,
                            encoding_error_bound: 0.0,
                            checksum: 0, // CRC is verified by ExperimentalResidualIndex
                            precision_bits: 16,
                        })
                        .collect(),
                    None => store
                        .tiles
                        .values()
                        .filter(|record| record.tensor_id == tensor_index)
                        .map(|record| TileMetadata {
                            tile_id: record.tile_id,
                            tensor_id: record.tensor_id,
                            k_start: record.k_start,
                            k_end: record.k_end,
                            n_start: record.n_start,
                            n_end: record.n_end,
                            residual_offset: 0,
                            residual_size_bytes: record.payload_len as usize,
                            max_abs_residual: 0.0,
                            encoding_error_bound: 0.0,
                            checksum: record.checksum,
                            precision_bits: 16,
                        })
                        .collect(),
                };
                #[cfg(not(feature = "dart-int8-experimental"))]
                let tiles: Vec<TileMetadata> = store
                    .tiles
                    .values()
                    .filter(|record| record.tensor_id == tensor_index)
                    .map(|record| TileMetadata {
                        tile_id: record.tile_id,
                        tensor_id: record.tensor_id,
                        k_start: record.k_start,
                        k_end: record.k_end,
                        n_start: record.n_start,
                        n_end: record.n_end,
                        residual_offset: 0,
                        residual_size_bytes: record.payload_len as usize,
                        max_abs_residual: 0.0,
                        encoding_error_bound: 0.0,
                        checksum: record.checksum,
                        precision_bits: 16,
                    })
                    .collect();
                let mut dart_cache = ResidualCacheAdapter::new(
                    model.fingerprint,
                    ResidencyLedger::new(&ResourceEnvelope::new(), ResidencyPolicy::default()),
                    EventStream::new("dart"),
                );
                if let Some(budget) = &memory_budget {
                    dart_cache.set_memory_budget(budget.clone());
                }
                dart_cache
                    .set_ceilings(dart_cache_bytes, dart_cache_bytes)
                    .map_err(|e| {
                        Diagnostic::new("NOVA4001", format!("DART cache ceiling refused: {e}"))
                    })?;
                #[cfg(feature = "dart-int8-fused-experimental")]
                {
                    let int8_bytes: u64 = nova_core::env::var("NOVA_DART_INT8_CACHE_MIB")
                        .and_then(|value| value.parse::<u64>().ok())
                        .map(|mib| mib.saturating_mul(1024 * 1024))
                        .unwrap_or(16 * 1024 * 1024);
                    dart_cache
                        .set_int8_ceiling(int8_bytes)
                        .map_err(|_| {
                            Diagnostic::new(
                                "NOVA4001",
                                "DART INT8 cache ceiling refused by the shared memory budget",
                            )
                        })?;
                }
                let resident = DartResident {
                    weights,
                    tiles,
                    store,
                    cache: Arc::new(Mutex::new(dart_cache)),
                    prefetch: Some(ResidualPrefetchAdapter::new()),
                    // A negative accuracy budget forces the selector to keep
                    // every tile: total_error_bound <= budget is never true.
                    cache_prev: (0, 0, 0),
                    budget: AccuracyBudget::new(
                        match nova_core::env::var("NOVA_DART_BUDGET").as_deref() {
                            Some("base") => f32::MAX, // selector keeps no tile
                            Some("partial") => 0.05,
                            _ => -1.0, // full residual: every tile selected
                        },
                        usize::MAX,
                    ),
                    base_reservation,
                };
                model.replace_weight(
                    &tensor.name,
                    WeightStorage::Dart(Rc::new(RefCell::new(resident))),
                )?;
                dart_replacements += 1;
            }
            if tensor_index % 25 == 0 {
                dart_stage(&format!("tensor_index={tensor_index}"));
            }
            tensor_index += 1;
        }
        dart_stage(&format!("after all DART bases installed; replacements={dart_replacements}"));
        Ok(model)
    }

    /// Replace one big weight matrix by its DART representation.
    #[cfg(feature = "dart-backend")]
    fn replace_weight(&mut self, name: &str, storage: WeightStorage) -> Result<(), Diagnostic> {
        let parts: Vec<&str> = name.split('.').collect();
        if parts.len() != 5 || parts[0] != "layers" || parts[4] != "weight" {
            return Err(Diagnostic::new(
                "NOVA8007",
                format!("unexpected DART weight name {name:?}"),
            ));
        }
        let layer: usize = parts[1].parse().map_err(|_| {
            Diagnostic::new("NOVA8007", format!("invalid DART layer index in {name:?}"))
        })?;
        if layer >= self.layers {
            return Err(Diagnostic::new(
                "NOVA8007",
                format!("DART layer {layer} is outside the model"),
            ));
        }
        match (parts[2], parts[3]) {
            ("attn", "q") => self.q[layer] = storage,
            ("attn", "k") => self.k[layer] = storage,
            ("attn", "v") => self.v[layer] = storage,
            ("attn", "o") => self.o[layer] = storage,
            ("ffn", "gate") => self.gate[layer] = storage,
            ("ffn", "up") => self.up[layer] = storage,
            ("ffn", "down") => self.down[layer] = storage,
            _ => {
                return Err(Diagnostic::new(
                    "NOVA8007",
                    format!("unsupported DART weight family {name:?}"),
                ))
            }
        }
        Ok(())
    }

    /// Validate a container image and build the model from it.
    /// Exposed for tests and for in-memory callers; `load` is the normal path.
    ///
    /// Every dimension is derived here, at load time, from the container's
    /// `ARCH_DESC` (P6-A10): `hidden` is not a descriptor field and is
    /// derived as `head_count × head_dim`; everything else is read from the
    /// descriptor, and the tensor directory is then checked against the
    /// derived contract. Nothing is fixed; nothing is taken from `REAL_*`
    /// constants (there is none in the engine).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        Self::from_bytes_with_reader_config(bytes, &reader_config())
    }

    /// Validate a container image with an explicit reader configuration.
    pub fn from_bytes_with_reader_config(bytes: &[u8], config: &NvmReaderConfig) -> Result<Self, FormatError> {
        let inventory = ModelInventory::from_bytes(bytes, config)?;
        if !inventory.embedded_weights {
            return Err(FormatError {
                code: "NOVA8009",
                message: "the container declares external-reference mode (EMBEDDED_WEIGHTS is clear); this loader supports embedded weights only".to_string(),
            });
        }
        let fingerprint = inventory
            .weights_fnv
            .unwrap_or_else(|| crate::weights_fingerprint(&inventory, bytes));
        let image = bytes;
        Self::from_validated(inventory, fingerprint, move |tensor| {
            let start = tensor.offset as usize;
            let end = start
                .checked_add(tensor.size as usize)
                .expect("the reader verified every payload offset + size fits the file");
            Ok(image[start..end].to_vec())
        }, false, None)
    }

    /// Shared body of the two loaders: derive the geometry from `ARCH_DESC`, reconcile
    /// the directory against it, then materialise tensors one at a time through
    /// `read_payload`. F16 payloads remain raw binary16 for the big families;
    /// small tensors are decoded into F32 exactly once at ingestion.
    fn from_validated(
        inventory: ModelInventory,
        fingerprint: u64,
        mut read_payload: impl FnMut(&nova_models::nvm::TensorInfo) -> Result<Vec<u8>, FormatError>,
        skip_dart_matrices: bool,
        memory_budget: Option<MemoryBudget>,
    ) -> Result<Self, FormatError> {
        if inventory.architecture_id != 2 && inventory.architecture_id != 3 {
            return Err(FormatError {
                code: "NOVA8007",
                message: format!(
                    "architecture id {} is not supported by this loader (supported: 2, 3 — id 1 is the synthetic tiny architecture)",
                    inventory.architecture_id
                ),
            });
        }

        // ---- Derive the geometry from ARCH_DESC (P6-A10) ----
        let arch = &inventory.architecture;
        let usize_dim = |value: u32, name: &str| -> Result<usize, FormatError> {
            usize::try_from(value).map_err(|_| FormatError {
                code: "NOVA8006",
                message: format!("ARCH_DESC {name} ({value}) does not fit a usize"),
            })
        };
        let layers = usize_dim(arch.block_count, "block_count")?;
        let heads = usize_dim(arch.head_count, "head_count")?;
        let kv_heads = usize_dim(arch.kv_head_count, "kv_head_count")?;
        let head_dim = usize_dim(arch.head_dim, "head_dim")?;
        let ffn_width = usize_dim(arch.ffn_width, "ffn_width")?;
        let vocab = usize_dim(arch.vocab_size, "vocab_size")?;
        if layers == 0 || heads == 0 || kv_heads == 0 || head_dim == 0 || ffn_width == 0 || vocab == 0 {
            return Err(FormatError {
                code: "NOVA8007",
                message: "ARCH_DESC declares degenerate geometry (a zero block/head/kv/head_dim/ffn/vocab); this loader requires positive, non-degenerate geometry".to_string(),
            });
        }
        if head_dim % 2 != 0 {
            return Err(FormatError {
                code: "NOVA8007",
                message: format!("ARCH_DESC head_dim {head_dim} is odd; RoPE requires an even head_dim (dimension pairs)"),
            });
        }
        if heads % kv_heads != 0 {
            return Err(FormatError {
                code: "NOVA8007",
                message: format!("ARCH_DESC head_count {heads} is not a multiple of kv_head_count {kv_heads}; grouped-query attention requires heads ≡ 0 (mod kv_heads)"),
            });
        }
        if arch.norm_type != 1 {
            return Err(FormatError {
                code: "NOVA8007",
                message: format!("arch_desc norm_type {} is not implemented by this path (1 = RMSNorm, scale only)", arch.norm_type),
            });
        }
        if arch.position_type != 1 {
            return Err(FormatError {
                code: "NOVA8007",
                message: format!("arch_desc position_type {} is not implemented by this path (1 = RoPE)", arch.position_type),
            });
        }
        if arch.quant_scheme_id != 0 {
            return Err(FormatError {
                code: "NOVA8007",
                message: format!("arch_desc quant_scheme_id {} is not supported by this path (0 = none; this path serves unquantised f16/f32 weights only)", arch.quant_scheme_id),
            });
        }
        if arch.tying_flags & 1 == 0 {
            return Err(FormatError {
                code: "NOVA8007",
                message: "arch_desc tying_flags bit 0 is clear (embeddings not tied); this path serves the tied LM head only".to_string(),
            });
        }
        let hidden = heads.checked_mul(head_dim).ok_or_else(|| FormatError {
            code: "NOVA8006",
            message: format!("head_count {heads} × head_dim {head_dim} overflowed"),
        })?;
        let kv_width = kv_heads.checked_mul(head_dim).ok_or_else(|| FormatError {
            code: "NOVA8006",
            message: format!("kv_head_count {kv_heads} × head_dim {head_dim} overflowed"),
        })?;

        let kv_elems_per_token = 2usize
            .checked_mul(layers)
            .and_then(|v| v.checked_mul(kv_heads))
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| FormatError {
                code: "NOVA8006",
                message: "2 × layers × kv_heads × head_dim overflowed".to_string(),
            })?;
        let kv_elems_per_page = kv_elems_per_token
            .checked_mul(KV_PAGE_TOKENS as usize)
            .ok_or_else(|| FormatError {
                code: "NOVA8006",
                message: "kv_elems_per_token × KV_PAGE_TOKENS overflowed".to_string(),
            })?;
        let kv_page_bytes = (kv_elems_per_page as u64)
            .checked_mul(KV_ELEMENT_BYTES)
            .ok_or_else(|| FormatError {
                code: "NOVA8006",
                message: "kv_elems_per_page × KV_ELEMENT_BYTES overflowed".to_string(),
            })?;
        let hmm = hidden as u64;
        let kvw = kv_width as u64;
        let ffn = ffn_width as u64;
        let voc = vocab as u64;

        let architecture_id = inventory.architecture_id;
        // The uniform-dtype refusal exists to keep one resident dtype
        // (ADR-0032). The F32 rollback decodes every payload, so a mixed
        // container is unambiguous again and the check does not apply.
        #[cfg(not(feature = "weight-storage-f32"))]
        validate_uniform_big_weight_dtypes(&inventory, layers)?;

        // --- Owner-configured admission (P1-02-W3) ---
        // The resident set is sized from the tensor directory before any
        // resident buffer is created: every directory tensor is materialised
        // once (except DART matrices, whose bases are charged separately), and
        // the tied LM head keeps a second transposed copy of `embed.weight`.
        // Checked arithmetic: an overflow refuses the load.
        let mut resident_bytes: u64 = 0;
        for tensor in &inventory.tensors {
            #[cfg(feature = "dart-backend")]
            let skipped = skip_dart_matrices && is_dart_matrix(&tensor.name);
            #[cfg(not(feature = "dart-backend"))]
            let skipped = {
                let _ = skip_dart_matrices;
                false
            };
            if skipped {
                continue;
            }
            let payload_width = u64::from(tensor.dtype.byte_width()).max(1);
            let resident_width = if cfg!(feature = "weight-storage-f32") {
                4
            } else {
                payload_width
            };
            let elements = tensor.size / payload_width;
            let bytes = elements.checked_mul(resident_width).ok_or_else(|| FormatError {
                code: "NOVA8006",
                message: "resident weight accounting overflowed".to_string(),
            })?;
            resident_bytes = resident_bytes.checked_add(bytes).ok_or_else(|| FormatError {
                code: "NOVA8006",
                message: "resident weight accounting overflowed".to_string(),
            })?;
        }
        if let Some(embed) = inventory.tensors.iter().find(|tensor| tensor.name == "embed.weight") {
            let payload_width = u64::from(embed.dtype.byte_width()).max(1);
            let resident_width = if cfg!(feature = "weight-storage-f32") {
                4
            } else {
                payload_width
            };
            let bytes = (embed.size / payload_width)
                .checked_mul(resident_width)
                .ok_or_else(|| FormatError {
                    code: "NOVA8006",
                    message: "resident weight accounting overflowed".to_string(),
                })?;
            resident_bytes = resident_bytes.checked_add(bytes).ok_or_else(|| FormatError {
                code: "NOVA8006",
                message: "resident weight accounting overflowed".to_string(),
            })?;
        }
        let weight_reservation = match &memory_budget {
            Some(budget) => Some(
                budget
                    .try_reserve(MemoryCategory::StandardResidentWeights, resident_bytes)
                    .map_err(|error| FormatError {
                        code: error.code(),
                        message: error.to_string(),
                    })?,
            ),
            None => None,
        };

        // --- Load-time memory budget (B-1/B-2 integration) ---
        // Every directory tensor is reserved against process → session → model
        // *before* its payload is read or decoded. An over-budget container is
        // refused with NOVA4001 instead of attempting an unbounded allocation.
        // 16 GiB is a host ceiling guard, NOT a claim about available RAM.
        // The ledger lives until this function returns; it is a load-time
        // pre-flight, not a permanent retention of the reservations.
        // (The derived `embed_t` and the validation image in pass A are
        // outside this accounting — documented, not hidden.)
        const LOAD_BUDGET_BYTES: u64 = 16 * 1024 * 1024 * 1024;
        let load_envelope = ResourceEnvelope::new()
            .with_limit(BudgetLevel::Process, LOAD_BUDGET_BYTES)
            .with_limit(BudgetLevel::Session, LOAD_BUDGET_BYTES)
            .with_limit(BudgetLevel::Model, LOAD_BUDGET_BYTES);
        let mut residency = ResidencyLedger::new(&load_envelope, ResidencyPolicy::default());
        let residency_path = BudgetPath::new()
            .push(BudgetLevel::Process)
            .push(BudgetLevel::Session)
            .push(BudgetLevel::Model);
        let mut read_payload =
            move |tensor: &nova_models::nvm::TensorInfo| -> Result<Vec<u8>, FormatError> {
                residency
                    .register(&residency_path, ResidencyTier::Hot, tensor.size)
                    .map_err(|d| FormatError {
                        code: "NOVA4001",
                        message: d.message,
                    })?;
                read_payload(tensor)
            };

        let mut tensor = |name: &str, shape: &[u64]| {
            // DART mode: never materialise the big F16 matrices — their INT8
            // bases are installed later from the .dart file. This keeps peak
            // RSS below the F16 path instead of freeing pages after the fact.
            #[cfg(feature = "dart-backend")]
            if skip_dart_matrices && is_dart_matrix(name) {
                return Ok(WeightStorage::F16(Vec::new()));
            }
            let _ = skip_dart_matrices; // no-op in a default build
            extract_resident(&inventory, &mut read_payload, name, shape, &memory_budget)
        };
        // Q/K/V biases: required for architecture id 3 (Qwen2.5), forbidden absent-but-allowed
        // for id 2 (the §4-small fixture carries none). When the container carries them, they
        // are loaded exactly as the weights are.
        let bias_required = architecture_id == 3;
        let has_bias = |name: &str| inventory.tensors.iter().any(|t| t.name == name);
        let mut optional_bias = |suffix: &str, shape: Vec<u64>| -> Result<Option<Vec<Vec<f32>>>, FormatError> {
            let probe = |layer: usize| format!("layers.{layer}.attn.{suffix}.bias");
            let present = (0..layers).filter(|&l| has_bias(&probe(l))).count();
            if present == 0 {
                if bias_required {
                    return Err(FormatError {
                        code: "NOVA8009",
                        message: format!("architecture id 3 requires the optional-but-contractual bias tensors layers.*.attn.{suffix}.bias; none are present"),
                    });
                }
                return Ok(None);
            }
            if present != layers {
                return Err(FormatError {
                    code: "NOVA8007",
                    message: format!("the container carries {present} of {layers} layers.*.attn.{suffix}.bias tensors; biases are all-or-nothing"),
                });
            }
            let mut out = Vec::with_capacity(layers);
            for layer in 0..layers {
                out.push(tensor(&probe(layer), &shape)?.into_small_f32());
            }
            Ok(Some(out))
        };
        let q_bias = optional_bias("q", vec![hmm])?;
        let k_bias = optional_bias("k", vec![kvw])?;
        let v_bias = optional_bias("v", vec![kvw])?;

        // R-1 (pre-transpose at load): every weight matrix the GEMMs need as
        // operand `b` ([k, n] row-major) is built here, once, from the
        // row-major tensor. F16 payloads use `transpose_u16` and keep their
        // binary16 representation; F32 payloads use the historical
        // `transpose_f32` path. The activation transposes (`kh_t`) are
        // unaffected. `embed` is kept BOTH ways on purpose: row-major
        // [vocab, hidden] serves the token lookup, `embed_t` serves the tied
        // LM-head GEMM.
        let embedding = tensor("embed.weight", &[voc, hmm])?;
        let embed_t = transpose_weight_storage(
            &embedding,
            voc as usize,
            hmm as usize,
        );
        let mut model = RealModel {
            fingerprint,
            architecture_id,
            q_bias,
            k_bias,
            v_bias,
            embed: embedding,
            embed_t,
            final_norm: tensor("final_norm.weight", &[hmm])?.into_small_f32(),
            norm_attn: (0..layers).map(|_| Vec::new()).collect(),
            norm_ffn: (0..layers).map(|_| Vec::new()).collect(),
            q: (0..layers).map(|_| WeightStorage::F32(Vec::new())).collect(),
            k: (0..layers).map(|_| WeightStorage::F32(Vec::new())).collect(),
            v: (0..layers).map(|_| WeightStorage::F32(Vec::new())).collect(),
            o: (0..layers).map(|_| WeightStorage::F32(Vec::new())).collect(),
            gate: (0..layers).map(|_| WeightStorage::F32(Vec::new())).collect(),
            up: (0..layers).map(|_| WeightStorage::F32(Vec::new())).collect(),
            down: (0..layers).map(|_| WeightStorage::F32(Vec::new())).collect(),
            hidden,
            layers,
            heads,
            kv_heads,
            head_dim,
            ffn_width,
            vocab,
            kv_width,
            tying_flags: arch.tying_flags,
            position_type: arch.position_type,
            norm_type: arch.norm_type,
            quant_scheme_id: arch.quant_scheme_id,
            kv_elems_per_token,
            kv_elems_per_page,
            kv_page_bytes,
            prefix_cache: std::cell::RefCell::new(crate::real_generate::PrefixCache::default()),
            weight_reservation,
        };
        for layer in 0..layers {
            model.norm_attn[layer] = tensor(&format!("layers.{layer}.norm.attn.weight"), &[hmm])?.into_small_f32();
            model.norm_ffn[layer] = tensor(&format!("layers.{layer}.norm.ffn.weight"), &[hmm])?.into_small_f32();
            model.q[layer] = transpose_weight_storage(
                &tensor(&format!("layers.{layer}.attn.q.weight"), &[hmm, hmm])?,
                hmm as usize,
                hmm as usize,
            );
            model.k[layer] = transpose_weight_storage(
                &tensor(&format!("layers.{layer}.attn.k.weight"), &[kvw, hmm])?,
                kvw as usize,
                hmm as usize,
            );
            model.v[layer] = transpose_weight_storage(
                &tensor(&format!("layers.{layer}.attn.v.weight"), &[kvw, hmm])?,
                kvw as usize,
                hmm as usize,
            );
            model.o[layer] = transpose_weight_storage(
                &tensor(&format!("layers.{layer}.attn.o.weight"), &[hmm, hmm])?,
                hmm as usize,
                hmm as usize,
            );
            model.gate[layer] = transpose_weight_storage(
                &tensor(&format!("layers.{layer}.ffn.gate.weight"), &[ffn, hmm])?,
                ffn as usize,
                hmm as usize,
            );
            model.up[layer] = transpose_weight_storage(
                &tensor(&format!("layers.{layer}.ffn.up.weight"), &[ffn, hmm])?,
                ffn as usize,
                hmm as usize,
            );
            model.down[layer] = transpose_weight_storage(
                &tensor(&format!("layers.{layer}.ffn.down.weight"), &[hmm, ffn])?,
                hmm as usize,
                ffn as usize,
            );
        }
        Ok(model)
    }

    /// Stream a tensor payload into storage, reserving bytes against
    /// `residency` before any byte is read and releasing them on failure.
    ///
    /// The payload is read in fixed-size chunks (64 KiB) directly into
    /// `storage`, without retaining the full tensor in a temporary `Vec`.
    /// CRC-32C is computed incrementally and verified against `declared_crc`
    /// once every expected byte has been consumed. On success the reservation
    /// is kept (committed); on any failure the [`BudgetReservationGuard`]
    /// releases it.
    ///
    /// Returns the number of bytes stored.
    #[allow(dead_code)]
    pub fn stream_tensor_payload(
        reader: &mut (impl Read + Seek),
        offset: u64,
        size: u64,
        declared_crc: u32,
        storage: &mut Vec<u8>,
        residency: &mut ResidencyLedger,
        path: &BudgetPath,
        tensor_id: u64,
    ) -> Result<usize, FormatError> {
        storage.clear();
        storage.reserve_exact(size.min(usize::MAX as u64) as usize);

        let guard = BudgetReservationGuard::new(residency, path.clone(), tensor_id);

        let mut stream_reader = StreamingTensorReader::new(reader, offset, size, declared_crc)
            .map_err(|e| FormatError {
                code: "NOVA8003",
                message: format!("stream reader open failed: {e}"),
            })?;

        let mut total = 0usize;
        while let Some(chunk) = stream_reader.next_chunk().map_err(|e| {
            FormatError {
                code: "NOVA8003",
                message: format!("payload read failed: {e}"),
            }
        })? {
            storage.extend_from_slice(chunk);
            total += chunk.len();
        }
        stream_reader.verify().map_err(|e| FormatError {
            code: "NOVA8004",
            message: format!("payload CRC verify failed: {e}"),
        })?;

        guard.commit();
        Ok(total)
    }

    /// The weights fingerprint computed at load time (see
    /// [`crate::weights_fingerprint`]) — FNV-1a-64 over the payload bytes of
    /// every tensor in the directory order. Folded into the KV prefix key;
    /// used by the test suites.
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// The per-architecture RoPE base θ.
    ///
    /// Architecture id `2` keeps the documented provisional `10000.0`;
    /// architecture id `3` (Qwen2.5) uses `1e6`, taken from the source
    /// `config.json` (`rope_parameters.rope_theta`). Both are recorded in code,
    /// not in any spec — neither value is taken from a ratified specification.
    pub fn rope_theta(&self) -> f32 {
        match self.architecture_id {
            3 => QWEN_ROPE_THETA,
            _ => REAL_ROPE_THETA,
        }
    }

    /// The vocabulary size recorded at load (`ARCH_DESC.vocab_size`).
    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    /// The architecture id recorded at load (`2` or `3`).
    pub fn architecture_id(&self) -> u32 {
        self.architecture_id
    }

    /// The resident storage dtype of the big weight families.
    ///
    /// The value is derived from the source payload dtype: F16 containers keep
    /// their big families F16-resident, while F32 containers (including the
    /// architecture-id-2 fixture) keep them F32-resident. Loading enforces one
    /// source dtype across `embed` and all seven big projection families, so
    /// this aggregate can never conceal a mixed-dtype model.
    pub fn weight_storage_dtype(&self) -> nova_tensor::DataType {
        match self.q.first() {
            Some(WeightStorage::F16(_)) => nova_tensor::DataType::F16,
            _ => nova_tensor::DataType::F32,
        }
    }

    /// The resident payload bytes held by F16-resident weights.
    ///
    /// This is the actual allocation capacity, not the logical element count.
    /// It excludes activations, KV pages, prefix-cache pages and the
    /// `DecodeScratch` workspace.
    pub fn resident_f16_weight_bytes(&self) -> usize {
        let mut total = self.embed.allocated_f16_bytes() + self.embed_t.allocated_f16_bytes();
        for family in [
            &self.q,
            &self.k,
            &self.v,
            &self.o,
            &self.gate,
            &self.up,
            &self.down,
        ] {
            for weight in family {
                total += weight.allocated_f16_bytes();
            }
        }
        total
    }

    /// The resident payload bytes held by F32-resident weights.
    ///
    /// Small tensors are always F32-resident. F32 source payloads also keep
    /// their big families in this bucket.
    pub fn resident_f32_weight_bytes(&self) -> usize {
        let mut total = self.embed.allocated_f32_bytes() + self.embed_t.allocated_f32_bytes();
        total += self.resident_small_weight_bytes();
        for family in [
            &self.q,
            &self.k,
            &self.v,
            &self.o,
            &self.gate,
            &self.up,
            &self.down,
        ] {
            for weight in family {
                total += weight.allocated_f32_bytes();
            }
        }
        total
    }

    /// The resident payload bytes of all model weights.
    ///
    /// The value is computed from the actual allocations held by the model.
    /// It excludes activations, KV pages, prefix-cache pages and the
    /// `DecodeScratch` workspace.
    pub fn resident_weight_bytes(&self) -> usize {
        self.resident_f16_weight_bytes() + self.resident_f32_weight_bytes()
    }

    /// The allocated bytes of the always-F32 small tensors.
    fn resident_small_weight_bytes(&self) -> usize {
        let mut total = self.final_norm.capacity() * std::mem::size_of::<f32>();
        for norms in [&self.norm_attn, &self.norm_ffn] {
            for norm in norms {
                total += norm.capacity() * std::mem::size_of::<f32>();
            }
        }
        for biases in [&self.q_bias, &self.k_bias, &self.v_bias] {
            if let Some(biases) = biases {
                for bias in biases {
                    total += bias.capacity() * std::mem::size_of::<f32>();
                }
            }
        }
        total
    }

    /// Run the §4 forward pass. `ids` must be non-empty and every id must be
    /// below the container's vocabulary; the logits are `[T, vocab]` f32, row-major.
    pub fn forward(&self, ids: &[u32]) -> Result<Vec<f32>, Diagnostic> {
        if ids.is_empty() {
            return Err(Diagnostic::new(
                "NOVA2104",
                "a forward pass requires at least one token id",
            ));
        }
        for (position, &id) in ids.iter().enumerate() {
            if id as usize >= self.vocab {
                return Err(Diagnostic::new(
                    "NOVA2104",
                    format!("token id {id} at position {position} is outside the vocabulary ({})", self.vocab),
                ));
            }
        }
        crate::context::validate_context_request(
            crate::context::context_limit_for_architecture(self.architecture_id),
            ids.len() as u64,
            0,
        )?;
        let t = ids.len();
        let group = self.heads / self.kv_heads; // heads 0..group-1 → kv 0; next group → kv 1; …

        // h = embed[ids]
        let mut h = vec![0.0f32; t * self.hidden];
        for (row, &id) in ids.iter().enumerate() {
            self.embed.decode_embedding_row_into(
                id as usize,
                self.hidden,
                &mut h[row * self.hidden..(row + 1) * self.hidden],
            )?;
        }

        for layer in 0..self.layers {
            // ---- pre-norm → attention ----
            let (hn, _) = dispatch_rms_norm(&h, t, self.hidden, &self.norm_attn[layer], REAL_RMSNORM_EPS, Policy::Auto)?;
            let q = gemm_weight(t, self.hidden, self.hidden, &hn, &self.q[layer])?;
            let k = gemm_weight(t, self.hidden, self.kv_width, &hn, &self.k[layer])?;
            let v = gemm_weight(t, self.hidden, self.kv_width, &hn, &self.v[layer])?;
            let q = match &self.q_bias {
                Some(biases) => {
                    let expanded = broadcast_rows(&biases[layer], t);
                    dispatch_arith(&q, Some(&expanded), ArithOp::Add, Policy::Auto)?.0
                }
                None => q,
            };
            let k = match &self.k_bias {
                Some(biases) => {
                    let expanded = broadcast_rows(&biases[layer], t);
                    dispatch_arith(&k, Some(&expanded), ArithOp::Add, Policy::Auto)?.0
                }
                None => k,
            };
            let v = match &self.v_bias {
                Some(biases) => {
                    let expanded = broadcast_rows(&biases[layer], t);
                    dispatch_arith(&v, Some(&expanded), ArithOp::Add, Policy::Auto)?.0
                }
                None => v,
            };

            // RoPE on q and k (never v), per head, with the per-position angles.
            let mut q_rope = vec![0.0f32; t * self.hidden];
            let mut k_rope = vec![0.0f32; t * self.kv_width];
            for row in 0..t {
                let angles = rope_angles(row, self.head_dim, self.rope_theta());
                let rotate_half = self.architecture_id == 3;
                for head in 0..self.heads {
                    let start = row * self.hidden + head * self.head_dim;
                    let (rotated, _) = if rotate_half {
                        rope_rotate_half_apply(&q[start..start + self.head_dim], &angles)?
                    } else {
                        dispatch_rope_apply(&q[start..start + self.head_dim], &angles, Policy::Auto)?
                    };
                    q_rope[start..start + self.head_dim].copy_from_slice(&rotated);
                }
                for kv_head in 0..self.kv_heads {
                    let start = row * self.kv_width + kv_head * self.head_dim;
                    let (rotated, _) = if rotate_half {
                        rope_rotate_half_apply(&k[start..start + self.head_dim], &angles)?
                    } else {
                        dispatch_rope_apply(&k[start..start + self.head_dim], &angles, Policy::Auto)?
                    };
                    k_rope[start..start + self.head_dim].copy_from_slice(&rotated);
                }
            }

            // Grouped-query attention, causal — one head at a time, explicit GQA mapping.
            let mut attn_out = vec![0.0f32; t * self.hidden];
            for head in 0..self.heads {
                let kv_head = head / group;
                let (qh, kh, vh) = gather_head_slices(&q_rope, &k_rope, &v, t, head, kv_head, self.hidden, self.head_dim, self.kv_width);
                let kh_t = transpose_f32(&kh, t, self.head_dim);
                let s_raw = gemm_f32(t, self.head_dim, t, &qh, &kh_t)?;
                let scale = 1.0f32 / (self.head_dim as f32).sqrt();
                let quarter = vec![scale; s_raw.len()]; // sqrt(16) == 4 exactly — bitwise identical for head_dim 16
                let (s, _) = dispatch_arith(&s_raw, Some(&quarter), ArithOp::Mul, Policy::Auto)?;
                // CAUSAL: row i covers j <= i; everything above the diagonal stays zero.
                let mut p = vec![0.0f32; t * t];
                for row in 0..t {
                    let (out, _) = dispatch_act(&s[row * t..row * t + row + 1], ActOp::Softmax, Policy::Auto)?;
                    p[row * t..row * t + row + 1].copy_from_slice(&out);
                }
                let a = gemm_f32(t, t, self.head_dim, &p, &vh)?;
                for row in 0..t {
                    let start = row * self.hidden + head * self.head_dim;
                    attn_out[start..start + self.head_dim]
                        .copy_from_slice(&a[row * self.head_dim..(row + 1) * self.head_dim]);
                }
            }

            let o = gemm_weight(t, self.hidden, self.hidden, &attn_out, &self.o[layer])?;
            let (h1, _) = dispatch_arith(&h, Some(&o), ArithOp::Add, Policy::Auto)?;
            h = h1;

            // ---- pre-norm → SwiGLU feed-forward ----
            let (hn2, _) = dispatch_rms_norm(&h, t, self.hidden, &self.norm_ffn[layer], REAL_RMSNORM_EPS, Policy::Auto)?;
            let gate = gemm_weight(t, self.hidden, self.ffn_width, &hn2, &self.gate[layer])?;
            let up = gemm_weight(t, self.hidden, self.ffn_width, &hn2, &self.up[layer])?;
            // Architecture id 3 (Qwen2.5): z = silu(gate) · up — this matches the
            // HF computation (`up_proj` is multiplied by the act of `gate_proj`);
            // multiplication is commutative in IEEE-754, so swapping the
            // operands of `act.swiglu` (which computes a · silu(b)) is
            // bitwise-identical to silu(gate) · up. Id 2 keeps the §4
            // contract literally (z = gate · silu(up)).
            let (z, _) = if self.architecture_id == 3 {
                dispatch_swiglu(&up, &gate, Policy::Auto)?
            } else {
                dispatch_swiglu(&gate, &up, Policy::Auto)?
            };
            let down = gemm_weight(t, self.ffn_width, self.hidden, &z, &self.down[layer])?;
            let (h2, _) = dispatch_arith(&h, Some(&down), ArithOp::Add, Policy::Auto)?;
            h = h2;
        }

        // ---- final norm, then the tied output projection ----
        let (h_f, _) = dispatch_rms_norm(&h, t, self.hidden, &self.final_norm, REAL_RMSNORM_EPS, Policy::Auto)?;
        gemm_weight(t, self.hidden, self.vocab, &h_f, &self.embed_t)
    }

    /// **Test-only scalar reference.** A plain-Rust transcription of the
    /// same semantics in the same operation order. Used by the suite to
    /// check the dispatched path bitwise; never used in production.
    pub fn forward_scalar_reference(&self, ids: &[u32]) -> Result<Vec<f32>, Diagnostic> {
        if ids.is_empty() || ids.iter().any(|&id| id as usize >= self.vocab) {
            return Err(Diagnostic::new(
                "NOVA2104",
                "the scalar reference accepts only non-empty, in-range id sequences",
            ));
        }
        crate::context::validate_context_request(
            crate::context::context_limit_for_architecture(self.architecture_id),
            ids.len() as u64,
            0,
        )?;
        let t = ids.len();
        let group = self.heads / self.kv_heads;

        let mut h = vec![0.0f32; t * self.hidden];
        for (row, &id) in ids.iter().enumerate() {
            self.embed.decode_embedding_row_into(
                id as usize,
                self.hidden,
                &mut h[row * self.hidden..(row + 1) * self.hidden],
            )?;
        }

        for layer in 0..self.layers {
            let hn = scalar_rms_norm(&h, &self.norm_attn[layer], t, self.hidden);
            let q = naive_gemm_weight(&hn, &self.q[layer], t, self.hidden, self.hidden);
            let k = naive_gemm_weight(&hn, &self.k[layer], t, self.hidden, self.kv_width);
            let v = naive_gemm_weight(&hn, &self.v[layer], t, self.hidden, self.kv_width);
            let q = match &self.q_bias {
                Some(biases) => add_bias_rows_scalar(&q, &biases[layer], t),
                None => q,
            };
            let k = match &self.k_bias {
                Some(biases) => add_bias_rows_scalar(&k, &biases[layer], t),
                None => k,
            };
            let v = match &self.v_bias {
                Some(biases) => add_bias_rows_scalar(&v, &biases[layer], t),
                None => v,
            };

            let mut q_rope = vec![0.0f32; t * self.hidden];
            let mut k_rope = vec![0.0f32; t * self.kv_width];
            let rotate_half = self.architecture_id == 3;
            for row in 0..t {
                let angles = rope_angles(row, self.head_dim, self.rope_theta());
                for head in 0..self.heads {
                    let start = row * self.hidden + head * self.head_dim;
                    let rotated = if rotate_half {
                        scalar_rope_rotate_half_apply(&q[start..start + self.head_dim], &angles)
                    } else {
                        scalar_rope_apply(&q[start..start + self.head_dim], &angles)
                    };
                    q_rope[start..start + self.head_dim].copy_from_slice(&rotated);
                }
                for kv_head in 0..self.kv_heads {
                    let start = row * self.kv_width + kv_head * self.head_dim;
                    let rotated = if rotate_half {
                        scalar_rope_rotate_half_apply(&k[start..start + self.head_dim], &angles)
                    } else {
                        scalar_rope_apply(&k[start..start + self.head_dim], &angles)
                    };
                    k_rope[start..start + self.head_dim].copy_from_slice(&rotated);
                }
            }

            let mut attn_out = vec![0.0f32; t * self.hidden];
            for head in 0..self.heads {
                let kv_head = head / group;
                let (qh, kh, vh) = gather_head_slices(&q_rope, &k_rope, &v, t, head, kv_head, self.hidden, self.head_dim, self.kv_width);
                let kh_t = transpose_f32(&kh, t, self.head_dim);
                let s_raw = naive_gemm(&qh, &kh_t, t, self.head_dim, t, false);
                let scale = 1.0f32 / (self.head_dim as f32).sqrt();
                let s: Vec<f32> = s_raw.iter().map(|value| value * scale).collect(); // sqrt(16) == 4 exactly — bitwise identical for head_dim 16
                let mut p = vec![0.0f32; t * t];
                for row in 0..t {
                    let outcome = scalar_softmax(&s[row * t..row * t + row + 1]);
                    p[row * t..row * t + row + 1].copy_from_slice(&outcome);
                }
                let a = naive_gemm(&p, &vh, t, t, self.head_dim, false);
                for row in 0..t {
                    let start = row * self.hidden + head * self.head_dim;
                    attn_out[start..start + self.head_dim]
                        .copy_from_slice(&a[row * self.head_dim..(row + 1) * self.head_dim]);
                }
            }

            let o = naive_gemm_weight(&attn_out, &self.o[layer], t, self.hidden, self.hidden);
            h = h.iter().zip(o.iter()).map(|(x, y)| x + y).collect();

            let hn2 = scalar_rms_norm(&h, &self.norm_ffn[layer], t, self.hidden);
            let gate = naive_gemm_weight(&hn2, &self.gate[layer], t, self.hidden, self.ffn_width);
            let up = naive_gemm_weight(&hn2, &self.up[layer], t, self.hidden, self.ffn_width);
            let z: Vec<f32> = if self.architecture_id == 3 {
                // z = silu(gate) · up (HF Qwen2).
                gate
                    .iter()
                    .zip(up.iter())
                    .map(|(&g, &u)| g * scalar_sigmoid_one(g) * u)
                    .collect()
            } else {
                // z = gate · silu(up) (the §4 contract).
                gate
                    .iter()
                    .zip(up.iter())
                    .map(|(&g, &x)| g * (x * scalar_sigmoid_one(x)))
                    .collect()
            };
            let down = naive_gemm_weight(&z, &self.down[layer], t, self.ffn_width, self.hidden);
            h = h.iter().zip(down.iter()).map(|(x, y)| x + y).collect();
        }

        let h_f = scalar_rms_norm(&h, &self.final_norm, t, self.hidden);
        Ok(naive_gemm_weight(&h_f, &self.embed_t, t, self.hidden, self.vocab))
    }
}

/// Refuse a container whose big weight families do not share one source dtype.
///
/// ADR-0032 selects the resident representation from the payload dtype. The
/// engine exposes one aggregate [`RealModel::weight_storage_dtype`], so a
/// container that mixes F16 and F32 across `embed` or the big projection
/// families is ambiguous and is refused before any resident weight is
/// materialised. Small tensors may still use either source dtype: they are
/// always decoded into F32 residents by contract.
#[cfg_attr(feature = "weight-storage-f32", allow(dead_code))]
fn validate_uniform_big_weight_dtypes(
    inventory: &ModelInventory,
    layers: usize,
) -> Result<(), FormatError> {
    let mut names = Vec::with_capacity(1 + layers * 7);
    names.push("embed.weight".to_string());
    for layer in 0..layers {
        names.push(format!("layers.{layer}.attn.q.weight"));
        names.push(format!("layers.{layer}.attn.k.weight"));
        names.push(format!("layers.{layer}.attn.v.weight"));
        names.push(format!("layers.{layer}.attn.o.weight"));
        names.push(format!("layers.{layer}.ffn.gate.weight"));
        names.push(format!("layers.{layer}.ffn.up.weight"));
        names.push(format!("layers.{layer}.ffn.down.weight"));
    }

    let mut expected: Option<(TensorDType, &str)> = None;
    for name in names {
        let Some(tensor) = inventory.tensors.iter().find(|tensor| tensor.name == name) else {
            // Absence is a separate mandatory-tensor refusal (NOVA8009),
            // produced by the extractor with the tensor's exact name.
            continue;
        };
        let dtype = match tensor.dtype {
            TensorDType::F16 | TensorDType::F32 => tensor.dtype,
            _ => {
                return Err(FormatError {
                    code: "NOVA8007",
                    message: format!(
                        "big weight {name:?} declares dtype {}; this loader serves f32 and f16 payloads only",
                        tensor.dtype.name()
                    ),
                });
            }
        };
        match expected {
            None => expected = Some((dtype, tensor.name.as_str())),
            Some((expected_dtype, expected_name)) if expected_dtype != dtype => {
                return Err(FormatError {
                    code: "NOVA8007",
                    message: format!(
                        "big weight families mix source dtypes: {expected_name:?} is {} but {name:?} is {}; one resident weight dtype is required",
                        expected_dtype.name(),
                        dtype.name()
                    ),
                });
            }
            Some(_) => {}
        }
    }
    Ok(())
}

/// Extract one tensor's payload without changing its resident dtype.
///
/// F16 payloads become raw `u16` bit patterns; F32 payloads become `f32`
/// values. The dtype, shape, row-major layout and declared byte size are all
/// checked exactly as in the historical extractor.
#[cfg_attr(feature = "weight-storage-f32", allow(dead_code))]
fn extract_keep_f16(
    inventory: &ModelInventory,
    read_payload: &mut dyn FnMut(&nova_models::nvm::TensorInfo) -> Result<Vec<u8>, FormatError>,
    name: &str,
    expected_shape: &[u64],
    memory_budget: &Option<MemoryBudget>,
) -> Result<WeightStorage, FormatError> {
    let tensor = inventory
        .tensors
        .iter()
        .find(|tensor| tensor.name == name)
        .ok_or_else(|| {
            FormatError { code: "NOVA8009", message: format!("mandatory tensor {name:?} is absent from the directory").to_string() }
        })?;
    if tensor.dtype != TensorDType::F32 && tensor.dtype != TensorDType::F16 {
        return Err(FormatError { code: "NOVA8007", message: format!("tensor {name:?} declares dtype {}; this loader serves f32 and f16 payloads only", tensor.dtype.name()).to_string() });
    }
    if tensor.shape != expected_shape {
        return Err(FormatError { code: "NOVA8007", message: format!(
                "tensor {name:?} declares shape {:?}; this loader supports only the declared contract {expected_shape:?}",
                tensor.shape
            ).to_string() });
    }
    if tensor.layout != 0 {
        return Err(FormatError {
            code: "NOVA8007",
            message: format!("tensor {name:?} declares layout {}; this loader requires layout 0 (row-major contiguous)", tensor.layout),
        });
    }
    let element_count: usize = tensor
        .shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim as usize))
        .ok_or_else(|| FormatError { code: "NOVA8006", message: format!("tensor {name:?} shape volume overflowed").to_string() })?;
    let width = tensor.dtype.byte_width() as usize;
    let expected_bytes = element_count
        .checked_mul(width)
        .ok_or_else(|| FormatError { code: "NOVA8006", message: format!("tensor {name:?} byte-size arithmetic overflowed").to_string() })?;
    if tensor.size != expected_bytes as u64 {
        return Err(FormatError { code: "NOVA8007", message: format!("tensor {name:?} declares size {} but shape volume × element width gives {expected_bytes}", tensor.size).to_string() });
    }
    // P1-02-W3: the serialized payload buffer is charged before it is
    // allocated and released at the end of this function, after conversion.
    let _staging_reservation = match memory_budget {
        Some(budget) => Some(
            budget
                .try_reserve(MemoryCategory::TensorStaging, tensor.size)
                .map_err(|error| FormatError {
                    code: error.code(),
                    message: error.to_string(),
                })?,
        ),
        None => None,
    };
    // The reader already verified the payload CRC before any byte was used;
    // this only reinterprets the (verified) bytes.
    let payload = read_payload(tensor)?;
    if payload.len() as u64 != tensor.size {
        return Err(FormatError {
            code: "NOVA8003",
            message: format!("tensor {name:?} yielded {} payload bytes; the directory declares {}", payload.len(), tensor.size),
        });
    }
    match tensor.dtype {
        TensorDType::F32 => Ok(WeightStorage::F32(
            payload
                .chunks_exact(4)
                .map(|chunk| {
                    f32::from_le_bytes(chunk.try_into().expect("chunks_exact(4) yields 4 bytes"))
                })
                .collect(),
        )),
        TensorDType::F16 => Ok(WeightStorage::F16(
            payload
                .chunks_exact(2)
                .map(|chunk| {
                    u16::from_le_bytes(chunk.try_into().expect("chunks_exact(2) yields 2 bytes"))
                })
                .collect(),
        )),
        _ => unreachable!("the dtype gate above admits f32 and f16 only"),
    }
}

/// Historical extractor — the F-11 rollback path (`weight_storage_f32`).
///
/// Every payload is decoded into F32 at load: an F32 payload is reinterpreted,
/// an F16 payload is converted element-by-element through the same exact
/// `f16_to_f32_into` decode the F-2 primitive performs. The result is the
/// pre-F-4 resident representation — big families F32-resident, no F16 kernel
/// on the hot path. The checks (dtype, shape, row-major layout, declared byte
/// size, payload length) are identical to [`extract_keep_f16`]; only the
/// resident dtype decision differs.
///
/// This function is compiled in both configurations and selected by the
/// `weight-storage-f32` cargo feature, so the rollback never deletes the F16
/// path and never rewrites the historical one.
#[cfg_attr(not(feature = "weight-storage-f32"), allow(dead_code))]
fn extract_tensor_f32(
    inventory: &ModelInventory,
    read_payload: &mut dyn FnMut(&nova_models::nvm::TensorInfo) -> Result<Vec<u8>, FormatError>,
    name: &str,
    expected_shape: &[u64],
    memory_budget: &Option<MemoryBudget>,
) -> Result<WeightStorage, FormatError> {
    let tensor = inventory
        .tensors
        .iter()
        .find(|tensor| tensor.name == name)
        .ok_or_else(|| {
            FormatError { code: "NOVA8009", message: format!("mandatory tensor {name:?} is absent from the directory").to_string() }
        })?;
    if tensor.dtype != TensorDType::F32 && tensor.dtype != TensorDType::F16 {
        return Err(FormatError { code: "NOVA8007", message: format!("tensor {name:?} declares dtype {}; this loader serves f32 and f16 payloads only", tensor.dtype.name()).to_string() });
    }
    if tensor.shape != expected_shape {
        return Err(FormatError { code: "NOVA8007", message: format!(
                "tensor {name:?} declares shape {:?}; this loader supports only the declared contract {expected_shape:?}",
                tensor.shape
            ).to_string() });
    }
    if tensor.layout != 0 {
        return Err(FormatError {
            code: "NOVA8007",
            message: format!("tensor {name:?} declares layout {}; this loader requires layout 0 (row-major contiguous)", tensor.layout),
        });
    }
    let element_count: usize = tensor
        .shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim as usize))
        .ok_or_else(|| FormatError { code: "NOVA8006", message: format!("tensor {name:?} shape volume overflowed").to_string() })?;
    let width = tensor.dtype.byte_width() as usize;
    let expected_bytes = element_count
        .checked_mul(width)
        .ok_or_else(|| FormatError { code: "NOVA8006", message: format!("tensor {name:?} byte-size arithmetic overflowed").to_string() })?;
    if tensor.size != expected_bytes as u64 {
        return Err(FormatError { code: "NOVA8007", message: format!("tensor {name:?} declares size {} but shape volume × element width gives {expected_bytes}", tensor.size).to_string() });
    }
    let _staging_reservation = match memory_budget {
        Some(budget) => Some(
            budget
                .try_reserve(MemoryCategory::TensorStaging, tensor.size)
                .map_err(|error| FormatError {
                    code: error.code(),
                    message: error.to_string(),
                })?,
        ),
        None => None,
    };
    let payload = read_payload(tensor)?;
    if payload.len() as u64 != tensor.size {
        return Err(FormatError {
            code: "NOVA8003",
            message: format!("tensor {name:?} yielded {} payload bytes; the directory declares {}", payload.len(), tensor.size),
        });
    }
    match tensor.dtype {
        TensorDType::F32 => Ok(WeightStorage::F32(
            payload
                .chunks_exact(4)
                .map(|chunk| {
                    f32::from_le_bytes(chunk.try_into().expect("chunks_exact(4) yields 4 bytes"))
                })
                .collect(),
        )),
        TensorDType::F16 => {
            let raw: Vec<u16> = payload
                .chunks_exact(2)
                .map(|chunk| {
                    u16::from_le_bytes(chunk.try_into().expect("chunks_exact(2) yields 2 bytes"))
                })
                .collect();
            let mut decoded = vec![0.0f32; raw.len()];
            f16_to_f32_into(&raw, &mut decoded);
            Ok(WeightStorage::F32(decoded))
        }
        _ => unreachable!("the dtype gate above admits f32 and f16 only"),
    }
}

/// The extractor selected by the build configuration.
///
/// Default (`weight-storage-f32` absent): [`extract_keep_f16`] — F16 payloads
/// stay F16-resident. With the feature: [`extract_tensor_f32`] — the
/// historical F32-resident path.
#[cfg(not(feature = "weight-storage-f32"))]
fn extract_resident(
    inventory: &ModelInventory,
    read_payload: &mut dyn FnMut(&nova_models::nvm::TensorInfo) -> Result<Vec<u8>, FormatError>,
    name: &str,
    expected_shape: &[u64],
    memory_budget: &Option<MemoryBudget>,
) -> Result<WeightStorage, FormatError> {
    extract_keep_f16(inventory, read_payload, name, expected_shape, memory_budget)
}

/// The extractor selected by the build configuration (rollback build).
#[cfg(feature = "weight-storage-f32")]
fn extract_resident(
    inventory: &ModelInventory,
    read_payload: &mut dyn FnMut(&nova_models::nvm::TensorInfo) -> Result<Vec<u8>, FormatError>,
    name: &str,
    expected_shape: &[u64],
    memory_budget: &Option<MemoryBudget>,
) -> Result<WeightStorage, FormatError> {
    extract_tensor_f32(inventory, read_payload, name, expected_shape, memory_budget)
}

/// Broadcast one bias row over `rows` rows — pure data movement, the arithmetic
/// happens inside `dispatch_arith`, not here.
fn broadcast_rows(bias: &[f32], rows: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * bias.len());
    for _ in 0..rows {
        out.extend_from_slice(bias);
    }
    out
}

/// Test-reference counterpart of [`broadcast_rows`] + `Add`, kept bitwise in step.
fn add_bias_rows_scalar(values: &[f32], bias: &[f32], rows: usize) -> Vec<f32> {
    let mut out = values.to_vec();
    for row in 0..rows {
        let start = row * bias.len();
        for (i, &b) in bias.iter().enumerate() {
            out[start + i] += b;
        }
    }
    out
}

/// The LLaMA/Qwen2 rotate-half RoPE for architecture id `3`:
/// `out = x·cos ⊕ rotate_half(x)·sin` with `rotate_half(x) = cat(−x[n/2:], x[:n/2])`,
/// composed from nova-tensor ops (`dispatch_arith`). The trigonometric values
/// come from the same correctly-rounded scalar elementary path `rope.apply`
/// reports, and the tier honestly reports `Scalar`.
pub(crate) fn rope_rotate_half_apply(x: &[f32], angles: &[f32]) -> Result<(Vec<f32>, nova_tensor::Tier), Diagnostic> {
    let half = x.len() / 2;
    let cos: Vec<f32> = angles.iter().map(|a| a.cos()).collect();
    let sin: Vec<f32> = angles.iter().map(|a| a.sin()).collect();
    let (first_cos, _) = dispatch_arith(&x[..half], Some(&cos), ArithOp::Mul, Policy::Auto)?;
    let (second_cos, _) = dispatch_arith(&x[half..], Some(&cos), ArithOp::Mul, Policy::Auto)?;
    let (first_sin, _) = dispatch_arith(&x[..half], Some(&sin), ArithOp::Mul, Policy::Auto)?;
    let (second_sin, _) = dispatch_arith(&x[half..], Some(&sin), ArithOp::Mul, Policy::Auto)?;
    let (first, _) = dispatch_arith(&first_cos, Some(&second_sin), ArithOp::Sub, Policy::Auto)?;
    let (second, _) = dispatch_arith(&second_cos, Some(&first_sin), ArithOp::Add, Policy::Auto)?;
    let mut out = first;
    out.extend(second);
    Ok((out, nova_tensor::Tier::Scalar))
}

/// Buffer-reusing equivalent of [`rope_rotate_half_apply`] for the decode path.
///
/// The operation order per element is exactly the same sequence the dispatched
/// path evaluates (`x·cos` rounded, `x·sin` rounded, then `Sub` / `Add`
/// rounded — elementwise IEEE-754, one multiply and one add/subtract each),
/// so the results are bitwise identical to `rope_rotate_half_apply`.
/// No arithmetic goes through a different kernel or a different rounding.
///
/// `cos` and `sin` carry `head_dim / 2` values (already evaluated from the
/// angles); `out` is resized to `x.len()` and fully overwritten.
pub(crate) fn rope_rotate_half_into(
    x: &[f32],
    cos: &[f32],
    sin: &[f32],
    out: &mut Vec<f32>,
) {
    let half = x.len() / 2;
    debug_assert_eq!(cos.len(), half);
    debug_assert_eq!(sin.len(), half);
    out.clear();
    out.resize(x.len(), 0.0);
    for i in 0..half {
        out[i] = x[i] * cos[i] - x[half + i] * sin[i];
        out[half + i] = x[half + i] * cos[i] + x[i] * sin[i];
    }
}

/// The per-pair RoPE angles for one position — derivation lives in code, not
/// in any spec (provisional). `position` is 0-based (the first token is position 0).
pub(crate) fn rope_angles(position: usize, head_dim: usize, theta: f32) -> Vec<f32> {
    let pairs = head_dim / 2;
    (0..pairs)
        .map(|index| {
            let exponent = -2.0 * index as f32 / head_dim as f32;
            position as f32 * theta.powf(exponent)
        })
        .collect()
}

/// Gather one head's slices out of the `[T, width]` row-major buffers.
/// Pure data movement — no arithmetic.
#[allow(clippy::too_many_arguments)]
fn gather_head_slices(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    t: usize,
    head: usize,
    kv_head: usize,
    hidden: usize,
    head_dim: usize,
    kv_width: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut qh = vec![0.0f32; t * head_dim];
    let mut kh = vec![0.0f32; t * head_dim];
    let mut vh = vec![0.0f32; t * head_dim];
    for row in 0..t {
        let q_start = row * hidden + head * head_dim;
        qh[row * head_dim..(row + 1) * head_dim]
            .copy_from_slice(&q[q_start..q_start + head_dim]);
        let k_start = row * kv_width + kv_head * head_dim;
        kh[row * head_dim..(row + 1) * head_dim]
            .copy_from_slice(&k[k_start..k_start + head_dim]);
        vh[row * head_dim..(row + 1) * head_dim]
            .copy_from_slice(&v[k_start..k_start + head_dim]);
    }
    (qh, kh, vh)
}

/// Transpose a row-major matrix. Pure data movement — no arithmetic.
/// 32×32 cache-blocked transpose — same values, different memory access order.
/// Pure data movement; the accumulation order of the GEMMs is unaffected
/// (operand layout is not part of the reduction order).
fn transpose_f32(input: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    transpose_blocked(input, rows, cols)
}

/// F-5 — transpose raw binary16 values with the same 32×32 blocked semantics
/// as the historical F32 transpose. The values are bit patterns: no numeric
/// conversion occurs here.
fn transpose_u16(input: &[u16], rows: usize, cols: usize) -> Vec<u16> {
    transpose_blocked(input, rows, cols)
}

/// Transpose one explicitly typed resident tensor, preserving its dtype.
fn transpose_weight_storage(input: &WeightStorage, rows: usize, cols: usize) -> WeightStorage {
    match input {
        // DART placeholders are intentionally empty; there is nothing to
        // transpose until the INT8 base is installed by load_dart.
        WeightStorage::F16(values) if values.is_empty() => WeightStorage::F16(Vec::new()),
        WeightStorage::F16(values) => WeightStorage::F16(transpose_u16(values, rows, cols)),
        WeightStorage::F32(values) => WeightStorage::F32(transpose_f32(values, rows, cols)),
        // DART kernels consume the R-1 [k, n] row-major layout directly; a
        // pre-transpose would need a full F32 copy and defeat the RAM saving.
        #[cfg(feature = "dart-backend")]
        WeightStorage::Dart(cell) => WeightStorage::Dart(Rc::clone(cell)),
    }
}

/// Generic 32×32 blocked row-major transpose.
///
/// This contains movement only. The element type is irrelevant to the index
/// arithmetic, so the F16 and F32 paths have identical layout semantics.
fn transpose_blocked<T: Copy + Default>(input: &[T], rows: usize, cols: usize) -> Vec<T> {
    const BLOCK: usize = 32;
    let mut out = vec![T::default(); input.len()];
    let row_range = (0..rows).step_by(BLOCK);
    for r0 in row_range {
        let r1 = (r0 + BLOCK).min(rows);
        for c0 in (0..cols).step_by(BLOCK) {
            let c1 = (c0 + BLOCK).min(cols);
            for row in r0..r1 {
                let src = row * cols;
                for col in c0..c1 {
                    out[col * rows + row] = input[src + col];
                }
            }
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
            format!("the §4-small GEMM refused its operands: {error}"),
        )
    })?;
    Ok(c)
}

/// GEMM over an explicitly typed resident weight.
///
/// F16 weights use the F-3 scalar reference kernel: F32 activations and
/// output, one F32 accumulator per output, `k` ascending, multiply and add
/// separate, and no FMA. F32 weights retain the historical blocked path.
/// See the module-level *Reduction-order boundary* for the scalar-only
/// `K > 256` difference between those paths.
/// Accumulates one K tile of an explicitly typed resident F16 weight into
/// `out` (the persistent accumulator). `out` is never cleared here.
///
/// `b` is the `[k_tile, n]` row-major slice of the weight. The caller must
/// supply tiles in ascending K order so that each output's addition sequence
/// is identical to the full-tensor call (bitwise equivalence).
pub(crate) fn gemm_weight_tile_into(
    k_tile: usize,
    n: usize,
    a: &[f32],
    b: &[u16],
    out: &mut [f32],
) -> Result<(), Diagnostic> {
    dispatch_f16_gemv_accumulate_f32(a, b, out, k_tile, n, Policy::Auto)
        .map(|_| ())
        .map_err(|error| {
            Diagnostic::new(
                "NOVA2104",
                format!("the F16 weight GEMV (accumulate) refused its operands: {error}"),
            )
        })
}

/// See [`gemm_weight_tile_into`]; this is the full-tensor entry it mirrors.
pub(crate) fn gemm_weight(
    m: usize,
    k: usize,
    n: usize,
    a: &[f32],
    b: &WeightStorage,
) -> Result<Vec<f32>, Diagnostic> {
    let mut c = vec![0.0f32; m * n];
    gemm_weight_into(m, k, n, a, b, &mut c)?;
    Ok(c)
}

/// Buffer-reusing GEMM over an explicitly typed resident weight.
pub(crate) fn gemm_weight_into(
    m: usize,
    k: usize,
    n: usize,
    a: &[f32],
    b: &WeightStorage,
    out: &mut Vec<f32>,
) -> Result<(), Diagnostic> {
    out.clear();
    out.resize(m * n, 0.0);
    match b {
        WeightStorage::F16(values) => {
            if m == 1 {
                // GEMV path: single row, use GEMV-specific dispatch
                dispatch_f16_gemv_f32(a, values, out, k, n, Policy::Auto)
                    .map(|_| ())
                    .map_err(|error| {
                        Diagnostic::new(
                            "NOVA2104",
                            format!("the F16 weight GEMV refused its operands: {error}"),
                        )
                    })
            } else {
                // GEMM path: multiple rows
                dispatch_f16_gemm_f32(a, values, out, m, k, n, Policy::Auto)
                    .map(|_| ())
                    .map_err(|error| {
                        Diagnostic::new(
                            "NOVA2104",
                            format!("the F16 weight GEMM refused its operands: {error}"),
                        )
                    })
            }
        }
        WeightStorage::F32(values) => {
            gemm_blocked(m, k, n, a, values, out, ReduceOrder::Deterministic).map_err(|error| {
                Diagnostic::new(
                    "NOVA2104",
                    format!("the §4-small GEMM refused its operands: {error}"),
                )
            })
        }
        #[cfg(feature = "dart-backend")]
        WeightStorage::Dart(cell) => {
            let mut state = cell.borrow_mut();
            // Split the single RefMut into independent field borrows so the
            // DART kernel can take immutable weights/tiles/budget and mutable
            // store/cache/prefetch at the same time.
            let DartResident {
                weights,
                tiles,
                store,
                cache,
                prefetch,
                budget,
                cache_prev,
                ..
            } = &mut *state;
            let mut cache_guard = cache
                .lock()
                .map_err(|_| Diagnostic::new("NOVA7008", "DART cache lock poisoned"))?;
            let cache = &mut *cache_guard;
            if nova_core::env::var("NOVA_DART_DEBUG").is_some() {
                eprintln!(
                    "[DART-GEMM] m={m} k={k} n={n} w={}x{} base={} out={}",
                    weights.k,
                    weights.n,
                    weights.base_i8.len(),
                    out.len()
                );
            }
            // C15 fused INT8: stage CRC-verified raw codes+scales into the
            // typed cache before the kernel runs. No BF16 payload is created.
            #[cfg(feature = "dart-int8-fused-experimental")]
            if FUSED_ENABLED.load(Ordering::Relaxed) {
                if let Some(source) = store.int8_source.as_ref() {
                    let mut guard = source
                        .lock()
                        .map_err(|_| Diagnostic::new("NOVA7008", "INT8 index lock poisoned"))?;
                    for tile in tiles.iter() {
                        let key = nova_mem::cache::TileKey {
                            model_fingerprint: 0,
                            tensor_id: tile.tensor_id,
                            tile_offset: tile.tile_id,
                        };
                        if cache.has_int8(key) {
                            continue; // staged once; no duplicate file read
                        }
                        let (scales, codes) = guard.read_tile_raw(tile.tile_id).map_err(|e| {
                            Diagnostic::new(
                                "NOVA8004",
                                format!("INT8 raw tile {} is invalid: {e}", tile.tile_id),
                            )
                        })?;
                        let _ = cache.insert_int8(key, codes, scales, 256).map_err(|e| {
                            Diagnostic::new("NOVA4001", format!("INT8 typed cache insert failed: {e}"))
                        })?;
                    }
                }
            }
            let started = Instant::now();
            let (result, file_io, cache_stats) = if m == 1 {
                let report =
                    nova_dart_file_gemv_f32(a, weights, tiles, store, cache, prefetch.as_mut(), budget)
                        .map_err(|error| {
                            Diagnostic::new(
                                "NOVA2104",
                                format!("the DART file-backed kernel refused its operands: {error}"),
                            )
                        })?;
                (report.y, report.file_io, cache.cache_stats().clone())
            } else {
                let report =
                    nova_dart_file_gemm_f32(a, weights, tiles, store, cache, prefetch.as_mut(), budget)
                        .map_err(|error| {
                            Diagnostic::new(
                                "NOVA2104",
                                format!("the DART file-backed kernel refused its operands: {error}"),
                            )
                        })?;
                (report.c, report.file_io, cache.cache_stats().clone())
            };
            DART_CALLS.fetch_add(1, Ordering::Relaxed);
            DART_GEMM_NS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
            DART_TILES_LOADED.fetch_add(file_io.tiles_loaded, Ordering::Relaxed);
            DART_TILES_CACHED.fetch_add(file_io.tiles_cached, Ordering::Relaxed);
            DART_TILES_SKIPPED.fetch_add(file_io.tiles_skipped, Ordering::Relaxed);
            // Before C8 these were the *cumulative* per-cache counters added
            // on every call, inflating evictions ~thousands of times. Report
            // the delta caused by this call instead.
            let (hit_delta, miss_delta, evict_delta) =
                cache_delta(cache_prev, (cache_stats.hits, cache_stats.misses, cache_stats.evictions));
            DART_CACHE_HITS.fetch_add(hit_delta, Ordering::Relaxed);
            DART_CACHE_MISSES.fetch_add(miss_delta, Ordering::Relaxed);
            DART_CACHE_EVICTIONS.fetch_add(evict_delta, Ordering::Relaxed);
            if nova_core::env::var("NOVA_DART_PERF_TRACE").is_some()
                && DART_CALLS.load(Ordering::Relaxed) % 100 == 0
            {
                let io = nova_dart::dart_io_snapshot();
                eprintln!(
                    "[DART-TRACE] calls={} gemm_ms={:.1} bytes={} ops={} refills={} crc_ms={:.1} read_ms={:.1} loaded={} cached={} hits={} misses={} evictions={}",
                    DART_CALLS.load(Ordering::Relaxed),
                    DART_GEMM_NS.load(Ordering::Relaxed) as f64 / 1e6,
                    io.bytes,
                    io.read_ops,
                    io.window_refills,
                    io.crc_ns as f64 / 1e6,
                    io.read_ns as f64 / 1e6,
                    DART_TILES_LOADED.load(Ordering::Relaxed),
                    DART_TILES_CACHED.load(Ordering::Relaxed),
                    DART_CACHE_HITS.load(Ordering::Relaxed),
                    DART_CACHE_MISSES.load(Ordering::Relaxed),
                    DART_CACHE_EVICTIONS.load(Ordering::Relaxed),
                );
                let rss = nova_core::procfs::vmrss_bytes().unwrap_or(0) / (1024 * 1024);
                eprintln!("[DART-RSS] calls={} rss_mib={rss}", DART_CALLS.load(Ordering::Relaxed));
                let (ph, pp) = nova_dart::cache_adapter::payload_outcomes();
                eprintln!("[DART-TRACE2] payload_hits={ph} payload_pinned_none={pp}");
                let residual = nova_dart::profile::snapshot();
                eprintln!(
                    "[DART-TRACE3] apply_ms={:.1} convert_ms={:.1} select_ms={:.1} apply_calls={}",
                    residual.apply_ns as f64 / 1e6,
                    residual.convert_ns as f64 / 1e6,
                    residual.select_ns as f64 / 1e6,
                    residual.apply_calls
                );
            }
            out.clear();
            out.extend_from_slice(&result);
            Ok(())
        }
    }
}

/// Naive triple-loop GEMM with the same traversal order as `gemm_blocked`
/// inside a single K-block (`k` ascending). Test-only, via the reference.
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

/// Test-only scalar GEMM over an explicitly typed resident weight.
///
/// F16 values are decoded at the point of use with the same exact F-2/F-3
/// conversion and the same ascending `k` accumulation as the reference
/// kernels. This never materialises a full F32 copy of the weight.
fn naive_gemm_weight(
    a: &[f32],
    b: &WeightStorage,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                let b_value = match b {
                    WeightStorage::F16(values) => {
                        F16(values[kk * n + j].to_le_bytes()).to_f32()
                    }
                    WeightStorage::F32(values) => values[kk * n + j],
                    // Test-only reference: decode the INT8 base. Residuals
                    // stay on disk in the production DART path.
                    #[cfg(feature = "dart-backend")]
                    WeightStorage::Dart(cell) => {
                        let state = cell.borrow();
                        state.weights.base_i8[kk * n + j] as f32
                            * state.weights.base_scale[kk]
                    }
                };
                acc += a[i * k + kk] * b_value;
            }
            c[i * n + j] = acc;
        }
    }
    c
}

fn scalar_rms_norm(h: &[f32], scale: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut normed = vec![0.0f32; h.len()];
    for row in 0..rows {
        let slice = &h[row * cols..(row + 1) * cols];
        let sum_sq: f32 = slice.iter().map(|value| value * value).sum();
        let denom = (sum_sq / cols as f32 + REAL_RMSNORM_EPS).sqrt();
        for col in 0..cols {
            normed[row * cols + col] = (slice[col] * scale[col]) / denom;
        }
    }
    normed
}

fn scalar_rope_apply(x: &[f32], angles: &[f32]) -> Vec<f32> {
    // Mirrors rope_apply exactly: out[2i] = x0 cos − x1 sin ; out[2i+1] = x0 sin + x1 cos.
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

fn scalar_rope_rotate_half_apply(x: &[f32], angles: &[f32]) -> Vec<f32> {
    // LLaMA/Qwen2 rotate-half: out = x·cos ⊕ rotate_half(x)·sin,
    // rotate_half(x) = cat(−x[n/2:], x[:n/2]).
    let half = x.len() / 2;
    let mut out = Vec::with_capacity(x.len());
    for index in 0..half {
        out.push(x[index] * angles[index].cos() - x[half + index] * angles[index].sin());
    }
    for index in 0..half {
        out.push(x[half + index] * angles[index].cos() + x[index] * angles[index].sin());
    }
    out
}

fn scalar_softmax(row: &[f32]) -> Vec<f32> {
    if row.is_empty() {
        return Vec::new();
    }
    let maximum = row.iter().copied().fold(f32::MIN, f32::max);
    let exp: Vec<f32> = row.iter().map(|value| (*value - maximum).exp()).collect();
    let sum: f32 = exp.iter().sum();
    exp.iter().map(|value| *value / sum).collect()
}

/// The scalar sigmoid of one value, in the branch that never overflows —
/// a verbatim transcription of `nova-tensor`'s correctly-rounded scalar path.
fn scalar_sigmoid_one(v: f32) -> f32 {
    if v >= 0.0 {
        1.0 / (1.0 + (-v).exp())
    } else {
        let e = v.exp();
        e / (1.0 + e)
    }
}

#[cfg(test)]
mod p6_a10_tests {
    //! P6-A10 — the engine reads its dimensions from `ARCH_DESC`, not constants.
    //!
    //! These tests live in the crate on purpose: the dims are `pub(crate)`
    //! and the unit deliberately adds no public API for them.
    use super::RealModel;
    use nova_models::fixture::{
        RealModelVariant, build_real_model, build_real_model_variant, build_synthetic_model,
    };

    #[test]
    fn real_model_dims_match_arch_desc_on_load() {
        let bytes = build_real_model(20260813);
        let model = RealModel::from_bytes(&bytes).expect("the §4-shaped id-2 fixture loads");
        assert_eq!(model.hidden, 4 * 16, "hidden must derive to head_count × head_dim");
        assert_eq!(model.layers, 4);
        assert_eq!(model.heads, 4);
        assert_eq!(model.kv_heads, 2);
        assert_eq!(model.head_dim, 16);
        assert_eq!(model.ffn_width, 256);
        assert_eq!(model.vocab, 262);
        assert_eq!(model.kv_width, 32);
        assert_eq!(model.tying_flags & 1, 1, "bit 0 — embeddings tied");
        assert_eq!(model.position_type, 1);
        assert_eq!(model.norm_type, 1);
        assert_eq!(model.quant_scheme_id, 0);
    }

    #[test]
    fn real_model_two_dimensions_are_independent() {
        // The fixture's own constants remain what they are (fixture.rs is test
        // material and is untouched); the engine must not see them — its dims
        // come from the container's ARCH_DESC and must agree with the fixture
        // only by virtue of the descriptor.
        assert_eq!(nova_models::fixture::REAL_HIDDEN, 64);
        assert_eq!(nova_models::fixture::REAL_LAYERS, 4);
        assert_eq!(nova_models::fixture::REAL_HEADS, 4);
        assert_eq!(nova_models::fixture::REAL_KV_HEADS, 2);
        assert_eq!(nova_models::fixture::REAL_HEAD_DIM, 16);
        assert_eq!(nova_models::fixture::REAL_FFN_WIDTH, 256);
        assert_eq!(nova_models::fixture::REAL_VOCAB, 262);
        let model = RealModel::from_bytes(&build_real_model(20260813)).expect("id-2 fixture loads");
        assert_eq!(model.hidden as u64, nova_models::fixture::REAL_HIDDEN);
        assert_eq!(model.layers as u32, nova_models::fixture::REAL_LAYERS);
        assert_eq!(model.heads as u32, nova_models::fixture::REAL_HEADS);
        assert_eq!(model.kv_heads as u32, nova_models::fixture::REAL_KV_HEADS);
        assert_eq!(model.head_dim as u32, nova_models::fixture::REAL_HEAD_DIM);
        assert_eq!(model.ffn_width as u64, u64::from(nova_models::fixture::REAL_FFN_WIDTH));
        assert_eq!(model.vocab as u64, nova_models::fixture::REAL_VOCAB);
    }

    #[test]
    fn changed_fixture_dimensions_will_not_load_id2() {
        // The fixture deliberately offers no "different-hidden" variant
        // (fixture.rs is untouched by this unit), so the dimension-
        // inconsistency refusal is exercised through the deliberately broken
        // variant: a tensor whose shape disagrees with the descriptor-derived
        // contract is refused with NOVA8007.
        let bytes = build_real_model_variant(20260813, RealModelVariant::WrongTensorShape);
        let error = RealModel::from_bytes(&bytes)
            .err()
            .expect("a tensor whose shape disagrees with the derived contract must be refused");
        assert_eq!(error.code, "NOVA8007");
    }

    #[test]
    fn architecture_id_one_still_refused() {
        // id 1 — the synthetic tiny architecture; refused by this loader.
        let bytes = build_synthetic_model(20260813);
        let error = RealModel::from_bytes(&bytes).err().expect("id 1 must be refused by this loader");
        assert_eq!(error.code, "NOVA8007");
    }

    #[test]
    fn real_model_kv_page_geometry_is_derived() {
        let model = RealModel::from_bytes(&build_real_model(20260813)).expect("id-2 fixture loads");
        assert_eq!(model.kv_elems_per_token, 2 * model.layers * model.kv_heads * model.head_dim);
        assert_eq!(model.kv_elems_per_token, 256);
        assert_eq!(model.kv_elems_per_page, model.kv_elems_per_token * 4);
        assert_eq!(model.kv_page_bytes, model.kv_elems_per_page as u64 * 4);
        assert_eq!(model.kv_page_bytes, 4096);
    }
}

#[cfg(test)]
mod r1_layout_tests {
    //! R-1 — pre-transposed storage. These tests live in the crate on purpose:
    //! the tensor payloads and the model fields are `pub(crate)`, and this unit
    //! deliberately adds no public API for them. They assert that the stored
    //! layout equals a direct transposition of the source payloads — catching a
    //! systematic error that the self-consistent dispatched/scalar pair cannot.
    use super::RealModel;
    use nova_models::fixture::build_real_model;
    use nova_models::nvm::{ModelInventory, ReaderConfig};

    fn fixture_tensors(bytes: &[u8]) -> Vec<(String, Vec<u64>, Vec<u8>)> {
        let inventory = ModelInventory::from_bytes(bytes, &ReaderConfig::default())
            .expect("the fixture validates");
        let mut tensors = Vec::with_capacity(inventory.tensors.len());
        for info in &inventory.tensors {
            let start = info.offset as usize;
            let end = start + info.size as usize;
            tensors.push((info.name.clone(), info.shape.clone(), bytes[start..end].to_vec()));
        }
        tensors
    }

    fn f32_elements(payload: &[u8]) -> Vec<f32> {
        payload
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("chunks_exact(4)")))
            .collect()
    }

    fn transpose_rows(input: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; input.len()];
        for r in 0..rows {
            for c in 0..cols {
                out[c * rows + r] = input[r * cols + c];
            }
        }
        out
    }

    #[test]
    fn pre_transposed_weights_match_direct_source_transposition() {
        let seed = 20260813;
        let bytes = build_real_model(seed);
        let tensors = fixture_tensors(&bytes);
        let path = std::env::temp_dir().join(format!("nova-r1-layout-{}-{}.nvm", std::process::id(), seed));
        nova_core::fs::write(&path, &bytes).expect("fixture writes");
        let model = RealModel::load(&path).expect("fixture loads");
        let _ = nova_core::fs::remove_file(&path);

        let lookup = |name: &str| -> (Vec<u64>, Vec<f32>) {
            let (_, shape, payload) = tensors
                .iter()
                .find(|(tensor_name, _, _)| tensor_name == name)
                .unwrap_or_else(|| panic!("tensor {name} exists in the fixture"));
            (shape.clone(), f32_elements(payload))
        };

        // q / k / v / o / gate / up / down — every matrix is stored pre-transposed.
        macro_rules! check_layers {
            ($prefix:literal, $field:ident, $tensor_shape:expr) => {{
                for layer in 0..4 {
                    let name = format!("layers.{layer}.{}", $prefix);
                    let (shape, payload) = lookup(&name);
                    assert_eq!(shape.len(), 2, "{name} is rank-2");
                    let (rows, cols) = (shape[0] as usize, shape[1] as usize);
                    let expected = transpose_rows(&payload, rows, cols);
                    assert_eq!(
                    model.$field[layer].as_f32().expect("id-2 remains F32-resident"),
                    expected.as_slice(),
                    "{name} must be stored pre-transposed"
                );
                }
            }};
        }
        check_layers!("attn.q.weight", q, ());
        check_layers!("attn.k.weight", k, ());
        check_layers!("attn.v.weight", v, ());
        check_layers!("attn.o.weight", o, ());
        check_layers!("ffn.gate.weight", gate, ());
        check_layers!("ffn.up.weight", up, ());
        check_layers!("ffn.down.weight", down, ());

        // embed: row-major for the lookup; embed_t transposed for the LM head.
        let (shape, payload) = lookup("embed.weight");
        let (rows, cols) = (shape[0] as usize, shape[1] as usize);
        assert_eq!(
            model.embed.as_f32().expect("id-2 remains F32-resident"),
            payload.as_slice(),
            "embed stays row-major for the token lookup"
        );
        assert_eq!(
            model.embed_t.as_f32().expect("id-2 remains F32-resident"),
            transpose_rows(&payload, rows, cols).as_slice(),
            "embed_t is the transposed embedding"
        );

        // norms are 1-D — they must NOT be turned into anything else.
        let (_shape, payload) = lookup("final_norm.weight");
        assert_eq!(model.final_norm, payload);
        let (_shape, payload) = lookup("layers.0.norm.attn.weight");
        assert_eq!(model.norm_attn[0], payload);
    }

    #[test]
    fn pre_transposed_model_logits_match_pre_r1_reference_bits() {
        // The §4 fixture is deterministic (seed 20260813). The dispatched path
        // and the scalar reference must agree bit-for-bit on the fixed ids
        // [5, 7, 9, 11] — they did before R-1 and must still do so now.
        let bytes = build_real_model(20260813);
        let path = std::env::temp_dir().join(format!("nova-r1-bits-{}-{}.nvm", std::process::id(), 20260813));
        nova_core::fs::write(&path, &bytes).expect("fixture writes");
        let model = RealModel::load(&path).expect("fixture loads");
        let _ = nova_core::fs::remove_file(&path);
        let dispatched = model.forward(&[5, 7, 9, 11]).expect("dispatched path succeeds");
        let reference = model.forward_scalar_reference(&[5, 7, 9, 11]).expect("scalar reference succeeds");
        assert_eq!(dispatched, reference, "dispatched and scalar paths must remain bit-identical after R-1");
    }
}

#[cfg(test)]
mod f4_f5_tests {
    //! F-4/F-5 — mixed-resident extraction, F16 pre-transpose, embedding-row
    //! decode and scalar-kernel compatibility.
    use super::{RealModel, WeightStorage, transpose_u16};
    use nova_models::fixture::build_real_model;
    use nova_tensor::DataType;
    use nova_tensor::f16_convert::f16_to_f32_into;
    use nova_tensor::f16_scalar::scalar_f16_gemm_f32;

    fn bits(values: &[u16]) -> Vec<u16> {
        values.to_vec()
    }

    #[test]
    fn transpose_u16_roundtrips_square_and_rectangular_matrices() {
        for (rows, cols) in [(1usize, 1usize), (7, 9), (16, 16), (31, 33), (32, 32), (33, 31)] {
            let input: Vec<u16> = (0..rows * cols)
                .map(|index| ((index as u16).wrapping_mul(37) ^ 0x5aa5) & 0x7fff)
                .collect();
            let once = transpose_u16(&input, rows, cols);
            let twice = transpose_u16(&once, cols, rows);
            assert_eq!(bits(&twice), bits(&input), "shape {rows}x{cols}");
        }
    }

    #[test]
    fn transpose_u16_produces_the_exact_r1_row_major_layout() {
        let input = vec![1u16, 2, 3, 4, 5, 6];
        let transposed = transpose_u16(&input, 2, 3);
        assert_eq!(transposed, vec![1u16, 4, 2, 5, 3, 6]);
    }

    #[test]
    fn transpose_u16_preserves_exotic_bit_patterns() {
        let patterns = [
            0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x7bff, 0x7c00, 0xfc00, 0x7e00,
            0xfe00,
        ];
        let input = patterns.to_vec();
        let transposed = transpose_u16(&input, 1, patterns.len());
        assert_eq!(transposed[0..patterns.len()], input);
    }

    #[test]
    fn architecture_id_2_fixture_remains_f32_resident() {
        let model = RealModel::from_bytes(&build_real_model(20260813))
            .expect("the architecture-id-2 fixture loads");
        assert_eq!(model.weight_storage_dtype(), DataType::F32);
        assert!(model.embed.as_f16().is_none());
        assert!(model.embed.as_f32().is_some());
        assert!(model.q.iter().all(|weight| weight.as_f32().is_some()));
    }

    #[test]
    fn f16_storage_decodes_only_the_requested_embedding_row() {
        let values: Vec<u16> = (0..8).map(|index| 0x3c00 + index as u16).collect();
        let storage = WeightStorage::F16(values);
        let mut row = [0.0f32; 4];
        storage
            .decode_embedding_row_into(1, 4, &mut row)
            .expect("the requested row exists");
        let mut expected = [0.0f32; 4];
        f16_to_f32_into(&[0x3c04, 0x3c05, 0x3c06, 0x3c07], &mut expected);
        assert_eq!(row, expected);
        assert!(storage
            .decode_embedding_row_into(2, 4, &mut row)
            .is_err());
    }

    #[test]
    fn k_gt_256_reduction_order_caveat_is_explicit() {
        // F-3 deliberately keeps one ascending accumulator per output. The
        // historical F32 scalar fallback folds 256-wide K blocks, so decode-first
        // parity is host-dependent beyond K=256. F-6/F-7 own the unified
        // dispatch needed to remove that caveat; F-4/F-5 must not hide it by
        // silently introducing a second F16 reduction order.
        let k = 512usize;
        let mut activation = vec![1.0f32; k];
        activation[0] = 1.0e20;
        activation[256] = -1.0e20;
        let weights = WeightStorage::F16(vec![0x3c00u16; k]);

        let f16 = super::gemm_weight(1, k, 1, &activation, &weights).expect("F16 operands");
        assert_eq!(
            f16[0].to_bits(),
            255.0f32.to_bits(),
            "F16 must retain F-3's one-chain ascending reduction"
        );

        // Independent model of the scalar fallback's 256-wide block fold.
        let mut blocked = 0.0f32;
        for block in activation.chunks(256) {
            let mut local = 0.0f32;
            for value in block {
                local += *value;
            }
            blocked += local;
        }
        assert_eq!(
            blocked.to_bits(),
            0.0f32.to_bits(),
            "the scalar fallback's block fold must remain observably different"
        );

        let f32 = super::gemm_weight(
            1,
            k,
            1,
            &activation,
            &WeightStorage::F32(vec![1.0f32; k]),
        )
        .expect("F32 operands");
        if nova_tensor::avx2_available() || nova_tensor::sse2_available() {
            assert_eq!(
                f32[0].to_bits(),
                255.0f32.to_bits(),
                "SIMD F32 uses the same one-chain reduction as F16"
            );
        } else {
            assert_eq!(
                f32[0].to_bits(),
                0.0f32.to_bits(),
                "the scalar-only F32 fallback uses the historical block fold"
            );
        }
    }

    #[test]
    fn f16_gemm_is_bitwise_equal_to_decode_first_f32_gemm() {
        let m = 3usize;
        let k = 9usize;
        let n = 7usize;
        let a: Vec<f32> = (0..m * k)
            .map(|index| (index as f32 * 0.17) - 1.1)
            .collect();
        let b: Vec<u16> = (0..k * n)
            .map(|index| ((index as u16).wrapping_mul(73) ^ 0x1357) & 0x3bff)
            .collect();
        let mut decoded = vec![0.0f32; b.len()];
        f16_to_f32_into(&b, &mut decoded);
        let mut reference = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    let product = a[i * k + kk] * decoded[kk * n + j];
                    acc = acc + product;
                }
                reference[i * n + j] = acc;
            }
        }
        let mut actual = vec![0.0f32; m * n];
        scalar_f16_gemm_f32(&a, &b, &mut actual, m, k, n).expect("valid operands");
        assert_eq!(
            actual.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            reference.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
        );
    }
}

#[cfg(test)]
mod u2_fnv_tests {
    //! R-4-U2 — FNV fold verification. The fused verification pass computes
    //! the weights fingerprint inline when the directory order is file-offset
    //! monotone; it must produce exactly the value the standalone path
    //! computes. A deliberately shuffled directory order must fall back to
    //! the standalone pass — the model must still load, and the fingerprint
    //! must still equal the standalone computation over the same bytes.
    use super::RealModel;
    use nova_models::fixture::build_real_model;
    use nova_models::nvm::{ModelInventory, ReaderConfig};

    fn config() -> ReaderConfig {
        ReaderConfig::default()
    }

    /// Local CRC-32C (reflected Castagnoli) used only to reseal the TENSORS
    /// checksum in the shuffled fixture; validated against the fixture's own
    /// declared checksum before any resealing happens.
    const CRC32C_TABLE: [u32; 256] = {
        let mut table = [0u32; 256];
        let mut i = 0usize;
        while i < 256 {
            let mut crc = i as u32;
            let mut j = 0;
            while j < 8 {
                if (crc & 1) != 0 { crc = (crc >> 1) ^ 0x82F6_3B78; } else { crc >>= 1; }
                j += 1;
            }
            table[i] = crc;
            i += 1;
        }
        table
    };

    fn crc32c_local(data: &[u8]) -> u32 {
        let mut crc: u32 = 0xffff_ffff;
        for &byte in data {
            crc = (crc >> 8) ^ CRC32C_TABLE[((crc ^ u32::from(byte)) & 0xff) as usize];
        }
        !crc
    }

    fn standalone_fingerprint(inventory: &ModelInventory, bytes: &[u8]) -> u64 {
        crate::weights_fingerprint(inventory, bytes)
    }

    #[test]
    fn folded_fingerprint_matches_standalone_on_fixture() {
        let bytes = build_real_model(20260813);
        let inventory = ModelInventory::from_bytes(&bytes, &config()).expect("fixture validates");
        let folded = inventory.weights_fnv.expect("the fused path must be taken on this fixture");
        let expected = standalone_fingerprint(&inventory, &bytes);
        assert_eq!(folded, expected, "folded and standalone fingerprints must be bit-identical");

        let model = RealModel::from_bytes(&bytes).expect("fixture loads");
        assert_eq!(model.fingerprint(), expected, "the loaded model carries the folded value");
    }

    #[test]
    fn shuffled_directory_order_falls_back_and_keeps_standalone_fingerprint() {
        let bytes = build_real_model(20260813);
        let inventory = ModelInventory::from_bytes(&bytes, &config()).expect("fixture validates");
        let expected_original = standalone_fingerprint(&inventory, &bytes);

        // Rewrite the TENSORS directory with the entries in reverse order.
        // Offsets stay untouched (payload positions are not touched), only
        // the directory's declaration order changes; the section's CRC is
        // resealed; the header CRC is unaffected (it covers the header only).
        let tensors_section = inventory
            .sections
            .iter()
            .find(|s| s.name == "TENSORS")
            .expect("TENSORS section exists");
        let dir_start = tensors_section.offset as usize;
        let dir_len = tensors_section.size as usize;
        let mut directory = Vec::with_capacity(dir_len);
        let mut entry_lens = Vec::with_capacity(inventory.tensors.len());
        for tensor in &inventory.tensors {
            let rank = tensor.shape.len();
            let entry_len = 32 + 2 + 4 + rank * 8 + 4 + rank * 8 + 16 + 8 + 8 + 4;
            entry_lens.push(entry_len);
        }
        let total: usize = entry_lens.iter().sum();
        assert_eq!(total, dir_len);

        // serialize one entry from a cursor position in the source directory
        let mut src = 0usize;
        let mut entries: Vec<Vec<u8>> = Vec::with_capacity(inventory.tensors.len());
        for &entry_len in &entry_lens {
            entries.push(bytes[dir_start + src..dir_start + src + entry_len].to_vec());
            src += entry_len;
        }
        // sanity: the local implementation reproduces the declared section
        // checksum of the unshuffled TENSORS payload exactly.
        let original_directory = &bytes[dir_start..dir_start + dir_len];
        let declared = inventory
            .sections
            .iter()
            .find(|s| s.name == "TENSORS")
            .unwrap()
            .checksum;
        assert_eq!(crc32c_local(original_directory), declared, "local CRC-32C must reproduce the fixture's declared checksum");
        for entry in entries.iter().rev() {
            directory.extend_from_slice(entry);
        }

        let mut shuffled = bytes.clone();
        shuffled[dir_start..dir_start + dir_len].copy_from_slice(&directory);
        let new_section_crc = crc32c_local(&directory);
        // Reseal the TENSORS entry's checksum inside the section table by
        // locating the unique (offset || size || old_checksum) pattern —
        // robust against every header/toolchain layout without parsing the
        // header fields positionally.
        let old_checksum = tensors_section.checksum;
        let mut pattern = Vec::with_capacity(20);
        pattern.extend_from_slice(&tensors_section.offset.to_le_bytes());
        pattern.extend_from_slice(&tensors_section.size.to_le_bytes());
        pattern.extend_from_slice(&old_checksum.to_le_bytes());
        let checksum_at = shuffled
            .windows(20)
            .position(|window| window == pattern.as_slice())
            .map(|start| start + 16)
            .expect("the TENSORS table entry exists");
        shuffled[checksum_at..checksum_at + 4].copy_from_slice(&new_section_crc.to_le_bytes());

        let inventory_shuffled = ModelInventory::from_bytes(&shuffled, &config())
            .expect("the resealed shuffled container must be accepted");
        assert!(
            inventory_shuffled.weights_fnv.is_none(),
            "the fold must refuse a non-monotone directory order"
        );
        let model = RealModel::from_bytes(&shuffled)
            .expect("the shuffled container must still load — order is not a refusal reason");
        let expected_shuffled = standalone_fingerprint(&inventory_shuffled, &shuffled);
        assert_eq!(
            model.fingerprint(),
            expected_shuffled,
            "the fallback must reproduce the standalone fingerprint exactly"
        );
        // and the two orders really do hash differently (the test is not vacuous)
        assert_ne!(
            expected_shuffled,
            expected_original,
            "directory order must actually affect the fingerprint value"
        );
    }

    #[test]
    fn corrupted_payload_byte_still_refuses_after_the_fold() {
        let bytes = build_real_model(20260813);
        let mut corrupt = bytes.clone();
        // flip a payload byte inside WEIGHTS (tensor payloads all live there)
        let weights_offset = corrupt.len() / 2;
        corrupt[weights_offset] ^= 0x01;
        let error = ModelInventory::from_bytes(&corrupt, &config())
            .err()
            .expect("a corrupted payload must be refused");
        assert_eq!(error.code, "NOVA8004");
    }
}

#[cfg(all(test, feature = "dart-backend"))]
mod dart_name_matching_tests {
    use super::{cache_delta, is_dart_matrix};

    #[test]
    fn cache_counters_report_deltas_not_cumulative_sums() {
        let mut prev = (10, 20, 5);
        assert_eq!(cache_delta(&mut prev, (12, 27, 9)), (2, 7, 4));
        assert_eq!(cache_delta(&mut prev, (12, 27, 9)), (0, 0, 0));
        assert_eq!(prev, (12, 27, 9));
    }

    #[test]
    fn dart_matches_real_nvm_matrix_names_only() {
        assert!(is_dart_matrix("layers.0.attn.q.weight"));
        assert!(is_dart_matrix("layers.27.attn.o.weight"));
        assert!(is_dart_matrix("layers.0.ffn.gate.weight"));
        assert!(is_dart_matrix("layers.27.ffn.down.weight"));
        // Norms and biases are not big weight matrices.
        assert!(!is_dart_matrix("layers.0.norm.attn.weight"));
        assert!(!is_dart_matrix("layers.0.norm.ffn.weight"));
        assert!(!is_dart_matrix("layers.0.attn.q.bias"));
        assert!(!is_dart_matrix("embed.weight"));
        assert!(!is_dart_matrix("final_norm.weight"));
    }
}

#[cfg(test)]
mod memory_budget_load_tests {
    use super::*;
    use nova_models::fixture::build_real_model;

    fn fixture_file(tag: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "nova_w3_fixture_{}_{}.nvm",
            std::process::id(),
            tag
        ));
        nova_core::fs::write(&path, &build_real_model(7)).expect("fixture written");
        path
    }

    #[test]
    fn shared_budget_charges_resident_weights_and_releases_on_drop() {
        let path = fixture_file("shared");
        let budget = MemoryBudget::new(u64::MAX / 4);
        let model = RealModel::load_with_budget(&path, Some(budget.clone())).expect("loads");
        let snap = budget.snapshot();
        assert!(snap.current_reserved_bytes > 0);
        assert_eq!(
            snap.current_by_category
                .get(&MemoryCategory::StandardResidentWeights)
                .copied()
                .unwrap_or(0),
            snap.current_reserved_bytes,
            "only resident weights remain charged after the load"
        );
        assert_eq!(
            snap.current_by_category.get(&MemoryCategory::LoaderInputBuffer).copied().unwrap_or(0),
            0,
            "the image reservation must not outlive the image"
        );
        assert_eq!(
            snap.current_by_category.get(&MemoryCategory::TensorStaging).copied().unwrap_or(0),
            0,
            "staging reservations must be released after conversion"
        );
        assert!(
            snap.peak_by_category.get(&MemoryCategory::TensorStaging).copied().unwrap_or(0) > 0,
            "staging was charged transiently"
        );
        drop(model);
        assert_eq!(budget.snapshot().current_reserved_bytes, 0, "model drop releases everything");
        nova_core::fs::remove_file(&path).ok();
    }

    #[test]
    fn image_reservation_refuses_before_reading() {
        let path = fixture_file("image");
        let file_len = nova_core::fs::open(&path).unwrap().len().unwrap();
        let budget = MemoryBudget::new(file_len - 1);
        let error = match RealModel::load_with_budget(&path, Some(budget.clone())) {
            Ok(_) => panic!("the image does not fit"),
            Err(error) => error,
        };
        assert_eq!(error.code, nova_budget::MEMORY_BUDGET_EXCEEDED);
        let snap = budget.snapshot();
        assert_eq!(snap.current_reserved_bytes, 0);
        assert_eq!(snap.rejected_reservations, 1);
        nova_core::fs::remove_file(&path).ok();
    }

    #[test]
    fn resident_refusal_leaves_no_reservation() {
        let path = fixture_file("resident");
        let file_len = nova_core::fs::open(&path).unwrap().len().unwrap();
        let big = MemoryBudget::new(u64::MAX / 4);
        let model = RealModel::load_with_budget(&path, Some(big.clone())).expect("loads");
        let resident = big.snapshot().current_reserved_bytes;
        drop(model);
        if resident <= file_len {
            // Cannot isolate a resident refusal on this fixture without failing
            // the image first; recorded rather than forced.
            nova_core::fs::remove_file(&path).ok();
            return;
        }
        // The image fits (file_len < resident - 1); the resident set does not.
        let budget = MemoryBudget::new(resident - 1);
        let error = match RealModel::load_with_budget(&path, Some(budget.clone())) {
            Ok(_) => panic!("the resident set does not fit"),
            Err(error) => error,
        };
        assert_eq!(error.code, nova_budget::MEMORY_BUDGET_EXCEEDED);
        assert_eq!(budget.snapshot().current_reserved_bytes, 0);
        nova_core::fs::remove_file(&path).ok();
    }

    #[test]
    fn legacy_load_without_budget_unchanged() {
        let path = fixture_file("legacy");
        let model = RealModel::load(&path).expect("legacy load");
        assert_eq!(model.architecture_id, 2);
        nova_core::fs::remove_file(&path).ok();
    }
}

#[cfg(test)]
mod tiled_gate_tests {
    use super::*;

    fn patterns() -> [u16; 8] {
        [0x3c00, 0x4000, 0xc000, 0x3800, 0xbc00, 0x4200, 0x3400, 0xb800]
    }

    fn weights(k: usize, n: usize) -> Vec<u16> {
        let patterns = patterns();
        let mut values = vec![0u16; k * n];
        for kk in 0..k {
            for j in 0..n {
                values[kk * n + j] = patterns[(kk * 5 + j * 3) % patterns.len()];
            }
        }
        values
    }

    #[test]
    fn tiled_accumulation_matches_the_full_gemv_bitwise() {
        let k = 16usize;
        let n = 24usize;
        let values = weights(k, n);
        let x: Vec<f32> = (0..k).map(|kk| ((kk as f32) - 7.5) / 16.0).collect();
        let storage = WeightStorage::F16(values.clone());
        let mut full = vec![0f32; n];
        gemm_weight_into(1, k, n, &x, &storage, &mut full).expect("full");
        for tile_k in [4usize, 8, 16] {
            let mut tiled = vec![0f32; n];
            for start in (0..k).step_by(tile_k) {
                let rows = tile_k.min(k - start);
                gemm_weight_tile_into(rows, n, &x[start..start + rows], &values[start * n..(start + rows) * n], &mut tiled)
                    .expect("tile");
            }
            for j in 0..n {
                assert_eq!(tiled[j].to_bits(), full[j].to_bits(), "tile_k {tile_k} lane {j}");
            }
        }
    }

    #[test]
    fn tiled_entry_does_not_clear_the_accumulator() {
        let k = 4usize;
        let n = 8usize;
        let values = vec![0x3c00u16; k * n]; // 1.0
        let x = vec![1.0f32; k];
        let mut y = vec![5.0f32; n];
        gemm_weight_tile_into(k, n, &x, &values, &mut y).expect("tile");
        for value in y {
            assert_eq!(value, 9.0); // 5 + 4*1
        }
    }
}

#[cfg(test)]
mod tile_entry_failure_tests {
    use super::*;

    fn values(k: usize, n: usize) -> Vec<u16> {
        let patterns = [0x3c00u16, 0x4000, 0xc000, 0x3800, 0xbc00, 0x4200, 0x3400, 0xb800];
        let mut values = vec![0u16; k * n];
        for kk in 0..k {
            for j in 0..n {
                values[kk * n + j] = patterns[(kk * 5 + j * 3) % patterns.len()];
            }
        }
        values
    }

    #[test]
    fn tile_entry_refuses_bad_lengths_without_writing() {
        let k = 8usize;
        let n = 16usize;
        let weights = values(k, n);
        let x: Vec<f32> = (0..k).map(|i| i as f32 / 8.0).collect();
        let mut y = vec![1.0f32; n];
        assert!(gemm_weight_tile_into(k, n, &x[..4], &weights, &mut y).is_err(), "short x");
        assert!(gemm_weight_tile_into(k, n, &x, &weights[..k * n - 1], &mut y).is_err(), "short payload");
        assert!(gemm_weight_tile_into(k, n, &x, &weights, &mut y[..n - 1]).is_err(), "short output");
        assert!(y.iter().all(|v| *v == 1.0), "no output write on refusal");
    }

    #[test]
    fn failure_after_one_tile_leaves_partial_output() {
        // Documents the contract gap: out is neither rolled back nor zeroed.
        let k = 8usize;
        let n = 16usize;
        let weights = values(k, n);
        let x: Vec<f32> = (0..k).map(|i| i as f32 / 8.0).collect();
        let mut y = vec![0.0f32; n];
        gemm_weight_tile_into(4, n, &x[..4], &weights[..4 * n], &mut y).expect("first tile");
        let after_first = y.clone();
        assert_ne!(after_first, vec![0.0f32; n], "the first tile did update the output");
        assert!(gemm_weight_tile_into(4, n, &x[4..], &weights[4 * n..4 * n + 3], &mut y).is_err());
        assert_eq!(y, after_first, "partial output remains after the failed tile");
    }

    #[test]
    fn duplicate_and_out_of_order_tiles_are_not_detected() {
        // Documents that ordering/uniqueness is the caller's responsibility.
        let k = 8usize;
        let n = 16usize;
        let weights = values(k, n);
        let x: Vec<f32> = (0..k).map(|i| i as f32 / 8.0 + 0.5).collect();

        let mut once = vec![0.0f32; n];
        gemm_weight_tile_into(4, n, &x[..4], &weights[..4 * n], &mut once).unwrap();
        let mut twice = vec![0.0f32; n];
        gemm_weight_tile_into(4, n, &x[..4], &weights[..4 * n], &mut twice).unwrap();
        gemm_weight_tile_into(4, n, &x[..4], &weights[..4 * n], &mut twice).unwrap();
        assert_ne!(once, twice, "a duplicate tile is applied twice, undetected");

        // Out of order: the API accepts tiles in any order (no order guard).
        let k3 = 12usize;
        let weights3 = values(k3, n);
        let x3: Vec<f32> = (0..k3).map(|i| (i as f32) / 8.0 + 0.5).collect();
        let mut acc = vec![0.0f32; n];
        gemm_weight_tile_into(4, n, &x3[8..12], &weights3[8 * n..12 * n], &mut acc)
            .expect("tile 2 accepted first: no order guard");
        gemm_weight_tile_into(4, n, &x3[0..4], &weights3[0..4 * n], &mut acc)
            .expect("tile 0 accepted after tile 2: no order guard");
        // For this fixture data the numeric result of the reversed order
        // happened to be identical; order sensitivity is data-dependent and
        // is not claimed here. What is proven: no detection.
    }
}
