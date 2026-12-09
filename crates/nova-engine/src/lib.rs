//! NOVA AI — the synthetic forward path (Phase 6, unit P6-W3).
//!
//! # What this crate is — and is not
//!
//! **A path sample.** This crate executes exactly one computation: the
//! *synthetic* forward pass fixed by the project lead (2026-11-14) over the
//! synthetic random-seed fixture (`nova_models::fixture`, seed 20260813).
//! **It is not a decoder-only Transformer, not any architecture described in
//! `INFERENCE_ENGINE_SPEC.md` §4, and not a supported architecture of any
//! kind.** Every semantic rule below and in `src/forward.rs` is
//! **synthetic and provisional**, recorded as such, and must not be read as
//! implementing the engine this phase will eventually need.
//!
//! Binding rules (from the project lead's opening order for this unit):
//!
//! * **ids in, logits out** — raw token ids as a slice; no tokenizer wiring,
//!   no chat template, no prompt handling, and (from P6-W4) a seeded
//!   sampler over the logits. No sampling on any earlier unit — sampling
//!   arrived in P6-W4; no KV cache, no prefill/decode split, no
//!   measurement of any kind.
//! * **P6-A6 (Addendum, 2026-11-14): EOS + the full chain** —
//!   `full_chain` — bytes → native BPE encode → `generate_real` (EOS stop
//!   derived from the tokenizer's special-token table; the prompt's EOS
//!   never terminates generation) → decode of the generated ids. The
//!   output bytes describe the random-weight walk; they are not text,
//!   not a measurement, and never a capability.
//! * **P6-A4 (Addendum, 2026-11-14): real-path generation** —
//!   `real_generate` — over the §4 real forward path with the paged KV
//!   cache of `INFERENCE_ENGINE_SPEC.md` §6 wired literally: paged
//!   4-token pages (4 KiB each), content-hash prefix sharing, copy-on-
//!   write, LRU eviction, budget charging. K and V are distinct
//!   projections; K is stored RoPE'd, V raw. Like every other unit here,
//!   this is a **path sample on random weights** — no measurement, no
//!   capability claim.
//! * **P6-A2 (Addendum, 2026-11-14): the §4 real forward pass** —
//!   `real_forward` — over the §4-shaped random fixture (architecture id
//!   `2`, tied embeddings, pre-norm + RMSNorm + RoPE + SwiGLU + GQA, all
//!   per §4 of `INFERENCE_ENGINE_SPEC.md`). Like the synthetic path, this
//!   is a **path sample on random weights** — never a model, never a
//!   capability, never a benchmark claim. It is not a measurement of the
//!   §4 architecture's quality; no §4 claim is made.
//! * **No capability is claimed** — not performance, not correctness against
//!   any other engine, not scale. The 1B/4 GB research target is not touched
//!   by this unit and remains a labelled research target.
//! * **No §4 claim.** `INFERENCE_ENGINE_SPEC.md` §4 stays proposed; this
//!   path does not instantiate it. RoPE is recorded in the fixture's
//!   `ARCH_DESC` but **is not applied** (there are no RoPE tensors here, and
//!   the synthetic contract says so explicitly).
//!
//! # Execution discipline
//!
//! All arithmetic goes through `nova-tensor` — `Policy::Auto`,
//! `ReduceOrder::Deterministic` — never through direct arithmetic loops in
//! the production path:
//!
//! * GEMMs — `nova_tensor::gemm_blocked` (deterministic tile-index fold);
//! * softmax — `dispatch_act` / `act_softmax` (max-shifted);
//! * gelu — `dispatch_act` / `act.gelu` (tanh approximation);
//! * RMSNorm — `dispatch_rms_norm` (**scale only, no mean subtraction**);
//! * residual adds — `dispatch_arith` (`arith.add`).
//!
//! `forward_scalar_reference` (in `src/forward.rs`) is a **test-only**
//! plain-Rust transcription used to check the dispatched path bitwise; it is
//! documented as such and is never used in production.
//!
//! # Reading through `std::fs`
//!
//! `SyntheticModel::load` reads the one `.nvm` container the caller names,
//! via `std::fs`, as the sanctioned exception documented for
//! `nova-models` (`crates/nova-models/src/lib.rs`) and for
//! `weight_arena.rs`: the readers touch exactly that one file and nothing
//! else. The tensor CRCs are verified at open by the `nova-models` reader,
//! before any payload byte is used; payload extraction happens from the same
//! in-memory image, never a second open.
//!
//! # No unsafe
//!
//! This crate carries `#![forbid(unsafe_code)]`; it holds no unsafe and
//! expects none.
//!
//! The weights fingerprint (O6-FIX) is computed once, at load time, by
//! [`weights_fingerprint`] and folded into the KV prefix key by both
//! generation paths — a stale page can never be restored for different
//! weights.

#![forbid(unsafe_code)]

/// FNV-1a (64-bit) over the concatenated payload bytes of every tensor in the
/// tensor directory's fixed order. This is the **weights fingerprint**: a
/// cheap, deterministic identity of exactly what was loaded from the
/// container. It is embedded in the KV prefix key so that two models with
/// identical architecture and token stream — but different weight bytes —
/// never share prefix pages (O6-FIX; `STATE.md` `O-phase6-01`).
///
/// The header's `parameter_count` field is deliberately not mixed in — the
/// payload bytes alone define the fingerprint. The `.nvm` reader has already
/// verified every payload CRC before this runs.
pub(crate) fn weights_fingerprint(
    inventory: &nova_models::nvm::ModelInventory,
    bytes: &[u8],
) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for tensor in &inventory.tensors {
        let start = tensor.offset as usize;
        let end = start
            .checked_add(tensor.size as usize)
            .expect("the reader verified every payload offset + size fits the file");
        let payload = &bytes[start..end];
        for &byte in payload {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

pub(crate) mod context;
pub mod forward;
pub mod full_chain;
pub mod generate;
pub mod real_forward;
pub mod real_generate;
pub mod sample;
pub mod scratch;
pub use forward::{SyntheticModel, RMSNORM_EPS, SYNTHETIC_HIDDEN, SYNTHETIC_LAYERS, SYNTHETIC_FFN_WIDTH, SYNTHETIC_VOCAB};
pub use full_chain::{full_chain, ChainReport};
pub use generate::{generate, generate_with_budget, generate_with_trace, GenerationReport};
pub use real_forward::RealModel;
#[cfg(feature = "dart-backend")]
pub use real_forward::{dart_perf_reset, dart_perf_snapshot};
#[cfg(feature = "dart-int8-fused-experimental")]
pub use real_forward::{fused_int8_enabled, set_fused_int8};
pub use real_generate::{generate_real, generate_real_with_budget, generate_real_with_trace, RealGenerationReport};
pub use sample::{SamplingConfig, Sampler, SplitMix64};
