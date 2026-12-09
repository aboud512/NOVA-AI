//! NOVA AI — the autodiff training core (Phase 7, unit P7-W2).
//!
//! # What this crate is — and is not
//!
//! A hand-built, hand-verified reverse-mode differentiation of **exactly
//! one architecture**: the §4-shaped decoder-only Transformer (id `2`) of
//! the NOVA fixture — hidden 64 · 4 pre-norm blocks · 4 attention heads ·
//! 2 key/value heads (GQA) · head dimension 16 · FFN width 256 · vocabulary
//! 262 · tied embeddings · RoPE (θ = 10000) · RMSNorm (eps = 1e-6) ·
//! SwiGLU — loaded from the fixture bytes, **not re-initialised**.
//!
//! The weights start from the fixture's pseudo-random seed (20260813). No
//! training result produced here is a model, a capability or a claim of any
//! kind. The corpus is a path sample committed in-tree (`docs/fixtures/`,
//! P7-W1). **There is no AUTODIFF framework, no tape, no PyTorch, no NumPy.**
//!
//! # Design
//!
//! * [`ops`] — primitive tensor operations and their local derivatives,
//!   mirroring `nova-tensor` (each primitive is executed through the same
//!   kernels the §4 forward path uses, or transcribed scalar-wise with the
//!   same operation order);
//! * [`backward`] — the chain rule, written out by hand for the §4 graph;
//!   no dynamic dispatch, no generic tape;
//! * [`loss`] — cross-entropy through log-sum-exp;
//! * [`train`] — corpus encoding, non-overlapping next-token windows,
//!   Adam and the fixed-seed training loop.
//!
//! Gradients are verified against central finite differences in the test
//! suite (`tests/training.rs`).
//!
//! # Honesty
//!
//! This crate computes derivatives and applies them. It does **not**
//! implement, claim or imply any model capability, language understanding,
//! or any 1B/4 GB target achievement. The research target remains a research
//! target — unproven and unclaimed. No measurement is published anywhere.

#![forbid(unsafe_code)]

pub mod backward;
pub mod budget_plan;
pub mod checkpoint;
pub mod loss;
pub mod ops;
pub mod train;

pub use budget_plan::{TrainingBudget, plan_budget_for, plan_budget_for_with, preflight_reserve};
pub use checkpoint::{Checkpoint, CheckpointInput, load_checkpoint, save_checkpoint};
pub use train::{TrainConfig, TrainParams, TrainReport, forward_logits, load_encoded_corpus, load_params, resume_training, train, train_resumed, train_with_plan};
