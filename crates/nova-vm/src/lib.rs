//! The NOVA IR semantic reference interpreter (Phase 2, unit P-W4).
//!
//! `nova-vm` is the executable specification of the NOVA IR's semantics —
//! the Semantic Reference of `ROADMAP.md` Phase 2 and the differential-
//! testing oracle of ADR-0025. It is **not** an engine, a kernel suite, a
//! JIT, a scheduler or a runtime; it never maps memory, never loads an
//! external artefact and never executes machine code.
//!
//! # What it does
//!
//! * executes the module's `entry` function, in region order, over small
//!   in-memory values;
//! * binds parameters to zero-valued values of their declared types (there
//!   is no input channel — this is an oracle);
//! * executes `tensor_graph` regions straight-line, `control_region` and
//!   `train_loop` as bounded loops (`bound` iterations, op budget charged
//!   per operation), `orchestration` stage lists in order, `data_source`
//!   regions as inert declarations (nothing is read) and `safepoint`
//!   regions as no-op markers;
//! * reductions use the fixed `deterministic` binary tree; the random
//!   stream is splitmix64 seeded from the module's first `seed` resource;
//! * produces an [`ExecutionReport`]: step count, regions and operations
//!   executed, the errors (always empty on success), the result tensors
//!   and the [`trace`] event list;
//! * can attach the module's provenance records to trace events (opt-in
//!   via [`ExecutionOptions`] — execution semantics are unchanged by it);
//! * renders the report as canonical bytes (nova-canonical) — the same
//!   module always produces the same bytes.
//!
//! # What it deliberately does not do
//!
//! * no engines, no kernels, no SIMD, no dispatch tier (Phase 5+);
//! * no f16/bf16/f64 tensor storage (`NOVA2006`);
//! * no symbolic or dynamic-rank shapes (`NOVA5021`);
//! * no `quant.*`, `norm.*`, `attn.*`, `matmul.*`, … — anything outside
//!   the implemented set is rejected with `NOVA5010`;
//! * no persistence: no `.nir` file is created and no file IO happens
//!   anywhere in this crate;
//! * no clock, no thread spawn, no environment lookup, no `unsafe`.
//!
//! # Scope cuts, honestly
//!
//! The module model carries no SSA wiring — `operands` and `results` are
//! *type ids* — so operand values are resolved as the most recent produced
//! value of the operand's type id (see [`exec`]). `reduce.*` reduces over
//! all elements; `shape.slice` is the leading box of the declared result
//! shape; `shape.transpose` reverses the axes; `shape.concat` infers the
//! axis from the first axis where the inputs differ; `cmp.*` produce
//! `0.0`/`1.0` in `f32`; activations compute on `f32` lanes only. All of
//! this is documented in the module docs of [`exec`] and [`ops`].
//!
//! Integer lanes compute in `i64`, are range-checked to the declared
//! element on store (`NOVA2002`, never wrapped), and are exact only up to
//! 2²⁴ in `f32` storage. Non-finite float results trap (`NOVA7011`).

#![forbid(unsafe_code)]
#![deny(missing_debug_implementations)]

pub mod exec;
pub mod ops;
pub mod trace;

pub use exec::{
    execute_entry, execute_entry_with_options, Buffer, ExecutionOptions, ExecutionReport,
    ScalarValue, Tensor, Value, MAX_BUFFER_BYTES, MAX_TENSOR_ELEMENTS,
};
pub use trace::{Trace, TraceEvent};
