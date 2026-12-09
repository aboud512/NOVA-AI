//! C-3 — NOVA-DART End-to-End Dense Execution Pipeline & Resource Validation.
//!
//! This crate extends C-1 (progressive weight representation) and C-2 (file-backed
//! residual runtime) into a complete end-to-end execution pipeline for dense
//! neural network layers. It orchestrates:
//!
//! * Progressive weight representation (INT8 base + F16 residual)
//! * Adaptive tile selection with activation-weighted error estimation
//! * File-backed residual loading via StreamingTensorReader (B-2)
//! * WeightTileCache integration (B-3) with pin/unpin protection
//! * Predictive prefetch evaluation (B-4)
//! * Memory budget management via ResidencyLedger + nova-budget (B-1)
//! * GEMV/GEMM execution across multiple layers
//!
//! # The model
//!
//! \[ W = W_{\text{base}} + R \]
//!
//! where \(W_{\text{base}}\) is INT8-symmetric quantised base and \(R\) is
//! F16-encoded residual. The pipeline executes multiple dense layers
//! sequentially, applying residual corrections at each layer to meet an
//! accuracy budget while minimising resident memory and file I/O.
//!
//! # Components
//!
//! * [`layer::DenseLayer`] — a single dense layer with weights, tiles, and activations
//! * [`pipeline::ExecutionController`] — orchestrates multi-layer execution
//! * [`pipeline::PipelineResult`] — per-layer results with full accounting
//! * [`benchmark::BenchmarkConfig`] / [`benchmark::run_benchmark`] — comparative benchmarking
//! * [`benchmark::ComparisonResult`] — side-by-side accuracy/resource comparison
//!
//! # Safety
//!
//! No `unsafe`. No `libc`. No external crate beyond workspace path
//! dependencies.

#![forbid(unsafe_code)]

pub mod layer;
pub mod pipeline;
pub mod benchmark;

pub use layer::{DenseLayer, LayerConfig};
pub use pipeline::{ExecutionController, PipelineResult, LayerExecutionResult};
pub use benchmark::{BenchmarkMode, ComparisonResult, run_benchmark};
