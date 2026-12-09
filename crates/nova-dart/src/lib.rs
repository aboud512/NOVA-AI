//! C-2 — NOVA-DART: Dynamic Accuracy-guided Residual Tiling.
//!
//! A research prototype for progressive weight representation in the NOVA-AI
//! inference engine. C-2 extends C-1 with file-backed residual loading:
//! residual tiles are stored on disk and read on demand via
//! [`StreamingTensorReader`](crate::nova_mem::streaming::StreamingTensorReader),
//! cached through [`WeightTileCache`](crate::nova_mem::cache::WeightTileCache),
//! and optionally prefetched via [`PrefetchPlanner`](crate::nova_runtime::prefetch::PrefetchPlanner).
//!
//! # The model
//!
//! \[ W = W_{\text{base}} + R \]
//!
//! where:
//! - \(W\): original F32 weights.
//! - \(W_{\text{base}}\): INT8-symmetric quantised base, dequantised to F32
//!   as \(W_{\text{base}} = Q \times S\).
//! - \(R\): residual, stored as F16 bit patterns, \(R = W - W_{\text{base}}\).
//!
//! The F16 residual is lossy: `Base + F16 Residual != Original F32`
//! bitwise in general. The prototype measures this difference explicitly.
//!
//! # Components
//!
//! * [`representation::ProgressiveWeights`] — base + residual storage.
//! * [`file_store::ResidualFileStore`] — file-backed residual tile store (C-2).
//! * [`cache_adapter::ResidualCacheAdapter`] — WeightTileCache adapter (C-2).
//! * [`prefetch_adapter::ResidualPrefetchAdapter`] — PrefetchPlanner adapter (C-2).
//! * [`budget_tracker::DartBudgetTracker`] — memory budget tracker (C-2).
//! * [`tile::TileMetadata`] — per-tile metadata for error estimation.
//! * [`error_estimator::ErrorEstimator`] — conservative activation-weighted
//!   error bounds.
//! * [`selector::AdaptiveSelector`] — greedy tile selection.
//! * [`budget::AccuracyBudget`] — error and memory budgets.
//! * [`gemv::nova_dart_gemv_f32`] — C-1 GEMV prototype (in-memory).
//! * [`gemm::nova_dart_gemm_f32`] — C-1 GEMM prototype (in-memory).
//! * [`file_backed_gemv::nova_dart_file_gemv_f32`] — C-2 file-backed GEMV.
//! * [`file_backed_gemm::nova_dart_file_gemm_f32`] — C-2 file-backed GEMM.
//!
//! # Safety
//!
//! No `unsafe`. No `libc`. No external crate beyond workspace path
//! dependencies.

#![forbid(unsafe_code)]

pub mod budget;
pub mod budget_tracker;
pub mod cache_adapter;
pub mod error;
pub mod error_estimator;
pub mod file_backed_gemm;
pub mod file_backed_gemv;
pub mod file_store;
pub mod gemm;
pub mod gemv;
pub mod prefetch_adapter;
pub mod profile;
pub mod quant_prototype;
#[cfg(feature = "dart-int8-experimental")]
pub mod experimental_format;
pub mod representation;
pub mod selector;
pub mod tile;
pub mod writer;

pub use budget::{AccuracyBudget, BudgetStatus};
pub use budget_tracker::{DartBudgetTracker, DartMemoryAccounting};
pub use cache_adapter::{CacheOpResult, ResidualCacheAdapter};
pub use error::DartError;
pub use error_estimator::{ErrorEstimator, TileErrorEstimate};
pub use file_backed_gemm::FileBackedGemmResult;
pub use file_store::{dart_io_reset, dart_io_snapshot, DartIoSnapshot, SharedResidualIndex};
pub use nova_tensor::int8_scalar::{scalar_int8_sym_gemv_f32, scalar_int8_sym_gemm_f32};
