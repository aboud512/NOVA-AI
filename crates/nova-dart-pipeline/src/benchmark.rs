//! C-3 — Benchmarking for NOVA-DART Pipeline.
//!
//! Compares execution modes:
//!   * F32 Baseline (direct F32 GEMV/GEMM)
//!   * INT8 Base Only
//!   * NOVA-DART Partial Residual
//!   * NOVA-DART Full Residual
//!
//! Measures execution time, logical I/O bytes, residual bytes, cache hit rate,
//! peak working set, RMSE, cosine similarity, and accuracy budget status.

use nova_dart::tile::TileMetadata;
use nova_dart::budget::{AccuracyBudget, BudgetStatus};
use nova_dart::error::DartError;
use nova_dart::cache_adapter::ResidualCacheAdapter;
use nova_dart::file_store::ResidualFileStore;
use nova_dart::prefetch_adapter::ResidualPrefetchAdapter;
use nova_dart::{scalar_int8_sym_gemv_f32, scalar_int8_sym_gemm_f32};
use nova_budget::ResourceEnvelope;
use nova_mem::ResidencyLedger;
use nova_events::EventStream;
use std::time::Instant;

/// Benchmark execution mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchmarkMode {
    /// Direct F32 GEMV/GEMM (baseline).
    F32Baseline,
    /// INT8 base weights only (no residual).
    Int8BaseOnly,
    /// NOVA-DART base + partial residual (adaptive selection).
    DartPartialResidual,
    /// NOVA-DART base + full residual (all tiles).
    DartFullResidual,
}

/// Result of a single benchmark run.
#[derive(Debug, Clone)]
pub struct BenchmarkResult {
    /// Execution mode.
    pub mode: BenchmarkMode,
    /// Execution time in microseconds.
    pub elapsed_us: u64,
    /// Total file read bytes (logical I/O).
    pub file_read_bytes: u64,
    /// Total residual bytes loaded.
    pub residual_bytes_loaded: u64,
    /// Cache hit rate (0.0 to 1.0).
    pub cache_hit_rate: f64,
    /// Peak working set in bytes.
    pub peak_working_set: u64,
    /// RMSE vs F32 baseline.
    pub rmse: f64,
    /// Cosine similarity vs F32 baseline.
    pub cosine_similarity: f64,
    /// Maximum absolute error vs F32 baseline.
    pub max_abs_error: f64,
    /// Accuracy budget status.
    pub budget_status: BudgetStatus,
    /// Number of layers executed.
    pub layer_count: usize,
    /// Total output elements.
    pub output_elements: usize,
}

/// Comparison result between two modes.
#[derive(Debug, Clone)]
pub struct ComparisonResult {
    /// Baseline mode.
    pub baseline: BenchmarkMode,
    /// Compared mode.
    pub compared: BenchmarkMode,
    /// Baseline result.
    pub baseline_result: BenchmarkResult,
    /// Compared result.
    pub compared_result: BenchmarkResult,
    /// Speedup factor (baseline_time / compared_time).
    pub speedup: f64,
    /// RMSE improvement factor (baseline_rmse / compared_rmse).
    pub rmse_improvement: f64,
    /// Bytes saved (baseline_bytes - compared_bytes).
    pub bytes_saved: u64,
}

/// Compute F32 baseline GEMV/GEMM directly.
fn compute_f32_baseline(
    activations: &[f32],
    weights: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    let mut output = vec![0.0f32; m * n];
    if m == 1 {
        // GEMV
        for j in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += activations[kk] * weights[kk * n + j];
            }
            output[j] = acc;
        }
    } else {
        // GEMM
        for i in 0..m {
            let row_start = i * k;
            let out_start = i * n;
            for j in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += activations[row_start + kk] * weights[kk * n + j];
                }
                output[out_start + j] = acc;
            }
        }
    }
    output
}

/// Compute RMSE between two vectors.
fn rmse(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for i in 0..a.len() {
        let diff = (a[i] - b[i]) as f64;
        sum += diff * diff;
    }
    (sum / a.len() as f64).sqrt()
}

/// Compute cosine similarity between two vectors.
fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for i in 0..a.len() {
        dot += a[i] as f64 * b[i] as f64;
        norm_a += a[i] as f64 * a[i] as f64;
        norm_b += b[i] as f64 * b[i] as f64;
    }
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a.sqrt() * norm_b.sqrt())
}

/// Compute maximum absolute error between two vectors.
fn max_abs_error(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() {
        return 0.0;
    }
    let mut max_err = 0.0f64;
    for i in 0..a.len() {
        let err = (a[i] - b[i]).abs() as f64;
        if err > max_err {
            max_err = err;
        }
    }
    max_err
}

/// Run a single benchmark comparison across all modes.
///
/// Runs each mode on the same weights and activations, comparing results
/// against the F32 baseline.
pub fn run_benchmark(
    layer_config: &crate::layer::LayerConfig,
    weights: &[f32],
    activations: &[f32],
    tiles: &[TileMetadata],
    residual_file: Option<&std::path::Path>,
) -> Result<Vec<BenchmarkResult>, DartError> {
    let k = layer_config.k;
    let n = layer_config.n;
    let m = activations.len() / k;

    if activations.len() != m * k {
        return Err(DartError::BufferTooSmall);
    }

    let mut results = Vec::with_capacity(4);

    // --- Mode 1: F32 Baseline ---
    let start = Instant::now();
    let f32_output = compute_f32_baseline(activations, weights, m, k, n);
    let f32_elapsed = start.elapsed().as_micros() as u64;

    results.push(BenchmarkResult {
        mode: BenchmarkMode::F32Baseline,
        elapsed_us: f32_elapsed,
        file_read_bytes: 0,
        residual_bytes_loaded: 0,
        cache_hit_rate: 1.0, // No file I/O, all in memory
        peak_working_set: (m * k * 4 + k * n * 4) as u64,
        rmse: 0.0,
        cosine_similarity: 1.0,
        max_abs_error: 0.0,
        budget_status: BudgetStatus::Met,
        layer_count: 1,
        output_elements: m * n,
    });

    // --- Mode 2: INT8 Base Only ---
    let pw = nova_dart::representation::ProgressiveWeights::base_only(weights, k, n)?;
    let mut envelope = ResourceEnvelope::new();
    envelope = envelope
        .with_limit(nova_budget::BudgetLevel::Session, 1 << 30)
        .with_limit(nova_budget::BudgetLevel::Model, 1 << 30)
        .with_limit(nova_budget::BudgetLevel::Operation, 1 << 30);
    let ledger = ResidencyLedger::new(&envelope, Default::default());
    let events = EventStream::new("test");
    let _adapter = ResidualCacheAdapter::new(0xCAFEBABE, ledger, events);

    let start = Instant::now();
    let mut base_output = vec![0.0f32; m * n];
    if m == 1 {
        scalar_int8_sym_gemv_f32(
            activations,
            &pw.base_i8,
            &pw.base_scale,
            &mut base_output,
            k,
            n,
        ).map_err(|e| match e {
            nova_tensor::int8_scalar::ScalarInt8SymError::DimensionOverflow => DartError::DimensionOverflow,
            nova_tensor::int8_scalar::ScalarInt8SymError::BufferTooSmall => DartError::BufferTooSmall,
            nova_tensor::int8_scalar::ScalarInt8SymError::BadScale => DartError::BadScale,
            nova_tensor::int8_scalar::ScalarInt8SymError::Unavailable => DartError::InvalidTileMetadata,
        })?;
    } else {
        scalar_int8_sym_gemm_f32(
            activations,
            &pw.base_i8,
            &pw.base_scale,
            &mut base_output,
            m,
            k,
            n,
        ).map_err(|e| match e {
            nova_tensor::int8_scalar::ScalarInt8SymError::DimensionOverflow => DartError::DimensionOverflow,
            nova_tensor::int8_scalar::ScalarInt8SymError::BufferTooSmall => DartError::BufferTooSmall,
            nova_tensor::int8_scalar::ScalarInt8SymError::BadScale => DartError::BadScale,
            nova_tensor::int8_scalar::ScalarInt8SymError::Unavailable => DartError::InvalidTileMetadata,
        })?;
    }
    let base_elapsed = start.elapsed().as_micros() as u64;

    results.push(BenchmarkResult {
        mode: BenchmarkMode::Int8BaseOnly,
        elapsed_us: base_elapsed,
        file_read_bytes: 0,
        residual_bytes_loaded: 0,
        cache_hit_rate: 1.0,
        peak_working_set: pw.base_bytes() as u64,
        rmse: rmse(&f32_output, &base_output) as f64,
        cosine_similarity: cosine_similarity(&f32_output, &base_output),
        max_abs_error: max_abs_error(&f32_output, &base_output),
        budget_status: BudgetStatus::Met,
        layer_count: 1,
        output_elements: m * n,
    });

    // --- Mode 3: NOVA-DART Partial Residual ---
    if let Some(file_path) = residual_file {
        let mut store = ResidualFileStore::open(file_path)?;
        let mut env2 = ResourceEnvelope::new();
        env2 = env2
            .with_limit(nova_budget::BudgetLevel::Session, 1 << 30)
            .with_limit(nova_budget::BudgetLevel::Model, 1 << 30)
            .with_limit(nova_budget::BudgetLevel::Operation, 1 << 30);
        let ledger2 = ResidencyLedger::new(&env2, Default::default());
        let events2 = EventStream::new("test");
        let mut adapter2 = ResidualCacheAdapter::new(0xCAFEBABE, ledger2, events2);
        let mut prefetch = ResidualPrefetchAdapter::new();

        let budget = AccuracyBudget::new(100.0, 10000);

        let start = Instant::now();
        let result = nova_dart::file_backed_gemv::nova_dart_file_gemv_f32(
            activations,
            &pw,
            tiles,
            &mut store,
            &mut adapter2,
            Some(&mut prefetch),
            &budget,
        )?;
        let dart_elapsed = start.elapsed().as_micros() as u64;

        results.push(BenchmarkResult {
            mode: BenchmarkMode::DartPartialResidual,
            elapsed_us: dart_elapsed,
            file_read_bytes: result.file_io.bytes_read,
            residual_bytes_loaded: result.file_io.tiles_loaded * 8, // approximate per tile
            cache_hit_rate: if result.file_io.tiles_loaded + result.file_io.tiles_cached > 0 {
                result.file_io.tiles_cached as f64 / (result.file_io.tiles_loaded + result.file_io.tiles_cached) as f64
            } else {
                1.0
            },
            peak_working_set: result.memory.peak_reserved_bytes,
            rmse: rmse(&f32_output, &result.y) as f64,
            cosine_similarity: cosine_similarity(&f32_output, &result.y),
            max_abs_error: max_abs_error(&f32_output, &result.y),
            budget_status: result.budget_status,
            layer_count: 1,
            output_elements: m * n,
        });
    }

    // --- Mode 4: NOVA-DART Full Residual ---
    if let Some(file_path) = residual_file {
        let mut store = ResidualFileStore::open(file_path)?;
        let mut env3 = ResourceEnvelope::new();
        env3 = env3
            .with_limit(nova_budget::BudgetLevel::Session, 1 << 30)
            .with_limit(nova_budget::BudgetLevel::Model, 1 << 30)
            .with_limit(nova_budget::BudgetLevel::Operation, 1 << 30);
        let ledger3 = ResidencyLedger::new(&env3, Default::default());
        let events3 = EventStream::new("test");
        let mut adapter3 = ResidualCacheAdapter::new(0xCAFEBABE, ledger3, events3);
        let mut prefetch3 = ResidualPrefetchAdapter::new();

        let budget_full = AccuracyBudget::new(0.001, 100000); // Large budget to select all tiles

        let start = Instant::now();
        let result_full = nova_dart::file_backed_gemv::nova_dart_file_gemv_f32(
            activations,
            &pw,
            tiles,
            &mut store,
            &mut adapter3,
            Some(&mut prefetch3),
            &budget_full,
        )?;
        let dart_full_elapsed = start.elapsed().as_micros() as u64;

        results.push(BenchmarkResult {
            mode: BenchmarkMode::DartFullResidual,
            elapsed_us: dart_full_elapsed,
            file_read_bytes: result_full.file_io.bytes_read,
            residual_bytes_loaded: result_full.file_io.tiles_loaded * 8,
            cache_hit_rate: if result_full.file_io.tiles_loaded + result_full.file_io.tiles_cached > 0 {
                result_full.file_io.tiles_cached as f64 / (result_full.file_io.tiles_loaded + result_full.file_io.tiles_cached) as f64
            } else {
                1.0
            },
            peak_working_set: result_full.memory.peak_reserved_bytes,
            rmse: rmse(&f32_output, &result_full.y) as f64,
            cosine_similarity: cosine_similarity(&f32_output, &result_full.y),
            max_abs_error: max_abs_error(&f32_output, &result_full.y),
            budget_status: result_full.budget_status,
            layer_count: 1,
            output_elements: m * n,
        });
    }

    Ok(results)
}

/// Compare two benchmark results.
pub fn compare_results(
    baseline: &BenchmarkResult,
    compared: &BenchmarkResult,
) -> ComparisonResult {
    let speedup = if compared.elapsed_us > 0 {
        baseline.elapsed_us as f64 / compared.elapsed_us as f64
    } else {
        0.0
    };
    let rmse_improvement = if compared.rmse > 0.0 {
        baseline.rmse / compared.rmse
    } else {
        0.0
    };
    let bytes_saved = baseline.file_read_bytes.saturating_sub(compared.file_read_bytes);

    ComparisonResult {
        baseline: baseline.mode,
        compared: compared.mode,
        baseline_result: baseline.clone(),
        compared_result: compared.clone(),
        speedup,
        rmse_improvement,
        bytes_saved,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_baseline_rmse_zero() {
        let weights: Vec<f32> = (0..16).map(|i| (i as f32) * 0.5).collect();
        let activations: Vec<f32> = (0..4).map(|i| (i as f32) * 0.25).collect();
        let output = compute_f32_baseline(&activations, &weights, 1, 4, 4);
        assert_eq!(output.len(), 4);
        assert_eq!(rmse(&output, &output), 0.0);
        assert_eq!(cosine_similarity(&output, &output), 1.0);
        assert_eq!(max_abs_error(&output, &output), 0.0);
    }

    #[test]
    fn cosine_similarity_identical() {
        let a: Vec<f32> = vec![1.0, 2.0, 3.0];
        let b: Vec<f32> = vec![1.0, 2.0, 3.0];
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cosine_similarity_orthogonal() {
        let a: Vec<f32> = vec![1.0, 0.0];
        let b: Vec<f32> = vec![0.0, 1.0];
        assert!(cosine_similarity(&a, &b).abs() < 1e-6);
    }

    #[test]
    fn compare_results_speedup() {
        let baseline = BenchmarkResult {
            mode: BenchmarkMode::F32Baseline,
            elapsed_us: 100,
            ..Default::default()
        };
        let compared = BenchmarkResult {
            mode: BenchmarkMode::Int8BaseOnly,
            elapsed_us: 50,
            ..Default::default()
        };
        let comp = compare_results(&baseline, &compared);
        assert!((comp.speedup - 2.0).abs() < 0.001);
    }

    impl Default for BenchmarkResult {
        fn default() -> Self {
            Self {
                mode: BenchmarkMode::F32Baseline,
                elapsed_us: 0,
                file_read_bytes: 0,
                residual_bytes_loaded: 0,
                cache_hit_rate: 0.0,
                peak_working_set: 0,
                rmse: 0.0,
                cosine_similarity: 0.0,
                max_abs_error: 0.0,
                budget_status: BudgetStatus::Met,
                layer_count: 0,
                output_elements: 0,
            }
        }
    }
}
