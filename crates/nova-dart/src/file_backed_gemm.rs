//! C-2 — File-Backed GEMM Prototype for NOVA-DART.
//!
//! Computes C = A * W using progressive weights with file-backed residual
//! loading, extending the GEMV prototype to multiple activation rows.
//!
//!   C_base = A * W_base    (INT8 base, F32 accumulation)
//!   C      = C_base + sum of selected residual tile contributions
//!
//! Error budget is enforced across ALL input rows.

use std::collections::HashSet;
use std::time::Instant;

use crate::budget::{AccuracyBudget, BudgetStatus};
use crate::cache_adapter::{CacheOpResult, ResidualCacheAdapter};
use crate::error::DartError;
use crate::file_store::ResidualFileStore;
use crate::prefetch_adapter::ResidualPrefetchAdapter;
use crate::representation::ProgressiveWeights;
use crate::selector::AdaptiveSelector;
use crate::tile::TileMetadata;
use crate::error_estimator::ErrorEstimator;
use nova_mem::cache::TileKey;
use nova_tensor::dispatch::Policy;
use nova_tensor::int8_simd::dispatch_int8_sym_gemm_f32;
use nova_tensor::residual_simd::{apply_residual_gemv, ResidualPolicy};

/// Result of a file-backed DART GEMM computation.
#[derive(Debug, Clone)]
pub struct FileBackedGemmResult {
    /// Output matrix, [m, n] row-major.
    pub c: Vec<f32>,
    /// Base-only output (INT8 base, no residual), [m, n] row-major.
    pub c_base: Vec<f32>,
    /// Which tiles were selected and loaded.
    pub selected_tile_ids: Vec<u64>,
    /// Final estimated error bound per output element, [m, n] row-major.
    pub estimated_error: Vec<Vec<f32>>,
    /// Budget status after selection.
    pub budget_status: BudgetStatus,
    /// Memory accounting.
    pub memory: crate::budget_tracker::DartMemoryAccounting,
    /// File I/O accounting.
    pub file_io: crate::file_backed_gemv::FileIOAccounting,
    /// Prefetch effectiveness.
    pub prefetch: crate::prefetch_adapter::PrefetchEffectiveness,
}

/// Compute C = A * W using NOVA-DART with file-backed residual loading.
///
/// # Steps
/// 1. Compute base GEMM: C_base = A * W_base (INT8, F32 accumulation).
/// 2. Estimate error per tile from activations (all rows) + metadata.
/// 3. Select tiles greedily within the accuracy/memory budget.
/// 4. For each selected tile:
///    a. Check cache (WeightTileCache via adapter).
///    b. If miss, read from file store.
///    c. Insert into cache, pin, apply residual.
/// 5. Unpin all tiles after computation.
/// 6. Compute final error bound for skipped tiles across all rows.
/// 7. Return result with full accounting.
///
/// # Errors
///
/// * [`DartError::BufferTooSmall`] — input buffer too small.
/// * [`DartError::DimensionOverflow`] — dimension product overflows.
/// * [`DartError::InvalidTileMetadata`] — tile metadata inconsistent.
/// * [`DartError::ChecksumMismatch`] — tile payload checksum mismatch.
/// * [`DartError::MemoryBudgetExceeded`] — memory budget exceeded.
pub fn nova_dart_file_gemm_f32(
    a: &[f32],                              // activations, [m, k] row-major
    weights: &ProgressiveWeights,
    tiles: &[TileMetadata],
    store: &mut ResidualFileStore,
    cache_adapter: &mut ResidualCacheAdapter,
    prefetch_adapter: Option<&mut ResidualPrefetchAdapter>,
    budget: &AccuracyBudget,
) -> Result<FileBackedGemmResult, DartError> {
    let k = weights.k;
    let n = weights.n;

    if k == 0 {
        let m = if a.is_empty() { 0 } else { 1 };
        let out_len = m * n;
        return Ok(FileBackedGemmResult {
            c: vec![0.0f32; out_len],
            c_base: vec![0.0f32; out_len],
            selected_tile_ids: Vec::new(),
            estimated_error: vec![vec![0.0f32; n]; m],
            budget_status: BudgetStatus::Met,
            memory: crate::budget_tracker::DartMemoryAccounting::default(),
            file_io: crate::file_backed_gemv::FileIOAccounting::default(),
            prefetch: crate::prefetch_adapter::PrefetchEffectiveness::default(),
        });
    }

    let m = a.len() / k;

    if a.len() != m * k {
        return Err(DartError::BufferTooSmall);
    }

    // Validate tile metadata.
    for tile in tiles {
        if tile.k_end > k || tile.n_end > n || tile.k_start >= tile.k_end || tile.n_start >= tile.n_end {
            return Err(DartError::InvalidTileMetadata);
        }
        if tile.precision_bits != 16 {
            return Err(DartError::InvalidTileMetadata);
        }
    }

    // --- Step 1: Base GEMM (INT8 base, F32 accumulation) ---
    let mut c_base = vec![0.0f32; m * n];
    dispatch_int8_sym_gemm_f32(
        a,
        &weights.base_i8,
        &weights.base_scale,
        &mut c_base,
        m,
        k,
        n,
        Policy::Auto,
    )
    .map_err(|e| match e {
        nova_tensor::int8_scalar::ScalarInt8SymError::DimensionOverflow => DartError::DimensionOverflow,
        nova_tensor::int8_scalar::ScalarInt8SymError::BufferTooSmall => DartError::BufferTooSmall,
        nova_tensor::int8_scalar::ScalarInt8SymError::BadScale => DartError::BadScale,
        nova_tensor::int8_scalar::ScalarInt8SymError::Unavailable => DartError::InvalidTileMetadata,
    })?;

    // --- Step 2: Error estimation per tile across all rows ---
    let select_started = crate::profile::enabled().then(Instant::now);
    let estimator = ErrorEstimator::new(k, n);
    let mut estimates = Vec::with_capacity(tiles.len());
    for tile in tiles {
        // Conservative: max per-output bound across all rows.
        let mut per_output_max = vec![0.0f32; n];
        for i in 0..m {
            let row_start = i * k;
            let row_activations = &a[row_start..row_start + k];
            let est = estimator.estimate_tile_error_metadata_only(row_activations, tile);
            for j in 0..n {
                if est.per_output_bound[j] > per_output_max[j] {
                    per_output_max[j] = est.per_output_bound[j];
                }
            }
        }
        let total_bound: f32 = per_output_max.iter().sum();
        let max_per_output_bound = per_output_max.iter().cloned().fold(0.0f32, f32::max);
        estimates.push(crate::error_estimator::TileErrorEstimate {
            tile_id: tile.tile_id,
            per_output_bound: per_output_max,
            total_bound,
            max_per_output_bound,
        });
    }

    // --- Step 3: Build candidates and select tiles ---
    let candidates = crate::selector::build_candidates(&estimates, tiles)?;
    let selector = AdaptiveSelector::new(budget.max_residual_bytes);

    let total_error_bound: f32 = estimates.iter().map(|e| e.total_bound).sum();
    let (selection, budget_met) = selector
        .select_with_accuracy_budget(&candidates, total_error_bound, budget.max_abs_error)?;

    if let Some(started) = select_started {
        crate::profile::add_select(started.elapsed().as_nanos() as u64);
    }
    let budget_status = if budget_met { BudgetStatus::Met } else { BudgetStatus::Unmet };

    // --- Step 4: Apply selected residual tiles (file-backed loading) ---
    let mut c = c_base.clone();
    let mut selected_tile_ids = Vec::new();
    let mut tiles_loaded = 0u64;
    let mut tiles_cached = 0u64;
    let mut tiles_skipped = 0u64;

    // PE-01 (GEMM): the tile loop can return early (read failure, residual
    // application failure, BufferTooSmall, ...). Running it inside a closure
    // guarantees that every exit path reaches the single `unpin_all` below.
    let loop_result: Result<(), DartError> = (|| {
        for tile in tiles {
            if !selection.selected.contains(&tile.tile_id) {
                tiles_skipped += 1;
                continue;
            }

        let key = TileKey {
            model_fingerprint: 0,
            tensor_id: tile.tensor_id,
            tile_offset: tile.tile_id,
        };

        let (load_result, payload_bytes) = match cache_adapter.get_or_load_payload(key, 1, || {
            let payload_u16 = store.read_tile(tile.tile_id)?;
            let mut out = Vec::with_capacity(payload_u16.len() * 2);
            for v in payload_u16 {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }) {
            Ok(value) => value,
            Err(DartError::MemoryBudgetExceeded) => {
                tiles_skipped += 1;
                continue;
            }
            Err(error) => return Err(error),
        };
        let convert_started = crate::profile::enabled().then(Instant::now);
        let decoded: Vec<u8> = match payload_bytes {
            Some(bytes) => bytes,
            None => {
                let payload_u16 = store.read_tile(tile.tile_id)?;
                let mut out = Vec::with_capacity(payload_u16.len() * 2);
                for v in payload_u16 {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out
            }
        };
        if let Some(started) = convert_started {
            crate::profile::add_convert(started.elapsed().as_nanos() as u64);
        }

        match load_result {
            CacheOpResult::Hit { .. } => {
                tiles_cached += 1;
                tiles_loaded += 1;
                let apply_started = crate::profile::enabled().then(Instant::now);
                for i in 0..m {
                    apply_residual_gemv(
                        &mut c[i * n..i * n + n],
                        &decoded,
                        &a[i * k..i * k + k],
                        tile.k_start,
                        tile.k_end,
                        tile.n_start,
                        tile.n_end,
                        n,
                        ResidualPolicy::Auto,
                    )
                    .map_err(|_| DartError::BufferTooSmall)?;
                }
                if let Some(started) = apply_started {
                    crate::profile::add_apply(started.elapsed().as_nanos() as u64);
                }
                selected_tile_ids.push(tile.tile_id);
            }
            CacheOpResult::Loaded { .. } => {
                tiles_loaded += 1;
                let apply_started = crate::profile::enabled().then(Instant::now);
                for i in 0..m {
                    apply_residual_gemv(
                        &mut c[i * n..i * n + n],
                        &decoded,
                        &a[i * k..i * k + k],
                        tile.k_start,
                        tile.k_end,
                        tile.n_start,
                        tile.n_end,
                        n,
                        ResidualPolicy::Auto,
                    )
                    .map_err(|_| DartError::BufferTooSmall)?;
                }
                if let Some(started) = apply_started {
                    crate::profile::add_apply(started.elapsed().as_nanos() as u64);
                }
                selected_tile_ids.push(tile.tile_id);
            }
            CacheOpResult::AlreadyPinned { .. } => {
                // Tile already pinned from a previous step; skip.
                tiles_cached += 1;
            }
        }
        }
        Ok(())
    })();

    // --- Step 5: Unpin all tiles ---
    cache_adapter.unpin_all();

    loop_result?;

    // --- Step 6: Final error bound (skipped tiles only, per row) ---
    let selected_ids: HashSet<u64> = selected_tile_ids.iter().copied().collect();
    let estimated_error: Vec<Vec<f32>> = (0..m)
        .map(|_| {
            estimator.combine_bounds(&estimates, &selected_ids)
        })
        .collect();

    // --- Accounting ---
    let file_bytes_read = store.bytes_read();
    let file_read_ops = store.read_ops();

    let memory = crate::budget_tracker::DartMemoryAccounting {
        base_resident_bytes: weights.base_bytes() as u64,
        residual_cache_bytes: cache_adapter.resident_bytes(),
        metadata_bytes: (tiles.len() * std::mem::size_of::<TileMetadata>()) as u64,
        temporary_bytes: 0,
        reserved_bytes: 0,
        released_bytes: 0,
        peak_reserved_bytes: 0,
    };

    let file_io = crate::file_backed_gemv::FileIOAccounting {
        bytes_read: file_bytes_read,
        read_ops: file_read_ops,
        tiles_loaded,
        tiles_cached,
        tiles_skipped,
    };

    let prefetch = prefetch_adapter
        .map(|p| p.stats().clone())
        .unwrap_or_default();

    Ok(FileBackedGemmResult {
        c,
        c_base,
        selected_tile_ids,
        estimated_error,
        budget_status,
        memory,
        file_io,
        prefetch,
    })
}
