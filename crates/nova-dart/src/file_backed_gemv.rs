//! C-2 — File-Backed GEMV Prototype for NOVA-DART.
//!
//! Computes y = x * W using progressive weights with file-backed residual
//! loading:
//!   y_base = x * W_base    (INT8 base, F32 accumulation)
//!   y      = y_base + sum of selected residual tile contributions
//!
//! Residual tiles are loaded on demand from the file store, cached via
//! [`ResidualCacheAdapter`](crate::cache_adapter::ResidualCacheAdapter),
//! and released after use.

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
use nova_tensor::int8_simd::dispatch_int8_sym_gemv_f32;
use nova_tensor::residual_simd::{apply_residual_gemv, ResidualPolicy};

/// Result of a file-backed DART GEMV computation.
#[derive(Debug, Clone)]
pub struct FileBackedGemvResult {
    /// Output vector, length n.
    pub y: Vec<f32>,
    /// Base-only output (INT8 base, no residual), length n.
    pub y_base: Vec<f32>,
    /// Which tiles were selected and loaded.
    pub selected_tile_ids: Vec<u64>,
    /// Final estimated error bound per output (length n).
    pub estimated_error: Vec<f32>,
    /// Budget status after selection.
    pub budget_status: BudgetStatus,
    /// Memory accounting.
    pub memory: crate::budget_tracker::DartMemoryAccounting,
    /// File I/O accounting.
    pub file_io: FileIOAccounting,
    /// Prefetch effectiveness.
    pub prefetch: crate::prefetch_adapter::PrefetchEffectiveness,
}

/// File I/O accounting for a computation.
#[derive(Debug, Clone, Default)]
pub struct FileIOAccounting {
    /// Total bytes read from the residual file.
    pub bytes_read: u64,
    /// Number of tile read operations.
    pub read_ops: u64,
    /// Tiles loaded from file (cache misses).
    pub tiles_loaded: u64,
    /// Tiles served from cache (cache hits).
    pub tiles_cached: u64,
    /// Tiles skipped (not loaded due to budget).
    pub tiles_skipped: u64,
}

/// Compute y = x * W using NOVA-DART with file-backed residual loading.
///
/// # Steps
/// 1. Compute base GEMV: y_base = x * W_base (INT8, F32 accumulation).
/// 2. Estimate error per tile from activations + metadata.
/// 3. Select tiles greedily within the accuracy/memory budget.
/// 4. For each selected tile:
///    a. Check cache (WeightTileCache via adapter).
///    b. If miss, read from file store.
///    c. Insert into cache, pin, apply residual.
/// 5. Unpin all tiles after computation.
/// 6. Compute final error bound for skipped tiles.
/// 7. Return result with full accounting.
///
/// # Errors
///
/// * [`DartError::BufferTooSmall`] — input buffer too small.
/// * [`DartError::DimensionOverflow`] — dimension product overflows.
/// * [`DartError::InvalidTileMetadata`] — tile metadata inconsistent.
/// * [`DartError::ChecksumMismatch`] — tile payload checksum mismatch.
/// * [`DartError::MemoryBudgetExceeded`] — memory budget exceeded.
pub fn nova_dart_file_gemv_f32(
    x: &[f32],                              // activations, length k
    weights: &ProgressiveWeights,
    tiles: &[TileMetadata],
    store: &mut ResidualFileStore,
    cache_adapter: &mut ResidualCacheAdapter,
    mut prefetch_adapter: Option<&mut ResidualPrefetchAdapter>,
    budget: &AccuracyBudget,
) -> Result<FileBackedGemvResult, DartError> {
    let k = weights.k;
    let n = weights.n;

    if x.len() < k {
        return Err(DartError::BufferTooSmall);
    }

    let _expected = k.checked_mul(n).ok_or(DartError::DimensionOverflow)?;

    // Validate tile metadata.
    for tile in tiles {
        if tile.k_end > k || tile.n_end > n || tile.k_start >= tile.k_end || tile.n_start >= tile.n_end {
            return Err(DartError::InvalidTileMetadata);
        }
        if tile.precision_bits != 16 {
            return Err(DartError::InvalidTileMetadata);
        }
    }

    // --- Step 1: Base GEMV (INT8 base, F32 accumulation) ---
    let base_started = crate::profile::enabled().then(Instant::now);
    let mut y_base = vec![0.0f32; n];
    dispatch_int8_sym_gemv_f32(
        x,
        &weights.base_i8,
        &weights.base_scale,
        &mut y_base,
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

    if let Some(started) = base_started {
        crate::profile::add_base(started.elapsed().as_nanos() as u64);
    }

    // --- Step 2: Error estimation / selection ---
    let select_started = crate::profile::enabled().then(Instant::now);
    // C17: with the full-residual budget (negative max_abs_error) every tile
    // is selected by construction; skip estimation and candidate sorting.
    // This is selection-result identical, not a change to which tiles run.
    let estimator = ErrorEstimator::new(k, n);
    let mut estimates: Vec<crate::error_estimator::TileErrorEstimate> = Vec::new();
    let (selection, budget_met) = if budget.max_abs_error < 0.0 {
        // Full-residual budget: the selector would keep every tile, so
        // estimation/candidate sorting is provably redundant work.
        crate::profile::add_select_fast();
        let mut selected = std::collections::HashSet::with_capacity(tiles.len());
        for tile in tiles {
            selected.insert(tile.tile_id);
        }
        let total: usize = tiles.iter().map(|t| t.residual_size_bytes).sum();
        let selection = crate::selector::SelectionResult {
            selected,
            residual_bytes_used: total,
            residual_bytes_skipped: 0,
            tiles_selected: tiles.len(),
            tiles_total: tiles.len(),
        };
        (selection, true)
    } else {
        crate::profile::add_select_full();
        estimates.reserve(tiles.len());
        for tile in tiles {
            let est = estimator.estimate_tile_error_metadata_only(x, tile);
            estimates.push(est);
        }
        let candidates = crate::selector::build_candidates(&estimates, tiles)?;
        let selector = AdaptiveSelector::new(budget.max_residual_bytes);
        let total_error_bound: f32 = estimates.iter().map(|e| e.total_bound).sum();
        selector.select_with_accuracy_budget(&candidates, total_error_bound, budget.max_abs_error)?
    };

    if let Some(started) = select_started {
        crate::profile::add_select(started.elapsed().as_nanos() as u64);
    }
    let budget_status = if budget_met { BudgetStatus::Met } else { BudgetStatus::Unmet };

    // --- Step 4: Apply selected residual tiles (file-backed loading) ---
    let mut y = y_base.clone();
    let mut selected_tile_ids = Vec::new();
    let mut tiles_loaded = 0u64;
    let mut tiles_cached = 0u64;
    let mut tiles_skipped = 0u64;

    // Prefetch integration: register selected tiles for tracking.
    // The prefetch adapter tracks useful vs wasted prefetch rates externally.
    let prefetch_stats = if let Some(prefetch) = prefetch_adapter.as_mut() {
        let selected_ids: Vec<u64> = tiles
            .iter()
            .filter(|t| selection.selected.contains(&t.tile_id))
            .map(|t| t.tile_id)
            .collect();
        if !selected_ids.is_empty() {
            prefetch.register_prefetched(&selected_ids, 8); // approximate bytes per tile
        }
        prefetch.stats().clone()
    } else {
        crate::prefetch_adapter::PrefetchEffectiveness::default()
    };

    let traverse_started = crate::profile::enabled().then(Instant::now);
    // PE-01: the tile loop can return early (read failure, residual
    // application failure, ...). Running it inside a closure guarantees that
    // every exit path reaches the single `unpin_all` below.
    let loop_result: Result<(), DartError> = (|| {
        for tile in tiles {
        if !selection.selected.contains(&tile.tile_id) {
            tiles_skipped += 1;
            continue;
        }

        // tile_id is globally unique; k_start alone collided for tiles in
        // the same K row but different N columns, producing false cache
        // "AlreadyPinned" hits that silently skipped the residual.
        let key = TileKey {
            model_fingerprint: 0,
            tensor_id: tile.tensor_id,
            tile_offset: tile.tile_id,
        };

        // C15: opt-in fused INT8 path. When a typed INT8 payload is present,
        // consume codes+scales directly — no BF16 reconstruction buffer.
        #[cfg(feature = "dart-int8-fused-experimental")]
        if let Some(payload) = cache_adapter.get_int8(key) {
            let residual_started = crate::profile::enabled().then(Instant::now);
            nova_tensor::apply_int8_residual_gemv_f32_auto(
                &mut y,
                &payload.codes,
                &payload.scales,
                x,
                tile.k_start,
                tile.k_end,
                tile.n_start,
                tile.n_end,
                n,
                payload.block,
            )
            .map_err(|_| DartError::BufferTooSmall)?;
            if let Some(started) = residual_started {
                crate::profile::add_residual(started.elapsed().as_nanos() as u64);
            }
            cache_adapter.unpin_int8(key);
            crate::cache_adapter::FUSED_OPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            selected_tile_ids.push(tile.tile_id);
            tiles_loaded += 1;
            continue;
        }
        #[cfg(feature = "dart-int8-fused-experimental")]
        crate::cache_adapter::FALLBACK_OPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        // One read per tile: reuse the verified bytes already held by the
        // cache instead of re-reading the very same tile from disk.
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
                apply_tile_residual(&mut y, &decoded, x, tile)?;
                if let Some(started) = apply_started {
                    crate::profile::add_apply(started.elapsed().as_nanos() as u64);
                }
                selected_tile_ids.push(tile.tile_id);
            }
            CacheOpResult::Loaded { .. } => {
                tiles_loaded += 1;
                let apply_started = crate::profile::enabled().then(Instant::now);
                apply_tile_residual(&mut y, &decoded, x, tile)?;
                if let Some(started) = apply_started {
                    crate::profile::add_apply(started.elapsed().as_nanos() as u64);
                }
                selected_tile_ids.push(tile.tile_id);
            }
            CacheOpResult::AlreadyPinned { .. } => {
                tiles_cached += 1;
            }
        }
        }
        Ok(())
    })();
    if let Some(started) = traverse_started {
        crate::profile::add_traverse(started.elapsed().as_nanos() as u64);
    }

    // --- Step 5: Unpin all tiles ---
    cache_adapter.unpin_all();

    loop_result?;

    // --- Step 6: Final error bound (skipped tiles only) ---
    let selected_ids: HashSet<u64> = selected_tile_ids.iter().copied().collect();
    // Fast path selects every tile, so no tile contributes residual error.
    let estimated_error = if budget.max_abs_error < 0.0 {
        vec![0.0f32; n]
    } else {
        estimator.combine_bounds(&estimates, &selected_ids)
    };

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

    let file_io = FileIOAccounting {
        bytes_read: file_bytes_read,
        read_ops: file_read_ops,
        tiles_loaded,
        tiles_cached,
        tiles_skipped,
    };

    let prefetch = prefetch_stats;

    Ok(FileBackedGemvResult {
        y,
        y_base,
        selected_tile_ids,
        estimated_error,
        budget_status,
        memory,
        file_io,
        prefetch,
    })
}

/// Apply one tile's residual contribution to the output vector.
fn apply_tile_residual(
    y: &mut [f32],
    payload: &[u8],
    x: &[f32],
    tile: &TileMetadata,
) -> Result<(), DartError> {
    let k_len = tile.k_end - tile.k_start;
    let n_len = tile.n_end - tile.n_start;
    apply_residual_gemv(
        y,
        payload,
        x,
        tile.k_start,
        tile.k_end,
        tile.n_start,
        tile.n_end,
        tile.n_end.max(y.len()),
        ResidualPolicy::Auto,
    )
    .map_err(|_| DartError::BufferTooSmall)?;
    debug_assert_eq!(payload.len(), k_len * n_len * 2);
    Ok(())
}
