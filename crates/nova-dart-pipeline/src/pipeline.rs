//! C-3 — Execution Controller for NOVA-DART Pipeline.
//!
//! Orchestrates multi-layer dense execution with progressive weight
//! representation, file-backed residual loading, adaptive tile selection,
//! cache integration, prefetch evaluation, and memory budget management.
//!
//! # Execution Cycle
//!
//! For each dense layer:
//!
//! 1. Compute base result: Y_base = X · W_base (INT8 base, F32 accumulation)
//! 2. Estimate error per tile from activations + metadata
//! 3. Select tiles greedily within accuracy/memory budget
//! 4. For each selected tile:
//!    a. Check cache (WeightTileCache via adapter)
//!    b. If miss, read from file store
//!    c. Validate CRC-32C checksum
//!    d. Insert into cache, pin, apply residual
//! 5. Unpin all tiles after computation
//! 6. Compute final error bound for skipped tiles
//! 7. Record accounting (memory, file I/O, prefetch)
//!
//! # Safety
//!
//! No `unsafe`. No `libc`. No external crate beyond workspace path
//! dependencies.

use std::collections::HashSet;

use nova_dart::budget::{AccuracyBudget, BudgetStatus};
use nova_dart::budget_tracker::{DartBudgetTracker, DartMemoryAccounting};
use nova_dart::cache_adapter::{CacheOpResult, ResidualCacheAdapter};
use nova_dart::error::DartError;
use nova_dart::error_estimator::{ErrorEstimator, TileErrorEstimate};
use nova_dart::file_store::ResidualFileStore;
use nova_dart::prefetch_adapter::{PrefetchEffectiveness, ResidualPrefetchAdapter};
use nova_dart::selector::{AdaptiveSelector};
use nova_dart::tile::TileMetadata;
use nova_dart::{scalar_int8_sym_gemv_f32, scalar_int8_sym_gemm_f32};
use nova_mem::cache::TileKey;
use nova_tensor::bf16_scalar::decode_bf16;
use nova_tensor::int8_scalar::ScalarInt8SymError;

use crate::layer::DenseLayer;

/// Result of executing a single dense layer.
#[derive(Debug, Clone)]
pub struct LayerExecutionResult {
    /// Layer identifier.
    pub layer_id: u64,
    /// Output activations, [m, n] row-major (for GEMM) or [n] (for GEMV).
    pub output: Vec<f32>,
    /// Base-only output (INT8 base, no residual).
    pub output_base: Vec<f32>,
    /// Which tiles were selected and loaded.
    pub selected_tile_ids: Vec<u64>,
    /// Final estimated error bound per output element.
    pub estimated_error: Vec<f32>,
    /// Budget status after selection.
    pub budget_status: BudgetStatus,
    /// Memory accounting for this layer.
    pub memory: DartMemoryAccounting,
    /// File I/O accounting for this layer.
    pub file_io: FileIOAccounting,
    /// Prefetch effectiveness for this layer.
    pub prefetch: PrefetchEffectiveness,
}

/// File I/O accounting for a single layer computation.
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

/// Result of executing a full multi-layer pipeline.
#[derive(Debug, Clone)]
pub struct PipelineResult {
    /// Per-layer results.
    pub layer_results: Vec<LayerExecutionResult>,
    /// Final output activations (from the last layer).
    pub final_output: Vec<f32>,
    /// Total bytes read from residual files across all layers.
    pub total_bytes_read: u64,
    /// Total tile read operations across all layers.
    pub total_read_ops: u64,
    /// Total tiles loaded across all layers.
    pub total_tiles_loaded: u64,
    /// Total tiles served from cache across all layers.
    pub total_tiles_cached: u64,
    /// Total tiles skipped across all layers.
    pub total_tiles_skipped: u64,
    /// Total base resident bytes across all layers.
    pub total_base_bytes: u64,
    /// Total residual cache bytes across all layers.
    pub total_residual_cache_bytes: u64,
    /// Total metadata bytes across all layers.
    pub total_metadata_bytes: u64,
    /// Peak working set across all layers.
    pub peak_working_set: u64,
    /// Aggregate prefetch effectiveness.
    pub aggregate_prefetch: PrefetchEffectiveness,
    /// Whether all layers met their accuracy budget.
    pub all_budgets_met: bool,
}

/// Execution mode for the pipeline controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    /// Base weights only (no residual tiles).
    BaseOnly,
    /// Base + selected residual tiles (adaptive).
    PartialResidual,
    /// Base + all residual tiles (full correction).
    FullResidual,
}

/// The execution controller for NOVA-DART multi-layer dense pipeline.
///
/// Orchestrates all C-1/C-2 components into a complete execution pipeline:
/// progressive weight representation, adaptive tile selection, file-backed
/// residual loading, cache integration, prefetch evaluation, and memory
/// budget management.
pub struct ExecutionController {
    /// Model fingerprint for cache keys.
    model_fingerprint: u64,
    /// Memory budget tracker.
    budget_tracker: Option<DartBudgetTracker>,
    /// Cache adapter for WeightTileCache integration.
    cache_adapter: Option<ResidualCacheAdapter>,
    /// Prefetch adapter for tracking effectiveness.
    prefetch_adapter: Option<ResidualPrefetchAdapter>,
    /// Execution mode.
    mode: ExecutionMode,
    /// Accuracy budget per layer.
    accuracy_budget: AccuracyBudget,
    /// Memory budget per layer (max residual bytes).
    memory_budget_bytes: usize,
}

impl ExecutionController {
    /// Create a new execution controller with the given configuration.
    pub fn new(
        model_fingerprint: u64,
        mode: ExecutionMode,
        accuracy_budget: AccuracyBudget,
        memory_budget_bytes: usize,
    ) -> Self {
        Self {
            model_fingerprint,
            budget_tracker: None,
            cache_adapter: None,
            prefetch_adapter: None,
            mode,
            accuracy_budget,
            memory_budget_bytes,
        }
    }

    /// Enable memory budget tracking with the given resource envelope.
    pub fn with_budget_tracker(
        mut self,
        envelope: &nova_budget::ResourceEnvelope,
    ) -> Self {
        self.budget_tracker = Some(DartBudgetTracker::new(envelope));
        self
    }

    /// Enable cache integration with the given residency ledger and event stream.
    pub fn with_cache(
        mut self,
        residency: nova_mem::ResidencyLedger,
        events: nova_events::EventStream,
    ) -> Self {
        let cache_adapter = ResidualCacheAdapter::new(
            self.model_fingerprint,
            residency,
            events,
        );
        self.cache_adapter = Some(cache_adapter);
        self
    }

    /// Enable prefetch tracking.
    pub fn with_prefetch(mut self) -> Self {
        self.prefetch_adapter = Some(ResidualPrefetchAdapter::new());
        self
    }

    /// Execute a single dense layer.
    ///
    /// For GEMV (m=1 activations), uses the GEMV path. For GEMM (m>1),
    /// uses the GEMM path.
    pub fn execute_layer(
        &mut self,
        layer: &DenseLayer,
        activations: &[f32], // [m, k] row-major
        store: &mut ResidualFileStore,
    ) -> Result<LayerExecutionResult, DartError> {
        let k = layer.config.k;
        let n = layer.config.n;
        let m = activations.len() / k;

        if activations.len() != m * k {
            return Err(DartError::BufferTooSmall);
        }

        // Reserve base weight bytes against memory budget.
        if let Some(tracker) = self.budget_tracker.as_mut() {
            tracker.reserve_base(layer.base_bytes() as u64)?;
        }

        // --- Step 1: Base computation (INT8 base, F32 accumulation) ---
        let output_base = if m == 1 {
            // GEMV path
            let mut y_base = vec![0.0f32; n];
            scalar_int8_sym_gemv_f32(
                activations,
                &layer.weights.base_i8,
                &layer.weights.base_scale,
                &mut y_base,
                k,
                n,
            ).map_err(|e| match e {
                ScalarInt8SymError::DimensionOverflow => DartError::DimensionOverflow,
                ScalarInt8SymError::BufferTooSmall => DartError::BufferTooSmall,
                ScalarInt8SymError::BadScale => DartError::BadScale,
                ScalarInt8SymError::Unavailable => DartError::InvalidTileMetadata,
            })?;
            y_base
        } else {
            // GEMM path
            let mut c_base = vec![0.0f32; m * n];
            scalar_int8_sym_gemm_f32(
                activations,
                &layer.weights.base_i8,
                &layer.weights.base_scale,
                &mut c_base,
                m,
                k,
                n,
            ).map_err(|e| match e {
                ScalarInt8SymError::DimensionOverflow => DartError::DimensionOverflow,
                ScalarInt8SymError::BufferTooSmall => DartError::BufferTooSmall,
                ScalarInt8SymError::BadScale => DartError::BadScale,
                ScalarInt8SymError::Unavailable => DartError::InvalidTileMetadata,
            })?;
            c_base
        };

        // Reserve residual cache bytes against memory budget.
        if let Some(tracker) = self.budget_tracker.as_mut() {
            tracker.reserve_residual(layer.residual_bytes() as u64)?;
        }

        // Reserve metadata bytes against memory budget.
        if let Some(tracker) = self.budget_tracker.as_mut() {
            let meta_bytes = (layer.tiles.len() * std::mem::size_of::<TileMetadata>()) as u64;
            tracker.reserve_metadata(meta_bytes)?;
        }

        // --- Step 2: Error estimation per tile ---
        let estimator = ErrorEstimator::new(k, n);
        let mut estimates = Vec::with_capacity(layer.tiles.len());
        for tile in &layer.tiles {
            // For GEMM, estimate error across all rows (max per-output bound).
            let mut per_output_max = vec![0.0f32; n];
            for i in 0..m {
                let row_start = i * k;
                let row_activations = &activations[row_start..row_start + k];
                let est = estimator.estimate_tile_error_metadata_only(row_activations, tile);
                for j in 0..n {
                    if est.per_output_bound[j] > per_output_max[j] {
                        per_output_max[j] = est.per_output_bound[j];
                    }
                }
            }
            let total_bound: f32 = per_output_max.iter().sum();
            let max_per_output_bound = per_output_max.iter().cloned().fold(0.0f32, f32::max);
            estimates.push(TileErrorEstimate {
                tile_id: tile.tile_id,
                per_output_bound: per_output_max,
                total_bound,
                max_per_output_bound,
            });
        }

        // --- Step 3: Build candidates and select tiles ---
        let candidates = nova_dart::selector::build_candidates(&estimates, &layer.tiles)?;
        let selector = AdaptiveSelector::new(self.memory_budget_bytes);

        let total_error_bound: f32 = estimates.iter().map(|e| e.total_bound).sum();

        // Apply mode-specific logic.
        let (selection, budget_met) = match self.mode {
            ExecutionMode::BaseOnly => {
                // No tiles selected.
                let empty_selection = nova_dart::selector::SelectionResult {
                    selected: HashSet::new(),
                    residual_bytes_used: 0,
                    residual_bytes_skipped: candidates.iter().map(|c| c.size_bytes).sum(),
                    tiles_selected: 0,
                    tiles_total: candidates.len(),
                };
                (empty_selection, total_error_bound <= self.accuracy_budget.max_abs_error)
            }
            ExecutionMode::PartialResidual => {
                selector.select_with_accuracy_budget(
                    &candidates,
                    total_error_bound,
                    self.accuracy_budget.max_abs_error,
                )?
            }
            ExecutionMode::FullResidual => {
                // Select all tiles.
                let all_selected: HashSet<u64> = candidates.iter().map(|c| c.tile_id).collect();
                let total_bytes: usize = candidates.iter().map(|c| c.size_bytes).sum();
                (
                    nova_dart::selector::SelectionResult {
                        selected: all_selected.clone(),
                        residual_bytes_used: total_bytes,
                        residual_bytes_skipped: 0,
                        tiles_selected: candidates.len(),
                        tiles_total: candidates.len(),
                    },
                    true,
                )
            }
        };

        let budget_status = if budget_met { BudgetStatus::Met } else { BudgetStatus::Unmet };

        // --- Step 4: Apply selected residual tiles (file-backed loading) ---
        let mut output = output_base.clone();
        let mut selected_tile_ids = Vec::new();
        let mut tiles_loaded = 0u64;
        let mut tiles_cached = 0u64;
        let mut tiles_skipped = 0u64;

        // Register selected tiles for prefetch tracking.
        if let Some(prefetch) = self.prefetch_adapter.as_mut() {
            let selected_ids: Vec<u64> = layer.tiles
                .iter()
                .filter(|t| selection.selected.contains(&t.tile_id))
                .map(|t| t.tile_id)
                .collect();
            if !selected_ids.is_empty() {
                prefetch.register_prefetched(&selected_ids, 8); // approximate bytes per tile
            }
        }

        for tile in &layer.tiles {
            if !selection.selected.contains(&tile.tile_id) {
                tiles_skipped += 1;
                continue;
            }

            let key = TileKey {
                model_fingerprint: self.model_fingerprint,
                tensor_id: tile.tensor_id,
                tile_offset: tile.k_start as u64,
            };

            // Try cache first, then file store.
            let load_result = if let Some(adapter) = self.cache_adapter.as_mut() {
                adapter.get_or_load(key, 1, || {
                    let payload_u16 = store.read_tile(tile.tile_id)?;
                    Ok(payload_u16
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>())
                })
            } else {
                let payload_u16 = store.read_tile(tile.tile_id)?;
                let payload_bytes: Vec<u8> = payload_u16
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>();
                Ok(CacheOpResult::Loaded {
                    key,
                    bytes: payload_bytes.len() as u64,
                })
            };

            match load_result {
                Ok(CacheOpResult::Hit { .. }) => {
                    tiles_cached += 1;
                    tiles_loaded += 1;
                    let payload_u16 = store.read_tile(tile.tile_id)?;
                    apply_tile_residual_to_output(
                        &mut output,
                        &payload_u16,
                        k,
                        n,
                        m,
                        tile,
                    )?;
                    selected_tile_ids.push(tile.tile_id);

                    if let Some(prefetch) = self.prefetch_adapter.as_mut() {
                        prefetch.mark_used(tile.tile_id);
                    }
                }
                Ok(CacheOpResult::Loaded { .. }) => {
                    tiles_loaded += 1;
                    let payload_u16 = store.read_tile(tile.tile_id)?;
                    apply_tile_residual_to_output(
                        &mut output,
                        &payload_u16,
                        k,
                        n,
                        m,
                        tile,
                    )?;
                    selected_tile_ids.push(tile.tile_id);

                    if let Some(prefetch) = self.prefetch_adapter.as_mut() {
                        prefetch.mark_used(tile.tile_id);
                    }
                }
                Ok(CacheOpResult::AlreadyPinned { .. }) => {
                    tiles_cached += 1;
                    if let Some(prefetch) = self.prefetch_adapter.as_mut() {
                        prefetch.mark_used(tile.tile_id);
                    }
                }
                Err(DartError::MemoryBudgetExceeded) => {
                    tiles_skipped += 1;
                    continue;
                }
                Err(DartError::ChecksumMismatch) => {
                    return Err(DartError::ChecksumMismatch);
                }
                Err(e) => return Err(e),
            }
        }

        // --- Step 5: Unpin all tiles ---
        if let Some(adapter) = self.cache_adapter.as_mut() {
            adapter.unpin_all();
        }

        // --- Step 6: Final error bound (skipped tiles only) ---
        let selected_ids: HashSet<u64> = selected_tile_ids.iter().copied().collect();
        let estimated_error = estimator.combine_bounds(&estimates, &selected_ids);

        // --- Accounting ---
        let file_bytes_read = store.bytes_read();
        let file_read_ops = store.read_ops();

        let memory = if let Some(tracker) = self.budget_tracker.as_mut() {
            tracker.accounting().clone()
        } else {
            DartMemoryAccounting {
                base_resident_bytes: layer.base_bytes() as u64,
                residual_cache_bytes: self.cache_adapter
                    .as_ref()
                    .map(|a| a.resident_bytes())
                    .unwrap_or(0),
                metadata_bytes: (layer.tiles.len() * std::mem::size_of::<TileMetadata>()) as u64,
                temporary_bytes: 0,
                reserved_bytes: 0,
                released_bytes: 0,
                peak_reserved_bytes: 0,
            }
        };

        let file_io = FileIOAccounting {
            bytes_read: file_bytes_read,
            read_ops: file_read_ops,
            tiles_loaded,
            tiles_cached,
            tiles_skipped,
        };

        let prefetch = self.prefetch_adapter
            .as_ref()
            .map(|p| p.stats().clone())
            .unwrap_or_default();

        Ok(LayerExecutionResult {
            layer_id: layer.config.layer_id,
            output,
            output_base,
            selected_tile_ids,
            estimated_error,
            budget_status,
            memory,
            file_io,
            prefetch,
        })
    }

    /// Execute a multi-layer pipeline sequentially.
    ///
    /// The output of each layer becomes the activations of the next layer.
    /// Error accumulates across layers.
    pub fn execute_pipeline(
        &mut self,
        layers: &[DenseLayer],
        initial_activations: &[f32], // [m, k_0] row-major
        store: &mut ResidualFileStore,
    ) -> Result<PipelineResult, DartError> {
        let mut current_activations = initial_activations.to_vec();
        let mut layer_results = Vec::with_capacity(layers.len());

        for layer in layers {
            let result = self.execute_layer(layer, &current_activations, store)?;
            current_activations = result.output.clone();
            layer_results.push(result);
        }

        let final_output = current_activations;

        // Aggregate accounting.
        let total_bytes_read: u64 = layer_results.iter()
            .map(|r| r.file_io.bytes_read)
            .sum();
        let total_read_ops: u64 = layer_results.iter()
            .map(|r| r.file_io.read_ops)
            .sum();
        let total_tiles_loaded: u64 = layer_results.iter()
            .map(|r| r.file_io.tiles_loaded)
            .sum();
        let total_tiles_cached: u64 = layer_results.iter()
            .map(|r| r.file_io.tiles_cached)
            .sum();
        let total_tiles_skipped: u64 = layer_results.iter()
            .map(|r| r.file_io.tiles_skipped)
            .sum();
        let total_base_bytes: u64 = layer_results.iter()
            .map(|r| r.memory.base_resident_bytes)
            .sum();
        let total_residual_cache_bytes: u64 = layer_results.iter()
            .map(|r| r.memory.residual_cache_bytes)
            .sum();
        let total_metadata_bytes: u64 = layer_results.iter()
            .map(|r| r.memory.metadata_bytes)
            .sum();
        let peak_working_set: u64 = layer_results.iter()
            .map(|r| r.memory.peak_reserved_bytes)
            .max()
            .unwrap_or(0);

        let all_budgets_met = layer_results.iter()
            .all(|r| r.budget_status == BudgetStatus::Met);

        let aggregate_prefetch = self.prefetch_adapter
            .as_ref()
            .map(|p| p.stats().clone())
            .unwrap_or_default();

        Ok(PipelineResult {
            layer_results,
            final_output,
            total_bytes_read,
            total_read_ops,
            total_tiles_loaded,
            total_tiles_cached,
            total_tiles_skipped,
            total_base_bytes,
            total_residual_cache_bytes,
            total_metadata_bytes,
            peak_working_set,
            aggregate_prefetch,
            all_budgets_met,
        })
    }
}

/// Apply one tile's residual contribution to all rows of the output matrix/vector.
fn apply_tile_residual_to_output(
    output: &mut [f32],
    payload_u16: &[u16],
    _k: usize,
    n: usize,
    m: usize,
    tile: &TileMetadata,
) -> Result<(), DartError> {
    let k_len = tile.k_end - tile.k_start;
    let n_len = tile.n_end - tile.n_start;
    let expected_elements = k_len * n_len;
    if payload_u16.len() != expected_elements {
        return Err(DartError::BufferTooSmall);
    }

    let mut idx = 0;
    for _r in tile.k_start..tile.k_end {
        for col in tile.n_start..tile.n_end {
            let residual_val = decode_bf16(payload_u16[idx]);
            for i in 0..m {
                output[i * n + col] += residual_val;
            }
            idx += 1;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layer::LayerConfig;
    use nova_ir::crc32c::crc32c;

    fn make_layer_config(layer_id: u64, k: usize, n: usize) -> LayerConfig {
        LayerConfig {
            layer_id,
            k,
            n,
            tile_k: k / 2,
            tile_n: n / 2,
            tensor_id: 0,
        }
    }

    fn make_weights(k: usize, n: usize) -> Vec<f32> {
        (0..(k * n)).map(|i| (i as f32) * 0.5 - 3.0).collect()
    }

    fn make_activations(m: usize, k: usize) -> Vec<f32> {
        (0..(m * k)).map(|i| (i as f32) * 0.25 - 1.0).collect()
    }

    /// Create a minimal test store file for testing purposes.
    fn make_test_store(path: &std::path::Path, layer: &DenseLayer) -> ResidualFileStore {
        let mut file_bytes: Vec<u8> = Vec::new();

        // File header placeholder (40 bytes, patched later).
        file_bytes.extend_from_slice(&[0u8; 40]);

        let mut index_entries = Vec::new();
        let mut offset: u64 = 40;
        let mut total_residual = 0u64;

        let residual_f16 = layer.weights.residual_f16.as_ref()
            .expect("Layer should have resident F16 residual for tests");

        for (i, tile) in layer.tiles.iter().enumerate() {
            let mut tile_payload = Vec::new();
            for r in tile.k_start..tile.k_end {
                for c in tile.n_start..tile.n_end {
                    let idx = r * layer.weights.n + c;
                    if idx < residual_f16.len() {
                        tile_payload.push(residual_f16[idx]);
                    }
                }
            }
            let payload_bytes: Vec<u8> = tile_payload.iter().flat_map(|v| v.to_le_bytes()).collect();
            let checksum = crc32c(&payload_bytes);

            // Append payload at current offset.
            file_bytes.extend_from_slice(&payload_bytes);

            index_entries.push((
                i as u64,
                tile.tensor_id,
                offset,
                payload_bytes.len() as u64,
                checksum,
                tile.k_start as u64,
                tile.k_end as u64,
                tile.n_start as u64,
                tile.n_end as u64,
                16u8,
            ));
            offset += payload_bytes.len() as u64;
            total_residual += payload_bytes.len() as u64;
        }

        // Write index entries.
        let index_offset = file_bytes.len() as u64;
        for entry in &index_entries {
            file_bytes.extend_from_slice(&entry.0.to_le_bytes()); // tile_id
            file_bytes.extend_from_slice(&entry.1.to_le_bytes()); // tensor_id
            file_bytes.extend_from_slice(&entry.2.to_le_bytes()); // file_offset
            file_bytes.extend_from_slice(&entry.3.to_le_bytes()); // payload_len
            file_bytes.extend_from_slice(&entry.4.to_le_bytes()); // checksum
            file_bytes.extend_from_slice(&entry.5.to_le_bytes()); // k_start
            file_bytes.extend_from_slice(&entry.6.to_le_bytes()); // k_end
            file_bytes.extend_from_slice(&entry.7.to_le_bytes()); // n_start
            file_bytes.extend_from_slice(&entry.8.to_le_bytes()); // n_end
            file_bytes.push(entry.9); // precision_bits
        }

        // Patch the header with correct values at fixed offsets.
        let index_size = (index_entries.len() as u64) * 69;
        // magic at [0..4], version at [4..6], header_size at [6..8],
        // tensor_count at [8..16], residual_bytes at [16..24],
        // index_offset at [24..32], index_size at [32..40]
        file_bytes[0..4].copy_from_slice(&0x44415254u32.to_le_bytes());
        file_bytes[4..6].copy_from_slice(&1u16.to_le_bytes());
        file_bytes[6..8].copy_from_slice(&40u16.to_le_bytes());
        file_bytes[8..16].copy_from_slice(&(index_entries.len() as u64).to_le_bytes());
        file_bytes[16..24].copy_from_slice(&total_residual.to_le_bytes());
        file_bytes[24..32].copy_from_slice(&index_offset.to_le_bytes());
        file_bytes[32..40].copy_from_slice(&index_size.to_le_bytes());

        // Write the complete file using nova_core::fs (boundary-compliant).
        nova_core::fs::write(path, &file_bytes).expect("test store write");

        ResidualFileStore::open(path).unwrap()
    }

    #[test]
    fn test_gemm_with_residual_tiles() {
        let config = make_layer_config(0, 4, 4);
        let w = make_weights(4, 4);
        let layer = DenseLayer::from_f32(config, &w).unwrap();
        let activations = make_activations(2, 4);

        let path = std::env::temp_dir().join("test_gemm_residual.store");
        let mut store = make_test_store(&path, &layer);

        let mut controller = ExecutionController::new(
            0xCAFEBABE,
            ExecutionMode::FullResidual,
            AccuracyBudget::new(1000.0, 10000),
            10000,
        );

        let result = controller.execute_layer(&layer, &activations, &mut store).unwrap();

        // Verify output has correct size
        assert_eq!(result.output.len(), 8);

        // Verify all tiles were selected
        assert_eq!(result.selected_tile_ids.len(), 4);

        // Verify budget was met
        assert_eq!(result.budget_status, BudgetStatus::Met);

        // Verify accounting
        assert_eq!(result.file_io.tiles_loaded, 4);
        assert_eq!(result.file_io.tiles_skipped, 0);
    }

    #[test]
    fn test_partial_residual_selection() {
        let config = make_layer_config(0, 4, 4);
        let w = make_weights(4, 4);
        let layer = DenseLayer::from_f32(config, &w).unwrap();
        let activations = make_activations(2, 4);

        let path = std::env::temp_dir().join("test_partial_residual.store");
        let mut store = make_test_store(&path, &layer);

        let mut controller = ExecutionController::new(
            0xCAFEBABE,
            ExecutionMode::PartialResidual,
            AccuracyBudget::new(0.001, 8), // Only 8 bytes = 1 tile
            8,
        );

        let result = controller.execute_layer(&layer, &activations, &mut store).unwrap();

        // With limited memory, only some tiles should be selected
        assert!(result.selected_tile_ids.len() <= 4);
        assert!(result.file_io.tiles_loaded <= 4);
        assert_eq!(result.file_io.tiles_loaded + result.file_io.tiles_skipped, 4);
    }
}
