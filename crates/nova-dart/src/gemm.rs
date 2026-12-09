//! C-1 — GEMM Prototype for NOVA-DART.
//!
//! Computes C = A * W using progressive weights, extending the GEMV
//! prototype to multiple activation rows.
//!
//!   C_base = A * W_base    (INT8 base, F32 accumulation, one row at a time)
//!   C      = C_base + sum of selected residual tile contributions
//!
//! Error budget is enforced across ALL input rows, not just one.

use std::collections::HashSet;

use crate::error::DartError;
use crate::selector::AdaptiveSelector;
use crate::tile::TileMetadata;
use crate::error_estimator::ErrorEstimator;
use crate::budget::{AccuracyBudget, BudgetStatus};
use nova_tensor::int8_scalar::scalar_int8_sym_gemm_f32;
use nova_tensor::bf16_scalar::decode_bf16;

/// Result of a DART GEMM computation.
#[derive(Debug, Clone)]
pub struct DartGemmResult {
    /// Output matrix, [m, n] row-major.
    pub c: Vec<f32>,
    /// Base-only output (INT8 base, no residual), [m, n] row-major.
    pub c_base: Vec<f32>,
    /// Selection result describing which tiles were used.
    pub selection: crate::selector::SelectionResult,
    /// Final estimated error bound per output element, [m, n] row-major.
    pub estimated_error: Vec<Vec<f32>>,
    /// Budget status after selection.
    pub budget_status: BudgetStatus,
    /// Accounting information.
    pub accounting: crate::gemv::DartAccounting,
}

/// Compute C = A * W using NOVA-DART progressive weights with adaptive
/// tile selection.
///
/// # Steps
/// 1. Compute base GEMM: C_base = A * W_base (INT8, F32 accumulation).
/// 2. Estimate error per tile from activations (all rows) + metadata.
/// 3. Select tiles greedily within the accuracy/memory budget.
/// 4. Apply selected residual tiles to C_base.
/// 5. Compute final error bound across all rows.
///
/// # Errors
///
/// * [`DartError::BufferTooSmall`] — input/output buffers too small.
/// * [`DartError::DimensionOverflow`] — dimension product overflows.
/// * [`DartError::InvalidTileMetadata`] — tile metadata inconsistent.
/// * [`DartError::ChecksumMismatch`] — tile payload checksum mismatch.
pub fn nova_dart_gemm_f32(
    a: &[f32],                              // activations, [m, k] row-major
    weights: &crate::representation::ProgressiveWeights,
    tiles: &[TileMetadata],
    residual_payload: &[u16],               // F16 residual, [k, n] row-major
    budget: &AccuracyBudget,
) -> Result<DartGemmResult, DartError> {
    let k = weights.k;
    let n = weights.n;

    // Handle empty reduction dimension.
    if k == 0 {
        let m = if a.is_empty() { 0 } else { 1 };
        let out_len = m * n;
        let c = vec![0.0f32; out_len];
        let c_base = vec![0.0f32; out_len];
        let accounting = crate::gemv::DartAccounting {
            base_bytes: weights.base_bytes(),
            residual_total_bytes: 0,
            residual_selected_bytes: 0,
            residual_skipped_bytes: 0,
            metadata_bytes: 0,
            total_logical_bytes: weights.base_bytes(),
            bytes_required_for_inference: weights.base_bytes(),
        };
        return Ok(DartGemmResult {
            c,
            c_base,
            selection: crate::selector::SelectionResult {
                selected: HashSet::new(),
                residual_bytes_used: 0,
                residual_bytes_skipped: 0,
                tiles_selected: 0,
                tiles_total: tiles.len(),
            },
            estimated_error: vec![vec![0.0f32; n]; m],
            budget_status: BudgetStatus::Met,
            accounting,
        });
    }

    let m = a.len() / k;

    if a.len() != m * k {
        return Err(DartError::BufferTooSmall);
    }

    // Validate residual payload length.
    let expected = k.checked_mul(n).ok_or(DartError::DimensionOverflow)?;
    if let Some(ref res) = weights.residual_f16 {
        if res.len() != expected {
            return Err(DartError::BufferTooSmall);
        }
    }
    if residual_payload.len() != expected && !tiles.is_empty() {
        return Err(DartError::BufferTooSmall);
    }

    // Validate tile metadata BEFORE payload checks.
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
    scalar_int8_sym_gemm_f32(
        a,
        &weights.base_i8,
        &weights.base_scale,
        &mut c_base,
        m,
        k,
        n,
    )
    .map_err(|e| match e {
        nova_tensor::int8_scalar::ScalarInt8SymError::DimensionOverflow => DartError::DimensionOverflow,
        nova_tensor::int8_scalar::ScalarInt8SymError::BufferTooSmall => DartError::BufferTooSmall,
        nova_tensor::int8_scalar::ScalarInt8SymError::BadScale => DartError::BadScale,
        nova_tensor::int8_scalar::ScalarInt8SymError::Unavailable => DartError::InvalidTileMetadata,
    })?;

    // --- Step 2: Error estimation per tile across all rows ---
    let estimator = ErrorEstimator::new(k, n);
    let mut estimates = Vec::with_capacity(tiles.len());
    for tile in tiles {
        // For GEMM, estimate error across all rows using the L1 norm
        // of each row's activations over the tile's K range, then take
        // the maximum per-output bound across all rows (conservative).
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

    let budget_status = if budget_met { BudgetStatus::Met } else { BudgetStatus::Unmet };

    // --- Step 4: Apply selected residual tiles ---
    let mut c = c_base.clone();
    for tile in tiles {
        if !selection.selected.contains(&tile.tile_id) {
            continue;
        }
        // Validate checksum of this tile's payload.
        let tile_payload = extract_tile_payload(residual_payload, k, n, tile)?;
        let expected_checksum = crate::tile::fnv_hash_u16(&tile_payload);
        if expected_checksum != tile.checksum {
            return Err(DartError::ChecksumMismatch);
        }

        // Apply residual: c[i, j] += sum over kk in tile of decode_f16(R[kk, j])
        for i in 0..m {
            for j in tile.n_start..tile.n_end {
                let mut acc: f32 = 0.0;
                for kk in tile.k_start..tile.k_end {
                    let idx = kk * n + j;
                    acc += decode_bf16(residual_payload[idx]);
                }
                c[i * n + j] += acc;
            }
        }
    }

    // --- Step 5: Final error bound (skipped tiles only, per row) ---
    let selected_ids: HashSet<u64> = selection.selected.iter().copied().collect();
    let estimated_error: Vec<Vec<f32>> = (0..m)
        .map(|_| {
            estimator.combine_bounds(&estimates, &selected_ids)
        })
        .collect();

    // --- Accounting ---
    let residual_total = tiles
        .iter()
        .map(|t| t.residual_size_bytes)
        .sum::<usize>();
    let residual_selected = tiles
        .iter()
        .filter(|t| selection.selected.contains(&t.tile_id))
        .map(|t| t.residual_size_bytes)
        .sum::<usize>();
    let metadata_bytes = tiles.len() * std::mem::size_of::<TileMetadata>();

    let accounting = crate::gemv::DartAccounting {
        base_bytes: weights.base_bytes(),
        residual_total_bytes: residual_total,
        residual_selected_bytes: residual_selected,
        residual_skipped_bytes: residual_total.saturating_sub(residual_selected),
        metadata_bytes,
        total_logical_bytes: weights.base_bytes() + residual_total + metadata_bytes,
        bytes_required_for_inference: weights.base_bytes() + residual_selected,
    };

    Ok(DartGemmResult {
        c,
        c_base,
        selection,
        estimated_error,
        budget_status,
        accounting,
    })
}

/// Extract the flat F16 payload for one tile from the full residual buffer.
fn extract_tile_payload(
    residual_payload: &[u16],
    k: usize,
    n: usize,
    tile: &TileMetadata,
) -> Result<Vec<u16>, DartError> {
    let expected = k.checked_mul(n).ok_or(DartError::DimensionOverflow)?;
    if residual_payload.len() != expected {
        return Err(DartError::BufferTooSmall);
    }
    if tile.k_end > k || tile.n_end > n {
        return Err(DartError::InvalidTileMetadata);
    }

    let k_len = tile.k_end - tile.k_start;
    let n_len = tile.n_end - tile.n_start;
    let mut payload = Vec::with_capacity(k_len * n_len);

    for r in tile.k_start..tile.k_end {
        let row_start = r * n;
        for c in tile.n_start..tile.n_end {
            payload.push(residual_payload[row_start + c]);
        }
    }

    Ok(payload)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::representation::ProgressiveWeights;
    use crate::tile::build_tile_metadata;

    fn make_weights() -> ProgressiveWeights {
        let w: Vec<f32> = (0..16).map(|i| (i as f32) * 0.5 - 3.0).collect();
        ProgressiveWeights::from_f32(&w, 4, 4).unwrap()
    }

    #[test]
    fn gemm_base_only_matches_reference() {
        let weights = make_weights();
        // 3 rows of activations [3, 4].
        let a: Vec<f32> = (0..12).map(|i| (i as f32) * 0.25 - 1.0).collect();

        let tiles: Vec<TileMetadata> = Vec::new();
        let budget = AccuracyBudget::new(1000.0, 0);

        let result = nova_dart_gemm_f32(&a, &weights, &tiles, &[], &budget).unwrap();

        // Verify against direct INT8 GEMM reference.
        let mut c_ref = vec![0.0f32; 3 * 4];
        nova_tensor::int8_scalar::scalar_int8_sym_gemm_f32(
            &a,
            &weights.base_i8,
            &weights.base_scale,
            &mut c_ref,
            3,
            4,
            4,
        )
        .unwrap();

        assert_eq!(result.c, c_ref);
        assert_eq!(result.c_base, c_ref);
        assert_eq!(result.selection.tiles_selected, 0);
        assert_eq!(result.budget_status, BudgetStatus::Met);
    }

    #[test]
    fn gemm_full_residual_applies() {
        let weights = make_weights();
        let a: Vec<f32> = vec![1.0f32; 12]; // 3 rows of 4

        let residual_f32: Vec<f32> = (0..16).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let residual_f16: Vec<u16> = (0..16)
            .map(|i| crate::representation::f32_to_f16_bits(residual_f32[i]))
            .collect();

        let tiles = build_tile_metadata(0, 4, 4, 4, 4, &residual_f32, &residual_f16).unwrap();

        // Small budget: force tile selection by making accuracy budget tiny.
        let budget = AccuracyBudget::new(0.001, 1000);
        let result = nova_dart_gemm_f32(&a, &weights, &tiles, &residual_f16, &budget).unwrap();

        assert_eq!(result.budget_status, BudgetStatus::Met);
        assert_eq!(result.selection.tiles_selected, 1);
        assert_eq!(result.accounting.residual_selected_bytes, 16 * 2);
        assert_eq!(result.estimated_error.len(), 3); // one per row
    }

    #[test]
    fn gemm_error_bound_across_all_rows() {
        let weights = make_weights();
        // Different activations per row to test cross-row error tracking.
        let a: Vec<f32> = (0..12).map(|i| (i as f32) * 0.5 - 2.0).collect();

        let tiles: Vec<TileMetadata> = Vec::new();
        let budget = AccuracyBudget::new(1000.0, 0);
        let result = nova_dart_gemm_f32(&a, &weights, &tiles, &[], &budget).unwrap();

        // Error bounds should exist for all 3 rows.
        assert_eq!(result.estimated_error.len(), 3);
        for row_err in &result.estimated_error {
            assert_eq!(row_err.len(), 4);
            for &e in row_err {
                assert!(e >= 0.0);
            }
        }
    }

    #[test]
    fn gemm_partial_selection_respects_memory() {
        let weights = make_weights();
        let a: Vec<f32> = vec![1.0f32; 12];

        let residual_f32: Vec<f32> = (0..16).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let residual_f16: Vec<u16> = (0..16)
            .map(|i| crate::representation::f32_to_f16_bits(residual_f32[i]))
            .collect();

        let tiles = build_tile_metadata(0, 4, 4, 2, 2, &residual_f32, &residual_f16).unwrap();
        assert_eq!(tiles.len(), 4);

        // Tight budget: only one 2x2 tile (8 bytes). Small accuracy budget to force selection.
        let budget = AccuracyBudget::new(0.001, 8);
        let result = nova_dart_gemm_f32(&a, &weights, &tiles, &residual_f16, &budget).unwrap();

        assert!(result.selection.tiles_selected <= 1);
        assert_eq!(result.accounting.residual_selected_bytes, 8);
    }

    #[test]
    fn gemm_checksum_mismatch_refused() {
        let weights = make_weights();
        let a: Vec<f32> = vec![1.0f32; 12];

        // Non-zero residuals so error bound > 0, forcing tile selection.
        let residual_f32: Vec<f32> = (0..16).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let mut residual_f16: Vec<u16> = (0..16)
            .map(|i| crate::representation::f32_to_f16_bits(residual_f32[i]))
            .collect();
        let tiles = build_tile_metadata(0, 4, 4, 4, 4, &residual_f32, &residual_f16).unwrap();

        residual_f16[0] = 0xDEAD;

        // Small accuracy budget to force tile selection (and checksum validation).
        let budget = AccuracyBudget::new(0.001, 1000);
        let err = nova_dart_gemm_f32(&a, &weights, &tiles, &residual_f16, &budget);
        assert!(matches!(err, Err(DartError::ChecksumMismatch)));
    }

    #[test]
    fn gemm_empty_weights() {
        let weights = ProgressiveWeights::base_only(&[], 0, 4).unwrap();
        let a: Vec<f32> = Vec::new();
        let tiles: Vec<TileMetadata> = Vec::new();
        let budget = AccuracyBudget::new(1000.0, 0);

        let result = nova_dart_gemm_f32(&a, &weights, &tiles, &[], &budget).unwrap();
        assert_eq!(result.c.len(), 0);
        assert_eq!(result.c_base.len(), 0);
    }
}
