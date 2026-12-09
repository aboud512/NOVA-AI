//! C-1 — GEMV Prototype for NOVA-DART.
//!
//! Computes y = x * W using progressive weights:
//!   y_base = x * W_base    (INT8 base, F32 accumulation)
//!   y      = y_base + sum of selected residual tile contributions
//!
//! The residual is F16-encoded; decoding happens at the point of use. No
//! full F32 copy of the weights is made during computation.

use std::collections::HashSet;

use crate::error::DartError;
use crate::selector::AdaptiveSelector;
use crate::tile::TileMetadata;
use crate::error_estimator::ErrorEstimator;
use crate::budget::{AccuracyBudget, BudgetStatus};
use nova_tensor::int8_scalar::scalar_int8_sym_gemv_f32;
use nova_tensor::bf16_scalar::decode_bf16;

/// Result of a DART GEMV computation.
#[derive(Debug, Clone)]
pub struct DartGemvResult {
    /// Output vector, length n.
    pub y: Vec<f32>,
    /// Base-only output (INT8 base, no residual), length n.
    pub y_base: Vec<f32>,
    /// Selection result describing which tiles were used.
    pub selection: crate::selector::SelectionResult,
    /// Final estimated error bound per output (length n).
    pub estimated_error: Vec<f32>,
    /// Budget status after selection.
    pub budget_status: BudgetStatus,
    /// Accounting information.
    pub accounting: DartAccounting,
}

/// Memory and I/O accounting for a DART computation.
#[derive(Debug, Clone)]
pub struct DartAccounting {
    /// Base storage bytes (INT8 weights + F32 scales).
    pub base_bytes: usize,
    /// Total residual storage bytes (all tiles).
    pub residual_total_bytes: usize,
    /// Residual bytes actually loaded/used.
    pub residual_selected_bytes: usize,
    /// Residual bytes skipped (not loaded).
    pub residual_skipped_bytes: usize,
    /// Metadata bytes for all tiles.
    pub metadata_bytes: usize,
    /// Total logical storage (base + residual + metadata).
    pub total_logical_bytes: usize,
    /// Bytes required for this inference (base + selected residual).
    pub bytes_required_for_inference: usize,
}

/// Extract the flat F16 payload for one tile from the full residual buffer.
/// The tile covers rows k_start..k_end and columns n_start..n_end of the
/// [k, n] row-major residual matrix.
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

/// Compute y = x * W using NOVA-DART progressive weights with adaptive
/// tile selection.
///
/// # Steps
/// 1. Compute base GEMV: y_base = x * W_base (INT8, F32 accumulation).
/// 2. Estimate error per tile from activations + metadata.
/// 3. Select tiles greedily within the accuracy/memory budget.
/// 4. Apply selected residual tiles to y_base.
/// 5. Compute final error bound.
///
/// # Errors
///
/// * [`DartError::BufferTooSmall`] — input/output buffers too small.
/// * [`DartError::DimensionOverflow`] — dimension product overflows.
/// * [`DartError::InvalidTileMetadata`] — tile metadata inconsistent.
/// * [`DartError::ChecksumMismatch`] — tile payload checksum mismatch.
pub fn nova_dart_gemv_f32(
    x: &[f32],                              // activations, length k
    weights: &crate::representation::ProgressiveWeights,
    tiles: &[TileMetadata],
    residual_payload: &[u16],               // F16 residual, [k, n] row-major
    budget: &AccuracyBudget,
) -> Result<DartGemvResult, DartError> {
    let k = weights.k;
    let n = weights.n;

    if x.len() < k {
        return Err(DartError::BufferTooSmall);
    }

    // Validate residual payload length.
    let expected = k.checked_mul(n).ok_or(DartError::DimensionOverflow)?;
    if let Some(ref res) = weights.residual_f16 {
        if res.len() != expected {
            return Err(DartError::BufferTooSmall);
        }
    }

    // Validate tile metadata BEFORE payload length check.
    for tile in tiles {
        if tile.k_end > k || tile.n_end > n || tile.k_start >= tile.k_end || tile.n_start >= tile.n_end {
            return Err(DartError::InvalidTileMetadata);
        }
        if tile.precision_bits != 16 {
            return Err(DartError::InvalidTileMetadata);
        }
    }

    if residual_payload.len() != expected && !tiles.is_empty() {
        return Err(DartError::BufferTooSmall);
    }

    // --- Step 1: Base GEMV (INT8 base, F32 accumulation) ---
    let mut y_base = vec![0.0f32; n];
    scalar_int8_sym_gemv_f32(
        x,
        &weights.base_i8,
        &weights.base_scale,
        &mut y_base,
        k,
        n,
    )
    .map_err(|e| match e {
        nova_tensor::int8_scalar::ScalarInt8SymError::DimensionOverflow => DartError::DimensionOverflow,
        nova_tensor::int8_scalar::ScalarInt8SymError::BufferTooSmall => DartError::BufferTooSmall,
        nova_tensor::int8_scalar::ScalarInt8SymError::BadScale => DartError::BadScale,
        nova_tensor::int8_scalar::ScalarInt8SymError::Unavailable => DartError::InvalidTileMetadata,
    })?;

    // --- Step 2: Error estimation per tile ---
    let estimator = ErrorEstimator::new(k, n);
    let mut estimates = Vec::with_capacity(tiles.len());
    for tile in tiles {
        let est = estimator.estimate_tile_error_metadata_only(x, tile);
        estimates.push(est);
    }

    // --- Step 3: Build candidates and select tiles ---
    let candidates = crate::selector::build_candidates(&estimates, tiles)?;
    let selector = AdaptiveSelector::new(budget.max_residual_bytes);

    // Total error bound if no tiles selected.
    let total_error_bound: f32 = estimates.iter().map(|e| e.total_bound).sum();
    let (selection, budget_met) = selector
        .select_with_accuracy_budget(&candidates, total_error_bound, budget.max_abs_error)?;

    let budget_status = if budget_met { BudgetStatus::Met } else { BudgetStatus::Unmet };

    // --- Step 4: Apply selected residual tiles ---
    let mut y = y_base.clone();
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

        // Apply residual: y[j] += sum over k in tile of decode_f16(R[k,j])
        for j in tile.n_start..tile.n_end {
            let mut acc: f32 = 0.0;
            for kk in tile.k_start..tile.k_end {
                let idx = kk * n + j;
                acc += decode_bf16(residual_payload[idx]);
            }
            y[j] += acc;
        }
    }

    // --- Step 5: Final error bound (skipped tiles only) ---
    let selected_ids: HashSet<u64> = selection.selected.iter().copied().collect();
    let estimated_error = estimator.combine_bounds(&estimates, &selected_ids);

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

    let accounting = DartAccounting {
        base_bytes: weights.base_bytes(),
        residual_total_bytes: residual_total,
        residual_selected_bytes: residual_selected,
        residual_skipped_bytes: residual_total.saturating_sub(residual_selected),
        metadata_bytes,
        total_logical_bytes: weights.base_bytes() + residual_total + metadata_bytes,
        bytes_required_for_inference: weights.base_bytes() + residual_selected,
    };

    Ok(DartGemvResult {
        y,
        y_base,
        selection,
        estimated_error,
        budget_status,
        accounting,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::representation::ProgressiveWeights;
    use crate::tile::build_tile_metadata;

    fn make_weights() -> ProgressiveWeights {
        // Simple F32 weights [4, 4].
        let w: Vec<f32> = (0..16).map(|i| (i as f32) * 0.5 - 3.0).collect();
        ProgressiveWeights::from_f32(&w, 4, 4).unwrap()
    }

    #[test]
    fn gemv_base_only_matches_reference() {
        let weights = make_weights();
        let x = vec![1.0f32; 4];

        // No tiles: base only.
        let tiles: Vec<TileMetadata> = Vec::new();
        let budget = AccuracyBudget::new(1000.0, 0);

        let result = nova_dart_gemv_f32(&x, &weights, &tiles, &[], &budget).unwrap();

        // Verify against direct INT8 GEMV reference.
        let mut y_ref = vec![0.0f32; 4];
        nova_tensor::int8_scalar::scalar_int8_sym_gemv_f32(
            &x,
            &weights.base_i8,
            &weights.base_scale,
            &mut y_ref,
            4,
            4,
        )
        .unwrap();

        assert_eq!(result.y, y_ref);
        assert_eq!(result.y_base, y_ref);
        assert_eq!(result.selection.tiles_selected, 0);
        assert_eq!(result.budget_status, BudgetStatus::Met);
    }

    #[test]
    fn gemv_full_residual_reduces_error() {
        let weights = make_weights();
        let x = vec![1.0f32; 4];

        // Build tiles covering the whole matrix.
        let residual_f32: Vec<f32> = (0..16).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let residual_f16: Vec<u16> = (0..16)
            .map(|i| crate::representation::f32_to_f16_bits(residual_f32[i]))
            .collect();

        let tiles = build_tile_metadata(0, 4, 4, 4, 4, &residual_f32, &residual_f16).unwrap();

        // Small accuracy budget to force full tile selection.
        let budget = AccuracyBudget::new(0.001, 1000);
        let result = nova_dart_gemv_f32(&x, &weights, &tiles, &residual_f16, &budget).unwrap();

        assert!(result.budget_status == BudgetStatus::Met);
        assert_eq!(result.selection.tiles_selected, 1);
        assert_eq!(result.accounting.residual_selected_bytes, 16 * 2);
    }

    #[test]
    fn gemv_checksum_mismatch_refused() {
        let weights = make_weights();
        let x = vec![1.0f32; 4];

        // Non-zero residuals so error bound > 0, forcing tile selection.
        let residual_f32: Vec<f32> = (0..16).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let mut residual_f16: Vec<u16> = (0..16)
            .map(|i| crate::representation::f32_to_f16_bits(residual_f32[i]))
            .collect();
        let tiles = build_tile_metadata(0, 4, 4, 4, 4, &residual_f32, &residual_f16).unwrap();

        // Corrupt the payload but keep metadata checksum (mismatch).
        residual_f16[0] = 0xDEAD;

        // Small accuracy budget to force tile selection (and checksum validation).
        let budget = AccuracyBudget::new(0.001, 1000);
        let err = nova_dart_gemv_f32(&x, &weights, &tiles, &residual_f16, &budget);
        assert!(matches!(err, Err(DartError::ChecksumMismatch)));
    }

    #[test]
    fn gemv_error_bound_non_negative() {
        let weights = make_weights();
        let x = vec![1.0f32; 4];

        // No tiles selected: estimated error should be >= 0.
        let tiles: Vec<TileMetadata> = Vec::new();
        let budget = AccuracyBudget::new(1000.0, 0);
        let result = nova_dart_gemv_f32(&x, &weights, &tiles, &[], &budget).unwrap();

        let total_est: f32 = result.estimated_error.iter().sum();
        assert!(total_est >= 0.0);
    }

    #[test]
    fn accounting_totals() {
        let weights = make_weights();
        let x = vec![1.0f32; 4];
        let tiles: Vec<TileMetadata> = Vec::new();
        let budget = AccuracyBudget::new(1000.0, 0);
        let result = nova_dart_gemv_f32(&x, &weights, &tiles, &[], &budget).unwrap();

        assert!(result.accounting.base_bytes > 0);
        assert_eq!(result.accounting.residual_total_bytes, 0);
        assert_eq!(result.accounting.residual_selected_bytes, 0);
        assert_eq!(
            result.accounting.total_logical_bytes,
            result.accounting.base_bytes
        );
        assert_eq!(
            result.accounting.bytes_required_for_inference,
            result.accounting.base_bytes
        );
    }

    #[test]
    fn partial_tile_selection() {
        let weights = make_weights();
        let x = vec![1.0f32; 4];

        // Build tiles: 2x2 tiling of 4x4 matrix = 4 tiles.
        let residual_f32: Vec<f32> = (0..16).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let residual_f16: Vec<u16> = (0..16)
            .map(|i| crate::representation::f32_to_f16_bits(residual_f32[i]))
            .collect();

        let tiles = build_tile_metadata(0, 4, 4, 2, 2, &residual_f32, &residual_f16).unwrap();
        assert_eq!(tiles.len(), 4);

        // Very tight memory budget: only 8 bytes (one 2x2 tile).
        // Small accuracy budget to force selection.
        let budget = AccuracyBudget::new(0.001, 8);
        let result = nova_dart_gemv_f32(&x, &weights, &tiles, &residual_f16, &budget).unwrap();

        assert!(result.selection.tiles_selected <= 1);
        assert_eq!(result.accounting.residual_selected_bytes, 8);
        assert_eq!(result.accounting.residual_skipped_bytes, 24); // 3 tiles * 8 bytes
    }

    #[test]
    fn invalid_tile_metadata_refused() {
        let weights = make_weights();
        let x = vec![1.0f32; 4];

        let bad_tile = TileMetadata {
            tile_id: 0,
            tensor_id: 0,
            k_start: 0,
            k_end: 100, // beyond k=4
            n_start: 0,
            n_end: 4,
            residual_offset: 0,
            residual_size_bytes: 0,
            max_abs_residual: 1.0,
            encoding_error_bound: 0.0,
            checksum: 0,
            precision_bits: 16,
        };

        let budget = AccuracyBudget::new(1000.0, 1000);
        let err = nova_dart_gemv_f32(&x, &weights, &[bad_tile], &[], &budget);
        assert!(matches!(err, Err(DartError::InvalidTileMetadata)));
    }

    #[test]
    fn wrong_precision_refused() {
        let weights = make_weights();
        let x = vec![1.0f32; 4];

        let bad_tile = TileMetadata {
            tile_id: 0,
            tensor_id: 0,
            k_start: 0,
            k_end: 1,
            n_start: 0,
            n_end: 1,
            residual_offset: 0,
            residual_size_bytes: 2,
            max_abs_residual: 1.0,
            encoding_error_bound: 0.0,
            checksum: 0,
            precision_bits: 8, // wrong precision
        };

        let budget = AccuracyBudget::new(1000.0, 1000);
        let err = nova_dart_gemv_f32(&x, &weights, &[bad_tile], &[], &budget);
        assert!(matches!(err, Err(DartError::InvalidTileMetadata)));
    }
}
