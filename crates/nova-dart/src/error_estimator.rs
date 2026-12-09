//! C-1 — Activation-Weighted Error Estimation for NOVA-DART.
//!
//! For Y = X W, the base result is Y_base = X W_base. Each residual tile
//! contributes error if not loaded. We compute a conservative bound:
///
/// \[ E_{t,j} \leq \sum_{k \in t} |X_k| \cdot |R_{k,j}| \]
///
/// When the residual payload is not in RAM, we use metadata-only:
///
/// \[ E_{t,j} \leq \|X_t\|_1 \cdot \max_{k \in t} |R_{k,j}| \]
///
/// Plus the F16 encoding error bound for the tile. The total estimated
/// error for output j is the sum over skipped tiles.

use crate::tile::TileMetadata;

/// Error contribution estimate for one output element from one tile.
#[derive(Debug, Clone)]
pub struct TileErrorEstimate {
    pub tile_id: u64,
    /// Per-output-element error bound vector, length `n` (full output dim),
    /// but only entries in the tile's N range are meaningful.
    pub per_output_bound: Vec<f32>,
    /// Total L1 error bound summed over all outputs in this tile's N range.
    pub total_bound: f32,
    /// Maximum per-output error bound in this tile.
    pub max_per_output_bound: f32,
}

/// Estimator for residual tile error bounds.
#[derive(Debug, Clone)]
pub struct ErrorEstimator {
    /// K dimension.
    pub k: usize,
    /// N dimension.
    pub n: usize,
}

impl ErrorEstimator {
    pub fn new(k: usize, n: usize) -> Self {
        Self { k, n }
    }

    /// Estimate the error bound for one tile given the activations and the
    /// tile's metadata (max abs residual). Uses the L1-norm bound:
    ///
    /// \[ E_{t,j} \leq \sum_{k \in t} |X_k| \cdot \max_{k' \in t} |R_{k',j}|
    /// \]
    ///
    /// When we don't have per-element residual values, we use the tile's
    /// max_abs_residual as a uniform bound for all elements in the tile:
    ///
    /// \[ E_{t,j} \leq \max_{k' \in t} |R_{k',j}| \cdot \sum_{k \in t} |X_k|
    /// \]
    ///
    /// This is conservative: it overestimates when residuals vary within
    /// the tile.
    pub fn estimate_tile_error_metadata_only(
        &self,
        activations: &[f32], // length k
        tile: &TileMetadata,
    ) -> TileErrorEstimate {
        // L1 norm of activations over the tile's K range.
        let mut act_l1: f32 = 0.0;
        for kk in tile.k_start..tile.k_end {
            act_l1 += activations[kk].abs();
        }

        // Max abs residual in the tile (from metadata).
        let max_res = tile.max_abs_residual;

        // Per-output bound: act_l1 * max_res (same for all j in tile's N range).
        // Plus F16 encoding error bound.
        let enc_bound = tile.encoding_error_bound;

        let mut per_output = vec![0.0f32; self.n];
        for j in tile.n_start..tile.n_end {
            // Error for output j from this tile:
            // sum over k in tile of |X_k| * |R_kj| <= act_l1 * max_res
            // plus encoding error contribution.
            per_output[j] = act_l1 * max_res + enc_bound;
        }

        let total_bound: f32 = per_output[tile.n_start..tile.n_end].iter().sum();
        let max_per_output_bound = per_output[tile.n_start..tile.n_end]
            .iter()
            .cloned()
            .fold(0.0f32, f32::max);

        TileErrorEstimate {
            tile_id: tile.tile_id,
            per_output_bound: per_output,
            total_bound,
            max_per_output_bound,
        }
    }

    /// Estimate the error bound for one tile given the actual residual
    /// F32 values (more precise than metadata-only).
    pub fn estimate_tile_error_with_residuals(
        &self,
        activations: &[f32], // length k
        residuals: &[f32],   // [k, n] row-major
        tile: &TileMetadata,
    ) -> TileErrorEstimate {
        let mut per_output = vec![0.0f32; self.n];

        for j in tile.n_start..tile.n_end {
            let mut acc: f32 = 0.0;
            for kk in tile.k_start..tile.k_end {
                acc += activations[kk].abs() * residuals[kk * self.n + j].abs();
            }
            // Add F16 encoding error bound (conservative: same for all j).
            acc += tile.encoding_error_bound;
            per_output[j] = acc;
        }

        let total_bound: f32 = per_output[tile.n_start..tile.n_end].iter().sum();
        let max_per_output_bound = per_output[tile.n_start..tile.n_end]
            .iter()
            .cloned()
            .fold(0.0f32, f32::max);

        TileErrorEstimate {
            tile_id: tile.tile_id,
            per_output_bound: per_output,
            total_bound,
            max_per_output_bound,
        }
    }

    /// Combine per-tile estimates into a total error bound vector (length n).
    /// Skipped tiles contribute their bound; selected tiles contribute 0.
    pub fn combine_bounds(
        &self,
        estimates: &[TileErrorEstimate],
        selected_tile_ids: &std::collections::HashSet<u64>,
    ) -> Vec<f32> {
        let mut total = vec![0.0f32; self.n];
        for est in estimates {
            if selected_tile_ids.contains(&est.tile_id) {
                continue; // selected: residual applied, no error from this tile
            }
            for j in 0..self.n {
                total[j] += est.per_output_bound[j];
            }
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use crate::tile::TileMetadata;

    fn make_tile(tile_id: u64, k_start: usize, k_end: usize, n_start: usize, n_end: usize, max_res: f32) -> TileMetadata {
        TileMetadata {
            tile_id,
            tensor_id: 0,
            k_start,
            k_end,
            n_start,
            n_end,
            residual_offset: 0,
            residual_size_bytes: 0,
            max_abs_residual: max_res,
            encoding_error_bound: 0.001,
            checksum: 0,
            precision_bits: 16,
        }
    }

    #[test]
    fn metadata_only_bound_is_conservative() {
        let k = 4;
        let n = 4;
        let estimator = ErrorEstimator::new(k, n);

        // Activations: all 1.0
        let activations = vec![1.0f32; k];

        // Residuals: known values
        let residuals: Vec<f32> = (0..(k * n))
            .map(|i| (i as f32) * 0.5 - 3.0)
            .collect();

        // Tile covering all elements.
        let tile = make_tile(0, 0, k, 0, n, 5.0);

        // Metadata-only bound: act_l1 * max_res + enc_bound
        // act_l1 = 4, max_res = 5.0 => bound = 20.0 + 0.001 per output
        let est_meta = estimator.estimate_tile_error_metadata_only(&activations, &tile);

        // Precise bound: sum over k of |X_k| * |R_kj|
        let est_precise = estimator.estimate_tile_error_with_residuals(&activations, &residuals, &tile);

        // Metadata-only should be >= precise (conservative).
        for j in 0..n {
            assert!(
                est_meta.per_output_bound[j] >= est_precise.per_output_bound[j],
                "metadata-only bound not conservative at output {}: {} vs {}",
                j,
                est_meta.per_output_bound[j],
                est_precise.per_output_bound[j]
            );
        }
    }

    #[test]
    fn combine_bounds_excludes_selected() {
        let k = 2;
        let n = 2;
        let estimator = ErrorEstimator::new(k, n);

        let activations = vec![1.0f32; k];
        let tile1 = make_tile(1, 0, 1, 0, 1, 2.0);
        let tile2 = make_tile(2, 1, 2, 1, 2, 3.0);

        let est1 = estimator.estimate_tile_error_metadata_only(&activations, &tile1);
        let est2 = estimator.estimate_tile_error_metadata_only(&activations, &tile2);

        let mut selected = HashSet::new();
        selected.insert(1); // select tile 1

        let combined = estimator.combine_bounds(&[est1, est2], &selected);

        // tile 1 contributes 0, tile 2 contributes its bound.
        assert_eq!(combined[0], 0.0); // tile 2 covers n=1 only
        assert!(combined[1] > 0.0); // tile 2 contributes to n=1
    }

    #[test]
    fn empty_selection_all_bounds() {
        let k = 2;
        let n = 2;
        let estimator = ErrorEstimator::new(k, n);
        let activations = vec![1.0f32; k];
        let tile = make_tile(1, 0, k, 0, n, 2.0);
        let est = estimator.estimate_tile_error_metadata_only(&activations, &tile);

        let combined = estimator.combine_bounds(&[est], &HashSet::new());
        // All outputs should have the bound.
        for j in 0..n {
            assert!(combined[j] > 0.0);
        }
    }
}
