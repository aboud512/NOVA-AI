//! C-1 — Adaptive Tile Selection for NOVA-DART.
//!
//! Greedy selection of residual tiles: picks tiles with the highest error
//! reduction per byte of residual payload, subject to memory and accuracy
//! budgets. Selection is deterministic given the same inputs.

use std::collections::HashSet;

use crate::error::DartError;
use crate::tile::TileMetadata;

/// One candidate tile for selection, with its score and cost.
#[derive(Debug, Clone)]
pub struct TileCandidate {
    pub tile_id: u64,
    /// Estimated total error reduction if this tile is selected (sum of
    /// per-output bounds).
    pub error_reduction: f32,
    /// Residual payload size in bytes.
    pub size_bytes: usize,
    /// Score = error_reduction / size_bytes (higher = more valuable).
    pub score: f32,
}

/// Result of adaptive tile selection.
#[derive(Debug, Clone)]
pub struct SelectionResult {
    /// Selected tile IDs.
    pub selected: HashSet<u64>,
    /// Total residual bytes used by selected tiles.
    pub residual_bytes_used: usize,
    /// Total residual bytes skipped (not selected).
    pub residual_bytes_skipped: usize,
    /// Number of tiles selected.
    pub tiles_selected: usize,
    /// Total number of tiles available.
    pub tiles_total: usize,
}

/// Greedy adaptive tile selector.
#[derive(Debug, Clone)]
pub struct AdaptiveSelector {
    /// Maximum residual bytes that may be loaded.
    pub max_residual_bytes: usize,
}

impl AdaptiveSelector {
    pub fn new(max_residual_bytes: usize) -> Self {
        Self { max_residual_bytes }
    }

    /// Select tiles greedily by error reduction per byte, subject to the
    /// memory budget. Deterministic: ties broken by tile_id ascending.
    pub fn select(
        &self,
        candidates: &[TileCandidate],
    ) -> Result<SelectionResult, DartError> {
        // Sort by score descending, then tile_id ascending for determinism.
        let mut sorted: Vec<&TileCandidate> = candidates.iter().collect();
        sorted.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.tile_id.cmp(&b.tile_id))
        });

        let mut selected = HashSet::new();
        let mut used_bytes: usize = 0;
        let total_bytes: usize = candidates.iter().map(|c| c.size_bytes).sum();

        for c in &sorted {
            if used_bytes + c.size_bytes <= self.max_residual_bytes {
                selected.insert(c.tile_id);
                used_bytes += c.size_bytes;
            }
        }

        let selected_len = selected.len();

        Ok(SelectionResult {
            selected,
            residual_bytes_used: used_bytes,
            residual_bytes_skipped: total_bytes.saturating_sub(used_bytes),
            tiles_selected: selected_len,
            tiles_total: candidates.len(),
        })
    }

    /// Select tiles to meet an accuracy budget: keeps adding tiles (greedy
    /// by score) until either the estimated error bound is within budget
    /// or the memory budget is exhausted or all tiles are selected.
    ///
    /// Returns the selection and whether the accuracy budget was met.
    pub fn select_with_accuracy_budget(
        &self,
        candidates: &[TileCandidate],
        total_error_bound: f32,
        accuracy_budget: f32,
    ) -> Result<(SelectionResult, bool), DartError> {
        if total_error_bound <= accuracy_budget {
            // No tiles needed.
            return Ok((
                SelectionResult {
                    selected: HashSet::new(),
                    residual_bytes_used: 0,
                    residual_bytes_skipped: candidates.iter().map(|c| c.size_bytes).sum(),
                    tiles_selected: 0,
                    tiles_total: candidates.len(),
                },
                true,
            ));
        }

        let mut sorted: Vec<&TileCandidate> = candidates.iter().collect();
        sorted.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.tile_id.cmp(&b.tile_id))
        });

        let mut selected = HashSet::new();
        let mut used_bytes: usize = 0;
        let total_bytes: usize = candidates.iter().map(|c| c.size_bytes).sum();

        let mut remaining_error = total_error_bound;

        for c in &sorted {
            if remaining_error <= accuracy_budget {
                break;
            }
            if used_bytes + c.size_bytes <= self.max_residual_bytes {
                selected.insert(c.tile_id);
                used_bytes += c.size_bytes;
                remaining_error -= c.error_reduction;
                if remaining_error < 0.0 {
                    remaining_error = 0.0;
                }
            }
        }

        let selected_len = selected.len();
        let met = remaining_error <= accuracy_budget;

        Ok((
            SelectionResult {
                selected,
                residual_bytes_used: used_bytes,
                residual_bytes_skipped: total_bytes.saturating_sub(used_bytes),
                tiles_selected: selected_len,
                tiles_total: candidates.len(),
            },
            met,
        ))
    }
}

/// Build tile candidates from error estimates and metadata.
pub fn build_candidates(
    estimates: &[crate::error_estimator::TileErrorEstimate],
    metadatas: &[TileMetadata],
) -> Result<Vec<TileCandidate>, DartError> {
    let meta_by_id: std::collections::HashMap<u64, &TileMetadata> =
        metadatas.iter().map(|m| (m.tile_id, m)).collect();

    let mut candidates = Vec::with_capacity(estimates.len());
    for est in estimates {
        let meta = meta_by_id
            .get(&est.tile_id)
            .ok_or(DartError::InvalidTileMetadata)?;
        let score = if meta.residual_size_bytes > 0 {
            est.total_bound / (meta.residual_size_bytes as f32)
        } else {
            f32::INFINITY // zero-size tile: always select
        };
        candidates.push(TileCandidate {
            tile_id: est.tile_id,
            error_reduction: est.total_bound,
            size_bytes: meta.residual_size_bytes,
            score,
        });
    }

    Ok(candidates)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error_estimator::TileErrorEstimate;
    use crate::tile::TileMetadata;

    fn make_candidate(tile_id: u64, error_reduction: f32, size_bytes: usize) -> TileCandidate {
        TileCandidate {
            tile_id,
            error_reduction,
            size_bytes,
            score: if size_bytes > 0 {
                error_reduction / (size_bytes as f32)
            } else {
                f32::INFINITY
            },
        }
    }

    #[test]
    fn greedy_selects_highest_score_first() {
        let selector = AdaptiveSelector::new(100);
        let candidates = vec![
            make_candidate(1, 10.0, 100),   // score 0.1
            make_candidate(2, 100.0, 10),   // score 10.0 - selected first
            make_candidate(3, 50.0, 50),    // score 1.0
        ];
        let result = selector.select(&candidates).unwrap();
        assert!(result.selected.contains(&2));
        assert!(result.tiles_selected <= 3);
    }

    #[test]
    fn memory_budget_respected() {
        let selector = AdaptiveSelector::new(10); // only 10 bytes
        let candidates = vec![
            make_candidate(1, 100.0, 20), // too big
            make_candidate(2, 50.0, 5),   // fits
            make_candidate(3, 25.0, 5),   // fits
        ];
        let result = selector.select(&candidates).unwrap();
        assert_eq!(result.residual_bytes_used, 10);
        assert!(result.selected.contains(&2));
        assert!(result.selected.contains(&3));
        assert!(!result.selected.contains(&1));
    }

    #[test]
    fn accuracy_budget_met() {
        let selector = AdaptiveSelector::new(1000);
        let candidates = vec![
            make_candidate(1, 100.0, 10),
            make_candidate(2, 50.0, 10),
        ];
        let (result, met) = selector
            .select_with_accuracy_budget(&candidates, 150.0, 10.0)
            .unwrap();
        // total error 150, need to reduce to <= 10. Tile 1 reduces 100, tile 2 reduces 50.
        // After both: 0 <= 10. Both should be selected.
        assert!(met);
        assert_eq!(result.tiles_selected, 2);
    }

    #[test]
    fn accuracy_budget_unmet() {
        let selector = AdaptiveSelector::new(5); // can only fit 5 bytes
        let candidates = vec![make_candidate(1, 100.0, 10)]; // too big
        let (result, met) = selector
            .select_with_accuracy_budget(&candidates, 100.0, 10.0)
            .unwrap();
        assert!(!met);
        assert_eq!(result.tiles_selected, 0);
    }

    #[test]
    fn no_tiles_needed_when_budget_already_met() {
        let selector = AdaptiveSelector::new(100);
        let candidates = vec![make_candidate(1, 100.0, 10)];
        let (result, met) = selector
            .select_with_accuracy_budget(&candidates, 5.0, 10.0)
            .unwrap();
        assert!(met);
        assert_eq!(result.tiles_selected, 0);
    }

    #[test]
    fn deterministic_selection() {
        let selector = AdaptiveSelector::new(50);
        let candidates = vec![
            make_candidate(1, 50.0, 25), // score 2.0
            make_candidate(2, 50.0, 25), // score 2.0 - tie
        ];
        let result1 = selector.select(&candidates).unwrap();
        let result2 = selector.select(&candidates).unwrap();
        assert_eq!(result1.selected, result2.selected);
        // Tile 1 should be selected first (lower id wins tie).
        assert!(result1.selected.contains(&1));
    }

    #[test]
    fn build_candidates_from_estimates() {
        let estimates = vec![TileErrorEstimate {
            tile_id: 1,
            per_output_bound: vec![10.0, 20.0],
            total_bound: 30.0,
            max_per_output_bound: 20.0,
        }];
        let metadatas = vec![TileMetadata {
            tile_id: 1,
            tensor_id: 0,
            k_start: 0,
            k_end: 2,
            n_start: 0,
            n_end: 2,
            residual_offset: 0,
            residual_size_bytes: 8,
            max_abs_residual: 5.0,
            encoding_error_bound: 0.001,
            checksum: 0,
            precision_bits: 16,
        }];
        let candidates = build_candidates(&estimates, &metadatas).unwrap();
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].error_reduction, 30.0);
        assert_eq!(candidates[0].size_bytes, 8);
        assert!((candidates[0].score - 3.75).abs() < 0.001);
    }
}
