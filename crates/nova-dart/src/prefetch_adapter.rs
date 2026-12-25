//! C-2 — Prefetch Adapter for NOVA-DART.
//!
//! Tracks prefetch effectiveness for NOVA-DART residual tile loading.
//! Integrates with B-4's [`PrefetchPlanner`] conceptually: the adapter
//! records which tiles were predicted, which were actually used, and
//! computes useful/wasted prefetch rates.

use std::collections::BTreeSet;

use nova_mem::cache::TileKey;

/// Statistics for prefetch effectiveness.
#[derive(Debug, Clone, Default)]
pub struct PrefetchEffectiveness {
    /// Total prefetch requests issued.
    pub total_prefetches: u64,
    /// Prefetches where the tile was actually used (hit in computation).
    pub useful_prefetches: u64,
    /// Prefetches where the tile was never used (wasted).
    pub wasted_prefetches: u64,
    /// Tiles already in cache when prefetch was attempted.
    pub cache_hits: u64,
    /// Prefetches refused due to budget or queue limits.
    pub refused: u64,
    /// Prefetches that failed (corrupt payload, etc.).
    pub failures: u64,
    /// Bytes successfully prefetched.
    pub bytes_prefetched: u64,
}

/// Adapter for tracking prefetch effectiveness in NOVA-DART.
///
/// Works alongside B-4's [`PrefetchPlanner`](nova_runtime::prefetch::PrefetchPlanner)
/// to measure useful vs wasted prefetch rates.
pub struct ResidualPrefetchAdapter {
    /// Tiles that have been prefetched but not yet used/consumed.
    prefetched_pending: BTreeSet<TileKey>,
    /// Effectiveness statistics.
    stats: PrefetchEffectiveness,
}

impl ResidualPrefetchAdapter {
    /// Create a new prefetch adapter with default limits.
    pub fn new() -> Self {
        Self {
            prefetched_pending: BTreeSet::new(),
            stats: PrefetchEffectiveness::default(),
        }
    }

    /// Register tiles that were prefetched. Call this after the planner
    /// has issued prefetch requests.
    pub fn register_prefetched(&mut self, tile_ids: &[u64], bytes_per_tile: u64) {
        for &tile_id in tile_ids {
            let key = TileKey {
                model_fingerprint: 0,
                tensor_id: 0,
                tile_offset: tile_id,
            };
            self.prefetched_pending.insert(key);
        }
        self.stats.total_prefetches = self
            .stats
            .total_prefetches
            .saturating_add(tile_ids.len() as u64);
        self.stats.bytes_prefetched = self
            .stats
            .bytes_prefetched
            .saturating_add(tile_ids.len() as u64 * bytes_per_tile);
    }

    /// Record that a prefetched tile was used in computation.
    pub fn mark_used(&mut self, tile_id: u64) {
        let key = TileKey {
            model_fingerprint: 0,
            tensor_id: 0,
            tile_offset: tile_id,
        };
        self.prefetched_pending.remove(&key);
        self.stats.useful_prefetches = self.stats.useful_prefetches.saturating_add(1);
    }

    /// Record that a prefetched tile was never used (wasted).
    pub fn mark_wasted(&mut self, tile_id: u64) {
        let key = TileKey {
            model_fingerprint: 0,
            tensor_id: 0,
            tile_offset: tile_id,
        };
        self.prefetched_pending.remove(&key);
        self.stats.wasted_prefetches = self.stats.wasted_prefetches.saturating_add(1);
    }

    /// Number of prefetched tiles still awaiting use or waste classification.
    pub fn pending_count(&self) -> usize {
        self.prefetched_pending.len()
    }

    /// Record a cache hit during prefetch.
    pub fn record_cache_hit(&mut self) {
        self.stats.cache_hits = self.stats.cache_hits.saturating_add(1);
    }

    /// Record a refused prefetch (budget or queue limit).
    pub fn record_refused(&mut self) {
        self.stats.refused = self.stats.refused.saturating_add(1);
    }

    /// Record a failed prefetch (corrupt payload, etc.).
    pub fn record_failure(&mut self) {
        self.stats.failures = self.stats.failures.saturating_add(1);
    }

    /// Prefetch hit rate: useful / total prefetches (0.0 if no prefetches).
    pub fn prefetch_hit_rate(&self) -> f64 {
        if self.stats.total_prefetches == 0 {
            0.0
        } else {
            self.stats.useful_prefetches as f64 / self.stats.total_prefetches as f64
        }
    }

    /// Wasted prefetch rate: wasted / total prefetches (0.0 if no prefetches).
    pub fn wasted_prefetch_rate(&self) -> f64 {
        if self.stats.total_prefetches == 0 {
            0.0
        } else {
            self.stats.wasted_prefetches as f64 / self.stats.total_prefetches as f64
        }
    }

    /// Cache hit rate from prefetch attempts.
    pub fn cache_hit_rate(&self) -> f64 {
        let total = self.stats.cache_hits + self.stats.total_prefetches;
        if total == 0 {
            0.0
        } else {
            self.stats.cache_hits as f64 / total as f64
        }
    }

    /// Prefetch statistics.
    pub fn stats(&self) -> &PrefetchEffectiveness {
        &self.stats
    }

    /// Whether prefetch is beneficial (hit rate > wasted rate).
    pub fn is_prefetch_beneficial(&self) -> bool {
        self.prefetch_hit_rate() > self.wasted_prefetch_rate()
    }
}

impl Default for ResidualPrefetchAdapter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefetch_effectiveness_tracking() {
        let mut adapter = ResidualPrefetchAdapter::new();

        // Simulate: prefetch 2 tiles, use 1, waste 1.
        adapter.register_prefetched(&[1, 2], 8);
        assert_eq!(adapter.pending_count(), 2);
        adapter.mark_used(1);
        assert_eq!(adapter.pending_count(), 1);
        adapter.mark_wasted(2);
        assert_eq!(adapter.pending_count(), 0);

        assert!((adapter.prefetch_hit_rate() - 0.5).abs() < 0.001);
        assert!((adapter.wasted_prefetch_rate() - 0.5).abs() < 0.001);
        assert!(!adapter.is_prefetch_beneficial()); // equal rates, not beneficial
    }

    #[test]
    fn prefetch_beneficial_when_hits_exceed_waste() {
        let mut adapter = ResidualPrefetchAdapter::new();
        adapter.register_prefetched(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 8);
        for i in 1..=8 {
            adapter.mark_used(i);
        }
        for i in 9..=10 {
            adapter.mark_wasted(i);
        }

        assert!((adapter.prefetch_hit_rate() - 0.8).abs() < 0.001);
        assert!((adapter.wasted_prefetch_rate() - 0.2).abs() < 0.001);
        assert!(adapter.is_prefetch_beneficial());
    }

    #[test]
    fn no_prefetches_zero_rates() {
        let adapter = ResidualPrefetchAdapter::new();
        assert_eq!(adapter.prefetch_hit_rate(), 0.0);
        assert_eq!(adapter.wasted_prefetch_rate(), 0.0);
        assert!(!adapter.is_prefetch_beneficial());
    }

    #[test]
    fn cache_hit_and_refused_tracking() {
        let mut adapter = ResidualPrefetchAdapter::new();
        adapter.record_cache_hit();
        adapter.record_cache_hit();
        adapter.record_refused();
        adapter.record_failure();

        assert_eq!(adapter.stats().cache_hits, 2);
        assert_eq!(adapter.stats().refused, 1);
        assert_eq!(adapter.stats().failures, 1);
        assert!((adapter.cache_hit_rate() - 1.0).abs() < 0.001);
    }
}
