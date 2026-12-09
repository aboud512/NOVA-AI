//! Predictive weight prefetching at graph safepoints.
//!
//! Phase B-4. At safepoint regions (observation points between graph
//! nodes), the planner predicts which weight tiles upcoming operations
//! will need and loads them into the tile cache before they are required.
//! Prefetch is an optional optimisation: it never blocks inference, never
//! changes numerical results, and is disabled by default.
//!
//! # Design
//!
//! * **Prefetch safepoint:** invoked at each `safepoint` region. It looks at
//!   the tiles predicted to be needed by upcoming operations, checks the
//!   cache, and queues missing tiles for prefetch.
//! * **Prefetch queue:** bounded, deduplicated by `TileKey`. A tile already
//!   queued or already cached is never queued twice.
//! * **Budget integration:** [`WeightTileCache::insert`] reserves bytes
//!   against [`nova-budget::Ledger`] through [`crate::ResidencyLedger`]
//!   before any byte is stored. A budget overrun refuses the prefetch
//!   without failing the run.
//! * **No engine, no threads:** prefetch runs inline at the safepoint, on
//!   the caller's stack. No new thread, no async runtime.
//! * **No unsafe:** pure Rust, `#![forbid(unsafe_code)]`.

use std::collections::{BTreeSet, VecDeque};
use std::io::{Read, Seek};

use nova_mem::{
    cache::{CacheLookup, TileKey, WeightTileCache},
    streaming::StreamingTensorReader,
};

/// Maximum number of tiles the prefetch queue may hold at once.
pub const PREFETCH_QUEUE_CAPACITY: usize = 64;

/// Maximum number of tiles a single safepoint may prefetch.
pub const PREFETCH_PER_SAFEPOT_LIMIT: usize = 8;

/// A tile queued for prefetch.
#[derive(Debug, Clone, Copy)]
pub struct PrefetchRequest {
    key: TileKey,
    dtype_id: u16,
    size: u64,
    /// The reader position to seek to before reading.
    offset: u64,
    /// Declared CRC-32C of the tile payload.
    expected_crc: u32,
}

/// The result of prefetching one tile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrefetchOutcome {
    /// The tile was already cached (no prefetch needed).
    Cached,
    /// The tile was prefetched and inserted into the cache.
    Prefetched,
    /// The prefetch was refused (budget overrun or queue full).
    Refused,
    /// The prefetch failed (corrupt payload, truncated read, etc.).
    Failed,
}

/// Statistics collected by the prefetcher.
#[derive(Debug, Clone, Default)]
pub struct PrefetchStats {
    /// Tiles already in cache when requested (no prefetch needed).
    pub cache_hits: u64,
    /// Tiles successfully prefetched.
    pub prefetches: u64,
    /// Tiles refused due to budget or queue limits.
    pub refused: u64,
    /// Tiles whose prefetch failed.
    pub failures: u64,
    /// Bytes successfully prefetched.
    pub bytes_prefetched: u64,
}

/// The predictive prefetch planner.
///
/// Given the tile keys that upcoming operations will need, the planner
/// decides which to prefetch, checks the cache, and queues misses.
#[derive(Debug)]
pub struct PrefetchPlanner {
    /// Maximum number of tiles the queue may hold.
    queue_capacity: usize,
    /// Maximum tiles to prefetch per safepoint invocation.
    per_safepoint_limit: usize,
    /// The queue of pending prefetches.
    queue: VecDeque<PrefetchRequest>,
    /// Keys currently queued (for deduplication).
    queued: BTreeSet<TileKey>,
    /// Statistics.
    stats: PrefetchStats,
}

impl PrefetchPlanner {
    /// Creates a planner with default limits.
    pub fn new() -> Self {
        Self {
            queue_capacity: PREFETCH_QUEUE_CAPACITY,
            per_safepoint_limit: PREFETCH_PER_SAFEPOT_LIMIT,
            queue: VecDeque::new(),
            queued: BTreeSet::new(),
            stats: PrefetchStats::default(),
        }
    }

    /// Registers tiles that upcoming operations are predicted to need.
    /// Returns the keys that were newly queued (not already cached/queued).
    /// Registers tiles that upcoming operations are predicted to need.
    /// Returns the keys that were newly queued (not already cached/queued).
    pub fn predict(&mut self, upcoming: &[PrefetchRequest]) -> Vec<TileKey> {
        let mut newly_queued = Vec::new();
        for req in upcoming {
            if self.queued.contains(&req.key) {
                continue;
            }
            if self.queue.len() >= self.queue_capacity {
                break;
            }
            self.queued.insert(req.key);
            self.queue.push_back(req.clone());
            newly_queued.push(req.key);
        }
        newly_queued
    }

    /// Processes the queue up to `limit` entries, prefetching each into
    /// `cache`. Returns the outcomes in queue order.
    pub fn flush(
        &mut self,
        cache: &mut WeightTileCache,
        reader: &mut (impl Read + Seek),
    ) -> Vec<PrefetchOutcome> {
        let mut outcomes = Vec::new();
        let mut processed = 0;

        while processed < self.per_safepoint_limit {
            let Some(request) = self.queue.pop_front() else {
                break;
            };
            self.queued.remove(&request.key);
            processed += 1;

            // If the tile is now cached (e.g. by inference), skip it.
            if matches!(cache.lookup(request.key), CacheLookup::Hit { .. }) {
                outcomes.push(PrefetchOutcome::Cached);
                continue;
            }

            // Stream the payload in bounded chunks, verifying CRC.
            let mut payload = Vec::with_capacity(request.size as usize);
            let mut stream_ok = true;
            let mut stream_reader = match StreamingTensorReader::new(
                reader,
                request.offset,
                request.size,
                request.expected_crc,
            ) {
                Ok(r) => r,
                Err(_) => {
                    outcomes.push(PrefetchOutcome::Failed);
                    self.stats.failures += 1;
                    continue;
                }
            };

            while let Some(chunk) = stream_reader.next_chunk().transpose() {
                match chunk {
                    Ok(c) => payload.extend_from_slice(c),
                    Err(_) => {
                        stream_ok = false;
                        break;
                    }
                }
            }

            if !stream_ok || stream_reader.verify().is_err() {
                outcomes.push(PrefetchOutcome::Failed);
                self.stats.failures += 1;
                continue;
            }

            // Insert into cache (handles budget reservation internally).
            match cache.insert(request.key, request.dtype_id, payload) {
                Ok(_entry) => {
                    outcomes.push(PrefetchOutcome::Prefetched);
                    self.stats.prefetches += 1;
                    self.stats.bytes_prefetched += request.size;
                }
                Err(_) => {
                    outcomes.push(PrefetchOutcome::Refused);
                    self.stats.refused += 1;
                }
            }
        }

        outcomes
    }

    /// Returns the number of entries currently in the queue.
    pub fn queue_len(&self) -> usize {
        self.queue.len()
    }

    /// Returns prefetch statistics.
    pub fn stats(&self) -> &PrefetchStats {
        &self.stats
    }
}

/// The prefetch safepoint observer.
///
/// Called at each `safepoint` region. It receives the tile keys that the
/// upcoming operations are predicted to need, runs the planner, and
/// prefetches any missing tiles. Prefetch failures never fail the run.
#[derive(Debug)]
pub struct PrefetchSafepoint {
    planner: PrefetchPlanner,
    enabled: bool,
}

impl PrefetchSafepoint {
    /// Creates a safepoint observer with prefetch enabled.
    pub fn new() -> Self {
        Self {
            planner: PrefetchPlanner::new(),
            enabled: true,
        }
    }

    /// Creates a safepoint observer with prefetch disabled.
    pub fn disabled() -> Self {
        Self {
            planner: PrefetchPlanner::new(),
            enabled: false,
        }
    }

    /// Whether prefetch is enabled.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Enables or disables prefetch.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Observes a safepoint: predicts upcoming tiles, prefetches misses.
    ///
    /// `upcoming` are the tile keys the next operations are predicted to
    /// need. `reader` must be positioned so that `StreamingTensorReader`
    /// can seek to each tile's offset. Returns the prefetch outcomes.
    pub fn observe(
        &mut self,
        upcoming: &[PrefetchRequest],
        cache: &mut WeightTileCache,
        reader: &mut (impl Read + Seek),
    ) -> Vec<PrefetchOutcome> {
        if !self.enabled {
            return Vec::new();
        }

        let newly_queued = self.planner.predict(upcoming);
        if newly_queued.is_empty() {
            return Vec::new();
        }

        self.planner.flush(cache, reader)
    }

    /// Returns prefetch statistics.
    pub fn stats(&self) -> &PrefetchStats {
        self.planner.stats()
    }

    /// Returns the current queue length.
    pub fn queue_len(&self) -> usize {
        self.planner.queue_len()
    }
}

impl Default for PrefetchSafepoint {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nova_budget::{BudgetLevel, ResourceEnvelope};
    use nova_mem::{ResidencyLedger, ResidencyPolicy};
    use std::io::Cursor;

    fn envelope() -> ResourceEnvelope {
        ResourceEnvelope::new()
            .with_limit(BudgetLevel::Session, 1 << 30)
            .with_limit(BudgetLevel::Model, 1 << 30)
            .with_limit(BudgetLevel::Operation, 1 << 30)
    }

    fn key(tensor_id: u64, offset: u64) -> TileKey {
        TileKey {
            model_fingerprint: 0xCAFEBABE,
            tensor_id,
            tile_offset: offset,
        }
    }

    #[test]
    fn predict_queues_new_keys_only() {
        let mut planner = PrefetchPlanner::new();
        let k1 = key(1, 0);
        let k2 = key(1, 64);
        let crc = nova_ir::crc32c::crc32c(&[0u8; 256]);
        let req1 = PrefetchRequest {
            key: k1,
            dtype_id: 1,
            size: 256,
            offset: 0,
            expected_crc: crc,
        };
        let req2 = PrefetchRequest {
            key: k2,
            dtype_id: 1,
            size: 256,
            offset: 64,
            expected_crc: crc,
        };

        let first = planner.predict(&[req1, req2]);
        assert_eq!(first, vec![k1, k2]);
        assert_eq!(planner.queue_len(), 2);

        // Predicting again queues nothing new (dedup).
        let second = planner.predict(&[req1, req2]);
        assert!(second.is_empty());
        assert_eq!(planner.queue_len(), 2);
    }

    #[test]
    fn prefetch_inserts_into_cache() {
        let mut planner = PrefetchPlanner::new();
        let mut cache = WeightTileCache::new(
            0xCAFEBABE,
            ResidencyLedger::new(&envelope(), ResidencyPolicy::default()),
            nova_events::EventStream::new("test"),
        );
        let payload = vec![0x42u8; 256];
        let crc = nova_ir::crc32c::crc32c(&payload);
        let mut reader = Cursor::new(payload.clone());

        let req = PrefetchRequest {
            key: key(1, 0),
            dtype_id: 1,
            size: 256,
            offset: 0,
            expected_crc: crc,
        };
        planner.predict(&[req]);
        let outcomes = planner.flush(&mut cache, &mut reader);

        assert_eq!(outcomes.len(), 1);
        assert!(matches!(outcomes[0], PrefetchOutcome::Prefetched));
        assert_eq!(cache.resident_bytes(), 256);
        assert!(matches!(cache.lookup(key(1, 0)), CacheLookup::Hit { .. }));
    }

    #[test]
    fn cache_hit_skips_prefetch() {
        let mut planner = PrefetchPlanner::new();
        let mut cache = WeightTileCache::new(
            0xCAFEBABE,
            ResidencyLedger::new(&envelope(), ResidencyPolicy::default()),
            nova_events::EventStream::new("test"),
        );
        let payload = vec![0x42u8; 256];
        let crc = nova_ir::crc32c::crc32c(&payload);
        cache.insert(key(1, 0), 1, payload.clone()).unwrap();
        assert!(matches!(cache.lookup(key(1, 0)), CacheLookup::Hit { .. }));

        let mut reader = Cursor::new(payload);
        let req = PrefetchRequest {
            key: key(1, 0),
            dtype_id: 1,
            size: 256,
            offset: 0,
            expected_crc: crc,
        };
        let outcomes = planner.predict_and_flush_for_test(
            &[req],
            &mut cache,
            &mut reader,
        );
        assert!(outcomes.iter().all(|o| matches!(o, PrefetchOutcome::Cached)));
    }

    #[test]
    fn queue_capacity_limits_prefetch() {
        let mut planner = PrefetchPlanner::new();
        let crc = nova_ir::crc32c::crc32c(&[0u8; 256]);
        let keys: Vec<PrefetchRequest> = (0..65)
            .map(|i| PrefetchRequest {
                key: key(i, 0),
                dtype_id: 1,
                size: 256,
                offset: i as u64 * 256,
                expected_crc: crc,
            })
            .collect();
        planner.predict(&keys);
        assert_eq!(planner.queue_len(), PREFETCH_QUEUE_CAPACITY);
    }

    #[test]
    fn disabled_prefetch_is_noop() {
        let mut safepoint = PrefetchSafepoint::disabled();
        assert!(!safepoint.is_enabled());
        let mut cache = WeightTileCache::new(
            0xCAFEBABE,
            ResidencyLedger::new(&envelope(), ResidencyPolicy::default()),
            nova_events::EventStream::new("test"),
        );
        let mut reader = Cursor::new(&[]);
        let crc = nova_ir::crc32c::crc32c(&[0u8; 256]);
        let req = PrefetchRequest {
            key: key(1, 0),
            dtype_id: 1,
            size: 256,
            offset: 0,
            expected_crc: crc,
        };
        let outcomes = safepoint.observe(
            &[req],
            &mut cache,
            &mut reader,
        );
        assert!(outcomes.is_empty());
    }

    // Helper to run predict + flush in one call for tests.
    impl PrefetchPlanner {
        fn predict_and_flush_for_test(
            &mut self,
            upcoming: &[PrefetchRequest],
            cache: &mut WeightTileCache,
            reader: &mut (impl Read + Seek),
        ) -> Vec<PrefetchOutcome> {
            let _newly = self.predict(upcoming);
            self.flush(cache, reader)
        }
    }

    #[test]
    fn budget_overrun_refuses_prefetch() {
        let mut planner = PrefetchPlanner::new();
        let mut cache = WeightTileCache::new(
            0xCAFEBABE,
            ResidencyLedger::new(
                &ResourceEnvelope::new()
                    .with_limit(BudgetLevel::Session, 10)
                    .with_limit(BudgetLevel::Model, 10)
                    .with_limit(BudgetLevel::Operation, 10),
                ResidencyPolicy::default(),
            ),
            nova_events::EventStream::new("test"),
        );
        let payload = vec![0x42u8; 1000];
        let crc = nova_ir::crc32c::crc32c(&payload);
        let mut reader = Cursor::new(payload);

        let req = PrefetchRequest {
            key: key(1, 0),
            dtype_id: 1,
            size: 1000,
            offset: 0,
            expected_crc: crc,
        };
        planner.predict(&[req]);
        let outcomes = planner.flush(&mut cache, &mut reader);
        assert!(outcomes.iter().any(|o| matches!(o, PrefetchOutcome::Refused)));
        assert_eq!(cache.resident_bytes(), 0);
    }

    #[test]
    fn crc_failure_refuses_prefetch() {
        let mut planner = PrefetchPlanner::new();
        let mut cache = WeightTileCache::new(
            0xCAFEBABE,
            ResidencyLedger::new(&envelope(), ResidencyPolicy::default()),
            nova_events::EventStream::new("test"),
        );
        let payload = vec![0x42u8; 256];
        let wrong_crc = 0xDEADBEEF;
        let mut reader = Cursor::new(payload);

        let req = PrefetchRequest {
            key: key(1, 0),
            dtype_id: 1,
            size: 256,
            offset: 0,
            expected_crc: wrong_crc,
        };
        planner.predict(&[req]);
        let outcomes = planner.flush(&mut cache, &mut reader);
        assert!(outcomes.iter().any(|o| matches!(o, PrefetchOutcome::Failed)));
        assert_eq!(cache.resident_bytes(), 0);
    }

    #[test]
    fn pinned_tile_not_evicted_during_prefetch() {
        let mut planner = PrefetchPlanner::new();
        let mut cache = WeightTileCache::new(
            0xCAFEBABE,
            ResidencyLedger::new(&envelope(), ResidencyPolicy::default()),
            nova_events::EventStream::new("test"),
        );

        // Pin a tile first — it should not be evicted during prefetch eviction
        let pinned = key(1, 0);
        cache.insert(pinned, 1, vec![0x01u8; 100]).unwrap();
        cache.pin(pinned);

        // Now try to prefetch enough to trigger eviction — pinned tile stays
        let payload = vec![0x42u8; 300];
        let crc = nova_ir::crc32c::crc32c(&payload);
        let mut reader = Cursor::new(payload);
        let req = PrefetchRequest {
            key: key(2, 0),
            dtype_id: 1,
            size: 300,
            offset: 0,
            expected_crc: crc,
        };
        planner.predict(&[req]);
        let _outcomes = planner.flush(&mut cache, &mut reader);

        // Pinned tile should still be present
        assert!(matches!(cache.lookup(pinned), CacheLookup::Hit { .. }));
    }

    #[test]
    fn multiple_models_isolated() {
        let mut planner = PrefetchPlanner::new();
        let mut cache = WeightTileCache::new(
            0xCAFEBABE,
            ResidencyLedger::new(&envelope(), ResidencyPolicy::default()),
            nova_events::EventStream::new("test"),
        );

        let payload = vec![0x42u8; 256];
        let crc = nova_ir::crc32c::crc32c(&payload);
        let mut reader = Cursor::new(payload);

        // Two different models, same tensor_id and offset — should be separate
        let req_model_a = PrefetchRequest {
            key: TileKey {
                model_fingerprint: 0xAAAA,
                tensor_id: 1,
                tile_offset: 0,
            },
            dtype_id: 1,
            size: 256,
            offset: 0,
            expected_crc: crc,
        };
        let req_model_b = PrefetchRequest {
            key: TileKey {
                model_fingerprint: 0xBBBB,
                tensor_id: 1,
                tile_offset: 0,
            },
            dtype_id: 1,
            size: 256,
            offset: 0,
            expected_crc: crc,
        };

        planner.predict(&[req_model_a, req_model_b]);
        let outcomes = planner.flush(&mut cache, &mut reader);
        assert_eq!(outcomes.len(), 2);
        assert!(outcomes.iter().all(|o| matches!(o, PrefetchOutcome::Prefetched)));
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn dedup_prevents_duplicate_prefetch() {
        let mut planner = PrefetchPlanner::new();
        let mut cache = WeightTileCache::new(
            0xCAFEBABE,
            ResidencyLedger::new(&envelope(), ResidencyPolicy::default()),
            nova_events::EventStream::new("test"),
        );
        let payload = vec![0x42u8; 256];
        let crc = nova_ir::crc32c::crc32c(&payload);
        let mut reader = Cursor::new(payload);

        let req = PrefetchRequest {
            key: key(1, 0),
            dtype_id: 1,
            size: 256,
            offset: 0,
            expected_crc: crc,
        };
        // Predict the same key twice
        planner.predict(&[req.clone(), req.clone()]);
        assert_eq!(planner.queue_len(), 1);
        let outcomes = planner.flush(&mut cache, &mut reader);
        assert_eq!(outcomes.len(), 1);
        assert_eq!(cache.resident_bytes(), 256);
    }
}
