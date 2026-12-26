//! C-2 — WeightTileCache Adapter for NOVA-DART.
//!
//! Bridges DART's adaptive tile selection with B-3's [`WeightTileCache`].
//! Provides get-or-load semantics with pin/unpin protection and LRU eviction.

use std::collections::HashMap;
use nova_budget::{MemoryBudget, MemoryCategory, MemoryReservation};
#[cfg(feature = "dart-int8-fused-experimental")]
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "dart-int8-fused-experimental")]
use std::sync::Arc;

static PAYLOAD_HITS: AtomicU64 = AtomicU64::new(0);
static PAYLOAD_PINNED: AtomicU64 = AtomicU64::new(0);

pub fn payload_outcomes() -> (u64, u64) {
    (PAYLOAD_HITS.load(Ordering::Relaxed), PAYLOAD_PINNED.load(Ordering::Relaxed))
}

pub(crate) static FUSED_OPS: AtomicU64 = AtomicU64::new(0);
pub(crate) static FALLBACK_OPS: AtomicU64 = AtomicU64::new(0);
static INT8_INSERTS: AtomicU64 = AtomicU64::new(0);

/// C15 diagnostics: (fused GEMV operations, documented fallback operations,
/// INT8 typed-payload inserts).
pub fn fused_outcomes() -> (u64, u64, u64) {
    (
        FUSED_OPS.load(Ordering::Relaxed),
        FALLBACK_OPS.load(Ordering::Relaxed),
        INT8_INSERTS.load(Ordering::Relaxed),
    )
}

pub fn fused_outcomes_reset() {
    FUSED_OPS.store(0, Ordering::Relaxed);
    FALLBACK_OPS.store(0, Ordering::Relaxed);
    INT8_INSERTS.store(0, Ordering::Relaxed);
}

/// Typed INT8 residual payload: raw codes + per-block scales, never
/// implicitly converted to BF16. Distinct from the BF16 `Vec<u8>` payload
/// held by `WeightTileCache`.
#[cfg(feature = "dart-int8-fused-experimental")]
#[derive(Debug, Clone)]
pub struct Int8TilePayload {
    pub codes: Vec<u8>,
    pub scales: Vec<f32>,
    pub block: usize,
    last_access: u64,
}

#[cfg(feature = "dart-int8-fused-experimental")]
impl Int8TilePayload {
    /// True byte footprint: codes + f32 scales.
    pub fn bytes(&self) -> u64 {
        self.codes.len() as u64 + self.scales.len() as u64 * 4
    }
}

use crate::error::DartError;
use crate::file_store::ResidualTileRecord;
use crate::tile::TileMetadata;
use nova_mem::{
    cache::{CacheLookup, TileKey, WeightTileCache},
    ResidencyLedger,
};
use nova_events::EventStream;

/// Result of a cache lookup or load operation.
#[derive(Debug, Clone, PartialEq)]
pub enum CacheOpResult {
    /// Tile was found in cache and pinned.
    Hit { key: TileKey, bytes: u64 },
    /// Tile was loaded from file and inserted into cache.
    Loaded { key: TileKey, bytes: u64 },
    /// Tile was already pinned; no new action.
    AlreadyPinned { key: TileKey },
}

/// Adapter between DART tile selection and [`WeightTileCache`].
///
/// Manages the lifecycle of residual tiles in the cache:
/// lookup → pin → use → unpin → (optional) evict.
pub struct ResidualCacheAdapter {
    cache: WeightTileCache,
    /// Optional global budget this cache's capacity is charged against.
    memory_budget: Option<MemoryBudget>,
    /// The capacity charge (one reservation for the cache ceiling).
    pool_reservation: Option<MemoryReservation>,
    /// Tiles currently pinned by this adapter, with their charged bytes.
    pinned: HashMap<TileKey, u64>,
    /// Total bytes charged for pinned tiles.
    pinned_bytes: u64,
    /// Typed INT8 payloads (feature-gated). Never mixed with BF16 entries.
    #[cfg(feature = "dart-int8-fused-experimental")]
    int8: BTreeMap<TileKey, Int8TilePayload>,
    #[cfg(feature = "dart-int8-fused-experimental")]
    int8_bytes: u64,
    #[cfg(feature = "dart-int8-fused-experimental")]
    int8_ceiling: u64,
    #[cfg(feature = "dart-int8-fused-experimental")]
    int8_pinned: HashMap<TileKey, u64>,
    #[cfg(feature = "dart-int8-fused-experimental")]
    int8_seq: u64,
    #[cfg(feature = "dart-int8-fused-experimental")]
    int8_peak_bytes: u64,
    /// Charge for the INT8 payload ceiling, held for the adapter lifetime.
    #[cfg(feature = "dart-int8-fused-experimental")]
    int8_pool_reservation: Option<MemoryReservation>,
}

impl ResidualCacheAdapter {
    /// Create a new adapter wrapping the given cache.
    pub fn new(
        model_fingerprint: u64,
        residency: ResidencyLedger,
        events: EventStream,
    ) -> Self {
        let mut cache = WeightTileCache::new(model_fingerprint, residency, events);
        let _ = cache.set_model_ceiling(nova_mem::cache::MAX_CACHE_BYTES);
        Self {
            cache,
            memory_budget: None,
            pool_reservation: None,
            pinned: HashMap::new(),
            pinned_bytes: 0,
            #[cfg(feature = "dart-int8-fused-experimental")]
            int8: BTreeMap::new(),
            #[cfg(feature = "dart-int8-fused-experimental")]
            int8_bytes: 0,
            #[cfg(feature = "dart-int8-fused-experimental")]
            int8_ceiling: 0, // 0 = unlimited; set explicitly by the caller
            #[cfg(feature = "dart-int8-fused-experimental")]
            int8_pinned: HashMap::new(),
            #[cfg(feature = "dart-int8-fused-experimental")]
            int8_seq: 0,
            #[cfg(feature = "dart-int8-fused-experimental")]
            int8_peak_bytes: 0,
            #[cfg(feature = "dart-int8-fused-experimental")]
            int8_pool_reservation: None,
        }
    }

    /// Get a tile from the cache, or load it from the file store on miss.
    ///
    /// On success the tile is pinned (pin count incremented). The caller must
    /// call [`unpin`](Self::unpin) when done with the tile.
    ///
    /// `load_fn` is called only on a cache miss; it should read the tile
    /// payload from the file store.
    pub fn get_or_load<F>(
        &mut self,
        key: TileKey,
        dtype_id: u16,
        load_fn: F,
    ) -> Result<CacheOpResult, DartError>
    where
        F: FnOnce() -> Result<Vec<u8>, DartError>,
    {
        // Check if already pinned.
        if self.pinned.contains_key(&key) {
            return Ok(CacheOpResult::AlreadyPinned { key });
        }

        // Check cache first.
        match self.cache.lookup(key) {
            CacheLookup::Hit { entry } => {
                // Already cached; pin count was incremented by lookup.
                let bytes = entry.charged_bytes();
                self.pinned.insert(key, bytes);
                self.pinned_bytes = self.pinned_bytes.saturating_add(bytes);
                return Ok(CacheOpResult::Hit { key, bytes });
            }
            CacheLookup::Miss => {}
        }

        // Cache miss: load from file.
        let payload = load_fn().map_err(|_e| DartError::InvalidTileMetadata)?;

        // Insert into cache (evicts LRU as needed).
        let entry = self
            .cache
            .insert(key, dtype_id, payload)
            .map_err(|_| DartError::InvalidTileMetadata)?;

        let bytes = entry.charged_bytes();
        self.pinned.insert(key, bytes);
        self.pinned_bytes = self.pinned_bytes.saturating_add(bytes);

        Ok(CacheOpResult::Loaded { key, bytes })
    }

    /// Like [`get_or_load`](Self::get_or_load), but also returns the tile
    /// payload bytes so the caller can apply the residual without re-reading
    /// the same tile from disk. `None` only occurs for an already-pinned tile
    /// inside the same call, which the caller can handle with a direct read.
    pub fn get_or_load_payload<F>(
        &mut self,
        key: TileKey,
        dtype_id: u16,
        load_fn: F,
    ) -> Result<(CacheOpResult, Option<Vec<u8>>), DartError>
    where
        F: FnOnce() -> Result<Vec<u8>, DartError>,
    {
        if self.pinned.contains_key(&key) {
            PAYLOAD_PINNED.fetch_add(1, Ordering::Relaxed);
            return Ok((CacheOpResult::AlreadyPinned { key }, None));
        }
        PAYLOAD_HITS.fetch_add(1, Ordering::Relaxed);
        match self.cache.lookup(key) {
            CacheLookup::Hit { mut entry } => {
                let bytes = entry.charged_bytes();
                let payload = std::mem::take(&mut entry.payload);
                self.pinned.insert(key, bytes);
                self.pinned_bytes = self.pinned_bytes.saturating_add(bytes);
                Ok((CacheOpResult::Hit { key, bytes }, Some(payload)))
            }
            CacheLookup::Miss => {
                let payload = load_fn().map_err(|_e| DartError::InvalidTileMetadata)?;
                let entry = self
                    .cache
                    .insert(key, dtype_id, payload.clone())
                    .map_err(|_| DartError::InvalidTileMetadata)?;
                let bytes = entry.charged_bytes();
                self.pinned.insert(key, bytes);
                self.pinned_bytes = self.pinned_bytes.saturating_add(bytes);
                Ok((CacheOpResult::Loaded { key, bytes }, Some(payload)))
            }
        }
    }

    /// Unpin a previously pinned tile.
    ///
    /// Returns the bytes that were associated with the tile, or 0 if unknown.
    pub fn unpin(&mut self, key: TileKey) -> u64 {
        if let Some(bytes) = self.pinned.remove(&key) {
            self.pinned_bytes = self.pinned_bytes.saturating_sub(bytes);
            self.cache.unpin(key);
            bytes
        } else {
            0
        }
    }

    /// Unpin all currently pinned tiles.
    pub fn unpin_all(&mut self) -> u64 {
        let mut total = 0u64;
        let keys: Vec<TileKey> = self.pinned.keys().copied().collect();
        for key in keys {
            total = total.saturating_add(self.unpin(key));
        }
        #[cfg(feature = "dart-int8-fused-experimental")]
        self.int8_pinned.clear();
        total
    }

    /// Evict a specific tile from the cache (must be unpinned first).
    pub fn evict(&mut self, key: TileKey) -> Result<Option<u64>, DartError> {
        self.cache
            .evict_tile(key, nova_mem::cache::CacheEvictionReason::ClientRequest)
            .map_err(|_| DartError::InvalidTileMetadata)
    }

    /// Evict LRU tiles until resident bytes fit within `max_bytes`.
    pub fn evict_to_fit(&mut self, max_bytes: u64) -> Result<u64, DartError> {
        let mut freed = 0u64;
        while self.cache.resident_bytes() > max_bytes {
            match self.cache.evict_lru() {
                Ok(Some(bytes)) => freed = freed.saturating_add(bytes),
                Ok(None) => break,
                Err(_) => break,
            }
        }
        Ok(freed)
    }

    /// Set both the per-model and hard ceilings for a single shared cache.
    ///
    /// When a global memory budget is attached, the ceiling itself is charged
    /// once against it: the pool reservation lives as long as this adapter, so
    /// the aggregate of every cache in the model is bounded by the same
    /// `MemoryBudget` used by KV and the loaders.
    pub fn set_ceilings(&mut self, model_bytes: u64, hard_bytes: u64) -> Result<(), DartError> {
        // Hard ceiling must be raised before the per-model ceiling.
        self.cache
            .set_hard_ceiling(hard_bytes)
            .map_err(|_| DartError::MemoryBudgetExceeded)?;
        self.cache
            .set_model_ceiling(model_bytes)
            .map_err(|_| DartError::MemoryBudgetExceeded)?;
        if let Some(budget) = &self.memory_budget {
            let reservation = budget
                .try_reserve(MemoryCategory::DartResidualTiles, model_bytes)
                .map_err(|_| DartError::MemoryBudgetExceeded)?;
            self.pool_reservation = Some(reservation);
        }
        Ok(())
    }

    /// Attaches the shared global memory budget.
    ///
    /// Must be called before [`set_ceilings`](Self::set_ceilings) so the pool
    /// charge is taken against it.
    pub fn set_memory_budget(&mut self, budget: MemoryBudget) {
        self.memory_budget = Some(budget);
    }

    /// Runtime cache statistics (hits, misses, evictions, bytes moved).
    pub fn cache_stats(&self) -> &nova_mem::cache::CacheStats {
        self.cache.stats()
    }

    /// Current resident bytes in the cache.
    pub fn resident_bytes(&self) -> u64 {
        self.cache.resident_bytes()
    }

    /// Bytes currently pinned by this adapter.
    pub fn pinned_bytes(&self) -> u64 {
        self.pinned_bytes
    }

    /// Number of pinned tiles.
    pub fn pinned_count(&self) -> usize {
        self.pinned.len()
    }

    /// Cache statistics.
    pub fn stats(&self) -> nova_mem::cache::CacheStats {
        self.cache.stats().clone()
    }

    /// Whether a tile is currently cached.
    pub fn is_cached(&mut self, key: TileKey) -> bool {
        matches!(self.cache.lookup(key), CacheLookup::Hit { .. })
    }

    /// Convert a [`TileMetadata`] to a [`TileKey`].
    pub fn metadata_to_key(meta: &TileMetadata) -> TileKey {
        TileKey {
            model_fingerprint: 0, // set by caller if needed
            tensor_id: meta.tensor_id,
            tile_offset: meta.k_start as u64, // use k_start as tile offset within tensor
        }
    }

    /// Convert a [`ResidualTileRecord`] to a [`TileKey`].
    pub fn record_to_key(record: &ResidualTileRecord) -> TileKey {
        TileKey {
            model_fingerprint: 0,
            tensor_id: record.tensor_id,
            tile_offset: record.k_start as u64,
        }
    }

    /// Get mutable access to the underlying cache (for advanced use).
    pub fn cache_mut(&mut self) -> &mut WeightTileCache {
        &mut self.cache
    }

    /// Set the byte ceiling for typed INT8 payloads. 0 disables caching of
    /// INT8 payloads (callers can still use the fused kernel directly).
    ///
    /// When a shared memory budget is attached, the ceiling is charged once
    /// against it (same pool model as the residual cache): the reservation
    /// lives as long as this adapter.
    #[cfg(feature = "dart-int8-fused-experimental")]
    pub fn set_int8_ceiling(&mut self, bytes: u64) -> Result<(), DartError> {
        self.int8_ceiling = bytes;
        if bytes > 0 {
            if let Some(budget) = &self.memory_budget {
                let reservation = budget
                    .try_reserve(MemoryCategory::DartResidualTiles, bytes)
                    .map_err(|_| DartError::MemoryBudgetExceeded)?;
                self.int8_pool_reservation = Some(reservation);
            }
        }
        Ok(())
    }

    /// Insert a CRC-verified INT8 payload. Returns false when the tile is
    /// already present in either the BF16 or INT8 cache (no duplicate entry).
    #[cfg(feature = "dart-int8-fused-experimental")]
    pub fn insert_int8(
        &mut self,
        key: TileKey,
        codes: Vec<u8>,
        scales: Vec<f32>,
        block: usize,
    ) -> Result<bool, DartError> {
        if self.pinned.contains_key(&key)
            || self.int8_pinned.contains_key(&key)
            || self.int8.contains_key(&key)
            || self.cache.lookup(key) != CacheLookup::Miss
        {
            return Ok(false);
        }
        if block == 0 || codes.is_empty() || scales.is_empty() {
            return Err(DartError::InvalidTileMetadata);
        }
        let payload = Int8TilePayload {
            codes,
            scales,
            block,
            last_access: 0,
        };
        let bytes = payload.bytes();
        if self.int8_ceiling > 0 {
            while self.int8_bytes.saturating_add(bytes) > self.int8_ceiling {
                let victim = self
                    .int8
                    .iter()
                    .filter(|(k, _)| !self.int8_pinned.contains_key(k))
                    .min_by_key(|(_, value)| value.last_access)
                    .map(|(k, _)| *k);
                let Some(victim) = victim else {
                    return Err(DartError::MemoryBudgetExceeded);
                };
                let Some(removed) = self.int8.remove(&victim) else {
                    return Err(DartError::MemoryBudgetExceeded);
                };
                self.int8_bytes = self.int8_bytes.saturating_sub(removed.bytes());
            }
        }
        self.int8_seq = self.int8_seq.saturating_add(1);
        let mut payload = payload;
        payload.last_access = self.int8_seq;
        self.int8_bytes = self.int8_bytes.saturating_add(bytes);
        self.int8_peak_bytes = self.int8_peak_bytes.max(self.int8_bytes);
        self.int8.insert(key, payload);
        INT8_INSERTS.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }

    /// Whether a typed INT8 payload is already staged for this tile.
    #[cfg(feature = "dart-int8-fused-experimental")]
    pub fn has_int8(&self, key: TileKey) -> bool {
        self.int8.contains_key(&key)
    }

    /// Look up a typed INT8 payload and mark it in flight (pin). A clone of
    /// the `Arc` is returned so the caller can use it while later lookups
    /// may evict other entries.
    #[cfg(feature = "dart-int8-fused-experimental")]
    pub fn get_int8(&mut self, key: TileKey) -> Option<Arc<Int8TilePayload>> {
        self.int8_seq = self.int8_seq.saturating_add(1);
        let entry = self.int8.get_mut(&key)?;
        entry.last_access = self.int8_seq;
        let bytes = entry.bytes();
        self.int8_pinned.insert(key, bytes);
        Some(Arc::new(entry.clone()))
    }

    /// Release an in-flight INT8 payload.
    #[cfg(feature = "dart-int8-fused-experimental")]
    pub fn unpin_int8(&mut self, key: TileKey) {
        self.int8_pinned.remove(&key);
    }

    /// Current / peak typed INT8 bytes.
    #[cfg(feature = "dart-int8-fused-experimental")]
    pub fn int8_resident_bytes(&self) -> u64 {
        self.int8_bytes
    }
    #[cfg(feature = "dart-int8-fused-experimental")]
    pub fn int8_peak_bytes(&self) -> u64 {
        self.int8_peak_bytes
    }
}

#[cfg(test)]
mod memory_budget_tests {
    use super::*;
    use nova_budget::ResourceEnvelope;
    use nova_mem::{ResidencyLedger, ResidencyPolicy};

    fn adapter() -> ResidualCacheAdapter {
        ResidualCacheAdapter::new(
            0,
            ResidencyLedger::new(&ResourceEnvelope::new(), ResidencyPolicy::default()),
            EventStream::new("test"),
        )
    }

    fn key(offset: u64) -> TileKey {
        TileKey { model_fingerprint: 0, tensor_id: 1, tile_offset: offset }
    }

    #[test]
    fn multiple_caches_share_one_budget() {
        let budget = MemoryBudget::new(1024 * 1024);
        let mut first = adapter();
        let mut second = adapter();
        first.set_memory_budget(budget.clone());
        second.set_memory_budget(budget.clone());
        first.set_ceilings(4096, 4096).unwrap();
        second.set_ceilings(2048, 2048).unwrap();
        assert_eq!(budget.snapshot().current_reserved_bytes, 6144);
        drop(first);
        assert_eq!(budget.snapshot().current_reserved_bytes, 2048);
        drop(second);
        assert_eq!(budget.snapshot().current_reserved_bytes, 0);
        assert_eq!(budget.snapshot().peak_reserved_bytes, 6144);
    }

    #[test]
    fn ceiling_is_refused_when_the_budget_cannot_fit_it() {
        let budget = MemoryBudget::new(1000);
        let mut cache = adapter();
        cache.set_memory_budget(budget.clone());
        assert!(cache.set_ceilings(4096, 4096).is_err());
        assert_eq!(budget.snapshot().current_reserved_bytes, 0);
    }

    #[test]
    fn pinned_tile_is_protected_and_unpin_releases_the_pin() {
        let mut cache = adapter();
        cache.set_ceilings(4096, 4096).unwrap();
        let k = key(0);
        let (result, payload) = cache
            .get_or_load_payload(k, 1, || Ok(vec![1u8; 64]))
            .unwrap();
        assert!(matches!(result, CacheOpResult::Loaded { .. }));
        assert!(payload.is_some());
        assert_eq!(cache.pinned_count(), 1);
        cache.unpin_all();
        assert_eq!(cache.pinned_count(), 0);
    }

    #[cfg(feature = "dart-int8-fused-experimental")]
    #[test]
    fn int8_payload_pool_is_charged_to_the_shared_budget() {
        let budget = MemoryBudget::new(1024 * 1024);
        let mut cache = adapter();
        cache.set_memory_budget(budget.clone());
        cache.set_int8_ceiling(4096).expect("fits");
        assert_eq!(budget.snapshot().current_reserved_bytes, 4096);
        drop(cache);
        assert_eq!(budget.snapshot().current_reserved_bytes, 0);
    }
}
