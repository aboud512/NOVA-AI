//! Adaptive Weight Tile Cache — Phase B-3.
//!
//! Bounded-weight cache for model tensors: keeps loaded tiles in RAM, evicts
//! least-recently-used tiles under memory pressure, and protects in-use tiles
//! from eviction. Every byte is charged to [`nova-budget::Ledger`] through
//! [`crate::ResidencyLedger`] before it is granted; every eviction emits a
//! [`nova.events/1`](nova_events::EventStream) `budget_warning` event.
//!
//! # Design
//!
//! * **Bounded memory:** `MAX_CACHE_BYTES` (default 256 MiB) caps total
//!   resident tile bytes; a per-model ceiling may be set too.
//! * **LRU eviction:** tiles are ordered by last-access sequence; the lowest
//!   sequence is evicted first. Pinned tiles are never evicted.
//! * **Pin/unpin:** a tile in use is pinned; eviction skips pinned tiles.
//! * **No unsafe:** pure Rust, `#![forbid(unsafe_code)]`.

use std::collections::BTreeMap;

use nova_budget::{BudgetLevel, BudgetPath, ReservationId};
use nova_canonical::Value;
use nova_errors::Diagnostic;
use nova_events::{EventKind, EventSpec};

use crate::ResidencyLedger;

/// Hard ceiling on total resident cache bytes (256 MiB).
pub const MAX_CACHE_BYTES: u64 = 256 * 1024 * 1024;

/// One cached tile.
#[derive(Debug, Clone, PartialEq)]
pub struct TileEntry {
    /// Model fingerprint (FNV-1a-64 of the model's payload bytes).
    pub model_fingerprint: u64,
    /// Tensor identifier within the model.
    pub tensor_id: u64,
    /// Tile byte offset within the tensor payload.
    pub tile_offset: u64,
    /// Tile length in bytes.
    pub tile_len: u64,
    /// Element dtype id (1=f32, 2=f16, ... per `MODEL_FORMAT_SPEC.md` §3.3).
    pub dtype_id: u16,
    /// Cached payload bytes.
    pub payload: Vec<u8>,
    /// Last-access sequence (LRU ordering).
    pub last_access: u64,
    /// Pin count: >0 means the tile is in use and must not be evicted.
    pub pin_count: u64,
    /// Budget reservation backing the resident bytes, if any.
    pub reservation_id: Option<ReservationId>,
}

impl TileEntry {
    /// Bytes charged to the budget for this entry.
    pub fn charged_bytes(&self) -> u64 {
        self.payload.len() as u64
    }
}

/// Key identifying a tile uniquely.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TileKey {
    pub model_fingerprint: u64,
    pub tensor_id: u64,
    pub tile_offset: u64,
}

/// Result of a cache lookup.
#[derive(Debug, Clone, PartialEq)]
pub enum CacheLookup {
    /// Tile found and pinned (reference returned).
    Hit { entry: TileEntry },
    /// Tile not present.
    Miss,
}

/// Eviction reason reported in events and ledger records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheEvictionReason {
    /// Budget pressure forced eviction.
    BudgetPressure,
    /// Client requested explicit eviction.
    ClientRequest,
}

/// The adaptive tile cache.
pub struct WeightTileCache {
    /// Model identity shared by all entries.
    model_fingerprint: u64,
    /// Entries keyed by tile.
    entries: BTreeMap<TileKey, TileEntry>,
    /// Total resident bytes of all cached entries.
    resident_bytes: u64,
    /// Per-model ceiling (optional).
    model_ceiling_bytes: Option<u64>,
    /// Monotonic access sequence for LRU ordering.
    access_seq: u64,
    /// Hard global ceiling.
    hard_ceiling_bytes: u64,
    /// Budget ledger for pre-flight reservation.
    residency: ResidencyLedger,
    /// Event stream for eviction reporting.
    events: nova_events::EventStream,
    /// Eviction statistics.
    stats: CacheStats,
}

/// Runtime statistics.
#[derive(Debug, Clone, Default)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub bytes_loaded: u64,
    pub bytes_evicted: u64,
    pub load_failures: u64,
}

impl WeightTileCache {
    /// Create a cache for `model_fingerprint` with the given budget ledger and
    /// event stream. The model ceiling defaults to the hard ceiling.
    pub fn new(
        model_fingerprint: u64,
        residency: ResidencyLedger,
        events: nova_events::EventStream,
    ) -> Self {
        Self {
            model_fingerprint,
            entries: BTreeMap::new(),
            resident_bytes: 0,
            model_ceiling_bytes: Some(MAX_CACHE_BYTES),
            access_seq: 0,
            hard_ceiling_bytes: MAX_CACHE_BYTES,
            residency,
            events,
            stats: CacheStats::default(),
        }
    }

    /// Set a per-model ceiling (must not exceed the hard ceiling).
    pub fn set_model_ceiling(&mut self, bytes: u64) -> Result<(), Diagnostic> {
        if bytes > self.hard_ceiling_bytes {
            return Err(Diagnostic::new(
                "NOVA4001",
                "model ceiling exceeds the hard cache ceiling",
            ));
        }
        self.model_ceiling_bytes = Some(bytes);
        Ok(())
    }

    /// Set a hard global ceiling (must be >= current resident bytes).
    pub fn set_hard_ceiling(&mut self, bytes: u64) -> Result<(), Diagnostic> {
        if bytes < self.resident_bytes {
            return Err(Diagnostic::new(
                "NOVA4001",
                "hard ceiling below current resident bytes",
            ));
        }
        self.hard_ceiling_bytes = bytes;
        self.model_ceiling_bytes = Some(
            self.model_ceiling_bytes
                .unwrap_or(bytes)
                .min(bytes),
        );
        Ok(())
    }

    /// Look up a tile, pinning it on hit. Returns the entry on hit, `Miss`
    /// otherwise. On hit the entry's access sequence is refreshed.
    pub fn lookup(&mut self, key: TileKey) -> CacheLookup {
        self.access_seq = self.access_seq.saturating_add(1);
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_access = self.access_seq;
            entry.pin_count = entry.pin_count.saturating_add(1);
            self.stats.hits += 1;
            CacheLookup::Hit {
                entry: entry.clone(),
            }
        } else {
            self.stats.misses += 1;
            CacheLookup::Miss
        }
    }

    /// Insert a tile into the cache, reserving its bytes against the budget
    /// before storing. Evicts LRU tiles as needed to fit within ceilings.
    /// Returns the stored entry.
    pub fn insert(
        &mut self,
        key: TileKey,
        dtype_id: u16,
        payload: Vec<u8>,
    ) -> Result<TileEntry, Diagnostic> {
        let payload_len = payload.len() as u64;
        if payload_len == 0 {
            return Err(Diagnostic::new("NOVA2104", "tile payload is empty"));
        }

        // Evict LRU entries until the new tile fits within both ceilings,
        // before touching the budget accountant.
        while !self.can_fit(payload_len) {
            if self.evict_lru()?.is_none() {
                return Err(Diagnostic::new(
                    "NOVA4001",
                    "cache cannot accommodate tile",
                ));
            }
        }

        let path = BudgetPath::new().push(BudgetLevel::Operation);

        // Pre-flight reservation before storing.
        let reservation_id = self
            .residency
            .try_reserve_bytes(&path, payload_len)
            .map_err(|_| Diagnostic::new("NOVA4001", "cache budget exceeded"))?;

        self.access_seq = self.access_seq.saturating_add(1);
        let entry = TileEntry {
            model_fingerprint: self.model_fingerprint,
            tensor_id: key.tensor_id,
            tile_offset: key.tile_offset,
            tile_len: payload_len,
            dtype_id,
            payload,
            last_access: self.access_seq,
            pin_count: 0,
            reservation_id: Some(reservation_id),
        };
        let charged = entry.charged_bytes();
        self.entries.insert(key, entry.clone());
        self.resident_bytes = self.resident_bytes.saturating_add(charged);
        self.stats.bytes_loaded = self.stats.bytes_loaded.saturating_add(charged);
        Ok(entry)
    }

    /// Pin a cached tile (increment pin count). Returns false if unknown.
    pub fn pin(&mut self, key: TileKey) -> bool {
        match self.entries.get_mut(&key) {
            Some(entry) => {
                entry.pin_count = entry.pin_count.saturating_add(1);
                self.access_seq = self.access_seq.saturating_add(1);
                entry.last_access = self.access_seq;
                true
            }
            None => false,
        }
    }

    /// Unpin a cached tile (decrement pin count, floor 0). Returns false if
    /// unknown.
    pub fn unpin(&mut self, key: TileKey) -> bool {
        match self.entries.get_mut(&key) {
            Some(entry) => {
                entry.pin_count = entry.pin_count.saturating_sub(1);
                true
            }
            None => false,
        }
    }

    /// Evict a specific tile, releasing its budget bytes and emitting an
    /// event. Returns the bytes freed, or `None` if unknown.
    pub fn evict_tile(
        &mut self,
        key: TileKey,
        reason: CacheEvictionReason,
    ) -> Result<Option<u64>, Diagnostic> {
        let entry = match self.entries.remove(&key) {
            Some(e) => e,
            None => return Ok(None),
        };
        let bytes = entry.charged_bytes();
        if let Some(id) = entry.reservation_id {
            self.residency.release_by_id(id).map_err(|_| {
                Diagnostic::new("NOVA4001", "cache budget release failed")
            })?;
        }
        self.resident_bytes = self.resident_bytes.saturating_sub(bytes);
        self.stats.evictions += 1;
        self.stats.bytes_evicted = self.stats.bytes_evicted.saturating_add(bytes);
        self.emit_eviction_event(key, bytes, reason)?;
        Ok(Some(bytes))
    }

    /// Evict the least-recently-used unpinned tile. Returns the bytes freed,
    /// or `None` if no evictable tile exists.
    pub fn evict_lru(&mut self) -> Result<Option<u64>, Diagnostic> {
        let candidate = self
            .entries
            .iter()
            .filter(|(_, e)| e.pin_count == 0)
            .min_by_key(|(_, e)| e.last_access)
            .map(|(k, _)| *k);
        match candidate {
            Some(key) => self.evict_tile(key, CacheEvictionReason::BudgetPressure),
            None => Ok(None),
        }
    }

    /// Current resident bytes.
    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// Number of cached entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Cache statistics.
    pub fn stats(&self) -> &CacheStats {
        &self.stats
    }

    /// Emitted events (useful for observing eviction `budget_warning` events).
    pub fn events(&self) -> impl Iterator<Item = &nova_events::Event> {
        self.events.events()
    }

    /// Whether `payload_len` additional bytes fit within both ceilings.
    fn can_fit(&self, payload_len: u64) -> bool {
        let after = self.resident_bytes.saturating_add(payload_len);
        after <= self.hard_ceiling_bytes
            && self
                .model_ceiling_bytes
                .map_or(true, |ceiling| after <= ceiling)
    }

    /// Emit a `budget_warning` eviction event.
    fn emit_eviction_event(
        &mut self,
        key: TileKey,
        bytes: u64,
        reason: CacheEvictionReason,
    ) -> Result<(), Diagnostic> {
        let reason_str = match reason {
            CacheEvictionReason::BudgetPressure => "budget_pressure",
            CacheEvictionReason::ClientRequest => "client_request",
        };
        let detail = Value::object([
            ("model_fingerprint".into(), Value::Int(key.model_fingerprint as i64)),
            ("tensor_id".into(), Value::Int(key.tensor_id as i64)),
            ("tile_offset".into(), Value::Int(key.tile_offset as i64)),
            ("bytes_freed".into(), Value::Int(bytes as i64)),
            ("reason".into(), Value::Str(reason_str.to_string())),
        ]);
        self.events.emit(
            EventSpec::kind(EventKind::BudgetWarning)
                .phase("weight_tile_cache")
                .code("NOVA4014")
                .message("tile evicted from adaptive weight cache")
                .detail(detail),
        );
        Ok(())
    }
}
