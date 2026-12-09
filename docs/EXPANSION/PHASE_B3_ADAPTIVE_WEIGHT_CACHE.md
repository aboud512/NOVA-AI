# NOVA-AI — Phase B-3: Adaptive Weight Tile Cache
**Document ID:** NOVA-EXP-B3-001  
**Version:** 0.1  
**Date:** 2026-11-21  
**Status:** Implemented, Built, Tested, Verified  
**Repository:** `<LOCAL_WORKSPACE>`  
**Branch:** `feat/phase1-agent-interface` (uncommitted working tree)  
**Depends on:** `docs/EXPANSION/PHASE_B2_STREAMING_LOADER.md` (B-2), `crates/nova-mem` (B-1)

---

## 1. Purpose

Phase B-3 implements an **Adaptive Weight Tile Cache**: a bounded, LRU-managed,
pin-protected cache for model-weight tiles that reduces repeated SSD reads by
keeping hot tiles in RAM. Every byte is charged to `nova-budget` through
`nova-mem::ResidencyLedger` before it is granted; every eviction emits a
`nova.events/1` `budget_warning` event (`NOVA4014`).

This is **cache only**: it does not implement lazy/on-demand inference, partial
model residency, or out-of-RAM execution. Those are separate capabilities
(Phase D).

---

## 2. Architecture

### 2.1 Components

| File | Component | Responsibility |
|---|---|---|
| `crates/nova-mem/src/cache.rs` | `WeightTileCache` | LRU tile cache, pin/unpin, eviction, budget integration |
| `crates/nova-mem/src/cache.rs` | `TileEntry` | One cached tile: payload, dtype, offsets, pin count, reservation id |
| `crates/nova-mem/src/cache.rs` | `TileKey` | `(model_fingerprint, tensor_id, tile_offset)` identity |
| `crates/nova-mem/src/cache.rs` | `CacheStats` | Hits, misses, evictions, bytes loaded/evicted |
| `crates/nova-mem/src/lib.rs` | `ResidencyLedger::try_reserve_bytes` / `release_by_id` | Budget pre-flight reservation and release |

The cache is **per model**: `model_fingerprint` (FNV-1a-64 of model payload
bytes) is fixed at construction and stored in every entry, so tiles from
different models can never collide within one cache instance. Separate cache
instances are used for separate models.

### 2.2 Data flow

```
caller requests tile (model, tensor, offset)
  │
  ├─ cache.lookup(key) ─────────► HIT: pin, return entry (bytes already charged)
  │
  └─ MISS:
       ├─ stream payload via B-2 StreamingTensorReader (offset, length, CRC)
       ├─ cache.insert(key, dtype, payload)
       │    ├─ evict LRU unpinned tiles until ceilings allow
       │    ├─ ResidencyLedger::try_reserve_bytes (pre-flight, NOVA4014 on overrun)
       │    ├─ store entry + reservation id
       │    └─ return entry
       └─ caller pins tile during use, unpins after
```

On eviction:
```
evict_tile(key, reason)
  ├─ ResidencyLedger::release_by_id(reservation_id)  → bytes back to budget
  ├─ resident_bytes -= tile bytes
  ├─ EventStream::emit(BudgetWarning, code=NOVA4014, detail={model,tile,bytes,reason})
  └─ remove entry
```

### 2.3 Memory bounds

| Item | Value | Rationale |
|---|---|---|
| Hard ceiling | 256 MiB (`MAX_CACHE_BYTES`) | Upper bound on total resident cache bytes |
| Per-model ceiling | configurable (`set_model_ceiling`, ≤ hard) | Per-model residency limit |
| Charging | pre-flight via `nova-budget::Ledger` | No byte stored before reservation granted |
| Eviction order | ascending `last_access` (LRU), skip pinned | Deterministic, no wall clock |
| Pin protection | `pin_count > 0` ⇒ never evicted | In-use tiles safe |

---

## 3. API

### 3.1 `WeightTileCache`

```rust
pub struct WeightTileCache { ... }

impl WeightTileCache {
    pub fn new(model_fingerprint: u64, residency: ResidencyLedger,
               events: EventStream) -> Self
    pub fn set_model_ceiling(&mut self, bytes: u64) -> Result<(), Diagnostic>
    pub fn set_hard_ceiling(&mut self, bytes: u64) -> Result<(), Diagnostic>
    pub fn lookup(&mut self, key: TileKey) -> CacheLookup        // Hit(entry) / Miss
    pub fn insert(&mut self, key: TileKey, dtype_id: u16,
                  payload: Vec<u8>) -> Result<TileEntry, Diagnostic>
    pub fn pin(&mut self, key: TileKey) -> bool
    pub fn unpin(&mut self, key: TileKey) -> bool
    pub fn evict_tile(&mut self, key: TileKey,
                      reason: CacheEvictionReason) -> Result<Option<u64>, Diagnostic>
    pub fn evict_lru(&mut self) -> Result<Option<u64>, Diagnostic>
    pub fn resident_bytes(&self) -> u64
    pub fn len(&self) -> usize
    pub fn is_empty(&self) -> bool
    pub fn stats(&self) -> &CacheStats
    pub fn events(&self) -> impl Iterator<Item = &nova_events::Event>
}
```

### 3.2 `CacheLookup`

```rust
pub enum CacheLookup {
    Hit { entry: TileEntry },   // entry is pinned on hit
    Miss,
}
```

### 3.3 Events

Every eviction emits `nova.events/1` with `kind=budget_warning`, `code=NOVA4014`,
`phase=weight_tile_cache`, and `detail` containing `model_fingerprint`,
`tensor_id`, `tile_offset`, `bytes_freed`, `reason`.

---

## 4. Compatibility

| Constraint | Status |
|---|---|
| `nova-mem` B-1 `ResidencyLedger` | Reused, extended with `try_reserve_bytes`/`release_by_id` |
| `nova-budget` | Single source of accounting; no duplicate ledger |
| `nova-events` `nova.events/1` | Used unchanged; `BudgetWarning`/`NOVA4014` |
| B-2 Streaming Loader | Insert payload comes from streamed chunks (CRC-verified) |
| ADR-0032 | Unchanged; dtype-driven storage preserved |
| `.nvm` format | Untouched |
| Architecture ID | Untouched |
| `unsafe` | None — `#![forbid(unsafe_code)]` |
| External dependencies | None — workspace path deps only |

---

## 5. Test results

`cargo test -p nova-mem --test cache` — 15 tests, all passed:

| Test | Verifies |
|---|---|
| `cache_hit_and_miss` | Hit returns pinned entry; miss for unknown key |
| `lru_ordering_and_eviction` | LRU eviction order after re-access |
| `eviction_releases_budget` | Evicted bytes leave resident accounting |
| `budget_exceeded_refused` | Tile larger than ceiling refused (`NOVA4001`) |
| `pinned_tile_not_evicted` | Pinned tile survives LRU eviction |
| `unpin_then_evict` | Unpinned tile becomes evictable |
| `oversized_tile_refused` | Tile larger than hard ceiling refused |
| `multiple_models_independent` | Different model fingerprints coexist |
| `multiple_tensors_and_dtypes` | Multiple tensors and dtypes in one cache |
| `failed_load_cleanup_releases_budget` | Insert then evict releases bytes |
| `repeated_access_updates_lru` | Re-access refreshes LRU position |
| `cache_consistency` | resident_bytes == sum of payload sizes |
| `integer_overflow_protection` | Oversize request refused, no overflow |
| `eviction_event_emitted` | `budget_warning`/`NOVA4014` event emitted on eviction |
| `streaming_reader_matches_reference` | Streamed bytes (B-2) == cache payload == original |

`cargo test --workspace` — all suites green, **0 warnings**, **0 failures**.

---

## 6. Limitations (not blocking B-3)

| Limitation | Disposition |
|---|---|
| No lazy/on-demand inference | Cache only; model weights are still fully resident after load |
| No partial model residency | Per-tile streaming exists (B-2), but partial loading is Phase D |
| No real-model RSS measurement | Tested on synthetic fixtures; F-10 requires lead authorisation |
| No `mmap` | Reader uses `Read + Seek`, consistent with project no-`mmap` rule |
| Eviction event content fixed | `detail` schema is internal; can be extended by ADR |

---

## 7. Evidence

| Artifact | Path |
|---|---|
| Cache implementation | `crates/nova-mem/src/cache.rs` |
| Ledger extensions | `crates/nova-mem/src/lib.rs` (`try_reserve_bytes`, `release_by_id`) |
| Cache tests | `crates/nova-mem/tests/cache.rs` |
| Streaming reader tests | `crates/nova-mem/tests/streaming_reader.rs` |
| Implementation report | `NOVA_PHASE_B3_IMPLEMENTATION_REPORT.md` |
| Preserved evidence | `$NOVA_EVIDENCE_DIR/B3/` |

---

## 8. Maturity

| Criterion | Status |
|---|---|
| Implemented | ✅ Cache, LRU, pin/unpin, eviction, budget, events |
| Built | ✅ `cargo build --offline` green, 0 warnings |
| Tested | ✅ 15 cache tests + streaming reader tests, all green |
| Verified | ✅ Bitwise data equality, budget release on error, boundary conformance |
| Accepted | ⏳ Pending project-lead ruling |
