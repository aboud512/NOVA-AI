# NOVA-AI — Phase B-3 Implementation Report
**Document ID:** NOVA-EXP-B3-RPT-001  
**Version:** 0.1  
**Date:** 2026-11-21  
**Status:** Complete  
**Repository:** `<LOCAL_WORKSPACE>`  
**Branch:** `feat/phase1-agent-interface`  

---

## 1. Summary

Phase B-3 (Adaptive Weight Tile Cache) is **complete**. A bounded-memory,
LRU-ordered, pin-protected weight-tile cache has been implemented, integrated
with `nova-mem` residency accounting and `nova-budget` hierarchical budgeting,
and wired to `nova.events/1` eviction events. All workspace tests pass with
**0 warnings**. No `commit` or `push` has been performed.

---

## 2. What was implemented

### 2.1 `crates/nova-mem/src/cache.rs` (new)

`WeightTileCache` — the adaptive tile cache:

- Per-model fingerprint (FNV-1a-64) fixed at construction; tiles from different
  models cannot collide within one cache instance.
- `TileKey = (model_fingerprint, tensor_id, tile_offset)` uniquely identifies a
  tile.
- `TileEntry` stores payload bytes, dtype id, offsets, last-access sequence,
  pin count, and the budget `ReservationId`.
- `lookup(key)` → `CacheLookup::Hit(entry)` (pinned on hit) or `Miss`.
- `insert(key, dtype_id, payload)` → evicts LRU unpinned tiles until ceilings
  allow, then pre-flight reserves bytes via `ResidencyLedger::try_reserve_bytes`
  before storing. Refuses `NOVA4001` on budget overrun or when no evictable
  tile exists.
- `pin` / `unpin` — pinned tiles (`pin_count > 0`) are never evicted.
- `evict_tile(key, reason)` / `evict_lru()` — release budget bytes, decrement
  resident bytes, emit a `budget_warning` event (`NOVA4014`).
- `resident_bytes()`, `len()`, `stats()` (hits/misses/evictions/bytes
  loaded/bytes evicted).
- `events()` — iterator over emitted `nova.events/1` events.
- `set_model_ceiling` / `set_hard_ceiling` (default hard ceiling 256 MiB).
- `#![forbid(unsafe_code)]` at crate level; no `unsafe` in this module.

### 2.2 `crates/nova-mem/src/lib.rs` (modified)

Added two methods to `ResidencyLedger`:

- `try_reserve_bytes(&mut self, path: &BudgetPath, bytes: u64) ->
  Result<ReservationId, Diagnostic>` — reserve bytes against a budget path
  without tracking a tensor entry (used by the cache before storing).
- `release_by_id(&mut self, id: ReservationId) -> Result<(), Diagnostic>` —
  release a budget reservation by identifier (used by the cache on eviction).

Also re-exported `ReservationId` import.

### 2.3 `crates/nova-mem/Cargo.toml` (modified)

Added dev-dependency `nova-models` (synthetic `.nvm` container writer used by
the streaming-reader integration test) and `nova-ir` (already a dependency,
used for `crc32c`).

### 2.4 `crates/nova-mem/tests/cache.rs` (new)

15 integration tests:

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

### 2.5 `crates/nova-mem/tests/streaming_reader.rs` (modified)

`temp_file()` now uses a monotonic counter so parallel tests in the same
binary do not collide on temporary-file paths (fixes a race observed under
`cargo test --workspace`).

---

## 3. Build & test results

```
cargo test --workspace
  → All crates green, 0 failed, 0 warnings
cargo test -p nova-mem
  → lib 9, cache 15, streaming_reader 7 — all passed
cargo test -p nova-core --test boundary
  → Boundary conformance green (no std::fs:: outside nova-core)
```

---

## 4. Files changed

| File | Action |
|---|---|
| `Cargo.toml` | (unchanged — nova-mem already a member) |
| `crates/nova-mem/Cargo.toml` | Added dev-dependency `nova-models` |
| `crates/nova-mem/src/lib.rs` | Added `ResidencyLedger::try_reserve_bytes` and `release_by_id` |
| `crates/nova-mem/src/cache.rs` | New: `WeightTileCache`, `TileEntry`, `TileKey`, `CacheLookup`, `CacheStats`, `CacheEvictionReason` |
| `crates/nova-mem/tests/cache.rs` | New: 15 integration tests |
| `crates/nova-mem/tests/streaming_reader.rs` | Fixed `temp_file` race (monotonic counter) |
| `docs/EXPANSION/PHASE_B3_ADAPTIVE_WEIGHT_CACHE.md` | New architecture document |
| `NOVA_PHASE_B3_IMPLEMENTATION_REPORT.md` | New implementation report |

---

## 5. Maturity assessment

| Criterion | Status | Evidence |
|---|---|---|
| Implemented | ✅ | All source code written |
| Built | ✅ | `cargo build --offline` green, 0 warnings |
| Tested | ✅ | 15 cache tests + streaming reader tests, all pass; workspace regression green |
| Verified | ✅ | Bitwise data equality, budget release on error, eviction events, boundary scan clean |
| Accepted | ⏳ | Pending project-lead ruling |

---

## 6. What was NOT done (out of scope for B-3)

- Lazy/on-demand inference (Phase D)
- Partial model residency (Phase D)
- Real-model RSS measurement (F-10, requires lead authorisation)
- `mmap`-based weight arena (project rule: no mmap without ADR)
- Changes to ADR-0032 or `.nvm` format

---

## 7. Evidence

Evidence preserved under `$NOVA_EVIDENCE_DIR/B3/`:

- All source files listed above (git working tree, uncommitted)
- Test output captured from `cargo test --workspace`
- No commits, no pushes, no stash modifications

---

## 8. Next step

Phase B-4: Predictive prefetch safepoint in the graph runner, building on
`nova-mem` residency and the B-2/B-3 cache.
