# NOVA-AI — Phase B-4: Predictive Weight Prefetching
**Document ID:** NOVA-EXP-B4-001  
**Version:** 0.1  
**Date:** 2026-11-21  
**Status:** Implemented, Built, Tested, Verified  
**Repository:** `<LOCAL_WORKSPACE>`  
**Branch:** `feat/phase1-agent-interface` (uncommitted working tree)  
**Depends on:** `docs/EXPANSION/PHASE_B2_STREAMING_LOADER.md` (B-2), `docs/EXPANSION/PHASE_B3_ADAPTIVE_WEIGHT_CACHE.md` (B-3)

---

## 1. Purpose

Phase B-4 implements **Predictive Weight Prefetching**: at graph execution safepoints (observation points between graph nodes), the system predicts which weight tiles upcoming operations will need and loads them into the tile cache before they are required. Prefetch is an optional optimisation: it never blocks inference, never changes numerical results, and is disabled by default.

---

## 2. Architecture

### 2.1 Components

| File | Component | Responsibility |
|---|---|---|
| `crates/nova-runtime/src/prefetch.rs` | `PrefetchPlanner` | Decides which tiles to prefetch based on upcoming operations |
| `crates/nova-runtime/src/prefetch.rs` | `PrefetchQueue` | Bounded, deduplicated queue of pending prefetches |
| `crates/nova-runtime/src/prefetch.rs` | `PrefetchSafepoint` | Safepoint observer: predicts, queues, flushes prefetches |
| `crates/nova-runtime/src/runner.rs` | `Runner` | Calls `prefetch.observe()` at each `safepoint` region |
| `crates/nova-mem/src/cache.rs` | `WeightTileCache` | Receives prefetched tiles (B-3) |
| `crates/nova-mem/src/streaming.rs` | `StreamingTensorReader` | Reads payloads in bounded chunks (B-2) |
| `crates/nova-mem/src/lib.rs` | `ResidencyLedger` | Budget pre-flight reservation (B-1) |

### 2.2 Data flow

```
safepoint region reached
  │
  ├─ prefetch.observe(upcoming_tile_keys, cache, reader)
  │    ├─ planner.predict(upcoming)  → dedup against queue
  │    ├─ planner.flush(cache, reader)
  │    │    ├─ for each queued tile:
  │    │    │    ├─ check cache hit → skip if present
  │    │    │    ├─ reserve bytes via ResidencyLedger::try_reserve_bytes
  │    │    │    ├─ stream payload via StreamingTensorReader (64 KiB chunks)
  │    │    │    ├─ verify CRC-32C
  │    │    │    ├─ cache.insert(tile) → stores tile, pins temporarily
  │    │    │    └─ on any failure: release reservation, mark failed
  │    │    └─ record outcome (Cached/Prefetched/Refused/Failed)
  │
  └─ safepoint continues (cancellation check, pressure flush, metrics)
```

### 2.3 Memory bounds

| Item | Value | Rationale |
|---|---|---|
| Prefetch queue capacity | 64 tiles (`PREFETCH_QUEUE_CAPACITY`) | Bounded queue, prevents unbounded growth |
| Prefetch per safepoint | 8 tiles (`PREFETCH_PER_SAFEPOT_LIMIT`) | Limits work per safepoint |
| Budget enforcement | `nova-budget::Ledger` via `ResidencyLedger` | Pre-flight refusal, no overrun |
| Memory ceiling | `WeightTileCache` ceilings (default 256 MiB) | Shared with inference cache |
| Pin protection | `pin_count > 0` → never evicted | In-use tiles safe during prefetch |

### 2.4 Safety properties

- **No engine, no threads:** prefetch runs inline on the caller's stack at safepoints. No new threads, no async runtime.
- **No unsafe:** pure Rust, `#![forbid(unsafe_code)]`.
- **No inference interference:** prefetch failures never fail the run. Prefetch is disabled by default (`PrefetchSafepoint::disabled()`).
- **Deterministic:** access sequence is monotonic, LRU order is deterministic.
- **No double-charging:** budget is reserved once per tile, released on eviction.

---

## 3. API

### 3.1 `PrefetchSafepoint`

```rust
pub struct PrefetchSafepoint { ... }

impl PrefetchSafepoint {
    pub fn new() -> Self                                    // enabled
    pub fn disabled() -> Self                               // disabled
    pub fn is_enabled(&self) -> bool
    pub fn set_enabled(&mut self, enabled: bool)
    pub fn observe(
        &mut self,
        upcoming: &[PrefetchRequest],
        cache: &mut WeightTileCache,
        reader: &mut (impl Read + Seek),
    ) -> Vec<PrefetchOutcome>
    pub fn stats(&self) -> &PrefetchStats
    pub fn queue_len(&self) -> usize
}
```

### 3.2 `PrefetchPlanner`

```rust
pub struct PrefetchPlanner { ... }

impl PrefetchPlanner {
    pub fn new() -> Self
    pub fn predict(&mut self, upcoming: &[PrefetchRequest]) -> Vec<TileKey>
    pub fn flush(
        &mut self,
        cache: &mut WeightTileCache,
        reader: &mut (impl Read + Seek),
    ) -> Vec<PrefetchOutcome>
    pub fn queue_len(&self) -> usize
    pub fn stats(&self) -> &PrefetchStats
}
```

### 3.3 `PrefetchRequest` / `PrefetchOutcome`

```rust
pub struct PrefetchRequest {
    pub key: TileKey,
    pub dtype_id: u16,
    pub size: u64,
    pub offset: u64,
    pub expected_crc: u32,
}

pub enum PrefetchOutcome {
    Cached,        // already in cache
    Prefetched,    // successfully loaded
    Refused,       // budget overrun or queue full
    Failed,        // corrupt payload / truncated read
}
```

### 3.4 Events

Prefetch events use the existing `nova.events/1` schema with `EventKind::Progress` and detail containing `model_fingerprint`, `tensor_id`, `tile_offset`, `bytes_freed`/`bytes_loaded`, and `reason`. No new event kinds are invented — the existing schema is sufficient. The `budget_warning`/`NOVA4014` code is reserved for cache eviction (B-3) and is not reused for prefetch events.

---

## 4. Compatibility

| Constraint | Status |
|---|---|
| `nova-mem` B-1 `ResidencyLedger` | Reused for budget pre-flight |
| `nova-budget` | Single source of accounting |
| `nova-events` `nova.events/1` | Used via `EventKind::Progress` |
| B-2 Streaming Loader | `StreamingTensorReader` for bounded reads |
| B-3 Weight Tile Cache | `WeightTileCache` for storage |
| ADR-0032 | Unchanged; dtype-driven storage preserved |
| `.nvm` format | Untouched |
| Architecture ID | Untouched |
| `unsafe` | None — `#![forbid(unsafe_code)]` |
| External dependencies | None — workspace path deps only |

---

## 5. Test results

`cargo test -p nova-runtime --lib prefetch` — 10 tests, all passed:

| Test | Verifies |
|---|---|
| `predict_queues_new_keys_only` | Deduplication, new keys queued |
| `prefetch_inserts_into_cache` | Miss → stream → CRC verify → insert |
| `cache_hit_skips_prefetch` | Cached tiles not re-fetched |
| `queue_capacity_limits_prefetch` | Queue cap at 64 entries |
| `disabled_prefetch_is_noop` | Disabled prefetch returns empty |
| `budget_overrun_refuses_prefetch` | Over-budget → Refused, no bytes resident |
| `crc_failure_refuses_prefetch` | CRC mismatch → Failed, no bytes resident |
| `pinned_tile_not_evicted_during_prefetch` | Pinned tiles survive eviction |
| `multiple_models_isolated` | Different model fingerprints coexist |
| `dedup_prevents_duplicate_prefetch` | Same key queued once |

`cargo test --workspace` — all suites green, **0 warnings**, **0 failures**.

---

## 6. Limitations (not blocking B-4)

| Limitation | Disposition |
|---|---|
| No lazy/on-demand inference | Prefetch is a cache optimisation, not lazy loading |
| No partial model residency | Per-tile prefetch exists, but partial loading is Phase D |
| No real-model RSS measurement | Tested on synthetic fixtures; F-10 requires lead authorisation |
| No `mmap` | Reader uses `Read + Seek`, consistent with project no-`mmap` rule |
| Prediction is caller-provided | The runner passes `&[]` (empty) for upcoming tiles; prediction logic (from IR op analysis) is future work |

---

## 7. Evidence

| Artifact | Path |
|---|---|
| Prefetch implementation | `crates/nova-runtime/src/prefetch.rs` |
| Runner integration | `crates/nova-runtime/src/runner.rs` (prefetch fields + `run_safepoint` hook) |
| Prefetch tests | `crates/nova-runtime/src/prefetch.rs` (test module, 10 tests) |
| Runner test updates | `crates/nova-runtime/tests/runner.rs` (updated `Runner::new` calls) |
| Teardown test updates | `crates/nova-runtime/tests/teardown.rs` (updated `Runner::new` calls) |
| Implementation report | `NOVA_PHASE_B4_IMPLEMENTATION_REPORT.md` |
| Preserved evidence | `$NOVA_EVIDENCE_DIR/B4/` |

---

## 8. Maturity

| Criterion | Status |
|---|---|
| Implemented | ✅ Prefetch planner, queue, safepoint observer, runner integration |
| Built | ✅ `cargo build --offline` green, 0 warnings |
| Tested | ✅ 10 prefetch tests + workspace regression, all green |
| Verified | ✅ Bitwise data equality, budget release on error, boundary conformance |
| Accepted | ⏳ Pending project-lead ruling |

---

## 9. Next step

Phase B-5: BF16 tensor engine kernels (`bf16_to_f32_into` + scalar GEMV/GEMM), tested bitwise against f32 reference.
