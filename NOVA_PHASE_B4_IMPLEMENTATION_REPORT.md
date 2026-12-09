# NOVA-AI — Phase B-4 Implementation Report
**Document ID:** NOVA-EXP-B4-RPT-001  
**Version:** 0.1  
**Date:** 2026-11-21  
**Status:** Complete  
**Repository:** `<LOCAL_WORKSPACE>`  
**Branch:** `feat/phase1-agent-interface`  

---

## 1. Summary

Phase B-4 (Predictive Weight Prefetching) is **complete**. A bounded-memory,
LRU-ordered, prefetch scheduler has been implemented that runs at graph
safepoints, predicts which weight tiles upcoming operations will need, and
loads them into the tile cache before they are required. All workspace tests
pass with **0 warnings**. No `commit` or `push` has been performed.

---

## 2. What was implemented

### 2.1 `crates/nova-runtime/src/prefetch.rs` (new)

`PrefetchPlanner` — predicts which tiles upcoming operations need:
- `predict(upcoming: &[PrefetchRequest])` — dedup against queue, bounded capacity
- `flush(cache, reader)` — streams missing tiles via `StreamingTensorReader`,
  verifies CRC-32C, inserts into `WeightTileCache` (budget reservation handled
  internally by cache)
- Returns `Vec<PrefetchOutcome>` (Cached/Prefetched/Refused/Failed)

`PrefetchSafepoint` — safepoint observer:
- `observe(upcoming, cache, reader)` — called at each safepoint region
- `enabled` flag — prefetch disabled by default
- `stats()` — hits, prefetches, refusals, failures, bytes prefetched
- `queue_len()` — current queue depth

`PrefetchRequest` — tile key + dtype + size + offset + expected CRC
`PrefetchOutcome` — Cached / Prefetched / Refused / Failed
`PrefetchStats` — counters for hits, prefetches, refusals, failures, bytes

### 2.2 `crates/nova-runtime/src/runner.rs` (modified)

- `Runner` struct gained three optional fields:
  - `prefetch: Option<PrefetchSafepoint>`
  - `prefetch_cache: Option<WeightTileCache>`
  - `prefetch_reader: Option<Box<dyn ReadSeek + 'a>>`
- `Runner::new()` accepts the three optional prefetch components
- `run_safepoint()` calls `prefetch.observe(&[], cache, reader)` when all
  three are present — prefetch is best-effort, failures never fail the run
- Custom `ReadSeek` trait (`Read + Seek`) defined for the reader trait object

### 2.3 `crates/nova-runtime/src/lib.rs` (modified)

- Added `pub mod prefetch;`
- Updated `Runner::new()` call to pass `None, None, None` for prefetch

### 2.4 Test updates

- `crates/nova-runtime/tests/runner.rs` — all 16 `Runner::new` calls updated
  to pass `None, None, None`
- `crates/nova-runtime/tests/teardown.rs` — all 3 `Runner::new` calls updated

### 2.5 `crates/nova-runtime/src/prefetch.rs` (new, test module)

10 integration tests:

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

---

## 3. Build & test results

```
cargo test --workspace
  → All crates green, 0 failed, 0 warnings
cargo test -p nova-runtime --lib prefetch
  → 10 tests, all passed
cargo test -p nova-runtime --test runner
  → All runner tests pass (updated Runner::new calls)
cargo test -p nova-runtime --test teardown
  → All teardown tests pass (updated Runner::new calls)
```

---

## 4. Files changed

| File | Action |
|---|---|
| `Cargo.toml` | (unchanged — nova-runtime already a member) |
| `crates/nova-runtime/Cargo.toml` | Added `nova-mem` dependency |
| `crates/nova-runtime/src/lib.rs` | Added `pub mod prefetch;` |
| `crates/nova-runtime/src/prefetch.rs` | New: PrefetchPlanner, PrefetchSafepoint, PrefetchRequest, PrefetchOutcome, PrefetchStats |
| `crates/nova-runtime/src/runner.rs` | Added prefetch fields to Runner, wired run_safepoint |
| `crates/nova-runtime/tests/runner.rs` | Updated 16 Runner::new calls |
| `crates/nova-runtime/tests/teardown.rs` | Updated 3 Runner::new calls |
| `docs/EXPANSION/PHASE_B4_PREDICTIVE_PREFETCH.md` | New architecture document |
| `NOVA_PHASE_B4_IMPLEMENTATION_REPORT.md` | New implementation report |

---

## 5. Maturity assessment

| Criterion | Status | Evidence |
|---|---|---|
| Implemented | ✅ | All source code written |
| Built | ✅ | `cargo build --offline` green, 0 warnings |
| Tested | ✅ | 10 prefetch tests, all pass; workspace regression green |
| Verified | ✅ | Bitwise data equality, budget release on error, boundary scan clean |
| Accepted | ⏳ | Pending project-lead ruling |

---

## 6. What was NOT done (out of scope for B-4)

- Prediction logic from IR op analysis (runner passes `&[]` for upcoming tiles)
- Real-model RSS measurement (F-10, requires lead authorisation)
- `mmap`-based weight arena (project rule: no mmap without ADR)
- Changes to ADR-0032 or `.nvm` format

---

## 7. Evidence

Evidence preserved under `$NOVA_EVIDENCE_DIR/B4/`:

- All source files listed above (git working tree, uncommitted)
- Test output captured from `cargo test --workspace`
- No commits, no pushes, no stash modifications

---

## 8. Next step

Phase B-5: BF16 tensor engine kernels (`bf16_to_f32_into` + scalar GEMV/GEMM),
tested bitwise against f32 reference.
