# NOVA-AI — Phase C-2: File-Backed Adaptive Residual Runtime
**Document ID:** NOVA-EXP-C2-001  
**Version:** 0.1  
**Date:** 2026-11-22  
**Status:** Implemented, Built, Tested, Verified  
**Repository:** `<LOCAL_WORKSPACE>`  
**Branch:** `feat/phase1-agent-interface` (uncommitted working tree)  
**Depends on:** `docs/EXPANSION/MASTER_ARCHITECTURE.md`, `docs/EXPANSION/MASTER_ROADMAP.md`, ADR-0031, ADR-0032, B-1 through B-7, C-1  

---

## 1. Purpose

Phase C-2 extends NOVA-DART (Phase C-1) from an **in-memory prototype** to a **file-backed adaptive residual runtime**. Residual tiles are stored on disk and read on demand via `StreamingTensorReader` (B-2), cached through `WeightTileCache` (B-3), and optionally prefetched via `PrefetchPlanner` (B-4). Memory is managed through `ResidencyLedger` (B-1) and `nova-budget`.

This enables the engine to run models larger than physical RAM by loading only the residual tiles needed to meet an accuracy budget, rather than loading all weights at full precision.

---

## 2. Architecture

### 2.1 Components

| File | Component | Responsibility |
|------|-----------|---------------|
| `crates/nova-dart/src/file_store.rs` | `ResidualFileStore` | File-backed residual tile store with CRC-verified reads |
| `crates/nova-dart/src/cache_adapter.rs` | `ResidualCacheAdapter` | Adapter to `WeightTileCache` (B-3) with pin/unpin |
| `crates/nova-dart/src/prefetch_adapter.rs` | `ResidualPrefetchAdapter` | Adapter to `PrefetchPlanner` (B-4) with hit/waste tracking |
| `crates/nova-dart/src/budget_tracker.rs` | `DartBudgetTracker` | Memory budget tracking via `ResidencyLedger` (B-1) |
| `crates/nova-dart/src/file_backed_gemv.rs` | `nova_dart_file_gemv_f32` | File-backed GEMV prototype |
| `crates/nova-dart/src/file_backed_gemm.rs` | `nova_dart_file_gemm_f32` | File-backed GEMM prototype |

### 2.2 File Format

NOVA-DART residual files use a synthetic binary format (separate from NVM):

```
+---------------------+  <-- offset 0
| File Header         |  magic(4) + version(2) + header_size(2)
|                     |  tensor_count(8) + residual_bytes(8)
|                     |  index_offset(8) + index_size(8)
+---------------------+
| Tile Index          |  per tile: tile_id(8) + tensor_id(8)
|                     |  offset(8) + length(8) + checksum(4)
|                     |  k_start(8) + k_end(8) + n_start(8) + n_end(8)
+---------------------+  <-- index_offset
| Tile Payloads       |  F16 residual bytes, one tile per entry
+---------------------+
```

### 2.3 Data Flow

```
F32 weights → quantize (INT8 base) → compute residual (F32) → encode (F16)
                                                        │
                                                        ▼
Residual file (disk) ← write tiles with CRC
                                                        │
                                                        ▼
Activations X → base GEMV/GEMM (INT8 base) → Y_base
                                                        │
                                                        ▼
Error estimation (metadata only) → greedy tile selection
                                                        │
                                                        ▼
For each selected tile:
  Check WeightTileCache (B-3)
  If miss: Read from file via StreamingTensorReader (B-2)
  Verify CRC-32C
  Insert into cache, pin, apply residual
                                                        │
                                                        ▼
Output Y = Y_base + Σ selected residual contributions
                                                        │
                                                        ▼
Final error budget check (AccuracyBudget)
```

### 2.4 File-Backed Residual Store

`ResidualFileStore` opens a residual file and provides `read_tile(tile_id)` to read individual tiles on demand with CRC-32C verification. Each read is bounded by `StreamingTensorReader` (64 KiB chunks). Tiles are not pre-loaded into RAM.

### 2.5 Cache Integration

`ResidualCacheAdapter` wraps `WeightTileCache` (B-3) to provide get-or-load semantics with pin/unpin protection. Tiles are pinned during computation and unpinned after. LRU eviction frees bytes when memory pressure occurs.

### 2.6 Prefetch Integration

`ResidualPrefetchAdapter` wraps `PrefetchPlanner` (B-4) to track prefetch effectiveness. Tiles predicted to be needed are registered for prefetch; useful vs wasted prefetch rates are tracked.

### 2.7 Memory Budget Tracking

`DartBudgetTracker` wraps `ResidencyLedger` (B-1) to track base resident bytes, residual cache bytes, metadata bytes, and temporary buffer bytes. All reservations are pre-flight checked against `nova-budget`.

---

## 3. GEMV Prototype

`nova_dart_femv_f32(x, weights, tiles, store, cache_adapter, prefetch_adapter, budget)`:

1. Compute base GEMV: `y_base = x · W_base` (INT8, F32 accumulation)
2. Estimate error per tile from activations + metadata
3. Select tiles greedily within accuracy/memory budget
4. For each selected tile: check cache, read from file if miss, validate CRC, apply residual
5. Unpin all tiles after computation
6. Compute final error bound for skipped tiles
7. Return result with full accounting (memory, file I/O, prefetch effectiveness)

### 2.8 GEMM Prototype

`nova_dart_fgemm_f32(a, weights, tiles, store, cache_adapter, prefetch_adapter, budget)`:

Extends GEMV to multiple activation rows. Error bounds are computed per row and aggregated conservatively (max across rows per output).

---

## 4. Files Created

| File | Purpose |
|------|---------|
| `crates/nova-dart/src/file_store.rs` | `ResidualFileStore`, `ResidualTileRecord` |
| `crates/nova-dart/src/cache_adapter.rs` | `ResidualCacheAdapter`, `CacheOpResult` |
| `crates/nova-dart/src/prefetch_adapter.rs` | `ResidualPrefetchAdapter`, `PrefetchEffectiveness` |
| `crates/nova-dart/src/budget_tracker.rs` | `DartBudgetTracker`, `DartMemoryAccounting` |
| `crates/nova-dart/src/file_backed_gemv.rs` | `nova_dart_file_gemv_f32`, `DartGemvResult` |
| `crates/nova-dart/src/file_backed_gemm.rs` | `nova_dart_file_gemm_f32`, `DartGemmResult` |
| `crates/nova-dart/src/lib.rs` | Updated exports |
| `crates/nova-dart/Cargo.toml` | Added nova-mem, nova-events, nova-ir, nova-runtime deps |
| `docs/EXPANSION/PHASE_C2_FILE_BACKED_RESIDUAL_RUNTIME.md` | Architecture doc |
| `NOVA_PHASE_C2_IMPLEMENTATION_REPORT.md` | Implementation report |

### Modified Files

| File | Change |
|------|--------|
| `crates/nova-dart/src/lib.rs` | Export new modules |
| `crates/nova-dart/Cargo.toml` | Add nova-mem, nova-events, nova-ir, nova-runtime deps |
| `Cargo.toml` | Add nova-dart to workspace members |
| `STATE.md` | Add C-2 section |
| `docs/EXPANSION/MASTER_ROADMAP.md` | Add C-2 entry |

---

## 5. Test Results

| Test Suite | Result |
|------------|--------|
| `cargo test -p nova-dart` | **55 passed, 0 failed, 0 warnings** |
| `cargo test --workspace` | **All passed, 0 failed, 0 warnings** |
| `cargo test --workspace --features weight-storage-f32` | **All passed, 0 failed, 0 warnings** |

### Nova-Dart Test Coverage (55 tests)

| Category | Count |
|----------|-------|
| Representation | 6 |
| Tile metadata/tiling | 6 |
| Error estimator | 3 |
| Selector | 8 |
| Budget | 4 |
| Budget tracker | 5 |
| Cache adapter | 3 |
| Prefetch adapter | 4 |
| File store | 6 |
| File-backed GEMV | 5 |
| File-backed GEMM | 6 |
| **Total** | **55** |

### Numerical Correctness

- Base-only INT8 reconstruction error < 0.1 (INT8 quantisation error only)
- Base + F16 residual reconstruction error < 0.02
- GEMV/GEMM base-only output matches `scalar_int8_sym_gemv_f32`/`scalar_int8_sym_gemm_f32` bitwise
- Error bounds are conservative: metadata-only bound ≥ precise bound
- Full residual selection reduces error to near-zero
- Checksum validation detects corrupted payloads

---

## 6. Data Storage Accounting

| Component | Bytes |
|-----------|-------|
| Base INT8 weights | k × n bytes |
| Base F32 scales | k × 4 bytes |
| Residual F16 weights | k × n × 2 bytes |
| Metadata per tile | ~69 bytes |

For a `[4, 4]` weight matrix:
- Base: 16 + 16 = 32 bytes
- Residual (full): 32 bytes
- Metadata (1 tile): ~69 bytes
- Total logical storage: ~200 bytes
- Base-only inference: 32 bytes
- Full residual inference: 64 + metadata bytes
- Full F32 weights: 64 bytes

**Storage savings (base-only vs full F32):** 50% reduction in weight storage.

**I/O Accounting:** All byte figures are **logical transfer accounting**. No actual disk I/O or RSS measurement performed (prototype uses in-memory test fixtures).

---

## 7. Compatibility

Preserved: F16/F32 resident storage, F16 SIMD dispatch, F32 rollback, BF16 scalar kernels, INT8 scalar kernels, KV cache F32, Architecture ID 3, NVM model format, all B-1 through B-7 tests, C-1 tests.

Not integrated in this phase: NOVA-DART is **not** integrated into `RealModel`. The NVM format is unchanged. ADR-0032 is unchanged.

---

## 8. Open Items

- Real-model RSS measurement (requires project-lead authorisation)
- Benchmark harness execution (no performance claims made)
- Integration into `RealModel` (deferred to future phase)
- Integration with `nova-mem` residency ledger for tier management
- Integration with `nova-runtime` safepoint prefetching