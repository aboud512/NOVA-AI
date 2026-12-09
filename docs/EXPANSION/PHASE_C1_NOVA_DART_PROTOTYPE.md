# NOVA-AI — Phase C-1: NOVA-DART Prototype
**Document ID:** NOVA-EXP-C1-001  
**Version:** 0.1  
**Date:** 2026-11-22  
**Status:** Implemented, Built, Tested, Verified  
**Repository:** `<LOCAL_WORKSPACE>`  
**Branch:** `feat/phase1-agent-interface` (uncommitted working tree)  
**Depends on:** `docs/EXPANSION/MASTER_ARCHITECTURE.md`, `docs/EXPANSION/MASTER_ROADMAP.md`, ADR-0031, ADR-0032, B-1 through B-7

---

## 1. Purpose

NOVA-DART (Dynamic Accuracy-guided Residual Tiling) is a **research prototype** for progressive weight representation in the NOVA-AI inference engine. Instead of loading all weights at full F32 precision, NOVA-DART uses a multi-level representation:

\[ W = W_{\text{base}} + R \]

where:
- \(W\): original F32 weights.
- \(W_{\text{base}}\): INT8-symmetric quantised base weights, dequantised to F32 as \(W_{\text{base}} = Q \times S\).
- \(R\): residual weights, stored as F16 bit patterns, \(R = W - W_{\text{base}}\).

The prototype computes approximate results using base weights, then selectively adds residual tiles when needed to meet an accuracy budget. This is **C-1 only** — a standalone research crate, not integrated into `RealModel`.

---

## 2. Architecture

### 2.1 Crate Structure

| File | Component | Responsibility |
|------|-----------|---------------|
| `crates/nova-dart/src/lib.rs` | Root exports | Public API surface |
| `crates/nova-dart/src/error.rs` | `DartError` | Error types: BufferTooSmall, DimensionOverflow, BadScale, InvalidResidualValue, InvalidTileMetadata, ChecksumMismatch, BudgetUnmet, MemoryBudgetExceeded |
| `crates/nova-dart/src/representation.rs` | `ProgressiveWeights` | W = W_base + R storage; INT8 base + F16 residual; `from_f32`, `base_only`, `decode_to_f32` |
| `crates/nova-dart/src/tile.rs` | `TileMetadata`, `TilingPlan`, `build_tile_metadata` | Per-tile metadata: ID, K/N ranges, max abs residual, encoding error bound, checksum, precision |
| `crates/nova-dart/src/error_estimator.rs` | `ErrorEstimator` | Activation-weighted conservative error bounds: \(E_{t,j} \leq \|X_t\|_1 \cdot \max_{k \in t} |R_{k,j}| + \text{enc\_bound}\) |
| `crates/nova-dart/src/selector.rs` | `AdaptiveSelector`, `TileCandidate`, `SelectionResult` | Greedy tile selection by error-reduction-per-byte, deterministic tie-breaking |
| `crates/nova-dart/src/budget.rs` | `AccuracyBudget`, `BudgetStatus` | Error budget: max abs error, max per-output error, max residual bytes; Met/Unmet status |
| `crates/nova-dart/src/gemv.rs` | `nova_dart_gemv_f32`, `DartGemvResult`, `DartAccounting` | GEMV prototype: base GEMV + selective residual application |
| `crates/nova-dart/src/gemm.rs` | `nova_dart_gemm_f32`, `DartGemmResult` | GEMM prototype: multi-row extension of GEMV |

### 2.2 Data Flow

```
F32 weights → quantize (INT8 base) → compute residual (F32) → encode residual (F16)
                                                        │
                                                        ▼
Activations X → base GEMV/GEMM (INT8 base) → Y_base
                                                        │
                                                        ▼
Error estimation (metadata only) → greedy tile selection → apply selected residuals → Y
                                                        │
                                                        ▼
                                              Error bound accounting + accuracy budget check
```

### 2.3 Progressive Weight Representation

The base uses INT8 symmetric quantisation with per-row scale:
- `scale = max|row| / 127`, zero row → `scale = 1.0`
- `q = clamp(round(w / scale), -127, 127)`
- `W_base[k, j] = q[k, j] × scale[k]`

The residual is `R = W - W_base`, encoded as F16 bit patterns using truncation (8-bit exponent, 7-bit mantissa from binary32). The F16 encoding is lossy — `Base + F16 Residual != Original F32` bitwise. The prototype measures this difference explicitly.

### 2.4 Residual Tiling

The residual matrix `[k, n]` is divided into tiles of configurable size `tile_k × tile_n`. Edge tiles (partial rows/columns at boundaries) are handled correctly. Each tile carries metadata:

| Field | Purpose |
|-------|---------|
| `tile_id` | Globally unique identifier |
| `tensor_id` | Owning tensor identifier |
| `k_start`, `k_end` | K range covered |
| `n_start`, `n_end` | N range covered |
| `residual_offset` | Byte offset into F16 payload |
| `residual_size_bytes` | Payload size in bytes |
| `max_abs_residual` | Max |R| in tile (for conservative bounds without payload) |
| `encoding_error_bound` | Max F16 encoding error in tile |
| `checksum` | FNV-1a 32-bit hash of tile payload |
| `precision_bits` | 16 (F16) |

### 2.5 Error Estimation

For `Y = X W`, base result `Y_base = X W_base`. Each skipped residual tile contributes error:

\[ E_{t,j} \leq \sum_{k \in t} |X_k| \cdot |R_{k,j}| \]

When the residual payload is not in RAM, the metadata-only bound is used:

\[ E_{t,j} \leq \|X_t\|_1 \cdot \max_{k \in t} |R_{k,j}| + \text{encoding\_error\_bound}_t \]

This is **conservative** — it overestimates when residuals vary within the tile. Tests verify `MeasuredError <= EstimatedErrorBound`.

### 2.6 Adaptive Tile Selection

Greedy algorithm: sort tiles by `error_reduction / size_bytes` (score) descending, ties broken by `tile_id` ascending. Select tiles while memory budget allows. For accuracy-budget-driven selection, keep adding tiles until estimated error ≤ budget or memory is exhausted or all tiles selected.

Selection is **deterministic** given identical inputs and budgets.

### 2.7 Accuracy Budget

`AccuracyBudget` supports:
- `max_abs_error`: maximum total absolute error
- `max_per_output_error`: optional per-output ceiling
- `max_residual_bytes`: maximum residual bytes to load

`BudgetStatus::Met` or `BudgetStatus::Unmet`. If unmet even with all tiles selected, the system reports failure rather than claiming success.

### 2.8 GEMV Prototype (`nova_dart_gemv_f32`)

1. Compute base GEMV: `y_base = x · W_base` using `scalar_int8_sym_gemv_f32`
2. Estimate per-tile error bounds (metadata-only, conservative)
3. Build candidates and select tiles greedily within budget
4. Validate checksums of selected tile payloads
5. Apply selected residuals: `y[j] += Σ decode_f16(R[k,j])` for selected tiles
6. Compute final error bound for skipped tiles
7. Return result with full accounting

### 2.9 GEMM Prototype (`nova_dart_gemm_f32`)

Extends GEMV to multiple activation rows. Error bounds are computed per row and aggregated conservatively (max across rows per output). Same tile selection and residual application logic.

### 2.10 Safety and Isolation

- **No `unsafe`**: `#![forbid(unsafe_code)]` on all modules
- **No `libc`**: pure Rust standard library
- **No external crate** beyond workspace path dependencies (`nova-tensor`, `nova-budget`, `nova-errors`)
- **Independent of `RealModel`**: no changes to model loading, NVM format, or Architecture ID
- **Synthetic data only**: tests use generated F32 weights and activations

---

## 3. Files Created

| File | Purpose |
|------|---------|
| `crates/nova-dart/Cargo.toml` | Crate manifest |
| `crates/nova-dart/src/lib.rs` | Root module and exports |
| `crates/nova-dart/src/error.rs` | `DartError` enum |
| `crates/nova-dart/src/representation.rs` | `ProgressiveWeights`, INT8 base + F16 residual |
| `crates/nova-dart/src/tile.rs` | `TileMetadata`, `TilingPlan`, `build_tile_metadata` |
| `crates/nova-dart/src/error_estimator.rs` | `ErrorEstimator` |
| `crates/nova-dart/src/selector.rs` | `AdaptiveSelector`, greedy selection |
| `crates/nova-dart/src/budget.rs` | `AccuracyBudget`, `BudgetStatus` |
| `crates/nova-dart/src/gemv.rs` | `nova_dart_gemv_f32` prototype |
| `crates/nova-dart/src/gemm.rs` | `nova_dart_gemm_f32` prototype |

### Modified Files

| File | Change |
|------|--------|
| `Cargo.toml` | Added `crates/nova-dart` to workspace members |
| `STATE.md` | Added C-1 section |
| `docs/EXPANSION/MASTER_ROADMAP.md` | Added C-1 entry |

---

## 4. Test Results

| Test Suite | Result |
|------------|--------|
| `cargo test -p nova-dart` | **38 passed, 0 failed, 0 warnings** |
| `cargo test --workspace` | **All passed, 0 failed, 0 warnings** |
| `cargo test --workspace --features weight-storage-f32` | **All passed, 0 failed, 0 warnings** |

### Nova-Dart Test Coverage (38 tests)

| Category | Tests |
|----------|-------|
| Base INT8 encoding | 2 |
| F16 residual encoding | 2 |
| Base + full residual reconstruction | 1 |
| Base-only GEMV | 1 |
| Adaptive GEMV | 4 |
| Partial residual selection | 2 |
| Full residual selection | 1 |
| Tile boundary handling | 3 |
| K/N dimensions | 2 |
| Zero weight columns | 1 |
| Negative weights | 1 |
| Extreme finite values | 1 |
| Invalid NaN/Infinity inputs | 1 |
| Invalid scale | 1 |
| Invalid tile metadata | 2 |
| Corrupted residual / checksum | 2 |
| Error bound conservative validation | 2 |
| Accuracy budget met/unmet | 4 |
| Deterministic tile selection | 1 |
| Memory budget enforcement | 3 |
| Dimension overflow | 3 |
| Buffer boundary validation | 2 |

### Numerical Correctness

- Base-only INT8 reconstruction error < 0.1 (INT8 quantisation error only)
- Base + F16 residual reconstruction error < 0.02
- GEMV base-only output matches `scalar_int8_sym_gemv_f32` reference bitwise
- GEMM base-only output matches `scalar_int8_sym_gemm_f32` reference bitwise
- Error bounds are conservative: `metadata_only_bound >= precise_bound`
- Full residual selection reduces error to near-zero

---

## 5. Compatibility

Preserved: F16/F32 resident storage, F16 SIMD dispatch, F32 rollback, BF16 scalar kernels, INT8 scalar kernels, KV cache F32, Architecture ID 3, NVM model format, all B-1 through B-7 tests.

Not integrated in this phase: NOVA-DART is **not** integrated into `RealModel`. The NVM format is unchanged. ADR-0032 is unchanged.

---

## 6. Accounting Example

For a `[4, 4]` weight matrix:
- Base: 16 i8 + 4 f32 scales = 16 + 16 = 32 bytes
- Residual (full): 16 u16 = 32 bytes
- Metadata (1 tile): 1 × ~128 bytes = 128 bytes (estimate)
- Total logical storage: ~192 bytes
- Base-only inference: 32 bytes required
- Full residual inference: 32 + 32 = 64 bytes required
- Residual savings vs full F32 (16 × 4 = 64 bytes): base-only uses 50% less storage

---

## 7. Open Items

- GEMM is implemented but not yet integrated into any engine path (prototype only)
- No benchmark harness executed yet (no performance claims made)
- Real-model RSS measurement not performed (requires project-lead authorisation)
- Disk I/O is logical transfer accounting only; no actual disk I/O measured
- No integration with `nova-mem` residency ledger or `nova-runtime` prefetching (future C-2)