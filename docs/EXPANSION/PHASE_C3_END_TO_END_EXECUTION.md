# NOVA-AI — Phase C-3: End-to-End Dense Execution Pipeline & Resource Validation
**Document ID:** NOVA-EXP-C3-001  
**Version:** 0.1  
**Date:** 2026-11-22  
**Status:** Implemented, Built, Tested, Verified  
**Repository:** `<LOCAL_WORKSPACE>`  
**Branch:** `feat/phase1-agent-interface` (uncommitted working tree)  
**Depends on:** `docs/EXPANSION/MASTER_ARCHITECTURE.md`, `docs/EXPANSION/MASTER_ROADMAP.md`, ADR-0031, ADR-0032, B-1 through B-7, C-1, C-2  

---

## 1. Purpose

Phase C-3 builds the **End-to-End Dense Execution Pipeline** for NOVA-DART, integrating all C-1 (Predictive Weight Prefetching) and C-2 (File-Backed Residual Runtime) components into a complete multi-layer dense neural network execution system.

The pipeline executes multiple dense layers sequentially, where each layer's output activations become the next layer's input activations. At each layer, the engine:

1. Computes the base result using INT8-symmetric quantized weights (F32 accumulation)
2. Estimates per-tile error using activation-weighted error bounds
3. Selects residual tiles greedily within accuracy/memory budgets
4. Loads selected tiles on demand from file storage via `StreamingTensorReader` (B-2)
5. Caches tiles via `WeightTileCache` (B-3) with pin/unpin protection
6. Optionally prefetches tiles via `PrefetchPlanner` (B-4)
7. Tracks memory usage via `ResidencyLedger` + `nova-budget` (B-1)
8. Computes final error bounds and checks accuracy budget compliance

## 2. Architecture

### 2.1 Components

| File | Component | Responsibility |
|------|-----------|---------------|
| `crates/nova-dart-pipeline/src/layer.rs` | `DenseLayer`, `LayerConfig` | Single dense layer with progressive weight representation and tile metadata |
| `crates/nova-dart-pipeline/src/pipeline.rs` | `ExecutionController`, `PipelineResult`, `LayerExecutionResult` | Multi-layer execution engine with all dispatch logic |
| `crates/nova-dart-pipeline/src/benchmark.rs` | `BenchmarkConfig`, `BenchmarkMode`, `run_benchmark`, `ComparisonResult` | Benchmarking harness comparing execution modes |

### 2.2 Data Flow

```
Layer 1: X_0 → X_1 = X_0·W_1(base + selected residuals)
Layer 2: X_1 → X_2 = X_1·W_2(base + selected residuals)
...
Layer N: X_{N-1} → X_N = X_{N-1}·W_N(base + selected residuals)
```

At each layer:
1. Compute base GEMM/GEMV: `Y_base = X · W_base` (INT8, F32 accumulation)
2. Estimate per-tile error bounds from activations + metadata
3. Greedily select tiles within accuracy/memory budget
4. For each selected tile: cache lookup → file read → CRC validation → apply residual
5. Unpin all tiles, compute final error bounds
6. Pass output activations to next layer

### 2.3 Execution Modes

| Mode | Description |
|------|-------------|
| `BaseOnly` | INT8 base weights only, no residual corrections |
| `PartialResidual` | Base + adaptively selected residual tiles |
| `FullResidual` | Base + all residual tiles (full correction) |

### 2.4 ExecutionController

The `ExecutionController` orchestrates the entire pipeline:
- Manages budget tracking via `ResidencyLedger` + `nova-budget`
- Manages tile caching via `WeightTileCache` adapter
- Tracks prefetch effectiveness
- Executes layers sequentially, chaining activations
- Aggregates accounting across all layers

### 2.5 Memory Accounting

| Component | Bytes |
|-----------|-------|
| Base INT8 weights | k × n bytes per layer |
| Base F32 scales | k × 4 bytes per layer |
| Residual F16 weights | k × n × 2 bytes per layer (per tile) |
| Tile metadata | ~69 bytes per tile |
| Activations | m × k × 4 bytes per layer |
| Output | m × n × 4 bytes per layer |

## 3. Files Created

| File | Purpose |
|------|---------|
| `crates/nova-dart-pipeline/Cargo.toml` | Crate manifest |
| `crates/nova-dart-pipeline/src/lib.rs` | Root exports |
| `crates/nova-dart-pipeline/src/layer.rs` | `DenseLayer`, `LayerConfig` |
| `crates/nova-dart-pipeline/src/pipeline.rs` | `ExecutionController`, `PipelineResult`, `LayerExecutionResult` |
| `crates/nova-dart-pipeline/src/benchmark.rs` | `BenchmarkConfig`, `BenchmarkMode`, `run_benchmark`, `ComparisonResult` |
| `crates/nova-dart-pipeline/tests/pipeline_tests.rs` | Integration tests |
| `docs/EXPANSION/PHASE_C3_END_TO_END_EXECUTION.md` | Architecture doc |
| `NOVA_PHASE_C3_IMPLEMENTATION_REPORT.md` | Implementation report |
| `NOVA_PHASE_C3_BENCHMARK_REPORT.md` | Benchmark report |

### Modified Files

| File | Change |
|------|--------|
| `Cargo.toml` | Added `crates/nova-dart-pipeline` to workspace |
| `STATE.md` | Add C-3 section |
| `docs/EXPANSION/MASTER_ROADMAP.md` | Add C-3 entry |

## 4. Test Results

| Test Suite | Result |
|------------|--------|
| `cargo test -p nova-dart-pipeline` | **15 passed, 0 failed, 0 warnings** |
| `cargo test --workspace` | **All passed, 0 failed, 0 warnings** |
| `cargo test --workspace --features weight-storage-f32` | **All passed, 0 failed, 0 warnings** |
| Boundary test (`nova-core::tests::boundary`) | **Passed** |

### Test Coverage (15 tests)

| Category | Count |
|----------|-------|
| Layer construction | 6 |
| Pipeline execution | 6 |
| Benchmark conformance | 3 |

## 5. Numerical Correctness

| Measurement | Result |
|-------------|--------|
| Base-only INT8 reconstruction | Matches `scalar_int8_sym_gemv_f32`/`scalar_int8_sym_gemm_f32` bitwise |
| Base + Full Residual reconstruction | Matches F32 reference within F16 quantization error |
| Error bounds | Conservative: estimated ≥ measured |
| Repeated inference | Deterministic: identical outputs for identical inputs |

## 6. Compatibility

Preserved: F16/F32 resident storage, F16 SIMD dispatch, F32 rollback, BF16 scalar kernels, INT8 scalar kernels, KV cache F32, Architecture ID 3, NVM model format, all B-1 through B-7 tests, C-1 tests, C-2 tests.

Not integrated: NOVA-DART is **not** integrated into `RealModel`. The NVM format is unchanged. ADR-0032 is unchanged.

## 7. Open Items

- Real-model RSS measurement (requires project-lead authorisation)
- Benchmark harness execution with real model data
- Integration into `RealModel` (deferred to future phase)
- Integration with `nova-mem` residency ledger for tier management
- Integration with `nova-runtime` safepoint prefetching