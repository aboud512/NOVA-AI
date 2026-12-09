# NOVA-AI — Phase C-3: Exhibition Readiness Audit Report
**Document ID:** NOVA-EXP-C3-AUDIT-001  
**Version:** 0.1  
**Date:** 2026-11-22  
**Status:** Final — Audit Complete  
**Repository:** `<LOCAL_WORKSPACE>`  
**Branch:** `feat/phase1-agent-interface`  
**Working tree:** Uncommitted modifications present (no commit, no push)

> **Publication note (2026-12-09):** the workspace count stated in this historical audit (**28**) is superseded. The current workspace has **27 member packages** under `crates/` (27 `Cargo.toml` files; the root manifest is virtual and is not a package), verified in NOVA-STABILIZATION-006. The rest of this audit is retained unchanged as a dated record.

---

## 1. PROJECT_REALITY: Current State of the Repository

### 1.1 Workspace Composition

The workspace contains **28 crates** across the following domains:

| Domain | Crates | Status |
|--------|--------|--------|
| Core infrastructure | nova-core, nova-errors, nova-budget, nova-events, nova-session, nova-types, nova-canonical, nova-request, nova-validate | Implemented, tested |
| Agent interface | nova-agent-interface, nova-ipc, nova-stub-executor, nova-conformance | Implemented, tested |
| IR / VM | nova-ir, nova-vm, nova-vm-executor | Implemented, tested |
| Memory / budget | nova-mem, nova-budget | Implemented, tested |
| Tensor engine | nova-tensor | Implemented, tested (F16, BF16, INT8, AVX2/SSE2 kernels) |
| Model format | nova-models | Implemented, tested (.nvm/.nvt containers) |
| Inference engine | nova-engine | Implemented, tested (synthetic + real forward paths) |
| NOVA-DART (research) | nova-dart, nova-dart-pipeline | Implemented, tested (standalone, not integrated) |
| CLI | nova-cli | Implemented (info/models list/inspect only) |
| Benchmark | nova-bench | Implemented (harness only) |

**Total: 28 crates, zero external dependencies, workspace builds clean, all tests pass.**

### 1.2 What Is Actually Built vs What Is Reported

| Phase | Unit | Claimed Status | Actual Status | Integration Status |
|-------|------|----------------|---------------|-------------------|
| B-1 | nova-mem: ResidencyLedger, ResidencyPolicy | Implemented + tested | **Verified** — standalone crate, unit tested | Standalone, not wired into engine |
| B-2 | StreamingTensorReader | Implemented + verified | **Verified** — standalone crate | Standalone, not wired into engine |
| B-3 | WeightTileCache | Implemented + verified | **Verified** — standalone crate | Standalone, not wired into engine |
| B-4 | PrefetchPlanner | Implemented + verified | **Verified** — standalone crate | Standalone, not wired into engine |
| B-5 | BF16 scalar kernels | Implemented + verified | **Verified** — in nova-tensor | Integrated into nova-tensor, not into engine |
| B-6 | INT8 symmetric quantization | Implemented + verified | **Verified** — in nova-tensor | Integrated into nova-tensor, not into engine |
| B-7 | F16/F32 engine dispatch (dispatch_f16_gemm_f32/dispatch_f16_gemv_f32) | Implemented + verified | **Verified** — wired into nova-engine/real_forward.rs | **Integrated** into nova-engine |
| C-1 | NOVA-DART progressive weight representation | Implemented + tested | **Implemented** — standalone crate (nova-dart) | **Not integrated** with nova-engine |
| C-2 | NOVA-DART file-backed residual store | Implemented + tested | **Implemented** — standalone crate (nova-dart) | **Not integrated** with nova-engine |
| C-3 | NOVA-DART end-to-end pipeline | Implemented + tested | **Implemented** — standalone crate (nova-dart-pipeline) | **Not integrated** with nova-engine |

**Critical finding:** NOVA-DART (C-1/C-2/C-3) exists as a **separate, standalone crate** (`crates/nova-dart/` and `crates/nova-dart-pipeline/`) that is **not integrated** with `nova-engine`. The engine's `RealModel` uses its own F16 weight representation via `dispatch_f16_gemm_f32`/`dispatch_f16_gemv_f32` (B-7), which is a completely separate code path from NOVA-DART's `ProgressiveWeights`. There is **no code path** that loads a model through the DART pipeline and runs inference through it.

### 1.3 What Actually Exists vs What Is Claimed

| Claim | Reality |
|-------|---------|
| "NOVA-DART is integrated with B-2/B-3/B-4" | **False.** The crates compile together in the workspace but there is **no code path** that wires them together. `ResidualFileStore` reads its own synthetic file format, not `.nvm` files. `ResidualCacheAdapter` wraps `WeightTileCache` but nothing in `nova-engine` calls it. |
| "RealModel uses NOVA-DART progressive weights" | **False.** `RealModel` (in `crates/nova-engine/src/real_forward.rs`) uses its own `WeightStorage::F16`/`WeightStorage::F32` enum with `dispatch_f16_gemm_f32`/`dispatch_f16_gemv_f32`. It does not reference `ProgressiveWeights` or `ResidualFileStore` at all. |
| "End-to-end pipeline executes multi-layer dense models" | **Partially true.** `ExecutionController::execute_pipeline` exists in `nova-dart-pipeline` and works on synthetic `DenseLayer` objects. It does **not** load from `.nvm` files, does not use the engine's `RealModel`, and does not produce text output. |
| "nova-cli supports `nova run` / `nova chat`" | **False.** `nova-cli` only implements `nova info`, `nova models list`, `nova models inspect`, and `nova help`. Running models is explicitly "out of scope" and tracked in `NOVA_PRODUCT_ROADMAP.md`. |

---

## 2. ENGINE_READINESS: Inference Engine State

### 2.1 What Exists

| Component | Status | Notes |
|-----------|--------|-------|
| `RealModel` (real_forward.rs) | Implemented | Forward pass for synthetic (§4-shaped) and real (Qwen2.5-like) architectures |
| `real_generate` (real_generate.rs) | Implemented | Prefill/decode with paged KV cache |
| `Sampler` (sample.rs) | Implemented | Seeded sampling (SplitMix64) |
| KV cache | Implemented | Paged FP32, 4 tokens/page, prefix sharing, COW, LRU |
| F16 dispatch | Implemented | `dispatch_f16_gemm_f32` / `dispatch_f16_gemv_f32` via `Policy::Auto` |
| F32 rollback | Implemented | `--features weight-storage-f32` feature flag |
| NVM model reader | Implemented | `nova-models::nvm::ModelInventory` with CRC-checked loading |
| Tokenizer | Implemented | `nova-models::nvt::Tokenizer` (native BPE) |

### 2.2 What Does NOT Exist

| Missing Item | Impact |
|--------------|--------|
| `nova run` command | No way to load and run a model from CLI |
| `nova chat` command | No interactive chat session |
| Model loading from `.nvm` into RealModel | `RealModel::load` exists but is not wired to any CLI command |
| Tokenizer integration into inference | Tokenizer exists in `nova-models` but is not wired into the engine's generate path |
| Output streaming | No incremental token output to stdout |
| Model download / management | No model download or management commands |

### 2.3 What the CLI Actually Does

```
nova info              → Prints platform/engine summary (works)
nova models list [dir] | Lists .nvm files with CRC verification (works)
nova models inspect <file> | Full container inspection with CRC verification (works)
nova help              → Prints usage (works)
nova run               → DOES NOT EXIST
nova chat              → DOES NOT EXIST
```

---

## 3. MEMORY_READINESS: nova-mem / nova-budget / Streaming / Cache / Prefetch

### 3.1 What Exists (All Implemented and Tested)

| Component | Location | Status | Integration |
|-----------|----------|--------|-------------|
| `ResidencyLedger` | `crates/nova-mem/src/lib.rs` | Implemented + tested | Standalone, not wired to engine |
| `ResidencyPolicy` | `crates/nova-mem/src/lib.rs` | Implemented + tested | Standalone, not wired to engine |
| `StreamingTensorReader` | `crates/nova-mem/src/streaming.rs` | Implemented + tested | Standalone, not wired to engine |
| `WeightTileCache` | `crates/nova-mem/src/cache.rs` | Implemented + tested | Standalone, not wired to engine |
| `PrefetchPlanner` | `crates/nova-runtime/src/prefetch.rs` | Implemented + tested | Standalone, not wired to engine |
| `ResidencyGuard` | `crates/nova-mem/src/guard.rs` | Implemented + tested | Standalone, not wired to engine |
| Budget ledger | `crates/nova-budget/src/ledger.rs` | Implemented + tested | Standalone, not wired to engine |

### 3.2 Memory Budget Integration Status

| Budget Component | Wired Into Engine? | Notes |
|------------------|-------------------|-------|
| `ResidencyLedger` | NO | Standalone crate, unit tested only |
| `nova-budget::Ledger` | NO | Standalone crate, unit tested only |
| `DartBudgetTracker` | NO | Inside nova-dart crate only, not connected to engine |
| WeightTileCache | NO | Standalone crate, unit tested only |

### 3.4 Memory Budget Ceilings

| Level | Ceiling | Enforced? |
|-------|---------|---------|
| Process | Not configured | Not wired |
| Session | Not configured | Not wired |
| Model | Not configured | Not wired |
| Layer | Not configured | Not wired |
| Operation | Not configured | Not wired |

---

## 4. NOVA_DART_READINESS: C-1 / C-2 State

### 4.1 What Exists (All Implemented and Tested in Isolation)

| Component | File | Status |
|-----------|------|--------|
| `ProgressiveWeights` | `crates/nova-dart/src/representation.rs` | Implemented — F16/F32 decomposition, INT8 base |
| `ResidualFileStore` | `crates/nova-dart/src/file_store.rs` | Implemented — file format with CRC-32C, per-tile indexing |
| `ResidualCacheAdapter` | `crates/nova-dart/src/cache_adapter.rs` | Implemented — WeightTileCache wrapper with pin/unpin |
| `ResidualPrefetchAdapter` | `crates/nova-dart/src/prefetch_adapter.rs` | Implemented — prefetch hit/waste tracking |
| `DartBudgetTracker` | `crates/nova-dart/src/budget_tracker.rs` | Implemented — memory accounting |
| `ErrorEstimator` | `crates/nova-dart/src/error_estimator.rs` | Implemented — activation-weighted error bounds |
| `AdaptiveSelector` | `crates/nova-dart/src/selector.rs` | Implemented — greedy tile selection |
| `AccuracyBudget` | `crates/nova-dart/src/budget.rs` | Implemented — error + memory budgets |
| `nova_dart_gemv_f32` | `crates/nova-dart/src/gemv.rs` | Implemented — scalar reference |
| `nova_dart_gemm_f32` | `crates/nova-dart/src/gemm.rs` | Implemented — scalar reference |
| `nova_dart_file_gemv_f32` | `crates/nova-dart/src/file_backed_gemv.rs` | Implemented — file-backed GEMV |
| `nova_dart_file_gemm_f32` | `crates/nova-dart/src/file_backed_gemm.rs` | Implemented — file-backed GEMM |
| `ExecutionController` | `crates/nova-dart-pipeline/src/pipeline.rs` | Implemented — multi-layer pipeline |
| `DenseLayer` | `crates/nova-dart-pipeline/src/layer.rs` | Implemented — single layer spec |

### 4.2 What Does NOT Exist (Critical Gaps)

| Missing Item | Impact |
|--------------|--------|
| No file writer for `.dart` residual files | `ResidualFileStore::open` only reads; no writer exists to create `.dart` files from trained weights |
| No integration between `ProgressiveWeights` and `RealModel` | Two separate weight representations; no conversion path |
| No integration between `ExecutionController` and `RealModel` | Pipeline runs on synthetic `DenseLayer` objects only |
| No integration between `ResidualFileStore` and `.nvm` files | File store uses synthetic format, not `.nvm` |
| No `nova run` command | No CLI entry point for running inference |
| No tokenizer integration into pipeline | Tokenizer exists but is not wired to the pipeline |

### 4.3 What Actually Works (Verified by Tests)

| Test | Result |
|------|--------|
| `cargo test -p nova-dart` | 47 passed, 0 failed |
| `cargo test -p nova-dart-pipeline` | 15 passed, 0 failed |
| `cargo test --workspace` | All passed, 0 warnings |

All tests pass **in isolation**. No cross-crate integration tests exist between `nova-dart-pipeline` and `nova-engine`.

---

## 5. MODEL_SUPPORT: Model Format Support

### 5.1 Supported Formats

| Format | Status | Details |
|--------|--------|---------|
| `.nvm` (model container) | Implemented | Reader only, CRC32C verified, architecture IDs 1/2/3 |
| `.nvt` (tokenizer container) | Implemented | Reader only, native BPE |
| `.dart` (DART residual) | Implemented (writer missing) | Reader only via `ResidualFileStore`, no writer exists |
| Safetensors | Not supported | Listed in `nova-models/src/fused_crc.rs` but not implemented |
| GGUF | Not supported | Not present in codebase |
| ONNX | Not supported | Not present in codebase |

### 5.2 Architecture IDs

| ID | Name | Status |
|----|------|--------|
| 1 | Synthetic tiny | Implemented (fixture only) |
| 2 | §4-shaped small (GQA) | Implemented (random-weight fixture only) |
| 3 | Qwen2.5 | PROVISIONAL, unratified (ADR-0031) |

### 5.3 Real Model Support

| Item | Status |
|------|--------|
| `NOVA-1/model.nvm` | Exists but **not loadable** — Architecture ID 3 is "provisional, unratified (ADR-0031)" |
| Real weights | Not available — only synthetic random-weight fixtures exist |
| Tokenizer for real model | Not available — only synthetic fixture tokenizer |

---

## 6. USER_INTERFACE_READINESS

### 6.1 What Exists

| Component | Status |
|-----------|--------|
| `nova-cli` | Implemented (R1 — info, models list, models inspect, help only) |
| `nova-ipc` | Implemented (stdio JSON-RPC, byte-parity with in-process) |
| `nova-agent-interface` | Implemented (in-process API) |

### 6.2 What Does NOT Exist

| Missing Item | Impact |
|--------------|--------|
| `nova run` | No way to load and run a model |
| `nova chat` | No interactive chat |
| `nova serve` | No REST/HTTP server |
| `nova models download` | No model download |
| `nova models convert` | No format conversion |
| Web UI | None |
| API server | None |

### 6.3 What a User Can Actually Do

```
$ nova info              ← Works: shows platform/engine summary
$ nova models list       ← Works: lists .nvm files with CRC verification
$ nova models inspect x  ← Works: inspects a single .nvm container
$ nova help              ← Works: shows usage
$ nova run model.nvm     ← DOES NOT EXIST
$ nova chat              ← DOES NOT EXIST
```

---

## 7. EXHIBITION_GAPS: What Prevents Exhibition

### 7.1 Critical Blockers (Must Be Fixed Before Exhibition)

| # | Gap | Impact | Severity |
|---|-----|--------|----------|
| G-1 | No `nova run` command | Cannot run any model from CLI | Critical |
| G-2 | No `nova chat` command | No interactive chat session | Critical |
| G-3 | NOVA-DART not integrated with RealModel | Cannot run F16/F32 hybrid inference through DART pipeline | Critical |
| G-4 | No `.dart` file writer | Cannot create residual files from trained models | Critical |
| G-5 | No tokenizer integration | Cannot tokenize input text for inference | Critical |
| G-6 | No real model weights | Only synthetic random-weight fixtures exist | Critical |
| G-7 | Architecture ID 3 is provisional | Cannot load real Qwen2.5 model (NOVA-1) | Critical |

### 7.2 Important Gaps (Should Be Fixed Before Exhibition)

| # | Gap | Impact | Severity |
|---|-----|--------|----------|
| G-8 | No streaming token output | Cannot show incremental generation | High |
| G-9 | No model management commands | Cannot list/inspect/manage models beyond basic list/inspect | High |
| G-8 | No session management UI | No way to manage sessions interactively | Medium |
| G-9 | No visualization of prefetch/cache behavior | Cannot demonstrate DART's adaptive behavior | Medium |

### 7.3 Nice-to-Have (Nice for Demo but Not Critical)

| # | Gap | Impact | Severity |
|---|-----|--------|----------|
| G-10 | Real-time performance metrics | Cannot show tokens/sec, KV cache hit rate | Medium |
| G-11 | Model comparison view | Cannot compare F32 vs INT8 vs DART side-by-side | Low |
| G-12 | Export capabilities | Cannot export results or model variants | Low |

---

## 8. RESEARCH_GAPS: Technologies Not Yet Proven

| # | Technology | Status | Why Not Proven |
|---|-----------|--------|----------------|
| R-1 | F16/F32 hybrid inference accuracy | Not tested against real model | Only tested on synthetic random weights |
| R-2 | INT8 base + F16 residual quality | Not measured on real data | Only tested on synthetic fixtures |
| R-3 | Adaptive tile selection effectiveness | Not measured on real workloads | Only tested on synthetic fixtures |
| R-4 | Predictive prefetch hit rate | Not measured on real access patterns | Only tested with synthetic patterns |
| R-5 | Memory savings vs F32 baseline | Not measured on real models | Only calculated on synthetic fixtures |
| R-6 | KV cache + DART residual interaction | Not tested | Never tested together |
| R-7 | Multi-layer error accumulation | Not measured | Only tested on single layers |
| R-8 | Production model (Qwen2.5 / NOVA-1) | Architecture ID 3 is provisional | Cannot load or run |

---

## 9. 30_DAY_EXECUTION_PLAN

### Week 1: Foundation & Integration

| Day | Task | Owner | Dependencies | Deliverable |
|-----|------|-------|--------------|-------------|
| 1 | Add `nova run` command to `nova-cli` | Engineer | `nova-engine`, `nova-models` | CLI can load and run a `.nvm` model |
| 2 | Wire `RealModel` to CLI | Engineer | `nova-engine`, `nova-cli` | `nova run model.nvm` works |
| 3 | Add tokenizer integration to engine | Engineer | `nova-models`, `nova-engine` | Text input → token IDs → model input |
| 4 | Add streaming token output | Engineer | `nova-engine`, `nova-cli` | Incremental token display |
| 5 | Fix Architecture ID 3 (Qwen2.5) | Project lead | `nova-models`, `nova-engine` | Real model can be loaded |
| 6 | Obtain real model weights | Project lead | None | `NOVA-1/model.nvm` loadable |
| 7 | Weekend: Integration testing | Team | All above | End-to-end run works |

### Week 2: NOVA-DART Integration

| Day | Task | Owner | Dependencies | Deliverable |
|-----|------|-------|--------------|-------------|
| 8 | Write `.dart` file writer | Engineer | `nova-dart/src/file_store.rs` | Can create `.dart` files from trained weights |
| 9 | Wire `RealModel` to `ProgressiveWeights` | Engineer | `nova-engine`, `nova-dart` | Engine can use DART weights |
| 10 | Wire `ExecutionController` to `RealModel` | Engineer | `nova-dart-pipeline`, `nova-engine` | Pipeline can run engine layers |
| 11 | Integrate `ResidualFileStore` with `.nvm` loader | Engineer | `nova-models`, `nova-dart` | Can load F16 residuals from `.nvm` |
| 12 | Add streaming output to pipeline | Engineer | `nova-dart-pipeline`, `nova-cli` | Incremental token output |
| 13 | Weekend: End-to-end demo | Team | All above | `nova run model.nvm` works with DART |

### Week 3: Polish & Measurement

| Day | Task | Owner | Dependencies | Deliverable |
|-----|------|-------|--------------|-------------|
| 15 | Add KV cache + DART integration | Engineer | `nova-engine`, `nova-dart` | KV cache works with residual tiles |
| 16 | Add performance metrics | Engineer | `nova-bench` | Tokens/sec, KV cache hit rate |
| 17 | Add error visualization | Engineer | `nova-cli` | Show error bounds per layer |
| 18 | Stress test with larger models | Team | Real model weights | Stability under load |
| 19 | Fix bugs from testing | Team | All above | Stable demo |
| 20 | Weekend: Demo rehearsal | Team | All above | Rehearsed exhibition demo |
| 21 | Final polish | Team | All defects fixed | Ready for exhibition |

### Week 4: Contingency & Final Prep

| Day | Task | Owner | Dependencies | Deliverable |
|-----|------|-------|--------------|-------------|
| 22 | Fix remaining bugs | Team | Week 3 findings | Stable build |
| 23 | Final documentation | Team | All docs | User-facing docs complete |
| 24 | Final evidence collection | Team | All evidence | `$NOVA_EVIDENCE_DIR/` complete |
| 25 | Final review | Project lead | All artifacts | Ready for exhibition |
| 26-27 | Buffer for delays | Team | As needed | Buffer |
| 28 | Exhibition ready | Team | All above | Ready to demo |

---

## 10. RISK_REGISTER

| # | Risk | Likelihood | Impact | Mitigation |
|---|------|-----------|--------|------------|
| R-1 | Real model weights (NOVA-1) not available | High | Critical | Secure project-lead authorization early; prepare synthetic fallback |
| R-2 | Architecture ID 3 not ratified | High | Critical | Have fallback plan using Architecture ID 2 (synthetic fixture) |
| R-3 | Real model too large for host RAM | Medium | High | Test with partial loading; demonstrate with smaller model |
| R-4 | Integration bugs between crates | Medium | Medium | Daily integration testing; maintain separate test harness |
| R-5 | Performance too slow for demo | Medium | Medium | Optimize hot paths; pre-record demo if needed |
| R-6 | Hardware failure (demo machine) | Low | High | Have backup machine; pre-record demo |
| R-7 | Time overrun on integration | Medium | Medium | Cut scope: prioritize `nova run` over `nova chat` |
| R-8 | Memory budget exceeded on demo | Low | Medium | Configure conservative budgets; demonstrate refusal gracefully |

---

## 11. NEXT_ACTION

**Immediate next action:** Review this audit with the project lead and decide:

1. **If the goal is a working demonstration:** Prioritize `nova run` (CLI model loading + inference) + integrate NOVA-DART with `RealModel`. Target: end-to-end `nova run model.nvm` by end of Week 2.

2. **If the goal is a research demonstration only:** Keep NOVA-DART as a standalone crate; focus on `nova-cli` improvements for `nova run` with the existing `RealModel` path (F16 weights via B-7 dispatch).

3. **If the goal is purely research documentation:** Skip integration; produce final reports and evidence; declare C-1/C-2/C-3 as research prototypes only.

**Recommended:** Option 1 — start with `nova run` integration immediately, as it provides the most visible demonstration value with the least new code (reuses existing `RealModel`, `StreamingTensorReader`, and `nova-cli` infrastructure).

---

## 12. Summary Table: What Is Actually True

| Claim | Status | Evidence |
|-------|--------|----------|
| Workspace builds clean | ✅ Verified | `cargo test --workspace` passes |
| All tests pass | ✅ Verified | 0 failures across all crates |
| NOVA-DART is integrated with engine | ❌ False | Separate crate, no code path |
| `nova run` works | ❌ False | `nova-cli` only has info/models list/inspect |
| Real model can be loaded | ❌ False | Architecture ID 3 is provisional; no real weights |
| Memory budget is enforced | ❌ False | `ResidencyLedger` exists but is not wired to engine |
| Prefetch works end-to-end | ❌ False | `PrefetchPlanner` exists but is not wired to engine |
| KV cache works with DART | ❌ False | Never tested together |
| `nova chat` works | ❌ False | Does not exist |