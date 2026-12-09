# NOVA-AI — Master Roadmap (Expansion)
**Document ID:** NOVA-EXP-RM-001  
**Version:** 0.1  
**Date:** 2026-11-21  
**Status:** Designed — not accepted  
**Depends on:** `docs/EXPANSION/MASTER_ARCHITECTURE.md`, `ROADMAP.md` (Phases 0–10), `STATE.md`  

---

## 1. Purpose

Phased execution plan for the NOVA-AI Grand Engineering Expansion. Each phase has:

* **Entry gate** — what must be true before the phase opens.
* **Tasks** — concrete, code-first deliverables (no phase is documentation-only unless stated).
* **Exit gate** — what must be verified before the phase closes.
* **Next** — the phase that opens after exit.

**Rule carried from ROADMAP.md §1:** No phase opens before the previous phase's exit gate is passed. Expansion phases are versioned `NOVA-EXP-A…G` and are additive to Phases 0–10; they do not reopen or invalidate any ratified phase.

---

## 2. Phase A — Project Expansion Audit (this document)

**Purpose:** Analyse the actual repository, inventory components, identify gaps, and fix the known defects before expansion begins.

**Entry gate:** None (this phase is the audit itself).

**Tasks:**

| # | Task | Evidence |
|---|---|---|
| A-1 | Verify repository state: branch, HEAD, stashes, working tree | `git log`, `git status`, `git stash list` |
| A-2 | Inventory all 22 crates + specs + ADRs + evidence under `<LOCAL_NOVA_DATA>/` | `ls crates/`, `ls decisions/`, `ls <LOCAL_NOVA_DATA>/` |
| A-3 | Fix all compiler warnings across the workspace | `cargo test --workspace --no-run` → 0 warnings |
| A-4 | Integrate F-6/F-7/F-11 prototype into the build; test against full workspace | `cargo test -p nova-tensor -p nova-engine` green |
| A-5 | Write `docs/EXPANSION/MASTER_ARCHITECTURE.md` | This document family |
| A-6 | Write `docs/EXPANSION/MASTER_ROADMAP.md` | This document |
| A-7 | Reconcile `STATE.md` with verified facts only (no claims without evidence) | `STATE.md` updated |

**Exit gate:**
* `cargo test --workspace` → 0 failed, 0 warnings
* F-6/F-7/F-11 prototype builds and its tests pass
* `docs/EXPANSION/MASTER_ARCHITECTURE.md` and `MASTER_ROADMAP.md` exist and are internally consistent
* `STATE.md` reflects verified reality

**Next:** Phase B — Runtime Foundation.

---

## 3. Phase B — Runtime Foundation

**Purpose:** Build the adaptive memory engine, extend the tensor engine, and wire the CPU dispatch — the substrate everything else runs on.

**Entry gate:** Phase A exit gate passed.

**Tasks:**

| # | Task | Crate | Target state |
|---|---|---|---|
| B-1 | `nova-mem` crate: `ResidencyPolicy` (hot/warm/cold), `ResidencyLedger` charged to `nova-budget` | `nova-mem` (new) | Implemented + built + tested |
| B-2 | Streaming tensor loader: bounded per-tile, no full-image residency | `nova-models` + `nova-engine` + `nova-mem` | Implemented + built + tested + verified |
| B-3 | Adaptive weight tile cache: LRU, pin/unpin, eviction, budget + `nova.events/1` | `nova-mem` | Implemented + built + tested + verified |
| B-4 | Predictive weight prefetch: LRU queue, budget integration, `nova.events/1` | `nova-runtime` + `nova-mem` | Implemented + built + tested + verified |
| B-5 | Tensor engine: BF16 kernels (`bf16_to_f32_into` + scalar GEMV/GEMM) | `nova-tensor` | Implemented + built + tested + verified |
| B-6 | Tensor engine: INT8 `int8_sym` dequantise-on-demand kernel + quality measurement vs f32 reference | `nova-tensor` | Implemented + built + tested + verified |
| B-7 | F-6/F-7/F-11 integration: wire `dispatch_f16_gemm_f32`/`dispatch_f16_gemv_f32` into all `RealModel` GEMM call sites | `nova-engine` | Implemented + built + tested + verified |
| B-8 | Benchmark infrastructure: extend `nova-bench` with memory-residency and KV-cache scenarios | `nova-bench` | Implemented + harness green |
| B-9 | Update `STATE.md` with verified Phase B facts | `STATE.md` | Updated |

**Exit gate:**
* `cargo test --workspace` → 0 failed, 0 warnings
* BF16 + INT8 kernels bitwise/stable against f32 reference within published tolerance
* Streaming loader + weight cache tested with synthetic fixtures (no real-model run required)
* Benchmark harness produces a `nova.bench-result/1` artefact with a run id

**Next:** Phase C — NOVA-DART Prototype.

---

## 4. Phase C — NOVA-DART Prototype (Original Research)

**Purpose:** Build one reproducible prototype of Dynamic Accuracy-guided Residual Tiling on GEMV/GEMM. Research honesty: no novelty claim until compared against baselines.

**Entry gate:** Phase B exit gate passed.

**Tasks:**

| # | Task | Crate | Target state |
|---|---|---|---|
| C-1 | Base weight representation: INT8 base + F16 residual + progressive weight model | `nova-dart` (new) | Implemented + built + tested + verified |
| C-2 | File-backed residual tile store: INT8 base + F16 residual tiles on disk, read on demand via StreamingTensorReader, cached via WeightTileCache, prefetch via PrefetchPlanner | `nova-dart` (new) | Implemented + built + tested + verified |
| C-3 | End-to-End Dense Execution Pipeline: multi-layer execution controller, adaptive tile selection, error estimation, memory budget management, prefetch tracking, file-backed residual loading | `nova-dart-pipeline` (new) | Implemented + built + tested + verified |
| C-4 | Error estimator: per-tile error vs f32 reference (bitwise `to_bits()` diff) | `nova-dart` | Implemented + tested |
| C-5 | Adaptive tile selector: choose resident tiles under shared memory/IO/error budget | `nova-dart` | Implemented + tested |
| C-6 | GEMV/GEMM integration: base + residual tile path through `dispatch_f16_gemm_f32` | `nova-dart` + `nova-engine` | Implemented + tested |
| C-7 | Numerical validation: repeated-run determinism + tolerance gate (`NOVA8022`/`NOVA8024`) | `nova-dart` tests | Tested |
| C-8 | Prototype report: method, host, model hash, error budget, results — labeled NEW BASELINE, not historical | `<LOCAL_NOVA_DATA>/` | Written |

**Exit gate:**
* Prototype compiles and runs on synthetic fixtures
* Error accountant produces bounded, reproducible error figures
* Report explicitly states this is a research prototype, not an accepted capability

**Next:** Phase D — Advanced Model Runtime.

---

## 5. Phase D — Advanced Model Runtime

**Purpose:** Dense Transformer inference at scale: partial loading, quantised weights, KV cache, token generation.

**Entry gate:** Phase C exit gate passed.

**Tasks:**

| # | Task | Crate | Target state |
|---|---|---|---|
| D-1 | Partial model loading: load first N layers resident, page remainder from `.nvm` | `nova-engine` + `nova-mem` | Implemented + tested |
| D-2 | Quantised weight loading: INT8/INT4 resident weights with dequantise-on-demand | `nova-engine` + `nova-tensor` | Implemented + tolerance measured |
| D-3 | Attention + KV cache: paged KV, prefix sharing, COW, LRU (extend Phase 6) | `nova-engine` | Implemented + tested |
| D-4 | Streaming token generation: `nova-cli` `nova run` emits tokens incrementally | `nova-cli` + `nova-engine` | Implemented + tested |
| D-5 | Model validation extension: quantised-container refusal paths (`NOVA8001…8010` preserved) | `nova-models` | Implemented + tested |
| D-6 | Deterministic execution verification for quantised + partial paths | `nova-engine` tests | Tested bitwise |

**Exit gate:**
* `nova run` loads a synthetic dense model and streams tokens
* Quantised path within published tolerance of f32 reference
* Partial loading tested within host RAM limits (no real-model run required)

**Next:** Phase E — Local AI Platform.

---

## 6. Phase E — Local AI Platform

**Purpose:** Usable user-facing platform: CLI, chat, model manager, local API.

**Entry gate:** Phase D exit gate passed.

**Tasks:**

| # | Task | Crate | Target state |
|---|---|---|---|
| E-1 | `nova run` — load + generate (complete CLI command) | `nova-cli` | Implemented + tested |
| E-2 | `nova chat` — interactive streaming chat session | `nova-cli` | Implemented + tested |
| E-3 | Model management: `models list/inspect/validate` | `nova-cli` | Implemented + tested |
| E-4 | Streaming responses via stdout / local stdio API | `nova-cli` + `nova-ipc` | Implemented + tested |
| E-5 | Session management reused from `nova-session` (grants, lifecycle, teardown) | `nova-session` | Reused (no new code) |
| E-6 | Local service interface: stdio JSON-RPC parity with in-process path | `nova-ipc` | Existing (Phase 1 W8); parity re-verified |

**Exit gate:**
* `nova run` and `nova chat` work end-to-end on synthetic fixtures
* `nova-ipc` in-process/stdio byte-parity proven

**Next:** Phase F — Hardware Expansion.

---

## 7. Phase F — Hardware Expansion

**Purpose:** Old and new CPUs; scalar-only fallback mandatory; every tier has a fallback chain.

**Entry gate:** Phase E exit gate passed.

**Tasks:**

| # | Task | Crate | Target state |
|---|---|---|---|
| F-1 | HP-LEGACY (SSE2-only) conformance: full suite green under `--features legacy-mode` | `nova-tensor` | Tested |
| F-2 | HP-SKY (lab, AVX2) conformance: default build green | `nova-tensor` | Tested |
| F-3 | HP-MODERN (AVX-512F simulation slot) conformance: served by AVX2 kernels, no AVX-512 instruction | `nova-tensor` | Tested |
| F-4 | Scalar-only fallback: every quantised/SIMD path has scalar equivalent, bitwise within tolerance | `nova-tensor` | Tested |
| F-5 | Multi-threaded CPU execution: `ThreadPool` determinism across thread counts | `nova-tensor` `threading.rs` | Tested |

**Exit gate:**
* All four profiles' suites green
* Scalar fallback produces identical results to SIMD within published tolerance
* No AVX-512 instruction executes on any build

**Next:** Phase G — Large Model Evaluation.

---

## 8. Phase G — Large Model Evaluation

**Purpose:** Prove dense models larger than available RAM can run, with measured performance. No claim without measurement.

**Entry gate:** Phase F exit gate passed. Requires project-lead authorisation to run a real model (memory/time risk on constrained host).

**Tasks:**

| # | Metric | Method | Target state |
|---|---|---|---|
| G-1 | RAM / Peak RSS | `VmHWM` before/after load + during generation | Measured, recorded |
| G-2 | SSD I/O | Weight tile page-in bytes counted | Measured, recorded |
| G-3 | Tokens per second | Generation loop timed | Measured, recorded |
| G-4 | Time to first token | Prefill time measured | Measured, recorded |
| G-5 | Perplexity / logits diff | vs f32 reference within tolerance | Measured, recorded |
| G-6 | Model quality | Perplexity on fixed dataset | Measured, recorded |
| G-7 | Loading time | Two-pass load median (≥3 runs) | Measured, recorded |

**Exit gate:**
* At least one dense model larger than available RAM runs end-to-end (if authorised)
* All metrics recorded with host, model hash, command, duration, warm/cold state
* Report stored under `<LOCAL_NOVA_DATA>/`; labeled NEW BASELINE

**Next:** No further expansion phase; roadmap complete unless project lead orders otherwise.

---

## 9. Per-Phase Record Template

Every phase must produce, before exit:

| Field | Where |
|---|---|
| What was accomplished | `STATE.md` + phase report |
| What remains | `STATE.md` open issues |
| Next step | `STATE.md` next-step line |
| Open errors | `STATE.md` open-issues table |
| Modified files | `git status --short` (recorded, not committed) |
| Tests | `cargo test -p <crate>` output captured |
| Performance results | Numbers + method + host + model hash |
| Preserved evidence | `$NOVA_EVIDENCE_DIR/` (11/11 SHA256 rule) |

---

## 10. Absolute Constraints (carried from Phase 0–6 + expansion rules)

1. No `commit` or `push` without independent project-lead authorisation.
2. No `git reset` / `clean` / `force push`; stashes preserved.
3. No modification of ADR-0032 without a new ADR.
4. No change to Architecture ID without a documented architectural decision.
5. No modification of `NOVA-1/` model files; `model.nvm` sha256 `5ec226f0…dae` pinned.
6. No `unsafe` outside `avx2_f16.rs` / `sse2_f16.rs` / `avx2.rs` / `sse2.rs`.
7. No external dependency without documented reason, licence review, security review, offline-build feasibility.
8. No numerical claim without measurement against a stated reference.
9. No quantisation claim without quality measurement (tolerance / perplexity).
10. All evidence under `<LOCAL_NOVA_DATA>/`; never `/tmp` as permanent storage.
11. No phase opens before the previous phase's exit gate is passed.

---

## 11. Immediate Next Action

Start **Phase B — Runtime Foundation**, Unit B-1: create `crates/nova-mem/` with `ResidencyPolicy` and `ResidencyLedger`, wired to the existing `nova-budget` accountant. Add it to the workspace, build, and test before any subsequent unit.
