# NOVA-AI — Master Architecture (Expansion)
**Document ID:** NOVA-EXP-ARC-001  
**Version:** 0.1  
**Date:** 2026-11-21  
**Status:** Designed — not yet implemented or accepted  
**Repository:** `<LOCAL_WORKSPACE>`  
**Branch:** `feat/phase1-agent-interface` @ `d42c8e2` (+ uncommitted F-6/F-7/F-11 prototype code)  

---

## 1. Purpose

This document is the master architectural specification for the **NOVA-AI Grand Engineering Expansion**. It transforms NOVA-AI from a Phase 0–6 AI-Native Computing System foundation (agent interface, IR, runtime, tensor engine, F16-resident model loading) into a production-oriented local AI inference platform capable of running dense LLMs larger than physical RAM on CPU-only, RAM-constrained hosts.

It is written **against the actual repository state**, not against a hypothetical codebase. Every component listed below either:

1. **Exists** in the tree today (Phase 0–6 code, ADR-0032 F16/F32 mixed storage, F-3/F-4/F-5 kernels, F-6/F-7/F-11 prototype), or
2. **Is designed here** as a new expansion component with a clear boundary, contract, and implementation path.

Nothing in this document deletes, replaces, or invalidates ratified work (ADR-0032, `.nvm` format, Phase 0–6 crates). New components are additive and behind explicit gates.

---

## 2. Current State (Baseline, verified by source)

| Layer | Crate / Document | Status | Evidence |
|---|---|---|---|
| Agent interface | `nova-agent-interface`, `nova-ipc`, `nova-stub-executor` | Accepted (Phase 1, 2026-11-13) | `PHASE1_REPORT.md`, `STATE.md` §1.2.1 |
| Request contract | `nova-request`, `nova-validate`, `STRUCTURED_REQUEST_SCHEMA.md` | Accepted (Phase 1) | `PHASE1_REPORT.md` |
| IR core | `nova-ir`, `nova-vm` | Accepted (Phase 2) | `PHASE2_REPORT.md` |
| Builder / benchmark | `nova-ir` builders, `nova-bench` | Accepted (Phase 3, one exit criterion open) | `PHASE3_REPORT.md`, `O-phase3-04` |
| Runtime / memory | `nova-runtime`, `nova-budget`, `MEMORY_ENGINE_SPEC.md` | Accepted (Phase 4) | `PHASE4_REPORT.md` |
| Tensor engine | `nova-tensor` (act/norm/rope/attn/bmm/quant/fusion/autotune) | Accepted with conditions (Phase 5) | `PHASE5_REPORT.md` |
| Model format / inference | `nova-models` (`.nvm`/`.nvt`/tokenizer), `nova-engine` (`RealModel`) | Accepted with conditions (Phase 6) | `PHASE6_REPORT.md` |
| Training | `nova-training` | Delivered for review (Phase 7, not accepted) | `PHASE7_REPORT.md` |
| F16 resident storage | ADR-0032 (Approved 2026-11-19) | Design approved; F-4/F-5 implemented | ADR-0032 §3 |
| F16 scalar kernels | F-3 (`nova-tensor/src/f16_scalar.rs`) | Implemented, committed | `b661b3a` |
| F16/F32 dispatch | F-6/F-7 prototype (`avx2_f16.rs`, `sse2_f16.rs`, `dispatch.rs`) | Implemented, uncommitted, not tested against full workspace | Current working tree |
| Rollback flag | F-11 (`weight-storage-f32` cargo feature) | Implemented, uncommitted | Current working tree |

**Hardware reference (lab):** Nobara Linux 44 KDE, Intel Core i5-7200U (2C/4T, AVX2 + FMA, no AVX-512), 16 GB DDR4-2400, NVMe SSD, rustc/cargo 1.99.1.

---

## 3. Guiding Principles (carried from Phase 0–6, unchanged)

| Principle | Meaning for expansion |
|---|---|
| **AI-native by construction** | Every new component exposes discovery + typed requests first; no hidden magic. |
| **Deterministic core** | Same inputs → same defined outputs; no silent kernel substitution. |
| **IR as central contract** | New engine features expose IR ops (`matmul.*`, `quant.*`, `mem.*`) before runtime wiring. |
| **Explicit resources** | Every byte budgeted; no GC; no `mmap` unless ADR-ratified; safe failure, not OOM prevention. |
| **Capability security** | Effects (`pure`/`mem`/`io`/`fs`/`net`/`unsafe`) enforced against session grants. |
| **Owned core** | No LLVM / PyTorch / TensorFlow / llama.cpp in any core execution path (G4). External tools are references/oracles only. |
| **Evidence over claims** | No capability or performance claim without a reproducible run id. |
| **No silent architecture change** | ADR-0032 and the `.nvm` format stay byte-stable; new IDs require a new ADR. |

---

## 4. Target Architecture — Seven Domains (A–G)

### A. Advanced Memory Engine (`nova-mem` — new crate, additive to `nova-runtime`/`nova-budget`)

**Goal:** Run dense models larger than physical RAM on CPU hosts.

| Sub-component | Contract | State | Implementation note |
|---|---|---|---|
| Intelligent memory residency | `ResidencyPolicy` — hot/warm/cold tiers for weights; residency decided by access frequency + budget | New | Additive to `nova-engine` `WeightStorage`; no change to existing F16/F32 variants |
| Partial / incremental model loading | Load only tensors needed for the first `k` layers; remainder paged from `.nvm` on demand | New | Builds on Phase 4 two-pass load (Pass A validate, Pass B stream); no `mmap` unless ADR-0032 §3.4 revisited |
| Streaming tensor loading | Tensor payloads faulted in per-tile from file handle; transient payload buffer bounded | New | `nova-models` reader gains `stream_payload(tensor)` returning bounded `Vec<u8>` |
| Adaptive weight caching | LRU/LFU over weight tiles; eviction emits `nova.events/1`; budget-charged | New | `nova-runtime` resource registry + `nova-events` |
| Memory budget management | `nova-budget` hierarchy extended with residency ceiling + eviction credit | Extension | `nova-budget` gains `ResidencyLedger` (process → session → model → layer → op) |
| Predictive prefetch | Prefetch next layer's weights during current layer's compute; honoured only if budget allows | New | `nova-runtime` graph runner safepoint + prefetch op |
| Memory fragmentation control | Pool reuse ratios reported; arena reset at region boundary; no compaction | Existing (Phase 4) | `nova-runtime` arenas/pools already exist |
| Transient allocation management | Scratch buffers bounded per region; peak reported via `ExecutionReport.alloc_bytes` | Existing (Phase 4/5) | `nova-vm` `ExecutionReport` |
| SSD/RAM coordination | Weight tiles staged from NVMe; page-in cost budgeted against compute time | New | `nova-core` procfs/cgroup metrics (exists) + I/O cost model |

**Boundary:** Memory engine never allocates outside `nova-budget`; every allocation is charged before grant. No GC, no `unsafe` outside ADR-0032-approved kernel modules.

### B. Advanced Tensor Engine (`nova-tensor` — existing crate, extended)

**Goal:** Numerical correctness first, then mixed precision and quantisation.

| Sub-component | Contract | State | Implementation note |
|---|---|---|---|
| F16/F32/BF16 support | `DataType` lattice already has `f16`, `bf16`; BF16 kernels new | Partial | F16 done (ADR-0032); BF16 = new kernels, same `f16_to_f32_into` pattern |
| INT8/INT4 quantisation | `quant.*` ops exist (`quant_kernels.rs`, `quant_calib.rs`); calibration scales | Partial | `int8_sym` absmax exists; `int4_sym_g128`, `int4_affine_g64` specified in spec §2.3, kernels partial |
| Progressive precision | Dequantise-on-demand; per-layer precision policy (`f32` → `f16` → `int8` → `int4`) | New | `quant.*` IR ops + engine dispatch; quality gate via perplexity/tolerance |
| Optimised GEMV/GEMM | AVX2+F16C, AVX2 scalar-decode, SSE2, Scalar — F-6/F-7 prototype done | Prototype | Needs full workspace test integration + `nova-engine` wiring |
| Tiled tensor operations | `blocking.rs` 64×64 tiles, K-block 256, deterministic/fast fold | Existing | Unified to single-chain accumulation (F-6/F-7 work) |
| Numerical error management | `NOVA8022` tolerance exceeded; `NOVA8024` differential mismatch; per-op tolerance table §7 | Existing | Tolerances ratified 2026-11-14 |
| Efficient tensor layouts | `row_major`, `blocked_gemm`, `panel_gemv`, `quant_packed` | Existing | `nova-tensor/src/layout.rs` |
| Kernel fusion | `FusedChain` for elementwise chains | Existing (Phase 5 P5-W5) | `nova-tensor/src/fusion.rs` |

**Boundary:** All quantisation kernels ship with a `scalar` fallback; every quantised path measured against `f32` reference within published tolerance; no claim without measurement.

### C. Adaptive CPU Runtime (`nova-tensor` dispatch + `nova-runtime`)

**Goal:** Best-available tier selected at runtime; scalar always works.

| Tier | Detection | Kernel | State |
|---|---|---|---|
| AVX2 + F16C | `is_x86_feature_detected!("avx2") && ...!("f16c")` | `avx2_f16.rs` (`_mm256_cvtph_ps`) | Prototype (F-6) |
| AVX2 (no F16C) | `is_x86_feature_detected!("avx2")` | `avx2_f16.rs` (scalar decode + AVX2 lanes) | Prototype (F-6 level ii) |
| SSE2 | `is_x86_feature_detected!("sse2")` | `sse2_f16.rs` | Prototype (F-7) |
| Scalar | always | `f16_scalar.rs` | Existing (F-3) |
| Multi-threaded | `ThreadPool` + `parallel_for` | `threading.rs`, `blocking.rs` | Existing (Phase 5 P5-W4) |
| Hardware detection | `simd.rs` + `nova-core` procfs/cgroup | Existing | `nova-core/src/procfs.rs`, `cgroup.rs` |
| Adaptive dispatch | `Policy::Auto` → `select_tier` / `select_f16_tier` | Existing + prototype | `dispatch.rs` |
| CPU bandwidth awareness | Memory-byte counters per tier; autotuner caches per-profile | Partial | `autotune.rs` exists |

**Boundary:** `Force*` tier refused with `NOVA6004` when host cannot provide it. `unsafe` confined to `avx2_f16.rs` / `sse2_f16.rs` / `avx2.rs` / `sse2.rs` (ADR-0032 §3.4).

### D. Model Runtime (`nova-engine` — existing, extended)

**Goal:** Dense Transformer inference on CPU; models larger than RAM.

| Sub-component | Contract | State | Implementation note |
|---|---|---|---|
| Dense Transformer inference | `RealModel::forward` / `real_generate` (prefill/decode, paged KV) | Existing (Phase 6) | id 2 + id 3 (ratified for NOVA-1) |
| KV Cache management | Paged KV, 4 tokens/page, FP32, COW, LRU, prefix sharing | Existing | `scratch.rs`, `real_generate.rs` |
| Attention implementations | Causal per-row window, grouped-attention (GQA) | Existing | `attn_kernels.rs`, engine explicit causal |
| Model architecture support | id 1 synthetic, id 2 §4-small, id 3 Qwen2.5 (ratified for NOVA-1) | Existing | ADR-0031 Approved (2026-12-06) |
| Model validation | `.nvm` CRCs, fingerprint, dtype/shape/layout gates | Existing | `nova-models` `nvm.rs` |
| Model loading / conversion | Two-pass load; F16/F32 resident switch (F-4/F-5/F-11) | Existing + prototype | F-11 rollback feature uncommitted |
| Deterministic execution | Bitwise identical repeated runs; reduction-order fixed | Existing | Tolerances + bitwise tests |
| Streaming token generation | `real_generate` yields tokens; `SamplingConfig` | Existing | Phase 6 P6-W5 |

**Boundary:** `.nvm` bytes never touched; `model.nvm` sha256 `5ec226f0…dae` pinned. No change to ADR-0032 without new ADR.

### E. NOVA-DART — Original Research Direction (`nova-dart` — new crate)

**Goal:** Dynamic Accuracy-guided Residual Tiling — choose resident weights and precision levels under a shared memory/IO/error budget.

| Component | Contract | State | Implementation note |
|---|---|---|---|
| Progressive weight representation | Base weights (F16/F32) + residual tiles (INT8/INT4 corrections) | New | `nova-dart` crate; additive to `nova-tensor` quantisation |
| Residual tile storage | Tile format: base tensor + per-tile residual delta + scale | New | `.nvt`-style container or in-memory tile table |
| Activation-weighted refinement | Residual tiles selected by activation magnitude (which outputs matter most) | New | Calibration-driven; no claim without measurement |
| Adaptive residency controller | Residency decisions from budget + access pattern + error budget | New | `nova-budget` + `nova-dart` controller |
| I/O–Compute scheduler | Overlap weight tile page-in with compute of resident tiles | New | `nova-runtime` graph runner + prefetch |
| Quality budget controller | Max cumulative error budget; refinement stops when budget exhausted | New | `NOVA8022`/`NOVA8024` error surface |
| Numerical error accountant | Per-tile error vs f32 reference; accumulated error tracked | New | Bitwise comparison tests |

**Research honesty:** NOVA-DART is a research direction. No claim of novelty until compared against baselines; no acceptance without numerical validation. Prototype on GEMV/GEMM first.

### F. User-Facing Platform (`nova-cli` — existing crate, extended)

**Goal:** Usable local AI platform.

| Sub-component | Contract | State | Implementation note |
|---|---|---|---|
| `nova run` | Load model, generate text from prompt | Partial | `nova-cli/src/main.rs` exists; minimal |
| `nova chat` | Interactive streaming chat session | New | Builds on `real_generate` + session model |
| Model management | List/inspect/validate `.nvm` containers | Partial | `nova-cli` `models list/inspect` exists |
| Model inspection | `nova.ir/1` plan, weights fingerprint, residency stats | Existing | `inspect_ir` via agent interface |
| Model validation | `.nvm` CRC/fingerprint refusal paths | Existing | `NOVA8001…8010` |
| Streaming responses | Token-by-token emission via stdout / local API | New | `real_generate` trace + CLI loop |
| Session management | `nova-session` lifecycle + grants | Existing (Phase 1) | Reused |
| Local API | stdio JSON-RPC (`nova-ipc`) | Existing (Phase 1 W8) | Optional, non-normative |
| Performance monitoring | `nova.events/1`, budget report, RSS via `nova-core` procfs | Existing | `nova-events` + `nova-core` |

**Boundary:** CLI is a thin host over the in-process interface; no daemon, no socket, no network unless ADR-0015 ratified.

### G. Hardware Expansion (`nova-tensor` + `nova-core`)

**Goal:** Old and new CPUs; scalar-only fallback mandatory.

| Profile | Ceiling | Fallback chain | State |
|---|---|---|---|
| HP-LEGACY | SSE2 | SSE2 → Scalar | `legacy-mode` feature |
| HP-SKY (lab) | AVX2 | AVX2 → SSE2 → Scalar | Default build |
| HP-MODERN | AVX-512F (simulation slot) | AVX2 kernels serve it | `modern-mode` feature |
| HP-ARM | NEON (future) | Scalar | Deferred (ADR-0027) |
| HP-TINY | Scalar | Scalar | Existing |

**Boundary:** No AVX-512 instruction executes; `Avx512f` is a simulation slot served by AVX2 kernels.

---

## 5. Expansion vs. Existing Phases (non-destructive mapping)

| Expansion domain | Relates to existing phase | Gate |
|---|---|---|
| A — Memory Engine | Phase 4 (runtime/memory) accepted | Phase 4 gate passed; additive extensions |
| B — Tensor Engine | Phase 5 (tensor) accepted with conditions | Phase 5 gate passed; BF16/INT4 are new |
| C — CPU Runtime | Phase 5 + ADR-0027 tiers | Tier dispatch prototype done; needs integration |
| D — Model Runtime | Phase 6 (model format/inference) | Phase 6 accepted with conditions |
| E — NOVA-DART | New research direction | Independent; prototype gate |
| F — User Platform | Phase 1 (agent interface) + nova-cli | Phase 1 accepted |
| G — Hardware Expansion | Phase 10 (platform expansion, closed) | Phase 8 gate must open first (roadmap rule) |

**No existing phase is reopened or invalidated.** Expansion components are versioned separately (`NOVA-EXP-*`) and gated independently.

---

## 6. Safety & Compliance Boundaries (absolute)

1. No `commit` or `push` without independent project-lead authorisation.
2. No `git reset` / `clean` / `force push`; stashes preserved.
3. No modification of ADR-0032 (ratified) without a new ADR.
4. No change to Architecture ID without a documented architectural decision.
5. No modification of `NOVA-1/` model files; `model.nvm` sha256 pinned.
6. No `unsafe` outside `avx2_f16.rs` / `sse2_f16.rs` / `avx2.rs` / `sse2.rs`.
7. No external dependency without documented reason, licence review, security review, and offline-build feasibility.
8. No numerical claim without measurement against a stated reference.
9. No quantisation claim without quality measurement (tolerance/perplexity).
10. All evidence preserved under `<LOCAL_NOVA_DATA>/`; never `/tmp` as permanent storage.

---

## 7. Deliverable Maturity Scale (used throughout)

| Term | Meaning |
|---|---|
| Designed | Documented in this spec or an ADR; no code. |
| Implemented | Code compiles; no claim of correctness. |
| Built | `cargo build --offline` green for affected crates. |
| Tested | Targeted tests pass; workspace regression green. |
| Benchmarked | Measured numbers recorded with method, host, model hash. |
| Verified | Independent review + numerical equivalence confirmed. |
| Accepted | Project-lead ruling recorded in `STATE.md` / ADR. |

---

## 8. Next Step (Phase A output)

`docs/EXPANSION/MASTER_ROADMAP.md` defines the phased execution plan (Phases A–G) with entry/exit gates. Implementation begins with **Phase B — Runtime Foundation**, first coherent unit: **Adaptive Weight Caching + Streaming Tensor Loading** in `nova-mem`, wired to the existing `nova-budget` / `nova-runtime` accountant.
