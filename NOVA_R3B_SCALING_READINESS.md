# NOVA AI — R-3-B: SCALING READINESS ASSESSMENT
**Document ID:** NOVA-R3B-RDY · **Date:** 2026-11-18 · **Status:** evaluation only — **no capability in this file is implemented, built, scheduled or committed**. Nothing here authorizes R-3-C, R-4, S1 or any architecture change.

Assessment of the current `DecodeScratch`/workspace design against future scaling directions, using today's verified facts plus simple arithmetic. States: **IMPLEMENTED / VERIFIED / PARTIALLY VERIFIED / NOT IMPLEMENTED / NOT VERIFIED / BLOCKED**.

---

## 1. Multiple sessions (sequential)

| Aspect | State |
|---|---|
| Per-session independent workspace | **IMPLEMENTED + VERIFIED** (ownership: ordinary owned value, no statics; `workspaces_are_fully_independent` green; alternating/prefix session tests green; real-model EN→AR in one process identical) |
| Sequential reuse across prompts with KV persisted per session | **VERIFIED** (fixture suite + prefix-fingerprint suite green) |
| Long/short sequence alternation | **VERIFIED** (causality-prefix assertion green) |
| Session end → drop → new session | **VERIFIED** (fixtures; release-mode probes: no accumulation) |
| Error-refused session does not poison later sessions | **VERIFIED** (budget test; ledger balanced by `KvCache::drop`) |

## 2. Concurrent sessions (multi-thread)

| Aspect | State |
|---|---|
| Two threads sharing one loaded model | **BLOCKED by construction** — `RealModel` is `!Sync` (`RefCell<PrefixCache>`, real_forward.rs:253); compile-time impossibility, not a policy choice |
| Two threads, two loaded models (dual RSS ≈ 13 GB) | **NOT VERIFIED** (not attempted — exceeds safe memory budget on this host; would need ≈ 2×6.5 GB plus contexts) |
| Per-session workspace as a thread-local unit | **PARTIALLY VERIFIED** — unit-level ownership works; end-to-end concurrency does not exist (no session/worker/pool abstraction in the engine); no code added for it |
| Thread-pool change to enable it | **FORBIDDEN in this unit**; deferred to a dedicated design review if ever wanted |

**Verdict:** the workspace pattern is concurrency-compatible in shape (owned, unaliased) but NOVA today has no concurrent-generation surface to plug it into. Do not call NOVA multi-session-capable.

## 3. Different context lengths

| Aspect | State |
|---|---|
| Buffer growth law | **VERIFIED** — `kh`/`vh`/`kh_t`/scores grow ≈ 1.55 KB/position, linear, monotonic, released at session end (unit test + code) |
| 16–13 positions (EN/AR probes) | **VERIFIED** end-to-end (bitwise ids) |
| Thousands of positions | **NOT VERIFIED** (never run; paged KV pages at 32k would need ≈ 14 MB/pages… measurable but outside safe time on this host) |
| Unbounded growth protection | **PARTIALLY VERIFIED** — growth is capped by context length only; no memory-adaptive caps exist; RSS beyond-context ceiling is documented (≈ 50 MB at 32k) |

## 4. Different model dimensions (hidden/heads/ffn)

| Aspect | State |
|---|---|
| `DecodeGeometry` parameterization | **IMPLEMENTED** — the workspace reserves capacities from the model's own geometry (`model.hidden`, `model.ffn_width`, …) at session start; nothing about Qwen's dimensions is hard-coded in `DecodeScratch` |
| id-2 fixture (hidden 64) | **VERIFIED** (tests, full suite) |
| id-3 Qwen2.5-1.5B (hidden 1536) | **VERIFIED** (all probes, identical ids) |
| Other dims (e.g., 0.5B/3B family shapes) | **NOT VERIFIED** — no other id-3-class model has been run; the arithmetic scales trivially (reservations are `max(reserved_hint)` vs `ffn` size dominant) |
| Buffer-hint mismatches | If a container is built for a different geometry, `for_geometry` is called with the model's actual geometry at load — no mismatch possible by construction |

## 5. Different architectures

| Aspect | State |
|---|---|
| Architecture id 2 (§4 fixture) | **VERIFIED** (fixture tests) |
| Architecture id 3 (Qwen2.5, provisional) | **VERIFIED** (probes, bitwise) |
| Any other architecture (Llama-style, Qwen3, Gemma-style, MoE…) | **NOT IMPLEMENTED** — engine dispatches RoPE rotate-half vs interleaved by `architecture_id`; vocab/RoPE/theta/norm are per-id; nothing else exists; needs full Phase-6-class review per architecture |
| Architecture id ratsification | id 3 remains **provisional**; ADR-0031 unratified; not affected by this work |

## 6. Larger models (7B → 100B)

| Aspect | State |
|---|---|
| 3B-class in RAM (F32 ≈ 12 GB) | **NOT VERIFIED** — would fit but only barely; F16-resident compute doesn't exist |
| 7B (F32 ≈ 28 GB) | **NOT IMPLEMENTED** on this host class; requires F16/BF16 residency or quantization kernels (do not exist) |
| 14B+ | **NOT IMPLEMENTED** — requires ADR'd quantization + memory plan; no such kernels |
| 30B–70B–100B | **NOT IMPLEMENTED** — requires layer streaming / mmap weight pages / storage-aware execution; none exist; NVMe bandwidth study required before any claim (see `NOVA_MODEL_SCALING_STRATEGY.md`) |
| KV cache at long context on large models | **NOT VERIFIED** (paged KV exists and is proven only at fixture/1.5B scale) |

## 7. Future memory-adaptive runtime

| Aspect | State |
|---|---|
| Adaptive buffer pooling, scratch sharing, dynamic paging | **NOT IMPLEMENTED** — nothing adaptive exists; buffers are statically-shaped per geometry and session |
| Memory-pressure response | **PARTIALLY VERIFIED** in the KV cache only (budget refusals, LRU eviction — tested); the scratch layer has no backpressure (it doesn't need any — bounded by context) |
| Workspace relocation across sessions (reuse a dead session's buffers) | **NOT IMPLEMENTED** — dropped with session; deliberate (no global registry) |

## 8. Readiness verdict per axis

| Axis | Grade | One-line reason |
|---|---|---|
| Multiple sequential sessions | **READY** | proven end-to-end; nothing else needed at engine level |
| Different context lengths | **READY (bounded)** | growth law verified; 32k+ not run |
| Different dimensions (same family) | **READY with verification burden** | parameterized geometry; each new model needs its own conversion + probes + report |
| 7B-class | **NOT READY** | memory math, F16 kernels, phase gates |
| New architectures | **NOT READY** | per-architecture verification burden + provisional id 3 |
| Concurrent sessions | **NOT READY** | `!Sync` model; no session-manager design; memory budget on this host |
| 100B horizon | **NOT READY** | research-grade; nothing exists beyond this document and `NOVA_MODEL_SCALING_STRATEGY.md` |

**Nothing in this file is implemented, scheduled or committed.** Each READY axis still requires its own unit with its own gates and its own reports; acceptance remains the project lead's.
