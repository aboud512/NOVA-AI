# NOVA AI — MODEL SCALING STRATEGY (roadmap, not a capability claim)
**Document ID:** NOVA-SCALE-001 · **Date:** 2026-11-18 · **Status:** strategic roadmap — **nothing in the future sections is implemented, benchmarked or verified.** Every stage carries its own engineering gate; no stage may be declared working before its gate passes.

---

## 0. Why this document exists

NOVA's target is a platform that starts with small models and grows — carefully, measurably, and without ever claiming more than what is built — toward models larger than RAM (up to 100B+). This document records the intended ladder, the current position, and the hard rules. It is a **plan**, not a deliverable claim. Only the first row of §2 is real today; everything else is aspiration plus arithmetic, until its gate passes.

**Hard rules (non-negotiable):**

1. Never move to a larger model before the previous one is proven correct (numeric equivalence + suite + memory audit).
2. Adding architecture support is not justified by parameter count alone.
3. RAM, peak RSS, model load time, forward, decode and tokens/s must be **measured** per model, recorded in reports, never asserted.
4. Tokenizer, architecture contract, KV cache and weight dtype must each be verified per model.
5. Each stage must state whether the model runs fully in RAM or needs storage; and "runs" is separated from "runs fast".
6. Memory management must never become coupled to one model.
7. Small models must keep working when large-model support lands.
8. No stage may change the numerical semantics of earlier stages.

---

## 1. Current reality (honest inventory)

| Thing | Status |
|---|---|
| Qwen2.5-1.5B (architecture id **3**, provisional) | loads, runs end-to-end (EN/AR probes produced correct outputs); KV-cache equivalence proven; greedy determinism holds — **this is the only real capability** |
| 1.5B residency | ≈ 6.2 GB F32 weights (F16 file ≈ 3.1 GB → cast at load) + embed_t (≈ 934 MB) → ≈ 6.5 GB RSS — fits 16 GB host |
| Qwen2.5 native BPE tokenizer | implemented in-tree; vocabulary verified |
| Architecture ids supported in engine | id 2 (§4-shaped fixture, test-only) and id **3** (provisional — not ratified) |
| SIMD | AVX2/SSE2 GEMM/GEMV for the id-3 path (R-2) — bitwise equal to scalar reference |
| Load path | `.nvm` parsing + full-file CRC + fingerprint — works; load ≈ 36–45 s (dominated by CRC, documented) |
| Prefill | per-position, no batched-tile GEMM (documented limitation) |
| Quantization | **does not exist** (F32 only) |
| Multi-model / other architectures | **do not exist** |
| 7B+ | **not possible today** (memory math alone: 7B × 4 B ≈ 28 GB RSS > 16 GB host) |
| Out-of-core / streaming / mmap | **not implemented** (the Weight Arena exists for budget charging, not for inference-time weight streaming) |

---

## 2. Capability ledger (what is real, designed, missing, or unverified)

| Capability | Class | Notes |
|---|---|---|
| Load & run Qwen2.5-1.5B (id 3) | **Implemented** | EN/AR probes; suite green; NEITHER accepted nor a release — phase gates stand |
| Decode scratch workspace (R-3-A) | **Implemented (unaccepted)** | Delivered for review 2026-11-18 |
| AVX2/SSE2 GEMM, bitwise-equal dispatch | **Implemented (unaccepted)** | R-2, 2026-11-17 |
| Pre-transposed weights at load (R-1) | **Implemented (unaccepted)** | 2026-11-17 |
| Weight streaming in the decode path | **Designed only** | no kernel exists; no mmap of weights during inference |
| KV cache eviction/quantization policy | **Implemented** (paged, COW, LRU — unquantised F32) | capacity/paging behavior verified on this host only; limits at 32k+ contexts untested |
| Other small models (≤3B, same family) | **Not implemented** | needs tokenizer/arch check per model + weights |
| 3B–7B class | **Not implemented** | needs memory-residency analysis, possibly F16-resident compute (kernel work, ADR) |
| 7B–14B | **Not implemented** | 14B × 4 B ≈ 56 GB — requires quantization and/or streaming; neither exists |
| 14B–30B | **Not implemented** | requires 4-bit/8-bit quantization with measured perplexity; none exists |
| 30B–70B | **Not implemented** | requires layer streaming / paged weights over NVMe; no storage-aware execution exists |
| 70B–100B+ | **Not implemented** | no stage before it exists either; storage bandwidth math must be done before any claim |
| "Runs Ollama-class quality" | **Not verified** | no published quality evaluation exists for id 3; fine-tune quality is the project's own model — out of engine scope to claim |

---

## 3. The scaling ladder — gate per stage, none skipped

| Stage | Envelope (rough) | What must exist before the stage runs | Gate (all mandatory) |
|---|---|---|---|
| **S0** | 1B–2B | current engine + id-3 | numeric equivalence; EN/AR probes; suite green; load/forward/decode measured; report — **current position** |
| **S1** | 0.5B–3B | same architecture family, per-model tokenizer check, `.nvm` conversion tooling | per model: full gates of S0; vocab/data licensing review; load+decode measured on 16 GB host |
| **S2** | 3B–7B | memory math sign-off (residency plan), possibly F16-resident compute kernels (ADR required) | full gates; measured RSS; if F16 kernels land: bitwise-or-documented tolerance policy approved by lead |
| **S3** | 7B–14B | F16/BF16 residency or 8-bit quantization decision (ADR), quantized GEMM kernels, quant-quality study | full gates; quality regression vs S0 measured; KV F16 decision (ADR) |
| **S4** | 14B–30B | 4/8-bit symmetric or compatible quant with in-tree kernels | full gates; memory ≤ host; speed within measurement noise budget of the plan; no quality collapse (documented method) |
| **S5** | 30B–50B | out-of-core design doc (mmap weight pages, layer-wise residency, prefetch from NVMe), storage-bandwidth measurement plan | offline study: NVMe read rate vs token rate arithmetic; no implementation before the study shows feasibility |
| **S6** | 50B–70B | paged weight management (reuse KV paging ideas for weights), streaming scheduler | full gates under streaming; hot-layer cache; measured thrash analysis |
| **S7** | 70B–100B+ | complete storage-aware stack | end-to-end on target host class; nothing claimed before measurement |

The gap between S0 and S2 is already an architecture change (F16-resident or F32+streaming) requiring its own ADRs. The gap between S2 and S6 is several major kernels plus a storage engine. **None of these are started, drafted or ordered.**

---

## 4. Honest constraints on the 100B ambition

1. **Memory bandwidth is the wall, not compute.** Streaming 100B parameters even at 4-bit is ≈ 50 GB **per token**; at a realistic NVMe rate (≈ 3–7 GB/s effective) that is tens of seconds per token — interactive use is not automatic. Any claim of "100B on 16 GB" must be preceded by a measured storage-bandwidth study and will still be a demo, not a product.
2. **KV cache for long contexts** adds GBs at 70B+; paging exists but KV paging of huge models is untested at that scale.
3. **Quantization quality** must be measured per model — a 100B model at 4-bit is not the same model. 
4. **Host with 16 GB RAM is the stated minimum, not the target.** S3+ realistically assumes bigger hosts or accepts severe speed penalties; the document does not pretend otherwise.
5. **100B+ is a research-grade horizon on this hardware.** It remains a north star; nothing here authorizes or schedules it.

---

## 5. Rules for actually doing it (when the lead orders the next stage)

1. One stage at a time; each stage ends with a report and a gate review.
2. Every model gets: conversion → fingerprint → EN/AR suites → memory/perf table → report.
3. No stage inherits acceptance from the previous one; acceptance is per-unit.
4. Quality evaluation (task suites, perplexity or equivalent) is a separate track owned by the model team, never by this engine roadmap.
5. Licensing/rights review for any new weights happens before conversion, never after.
6. If a stage fails its gate three times, the failure is recorded (command, environment, outputs) and work stops on that stage — no silent retries, no tolerance loosening.

---

## 6. What this document does NOT authorize

No new architecture work. No quantization. No streaming. No mmap changes. No R-3-B, R-4, or S1 execution. No commitment to any future capability. No publication that any of this "works". The only active, delivered, one-step-at-a-time work is: finish R-3 (lead's ruling pending), then whatever the lead orders next.
