# NOVA AI — PRODUCT ARCHITECTURE (target platform)
**Document ID:** NOVA-ARCH-001 · **Date:** 2026-11-16 · **Status:** design of record for the product layer; describes how the platform is shaped *once* the roadmap units land — it changes nothing that exists today, and is not an acceptance of anything

---

## 1. Layering (hard rules)

```
┌────────────────────────────────────────────────────────────┐
│  UX layer                  nova CLI (`nova`)                │  ← human entry point; zero inference logic
│  nova info · nova models {list,inspect} · (run, chat: R2-gated)  │
├────────────────────────────────────────────────────────────┤
│  Developer API layer       nova-api (R3, R5, R6)            │  ← translation only; no math, no weights
│  HTTP server · OpenAI-compatible endpoints · SSE streaming   │
│  JSON (in-tree json_lite) · Qwen2 chat template             │
├────────────────────────────────────────────────────────────┤
│  Orchestration layer       nova-runtime                     │  ← the platform's engine: memory budgets,
│  (today: allocator + arena + paged KV + budget accounting)   │     KV pages, degradation ladder, cancellation, teardown
├────────────────────────────────────────────────────────────┤
│  Inference layer           nova-engine                      │  ← forward, paged decode, sampling, id dispatch
│  RealModel (id 2/3) · generate_real{,_with_budget}          │     (one model at a time per process)
├────────────────────────────────────────────────────────────┤
│  Tensor layer              nova-tensor                      │  ← every FLOP: GEMM/GEMV, RMSNorm, RoPE,
│  dispatch (Scalar/SSE2/AVX2) · rope · act · arith · gemm     │     SwiGLU, softmax, reductions — pure numeric
├────────────────────────────────────────────────────────────┤
│  Format layer              nova-models                      │  ← `.nvm`/`.nvt` containers, readers, writers,
│  ModelInventory · tokenizer · converter (nova_convert)       │     verified at the boundary — never trusts a byte
├────────────────────────────────────────────────────────────┤
│  IR layer                  nova-ir · nova-vm                │  ← central representation + reference interpreter
│  (serves the training path; reserved — NOT on the hot path)  │     (executor semantics reference)
├────────────────────────────────────────────────────────────┤
│  Core layer                nova-core                        │  ← the ONLY crate allowed to touch the OS
│  procfs/sysfs/cmd/fs/env (the boundary test enforces this)   │     (`std::process`, `std::fs::` sanctioned only here via `use std::fs;` idiom)
└────────────────────────────────────────────────────────────┘
```

## 2. Data flow (target: a chat completion)

```
stdin/args ─▶ nova CLI  ──parse──▶  nova-api  ──JSON──▶  request struct
                                            │
                                     validation (in-tree)  ← error ⇒ NOVA-coded JSON error
                                            │
                                     Orchestrator (nova-runtime):
                                       • resolve model path via registry
                                       • check arena/budget can hold the model + KV pages
                                       • pick KV page geometry from ARCH_DESC
                                       • refuse early if RAM budget exceeded (NOVA4001)
                                            │
                                     Engine (nova-engine):
                                       • ARCH_DESC read once per load (cached)
                                       • prefill via paged-KV path
                                       • decode loop, sampler greedy/top-p/top-k
                                       • stop at EOS (<|im_end|> = 151645) or budget
                                            │
                                     Tensor layer executes every kernel
                                            │
                                     SSE chunks ◀── tokens (API serialises)
                                            │
                                     stdout/HTTP body
```

* **One process, one model at a time** — the engine loads one `RealModel` per instance; multi-model serving is an orchestration concern (R3+), not an engine change.
* **Cancellation** exists at the runtime layer (`Session`/cooperative cancellation) — the API layer wires client disconnect → cancellation token.
* **Backpressure**: HTTP server queues; the engine serves one stream; others wait — never concurrent generation into one model (KV pages are per-sequence; `shared_allocation` exists for prefix sharing, not for concurrent requests).

## 3. The Model Registry (design, R1 scope — DONE)

```
models/                         ← configurable root (default NOVA-1/, env NOVA_MODELS_DIR)
  <name>.nvm                    ← one file per model; `.nvm` only
```

* **Discovery:** `nova models list` scans the root for `*.nvm`, opens each with the canonical reader (full CRC verification), prints: name · arch id (with ratified-status note) · layers · heads · head_dim · vocab · params · dtype · size · integrity `OK|FAIL(code)` — **implemented in R1** (`nova-cli`).
* **Integrity:** every `list`/`inspect` verifies — never a silent skip. A corrupt model is reported as `FAIL` with the exact `NOVA8xxx` code.
* **No download, no HuggingFace, no network** — local-first by construction. Acquiring models is the user's job; verification is NOVA's.
* **Memory budget:** `inspect` reports the ARCH_DESC geometry + the load-time F32 footprint (params × 4 B) — factual, not a measurement claim.

## 4. API layer rules (R3+)

* **No math in the API layer.** No sampling, no tokenization beyond encode/decode calls, no tensor access. The engine owns all of that.
* **No new dependencies without an ADR** — JSON by `json_lite` (already in-tree, tested); HTTP by a std-only implementation (R3) or one justified zero-dependency crate via ADR if the hand-rolled server proves inadequate.
* **Errors are NOVA codes** (NOVA8xxx for format, NOVA2xxx for operands, NOVA4xxx for budget/cancel) — never bare HTTP 500 without a code.
* **Streaming is first-class** from day one of R3 (SSE `data: {…}\n\n`).
* **The API never holds mutable model state across requests** — every request is a fresh `generate_real` call with its own prefix key (weights fingerprint folded in — `O-phase6-01` discipline preserved).

## 5. Identity guardrails (would fail review if broken)

1. **Rust only** — no C/C++/Go/Python runtime in any path.
2. **Zero external dependencies by default** — any exception needs an ADR; zero is the default.
3. **`nova-core` is the only crate with OS access** — the boundary test enforces this.
4. **The engine never trusts a model file** — CRC-verified before use, every time.
5. **No silent fallbacks** — missing tensor, wrong arch id, unknown dtype: refused with a registered code, never defaulted.
6. **Determinism by construction** — greedy paths reproducible; sampling seeded explicitly; nothing reads wall-clock into the compute path.
7. **No network anywhere in the engine** — the API binds localhost by default; going remote is an explicit operator decision (documented, warned).
8. **Honest claims only** — nothing is "done" without tests + proofs; docs state what is verified and what is not; nothing is published without the lead's ruling.
9. **Phases, not spikes** — each unit ships with tests; the roadmap (`NOVA_PRODUCT_ROADMAP.md`) orders the work; this document opens nothing.

## 6. Relationship to current state (nothing changes today)

* `nova-cli` exists (R1: `info`, `models list`, `models inspect`); `nova-api` does not; `nova-runtime` exists but serves kernels/arena only; `nova-engine` is real but slow (`NOVA_PERFORMANCE_BASELINE.md`); `.nvm` + tokenizer are real and verified.
* Next step per the roadmap: **R2-1 — pre-transpose weights at load** (bitwise-equivalence proof required before merge).
* This document supersedes no report, ADR, spec, or phase status. It is a design note for the lead's review.
