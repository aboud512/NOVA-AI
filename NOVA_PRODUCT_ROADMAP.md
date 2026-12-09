# NOVA AI — PRODUCT ROADMAP
**Document ID:** NOVA-ROADMAP-001 · **Date:** 2026-11-16 · **Basis:** `NOVA_COMPETITIVE_READINESS.md` (verified 2026-11-16), `NOVA_PERFORMANCE_BASELINE.md`, project state @ `4e1ee90` (working tree carries the integration + this unit's changes) · **Audience:** project lead (all gates, ratings and acceptance belong to them)

**Standing rules:** no phase opens without the lead's explicit order; every phase lands as small reviewable units; numerical equivalence proofs gate every engine change; nothing is published; Phase 7 (training) remains delivered-for-review and **not accepted**; Phase 8 remains **closed**; id 3 and every acceptance in this document are provisional until the lead rules.

## 0. The five biggest gaps (ranked)

Scoring each 1–5 (5 = worst/largest). "Identity" = harm to the Rust-native/deterministic/no-external-engine identity if addressed wrongly.

| # | Gap | User importance | Danger | Compute cost | Memory cost | Work volume | Identity risk |
|---|---|---|---|---|---|---|---|
| 1 | **Performance** (0.013–0.025 tok/s; unusable) | 5 | 4 | 4 | 2 | 3 | 2 (wrong fix = silent numeric drift) |
| 2 | **Runner + model management** (no `nova run/chat/models list`) | 5 | 2 | 1 | 1 | 2 | 1 |
| 3 | **Quantization** (F32-resident 6.25 GB; no INT8/Q4) | 4 | 5 | 4 | 4 | 4 | 3 |
| 4 | **REST API + streaming** (integration blocked) | 4 | 3 | 2 | 1 | 3 | 2 |
| 5 | **Structured output + tool calling** (agents blocked) | 3 | 3 | 2 | 1 | 3 | 2 |

Ordering rationale: 2 ships first (demo-able face, lowest risk, zero numerics), then 1 (it gates everything else's usefulness), then 4 (API on the fixed engine), then 3 (quantization after the baseline is provable), then 5 (ecosystem on top). Architecture expansion (Llama/Mistral/Gemma) is deliberately **after** all of these and after id-3 ratification.

## 1. Phase R1 — Runner & Model Management (المحور D) — **DONE (this delivery)**

**Objective.** A user can point NOVA at a model or directory and get answers out — shipped: `nova models list`, `nova models inspect`, `nova info`; `nova run`/`chat` gated on R2 performance.

| Field | Value |
|---|---|
| Engineering tasks | Delivered: (1) new `nova-cli` crate, binary `nova` — zero external deps; (2) `nova info`; (3) `nova models list [dir]` — discover `*.nvm`, CRC-verify each via `ModelInventory`, print params/tensors/dtype/size/**OK\|FAIL**; exit 1 on any failure; (4) `nova models inspect <file>` — full verified report (ARCH_DESC, per-section CRC32C, `integrity: OK`); (5) 8 integration tests (`CARGO_BIN_EXE_nova`) + corrupt-file behaviour; (6) workspace suite 1015/0 |
| Dependencies | `nova-models` only |
| Memory budget | CLI ≈ tens of MB; `models list` hashes each model once per invocation (F16 2.88 GB ≈ 30–60 s/model on this host — documented, one-time per invocation; the reader has no header-only fast path by design) |
| CPU impact | one verification hash per model per invocation |
| Disk | no model copies; reads only |
| Risks | slow list on many models (documented, acceptable for R1; revisit as R1-bis only with a lead decision) |
| Acceptance criteria | **MET** — `nova models list NOVA-1` prints the real model (`arch=3 ... params=1543714304 tensors=338 dtype=f16×338`, exit 0); corrupt file ⇒ exit 1 + `FAIL` row; 8/8 CLI tests green; workspace suite **1015/0**; no API of any existing crate changed; boundary green |

## 2. Phase R2 — Performance Engineering (المحور B)

**Objective.** Cut decode cost toward practical usability on this host, with numerical equivalence at every step.

| Field | Value |
|---|---|
| Engineering tasks | **R2-1 (M-1):** pre-transpose all weight matrices at load (remove 8 `transpose_f32` calls per layer per forward ≈ 224 large copies per forward) — pure data movement; verify logits **bitwise-identical** vs baseline; re-run suite; benchmark before/after. **R2-2 (M-2):** GEMV-specialised decode (m≈1) or blocked-GEMM tuning; target ≥ 2× decode throughput vs baseline; proof = bitwise-identical logits on the exact probe sequence. **R2-3 (M-3):** KV-cached prefill vs one-shot forward efficiency; **M-4:** remove FNV-1a fingerprint recomputation cost (design decision required; default off). Each sub-phase lands separately, each with proofs |
| Dependencies | `nova-tensor`, `nova-engine`; R1 complete (not a hard dependency) |
| Memory budget | pre-transposed weights: +0 bytes net (same payloads, stored transposed at load) |
| CPU impact | one-pass transpose at load vs 224 copies per token — net large win |
| Disk | none |
| Risks | (a) subtle numeric drift — gated by bitwise proof requirement; any mismatch ⇒ reject; (b) load-time RAM transient |
| Acceptance criteria | per sub-phase: bitwise-identical logits to baseline on the probe sequence; 1015/0 suite green; benchmark recorded (before/after, same host, same probe); no spec change; no new dependency |

## 3. Phase R3 — Native REST API & Streaming (المحور E)

**Objective.** A local, minimal, Rust-native HTTP server over the engine — OpenAI-compatible subset, std-only if feasible, SSE streaming.

| Field | Value |
|---|---|
| Engineering tasks | (1) minimal std-only HTTP/1.1 server (`TcpListener`, chunked bodies) or one justified zero-dep crate via ADR; (2) JSON by extending in-tree `json_lite`; (3) endpoints: `GET /v1/models`, `GET /v1/models/{id}`, `POST /v1/chat/completions` (+ SSE streaming), `POST /v1/completions`, `GET /health`, `GET /info`; (4) streaming = token-by-token SSE (`data: {…}\n\n`); (5) Qwen2 chat template applied server-side (constants from tokenizer.json); (6) strict validation with registered NOVA codes; (7) localhost binding by default, documented bind controls; (8) integration tests against the real engine |
| Dependencies | R2 recommended first (usable latency); engine must stay unchanged |
| Memory budget | server ≈ 6–7 GB resident + trivial HTTP buffers |
| CPU impact | negligible HTTP overhead vs forward cost |
| Disk | none |
| Risks | hand-rolled HTTP correctness (mitigate with a conformance corpus); SSE flush cadence; accidental external dependency (rejected by construction) |
| Acceptance criteria | `curl localhost:PORT/v1/chat/completions` returns a factual answer from the real model; SSE streams tokens; `GET /v1/models` lists models; errors carry NOVA codes; no new external crate; suite green |

## 4. Phase R4 — Quantization (المحور C)

**Objective.** INT8/Q8 first (halve weight traffic, halve residency), then evaluate Q6/Q5/Q4 — never before M-2 lands.

| Field | Value |
|---|---|
| Engineering tasks | (1) in-tree quantisation v1 for `.nvm` (symmetric INT8 first — matches reserved `quant_scheme_id 1 int8_sym`); (2) converter mode `nova_convert --quant int8_sym`; (3) dequant-on-the-fly in GEMV/GEMM (or dequant to F32 tiles); (4) distribution-error measurement vs F16 (max/mean/relative per tensor; hidden-state cosine similarity on the pinned probe); (5) quality gate: factual answer to the pinned English question must remain correct; (6) memory/time benchmark vs baseline; (7) ADR before any format/semantics change |
| Dependencies | R2 (baseline provable); ADR for format/semantics |
| Memory budget | INT8 ≈ 1.55 GB payload + transient dequant — or fully resident ≈ **3.3 GB total** (halves F32); Q4 target ≈ 1.2 GB |
| CPU impact | dequantization overhead per GEMV — net win if memory-bound (it is) |
| Disk | each quantised model is a new `.nvm` (2.9 → ~0.9 GB for Q4) — **F16 untouched, never overwritten** |
| Risks | quality cliff below Q6 on this 1.5B fine-tune — measured, not asserted; silent format drift — gated by ADR |
| Acceptance criteria | INT8 model produces a correct answer on the pinned probe; per-tensor relative error reported; suite green; `.nvm` integrity verified as for F16; no change to the F16 path |

## 5. Phase R5 — Structured Output & Tool Calling (المحور E)

**Objective.** Constrained generation (JSON-schema/grammar) and tool-call emission.

| Field | Value |
|---|---|
| Engineering tasks | (1) JSON-schema constrained decoding over the existing sampler (logit bitmask — greedy-compatible); (2) tool-call grammar (GBNF-like, in-tree); (3) schema validator reusing `nova-validate` (the 8-stage pipeline — natural fit); (4) SSE tool-call deltas in the API |
| Dependencies | R3 |
| Memory budget | negligible |
| CPU impact | +schema check per token — small |
| Disk | none |
| Risks | grammar bugs silently corrupting sampling — gated by greedy-equivalence tests when unconstrained; schema subset kept minimal and documented |
| Acceptance criteria | `{"type":"object","properties":{...},"required":[...]}` constrains output to valid JSON on the pinned prompt; unconstrained decoding bitwise-identical to baseline; suite green |

## 6. Phase R6 — Embeddings (المحور E)

**Objective.** Token/text embeddings from NOVA (hidden states of the final norm), exposed via API — prerequisite for any RAG story.

| Field | Value |
|---|---|
| Engineering tasks | (1) expose pre-final-norm hidden states per token (or mean-pooled) via a new read-only engine accessor (additive, no engine change); (2) `POST /v1/embeddings` (OpenAI-shaped `{"input": ...}`); (3) cosine-similarity sanity tests (Arabic paraphrases closer than random pairs — measurable in-tree) |
| Dependencies | R3 |
| Memory budget | shares the loaded model |
| CPU impact | one forward per request |
| Disk | none |
| Acceptance criteria | embeddings finite, deterministic, shape [n, 1536]; paraphrase similarity > random-pair similarity by a recorded margin; suite green |

## 7. Phase R7 — Multi-architecture extensibility (المحور F)

**Objective.** Llama/Mistral/Gemma-family support via ARCH_DESC extension — **not before id 3 is ratified**.

* Per-family RoPE/attention dispatch isolated per new architecture id; each new id ships with the same verification chain as id 3 (byte-exact conversion proof, Arabic/English factual probe, cache bitwise equivalence). ADR per new id.

## 8. Phase R8 — UX / Desktop / Headless (المحور D)

**Objective.** `nova chat` interactive TUI (terminal, not Electron — the project's identity), headless daemon for services, optional desktop packaging later.

* Prerequisites: R2 + R3 + user need proven. Out of scope until ordered.

## 9. Sequencing summary (the ordered path to a usable product)

```
R1 Runner & Registry (DONE) ──► R2 Performance (M-1 → M-2) ──► R3 REST/Streaming
                                    │                              │
                                    └────────► R4 Quantization ◄────┘
                                               │
                                               R5 Structured Output & Tools ──► R6 Embeddings ──► R7 Llama/Mistral/Gemma (after id-3 ratification)
```

## 10. What this roadmap is not

* Not a commitment to dates. Not a marketing plan. Not a feature parity checklist with Ollama.
* Every unit lands under the project's own gates: spec/ADR first, tests before merge, equivalence proofs for engine changes, nothing unverified labelled done.
* Nothing in this roadmap opens Phase 8, accepts Phase 7, or ratifies ADR-0031.
