# NOVA AI — An AI-Native Computing System

**Project:** NOVA AI
**Kind:** AI-native compute system — agent interface, request contract, central IR, and project-owned engines
**Status:** Phases 0–7 delivered/accepted per their reports (Phase 7 delivered for review, not accepted); the current workspace has **27 member crates** (27 packages under `crates/`; the root manifest is virtual and is not a package), zero external Rust dependencies, and three model paths: Standard F16, DART BF16 (feature-gated), and DART INT8 experimental (feature-gated). Architecture id 3 is **ratified for NOVA-1** by ADR-0031 REV1 (D-06, 2026-12-06); broader Qwen2.5 compatibility is unverified. See [`docs/RELEASE/PUBLICATION_SNAPSHOT.md`](docs/RELEASE/PUBLICATION_SNAPSHOT.md) for the current, provable state. Older phase status lines below are historical records superseded by that snapshot.
**Date:** 2026-11-14
**Licence:** Apache-2.0 for project-owned source and documentation (ADR-0010) — see `LICENSE`. **This licence does not cover the NOVA-1 model weights; their provenance and licence are unresolved — see `docs/RELEASE/MODEL_DISTRIBUTION.md`.**

> **Publication staging (2026-12-09):** this snapshot is for review only; no commit, tag, remote or publish was performed. Build requires Rust 1.99 and no external crates. NOVA-STABILIZATION-006 validated the source: default `cargo test --workspace` = **1430 passed / 0 failed / 11 ignored**, `dart-backend` = 1435/0/15, `dart-int8-experimental` = 1442/0/18, release check clean, boundary violations 0, default build warnings 0. Standard model loading needs `model.nvm` + `tokenizer.json`; **model assets are not distributed with this source and their licence is unresolved**. DART BF16 and INT8 paths are opt-in Cargo features. See [`docs/RELEASE/QUICKSTART.md`](docs/RELEASE/QUICKSTART.md) and [`docs/RELEASE/PUBLICATION_SNAPSHOT.md`](docs/RELEASE/PUBLICATION_SNAPSHOT.md).

> **ملخص تنفيذي (AR):** NOVA AI منظومة حوسبة مصمَّمة منذ البداية ليتعامل معها الذكاء الاصطناعي مباشرة. **الواجهة المنظمة** (اكتشاف + طلبات مُنمَّطة) هي المسار الأساسي، و**NOVA IR** هو العقد الداخلي المركزي، بينما **Compiler وRuntime ومحركات الذكاء الاصطناعي** مكوّنات جوهرية نبنيها ونملك تنفيذها. **اللغة النصية عنصر اختياري** للتشخيص والاختبار. المراحل 0–5 مقبولة حسب سجلاتها (Phase 5 بشروط مسجلة)؛ المرحلة السادسة مفتوحة بأمر القائد الصريح (2026-11-14) وقد أُنجزت وحداتها `P6-W1`…`P6-W6`، والنموذج الحالي عينة مسار اصطناعية ببذرة ثابتة — لا قدرة استدلال ولا ادّعاء إطلاقًا.

> **Executive summary (EN):** NOVA AI is a compute system built to be operated by AI agents. The **organised interface** (discovery plus typed structured requests) is the primary path; the **NOVA IR** is the central internal contract; the **compiler, runtime and AI engines** are project-owned components we implement ourselves. The **textual language is optional**, for debugging and testing. Phases 0–5 are accepted per their reports (Phase 5 with recorded conditions); Phase 6 is open by the project lead's explicit order (2026-11-14) with units `P6-W1`…`P6-W6` done, and the model today is a synthetic path sample with a fixed seed — no inference capability is claimed.

---

## 1. What this repository is

The **engineering foundation** of NOVA AI: the normative reference that all implementation must obey, and the home of its project-owned implementation.

It contains specifications and decision records together with the code produced under them through Phase 6 — the agent interface, the IR core and its semantic reference, the runtime and memory engine, the tensor engine, the model-format readers, the native BPE tokenizer, the synthetic forward/generate/sampler path and the local measurement example. **No performance or capability claim is recorded as achieved anywhere** — measurements are local-only observations, never published. Any change to the architecture must land here first, as an ADR plus a spec update.

Current status: **publication staging snapshot 2026-12-09.** The authoritative, provable facts (27 member crates, Standard / DART BF16 / INT8 experimental paths, build and runtime commands, hardware and benchmark limits, source-file classification) are in [`docs/RELEASE/PUBLICATION_SNAPSHOT.md`](docs/RELEASE/PUBLICATION_SNAPSHOT.md); model-asset tiers and their BLOCKED legal status are in [`docs/RELEASE/MODEL_DISTRIBUTION.md`](docs/RELEASE/MODEL_DISTRIBUTION.md). The dated phase narrative below remains unchanged as historical record; the live project log is [`STATE.md`](STATE.md).

## 2. The three contracts

The architecture separates three things that are easy to conflate:

| Contract | What it is | Who uses it |
|---|---|---|
| **NOVA Agent Interface** | The public surface: discovery, request submission, sessions, events, cancellation, structured errors | AI agents and agent hosts |
| **Structured Request** | The request contract: a typed, versioned document (`nova.request/1`) describing intent | Clients producing requests |
| **NOVA IR** | The internal central representation: a typed, self-describing, non-Turing-complete dataflow graph | The optimiser, the runtime, the engines, and auditors (read-only) |

A request is *intent*. The IR is *reality*. Clients never author IR — every IR module is produced by validating a request.

## 3. System boundaries

```
AI Model (LLM)  ──outside NOVA──►  Agent Host  ──outside NOVA──►  NOVA
   decides what to ask                maps output to requests        validates, builds IR,
                                                                    optimises, executes
```

NOVA does **not** embed an LLM and does **not** embed an agent host. They may ship as optional, separable components. The core is fully usable with no model present — this is what preserves independence (ADR-0026).

## 4. Document map

Specifications and documents (31):

| Document | Contents |
|---|---|
| [`PROJECT_SPEC.md`](PROJECT_SPEC.md) | Scope, goals G0–G7, functional requirements, constraints, acceptance criteria, traceability |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Layer map, the three contracts, components, IR hierarchy, execution flows, failure containment |
| [`NOVA_AGENT_INTERFACE_SPEC.md`](NOVA_AGENT_INTERFACE_SPEC.md) | The public interface: sessions, submit, status, result, cancel, events, transports |
| [`NOVA_IR_SPEC.md`](NOVA_IR_SPEC.md) | The central representation: types, regions, operations, effects, resources, external references, validation |
| [`AGENT_CAPABILITY_DISCOVERY_SPEC.md`](AGENT_CAPABILITY_DISCOVERY_SPEC.md) | Discovery protocol and the `nova.capabilities/1` document |
| [`STRUCTURED_REQUEST_SCHEMA.md`](STRUCTURED_REQUEST_SCHEMA.md) | The request contract: envelope, intents, payload schemas, validation pipeline, canonical form |
| [`AGENT_ERROR_CODES.md`](AGENT_ERROR_CODES.md) | The stable diagnostic registry `NOVA0xxx`–`NOVA8xxx` |
| [`AGENT_SESSION_MODEL.md`](AGENT_SESSION_MODEL.md) | Session lifecycle, capability grants, resource envelope, isolation, cancellation, teardown |
| [`NOVA_GRAPH_EXECUTION_MODEL.md`](NOVA_GRAPH_EXECUTION_MODEL.md) | How an IR module is executed, region by region |
| [`SURFACE_LANGUAGE_SPEC.md`](SURFACE_LANGUAGE_SPEC.md) | The optional textual surface — requirements level only, no grammar |
| [`COMPILER_SPEC.md`](COMPILER_SPEC.md) | Request→IR pipeline, optimiser passes, legalisation, kernel synthesis, tooling surface |
| [`RUNTIME_SPEC.md`](RUNTIME_SPEC.md) | Runtime components, NOVA ABI v0, scheduling, capability enforcement, events, metrics |
| [`MEMORY_ENGINE_SPEC.md`](MEMORY_ENGINE_SPEC.md) | Budgeting, memory-pressure management, safe failure, arenas, pools, paged KV, streaming weights |
| [`TENSOR_ENGINE_SPEC.md`](TENSOR_ENGINE_SPEC.md) | Tensor representation, operation catalogue, kernel tiers, dispatch, tolerances, verification |
| [`INFERENCE_ENGINE_SPEC.md`](INFERENCE_ENGINE_SPEC.md) | Model loading, tokenisation, prefill and decode paths, KV cache, sampling, metrics |
| [`TRAINING_ENGINE_SPEC.md`](TRAINING_ENGINE_SPEC.md) | Autodiff, optimisers, training loop, dataset streaming, checkpointing, resume |
| [`MODEL_FORMAT_SPEC.md`](MODEL_FORMAT_SPEC.md) | `.nvm` / `.nvt` / `.nvd` / `.nvc` layouts, versioning, safety rules |
| [`SECURITY_MODEL.md`](SECURITY_MODEL.md) | Threat model, trust boundaries, capability model, sandboxing, hardening, auditability |
| [`BENCHMARK_PLAN.md`](BENCHMARK_PLAN.md) | Benchmark groups, hardware profiles, fairness rules, statistics, result artefacts, thresholds |
| [`ROADMAP.md`](ROADMAP.md) | Phases 0→10, entry and exit gates, dependency chains, risk gates |
| [`STATE.md`](STATE.md) | Live project state: done, remaining, next step, open issues, test results, constraints |
| [`PHASE0_REPORT.md`](PHASE0_REPORT.md) | The Phase 0 deliverable report |
| [`PHASE1_REPORT.md`](PHASE1_REPORT.md) | The Phase 1 deliverable report |
| [`PHASE2_REPORT.md`](PHASE2_REPORT.md) | The Phase 2 deliverable report |
| [`PHASE3_REPORT.md`](PHASE3_REPORT.md) | The Phase 3 deliverable report |
| [`PHASE4_REPORT.md`](PHASE4_REPORT.md) | The Phase 4 deliverable report (§10: 2026-11-14 re-audit) |
| [`PHASE5_REPORT.md`](PHASE5_REPORT.md) | The Phase 5 deliverable report (§15: acceptance with recorded conditions, 2026-11-14) |
| [`PHASE6_REPORT.md`](PHASE6_REPORT.md) | The Phase 6 report (v0.7; local measurement only) |
| [`S_ALL_AUDIT.md`](S_ALL_AUDIT.md) | The all-phase audit (Phases 0–5) — per-file signoff, 2026-11-14 |
| [`DOCUMENT_MANIFEST.md`](DOCUMENT_MANIFEST.md) | Every tracked file, with full paths, purpose and counts |
| [`spec/ir/nir-format.md`](spec/ir/nir-format.md) | Normative binary layout of the `.nir` container |

Decisions: [`decisions/`](decisions/) — the index and 30 ADRs (`ADR-0001`…`ADR-0030`).

## 5. Core principles

| Principle | Meaning |
|---|---|
| **AI-native by construction** | The interface is designed for agents: discovery first, typed requests, stable error codes, inspectable results. |
| **Deterministic core** | The compiler never asks a model what a program means. AI assists with authoring and repair, not with semantics. |
| **IR as the central contract** | One representation, produced only from validated input, consumed by the optimiser and the runtime. |
| **Explicit resources** | Memory is linear and budgeted. No garbage collector. The system budgets, detects pressure, degrades deliberately and fails safely — it does not promise that exhaustion is impossible. |
| **Capability security** | Every side effect is declared as an effect, carried in the IR manifest, and enforced against the session's grants. |
| **Owned core** | The interface, the IR, the compiler, the runtime, the engines and the file formats are designed and implemented here. |
| **Evidence over claims** | No performance or capability claim is recorded as achieved without a reproducible run id. |
| **Deterministic semantics, reproducible execution** | Same inputs give the same defined outputs; the same toolchain gives the same bytes. Neither claim is stronger than that. |

## 6. Canonical identifiers

| Kind | Values |
|---|---|
| Extensions | `.nv` (optional surface) · `.nvo` · `.nir` · `.nvm` · `.nvt` · `.nvd` · `.nvc` |
| Tools | `nova` (driver) · `novart` (runtime) · `nova-vm` (semantic reference) |
| ABI | NOVA ABI v0 |
| Effects | `pure` · `mem` · `io` · `fs` · `net` · `unsafe` |
| Types | `tensor<T,D>` · `model` · `tokenizer` · `dataset` · `buffer` · `Result<T,E>` · `Option<T>` |
| Magic | `NIR\x01` · `NRQ\x01` · `NVM\x01` · `NVT\x01` · `NVD\x01` · `NVC\x01` |
| Schemas | `nova.capabilities/1` · `nova.request/1` · `nova.request.result/1` · `nova.error/1` · `nova.events/1` · `nova.session/1` · `nova.ir/1` · `nova.fmt/1` |
| Error codes | `NOVA0xxx` lex/syntax · `NOVA1xxx` names/catalogue · `NOVA2xxx` types/schemas · `NOVA3xxx` effects/capabilities · `NOVA4xxx` memory/budgets · `NOVA5xxx` IR/lowering · `NOVA6xxx` backend/codegen · `NOVA7xxx` runtime · `NOVA8xxx` engines/formats |
| Quantisation | `int8_sym` · `int4_sym_g128` · `int4_affine_g64` |
| Execution tiers | Scalar (reference) · SSE2 · AVX2 (+FMA) · AVX-512 (optional future) · NEON (future) |
| Hardware profiles | `HP-LEGACY` · `HP-SKY` · `HP-MODERN` · `HP-ARM` · `HP-TINY` |

## 7. Reference hardware (primary lab)

| Item | Value |
|---|---|
| Device | Dell Latitude 5480 |
| CPU | Intel Core i5-7200U — 2 cores / 4 threads, AVX2 + FMA, **no AVX-512** |
| RAM | 16 GB DDR4-2400 |
| GPU | Intel HD 620 — no CUDA/OpenCL path in scope |
| OS | Nobara Linux 44 (KDE), x86-64 |
| Storage | NVMe SSD |
| Verified toolchain | `rustc`/`cargo` 1.99.1, `gcc` 16.2.1, `clang` 22.1.8, `python3` 3.14.8 |

Profiles and their reproduction rules are in `BENCHMARK_PLAN.md`.

## 8. Ground rules

1. Read `STATE.md` before starting any work item; update it afterwards, including after failures.
2. No architectural change without an ADR and a corresponding spec update.
3. Every performance or capability claim must cite a benchmark run id.
4. Failed experiments are recorded, not hidden.
5. External tools (C, Rust, Python, llama.cpp, PyTorch) are references and oracles only — never the core engine.
6. Phase 7 is open by the project lead's explicit order of 2026-11-14 (architecture id 2 ruled; data source `O-phase7-01` open); Phase 8 remains closed until the project lead orders it explicitly — no phase opens without its entry gate.
7. Do not begin the next phase before the previous one's exit criteria are recorded in `STATE.md` — Phases 0–6 are accepted (Phase 5 and Phase 6 with recorded conditions); Phase 7 is open (architecture id 2 ruled; data source `O-phase7-01` open); Phase 8 remains closed until the project lead orders it explicitly.
8. A decision may not be changed without a new ADR plus a matching specification update.

## 9. Phase gate

```
Phase 0  [accepted]  architecture foundation
   │
   ├──► Phase 1  Agent Interface, Schema and Discovery      [accepted 2026-11-13]
   ├──► Phase 2  IR Foundation and Semantic Reference       [accepted 2026-11-13]
   ├──► Phase 3  Request→IR Builder and Benchmark Harness   [accepted 2026-11-13 — no measurement published (O-phase3-04)]
   ├──► Phase 4  Runtime and Memory Engine                  [accepted 2026-11-13 — re-audited 2026-11-14]
   ├──► Phase 5  Tensor Engine                              [accepted 2026-11-14 — with recorded conditions]
   ├──► Phase 6  Model Format and Inference                 [accepted with recorded conditions 2026-11-14]
   ├──► Phase 7  Training Engine and Dataset                [OPEN — opened by explicit order 2026-11-14 by the project lead; architecture id 2 ruled; Phase 8 remains closed]
   ├──► Phase 8  Optimisation Stack and Kernel Synthesis    [closed]
   ├──► Phase 9  Optional Surface Language and Self-Hosting [closed]
   └──► Phase 10 Platform Expansion                         [closed]
```

The full chain, its entry and exit gates, and the risk gates are in [`ROADMAP.md`](ROADMAP.md).
