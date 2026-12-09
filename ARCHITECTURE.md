# ARCHITECTURE — NOVA AI

**Document ID:** NOVA-ARC-001
**Version:** 0.2 (Phase 0)
**Status:** Ratified — project lead, 2026-11-14. *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)*
**Date:** 2026-11-13
**Depends on:** `PROJECT_SPEC.md`, `decisions/ADR-0001..0029`

> **AR:** NOVA AI منظومة حوسبة AI-Native. **الواجهة المنظمة هي المسار الأساسي**، و**NOVA IR هو العقد المركزي**، والمكوّنات الأساسية (Compiler / Runtime / محركات AI) نبنيها ونملك تنفيذها. اللغة النصية عنصر اختياري.

---

## 1. Architectural principles

| # | Principle | Consequence |
|---|---|---|
| A0 | **The organised interface is the primary path** | An agent uses NOVA through typed, validated requests — not by writing a traditional program. |
| A1 | **The IR is the central contract** | The optimiser, the runtime and the engines agree on exactly one representation. The IR is produced only from validated input. |
| A2 | **The semantic layer is portable** | Types, regions, effects and semantics are defined independently of any CPU. SIMD appears only behind dispatch boundaries. |
| A3 | **Capability by construction** | Effects are declared statically, carried in the IR manifest, and enforced at runtime against the session's grants. |
| A4 | **Memory is a budget, not a heap** | Allocation is charged to a budget. The system budgets, detects pressure, degrades deliberately and fails safely. It does **not** promise that exhaustion is impossible. |
| A5 | **Kernels are versioned and testable** | Every kernel has a Scalar reference, a published tolerance and a benchmark entry. |
| A6 | **No implicit nondeterminism** | Anything dependent on time, entropy, environment or thread scheduling is declared, seeded or fixed. |
| A7 | **The runtime is the only OS boundary** | NOVA code issues no syscalls directly; all I/O goes through runtime services gated by capabilities. |
| A8 | **Format stability** | `.nir`, `.nvm`, `.nvt`, `.nvd`, `.nvc`, the request schema and the NOVA ABI are versioned independently of the toolchain. |
| A9 | **Deterministic semantics, reproducible execution** | Same inputs give the same defined outputs; the same toolchain gives the same bytes. Neither claim is stronger than that. |
| A10 | **Everything is auditable** | Every op carries the request field that produced it; every request can be rendered canonically and diffed. |

## 2. System boundaries: AI Model, Agent Host, NOVA

```
┌───────────────────────────────────────────────────────────────────┐
│ A. AI Model (LLM)                     outside NOVA               │
│    understands the task; decides which operations to request     │
│    never speaks the IR, the ABI, or the binary formats           │
└───────────────────────────┬───────────────────────────────────────┘
                            │ tool-call intent (JSON)
┌───────────────────────────▼───────────────────────────────────────┐
│ B. Agent Host                           outside NOVA             │
│    hosts the model · manages tool calls · maps model output to   │
│    Structured Requests · enforces permissions and quotas ·       │
│    manages sessions, retries and cancellation                     │
└───────────────────────────┬───────────────────────────────────────┘
                            │ Structured Request  (nova.request/1)
┌───────────────────────────▼───────────────────────────────────────┐
│ C. NOVA                                 the project               │
│    Agent Interface → validation → IR → optimiser → runtime →     │
│    engines → results, structured errors, events, metrics         │
└───────────────────────────────────────────────────────────────────┘
```

**NOVA does not embed an LLM and does not embed an agent host** (ADR-0026). They may be shipped as optional, separable components. The core is fully usable with no model present — this is what preserves independence.

| Responsibility | A. AI Model | B. Agent Host | C. NOVA |
|---|---|---|---|
| Understand the task | ● | ○ | ○ |
| Decide which operation to request | ● | ○ | ○ |
| Translate output into a valid request | ○ | ● | ○ |
| Enforce permissions and quotas | ○ | ● | ● (capabilities, budgets) |
| Validate, build IR, optimise, execute | ○ | ○ | ● |
| Report structured errors and metrics | ○ | ○ | ● |
| Know the IR internals | ○ | not required | ● |

## 3. Layer map

```
L4  Agent Surface        NOVA Agent Interface · Discovery · Sessions · Errors
L3  Contract Layer       Structured Request (nova.request/1) · capability grants
L2  IR Contract          NOVA IR (NIR) · schema · validation · canonical form
L1  Execution            Compiler/Optimiser → LIR · Runtime (graph runner) · codegen
L0  Compute & Primitives Memory · Tensor · Inference · Training · Quantisation · Dataset
                          Formats: .nir .nvm .nvt .nvd .nvc · BPE · RNG · budget
```

Dependency rule: **upper layers may call lower layers; lower layers never call upward.** The runtime never calls into the compiler; the tensor engine never calls the language layer except through the documented engine API.

### 3.1 The three contracts

| Contract | Nature | Audience | Where |
|---|---|---|---|
| **NOVA Agent Interface** | Public interface surface | Agents, hosts | `NOVA_AGENT_INTERFACE_SPEC.md` |
| **Structured Request** | Public request contract (`nova.request/1`) | Clients producing requests | `STRUCTURED_REQUEST_SCHEMA.md` |
| **NOVA IR** | Internal central representation | Optimiser, runtime, engines, auditors (read-only) | `NOVA_IR_SPEC.md` |

They are different artefacts with different lifecycles. A request is *intent*; the IR is *reality*. The system never lets a client author IR.

## 4. Component decomposition

### 4.1 NOVA Agent Interface (`nova` driver, `novart` runtime)

| Sub-component | Responsibility |
|---|---|
| Session manager | Session lifecycle, capability grants, resource envelopes, isolation, teardown |
| Discovery service | Serves `nova.capabilities/1`: operations, types, constraints, formats, hardware |
| Request intake | Deserialisation, canonicalisation, schema validation, version negotiation |
| Validator | Type, shape, effect, capability, resource and IR-legality validation |
| IR builder | Structured Request → NOVA IR, with provenance for every op |
| Optimiser | Graph passes; legalisation; kernel selection; kernel synthesis |
| Graph runner | Executes IR regions; drives the engines; enforces budgets and cancellation |
| Event bus | Ordered progress and diagnostic events per request |
| Metrics collector | Counters and timers feeding the benchmark engine |

### 4.2 Compute engines

| Engine | Responsibility | Notes |
|---|---|---|
| Memory Engine | Budgeting, arenas, pools, paged KV, streaming weights, pressure management, safe failure | No GC |
| Tensor Engine | Ops, kernels, SIMD dispatch, threading, tolerances | Scalar is the reference oracle |
| Inference Engine | Model loading, tokenisation, **prefill** and **decode** paths, sampling | Prefill and decode are separate |
| Training Engine | Autodiff, optimisers, training loop, checkpointing, resume | |
| Dataset Engine | Streaming shards, batching, shuffling, prefetch, data cursor | Never materialises a dataset |
| Quantisation Engine | FP32/FP16/BF16/INT8/INT4, calibration, accuracy evaluation | Accuracy is measured, never assumed |
| CPU Intelligence | Feature detection, tier selection, cache and pressure awareness | Runs once per process |
| Adaptive Intelligence | Builds the Hardware Profile → chooses kernels, quantisation, batch, cache | |
| AutoTuning | Benchmarks candidate kernels, caches the winner per profile | Must not change results beyond tolerance |
| Model Storage | `.nvm` / `.nvt` / `.nvd` / `.nvc` readers and writers | |
| Security enforcement | Capability checks, sandboxing, input hardening, audit records | |

### 4.3 Optional surface language

The NOVA Surface Language is an **optional** component: a textual surface for debugging, testing, expressing expectations and, later, possibly self-hosting. It is specified at requirement level only in `SURFACE_LANGUAGE_SPEC.md`; no grammar is committed (ADR-0014). The system must be fully usable without it.

### 4.4 Implementation languages

* The **compiler toolchain and runtime core** are implemented in Rust (ADR-0002). This decision is explicitly scoped and does not decide the language of the compute engines or hand-written kernels.
* The **engine and kernel implementation language policy is an open engineering study** (ADR-0028), to be conducted with measurements at the Phase 8 gate.

## 5. IR hierarchy

```
Structured Request
   │  deserialise → schema → type → effect/capability → resource validation
   ▼
NIR  ── typed, non-Turing-complete dataflow graph, self-describing
   │  optimisation passes (fusion, layout, quantisation-aware, memory planning, specialisation)
   ▼
NIR'  (optimised)
   │  legalisation (shapes, regions → schedulable units, kernel selection)
   ▼
LIR  ── kernel calls, fused native code, explicit memory ops
   │  (optional) kernel synthesis → native object
   ▼
Native kernels ──► CPU execution tiers
```

Two execution paths consume the same IR:

| Path | Purpose | Status |
|---|---|---|
| **Semantic Reference** (`nova-vm`) | The executable specification of IR semantics; differential-testing oracle | Normative reference, Phase 2 |
| **Native / kernel path** | The production path | Phased: kernel synthesis first (ADR-0016) |

> The Semantic Reference is a reference and an oracle — **not an absolute guarantee that the native backend is correct**. Correctness rests on the five verification pillars of ADR-0025: fuzzing, differential testing, numerical tolerances, cross-backend validation and reproducibility testing.

### 5.1 IR regions and boundaries

| Region kind | Purpose | Boundary it enforces |
|---|---|---|
| `tensor_graph` | Pure tensor computation | No control flow |
| `control_region` | Bounded loop or branch | Mandatory static `bound` + budget charge; nesting ≤ 4 |
| `train_loop` | Training iteration | Bounded by `steps`; specialised fields for batch, optimiser, checkpointing |
| `orchestration` | Engine-level sequencing | Explicit resource acquisition and release ordering |
| `data_source` | Dataset specification | A specification only; never dataset contents |
| `safepoint` | Cancellation point | Checked at region and loop boundaries |

These restrictions bound general imperative control flow. They deliberately do **not** prevent training or data processing: both are covered by the specialised region kinds rather than by general recursion.

## 6. Execution flows

### 6.1 A request

```
Agent Host
  └─► nova.discover                     → capabilities{ops, types, constraints, hardware}
  └─► nova.submit(Structured Request)
        └─► validate (schema · type · effect · capability · resource)
              └─► build IR (with provenance)
                    └─► optimise → legalise → select kernels
                          └─► run (graph runner) → engines → results
        └─► nova.events / nova.status   → progress
        └─► nova.result                 → artefacts + metrics | nova.error
        └─► nova.ir.inspect             → read-only view of what was built
```

### 6.2 Inference

```
.nvm (mmap, checksum, lazy pages) + .nvt tokenizer
   └─► Prefill   : batched GEMM over the prompt, writes the KV cache
   └─► Decode    : GEMV per token, appends to the KV cache
   └─► Sampling  : seeded RNG, published strategies
   └─► Metrics   : TTFT, prefill tok/s, decode tok/s, load time, peak RSS
```

### 6.3 Training

```
.nvd shards (streamed) → batch assembly → forward → loss → backward
   → clip → accumulate → optimiser step → checkpoint (.nvc, atomic)
   → resume (exact trajectory equivalence required)
```

## 7. Hardware profiles and execution tiers

A **Hardware Profile** is a canonical, hashable description of the execution environment, computed once per process by CPU Intelligence.

| Tier | Role | Availability |
|---|---|---|
| **Scalar** | The numeric reference for every operation | Always |
| **SSE2** | Optimised baseline on x86-64 | Guaranteed on x86-64 |
| **AVX2 (+FMA)** | Optimised path | Only when detected |
| **AVX-512** | Optional future target | Only on devices that support it; **not** in scope for phases 1–9 |
| **NEON** | ARM64 target | Phase 10 |

Mandatory fallback chain: **AVX2 → SSE2 → Scalar**. An unknown or mis-detected CPU degrades to Scalar and never crashes. A mechanism to force a tier exists for cross-backend validation.

Reference machine (`HP-SKY`): Intel Core i5-7200U, 2C/4T, AVX2 + FMA, **no AVX-512**, 16 GB RAM, Nobara Linux 44.

## 8. Thread and process model

| Component | Model |
|---|---|
| Sessions | Independent capability grants, budgets and arenas; fair scheduling between sessions |
| Thread pool | One per process; workers default to physical cores, configurable |
| Tensor engine | Parallel-for over output tiles; barrier at region boundaries |
| Training engine | Data loader threads + compute pool; optional optimiser thread |
| Memory | Per-thread arenas; shared pools with measured locking strategy (Phase 4) |
| Processes | One process per deployment by default; process isolation is a security control for untrusted workloads |

**Determinism rule:** reductions expose `reduce_order: deterministic | fast`. In `deterministic` mode the result must not depend on the thread count; in `fast` mode the last ULP may differ. The default is `deterministic`.

## 9. External dependency graph

```
        nova_std (optional, surface language)          [deferred component]
                 │
      ┌──────────▼───────────┐
      │  nova (driver/CLI)   │◄── Agent Interface (public surface)
      └──────────┬───────────┘
                 │
      ┌──────────▼───────────┐
      │  nova compiler       │──► .nir (self-describing IR container)
      └──────────┬───────────┘
                 │ NOVA ABI v0
      ┌──────────▼───────────┐
      │  novart (runtime)    │◄── nova_core (thin audited OS primitives)
      └──┬───┬───┬───┬───┬───┘
         │   │   │   │   │
    memory tensor inf. train. dataset / quantisation
         │   │   │   │   │
         └───────────────┴──► CPU (Scalar · SSE2 · AVX2 · [AVX-512 — optional future])
```

Build-order constraints: `agent interface → compiler → runtime → engines → optional surface language → self-hosting`.

## 10. Cross-component contracts

| From → To | Contract | Stability |
|---|---|---|
| Agent Interface → Validator | `nova.request/1` | Versioned independently |
| Validator → IR builder | Validated, canonical request | Internal |
| IR builder → Optimiser | NIR schema | Versioned with `.nir` |
| Optimiser → Runtime | NIR/LIR schema | Versioned with `.nir` |
| Runtime → Engines | Engine op descriptors and shape structures | Internal, versioned with the runtime |
| Runtime → Formats | `.nvm` / `.nvt` / `.nvd` / `.nvc` | Versioned per format |
| Compiled/IR code → Runtime | NOVA ABI v0 | Stable within a major version |
| Any → OS | Only `nova_core` → libc | Thin and auditable |

## 11. Error and diagnostic architecture

* **Compile/validation time:** structured diagnostics with stable codes, never an abort. Each diagnostic carries a code, severity, stage, locator, message, hint and context.
* **Run time:** engine failures become structured errors with the same registry. No unwinding across NOVA frames.
* **Fatal faults** (stack overflow, unrecoverable internal fault, failed invariant) abort the process with a structured report — never silent corruption.

The registry is `AGENT_ERROR_CODES.md`; the wire format is `nova.error/1`.

## 12. Verification architecture

| Pillar | What it checks | Artefact that must exist |
|---|---|---|
| Fuzzing | No panic, no unbounded resource use on hostile input | Fuzz corpus + harness per decoder/parser |
| Differential testing | Semantic Reference versus the production path | Differential corpus and runner |
| Numerical tolerances | Every kernel against the Scalar reference | Published tolerance table |
| Cross-backend validation | Scalar versus SSE2 versus AVX2 agree | Tier-forcing mechanism + matrix test |
| Reproducibility testing | Same inputs → same bytes; same seed → same results | Canonical-writer test + determinism test |

## 13. Self-hosting, precisely

| Concept | Definition | Status |
|---|---|---|
| Self-describing IR | The IR carries its metadata, schema versions, type table and resource declarations | Required early (Phase 2) |
| Compiler bootstrap | A terrestrial-language compiler builds the next version of itself | Normal practice, Phase 3 |
| Compiler self-hosting | A compiler written in the NOVA surface language builds a compiler | **Long-term optional target, suspended** |

Self-hosting is not a precondition for a usable release (ADR-0017).

## 14. Failure modes and containment

| Failure | Containment |
|---|---|
| Hostile or malformed input | Fuzzing; bounded decoders; structured errors, never a panic |
| Miscompiled or mis-lowered module | Differential corpus; per-pass benchmarks; provenance |
| Wrong kernel selected | Scalar reference equivalence per op, per tier |
| Numerical drift | Published tolerances; `NOVA8022` warning on breach |
| Memory exhaustion | Budget reservation, pressure degradation, `OutOfBudget` error |
| Corrupt model file | Per-section checksums, artefact hashes, bounds validation before mapping |
| Agent submits unsafe work | Effect model, capability grants, optional process sandbox |
| Reproducibility drift | Deterministic reduction order; reproducibility tests |

## 15. Decision record carried by this architecture

| ADR | Subject | Position |
|---|---|---|
| ADR-0008 | Module system and library distribution | **Superseded by ADR-0030** — the capability catalogue replaces the file-based module system; files are an optional internal detail; no package registry in v1 |
| ADR-0015 | Agent Interface transport: in-process core approved; IPC and MCP mapping proposed | Partially approved — the in-process core is normative; the IPC/MCP transport remains an **optional, unratified extension** |
| ADR-0021 | One shared type system across request schema, IR and surface | Approved — type system **1.0**; `Grad<T,D>` is reserved for 1.1 |
| ADR-0022 | Two-tier agent API: model builder and graph API | Approved |
| ADR-0023 | Allow-list for native code generation of agent-submitted graphs | Approved |
| ADR-0028 | Engine and kernel implementation language policy | **Deferred to the Phase 8 gate** — remains Proposed and non-binding; no Phase 1 code depends on it |
| Q1–Q4 | IR open questions, tracked in `NOVA_IR_SPEC.md` §13 | — |
