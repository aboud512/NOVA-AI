# PHASE 0 REPORT — NOVA AI

**Document ID:** NOVA-P0R-001
**Version:** 1.0
**Status:** Accepted after the project-lead review of 2026-11-13 — see §14 and §17; Phase 1 is open
**Date:** 2026-11-13
**Author:** Architecture agent
**Acceptance authority:** project lead

> **AR:** تقرير التأسيس. يوثّق ما حُسم، وما بقي مفتوحاً، وما لم يُنفَّذ. **لا يعلن اكتمالاً غير مُثبت، ولا يدّعي أي قدرة أو أداء.**

---

## 1. Executive summary

Phase 0 converted NOVA AI from an idea into a **coherent, ratified-in-part, self-consistent specification set**. The defining change of this phase is architectural: NOVA AI is no longer a programming-language project with an agent-oriented surface. It is an **AI-Native Computing System** in which:

* the **organised interface** — discovery plus typed structured requests — is the primary way to use the system;
* the **NOVA IR** is the central internal contract between the optimiser, the runtime and the engines;
* the **compiler, runtime and AI engines** are project-owned components we implement ourselves;
* the **textual surface language is optional**, and no grammar is committed.

Phase 0 produced **57 tracked files** (23 specification documents including the manifest, 30 decision records, 2 system files), roughly **11,000 lines**, and **zero lines of executable code** — by design and by constraint.

Seventeen substantive corrections were applied during the phase, listed in `STATE.md` §1.4. Every one is traceable to a specific file and section.

**What Phase 0 does not establish:** any capability, any performance figure, any benchmark result. All such claims remain absent by policy, and the five research targets remain unproven.

## 2. What changed in this phase

| Before | After |
|---|---|
| The language was the product; the agent wrote programs | The organised interface is the product surface; the agent issues typed requests |
| The IR was an internal intermediate artefact | The IR is the central contract and the only execution semantics |
| The compiler's front end parsed text | The front end validates requests; the IR is produced only from validated input |
| `nova doc --json` was a convenience | Discovery is a first-class, normative protocol with a capability-first rule |
| "Interpreter-first or native-first?" | The Semantic Reference is the oracle; native execution is phased (kernel synthesis first) |
| Self-hosting was one goal | Three distinct concepts; self-hosting is a suspended, long-term optional target |
| "Prevent OOM" | Budgeting, pressure management and safe structured failure — exhaustion cannot be prevented, only handled |
| "Deterministic" | Deterministic Semantics **and** Reproducible Execution, defined separately |
| The textual surface had a committed EBNF obligation | Requirement-level specification only; the grammar is deferred |

## 3. The three contracts

```
AI Agent ──► NOVA Agent Interface ──► Structured Request ──► Validation ──► NOVA IR ──► Optimise ──► Execute
              (public surface)          (public contract)     (gates)         (central contract)
```

| Contract | Question it answers | Document |
|---|---|---|
| **NOVA Agent Interface** | *How do I talk to NOVA?* | `NOVA_AGENT_INTERFACE_SPEC.md` |
| **Structured Request** | *What am I asking for?* | `STRUCTURED_REQUEST_SCHEMA.md` |
| **NOVA IR** | *What will actually run?* | `NOVA_IR_SPEC.md`, `spec/ir/nir-format.md` |

Three rules hold the separation in place:

1. A request states **intent**, never implementation.
2. The IR is produced **only** by validating a request; no other path exists.
3. Clients may **read** an IR module (`nova.ir/1`) but may never **author** one — the `.nir` format is marked non-writable for clients in the capability document.

## 4. AI Model, Agent Host, NOVA

| | A. AI Model | B. Agent Host | C. NOVA |
|---|---|---|---|
| Location | outside NOVA | outside NOVA | inside the project |
| Decides which operation to request | ● | | |
| Maps model output to a valid request | | ● | |
| Enforces permissions and quotas | | ● | ● (capabilities, budgets) |
| Validates, builds the IR, optimises, executes | | | ● |
| Knows the IR internals | | not required | ● |

NOVA **does not embed an LLM and does not embed an agent host**. They may ship as optional, separable components; the core must remain fully usable with no model present. This is what preserves the independence goal (ADR-0026).

## 5. The IR, finally defined

The NOVA IR is a **typed, self-describing, non-Turing-complete dataflow graph** organised into regions.

| Region kind | Enforces |
|---|---|
| `tensor_graph` | No control flow inside a graph |
| `control_region` | Mandatory static `bound` + budget charge; nesting ≤ 4 |
| `train_loop` | Bounded by `steps`; specialised batch/optimiser/checkpoint fields |
| `orchestration` | Explicit resource acquisition and release ordering |
| `data_source` | A specification only — never dataset contents |
| `safepoint` | Cancellation observation points |

**The restriction does not cripple training or data processing.** Both are covered by specialised region kinds rather than by general recursion: a training run is a `train_loop`, a dataset is a `data_source` specification streamed by the dataset engine.

**Self-describing content** (ADR-0029): every module carries metadata, the schema versions it depends on (IR, request, type system, effect set, resource descriptor, codegen ABI), the complete type table, resource declarations and the capability manifest. External artefacts — weights, datasets, tokenizers — are **referenced**, never trusted by path:

```
{ kind: "model", id: "m://models/alpha-1b", hash_alg: "sha256", hash: "…", version: "1.0.0", size_bytes: 548173824 }
```

A module can therefore be analysed and validated **standalone**, without the artefacts it will eventually touch.

## 6. Self-hosting, correctly defined

| Concept | Definition | Status |
|---|---|---|
| **Self-describing IR** | The IR carries the metadata, versions, types and resources needed to analyse it | Required in Phase 2 — a prerequisite, **not** self-hosting |
| **Compiler bootstrap** | A terrestrial-language compiler builds the next version of itself | Normal practice, Phase 3 — **not** self-hosting |
| **Compiler self-hosting** | A compiler written in the NOVA surface language builds a compiler | **Long-term optional target, suspended** |

Self-hosting is not a precondition for a usable release. It is revisited only when (a) phases 1–8 are complete, (b) the optional surface language proves able to express compiler algorithms, and (c) a concrete benefit justifies the cost.

## 7. Memory: budgeting, not prevention

The memory engine provides, and the specifications promise, exactly this:

* hierarchical budgets (process → session → model → layer → operation) with **pre-flight reservation**, so unaffordable work is refused before it starts;
* **memory-pressure detection** and a documented degradation ladder that is always reported, never silent;
* **safe failure** through a structured `OutOfBudget` error carrying requested versus available bytes;
* arenas, pools, an mmap-backed weight arena with lazy paging, and a paged KV cache.

They explicitly **do not** promise that exhaustion is impossible. No document states or implies otherwise (verified, `STATE.md` T-06).

## 8. Determinism, stated precisely

* **Deterministic Semantics** — the same inputs, the same seeds and the same reduction order produce the same defined outputs, independent of thread count.
* **Reproducible Execution** — the same source and the same toolchain version produce byte-identical artefacts.

Neither claim is stronger than that. The reduction order is an explicit attribute (`deterministic` by default, `fast` opt-in), and cross-tier agreement is governed by published tolerance tables rather than by bit-equality.

## 9. The verification stack

The Semantic Reference (`nova-vm`) is the **executable specification of IR semantics** and the **differential-testing oracle** — not an absolute guarantee that the native backend is correct. Correctness rests on five pillars (ADR-0025):

1. **Fuzzing** — every decoder and parser; no panic, no unbounded resource use.
2. **Differential testing** — the Semantic Reference against the production path.
3. **Numerical tolerances** — a published table; exact for integer and shape operations, bounded error for float operations.
4. **Cross-backend validation** — Scalar, SSE2 and AVX2 must agree; a tier override exists for this purpose and is an **internal, test-only** facility (a request may only declare `hardware.min_tier`, a lower bound).
5. **Reproducibility testing** — byte-identical artefacts and identical results for fixed seeds.

## 10. Hardware tiers

| Tier | Role | Availability |
|---|---|---|
| Scalar | The numeric reference for every operation | Always |
| SSE2 | Optimised x86-64 baseline | Guaranteed on x86-64 |
| AVX2 (+FMA) | Optimised path | Detected at runtime |
| AVX-512 | Optional future target | Only on devices that support it; **out of scope for phases 1–9** |
| NEON | ARM64 target | Phase 10 |

Mandatory fallback chain: **AVX2 → SSE2 → Scalar**. The reference machine (Intel Core i5-7200U) supports AVX2 and **not** AVX-512; the discovery document reports `avx512f: false` for `HP-SKY`.

## 11. Decision record

29 ADRs. **13 approved, 3 partially approved, 11 proposed, 1 cancelled, 1 needing re-evaluation.** The index is `decisions/README.md`; each record states its context, decision, rejected alternatives, rationale, consequences, a checkable compliance procedure and — critically — **the evidence for its approval status**. No decision is recorded as approved without evidence.

## 12. File inventory

```
Specification documents (§2 of the manifest)  : 23
  ├─ root-level specifications                : 22
  └─ spec/ir/nir-format.md                    :  1
Decision records      (§3)                     : 30   (index + ADR-0001…0029)
Auxiliary/system files(§4)                    :  2   (LICENSE, .gitignore)
───────────────────────────────────────────────────
Total tracked files                            : 57
Deferred, not created (§5)                     :  2   (nova.ebnf, engine-language study)
Actions, not files (§6)                        :  4
```

Total written volume: approximately **11,000 lines** across 57 files.

## 13. Consistency audit

Sixteen checks were executed on the working tree; the full table with commands and outcomes is in `STATE.md` §5. Summary:

| Area | Outcome |
|---|---|
| File count against the manifest | 57 / 57 |
| Empty files | 0 |
| Broken internal links | 0 |
| Deferred entries wrongly created | 0 |
| False "Phase 0 complete" claims | 0 |
| OOM-prevention / absolute-determinism claims | 0 |
| AVX-512 used outside its optional scope | 0 |
| Error codes used but unregistered | 0 |
| ADR status mismatches against the index | 0 of 29 |
| ADR identifiers outside the registered range | 0 |
| Magic bytes, schema ids, tier selection, prohibited dependencies | all consistent |

Cross-references broken by the renumbering of `PROJECT_SPEC.md` during the pivot were found and corrected in five documents.

## 14. Decisions requiring ratification — ruled on 2026-11-13

The table below lists the fourteen decisions this report left open, with the recommendation this report
made. **All fourteen were ruled on by the project lead in the session of 2026-11-13**, and the rulings are
recorded in the ADRs themselves (status field and *Approval evidence*), in `decisions/README.md`
(index, status counts, supersession map and change log), and in `STATE.md` §2.1.

| ADR | Subject | Recommendation | Ruling of 2026-11-13 | Recorded in |
|---|---|---|---|---|
| 0004 | Memory management algorithms | Ratify the arena/pool/paged model with no GC | **Approved** | ADR-0004 |
| 0006 | Tokenizer and dataset formats | Ratify byte-level BPE and streamed shards | **Approved** | ADR-0006 |
| 0007 | Initial platform scope | Ratify Linux x86-64 first | **Approved** | ADR-0007 |
| 0009 | Versioning policy | Ratify independent versioning per format and ABI | **Approved** | ADR-0009 |
| 0018 | Agent session model | Ratify the structure; leave the numeric budgets open | **Approved** — structure; the numeric constants stay open | ADR-0018 |
| 0021 | Unified type system | Ratify; and rule on the `Grad<T,D>` version bump | **Approved** — type system **1.0**; `Grad<T,D>` **reserved for 1.1**, not part of 1.0 | ADR-0021, `NOVA_IR_SPEC.md` §4.3, `TRAINING_ENGINE_SPEC.md` §2.2 |
| 0022 | Two-tier agent API | Ratify the model-builder and graph tiers | **Approved** | ADR-0022 |
| 0023 | Constrained codegen allow-list | Ratify the allow-list approach | **Approved** | ADR-0023 |
| 0024 | Reviewability principle (R1) | Ratify | **Approved** | ADR-0024 |
| 0025 | Verification stack | Ratify the five pillars as phase gates | **Approved** | ADR-0025 |
| 0028 | Engine and kernel implementation language | Keep open; schedule the study at the Phase 8 gate | **Deferred** — remains Proposed and non-binding until the Phase 8 gate | ADR-0028 |
| 0008 | Modules and libraries | Re-evaluate against the capability-catalogue direction | **Superseded by ADR-0030** — the capability catalogue replaces the file-based module system | ADR-0008, ADR-0030 |
| 0011 | Numeric thresholds | Ratify the proposed gates in `ROADMAP.md` §5 | **Partially approved** — the principle is ratified; the numeric thresholds remain Proposed and are not ratified by it | ADR-0011 |
| 0015 | IPC transport and MCP mapping | Decide whether the external-agent transport ships in Phase 1 | **Partially approved** — the in-process core is approved; the IPC/MCP transport ships as an **optional, unratified extension** | ADR-0015 |

The approval evidence written into each ADR reads, verbatim:

> Ratified by the project lead, session of 2026-11-13, by transcription of the session brief (see decisions/README.md §Change log).

**No numeric threshold is ratified by this ruling.** ADR-0011's principle is binding, and it forbids any
capability or performance claim without a reproducible benchmark run id; the benchmark harness lands in
Phase 3, so Phase 1's exit criteria are functional and its numeric gate remains to be calibrated.

## 15. Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| The interface drifts from what agents actually need | Medium | High | Capability-first rule; external-agent usability review before the Phase 1 gate |
| The project slides back toward "a language project" | Medium | High | Phase 1 is the interface phase; the roadmap forbids starting Phase 2 first |
| The IR grows into a general-purpose language | Medium | Medium | The region-kind boundary list; a new region kind requires an ADR |
| The engine-language question blocks the build layout | Medium | Medium | Deferred to the Phase 8 study; the toolchain language is already fixed |
| Untestable claims enter the documentation | Low | High | Run-id discipline; the Phase 0 audit found zero such claims |
| The surface language is built too early | Low | Medium | Deferred; the manifest marks the grammar as deferred |
| Phase 0 document set becomes stale as Phase 1 proceeds | Medium | Low | `STATE.md` is updated per work item; specs change together with code |

## 16. Roadmap

Eleven phases with entry and exit gates, dependency chains and five risk gates — `ROADMAP.md`.

```
0 Foundation → 1 Agent Interface → 2 IR + Semantic Reference → 3 Builder + Bench harness
→ 4 Runtime + Memory → 5 Tensor Engine → 6 Format + Inference → 7 Training + Dataset
→ 8 Optimisation + Synthesis → 9 Optional surface + Self-hosting → 10 Platforms
```

The benchmark harness deliberately lands in **Phase 3**, before the engines exist, so that every later optimisation can be attributed rather than assumed.

## 17. Phase 1 entry criteria

Phase 1 may begin only when all of the following hold:

1. The project lead has reviewed this report.
2. The 14 open decisions in §14 have been ruled on — ratified, deferred or rejected — and the ADR status fields and index counts have been updated accordingly.
3. The numeric thresholds in `ROADMAP.md` §5 are ratified or explicitly left open.
4. `STATE.md` §2.1 is closed out.
5. The baseline commit of this phase exists in git.

Nothing in Phase 0 requires a code change, a benchmark run or a hardware purchase to be satisfied.

**Status of the gate (2026-11-13).** The project lead reviewed this report and ruled on the fourteen
decisions in §14 in the session of 2026-11-13. Criteria 1, 2, 4 and 5 are therefore met: the rulings are
recorded in the ADRs, in `decisions/README.md` and in `STATE.md` §2.1, and the baseline commit exists in
git. Criterion 3 is met in the form the ruling gives it: ADR-0011's principle is ratified, while the
numeric thresholds in `ROADMAP.md` §5 are **explicitly left open** — they remain Proposed, and no Phase 1
exit criterion is numeric. Phase 1 is therefore open. The report below is unchanged as the Phase 0 record;
the rulings are recorded in §14 and in `STATE.md`.

## 18. What Phase 0 did not do

| Not done | Why |
|---|---|
| Any executable code | Constraint X4; Phase 0 is documentation only |
| Any benchmark, measurement or performance figure | The harness arrives in Phase 3; no claim without a run id |
| `spec/grammar/nova.ebnf` | The surface language is optional; no grammar committed (ADR-0014) |
| The engine-language policy decision | Left open as a study (ADR-0028) |
| Ratification of the open ADRs | Reserved to the project lead |
| Any statement that a research target was reached | All five remain unproven |
| Phase 1 implementation | Explicitly out of scope until this report is reviewed |

## 19. Delivery

| Item | Value |
|---|---|
| Tracked files delivered | 57 of 57 |
| Decision records | 29 ADRs + index (30 after ADR-0030 was added in the 2026-11-13 ruling) |
| Lines written | ≈ 11,000 |
| Executable code | 0 (by design) |
| Broken links | 0 |
| Unregistered error codes | 0 |
| Unresolved consistency defects | 0 |
| Capability claims made | 0 |
| Benchmark results claimed | 0 |

**Phase 0 was delivered for review, and the review took place: the project lead ruled on the fourteen decisions in §14 on 2026-11-13, and Phase 1 is open. The rulings are recorded in the ADRs, in `decisions/README.md` and in `STATE.md`; the fourteen decisions are no longer open.**
