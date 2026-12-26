# NOVA AI — Architecture Decision Records

This directory holds the Architecture Decision Records (ADRs) of the NOVA AI project. An ADR captures a decision that materially shapes the project — its context, the decision itself, the alternatives that were rejected, the rationale, the consequences, and a checkable way to verify compliance — so that the reasoning behind the system's shape survives beyond the session in which it was formed. The records cover the whole project: the original language-and-toolchain decisions (ADR-0001 to ADR-0011), the pivot that reframed NOVA AI as an AI-Native Computing System and the decisions that followed from it (ADR-0012 to ADR-0020), the current set of agent-interface, typing, verification and execution decisions (ADR-0021 to ADR-0029), and the capability-catalogue decision that closes the module-system question (ADR-0030). ADRs are append-only in spirit: a decision that changes is superseded by a new record rather than edited in place, and the supersession map below records those relationships explicitly. Nothing in this directory asserts that any implementation exists or that any performance target has been met; the statuses below describe the state of the *decisions*, not the state of the software.

---

## Classification vocabulary

| Status | Definition | What it implies for implementation |
|---|---|---|
| **Approved (معتمد بالكامل)** | The decision has been ratified by the project lead, with the ratifying directive or equivalent evidence recorded in the ADR's *Approval evidence* field. | Binding. Implementations must conform to it. Deviating requires a new ADR that supersedes this one, not a local departure. |
| **Partially approved (معتمد جزئياً)** | The decision is ratified in part; the ADR states clearly which parts are settled and which remain open. | Binding on the settled parts only. The open parts must be identified explicitly before work depends on them, and may be closed by a follow-up ADR. |
| **Proposed (مقترح)** | The decision is drafted and argued but not yet ratified. It records an intention and a rationale, not a commitment. | Not binding. Work may proceed under an explicit assumption, but no implementation may claim conformance to it, and any claim of capability must not rest on it. |
| **Cancelled (ملغى)** | The decision was considered and explicitly abandoned, typically because a later decision replaced it. | Must not be implemented. The record is retained because the reasoning and the failure mode it exposed remain instructive; the superseding decision is named in the supersession map. |
| **Needs re-evaluation (يحتاج إعادة تقييم)** | The decision was ratified under assumptions that no longer hold, or that have become materially less certain. | Not a clean rejection, but not safe to rely on. It must be revisited against the decisions named in the supersession map before it is used as a basis for further work. |

---

## Index

| ID | Title | Status | File link | Topic |
|---|---|---|---|---|
| ADR-0001 | Surface syntax style and the `.nir` container | Partially approved (معتمد جزئياً) | [`ADR-0001-surface-syntax-and-ir-container.md`](ADR-0001-surface-syntax-and-ir-container.md) | Choice of a readable surface syntax and of the binary IR container as the compiled artefact. |
| ADR-0002 | Bootstrap implementation language (Rust) — scope limited to the toolchain | Approved (معتمد بالكامل) | [`ADR-0002-bootstrap-implementation-language.md`](ADR-0002-bootstrap-implementation-language.md) | Rust with `std` and `libc` for the compiler toolchain and the runtime core; engine and kernel languages are delegated to ADR-0028. |
| ADR-0003 | Interpreter-first versus native-first compiler pipeline | Cancelled (ملغى) | [`ADR-0003-interpreter-first-vs-native-first.md`](ADR-0003-interpreter-first-vs-native-first.md) | The bytecode-first pipeline proposal, abandoned in favour of the phased native path. |
| ADR-0004 | Memory management algorithms | Approved (معتمد بالكامل) | [`ADR-0004-memory-management-algorithms.md`](ADR-0004-memory-management-algorithms.md) | Arena, pool and paged allocation strategies; no garbage collector; deferred pending measurement. |
| ADR-0005 | First supported model architecture | Approved (معتمد بالكامل) | [`ADR-0005-first-model-architecture.md`](ADR-0005-first-model-architecture.md) | The decoder-only transformer as the first architecture the engines must support. |
| ADR-0006 | Tokenizer and dataset formats | Approved (معتمد بالكامل) | [`ADR-0006-tokenizer-and-dataset-formats.md`](ADR-0006-tokenizer-and-dataset-formats.md) | Byte-level BPE tokenization and the sharded, streaming `.nvd` dataset layout. |
| ADR-0007 | Initial platform scope | Approved (معتمد بالكامل) | [`ADR-0007-initial-platform-scope.md`](ADR-0007-initial-platform-scope.md) | Linux on x86-64 first; Windows and ARM64 deferred to later phases. |
| ADR-0008 | Module system and library distribution | Needs re-evaluation (يحتاج إعادة تقييم) | [`ADR-0008-modules-and-libraries.md`](ADR-0008-modules-and-libraries.md) | Static modules with local distribution and no registry; **superseded by ADR-0030**. |
| ADR-0009 | Versioning policy | Approved (معتمد بالكامل) | [`ADR-0009-versioning-policy.md`](ADR-0009-versioning-policy.md) | Independent versioning of the language, the ABI and each file format. |
| ADR-0010 | Licensing and dependency policy | Approved (معتمد بالكامل) | [`ADR-0010-licensing-and-dependency-policy.md`](ADR-0010-licensing-and-dependency-policy.md) | Apache-2.0 for project artefacts and the permitted dependency surface. |
| ADR-0011 | Numeric success criteria per phase | Partially approved (معتمد جزئياً) | [`ADR-0011-numeric-success-criteria.md`](ADR-0011-numeric-success-criteria.md) | Which numeric targets are project goals and which remain unproven research targets. |
| ADR-0012 | Pivot to an AI-Native Computing System | Approved (معتمد بالكامل) | [`ADR-0012-ai-native-pivot.md`](ADR-0012-ai-native-pivot.md) | Reframing NOVA AI as a compute system whose primary consumer is an AI agent. |
| ADR-0013 | NOVA IR as the central representation and contract | Approved (معتمد بالكامل) | [`ADR-0013-nova-ir-central-contract.md`](ADR-0013-nova-ir-central-contract.md) | The NOVA IR as the internal central representation, distinct from the Structured Request contract. |
| ADR-0014 | The textual surface language is optional; no EBNF commitment in Phase 0 | Approved (معتمد بالكامل) | [`ADR-0014-optional-surface-language.md`](ADR-0014-optional-surface-language.md) | The structured interface stands alone; a textual surface is optional and uncommitted. |
| ADR-0015 | NOVA Agent Interface: transport model and discovery protocol | Partially approved (معتمد جزئياً) | [`ADR-0015-agent-interface-transport-and-discovery.md`](ADR-0015-agent-interface-transport-and-discovery.md) | How agents discover capabilities and how submissions are transported and structured. |
| ADR-0016 | Native Code Generator: phased role (kernel synthesis first) | Approved (معتمد بالكامل) | [`ADR-0016-native-codegen-phased-role.md`](ADR-0016-native-codegen-phased-role.md) | The phased scope of the Native Code Generator, beginning with kernel synthesis. |
| ADR-0017 | Self-hosting decomposition | Approved (معتمد بالكامل) | [`ADR-0017-self-hosting-decomposition.md`](ADR-0017-self-hosting-decomposition.md) | The staged path by which the compiler and runtime come to be written in NOVA itself. |
| ADR-0018 | Agent session model | Approved (معتمد بالكامل) | [`ADR-0018-agent-session-model.md`](ADR-0018-agent-session-model.md) | Session lifecycle, identity and the scoping of capability grants. |
| ADR-0019 | The IR is a typed, non-Turing-complete dataflow graph with bounded control regions | Approved (معتمد بالكامل) | [`ADR-0019-ir-dataflow-non-turing.md`](ADR-0019-ir-dataflow-non-turing.md) | The structural guarantees of the IR: typing, non-Turing-completeness and bounded control. |
| ADR-0020 | Naming | Approved (معتمد بالكامل) | [`ADR-0020-naming.md`](ADR-0020-naming.md) | The project's naming conventions for components, tools and artefacts. |
| ADR-0021 | A single type system shared by the request schema, the IR and the optional surface | Approved (معتمد بالكامل) | [`ADR-0021-unified-type-system.md`](ADR-0021-unified-type-system.md) | One type lattice, projected into the request schema, the IR type table and the optional surface. Type system 1.0; `Grad<T,D>` is reserved for 1.1. |
| ADR-0022 | Two-tier agent API | Approved (معتمد بالكامل) | [`ADR-0022-two-tier-agent-api.md`](ADR-0022-two-tier-agent-api.md) | The declarative model-builder tier and the capability-gated low-level graph tier. |
| ADR-0023 | Constrained native code generation for agent-submitted graphs | Approved (معتمد بالكامل) | [`ADR-0023-constrained-codegen-allowlist.md`](ADR-0023-constrained-codegen-allowlist.md) | A versioned allow-list of fusable patterns; everything else runs through engine kernels. |
| ADR-0024 | Principle R1: canonical, human-inspectable rendering | Approved (معتمد بالكامل) | [`ADR-0024-reviewability-principle.md`](ADR-0024-reviewability-principle.md) | One canonical serialisation and one deterministic, diff-friendly human rendering per artefact class. |
| ADR-0025 | Verification stack | Approved (معتمد بالكامل) | [`ADR-0025-verification-stack.md`](ADR-0025-verification-stack.md) | Fuzzing, differential testing, tolerance tables, cross-backend validation and reproducibility. |
| ADR-0026 | Separation of AI Model, Agent Host and NOVA | Approved (معتمد بالكامل) | [`ADR-0026-ai-model-agent-host-nova-separation.md`](ADR-0026-ai-model-agent-host-nova-separation.md) | The three roles and the boundary between them; NOVA embeds no LLM and no agent host. |
| ADR-0027 | Execution tiers | Approved (معتمد بالكامل) | [`ADR-0027-execution-tiers.md`](ADR-0027-execution-tiers.md) | Scalar reference, SSE2 baseline, detected AVX2, optional future AVX-512 and later NEON. |
| ADR-0028 | Engine and kernel implementation language policy | Proposed (مقترح) | [`ADR-0028-engine-implementation-language-policy.md`](ADR-0028-engine-implementation-language-policy.md) | The open question and the Phase 8 study that will settle the engine and kernel language. |
| ADR-0029 | Self-describing IR content and external artefact references | Approved (معتمد بالكامل) | [`ADR-0029-self-describing-ir-and-external-references.md`](ADR-0029-self-describing-ir-and-external-references.md) | What a `.nir` module must carry, and how external artefacts are referenced and verified. |
| ADR-0030 | Capability catalogue replaces the file-based module system | Approved (معتمد بالكامل) | [`ADR-0030-capability-catalogue-replaces-file-based-module-system.md`](ADR-0030-capability-catalogue-replaces-file-based-module-system.md) | Named, versioned capability namespaces as the unit of organisation; files are an optional internal detail; no package registry in v1. **Supersedes ADR-0008.** |
| ADR-0031 | Qwen2.5-1.5B (NOVA-1) native integration — architecture id 3 (ratified for NOVA-1) | Approved (معتمد بالكامل) | [`ADR-0031-qwen2p5-native-integration.md`](ADR-0031-qwen2p5-native-integration.md) | Architecture id 3 for NOVA-1 (ratified 2026-12-06, REV1): model format contract, architecture semantics (rotate-half RoPE, per-architecture RoPE θ, SwiGLU, Q/K/V biases), tensor mapping. **ADR-0032 governs resident F16 storage and F32 accumulation.** Open items are documented in the ADR and remain open. |
| ADR-0032 | F16-Resident Weight Storage with F32 Accumulation | Approved (معتمد بالكامل) | [`ADR-0032-f16-resident-weight-storage-with-f32-accumulation.md`](ADR-0032-f16-resident-weight-storage-with-f32-accumulation.md) | Storage/compute architecture decision for F16 weight residency with F32 accumulation (`NOVA_F16_IMPLEMENTATION_CONTRACT_2026-11-19.md`, `NOVA-F16-CONTRACT-001`). The `id 3` capability semantics remain governed by ADR-0031. |

> Link convention: `ADR-NNNN-<kebab-case-title>.md`. All 32 records referenced by this index are present in this directory, and every link target above resolves to a file in it.

---

## Summary by status

| Status | Count |
|---|---|
| Approved (معتمد بالكامل) | 26 |
| Partially approved (معتمد جزئياً) | 3 |
| Proposed (مقترح) | 1 |
| Cancelled (ملغى) | 1 |
| Needs re-evaluation (يحتاج إعادة تقييم) | 1 |
| **Total** | **32** |

Approved (26): ADR-0002, ADR-0004, ADR-0005, ADR-0006, ADR-0007, ADR-0009, ADR-0010, ADR-0012, ADR-0013, ADR-0014, ADR-0016, ADR-0017, ADR-0018, ADR-0019, ADR-0020, ADR-0021, ADR-0022, ADR-0023, ADR-0024, ADR-0025, ADR-0026, ADR-0027, ADR-0029, ADR-0030, ADR-0031, ADR-0032.
Partially approved (3): ADR-0001, ADR-0011, ADR-0015.
Proposed (1): ADR-0028.
Cancelled (1): ADR-0003.
Needs re-evaluation (1): ADR-0008 — superseded by ADR-0030.

---

## Supersession map

* **ADR-0003 is cancelled by ADR-0016.** The interpreter-first versus native-first pipeline question was answered by the phased role of the Native Code Generator: kernel synthesis comes first, and the pipeline proceeds in defined phases rather than by choosing a single front-to-back order.
* **ADR-0001's primacy is superseded by ADR-0012 and narrowed by ADR-0014.** The pivot to an AI-Native Computing System placed the Structured Request and the agent interface ahead of the surface syntax as the project's primary contract, and ADR-0014 narrowed the surface question further by making the textual language optional and committing to no EBNF in Phase 0. The `.nir` container half of ADR-0001 continues to live and is refined by ADR-0013 and ADR-0029.
* **ADR-0008 is superseded by ADR-0030.** The module-system question was left open by ADR-0008, whose own status notes required the settlement to be recorded as a new ADR rather than as an undocumented design change. ADR-0030 records it: the capability catalogue — named, versioned capability namespaces — replaces the file-based module system as the unit of organisation, source files are an optional internal detail, and there is no package registry or network resolution in v1. ADR-0008 is retained with its status unchanged and carries a "Superseded by ADR-0030" pointer.
* **ADR-0002's scope is narrowed to the toolchain, and the engine language is delegated to ADR-0028.** Rust with `std` and `libc` remains fixed for the compiler toolchain and the runtime core only. The implementation language of the compute engines and the hand-written kernels is a separate, open question, recorded and studied under ADR-0028.

Additional relationships that are not supersessions but constrain one another: ADR-0021 supplies the type-system version recorded by ADR-0029 and the shared lattice referenced by ADR-0022 and ADR-0023; ADR-0024's canonical form is the basis of ADR-0029's self-describing container and of ADR-0025's reproducibility pillar; ADR-0027's Scalar tier is the anchor for ADR-0025's tolerance tables; and ADR-0026 defines the boundary on which ADR-0022's capability-granting model depends.

---

## How to write an ADR

Every ADR in this directory follows the same template and contains the following sections:

1. **Header table** — ID, Status, Date, Deciders, Approval evidence, Scope, Related.
2. **§1. Context** — the situation, the constraints in force and the forces in tension. No decisions.
3. **§2. Decision** — what is decided, stated in the normative voice and specific enough to be checked.
4. **§3. Alternatives considered** — the options that were not taken, each with the reason for rejection.
5. **§4. Rationale** — why this option and not the others.
6. **§5. Consequences** — §5.1 positive, §5.2 costs and negative effects, §5.3 risks and mitigations.
7. **§6. Compliance check** — a concrete, checkable verification method: a grep command, a named document section, or a named future test suite. A compliance check states the method and never a result.
8. **§7. Status notes** — what the record does and does not assert, its dependencies, and what would cause it to be revisited.

**Rules.**

* An ADR may claim approval **only** when the *Approval evidence* field records the ratifying directive or its equivalent. Without evidence, the status is `Proposed (مقترح)` and the record says so explicitly.
* The status vocabulary is exactly: `Approved (معتمد بالكامل)`, `Partially approved (معتمد جزئياً)`, `Proposed (مقترح)`, `Cancelled (ملغى)`, `Needs re-evaluation (يحتاج إعادة تقييم)`.
* IDs are allocated sequentially and never reused. A decision that changes is superseded by a new ADR; the old record is retained with its status updated to `Cancelled (ملغى)` or `Needs re-evaluation (يحتاج إعادة تقييم)` as appropriate.
* No ADR may reference an ID outside `ADR-0001`–`ADR-0032`, and no ADR may state or imply a benchmark result, a performance figure or a proven capability while the project is in Phase 0.
* The index above is updated in the same change that adds or amends a record.

---

## Companion registers

* [`REJECTED.md`](REJECTED.md) — the Rejected / Do-Not-Revive ledger: short,
  citable rows for measured-and-rejected approaches (e.g. the DART scheduler and
  the unified kernel). Reviving any listed approach requires a superseding ADR.
* [`../PENDING_DECISIONS.md`](../PENDING_DECISIONS.md) — the unified register of
  open questions, unratified proposals and NOT-VERIFIED limitations carried from
  campaign and phase reports.
* [`../docs/DART_RESUME_PROTOCOL.md`](../docs/DART_RESUME_PROTOCOL.md) — evidence
  durability and statistical-resume rules for benchmark campaigns.

---

## Change log

| Date | Change |
|---|---|
| 2026-12-26 | Companion registers created: `REJECTED.md` ledger seeded from DART-C25 §J; `PENDING_DECISIONS.md` open-items register; `docs/DART_RESUME_PROTOCOL.md` drafted (Proposed). No ADR status changed. |
| 2026-12-06 | ADR-0031 ratified as Approved (REV1) by owner decision D-06; Architecture ID 3 ratified for NOVA-1; ADR-0032 unchanged. |
| 2026-11-19 | ADR-0031 (Proposed) and ADR-0032 (Approved — F16-Resident Weight Storage with F32 Accumulation) registered in the index and summary. |
| 2026-11-13 | Index created; ADR set reconciled after the AI-Native pivot and the final pre-execution corrections. |
| 2026-11-13 | Project-lead rulings recorded after the Phase 0 review: ADR-0030 added; ADR-0008 superseded; ADR-0004, ADR-0006, ADR-0007, ADR-0009, ADR-0018, ADR-0021, ADR-0022, ADR-0023, ADR-0024 and ADR-0025 ratified as Approved; ADR-0011 confirmed partially approved (principle ratified, numeric thresholds remain Proposed); ADR-0015 confirmed partially approved (in-process core approved, IPC/MCP extension not ratified); ADR-0028 deferred to the Phase 8 gate and left Proposed. |
