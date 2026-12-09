# COMPILER_SPEC — The NOVA AI Compiler

| Field | Value |
|---|---|
| **Document ID** | NOVA-CMP-001 |
| **Version** | 0.1 (Phase 0) |
| **Status** | Ratified — project lead, 2026-11-14. *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)* |
| **Date** | 2026-11-13 |
| **Depends on** | `PROJECT_SPEC.md`, `ARCHITECTURE.md`, ADR-0013, ADR-0016, ADR-0019, ADR-0021, ADR-0022, ADR-0023, ADR-0024, ADR-0025, ADR-0028, ADR-0029 |
| **Related ADRs** | ADR-0011 (evidence policy), ADR-0012 (AI-native pivot), ADR-0013 (NOVA IR as central contract), ADR-0014 (optional surface language), ADR-0016 (phased native codegen), ADR-0022 (two-tier agent API), ADR-0023 (constrained codegen allow-list), ADR-0024 (reviewability), ADR-0025 (verification stack), ADR-0026 (separation of AI Model / Agent Host / NOVA), ADR-0028 (bootstrap language scope) |
| **Scope** | The compiler: Structured Request → validated NOVA IR → optimised, legalised IR → executable artefacts. |

> **Status note.** Phase 0 is documentation only. This document specifies what the compiler must do; it asserts no implementation, no
> measurement and no performance characteristic. Every quantitative threshold referenced here lives in `BENCHMARK_PLAN.md` and
> `ROADMAP.md` and is marked PROPOSED until ratified under ADR-0011.

## 1. Purpose and scope

The compiler turns a validated **Structured Request** into an optimised, executable **NOVA IR** module and the artefacts derived from it. Three contracts bound the system, and the compiler
sits between two of them:

| Contract | Direction | Visibility |
|---|---|---|
| Structured Request (`nova.request/1`) | inbound | **Public** — what an agent submits |
| NOVA IR (`nova.ir/1`) | internal | **Internal** — the contract between compiler/optimizer and runtime |
| NOVA ABI v0 | outbound | Internal to NOVA — how generated code calls the runtime |

The primary input path is the Structured Request: a typed, versioned document describing intent (model architecture, tensor graph, inference or training configuration). The compiler is
therefore **not a text-language front end in the primary path**. If the optional surface language (`.nv`) is ever built — ADR-0014 keeps it optional and uncommitted — it is a *secondary
front end* producing the same IR modules as the request path; it must never create a second semantic path, type lattice or error vocabulary.

The compiler **does**: deserialise, canonicalise and validate requests; check types, effects, capabilities and budgets; construct, optimise and legalise IR; select kernels, synthesise
allow-listed native kernels and emit artefacts; emit diagnostics in the `NOVA0xxx`–`NOVA8xxx` code space. The compiler **does not**: execute workloads (the runtime `novart` does), issue
capability grants (the Agent Host does — ADR-0026; NOVA only *enforces*), own session lifecycle, consult an AI model for any semantic decision (ADR-0026), or accept a `.nir` container from a
consumer as an authoring input (ADR-0013 rule 6).

## 2. Pipeline overview

```
Structured Request (nova.request/1, canonical form)
  ▼ [1] Deserialise + canonicalise ────────► NOVA0xxx / NOVA2xxx
  ▼ [2] Schema validation ─────────────────► NOVA2xxx
  ▼ [3] Type validation (shared lattice) ──► NOVA2xxx
  ▼ [4] Effect / capability validation ────► NOVA3xxx
  ▼ [5] Resource & budget validation ──────► NOVA4xxx
  ▼ [6] IR construction (regions, prov.) ──► NOVA5xxx
  ▼ [7] Optimisation passes (gated) ───────► NOVA5xxx
  ▼ [8] Legalisation (regions → units) ────► NOVA5xxx
  ▼ [9] Instruction / kernel selection
      ├─ (a) semantic reference path ──► nova-vm executes unoptimised IR (oracle)
      └─ (b) kernel-synthesis path ────► native object under NOVA ABI v0
  ▼ [10] Artefact emission (.nir, checksum) ─► NOVA8xxx
```

Every stage is total: it either succeeds or produces a structured diagnostic; no stage aborts, panics or degrades silently. Stages 1–5 are the only rejection points; after stage 5 the input
is a *validated request*, and the remaining stages may assume that all schema, type, effect and budget obligations are discharged. Path (a) is preserved deliberately: the reference executes
the *unoptimised* module, so a differential comparison also exercises the optimiser.

## 3. Frontend responsibilities

The frontend owns everything between "bytes" and "a validated request":

| # | Responsibility | Obligation |
|---|---|---|
| F1 | Parsing, deserialisation, canonicalisation | Parse into an in-memory request value; detect magic `NRQ\x01` on binary transports; reject malformed bytes with `NOVA0xxx`; produce the canonical request form of ADR-0024 (deterministic, total, lossless, round-trippable); never panic. |
| F2 | Schema validation and forward compatibility | Validate against `nova.request/1`: required fields, value ranges, tier discriminator, cross-field constraints. Version negotiation is explicit — an unknown schema version is rejected with `NOVA2xxx`, and unknown fields are rejected unless the schema marks them ignorable, in which case they are recorded, never silently dropped. |
| F3 | Type validation | Check against the shared type lattice: `tensor<T,D>`, `model`, `tokenizer`, `dataset`, `buffer`, `Result<T,E>`, `Option<T>`. Shape is part of the type, not a runtime value. |
| F4 | Effect and capability validation | Compute the required effect set over `pure mem io fs net unsafe` and check it against the session's granted capabilities. A request requiring an absent capability is rejected with a named `NOVA3xxx` code — never downgraded to a weaker effect. |
| F5 | Resource validation | Validate memory budgets, thread allowances, seeds, declared external artefacts and the maximum sizes the runtime accepts. |
| F6 | Enforcement point | The IR builder is constructible **only** from a validated request. "No invalid request reaches the IR builder" is therefore a structural guarantee, enforced by the type of the builder's input, not by convention. |

Validation is depth- and size-limited: a request has a maximum encoded size, operation count, region nesting depth and tensor rank, each published in the discovery surface so an agent can
check before submitting.

## 4. IR construction

### 4.1 Request field → IR mapping

| Request field (`nova.request/1`) | Region kind | IR op families |
|---|---|---|
| Model architecture and parameters | `tensor_graph` | `model.*`, `const.*`, `shape.*`, `matmul.*`, `attn.*`, `rope.*`, `norm.*`, `act.*` |
| Tensor graph (named tensors, composed ops) | `tensor_graph` | `arith.*`, `cmp.*`, `select.*`, `reduce.*`, `gather.*`, `scatter.*`, `cast.*`, `embed.*` |
| Inference configuration | `orchestration` | `ctl.*`, `model.*`, seeded `rand.*` |
| Training configuration | `train_loop` | `ctl.*`, `arith.*`, `reduce.*`, `quant.*` |
| Quantisation scheme (`int8_sym`, `int4_sym_g128`, `int4_affine_g64`) | `tensor_graph` / metadata | `quant.*`, `cast.*` |
| External artefact references (model, tokenizer, dataset) | `data_source` | `io.*`, `resource.*` — a *specification*, never dataset contents |
| Resource budgets, required capabilities, safepoint placement | module `resources` / `capabilities`; `safepoint` region | `resource.*`, `ctl.*` |

### 4.2 Region kinds and module sections

| Region kind | Content rule | Scheduler unit |
|---|---|---|
| `tensor_graph` | Straight-line dataflow; every value has a static type and static shape. | Tensor op group |
| `control_region` | Every loop carries a **mandatory static `bound`** and a budget charge; a region without a bound is a lowering error (`NOVA5xxx`). | Bounded loop unit |
| `train_loop` | Bounded training-step region with declared optimiser, schedule and checkpoint points. | Training step unit |
| `orchestration` | Request-level sequencing: prefill/decode phases, sampling, phase transitions. | Phase unit |
| `data_source` | A specification of an input source — path, format, shape, element type, provenance. Never dataset contents, never embedded bytes. | Source descriptor |
| `safepoint` | Cooperative cancellation and revocation points. | Checkpoint |

An IR module carries, in order, the sections `header`, `meta`, `schema_versions`, `types`, `consts`, `funcs`, `resources`, `externs`, `capabilities`, `debug`, `checksum`. The
`schema_versions` section records the IR schema id (`nova.ir/1`), the request schema id (`nova.request/1`), the allow-list version (ADR-0023) and the schema ids of referenced artefacts.

### 4.3 Provenance records

Every IR op carries a provenance record linking it back to the request field that produced it: `origin` (the request path, e.g. `tensor_graph.ops[3]`, or `derived:<pass-id>` when a pass
rewrote the op), `request_hash` (hash of the canonical request form the module was built from), `module_region` (enclosing region kind and id), and `last_pass` (the last optimisation pass
that modified the op). Provenance lives in the `debug` section; it is advisory, never semantic, is excluded from the semantic checksum, and is ordered by `(origin, last_pass)`. It is what
makes the request → IR → artefact chain auditable (ADR-0024; `SECURITY_MODEL.md` §11).

## 5. Optimisation framework

Three rules bind every pass: **(1)** a pass is not enabled by default until it has a unit test, a differential test against the Semantic Reference within the ADR-0025 tolerance table, and a
recorded before/after measurement under `BENCHMARK_PLAN.md` — a pass without a measurement entry stays experimental and is reported as such; **(2)** no pass may change observable semantics,
and the obligation column states what "unchanged" means per pass; **(3)** the pipeline is runnable with any pass disabled, so a suspected regression is attributable to one pass.

| Pass id | Purpose | Applicability | Expected effect | Correctness obligation | Benchmark |
|---|---|---|---|---|---|
| `OP-CONST` | Constant folding and propagation | Ops with compile-time constant operands | Fewer evaluated ops; smaller `consts` section | Folded values bit-identical to interpreted evaluation | `BM-COMP-PASS-OP-CONST` |
| `OP-DCE` | Dead code elimination | Ops with no live use and no observable effect | Smaller module and artefact | Removed ops are unobservable; effectful ops never removed | `BM-COMP-PASS-OP-DCE` |
| `OP-CSE` | Common-subexpression elimination | Identical op signatures over identical inputs | Fewer duplicated computations | Shared operand sets equivalent; purity preserved | `BM-COMP-PASS-OP-CSE` |
| `OP-SHAPE-SPEC` | Shape and constant specialisation | Ops with statically known shapes and constants | Fewer runtime shape checks; specialised kernels applicable | Shape metadata stays consistent with the type table | `BM-COMP-PASS-OP-SHAPE-SPEC` |
| `OP-LAYOUT` | Layout selection | Tensor ops whose layout is not fixed by the request | Fewer layout conversions; better locality | Layout change semantics-preserving under the layout rules | `BM-COMP-PASS-OP-LAYOUT` |
| `OP-FUSE-EW` | Elementwise fusion | Chains of elementwise ops over matching shapes | Fewer materialised intermediates and allocations | Per-element results within tolerance of the unfused chain | `BM-COMP-PASS-OP-FUSE-EW` |
| `OP-FUSE-OP` | Operator fusion (e.g. matmul + norm + act) | Enumerated operator pairs and sequences | Fewer kernel boundaries; fewer memory round-trips | Fused result within tolerance; reassociation-sensitive pairs excluded unless listed | `BM-COMP-PASS-OP-FUSE-OP` |
| `OP-QUANT-FOLD` | Quantisation-aware folding | Ops over `int8_sym`, `int4_sym_g128`, `int4_affine_g64` tensors | Fewer quantise/dequantise round-trips | **Must not change results beyond the declared tolerance**; scale and zero-point arithmetic exact | `BM-COMP-PASS-OP-QUANT-FOLD` |
| `OP-MEM-PLAN` | Memory planning: arena placement, buffer reuse | Modules with intermediate tensors | Fewer live buffers; lower peak footprint | No buffer reused while still live; no aliasing across declared boundaries | `BM-COMP-PASS-OP-MEM-PLAN` |
| `OP-ALLOC-HOIST` | Allocation hoisting | Allocations with static size and lifetime | Allocations moved out of hot regions | Hoisted allocation does not escape its region | `BM-COMP-PASS-OP-ALLOC-HOIST` |
| `OP-RLOAD` | Redundant-load elimination | Repeated loads of the same unchanged value | Fewer memory reads | Elimination valid only where no intervening op may write the location | `BM-COMP-PASS-OP-RLOAD` |
| `OP-UNROLL` | Loop unrolling within a declared bound | `control_region` loops with a static `bound` | Reduced loop overhead | Unrolling never exceeds the declared bound; trip count unchanged | `BM-COMP-PASS-OP-UNROLL` |
| `OP-DEADREG` | Dead region elimination | Regions with no live outputs and no observable effects | Smaller graph; fewer scheduled units | Effectful or output-producing regions never removed | `BM-COMP-PASS-OP-DEADREG` |
| `OP-DET-ORDER` | Deterministic reduction ordering | Reductions where the deterministic order option is selected | Reproducible numeric results across thread counts | Results independent of thread count under the deterministic order | `BM-COMP-PASS-OP-DET-ORDER` |

The before/after measurement for a pass is a *paired* comparison in one process, on the same input, with the pass enabled and disabled, reported through `BENCHMARK_PLAN.md` §8. Failures are
recorded, not hidden.

## 6. Legalisation and lowering

Legalisation turns region-structured IR into units the scheduler can place:

| From | To | Rule |
|---|---|---|
| `tensor_graph` | Kernel call group or fused native kernel | A tensor op becomes either an engine kernel call with a resolved shape descriptor, or a synthesised kernel when the pattern is allow-listed. |
| `control_region` | Bounded loop unit | The static `bound` is materialised as the trip count; the budget charge attaches to the unit. |
| `train_loop` | Step unit | Optimiser state, gradient accumulation and checkpoint points are resolved. |
| `orchestration` | Phase units | Prefill/decode/sample phases become ordered units with explicit transitions. |
| `data_source` | Source descriptor | The specification is bound to an artefact reference; contents are never embedded. |
| `safepoint` | Checkpoint markers | Emitted where the runtime can poll for cancellation and revocation. |

**Allow-list of fusable patterns for agent-submitted graphs (ADR-0023).** Agent-submitted graphs may be lowered to native code only when they match a versioned, allow-listed pattern:

| Pattern | Description | Fallback if unmatched |
|---|---|---|
| Elementwise chains | Fusable sequences of elementwise ops over matching shapes, each already implemented by the tensor engine | Engine kernels |
| Reductions | Fusable reduction over a stated rank with a stated reduction order | Engine kernels |
| Fixed-shape GEMM | Matmul over statically known shapes satisfying the engine's blocked-layout rules | Engine kernels |

A graph that does not match an allow-listed pattern is **not an error**: it executes through engine kernels, and the execution path is recorded in the result and the event stream. The
allow-list version is recorded in the module's `schema_versions` section and reported by the discovery surface, so an agent can determine in advance which path a submission takes. Pattern
membership is a lookup against the versioned table, expressed in the type lattice and the IR operation vocabulary — never unbounded analysis of a submitted graph. No submission may carry
inline assembly, foreign function references, opaque blobs, or any construct outside the type and effect lattices.

## 7. Native kernel synthesis

Per ADR-0016 the Native Code Generator is project-owned and **phased**: kernel synthesis first, whole-program native backend later and optional.

| Pattern id | Shape | Ops covered | Verification |
|---|---|---|---|
| `KS-EW-01` | Elementwise chain, matching shapes, optionally with quantisation | `arith.*`, `cmp.*`, `select.*`, `act.*`, `quant.*`, `cast.*` | Differential vs `nova-vm`; per-tier equivalence within the quantisation tolerance entry |
| `KS-RED-01` | Reduction, stated rank and order | `reduce.*`, `norm.*` | Differential vs `nova-vm`; reduction-order equivalence |
| `KS-GEMM-01` | Fixed-shape GEMM | `matmul.*` | Differential vs `nova-vm`; blocked-layout equivalence |
| `KS-TRN-01` | Training inner loop | `train_loop` body | Differential vs `nova-vm`; exact for integer optimiser state |

Admission to the catalogue is a reviewable act: each pattern requires a typing rule, a scalar reference implementation, a tolerance entry in the ADR-0025 table and a conformance test.

**ABI constraints.** Generated code must conform to **NOVA ABI v0** and to no other ABI; obtain all services through the runtime interface (`novart`), never through direct syscalls; respect
the declared effects and the session capability manifest; honour the memory budget and charge allocations to it; poll safepoints where the compiler inserts them; never embed a capability
decision of its own; and be dispatched through the execution tiers (Scalar reference, SSE2, AVX2 with FMA, AVX-512 optional future, NEON future) with a mandatory fallback to a correct,
slower tier.

**Verification.** Generated kernels are verified against the Semantic Reference on the same inputs, comparing results, structured errors, observable side effects within declared effects and
emitted events, under the ADR-0025 tolerance table: integer and shape operations are compared exactly, float operations under their declared per-op, per-element-type bound. Tier dispatch is
forced during testing so each tier is exercised on the same input in the same process. A kernel with no tolerance entry is not eligible for the native path.

## 8. Whole-program native backend (optional, later)

The whole-program native backend — general legalisation, instruction selection, register allocation, scheduling and emission — is **not a commitment of this specification**. It would be
pursued only if all of the following hold: **(W1)** measurements show the kernel-synthesis path leaves material performance on the table for the user-visible outcome on the relevant hardware
profiles, evidenced by recorded benchmark runs cited by run id under ADR-0011; **(W2)** the gap is not better closed by extending the pattern catalogue or the engine kernels; **(W3)** the
correctness surface of a general backend is accepted, with a risk assessment covering register allocation and scheduling and a differential-testing plan; **(W4)** a superseding ADR replaces
ADR-0016 phase 2 with a committed phase. Until all four hold, the native path is kernel synthesis only and non-matching graphs execute through engine kernels.

## 9. Reproducibility

Two properties are kept strictly separate: **deterministic semantics** — the same inputs produce the same defined outputs under a fixed configuration (tier, thread count, reduction order);
and **reproducible execution** — the same inputs and the same toolchain version produce byte-identical artefacts. The compiler guarantees the second and does not claim the first across
differing execution tiers.

**Deterministic ordering and canonical writing.** Regions are numbered in construction order and ops within a region in construction order. All name-keyed collections (symbols, types,
constants, functions, resources, capabilities) are emitted in lexicographic order of their canonical names. No iteration order derives from hash maps, pointer values, addresses, timestamps,
locale, environment or thread scheduling. Floating-point literals use a fixed, platform-independent textual form. Provenance records are ordered by `(origin, last_pass)` and excluded from
the semantic checksum. The emitted `.nir` container is written in the canonical form of ADR-0024, with magic bytes `NIR\x01` and a trailing `checksum` section. `meta` and `schema_versions`
record the compiler version, the IR schema id `nova.ir/1`, the request schema id `nova.request/1`, the allow-list version, the ABI version (`NOVA ABI v0`), the target hardware profile id,
the quantisation scheme ids in use, and the toolchain build revision. No absolute path, hostname, user name or wall-clock time appears in a hashed section.

**Claimed:** for a given toolchain version, the same canonical request produces a byte-identical `.nir` container and byte-identical emitted artefacts, and repeated compilation within that
version is byte-identical. **Not claimed:** bit-identical numerical results across different execution tiers, across thread counts under the fast reduction order, or across hardware
profiles; those are governed by the ADR-0025 tolerance table.

## 10. The semantic reference (`nova-vm`)

`nova-vm` is the executable specification of NOVA IR semantics and the differential-testing oracle. It executes **unoptimised** IR modules — the stage-6 form — so a differential comparison
exercises the optimiser as well as the lowering, and it implements the semantics of every IR operation, region kind and effect class directly from the IR specification, in the Scalar
reference tier. It is **not** an absolute guarantee of the native path: it shares substrate (type-table interpretation, shape resolution, operation dispatch) with that path, so a fault in
shared substrate would be invisible to a two-way comparison; cross-backend validation and fuzzing cover that residue (ADR-0025). In differential testing the same module is executed twice —
by `nova-vm` and by the native/kernelled path — and results, structured errors, observable side effects and emitted events are compared under the tolerance table. The corpus must cover every
operation in the IR vocabulary, every supported shape class and every effect class `pure mem io fs net unsafe`.

## 11. Tooling surface

The `nova` driver exposes the project verbs. Every verb emits JSON on stdout with a top-level `schema` field naming one of the registered schema ids; where a payload has no dedicated
registered schema it is carried inside the `nova.request.result/1` envelope.

| Verb | Purpose | JSON output schema id |
|---|---|---|
| `nova check` | Validate a request; report diagnostics without building IR | `nova.error/1` (diagnostic array) |
| `nova build` | Validate, build, optimise and emit artefacts | `nova.request.result/1` (artefact list, hashes, schema versions) |
| `nova ir` | Emit the canonical IR of a request, optionally before or after optimisation | `nova.ir/1` |
| `nova doc` | Emit the discovery document: operations, types, limits, versions, capabilities, allow-list version | `nova.capabilities/1` |
| `nova fmt` | Emit or check the canonical rendering of a request or IR module | `nova.request.result/1` (diff payload) |
| `nova run` | Execute a request through the runtime, or through `nova-vm` in reference mode | `nova.request.result/1` + `nova.events/1` |
| `nova bench` | Run a benchmark case under the protocol of `BENCHMARK_PLAN.md` | `nova.request.result/1` (envelope carrying the §8 result document) |

The compiler is also usable **as a library**: the JSON above is a projection of the library API, not a second implementation, so an Agent Host can call the compiler in-process without
spawning a process or parsing text.

## 12. Compiler API for agents

The in-process API is normative; the CLI is a thin shell over it.

| Entry point | Input | Output | Failure contract |
|---|---|---|---|
| `validate` | A Structured Request value | A validated request handle, or diagnostics | `Result<T, E>` with `E` from the `nova.error/1` space; codes `NOVA0xxx`–`NOVA8xxx` |
| `build_ir` | A validated request handle | An IR module (typed, region-structured, provenance-carrying) | A non-validated input is rejected by construction; there is no runtime error path for unvalidated requests |
| `optimise` | An IR module plus a pass selection | An optimised IR module | Each pass reports its own diagnostics; a failing pass leaves the module unchanged rather than partially applied |
| `inspect` | An IR module or artefact | Canonical rendering, provenance chain, schema versions, checksum | Read-only; never mutates the module |

API obligations: every entry point is **total** — a value or a structured error, never a panic, an abort or an unwrap on malformed input. Errors are values, not strings: each carries a code,
a message and a location (request path, region id, op id) where one exists. The API performs no I/O beyond the caller's declared effects; the compiler itself holds only `pure` and `mem`
effects. The API is deterministic — the same validated request yields the same module bytes — and re-entrant, holding no global mutable state that could couple two sessions.

## 13. Dependency policy

| Rule | Statement |
|---|---|
| D1 | The compiler and runtime core are implemented in **Rust** as the bootstrap language. Rust is the bootstrap implementation language for the toolchain and runtime core **only**. |
| D2 | The language used for the compute engines and hand-written kernels is an **open engineering study** (ADR-0028). The compiler specification must not assume Rust for kernels, and no pass, pattern or artefact format may depend on the kernel implementation language. |
| D3 | Code generation must not depend on an external compiler infrastructure. LLVM, Clang, GCC-as-a-compiler or any other external compiler front or middle end is prohibited in the code-generation path. |
| D4 | The allowed dependency set is small, explicitly allow-listed and pinned: the Rust standard library plus a small number of general-purpose crates (serialisation, hashing, floating-point helpers), each recorded with version, source, checksum and licence. |
| D5 | PyTorch, TensorFlow, llama.cpp, NumPy and comparable frameworks are prohibited in any core path — compiler, runtime, engines or formats. |
| D6 | C, Rust, Python, llama.cpp and PyTorch may appear **only** as build tools, test oracles or comparison baselines; every such use is recorded in the dependency manifest and, where it produces a measurement, in the benchmark artefacts of `BENCHMARK_PLAN.md` §8. |
| D7 | The toolchain builds and runs on the reference machine (Intel Core i5-7200U, AVX2 + FMA, no AVX-512, 16 GB RAM, Nobara Linux 44) with no network access required for a build. |
| D8 | The project licence is Apache-2.0; every dependency must be licence-compatible with it, and each dependency's licence is recorded (`SECURITY_MODEL.md` §10). |

## 14. Open questions

| # | Question | Resolution trigger |
|---|---|---|
| Q1 | Which IR operations belong to each op family, and which are legalisable in the first phase? | The IR schema specification (`nova.ir/1`) |
| Q2 | Which `control_region` loop forms are permitted, and how is the static `bound` expressed per form? | IR schema specification |
| Q3 | Is the canonical serialisation of an IR module a compact binary encoding, a canonical textual form, or both? | Canonical-form specification |
| Q4 | How are `data_source` references bound to artefacts at execution time, and who resolves them? | Model format specification |
| Q5 | Which reductions may use the fast order in agent-submitted graphs, given the reproducibility rules? | Tolerance table (ADR-0025) |

## 15. Conformance requirements

| # | Requirement | Artefact that must exist | Check |
|---|---|---|---|
| C1 | Stages appear in the stated order and each stage is total | Compiler implementation with per-stage entry points | `nova check` on a valid request reaches stage 6 without diagnostics |
| C2 | No invalid request reaches the IR builder | Type-level construction of the builder input | A test asserting the builder rejects a non-validated request at compile time |
| C3 | Diagnostics use the `NOVA0xxx`–`NOVA8xxx` space and the `nova.error/1` schema | Diagnostic catalogue | `grep -rn "NOVA[0-8][0-9][0-9]" spec/` resolves every code to one owning component |
| C4 | Every pass has a unit test, a differential test and a benchmark entry | Pass test suite + `BENCHMARK_PLAN.md` entries | A coverage assertion fails when a pass lacks any of the three |
| C5 | No pass is enabled by default before its before/after measurement is recorded | Pass registry with an enablement state | Registry inspection |
| C6 | Quantisation-aware folding does not exceed the declared tolerance | Tolerance table + conformance test | Differential test against `nova-vm` |
| C7 | Native code is produced only for allow-listed patterns; the fallback is not an error | Allow-list artefact + `tests/codegen/allowlist_match.rs` | Pattern-match and fallback tests |
| C8 | Generated code conforms to NOVA ABI v0 and reaches the runtime only through runtime services | ABI conformance test | ABI test suite |
| C9 | The same request and toolchain version produce byte-identical artefacts | Reproducibility test | `tests/repro/artifact_bytes.rs` |
| C10 | The compiler contains no external compiler infrastructure in the code-generation path | Dependency manifest + build graph | `grep -rniE "\bllvm\b\|\bclang\b" --include="*.md" .` — every hit is a prohibition or a recorded reference |
| C11 | The canonical rendering and canonical form of an IR module agree and round-trip | Canonical-form tests | `tests/canonical/roundtrip.rs`, `tests/canonical/determinism.rs` |
