# SURFACE_LANGUAGE_SPEC — NOVA AI

**Document ID:** NOVA-SURF-001
**Version:** 0.1 (Phase 0)
**Status:** Ratified — project lead, 2026-11-14. *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)*
**Date:** 2026-11-13
**Depends on:** `PROJECT_SPEC.md`, `ARCHITECTURE.md`, ADR-0012, ADR-0013, ADR-0014
**Related ADRs:** ADR-0004, ADR-0012, ADR-0013, ADR-0014, ADR-0017, ADR-0019, ADR-0021, ADR-0024

> Phase 0 is documentation-only. This document specifies **requirements**, not syntax: it defines no
> grammar, no EBNF artefact and no concrete syntax, and it commits to none. It asserts no measured
> performance and no proven capability.

---

## 1. Purpose and scope

The **NOVA Surface Language** is the optional textual surface of NOVA AI, specified here at the
**requirement level only**; its source files carry the extension `.nv`. It exists for **debugging**,
**testing**, **expressing expectations**, and — later and optionally — **self-hosting** (ADR-0017).

**NOVA must be fully usable without the surface language.** Every capability the project claims —
session management, capability discovery, request submission, cancellation, event streaming,
capability grants and revocation, model execution and training — must be reachable without reading
or writing a `.nv` file. The surface language must never be the only way to express a request,
configure an engine, inspect a result or write a test.

Three contracts remain distinct, and the surface language touches none authoritatively: the **NOVA
Agent Interface** is the public interface for agents; the **Structured Request** (`nova.request/1`)
is the public request contract; the **NOVA IR** is the internal representation produced by validating
and lowering a request.

## 2. Non-binding status

**No syntax is committed in Phase 0.** No grammar is authored, none is published as normative, and
no tooling is specified against a concrete syntax. Lexical and syntactic questions are left open
deliberately: once a grammar exists and is referenced by the document map, the surface's shape is
effectively frozen. The grammar artefact is **deferred to a later phase**: the reserved path is
`spec/grammar/nova.ebnf`, and it is recorded as deferred in the document manifest:

| Artefact | Path | Status in Phase 0 |
|---|---|---|
| Machine-readable grammar | `spec/grammar/nova.ebnf` | **Deferred** — a reserved path, not a present, normative or pending-within-Phase-0 deliverable. |
| Tooling (formatter, linter, inspector) | `nova fmt`, `nova check`, `nova ir` (verbs of the `nova` driver) | **Deferred** — requirement-level obligations only (§9). |

Deferring the artefact does not defer the requirements, which bind any future grammar and any future
implementation. Any future grammar must:

* be produced with a **machine-readable EBNF artefact**, versioned with the surface language and not
  with the IR schema or the request schema;
* ship with a **canonical formatter**, so the surface has one canonical rendering and generated
  source can be diffed (ADR-0024);
* be accompanied by an ADR that supersedes the deferral recorded here, and be authored without
  weakening any requirement in §3, §4, §5, §6 or §7.

## 3. Functional requirements

ADR-0014 records SL-1..SL-5 for the surface language. This document restates them and adds two
further requirement-level items, SL-6 and SL-7, which are proposed here and are subject to
ratification.

| ID | Requirement | Serves |
|---|---|---|
| SL-1 | The surface language must be able to author and debug NOVA computations. | A human-readable form of the same intent the agent submitted. |
| SL-2 | The surface language must be able to express assertions about observable results. | Expectations a reviewer can read and a harness can execute. |
| SL-3 | The surface language must be able to express human-readable expected outputs. | A fixture documenting what "correct" looks like without a machine-only representation. |
| SL-4 | The surface language must support the production of regression fixtures. | Stable, reviewable artefacts that can be diffed across versions. |
| SL-5 | The surface language must lower into the same NOVA IR as the Structured Request path, through the same validation path. | One execution semantics, one validation path, one canonical representation (ADR-0013). |
| SL-6 | The surface language must be able to express the same computation as a Structured Request without loss of meaning. | Interoperability (§8); no second semantics. |
| SL-7 | Diagnostics from the surface language must be actionable for both human readers and agents. | The machine-readable contract the primary consumer depends on (ADR-0012). |

Two properties are implied: **one execution path** — both forms reach the engine by the same route —
and **no second type theory**, since the surface projects onto the shared lattice of ADR-0021.

## 4. Relationship to the type system and effects

The surface language must project onto the **same shared type lattice** and **effect set** as the
Structured Request schema and the NOVA IR (ADR-0021).

* **Types.** The lattice's constructors are `tensor<T,D>`, `model`, `tokenizer`, `dataset`,
  `buffer`, `Result<T,E>` and `Option<T>`; a value admitted by the surface has the type it would
  have through the request path.
* **Shape.** Rank is part of the type. A dynamically shaped tensor is not a member of the lattice;
  it is expressed as `buffer` plus an explicit shape descriptor.
* **Effects.** The effect set is `pure mem io fs net unsafe`. The effect of a construct is checked
  against the caller's capability manifest at compile time and enforced at runtime against the
  granted manifest, exactly as for a Structured Request.
* **Projection.** The mapping into the shared lattice must be **total** (every well-formed surface
  value has an image) and **checked** (failures are `NOVA2xxx` diagnostics, not internal errors).

A program written in the surface language must therefore be expressible as a Structured Request,
and the two must produce the same IR.

## 5. Relationship to the IR

A surface program is lowered into the **same NOVA IR** as a Structured Request. There is no
alternative representation and no separate execution semantics.

* The same **validation** applies: type, shape, effect and capability checks, with the same
  `NOVA2xxx` and `NOVA3xxx` categories.
* The same **capability model** applies: the granted effect set is the same envelope for both paths.
* The same **budget model** applies: memory budgeting, memory-pressure management and safe failure
  with a structured `OutOfBudget` error.
* The same **IR constraints** apply: the IR is typed and non-Turing-complete, every
  `control_region` carries a static `bound` and a budget charge, and every loop is bounded — the
  surface must not express an unbounded computation.
* Agents may not author `.nir` containers (ADR-0013); the surface is a source form only.

## 6. Ownership and memory model expectations

The surface language must offer **explicit, deterministic resource management** (ADR-0004).

* Memory is linear and explicitly managed: a surface program states what it allocates, releases and
  keeps alive.
* Allocation is charged to a budget before it happens, and a refusal is a structured
  `OutOfBudget` error, never an abort and never a silent over-commitment.
* The peak footprint of a surface program must be derivable from the program as for a request; a
  surface program must not be able to hide allocation from the accounting.
* **A garbage-collected dialect is explicitly out of scope.** It is not a dialect of this language,
  not a hidden mode, and not a deferred feature of this document; a collected variant, if ever
  proposed, must be a separate profile with its own specification and decision record.

## 7. Error model expectations

* Errors are **structured** and carry **stable codes** in the `NOVA0xxx`–`NOVA8xxx` space
  (`NOVA0xxx` lex/syntax, `NOVA1xxx` names/modules, `NOVA2xxx` types/schemas, `NOVA3xxx`
  effects/capabilities, `NOVA4xxx` ownership/memory/budgets, `NOVA5xxx` IR/lowering, `NOVA6xxx`
  backend/codegen, `NOVA7xxx` runtime, `NOVA8xxx` engines/formats).
* **No panic crosses a frame.** A runtime fault becomes a deterministic error value that unwinds to
  the top-level handler; a catastrophic runtime fault aborts with a structured report, never a
  silent corruption.
* Diagnostics are machine-readable: stable code, severity, location, human and machine message, and
  candidate fixes.
* The same error contract applies to both paths, so an agent sees one error model regardless of how
  the computation was expressed.

## 8. Interoperability requirements

A surface program and a Structured Request that express the same computation must be **differentially
testable against one another**. This implies:

* a defined equivalence: the two lower into the same IR module, modulo recorded normalisation;
* the ability to execute both and compare results under the declared per-operation tolerances, with
  the Semantic Reference (`nova-vm`) as the oracle;
* the ability to compare failures and events, not only return values, and a corpus of paired
  artefacts kept under the same review discipline as the request corpus.

This keeps the optional surface from becoming a second, divergent implementation of the semantics.

## 9. Tooling expectations

The surface language is expected to live in the same toolchain as the rest of NOVA, with the `nova`
driver as the entry point. The expectations below are requirement-level; the concrete verb names and
output shapes are deferred with the grammar.

* **Formatter.** A canonical, deterministic formatter producing one canonical rendering, so that
  generated source can be diffed and reviewed (SL-5, ADR-0024).
* **Linter and inspector.** A check verb reporting diagnostics in the same structured form as the
  rest of the toolchain, and a way to inspect the NOVA IR a surface program lowers into.
* **JSON-emitting diagnostic interface.** All tooling output is machine-readable and
  schema-versioned, continuous with the existing tooling surface, so an agent can rely on it.
* **Interoperability with the runtime.** `novart` remains the runtime for surface-derived artefacts;
  the surface language introduces no second runtime.

## 10. What the language must NOT do

* It must **not become a requirement for using NOVA**; no mandatory path may depend on it.
* It must **not introduce hidden nondeterminism**. Anything whose result depends on time, entropy,
  environment or scheduling must be declared as an effect and, where it affects results, seeded.
* It must **not bypass the capability model**; effects, grants and revocations behave as for the
  request path.
* It must **not become a second execution path** around validation, lowering or budgeting (§5), nor
  a second type system (§4), nor re-introduce a garbage collector (§6).
* It must **not carry an unreviewable grammar commitment** — the grammar is deferred (§2), and one
  appearing without a superseding ADR is out of process.

## 11. Open questions

* **When to commit the grammar.** What evidence must exist first, and which phase gate, if any,
  will justify the investment.
* **Whether a scripting dialect is needed for glue code.** A restricted form for harnesses and
  fixtures is attractive, but a second dialect is a second surface to validate and version.
* **Whether the language should be able to express the compiler.** The self-hosting option
  (ADR-0017) requires it, but only after the surface has proved it can express the computations it
  is for; the proof, not the ambition, is the gate.
* **Whether SL-6 and SL-7 are ratified as stated**, and whether the requirement set needs further
  items, for example on profiling or on resource accounting.

## 12. Conformance requirements

A future implementation may declare the surface language **usable** only when it demonstrates all of
the following; each item names the artefact that would carry the evidence.

| ID | Requirement | Evidence |
|---|---|---|
| CR-L1 | A surface program and the equivalent Structured Request lower into the same IR module, pass through the same validation, capability and budget path, and produce equal results under the declared tolerances. | `tests/surface/equivalence.rs` |
| CR-L2 | The surface language rejects an unbounded loop and any other construct that would make the IR Turing-complete, and projects onto the shared type lattice without admitting a type the lattice does not contain. | `tests/surface/boundedness.rs` |
| CR-L3 | No diagnostic from the surface path lacks a stable code in the `NOVA0xxx`–`NOVA8xxx` space, and no panic crosses a surface frame. | `tests/surface/error_model.rs` |
| CR-L4 | A grammar exists as a machine-readable EBNF artefact, with a canonical formatter, and is recorded in the manifest as present. | Inspection of `spec/grammar/nova.ebnf` plus `tests/surface/format_roundtrip.rs` |
| CR-L5 | The system is fully usable with the surface language absent or disabled. | `tests/surface/core_without_surface.rs` |
