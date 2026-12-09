# ADR-0013 — NOVA IR as the central representation and contract

| Field | Value |
|---|---|
| **ID** | ADR-0013 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Ratified by the project lead (2026-11-12, selection D-02) and by the pivot directive (2026-11-13). |
| **Scope** | The NOVA IR is the single canonical internal representation; the `.nir` container is its serialised form and its schema is published and inspectable. |
| **Related** | ADR-0012, ADR-0014, ADR-0016, ADR-0019, ADR-0024, ADR-0029 · `spec/ir/nir-format.md` · `ARCHITECTURE.md` §4 |

## 1. Context

A computing system for AI agents has to answer three distinct questions: what did the agent
ask for, what will actually be executed, and how do we know the two correspond? The original
NOVA AI design had a layered internal pipeline — a typed AST, a high-level IR, an optimised
IR, a low-level IR — with a binary container (`.nir`) as the on-disk representation of that
pipeline's output. That layering is sound as an implementation strategy, but it left the
question of the *central contract* unresolved: the request a user or agent submits was not
the same thing as the thing that got executed, and nothing in the design made the latter
inspectable by the former.

After the pivot (ADR-0012), the agent-facing product is the Structured Request, and the agent
interface is the public surface. If the system is to be trustworthy to a machine consumer, the
artefact that determines execution must be a first-class, defined, versioned, inspectable
object — not an internal intermediate that only the compiler understands.

At the same time, the project must not create a second, unauthorised path into the execution
engine. If an agent could emit `.nir` binaries directly, the entire validation, type-checking,
effect-checking and budget-accounting story would become advisory, and the capability model
that protects the host would be bypassable by construction.

## 2. Decision

1. **The NOVA IR (NIR) is the single canonical internal representation.** It is a typed,
   validated, optimisable, executable description of a computation. There is exactly one such
   representation in the system; any other representation (AST, low-level IR, machine code) is
   a derived form that exists only inside a compiler stage.

2. **The pipeline is: Structured Request → validation → NOVA IR.** A Structured Request is the
   request contract — a typed, versioned document describing intent (model architecture, tensor
   graph, inference or training configuration). It is *not* the IR and is not executed
   directly. Validation of the request, and the lowering of the request into the IR, are the
   only ways to produce an IR.

3. **The Optimizer and the Runtime consume the IR.** The Optimizer rewrites the IR; the
   Runtime executes it. The IR is therefore the interface between every producer and every
   consumer of executable meaning in the system.

4. **The `.nir` container is the serialised form of the IR.** The container carries the magic
   bytes `NIR\x01` and is versioned independently of the request schema (`nova.request/1`) and
   of the IR schema (`nova.ir/1`). The IR schema identifier `nova.ir/1` is the normative
   reference for the container's contents.

5. **The IR schema is published in a read-only, inspectable form.** The schema and a
   human-readable rendering of any IR artefact must be obtainable by an agent or a human
   without access to compiler internals, so that what was actually built can be audited.
   This implements principle R1 as recorded in ADR-0024.

6. **Agents may not author `.nir` binaries directly.** All IR enters the system through
   validation and lowering of a Structured Request. The container format is a *serialisation*
   contract for the compiler's output, not an authoring format for consumers.

7. **Publication is not authorship.** Publishing the schema allows inspection, diffing,
   reproducibility checks and differential testing against the Semantic Reference. It does not
   create an obligation to accept externally produced containers as a supported input path; that
   question, if it is ever opened, requires a separate ADR.

## 3. Alternatives considered

| Alternative | Why rejected |
|---|---|
| Keep the IR purely internal and unpublished | Blocks auditing and reproducibility. An agent that cannot see the IR cannot verify what the system did with its request, and neither can a human reviewer. It also makes the differential-testing story depend on undocumented internal shapes. |
| Make the Structured Request itself the execution format | There is no place for optimisation, lowering or provenance. The request describes intent; executing it directly would mean the requester is responsible for every lower-level decision, which defeats the Optimizer and the engine layer. |
| Keep several equivalent representations with no canonical one | Optimiser passes, backend and runtime would each have to agree on which of several sources of truth is authoritative; divergence becomes a class of bug rather than an error. |
| Let agents emit `.nir` directly as a convenience path | Bypasses validation, type checking, effect checking and budget accounting by construction. The capability model stops being enforceable, and a malformed or hostile container becomes a host-compromise vector. |
| Publish the IR as a read-write authoring format | Combines the benefits of inspection with the costs of a public commitment to accept untrusted input, and would require a hardening and hardening-review programme for a format whose purpose is output. |
| Use the low-level IR as the canonical form | The low-level IR is target-shaped and post-legalisation; it is unsuitable as a stable cross-target contract and discards the tensor-level structure the engines operate on. |

## 4. Rationale

The central representation is the point where an intent stops being an intention and becomes a
plan. Everything that can go wrong with a computing system that serves machine consumers
concentrates around that transition: the request may be ill-formed, under-specified, or
inconsistent with the declared effects and budgets; the lowering may be wrong; the optimiser
may change meaning; the runtime may execute something other than what was validated.

Making the IR canonical and published converts that transition from an internal detail into a
contract that can be checked. An agent can submit a Structured Request, then inspect the IR,
the optimiser's changes and the final container, and reason about what happened. A reviewer can
do the same. This is the property that makes an AI-native system auditable: the machine that
composed the request and the human that reviews the result can refer to the same artefact.

It also concentrates responsibility. Because there is exactly one representation, every
guarantee — type soundness, effect discipline, budget accounting, determinism — has a single
place where it is established, and the validator becomes the gate. That is what makes rule 6
possible: if the only route to IR is validation, then "all executed code was validated" is a
structural fact rather than a convention.

Rule 6 is equally load-bearing for the security model. NOVA's capability boundary is the
effect system plus runtime enforcement against a granted capability set. If a consumer could
supply a container that bypassed the request contract, the boundary would hold only against
cooperative callers. The design therefore treats the container as compiler output: consumable,
inspectable, verifiable, but not writable by the consumer.

Publishing the schema (rule 5) is what turns the container from an opaque blob into an
auditable artefact. It is a strictly weaker commitment than accepting untrusted containers,
and it costs little: the schema already has to be written to specify the format, and the
schema identifier `nova.ir/1` plus the `NIR\x01` magic make the versioning story concrete.

## 5. Consequences

### 5.1 Positive

* A single point of truth for executable meaning simplifies the architecture: every guarantee
  about semantics, effects and budgets attaches to one artefact.
* The system becomes auditable by its primary consumer — an agent can inspect exactly what was
  built, which is a prerequisite for the agent interface to be trusted rather than merely
  usable.
* Reproducibility and differential testing become tractable: the Semantic Reference executes the
  IR directly, and the native path executes the optimised form of it, so the comparison has a
  well-defined subject.
* The `.nir` container becomes a stable artefact for caching, distribution and archival, with
  an independent version line from the request schema and from the language.
* Validation cannot be bypassed, which preserves the capability model and the security
  boundary by construction rather than by policy.

### 5.2 Costs and negative effects

* The IR schema becomes a published surface: it must be versioned carefully, documented, and
  kept compatible, and this is a permanent maintenance obligation.
* Every change to the IR (new opcodes, new region kinds, new metadata) ripples into the
  schema, the container format, the optimiser, the backend and the reference interpreter.
* Publishing the schema exposes implementation detail, which makes some future optimisations
  harder (an internal representation that is publicly specified cannot be changed freely) and
  requires a policy on what may be specified at all.
* Forbidding direct container authoring removes a plausible convenience path for advanced
  agents and for tooling that wants to cache or replay artefacts; such tooling must go through
  the request path or be given an explicitly separate, validated import path in a future ADR.
* A canonical representation concentrates risk: a defect in the validation or lowering path
  affects everything downstream, which raises the required test discipline.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| The published schema is changed casually, breaking cached artefacts and external tooling. | The IR schema has its own version line (`nova.ir/1`), independent of the request schema and of the ABI; changes require a version increment and a compatibility rule. |
| An agent bypasses validation by supplying a container. | Rule 6 forbids it, and the loader must accept only container provenance produced by the project's own compiler; any future import path requires a separate ADR with an explicit validation contract. |
| The IR grows into a dumping ground for everything the compiler knows. | The IR carries only what execution requires, plus the self-describing metadata needed to analyse and validate it (ADR-0029); everything else belongs in the request, the module system or the compiler's internal notes. |
| Optimisation quietly changes meaning. | The Optimizer's output is still IR and is still validated; the Semantic Reference executes the unoptimised form, giving differential testing a well-defined comparison (ADR-0016, ADR-0025). |
| The container is assumed to be a stable interchange format for third parties. | Rule 7 explicitly declines that commitment; documentation must describe the container as compiler output with a published schema. |
| Schema publication leaks internals that should be free to change. | The schema is published in a read-only, inspectable *form*; the internal encoding of compiler scratch data remains internal and is not part of the schema. |

## 6. Compliance check

Verification is by document and artefact inspection, executed as the following procedures
(not recorded outcomes):

1. **Single canonical representation.** Confirm that the architecture describes one IR and
   that all other representations are explicitly derived. Procedure: inspect `ARCHITECTURE.md`
   §4 and the layer map; confirm that the request is described as being lowered into the IR
   rather than executed.
2. **Container identity.** Confirm that the `.nir` container, the magic bytes `NIR\x01` and the
   schema identifier `nova.ir/1` are stated consistently.
   Procedure: `grep -rn "NIR\\\\x01" --include="*.md" .` and
   `grep -rn "nova.ir/1" --include="*.md" .`.
3. **Schema is published and inspectable.** Confirm that a read-only rendering path for the IR
   schema is specified. Procedure: inspect `spec/ir/nir-format.md` and the tooling surface
   described in `ARCHITECTURE.md` §12 (`nova ir --json`).
4. **No direct authoring path.** Confirm that no component accepts a container as an
   agent-supplied input. Procedure: inspect the loader contract in `RUNTIME_SPEC.md` and the
   agent interface ADR (ADR-0015) for any container-import operation; any such operation must
   be shown to validate the artefact rather than trust it.
5. **Agent-facing inspection exists.** Confirm that an agent can obtain the IR of a submitted
   request. Procedure: inspect the request submission path for a request-id → IR inspection
   operation, and the event schema `nova.events/1` for an IR-emission event.
6. **Future automated check.** A future conformance suite (working name `tests/ir/schema.rs`)
   is expected to assert that every IR node type in the implementation is covered by the
   published schema, and that a container whose header does not match `NIR\x01` plus the
   declared schema version is rejected.

## 7. Status notes

* **Approved in full.** Ratified by the project lead (2026-11-12, selection D-02) and
  reinforced by the pivot directive (2026-11-13).
* **Relationship to ADR-0012.** This ADR is the direct consequence of promoting the IR from
  intermediate artefact to central contract. It is the parent of ADR-0019, which fixes the
  *shape* of that IR (typed, non-Turing-complete dataflow graph with bounded control regions).
* **Relationship to ADR-0024.** The publication requirement implements principle R1 (audit what
  was actually built) as defined in ADR-0024.
* **Relationship to ADR-0029.** The self-describing metadata carried by the IR — schema
  versions, type table, resource declarations — is specified in ADR-0029. That metadata is what
  makes a container analysable and validatable without the original request.
* **Not decided here.** The concrete opcode set, the region kinds and their encodings, the
  optimiser pass set and the exact container layout are specified in `spec/ir/nir-format.md`
  and in the compiler and runtime specifications.
* **Evidence discipline.** This ADR makes no performance or capability claim. The IR's
  execution characteristics are subject to the measurement discipline of ADR-0011.
