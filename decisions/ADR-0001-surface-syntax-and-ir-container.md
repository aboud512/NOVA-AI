# ADR-0001 — Surface syntax style and the `.nir` container

| Field | Value |
|---|---|
| **ID** | ADR-0001 |
| **Status** | Partially approved (معتمد جزئياً) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Brace/semicolon surface style ratified by the project lead in the Phase 0 architecture review (2026-11-12); primacy of the textual surface superseded by ADR-0012 and narrowed by ADR-0014. |
| **Scope** | The lexical/syntactic style of the optional NOVA surface language, and the choice of a binary container (`.nir`) as the canonical artifact for the NOVA IR (NIR). |
| **Related** | ADR-0002, ADR-0009, ADR-0012, ADR-0014, ADR-0016 · `SURFACE_LANGUAGE_SPEC.md`, `NOVA_IR_SPEC.md`, `spec/ir/nir-format.md`, `STRUCTURED_REQUEST_SCHEMA.md` |

## 1. Context

NOVA AI is an AI-Native Computing System, not primarily a programming language. The founding brief nevertheless assumed that the system would be driven through a textual NOVA source surface, and two questions were left open by that brief:

1. **What surface syntax style should NOVA use** if a text surface exists at all?
2. **In what form is the IR persisted and exchanged** between the compiler, the runtime, the engines, and the agents that drive them?

After the AI-Native pivot, the authoring contract for NOVA is the **Structured Request** — the typed, versioned document describing intent (model architecture, tensor graph, inference/training configuration) — and the internal central representation is the **NOVA IR (NIR)**: a typed, non-Turing-complete dataflow graph produced by validating and lowering a Structured Request, stored in `.nir` files. This changes the role of a text surface but does not remove the question of how the IR is stored.

A binary container for the IR is required for a concrete reason: an agent-driven system must be able to produce, inspect, diff, hash, and validate a representation *without* re-running a text compiler. Byte-stability, section-level integrity checking, and forward-compatible readers are properties that plain text cannot provide reliably at this scale.

The scope of this ADR is deliberately narrow. It does **not** decide the request schema, the IR graph semantics, the effect system, or the execution pipeline; it decides the surface style and the container.

## 2. Decision

### 2.1 Surface syntax style: brace/semicolon

The optional NOVA surface language uses `{ }` for blocks and `;` as the statement terminator, with the conventional infix expression grammar. Indentation is **never** significant: it is advisory formatting only, and the parser discards all whitespace except where it is required to separate tokens. The style is chosen because it is the most widely represented convention in both human-written and model-generated code, and because a whitespace-insensitive grammar makes canonical formatting a purely syntactic problem.

### 2.2 The `.nir` container is the canonical IR artifact

The NOVA IR (NIR) is persisted in a binary container with magic bytes `NIR\x01`. The container is organised as:

| Part | Content |
|---|---|
| Header | Container magic, container major/minor version, producer version, section table (offset, length, checksum per section) |
| Type section | Named type definitions referenced by the graph |
| Constant section | Constant pool (scalars, shape descriptors) |
| Operation section | Typed operation records with typed operands, explicit memory operations, and effect annotations |
| Metadata section | Lowering provenance: originating request id, schema versions consumed, capability/effect manifest |
| Trailing integrity | Container-level checksum |

Properties of the container:

* **Typed and non-Turing-complete.** The graph has no unbounded-control-flow escape hatch; every node is one of the sanctioned operation forms described in `NOVA_IR_SPEC.md`.
* **Deterministic.** The same NIR graph produced by the same producer version serialises to identical bytes, so the container can be hashed and compared.
* **Forward-compatible.** Readers skip unknown sections and unknown optional fields; they reject an unsupported container major version explicitly. Container-structure violations are reported with error codes in the `NOVA8xxx` (engines/formats) range; graph-level violations are reported in the `NOVA5xxx` (IR/lowering) range.
* **Self-describing.** A reader can determine the types, shapes, and effects of the graph without consulting the tool that produced it.

### 2.3 The text surface is an optional client of the IR model

The textual surface is **no longer the primary authoring path**. Under ADR-0012 the Structured Request is the request contract and the NIR is the central representation; ADR-0014 narrows the surface language accordingly. The surface language is therefore specified as an **optional front end** — one of several possible producers of NIR — that lowers into exactly the same IR model.

Its normative role is therefore threefold and no more: human ergonomics, convenience for agents that prefer to emit or patch text, and a readable projection of an existing graph. The surface language must not be allowed to introduce semantics that the IR cannot express; a construct that cannot be represented in NIR is out of scope for the surface language.

## 3. Alternatives considered

| Alternative | Outcome | Reason |
|---|---|---|
| **Indentation-sensitive syntax** | Rejected | Whitespace sensitivity makes the canonical form harder to compute and to diff, adds a class of errors that are invisible to an automated checker, and offers no advantage to agents that emit structured tokens rather than free-form text. |
| **JSON/TOML-only declarative source** | Rejected | Conflicts with the "programming system" goal: it cannot express parametric computation, control flow over tensor shapes, or reusable definitions without degenerating into an interpreter of a configuration language. It also duplicates the Structured Request, which already occupies the declarative slot. |
| **Keeping the text surface as primary** | Rejected | Directly contradicts the AI-Native pivot. A primary text surface would make the compiler front end the centre of the system, whereas the IR and the request contract are. |
| **Plain-text IR (no container)** | Rejected | No stable hashing, no section-level integrity checking, no forward-compatible readers, and no way to distinguish "unknown construct" from "corrupt file". |
| **LLVM-style bitcode container** | Rejected | Implies an LLVM-compatible toolchain, which the independence goal (no LLVM in any core path) forbids. |

## 4. Rationale

* **One IR, many producers.** The pivot made the IR the centre of gravity. A container format for the IR is therefore a structural requirement, not an optimisation; the surface language becomes just one writer.
* **Agent legibility.** Agents need addresses, types and checksums to reason about a program deterministically. A container with a section table gives an agent a stable map of the artifact before it parses any semantics.
* **Integrity is not optional.** Every NOVA artifact crosses a trust boundary at some point (agent → compiler → runtime → engine). Per-section checksums make corruption a detected condition rather than a silent wrong answer, and the failure mode (reject the file) is the one the runtime must be able to produce.
* **Whitespace-insensitivity is a correctness property, not taste.** It removes an entire category of agent authoring mistakes and makes `nova fmt` a total function over the AST rather than over the whitespace stream.
* **Keeping the surface language at all is cheap.** Since the IR is already the semantic reference, a surface front end that lowers into it costs a parser, not a second compiler.

## 5. Consequences

### 5.1 Positive

* The IR has exactly one canonical on-disk form, so artifact identity is well defined and hashable.
* The surface language and the direct request-to-IR path share one IR builder, so there is a single place where semantics are decided.
* Forward-compatible readers let an older toolchain read a newer container's known sections and skip the rest.
* Corruption and truncation are detectable before execution, which the security model relies on when loading untrusted models and requests.

### 5.2 Costs and negative effects

* A binary format needs a normative spec, a writer, a reader, a canonicalisation rule set, and a fuzzing corpus — the cheapest long-term choice is not free.
* Deterministic serialisation forces a canonical ordering for every section (types, constants, operations, metadata). This constrains the IR design and must be decided before the format is frozen.
* The brace/semicolon style is verbose relative to indentation-based languages, and the surface language is now non-primary, so it will attract less scrutiny than the IR it produces — a documentation risk.
* Agents that reason in text must learn the container to inspect artifacts; the JSON projection (`nova.ir/1`) exists to reduce this cost but is a projection, not the canonical form.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| The surface front end and the direct request-to-IR producer drift apart, producing two "sounds" for the same intent | A single shared IR builder library is mandatory; a future differential suite compares graphs produced by both paths after canonicalisation. |
| The container becomes the de-facto semantics before `NOVA_IR_SPEC.md` is stable | The container stores a graph description only; it must not encode behaviour that the IR spec does not define. The container spec references the IR spec as normative. |
| Canonical ordering rules are changed after artifacts are published | Container major version bumps on any layout change; artifacts record the producer version and the schema versions they depend on (ADR-0009). |
| Unknown-section skipping hides a corrupt-but-readable file | Skipping applies to sections, not to the checksum; a section whose checksum fails is an error, not a skip. |

## 6. Compliance check

Verification is by inspection of the normative documents and by test suites that do not yet exist. No result is claimed here.

1. **Magic bytes and container layout documented:** `grep -n 'NIR' spec/ir/nir-format.md` must locate the container magic, the header/section layout, and the container version fields; `grep -n 'NIR' NOVA_IR_SPEC.md` must locate the statement that the NIR is stored in `.nir` files.
2. **Surface style is whitespace-insensitive:** `SURFACE_LANGUAGE_SPEC.md` must state that whitespace is not significant except in token separation, and must define the canonical formatting rules for `nova fmt`. This is checked by reading that document's lexical section.
3. **Surface language is optional, not primary:** `grep -rn 'optional' SURFACE_LANGUAGE_SPEC.md` and `grep -rn 'Structured Request' SURFACE_LANGUAGE_SPEC.md` must locate the statement that the surface language is an optional producer of the IR and that the Structured Request is the request contract.
4. **Future test suites (not yet written):**
   * `tests/format/nir_container/` — round-trip; unknown-section skip; unsupported-major rejection; checksum-mismatch rejection; truncated-file rejection; byte-identity across two serialisations of the same graph.
   * `tests/surface/` — surface front end and direct request-to-IR producer converge on the same canonical NIR.
   * `tests/format/nir_fuzz/` — malformed containers never panic a reader.

## 7. Status notes

**Partially approved.** The brace/semicolon surface style and the binary `.nir` container are ratified and may be implemented as specified. The *primacy* of the textual surface is not in force: it was superseded by ADR-0012 and narrowed by ADR-0014, and this ADR records the resulting position that the surface language is an optional client of the IR model.

Open items carried forward: the canonical ordering rules for container sections, the precise section partition, and whether the trailing container-level checksum is a separate section or a header field. Any change to the magic bytes, the container version semantics, or the "optional surface" position requires a new ADR rather than an edit to this record.
