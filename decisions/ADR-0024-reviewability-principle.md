# ADR-0024 — Principle R1: every request and every IR graph has a canonical, human-inspectable rendering

| Field | Value |
|---|---|
| **ID** | ADR-0024 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Ratified by the project lead, session of 2026-11-13, by transcription of the session brief (see decisions/README.md §Change log). |
| **Scope** | Every Structured Request and every NOVA IR module has exactly one canonical serialisation and one deterministic, diff-friendly human rendering. |
| **Related** | ADR-0013, ADR-0014, ADR-0021, ADR-0022, ADR-0025, ADR-0029 · `PROJECT_SPEC.md` §5.1 (L2, L8), §6 (N6) · `ARCHITECTURE.md` §3.1, §12 |

## 1. Context

NOVA is an AI-Native Computing System. The primary consumer of its public interface is an AI agent that submits Structured Requests, and the primary auditor of that agent's behaviour is a human reviewing what was actually submitted and what the compiler actually decided.

This creates a requirement that is unusual for a systems project: the contents of a submission must be *readable by a person* without any special tooling expertise, and two submissions that mean the same thing must be *comparable* without running anything.

The existing project mechanisms are close to this but not sufficient on their own:

* `ARCHITECTURE.md` §12 lists tooling verbs that emit JSON, including `nova ir --json` for the IR dump. JSON is machine-readable but is not an ordered, diff-friendly rendering: key order is not semantically meaningful, whitespace is not canonical, and large dumps are hard to read.
* `PROJECT_SPEC.md` §5.1 (L2) requires canonical, deterministic formatting for the optional textual surface language. That covers `.nv`, which ADR-0014 makes optional and which is not the primary interface of an AI-Native Computing System.
* `PROJECT_SPEC.md` §6 (N6) requires deterministic compilation — same input, identical artefact bytes. That constrains the artefact, not its reviewability.

The gap is a single principle covering both the request contract and the IR: the things an agent sends, and the things the compiler produces from them, must each have **one** canonical serialisation and **one** deterministic human rendering. Without it, the structured interface degenerates into an opaque blob — machine-readable, but unauditable, undiffable and unreviewable.

## 2. Decision

**Proposal:** Principle R1 — every Structured Request and every NOVA IR module has exactly one canonical serialisation, and a deterministic rendering for human review.

**1. Exactly one canonical form.** For each artefact class there is exactly one canonical serialisation. A Structured Request has one canonical form. An IR module has one canonical form. "Canonical" means:

* **Total** — every value of the artefact class has a canonical form; nothing is left to a fallback or best-effort path.
* **Deterministic** — the same logical content always produces byte-identical canonical output. No timestamps, no addresses, no hash-order iteration, no locale-dependent formatting, no floating-point formatting that varies with platform.
* **Lossless** — the canonical form round-trips: parsing the canonical form yields a value logically identical to the original, and re-canonicalising it yields the identical bytes.

**2. Exactly one human rendering.** Each artefact class additionally has one deterministic rendering for human review. It is:

* **Ordered** — elements appear in a fixed, specified order (by declaration order for named entities, by a total order on the IR's node identifiers), never in an implementation-dependent order.
* **Stable** — the rendering of a given artefact does not change between runs, between toolchain versions within a schema version, or between machines.
* **Diff-friendly** — a change that does not alter meaning does not alter the rendering; a change that does alter meaning produces a localised diff. This is what makes requests reviewable in version control.

**3. The relationship between the two forms.** The canonical serialisation is the authoritative artefact and the one used for hashing, signing, caching and comparison. The human rendering is a *projection* of it and is never an input to compilation. The two are linked by a rule that the rendering is total: no value that has a canonical form is unrepresentable in the rendering.

**4. Separation from the IR.** The canonical form of a Structured Request is the canonical form of the *request contract*, not of the IR. Rendering a request shows intent — architecture, tensor graph, inference or training configuration — and does not reveal compiler-internal lowering decisions. The canonical form of an IR module is separate and is what the compiler produced. Keeping the two distinct preserves the request/IR separation of ADR-0013 while giving both an auditable form.

**5. Independence of the optional surface.** ADR-0014 makes the textual surface language optional and commits to no EBNF in Phase 0. Principle R1 does not depend on it. The rendering of a request and of an IR module is defined by the request schema and the IR schema respectively, and exists whether or not a textual surface is ever admitted. If a textual surface is later admitted, its canonical formatting is a *third* projection governed by the same principle.

**6. What this enables.**

* **Auditability.** A reviewer can determine exactly what an agent submitted, and exactly what the compiler decided, without trusting the agent's own description of its intent.
* **Diffability.** Requests become reviewable in version control in the way source code is, which supports regression tracking of agent behaviour.
* **Reproducibility.** The byte-identity requirement makes "did anything change?" a byte comparison.
* **Determinism.** Canonical output removes a class of non-determinism from the compiler's observable output, complementing the artefact-byte determinism of `PROJECT_SPEC.md` §6 (N6).

**7. Relationship to the container.** The `.nir` container (magic bytes `NIR\x01`, schema id `nova.ir/1`) is a binary carrier. Its *contents* are governed by ADR-0029; its canonical form — the part of the container that is determined by the module rather than by the container's framing — is the subject of this ADR. Where a container has a textual rendering, it is the rendering of the canonical IR form, not a second IR dialect.

## 3. Alternatives considered

* **No canonical form.** Rejected: no reproducibility, no diffing, no auditing. Output would depend on implementation details, iteration order or platform, and "what was actually executed" would be unanswerable.
* **Multiple interchangeable serialisations.** Rejected: ambiguity about what was actually executed. If two encodings are both "the" request, then the hash of a request is not the hash of the thing that ran, and cached or signed artefacts become meaningless.
* **Canonicalisation only in JSON.** Rejected: JSON's object model has no canonical key order, and the resulting instability is precisely the diffability problem this principle exists to solve. JSON remains an interchange format for the tool surface (`nova check --json` and friends); it is not the canonical form.
* **Reusing the optional textual surface as the canonical form.** Rejected: ADR-0014 keeps the surface optional and uncommitted, so a principle that depends on it would leave the auditability guarantee conditional on a future decision.
* **Canonicalising the request only, leaving the IR opaque.** Rejected: the compiler's decisions are exactly what a reviewer needs to see. "What did NOVA actually do with this request?" must have a textual answer, not just a binary artefact.
* **Canonicalisation as a best-effort post-processing step.** Rejected: best-effort canonicalisation is not canonicalisation. If a value can fail to render, the guarantee is absent exactly where the input is unusual.

## 4. Rationale

The argument for R1 is not aesthetic. It is that an AI-Native Computing System is audited differently from a conventional one. In a conventional system, the source code is the artefact of record: a human reads it, reviews the diff, and trusts the compiler to mean roughly what it says. In an AI-Native Computing System, the *submission* is machine-generated and the *intent* lives in the model that produced it, which is outside NOVA (ADR-0026). The only artefacts that exist inside the project are the request and the IR.

That makes the request and the IR the review surface, and it makes their stability a correctness property rather than a convenience. If a submission's canonical form is not byte-stable, then a reviewer cannot tell a benign reformatting from a semantic change, and every audit becomes an act of trust. Byte-stability converts that trust into a comparison.

R1 also does structural work in the system. Because the rendering is ordered and diff-friendly, the *same* mechanism supports the Optimizer's pass-level review, the compiler's before/after inspection, and the regression corpus for agent behaviour. And because the canonical form is total and lossless, the canonical form can serve as the hash input for caching and the comparison basis for the reproducibility tests of ADR-0025 — a single artefact serves as both the machine contract and the human document.

Finally, R1 keeps the project honest about what it is. A structured interface whose payload is unreadable is a claim of machine-readability in place of a design. R1 requires the payload to be a document.

## 5. Consequences

### 5.1 Positive

* Agent submissions and compiler decisions become reviewable by a person without special tooling.
* Requests become diffable, so agent behaviour can be tracked over time and regressions can be pinpointed.
* "Same content" becomes a decidable question, which is the basis of caching, hashing and reproducibility testing.
* The canonical form removes non-determinism from the compiler's observable output.
* The rendering and the canonical form are two views of one artefact, so they cannot diverge in meaning — only in presentation.
* The principle is independent of the optional textual surface, so it holds regardless of ADR-0014's outcome.

### 5.2 Costs and negative effects

* Every change to the request schema or the IR schema now has two observable consequences: a canonical-form change and a rendering change, and both need a schema version bump or an explicit compatibility rule.
* Canonicalisation must be specified for every construct in both schemas, including the awkward ones — every new field type implies a canonicalisation rule, and "we'll add it later" would break the guarantee.
* A canonical form is a stability commitment. Changing it is expensive, so schema evolution must be conservative.
* Maintaining the rendering requires discipline: any change that introduces an unordered collection into a schema silently breaks diff-friendliness unless the canonicalisation rule pins the order.
* The canonical form becomes a de facto specification of the request contract, which means it must be documented as such and kept in step with the JSON schema.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| Drift between the canonical form and the schema, where a field is added without a canonicalisation rule. | The canonicalisation specification is written per field; a conformance test enumerates schema fields and asserts each has a rule, so an unruled field fails the suite rather than being silently non-canonical. |
| The rendering is not actually diff-friendly because an unordered collection slipped in. | The rendering rule pins a total order on every collection; the diff-friendliness property is asserted by a test that reorders the input and requires identical rendering. |
| The canonical form is mistaken for the IR, or the IR for the request. | The two canonical forms are separately versioned and separately named; the request canonical form never exposes compiler-internal lowering decisions, and the IR canonical form is only produced by the Compiler. |
| The rendering becomes a second specification that drifts from the canonical form. | The rendering is defined as a projection of the canonical form with no independent semantics; a projection test asserts the rendering can be recomputed from the canonical form alone. |
| "Canonical" is interpreted as "whatever the current implementation emits". | The canonicalisation rules are written in the specification, not derived from the implementation; the canonical output is checked against a stable expected form in the corpus. |

## 6. Compliance check

* **Artefact check:** the request schema specification and the IR schema specification must each contain a section defining the canonical form and the human rendering for their artefact class. Verify with `grep -rn "canonical" spec/` — the term must appear in the schema specifications, not only in the tool documentation.
* **Ordering check:** `grep -rn "order" spec/ir/` — every collection-bearing field in the IR schema must name the total order used by the canonical form and the rendering.
* **Schema check:** `grep -rn "nova.request/1\|nova.ir/1" spec/` — both schema ids must exist and each must be pinned to a schema version that includes the canonicalisation rules.
* **Future test suite:** `tests/canonical/roundtrip.rs` — for each artefact class, canonicalise → parse → canonicalise and assert byte-identity, and assert that the parsed value is logically identical to the original.
* **Future test suite:** `tests/canonical/determinism.rs` — asserts that repeated canonicalisation of the same logical content yields byte-identical output, including across repeated runs and across a reordered construction of the same content.
* **Future test suite:** `tests/canonical/diff_friendly.rs` — asserts that permuting the order of logically unordered input produces identical canonical output and identical rendering, and that a single-field change produces a localised diff.
* **Future test suite:** `tests/canonical/coverage.rs` — enumerates the fields of the request schema and the IR schema and asserts that each has a canonicalisation rule; an unruled field fails the suite.
* **Negative check:** `grep -rn "timestamp\|random\|uuid\|pointer\|address" spec/` must find no canonicalisation rule or rendering rule that depends on a non-deterministic value.

## 7. Status notes

Approved. This ADR records an approved principle; it does not assert that a canonical form, a rendering or a conformance suite exists, and it claims no reproducibility property of any implementation. The phrase "byte-identical" appears throughout as the *requirement* placed on the canonical form, never as an observed property.

The principle was recommended by the architecture review of 2026-11-13 and ratified by the project lead in the session of 2026-11-13. It interacts with ADR-0029, which fixes the contents of the `.nir` container: a container whose contents are not canonical is not reviewable, and the canonicalisation rules must therefore cover the container's contents as well as its framing. It also underpins the reproducibility pillar of ADR-0025 and the reviewability guarantees claimed by ADR-0022 and ADR-0023. If a future requirement makes a canonical form impossible to keep — for example an artefact that genuinely requires a non-deterministic field — that artefact must be declared non-canonical and excluded by name, rather than allowed to weaken the principle silently.
