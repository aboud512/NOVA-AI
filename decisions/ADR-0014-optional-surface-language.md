# ADR-0014 — The textual surface language is optional; no EBNF commitment in Phase 0

| Field | Value |
|---|---|
| **ID** | ADR-0014 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Ratified by the project lead (2026-11-12, selection D-04) and the pivot directive (2026-11-13). |
| **Scope** | The NOVA Surface Language is an optional component; Phase 0 specifies requirements only and defers any grammar artefact. |
| **Related** | ADR-0012, ADR-0013, ADR-0017, ADR-0020 · `spec/grammar/nova.ebnf` (deferred) · `LANGUAGE_SPEC.md` · `README.md` §3 |

## 1. Context

`PROJECT_SPEC.md` §5.1 lists L1 — "Formal, machine-readable grammar (EBNF)" — as a *Must*
requirement of the language, and `README.md` §3 lists `spec/grammar/nova.ebnf` as the
"normative source of truth for the syntax". Under the pre-pivot framing, this was coherent:
the language was the product, a formal grammar was a core deliverable, and producing an EBNF
grammar was a defining milestone of Phase 0/Phase 1.

After the pivot (ADR-0012), the textual language is an optional surface used for debugging,
testing and expressing expectations. The agent interface is the primary way to use NOVA AI.

A formal grammar, however, is not a cheap artefact to change. Once `nova.ebnf` exists, is
referenced by the document map, and is described as the normative source of truth for the
syntax, the surface's shape is effectively frozen: every later change to the syntax becomes a
grammar change with downstream effects on the parser, the formatter, the tooling output
schemas and any external consumer of the grammar. Committing to a grammar for a surface whose
purpose is now secondary converts a cheap option into an expensive obligation.

The question this ADR answers is narrow: does NOVA AI commit to a grammar in Phase 0, and what
exactly does Phase 0 owe the surface language if it does not?

## 2. Decision

1. **The textual language is an optional component of NOVA AI.** It is referred to as the
   **NOVA Surface Language**. It is not required by, and not a prerequisite of, the NOVA Agent
   Interface, the Structured Request path, the NOVA IR, the Optimizer, the Native Code
   Generator or the Runtime.

2. **The system must be fully usable without the surface language.** Every capability the
   project claims — local model execution, from-scratch training, session management, request
   submission, cancellation, event streaming, capability grants — must be reachable without
   reading or writing a `.nv` file. The surface language must never be the only way to express
   a request, configure an engine, inspect a result or write a regression test.

3. **Phase 0 specifies the surface language at the requirement level only.** The requirements
   are:

   | # | Requirement (Phase 0) | Purpose it serves |
   |---|---|---|
   | SL-1 | The surface language must be able to author and debug NOVA computations. | Debugging: a human-readable form of the same intent the agent submitted. |
   | SL-2 | The surface language must be able to express assertions about observable results. | Testing: expectations stated in a form a reviewer can read and a harness can execute. |
   | SL-3 | The surface language must be able to express human-readable expected outputs. | Expressiveness: a fixture that documents what "correct" looks like without reference to a machine-only representation. |
   | SL-4 | The surface language must support the production of regression fixtures. | Testing: stable, reviewable artefacts that can be diffed across versions. |
   | SL-5 | The surface language must lower into the same NOVA IR as the Structured Request path. | Consistency: one execution semantics, one validation path, one canonical representation (ADR-0013). |

4. **No grammar or EBNF artefact is committed in Phase 0.** No EBNF file is authored, no
   grammar is published as normative, and no tooling is specified against a concrete grammar
   surface. Lexical and syntactic questions are left open deliberately.

5. **`spec/grammar/nova.ebnf` is deferred to a later phase.** The artefact path is reserved
   and referenced as deferred, and it is recorded as deferred in the document manifest (the
   document map in `README.md` §3 and the corresponding index) so that no reader treats it as
   present, normative or pending within Phase 0.

6. **The requirement list above survives deferral.** Deferring the grammar defers the
   *artefact*, not the requirements. A later phase may still produce a grammar; it must
   satisfy SL-1..SL-5.

7. **The optional status does not mean "never".** The surface language remains a supported
   component with a defined purpose. Where a phase gate depends on it, that phase must
   justify the investment explicitly (ADR-0011 §2.2 and §5.3).

## 3. Alternatives considered

| Alternative | Why rejected |
|---|---|
| Commit to a full grammar now (author and publish `nova.ebnf` in Phase 0) | Premature commitment to a surface whose purpose is now secondary. A grammar freezes the syntax of the least strategic component of the system, at the exact moment the project's priorities have just been re-baselined. |
| Keep the grammar as a Must requirement (status quo) | Contradicts the pivot: it would keep a secondary surface on the critical path and would fail the requirement that the system be fully usable without it. |
| Drop the surface language permanently | Loses the debugging, audit and expressiveness benefits — a readable form of a computation, assertions, human-readable expected outputs, regression fixtures — and forecloses the self-hosting option discussed in ADR-0017. The debugging story is worth keeping even at secondary priority. |
| Author a *provisional* grammar now to preserve optionality later | A provisional grammar is not free: it acquires readers, tooling and expectations, and the cost of changing it rises as soon as it exists. It provides little benefit while the surface's purpose is still being defined. |
| Let the agent interface generate and consume surface-language source as a side effect | That would make the surface language a transport format rather than an optional human-facing surface, reintroducing the syntax cost the pivot removed, and making the surface effectively mandatory in the execution path. |
| Defer the grammar without recording the deferral anywhere | Creates ambiguity about whether the artefact is missing, pending or intentionally out of scope — exactly the kind of ambiguity that produces false claims. The deferral is therefore recorded explicitly in the manifest. |

## 4. Rationale

Two independent arguments converge on the same decision.

The first is about cost asymmetry. Grammar commitments are asymmetric: authoring an EBNF file
is cheap; withdrawing or substantially revising one after it has been published as normative is
expensive, because it propagates into the parser, the formatter, the tooling output schemas,
the documentation and any consumer of the grammar. The optional language's requirement set is
stable and well understood — debugging, assertions, readable expectations, regression fixtures —
while its *syntax* is the part that will most plausibly change once the optional surface is
actually exercised. Phase 0 is therefore the worst possible moment to fix the syntax and the
best possible moment to fix the requirements.

The second is about the pivot's coherence. ADR-0012 states that the textual language is an
optional surface and that the agent interface is the primary way to use NOVA AI. If a
normative grammar artefact continued to exist and to be described as the source of truth for
the system's syntax, the documents would contradict the pivot: readers would reasonably infer
that the grammar defines the way NOVA AI is used. Rule 2 removes that contradiction in the
strongest way — by requiring that the entire system be reachable without the surface — so the
optional status is a structural property rather than a statement of intent.

There is a deliberate asymmetry in what is being deferred. The requirements (SL-1..SL-5) are
recorded now because they are independent of the syntax and they are what a later phase needs
in order to design the surface against. In particular, SL-5 — the surface must lower into the
same NOVA IR as the Structured Request path — is the requirement that keeps the optional
surface from becoming a second, divergent implementation of the semantics. That requirement is
non-negotiable regardless of when the grammar appears.

## 5. Consequences

### 5.1 Positive

* The project's effort and schedule go to the components the vision invariants name, instead of
  to a syntax for a secondary surface.
* The optional surface keeps the freedom to be designed against real usage rather than against
  speculation, which should produce a better surface when it is finally designed.
* Requirement L1 in `PROJECT_SPEC.md` §5.1 must be revisited and re-scoped; this ADR is the
  trigger for that revision, so the inconsistency between the pre-pivot spec and the pivot is
  surfaced rather than left implicit.
* The agent interface becomes the only mandatory path, which concentrates the design effort
  where the primary consumer is.
* Grammar work can be scheduled deliberately when the surface has a real user and a real
  purpose, rather than being an artefact-producing obligation.

### 5.2 Costs and negative effects

* Phase 0 delivers no machine-readable syntax artefact; anything that expected
  `spec/grammar/nova.ebnf` to exist in this phase will not find it, and the document map must
  be corrected.
* Tooling that wants to be built on top of the surface language (formatters, linters, syntax
  highlighting) cannot start early; any such work is deferred along with the grammar.
* Some contributors and users are attracted to a language project specifically; the optional
  status will be read by them as the language being abandoned, and the risk of losing that
  interest is real.
* The "optional" label creates an ongoing risk of neglect: without a phase gate that
  references it, the surface can be indefinitely postponed and end up as an unusable
  afterthought.
* Human-readable debugging remains harder in the interim than it would be with a mature
  surface, so early debugging work leans more heavily on IR inspection and structured events.
* Two specification traditions must coexist in the document set — requirement-level prose for
  the optional surface, and precise normative artefacts for the mandatory path — and readers
  must be able to tell which is which.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| The optional surface is postponed indefinitely and the debugging path is never realised. | SL-1..SL-4 give the surface a defined, testable purpose; any phase gate that depends on the debugging path must justify the investment explicitly, and the deferral decision must be revisited when the first such gate appears. |
| A grammar is authored informally during implementation, recreating the commitment that was deferred. | The deferral is recorded in the document manifest, and the requirement list is explicitly syntax-independent; a grammar that appears without a superseding ADR is out of process. |
| The surface and the Structured Request path diverge semantically. | SL-5 requires both to lower into the same NOVA IR through the same validation path; divergence is observable by differential testing against the Semantic Reference. |
| Readers infer that NOVA AI is still a language project from leftover pre-pivot text. | The naming decision in ADR-0020 retires the "NOVA AI Computing Language" project-level name, and ADR-0016 requires the document set to be updated in the same change set as the pivot. |
| The optional surface becomes a second product with its own roadmap, re-creating the pre-pivot priority problem. | The surface has no independent roadmap; it appears only where a mandatory path needs a human-readable form. |
| Deferral is misread as cancellation by readers of the requirements list. | §7 records the deferral explicitly, and the requirement table states that deferring the artefact does not defer the requirements. |

## 6. Compliance check

Verification is by document inspection, executed as the following procedures (not recorded
outcomes):

1. **No grammar artefact exists in Phase 0.** Procedure: `ls spec/grammar/ 2>/dev/null` and
   `find . -name "*.ebnf"`. Any file found must be absent; if one exists, this ADR's deferral
   has been breached and requires a superseding ADR.
2. **The deferral is recorded in the manifest.** Procedure: inspect the document map in
   `README.md` §3 and the repository layout listing in `README.md` §4 for `spec/grammar/nova.ebnf`,
   and confirm the entry is marked deferred rather than presented as present.
3. **The requirement set is recorded.** Procedure: confirm SL-1..SL-5 appear in the surface
   language requirement section of `LANGUAGE_SPEC.md` (or the document designated to hold them
   after the pivot), with no grammar commitment attached.
4. **The system does not depend on the surface.** Procedure: inspect the phase dependency and
   exit-criteria tables in `ROADMAP.md` and confirm that no mandatory-path gate has the
   surface language or the grammar artefact as a prerequisite.
5. **The pre-pivot requirement is re-scoped.** Procedure: `grep -n "EBNF" PROJECT_SPEC.md` and
   confirm requirement L1 is either revised or explicitly annotated with a pointer to this ADR.
6. **Lowering-path consistency.** Procedure: confirm that the specification for the surface
   language states that its output lowers into the NOVA IR (ADR-0013) rather than defining a
   separate execution path.
7. **Future automated check.** A future conformance suite (working name
   `tests/surface/requirements.rs`) is expected to assert that the surface-language
   requirements SL-1..SL-5 each map to at least one executable artefact, so that the optional
   surface cannot be silently reduced to an unimplemented aspiration.

## 7. Status notes

* **Approved in full.** Ratified by the project lead (2026-11-12, selection D-04) and
  reinforced by the pivot directive (2026-11-13).
* **Deferral recorded.** `spec/grammar/nova.ebnf` is deferred to a later phase and is recorded
  as deferred in the document manifest. It is a reserved path, not a missing deliverable.
* **Requirements survive.** SL-1..SL-5 remain binding on any future grammar and surface
  implementation; only the artefact is deferred.
* **Interface with the self-hosting decision.** ADR-0017 makes compiler self-hosting a
  long-term optional target that is suspended until the optional surface language proves it can
  express compiler algorithms. This ADR is the reason that proof has a chance to be meaningful:
  the surface is being designed for a purpose, not for showcase.
* **Interface with the naming decision.** The surface is named the NOVA Surface Language under
  ADR-0020, which retires the historic "NOVA AI Computing Language" project-level name.
* **Not decided here.** The concrete syntax, the lexical structure, the module syntax, the
  ownership and effect surface syntax, the formatter behaviour and the tooling verbs for the
  surface language are all undecided and deferred with the grammar artefact.
* **Evidence discipline.** This ADR makes no performance or capability claim.
