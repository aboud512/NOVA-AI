# ADR-0017 — Self-Hosting decomposition: self-describing IR, compiler bootstrap, compiler self-hosting

| Field | Value |
|---|---|
| **ID** | ADR-0017 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Ratified by the project lead (2026-11-12, selection D-05) and clarified by the pre-execution correction (2026-11-13). |
| **Scope** | Three distinct concepts are separated: self-describing IR, compiler bootstrap and compiler self-hosting; only the first is a prerequisite. |
| **Related** | ADR-0002, ADR-0012, ADR-0013, ADR-0014, ADR-0029 · `PROJECT_SPEC.md` §9 (X6, X7) · `ARCHITECTURE.md` §9 |

## 1. Context

"Self-hosting" is used in this project, in its documentation and in conversations about its
roadmap, with at least three distinct meanings. The ambiguity is not academic: the three
meanings carry very different costs, very different schedules, and very different claims, and
conflating them produces commitments the project has not actually made.

The pre-execution correction issued on 2026-11-13 identified precisely this problem. It
clarified that the project was conflating a *prerequisite* (making the IR self-describing) with
a *technique* (building a compiler in a language it compiles) with a *goal* (a compiler that
compiles itself in its own language). Only the first is required for the system to work at
all.

The three concepts:

1. **Self-Describing IR** — the NOVA IR carries the metadata, schema versions, type table and
   resource declarations needed to analyse and validate it without access to the original
   request or to the compiler that produced it. This is a property of the IR format and a
   prerequisite for ADR-0013's published, inspectable contract.

2. **Compiler Bootstrap** — the first compiler is written in a terrestrial language (Rust,
   per ADR-0002, restricted to `std` + `libc` per `PROJECT_SPEC.md` §9, X6) and builds the
   next version of itself. This is ordinary practice for every serious compiler, and NOVA AI
   would be doing something unusual if it did otherwise.

3. **Compiler Self-Hosting** — a compiler written in the NOVA Surface Language builds a
   compiler. The stage-1 compiler (in Rust) compiles the stage-2 compiler (in the NOVA Surface
   Language); the stage-2 compiler compiles itself. This is a genuine and famous milestone,
   and it is a *very* different thing from the other two.

The pivot (ADR-0012) also changed the status of the surface language from primary product to
optional component, which materially affects the third concept: a self-hosting target depends
entirely on a surface whose priority has just been reduced.

## 2. Decision

1. **The three concepts are named distinctly and must not be conflated in any document,
   roadmap entry, status report or external communication.** "Self-hosting" without
   qualification refers only to concept 3; concepts 1 and 2 are referred to as
   "self-describing IR" and "compiler bootstrap" respectively.

2. **Self-Describing IR — required, and a prerequisite only.**
   * The NOVA IR carries, in-band and versioned: the IR schema version, the type table and
     type layout information, the resource declarations (memory and compute budgets, effect
     requirements, declared limits), the metadata needed to analyse and validate the artefact
     without the original Structured Request.
   * This is specified in ADR-0029.
   * It is a prerequisite for ADR-0013 (a published, inspectable, verifiable contract) and for
   * the differential-testing regime. It is **not** self-hosting and must never be described as
   such.

3. **Compiler Bootstrap — normal practice, and not self-hosting.**
   * The stage-1 compiler is implemented in Rust, within the `std` + `libc` restriction.
   * It builds the stage-2 compiler: the next version of the compiler, in whichever
     implementation language the project chooses for that stage.
   * Bootstrapping is the ordinary, expected engineering step of every compiler project and is
     not a milestone that requires separate justification.

4. **Compiler Self-Hosting — a long-term optional target, currently suspended.**
   * The condition is: a compiler written in the NOVA Surface Language builds a compiler.
   * It is **suspended** until both of the following are satisfied:
     1. the optional NOVA Surface Language is demonstrated to be able to express compiler
        algorithms — in particular, the data structure manipulation, string handling, hash-map
        and tree operations, and error-reporting machinery a compiler requires; and
     2. a concrete benefit is identified and justified — performance, independence from the
        terrestrial toolchain, or the educational and engineering value of the exercise itself
        — sufficient to justify its cost.
   * While suspended, no roadmap phase may depend on it, and no deliverable may be gated on
     it.

5. **Self-hosting is not a requirement for a usable release.** No release of NOVA AI may be
   described as incomplete, provisional or provisional-only because of the absence of a
   self-hosted compiler. The compiler, the runtime and the engines are the product; the
   language in which the compiler is written is an implementation fact.

6. **The independence constraint is unaffected.** The decision that the stage-1 compiler is
   written in Rust does not weaken the project-owned core invariant: the compiler, the IR, the
   runtime and the engines remain implemented by this project, and no external compiler enters
   the code-generation path (`PROJECT_SPEC.md` §9, X1; ADR-0016).

7. **Roadmap and documentation must use the correct term.** Any roadmap entry, status line or
   external statement referring to a compiler written in Rust building the next compiler must
   say "compiler bootstrap". Only a compiler written in the NOVA Surface Language building a
   compiler may be described as self-hosting.

## 3. Alternatives considered

| Alternative | Why rejected |
|---|---|
| Treat self-describing IR as self-hosting | It is a *prerequisite*, not an achievement of the same kind. Describing an in-band metadata requirement as self-hosting overstates the project's state and invites exactly the confusion this ADR exists to remove. |
| Require self-hosting before the first usable release | It would block the actual product objectives. The user-visible value of NOVA AI is local inference and from-scratch training on constrained hardware; neither requires the compiler to be written in the project's own language, and gating a release on it would delay the real deliverable indefinitely for symbolic value. |
| Drop self-hosting from the project entirely | It is a legitimate long-term engineering objective with real value (independence from the bootstrap toolchain, deep understanding of the language's expressiveness), and removing it entirely forecloses an option that may become attractive once the surface language matures. Suspension with explicit re-entry conditions is better than permanent prohibition. |
| Keep the surface language as primary and make self-hosting a near-term goal | Superseded by the pivot (ADR-0012): the surface is optional, so self-hosting cannot be a near-term goal of a system whose primary path does not use it. |
| Require the stage-2 compiler to be written in the NOVA Surface Language as the default bootstrap step | That is precisely concept 3, and it inherits concept 3's cost. The bootstrap step must remain free to use the most productive implementation language available at the time. |
| Express the IR metadata in an out-of-band sidecar file instead of in-band | That would break the property that an artefact is analysable and validatable on its own, which is the point of ADR-0013's published contract and of ADR-0029. |

## 4. Rationale

The cost profile of the three concepts is so different that treating them as one thing is
guaranteed to produce bad planning. Concept 1 is a format requirement with a modest,
well-understood implementation cost, and it is needed immediately for the central-contract
property the pivot depends on. Concept 2 is a routine build step with negligible planning
value. Concept 3 is a multi-phase engineering programme whose cost is not knowable until the
surface language exists and has been shown to be capable, and whose benefit is real but
deferred.

Making concept 3 a hard prerequisite would be the classic error of treating a research
ambition as an engineering requirement. The project's vision invariants — local model
execution, from-scratch training, RAM/CPU efficiency, old-device support, project-owned core
implementations — are all served by the compiler and runtime regardless of which language the
compiler is written in. Nothing about the vision requires the stage-2 compiler to be in the
NOVA Surface Language.

The suspension conditions in §2.4 are chosen to be re-entry conditions rather than a verdict.
The relevant question — "can the surface language express compiler algorithms?" — cannot be
answered today, because the surface language is optional and its syntax is deferred
(ADR-0014). Answering it prematurely would require building the surface to a specification
that does not yet exist. Once the surface exists and has been exercised, the question becomes
answerable, and at that point the second condition — a concrete benefit — filters out the case
where the exercise is possible but pointless.

The naming discipline in §2.7 is not pedantry. In a project whose public credibility rests on
evidence discipline (ADR-0011), a vocabulary that lets an unimplemented milestone be described
in the same words as a completed one is a credibility liability. "Bootstrap" and "self-hosting"
mean different things to different readers; the docs must not rely on the reader knowing which
is meant.

## 5. Consequences

### 5.1 Positive

* The roadmap stops carrying an implicit, unbudgeted multi-phase programme disguised as a
  naming convention.
* "Self-hosting" acquires a precise meaning, so progress reports are unambiguous.
* The self-describing IR requirement is stated where it belongs — as a format property — and
  is scheduled accordingly.
* The compiler bootstrap proceeds as routine work with no special justification burden.
* The first usable release is not blocked by a long-term optional target.
* The project retains the option to pursue self-hosting later, with defined re-entry
  conditions rather than an open-ended aspiration.

### 5.2 Costs and negative effects

* The surface language loses a compelling use case as a motivation for its own development.
  The debugging, assertion and fixture purposes defined in ADR-0014 must carry that weight
  alone.
* A long-standing goal is formally suspended, which will read as a retreat to contributors who
  valued the self-hosting ambition, and it must be communicated as a re-scoping rather than a
  failure.
* The self-describing IR requirement adds metadata volume to the IR container and to the
  validation path, with the corresponding design and testing cost (ADR-0029).
* There is a standing risk of the suspension being quietly reversed by roadmap drift, in which
  case the two conditions of §2.4 would be bypassed.
* Terminology discipline requires editorial vigilance in every status update, since the
  shorthand "self-hosting" is the term people reach for by default.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| Self-hosting re-enters the roadmap without meeting the re-entry conditions. | Its adoption requires a superseding ADR that addresses both conditions of §2.4 explicitly; no phase may be gated on it while suspended. |
| A status report or README describes a bootstrap step as self-hosting. | The terminology rule (§2.7) is stated normatively, and the compliance check below includes a term scan across the document set. |
| The self-describing IR metadata is treated as an optional extra and skipped. | ADR-0029 makes it a requirement of the IR contract; the IR conformance check verifies that an artefact can be analysed and validated standalone. |
| The stage-1 compiler's Rust implementation drifts toward depending on heavy crates, violating the `std` + `libc` restriction. | The dependency policy is fixed in `PROJECT_SPEC.md` §9 (X6) and ADR-0010; a dependency audit is part of the build review. |
| Suspension is misread as abandonment and the self-hosting community engagement is lost. | §7 records the suspension as a deferral with re-entry conditions, and the roadmap reflects the same framing. |
| The surface language is judged only by the self-hosting use case and found wanting. | The surface language's purposes are defined independently in ADR-0014 (SL-1..SL-5); self-hosting is not among them and is not the acceptance criterion. |

## 6. Compliance check

Verification is by document inspection, executed as the following procedures (not recorded
outcomes):

1. **Terminology is used correctly.** Procedure:
   `grep -rniE "self-host" --include="*.md" .` and classify each occurrence as (a) self-describing
   IR, (b) compiler bootstrap, or (c) compiler self-hosting; every occurrence must be
   unambiguous in context, and any reference to concept 3 must state that it is suspended.
2. **No phase gate depends on self-hosting.** Procedure: inspect the phase dependency and exit
   criteria in `ROADMAP.md` and confirm that self-hosting appears neither as a prerequisite
   nor as an exit criterion for any phase.
3. **The self-describing IR requirement is recorded separately.** Procedure: confirm ADR-0029
   exists and states the in-band metadata requirements (schema version, type table, resource
   declarations), and that it is cross-referenced from ADR-0013.
4. **The bootstrap language restriction holds.** Procedure: inspect `PROJECT_SPEC.md` §9 for
   X6 and confirm the restriction to Rust `std` + `libc` is stated, with ADR-0002 referenced.
5. **No release depends on self-hosting.** Procedure: inspect the release/readiness criteria in
   `ROADMAP.md` and `STATE.md` and confirm that the absence of a self-hosted compiler is not
   listed as an impediment.
6. **The surface language's purposes are recorded.** Procedure: confirm ADR-0014's SL-1..SL-5
   list does not include self-hosting, and that ADR-0017's re-entry conditions reference the
   surface language's demonstrated expressiveness rather than an assumed capability.
7. **Future automated check.** A future IR conformance suite (working name
   `tests/ir/self_describing.rs`) is expected to assert that a `.nir` artefact can be parsed,
   type-checked and resource-validated using only its own in-band metadata, with no access to
   the originating Structured Request.

## 7. Status notes

* **Approved in full.** Ratified by the project lead (2026-11-12, selection D-05) and
  clarified by the pre-execution correction (2026-11-13).
* **Approved content.** The three-way decomposition; the requirement that the terms not be
  conflated; the self-describing IR as a prerequisite specified in ADR-0029; the bootstrap
  step as normal practice in Rust; the suspension of compiler self-hosting with the two
  re-entry conditions of §2.4; and the statement that self-hosting is not required for a
  usable release.
* **Suspension, not cancellation.** Compiler self-hosting is suspended, not cancelled. It may be
  resumed by a superseding ADR that demonstrates both re-entry conditions.
* **Re-review triggers.** (a) The NOVA Surface Language reaches a state where its
  expressiveness for compiler algorithms can be evaluated — which requires the grammar
  artefact deferred in ADR-0014 to be authored. (b) A concrete, justified benefit is
  identified. (c) The Rust stage-1 compiler reaches a point where a second implementation
  would serve a purpose other than demonstrating self-hosting.
* **Interaction with the pivot.** The pivot is the direct cause of the suspension: the surface
  language became optional (ADR-0014), so self-hosting can no longer be on the critical path.
* **Interaction with ADR-0016.** Self-hosting is not a substitute for the phased native
  code-generation decision, and neither ADR is a substitute for the other.
* **Evidence discipline.** This ADR makes no performance or capability claim, and asserts no
  milestone as achieved.
