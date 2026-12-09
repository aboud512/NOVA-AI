# ADR-0028 — Engine and kernel implementation language policy (subject of an engineering study)

| Field | Value |
|---|---|
| **ID** | ADR-0028 |
| **Status** | Proposed (مقترح) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | none — awaiting ratification. Raised by the pre-execution correction (2026-11-13), which separated this policy from ADR-0002. Ratified by the project lead, session of 2026-11-13, by transcription of the session brief (see decisions/README.md §Change log). Deferred: this ADR remains **Proposed** and non-binding until the Phase 8 gate. |
| **Scope** | The question and the study that will decide the implementation language of the compute engines and the hand-written kernels; ADR-0002 covers only the compiler toolchain and the runtime core. |
| **Related** | ADR-0002, ADR-0010, ADR-0017, ADR-0021, ADR-0025, ADR-0027 · `PROJECT_SPEC.md` §5.4–§5.7, §9 (X6, X7) · `ARCHITECTURE.md` §3.4, §9 |

## 1. Context

ADR-0002 fixes the bootstrap implementation language: Rust, with `std` and `libc` only. That decision has been widely and correctly read as though it settles the implementation language of the entire project. It does not.

ADR-0002's scope is the **compiler toolchain and the runtime core**. It does not decide the language for the **compute engines** — the memory, tensor, inference, training, quantisation and dataset engines — nor for the **hand-written kernels** those engines dispatch to. These are the components where three different pressures pull in different directions:

* **Memory safety and reviewability.** The engines are the largest body of project-owned code, and the memory engine is the component that owns the budget model. The project's memory-safety goal (`PROJECT_SPEC.md` §6, N5) is a property of the implementation language as much as of the design.
* **Kernel performance and control.** Hand-written kernels are where SIMD register pressure, alignment, prefetching and instruction selection are decided. Some of these decisions are expressible in a safe language; some are not, and pretending otherwise produces kernels that cannot reach the intended shape.
* **The self-hosting path.** ADR-0017 sets out the decomposition by which the compiler and runtime come to be written in the optional NOVA surface language. The preconditions for that path include the ability to express the engines and their kernels in NOVA. If the engine language is chosen in a way that forecloses that possibility, the self-hosting path is foreclosed with it — but that is a question to be answered with evidence, not by default.

The pre-execution correction of 2026-11-13 separated this policy from ADR-0002 for exactly this reason: a decision about the compiler toolchain was being cited as though it were a decision about the engines, and the consequence was that an important architectural question was silently answered by an ambiguity rather than by a deliberate choice.

## 2. Decision

**Proposal (deliberately unresolved).** This ADR defines the **question** and the **study** that will answer it. It does not select an option.

**1. The scope of ADR-0002 is the compiler toolchain and the runtime core only.** Rust with `std` and `libc` remains the fixed implementation language for those components. This ADR does not reopen that decision and does not modify ADR-0002.

**2. The open question.** *In what language should the compute engines and the hand-written kernels be implemented?*

**3. The candidate options.**

| Option | Description |
|---|---|
| (a) All engines in Rust | The engines and their kernels are written entirely in Rust, with `std` and `libc`, extending ADR-0002's constraint to the engines. No hand-written C or assembly. |
| (b) Engines in Rust with hand-written C/assembly kernels behind a narrow FFI surface | The engines are written in Rust; performance-critical kernel inner loops are hand-written in C or assembly and reached through a narrow, well-specified FFI boundary. |
| (c) A progressive port of engines to the optional NOVA surface language | Once the optional surface language is expressive enough, engines are progressively ported to it, enabling the self-hosting path described in ADR-0017. Rust or hand-written kernels remain the bootstrap for whatever is not yet ported. |

Option (c) is explicitly *progressive*: it is a direction of travel with a bootstrap, not an immediate requirement that the engines be written in NOVA from the start.

**4. The study criteria.** The study must record **measurements, not opinions**, against each of the following criteria:

| Criterion | What is measured |
|---|---|
| Throughput | Behaviour of candidate implementations on the project's own operations, under the project Benchmark Engine, on the named hardware profiles, with the profile and toolchain versions recorded. |
| Memory overhead | The working-set and allocation overhead of each candidate, measured against the project's budget model, since the memory engine's own footprint competes with the workloads it serves. |
| Effort | Implementation and maintenance effort per candidate, including the effort of keeping the kernel set in step with the operation vocabulary. |
| Memory-safety profile | The guarantees available in each candidate, and the cost of obtaining them where they are not native to the language. |
| Build reproducibility and dependency surface | Whether the build is reproducible under `PROJECT_SPEC.md` §6 (N6) and N7, and how many external dependencies each candidate introduces. |
| Expressibility in the IR | Whether the engine can be expressed in NOVA IR, which is the precondition for the self-hosting path of ADR-0017 and for option (c) to be reachable at all. |
| Licence compatibility | Compatibility with Apache-2.0, per ADR-0010, including for any third-party code or toolchain that a candidate would pull in. |

**5. The study is a Phase 8 gate item.** It must record measurements — numbers with their hardware profile, toolchain versions, seeds and revision — not qualitative preference. A study that concludes with a recommendation unsupported by recorded measurements does not discharge this gate.

**6. Intermediate state.** Until the study concludes, the engines are written in Rust, consistent with ADR-0002's constraint as extended by default practice. That default is a *holding position*, not the outcome of this ADR, and the study must not be deferred on the grounds that the default is working.

**7. Relationship to ADR-0021.** If the engines are eventually expressed in NOVA, they are expressed in the optional surface language and are therefore typed by the shared lattice of ADR-0021. The study must therefore also record whether the candidate implementations are compatible with that lattice's guarantees — in particular the linearity of `buffer` and the effect lattice `pure mem io fs net unsafe` — or whether they must remain outside the lattice's scope as external components reached through a documented boundary.

## 3. Alternatives considered

* **Deciding by default that everything stays in Rust.** Rejected **as a decision**: it would prejudge the self-hosting option and the kernel-performance question. It is retained as the interim holding position, which is a materially different thing — a default is inherited from ADR-0002's scope extension, whereas a decision would foreclose alternatives on the basis of no measurement at all.
* **Deciding by default that kernels are hand-written assembly.** Rejected: maintenance cost and reviewability. Assembly is the least reviewable form the project produces, and a rule that all kernels are assembly would make the entire kernel set unreviewable and the effort unbounded relative to the operation vocabulary's growth.
* **Deciding by default that everything moves to the optional surface language.** Rejected for the same reason as the Rust default: it prejudges the question, and it commits to a language whose expressiveness is by definition still under development (ADR-0014).
* **Leaving the question implicit, as it was before the correction.** Rejected: this is the state the pre-execution correction was raised to remove. An implicit question gets answered by whoever writes the first kernel, which is an accident, not a decision.
* **Deciding the kernel language and the engine language in one question.** Rejected: they are separable. The kernel question is about instruction-level control; the engine question is about expressive power for large systems. Bundling them prevents each from being answered on its own evidence.
* **Answering the question by appeal to the self-hosting goal alone.** Rejected: the self-hosting path is one criterion among seven, and one that requires the others to be workable first.

## 4. Rationale

The reason to separate this from ADR-0002 is that the two decisions have different evidence bases, different time horizons and different failure modes.

ADR-0002 is a bootstrap decision: it must be made before anything else exists, and it must be defensible with no measurements available, because there is nothing to measure yet. Rust was chosen for its memory safety, its build reproducibility, its dependency profile and its suitability for the systems code that the runtime core and compiler require. That reasoning is sound *for the toolchain*, and it does not transfer wholesale to the engines.

The engines are different in kind. They are large, they are performance-sensitive at the kernel boundary, they are the target of the self-hosting effort, and they will be written and revised many times over a long project lifetime — which is precisely the profile of code where reviewability and maintenance cost dominate and where a memory-safety guarantee is worth paying for. The kernel inner loops are the opposite profile: small, performance-critical, and where a safe abstraction may cost the very thing the kernel exists to provide.

Answering both questions with one default therefore risks being wrong in both directions, and risks being wrong *invisibly* — because the default is inherited from a neighbouring decision and nobody can point to the moment at which it was made.

The "measurements, not opinions" requirement is the load-bearing clause. The three candidate options have real, quantified trade-offs that differ per operation, per hardware profile and per project phase. A study that produces measurements lets the decision be revisited as those measurements change; a study that produces a preference produces only an assertion. Requiring the study to record numbers with their profile, toolchain versions, seeds and revision — the same discipline `PROJECT_SPEC.md` §6 (N7) imposes on benchmark results — keeps the decision inside the project's established evidence discipline.

Finally, the study's expressibility criterion ties this question back to ADR-0017. The self-hosting decomposition is one of the project's declared long-term goals, and whether it remains reachable is a legitimate input to the engine-language decision — but only if it is measured rather than assumed.

## 5. Consequences

### 5.1 Positive

* The question is explicit, owned and dated, instead of being answered implicitly by whoever writes the first engine.
* ADR-0002's scope becomes unambiguous: the toolchain and runtime core, and nothing else.
* The study has a defined home (a Phase 8 gate item) and a defined output (recorded measurements), so it cannot quietly lapse.
* The candidate options are enumerated in advance, so the study compares like with like rather than exploring unconstrained.
* The self-hosting path of ADR-0017 keeps an open door: option (c) is a candidate rather than a foreclosed outcome.
* The interim state is clear — Rust for the engines until the study concludes — so no one waits on the study to begin implementation.

### 5.2 Costs and negative effects

* A period of implementation proceeds before the governing question is settled, and the work done in that period may need revisiting. That cost is accepted, but it should be bounded: the study's Phase 8 placement means the earliest engines are written under the default and later candidates are evaluated on representative code.
* The study itself is a real cost: three candidates, seven criteria, recorded measurements, and the reproducibility discipline that entails.
* The interim default may create path dependence — Rust idioms and module structures that are awkward to port. The study should therefore record, for each candidate, the porting cost it would impose on existing code.
* Keeping option (c) open imposes a constraint on the engine architecture now: the engines must be structured so that they *could* be expressed in NOVA IR, which is a non-trivial architectural constraint to honour speculatively.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| The study is deferred indefinitely because the Rust default "is working". | The Phase 8 gate placement makes it a gate item with an owner; a phase cannot close with the gate item outstanding. |
| The study concludes on opinion rather than measurement. | The gate requires recorded measurements with hardware profile, toolchain versions, seeds and revision; a study without those numbers does not discharge the gate. |
| The Rust default hardens into a de facto decision before the study concludes. | This ADR states explicitly that the default is a holding position and not the outcome; the index records the ADR's status as Proposed, not Approved. |
| Option (c) is chosen for ideological reasons and the engines are not expressible in the IR. | Expressibility in the IR is a measured criterion in the study, and the study must report it explicitly rather than assume it. |
| A third-party kernel library is adopted and its licence or dependency footprint conflicts with the project. | Licence compatibility with Apache-2.0 and dependency-surface measurement are study criteria, and ADR-0010 governs the outcome. |
| The engine architecture is shaped speculatively for option (c) and pays the cost without the benefit. | The porting-cost element of the study measures this directly; the constraint is only justified while option (c) remains a live candidate. |

## 6. Compliance check

* **Scope check:** ADR-0002's scope must be stated as the compiler toolchain and the runtime core only. Verify with `grep -rn "ADR-0002" decisions/` — every reference must describe it as scoped to the toolchain, and no document may cite ADR-0002 as settling the engine or kernel language. The index entry for ADR-0002 must read "scope limited to the toolchain".
* **Interim-state check:** the engine sources must be consistent with the interim default. Verify by inspecting the engine workspaces' manifests and confirming the engine implementation language matches the recorded default until the study reports.
* **Study artefact check:** a study document must exist recording, per candidate and per criterion, the measurements and their provenance. Verify by the presence of a study record under the phase-8 gate artefacts, with a results table containing, for each candidate: hardware profile, toolchain versions, seed and revision — the fields required by `PROJECT_SPEC.md` §6 (N7).
* **Criterion check:** the study record must contain a row for each of the seven criteria in §2.4. Verify with `grep -rn "throughput\|memory overhead\|effort\|memory-safety\|reproducibility\|dependency surface\|expressib" ` against the study record — each criterion must be present and each must point to a recorded measurement, not a narrative.
* **Licence check:** `grep -rn "Apache-2.0" decisions/ spec/` — the study's licence findings must be recorded against ADR-0010, and any candidate whose dependencies are incompatible must be marked as such in the study record.
* **Future test suite:** `tests/build/dependency_surface.rs` — asserts the core and engine dependency graphs contain only the declared dependencies, so that an undeclared dependency introduced by a candidate implementation is detected.

## 7. Status notes

Proposed (مقترح). This ADR records an open question, a candidate set and a study protocol. It records **no outcome**, and no candidate is endorsed.

**Deferred.** The project lead deferred this question in the session of 2026-11-13: the ADR
stays **Proposed** and is **not binding** until the Phase 8 gate. Nothing in Phase 1 depends on
it — Phase 1 builds the organised interface only, and the engine and kernel implementation
language is not decided here and is not assumed by any Phase 1 code. The interim Rust default for the engines is a holding position under ADR-0002's constraint, not a finding of this study.

The approval-evidence field records the origin of the ADR rather than a ratification: it was raised by the pre-execution correction of 2026-11-13, which separated this policy from ADR-0002. Ratification of this ADR ratifies the question and the study protocol, not an answer to the question; the answer will come from the Phase 8 study and will be recorded as a status change against this ADR, or as a successor ADR if the study recommends a direction that warrants a separate decision.

The status of this ADR should be revisited if any of the following changes: the optional surface language's expressiveness changes materially (ADR-0014), the self-hosting decomposition is re-planned (ADR-0017), the dependency or licensing policy changes (ADR-0010), or the measurement discipline for benchmark results changes (`PROJECT_SPEC.md` §6, N7). If the study is not concluded by the Phase 8 gate, this ADR's status should become `Needs re-evaluation (يحتاج إعادة تقييم)` rather than remaining silently Proposed.
