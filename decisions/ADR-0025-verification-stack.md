# ADR-0025 — Verification stack: fuzzing, differential testing, numerical tolerances, cross-backend validation, reproducibility

| Field | Value |
|---|---|
| **ID** | ADR-0025 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Ratified by the project lead, session of 2026-11-13, by transcription of the session brief (see decisions/README.md §Change log). |
| **Scope** | Correctness of NOVA rests on five pillars: parser fuzzing, differential testing against the Semantic Reference, per-operation tolerance tables, cross-backend validation, and reproducibility tests. |
| **Related** | ADR-0013, ADR-0016, ADR-0019, ADR-0023, ADR-0024, ADR-0027, ADR-0029 · `PROJECT_SPEC.md` §6 (N1), §7.2 · `ARCHITECTURE.md` §1 (A2, A5), §13 |

## 1. Context

The project owns the Compiler, the Optimizer, the Native Code Generator, the Runtime, the memory/tensor/inference/training/quantisation/dataset engines, the Model Storage layer, the Security Model and the Benchmark Engine. Each of these is a potential source of silent wrongness: a miscompiled program, a numerically drifting kernel, a parser that crashes on hostile input, an artefact that is not reproducible.

The project's existing oracle is the **Semantic Reference** — a reference interpreter over the NOVA IR (NIR). It is the semantic specification of the IR and the differential-testing oracle.

It is deliberately **not** an absolute proof that the native backend is correct, and this distinction is the entire subject of this ADR. The reason is structural, not a matter of caution: the Semantic Reference and the native path share code below the level at which they differ. If a bug exists in a shared component — in the type table interpretation, in shape resolution, in the operation dispatch table — then the reference and the native backend will agree on the bug, and differential testing will report success. Differential testing catches *divergence between two implementations*; it cannot by itself certify that either implementation is *correct*, and it cannot catch a fault that lives in the shared substrate.

Phase 0 is documentation only. Nothing in this ADR asserts that any pillar exists, that any corpus is populated, or that any test has been run. This ADR fixes **what must be true** and **how each property is checked**, so that later phases have a defined and non-negotiable verification contract.

## 2. Decision

**Proposal:** the Semantic Reference is a semantic specification and a differential-testing oracle, not an absolute proof of the native backend's correctness. Correctness therefore rests on five pillars, each with a defined obligation and a defined check.

### Pillar 1 — Fuzzing of every parser and deserialiser

Every input path that accepts bytes from an untrusted or semi-trusted source is fuzzed. That includes the lexer and parser for `.nv`, the request-schema deserialiser for Structured Requests, and the readers for `.nir` (magic bytes `NIR\x01`), `.nvm`, `.nvt`, `.nvd` and `.nvc`, plus the capability and session schemas `nova.capabilities/1`, `nova.session/1`, `nova.events/1`, `nova.error/1` and `nova.request.result/1`.

**Obligations:**

* No panic, no abort, no unbounded recursion and no unbounded memory growth on any input.
* Malformed input yields a structured diagnostic in the `NOVA0xxx`–`NOVA8xxx` space, never a crash and never a silent acceptance.
* Resource use is bounded: every deserialiser declares the maximum size of the structures it will allocate from an untrusted length field, and refuses beyond it.

### Pillar 2 — Differential testing between the Semantic Reference and the native/kernelled execution path

The same IR module is executed twice — once by the Semantic Reference and once by the native/kernelled path — and the observable results are compared under the tolerances of Pillar 3.

**Obligations:**

* The corpus covers every operation in the IR vocabulary, every shape class the engines support, and every effect class in `pure mem io fs net unsafe`.
* Divergences are classified: a divergence outside tolerance is a defect in one of the two paths and must be attributable; it is never dismissed as "expected floating-point behaviour" without a tolerance entry that says so.
* The comparison covers results, structured errors, observable side effects within declared effects, and emitted events (`nova.events/1`) — not merely return values.

### Pillar 3 — Explicit per-operation numerical tolerance tables

Every operation carries a declared tolerance. The table is normative and versioned alongside the operation vocabulary.

**Obligations:**

* **Integer and shape operations are exact.** Equality is required, bit-for-bit, with no tolerance. This covers arithmetic on integer element types, shape and dimension arithmetic, indexing, slicing metadata and quantisation scale/zero-point computation.
* **Float operations are bounded.** Each float operation declares an explicit relative and/or absolute error bound, and the comparison harness applies it. An operation with no declared tolerance is not eligible for the native path.
* The table is per operation *and* per element type *and* per magnitude regime where the regime matters — a tolerance that is only valid for well-conditioned inputs must say so.
* The table names the reference used to derive it, which is the Scalar tier of ADR-0027.

### Pillar 4 — Cross-backend validation

The execution tiers — Scalar (reference), SSE2, AVX2 (FMA), with AVX-512 optional future and NEON future — must agree within the Pillar 3 tolerances.

**Obligations:**

* Every operation has a tier-equivalence test across all tiers available on the test machine.
* **A mechanism to force a tier during testing.** The runtime's dispatch must be overridable so that a test can execute the same operation on each tier in turn, on the same input, in the same process. Without forced dispatch, cross-backend validation degenerates into testing whichever tier the machine happened to select.
* The dispatch override is a test-only facility and is not reachable from an ordinary submission; it is gated by the same mechanism that gates introspection of internal state.
* An unknown or mis-detected CPU degrades to the Scalar or SSE2 path and never crashes the runtime.

### Pillar 5 — Reproducibility tests

**Obligations:**

* **Identical input yields byte-identical artefacts.** The same source or request, with the same toolchain version, produces byte-identical `.nir` and executable outputs. This complements the canonical form of ADR-0024: the canonical form makes the request stable, and this pillar makes the whole pipeline stable.
* **Identical seeds and deterministic reduction order yield identical numerical results.** Where the deterministic reduction order is selected, repeated execution on the same input yields identical results, independent of thread count and of the tier selected. Where the fast reduction order is selected, results are explicitly not required to be identical, and that exemption is recorded in the tolerance table rather than left implicit.

**Scope note.** This pillar is about *determinism and reproducibility of the system's own outputs*. It is not a performance claim and it says nothing about execution speed. The Benchmark Engine produces performance measurements, which are recorded separately with their profile, toolchain versions, seeds and revision.

## 3. Alternatives considered

* **Relying on the reference interpreter alone.** Rejected: it can share a bug with the lowering. The Semantic Reference and the native path share substrate; a shared fault is invisible to a two-way comparison. Pillar 1 and Pillar 4 attack precisely this residue: fuzzing probes the shared substrate with inputs no human wrote, and cross-backend comparison probes it with several independent implementations of the same operation.
* **Hand-written test cases only.** Rejected: insufficient coverage of machine-generated input. Hand-written cases cover what the author imagined; a parser or deserialiser's failure modes live in the combinations and lengths nobody enumerates.
* **Formal verification of the IR semantics.** Not rejected on principle, but deferred: the cost is not justified for a system whose operation vocabulary is still moving, and the Semantic Reference plus the five pillars give a stronger near-term return. It remains a possible later strengthening.
* **Bit-exact comparison everywhere, including floats.** Rejected: reordered or vectorised reductions legitimately differ in the last bits. A test that demands bit-exactness for float operations would either fail spuriously or be weakened until meaningless. Exactness is required where it is meaningful — integer and shape operations — and bounded tolerance is used where it is not.
* **A single global tolerance for all float operations.** Rejected: a global bound is either too loose to catch a real defect in a well-conditioned operation, or too tight to accept a legitimate reordering in an ill-conditioned one. Tolerances are per operation, per element type, per regime.
* **Testing only the tier the development machine selects.** Rejected: it silently leaves the other tiers unverified on exactly the hardware that matters. Forced dispatch makes the tier a parameter of the test rather than a property of the host.
* **Byte-identical artefacts as the sole reproducibility requirement.** Rejected: identical bytes do not imply identical numerical behaviour across differing thread counts or reduction orders. The two halves of Pillar 5 are stated separately.
* **Property-based testing only.** Rejected: property-based testing needs a reference to compare against, which is the Semantic Reference; it is an addition to the differential pillar rather than a replacement for it.

## 4. Rationale

The five pillars are chosen to cover the distinct ways this system can be silently wrong.

* **Fuzzing** covers the *hostile and malformed* case: what happens when the bytes are not what the schema says. In an AI-Native Computing System this is not a hypothetical, because the Structured Request originates from a probabilistic caller.
* **Differential testing** covers the *divergence* case: the reference and the native path disagreeing, which is the classical compiler bug.
* **Tolerance tables** cover the *ambiguous* case: results that are close but not equal. Without a declared tolerance, every such comparison becomes a judgement call, and judgement calls in tests decay into tolerances that are too loose.
* **Cross-backend validation** covers the *shared-substrate* case that differential testing structurally cannot see, by comparing several independent implementations of each operation rather than two paths that descend from a common implementation.
* **Reproducibility** covers the *non-determinism* case: the same submission producing different results or different bytes on different runs or different machines. This is what makes an incident reproducible after the fact.

The deliberate asymmetry — exact for integer and shape operations, bounded for float operations — follows from where the guarantees are meaningful. Shape and indexing errors are not "small numerical differences"; they are wrong answers, and they must be caught exactly. Floating-point differences from reordering are real and unavoidable, and pretending otherwise would either mask defects or block legitimate optimisation.

Putting forced tier dispatch inside Pillar 4 rather than leaving it as an implementation detail is the single most load-bearing detail of that pillar. Without it, "all tiers agree" cannot be tested on a single machine, and cross-backend validation would exist only on the rare machine that happens to have every tier.

## 5. Consequences

### 5.1 Positive

* The verification contract is explicit, so "correct" is defined rather than assumed.
* The shared-substrate blind spot of differential testing is named and covered by cross-backend comparison.
* Tolerances are normative artefacts, so numeric disagreements are adjudicated by a table rather than by discussion.
* Fuzzing of the request and container readers is a direct requirement of the agent-facing design.
* Reproducibility requirements are stated separately for artefacts and for numerical results, so each is tested the right way.
* The framework generalises to the later tiers: when AVX-512 or NEON arrive, Pillar 4 already defines what "arriving correctly" means.

### 5.2 Costs and negative effects

* Five pillars is a substantial and continuous engineering cost: corpora, harnesses, tolerance tables and forced-dispatch plumbing must be maintained as the operation vocabulary grows.
* The tolerance tables are a real specification burden and a source of argument; they must be written deliberately rather than fitted to whatever the current implementation happens to produce.
* Forced dispatch is a test-only escape hatch into the runtime's internals, which is a small but real attack surface that must itself be gated and reviewed.
* Fuzzing infrastructure, corpus storage and triage time are non-trivial costs that appear in the schedule even when no defect is found.
* The five pillars collectively do not constitute a proof, and the ADR is careful to say so. Residual risk must therefore be managed by other means — review, isolation, and the Security Model.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| Tolerances are widened until they hide defects. | Tolerances are versioned, reviewed as artefacts, and anchored to a named reference implementation; widening one is an explicit change with a recorded reason. |
| The corpus stagnates and only covers what exists today. | The corpus is required to cover every operation and shape class in the vocabulary; a coverage assertion fails the suite when an operation is added without corpus entries. |
| The fuzz harness is under-powered or its findings are not triaged. | Fuzzing is a continuous job with a tracked corpus, and findings are fixed or recorded as known issues — never silently ignored. |
| Forced dispatch leaks into production paths. | The override is gated behind an explicit internal-only facility and is not reachable from a Structured Request; a test asserts that an ordinary submission cannot select a tier. |
| Shared-substrate bugs still escape all five pillars. | Residual risk is acknowledged: the Security Model's isolation controls and human review are the remaining controls. The claim made by this ADR is about verification coverage, not about proof. |
| Deterministic reduction order is unavailable on some paths. | The reduction-order option is stated in the runtime contract and in the tolerance table; where a path cannot provide deterministic order, it is marked and excluded from the byte-identity obligation. |

## 6. Compliance check

* **Artefact check:** a tolerance table must exist as a normative, versioned document, referenced by the operation vocabulary. Verify with `grep -rn "tolerance" spec/` — the term must appear in a specification document, not only in test code.
* **Coverage check:** every operation in the IR vocabulary must have a tolerance entry and corpus entries. Verify with `grep -rn "tolerance" spec/ir/` against the operation list, and assert that the count of tolerance entries is not less than the count of operations.
* **Fuzz-target check:** every reader of `.nir`, `.nvm`, `.nvt`, `.nvd`, `.nvc` and every schema deserialiser must have a fuzz target. Verify by enumerating the format readers in the format-layer specification and asserting one fuzz target per entry.
* **Forced-dispatch check:** the runtime specification must define a test-only tier override and state that it is not reachable from a Structured Request. Verify with `grep -rn "force.*tier\|tier.*override" spec/`.
* **Future test suites:** `tests/fuzz/parsers/` (one target per reader); `tests/differential/ref_vs_native/`; `tests/tensor/tolerance_conformance/`; `tests/tensor/tier_equivalence/`; `tests/repro/artifact_bytes/`; `tests/repro/numerical_determinism/`.
* **Specific test:** `tests/tensor/tier_equivalence.rs` must exercise each operation on the Scalar tier and on every other tier available on the host, using the forced-dispatch facility, and compare under the declared tolerance.
* **Specific test:** `tests/repro/numerical_determinism.rs` must run the same computation with the deterministic reduction order under differing thread counts and assert identical results.
* **Negative check:** `grep -rn "unwrap()\|panic!\|expect(" spec/` must find no specification statement that a reader or parser may panic on malformed input; the negative expectation is documented in the reader contracts instead.

## 7. Status notes

Approved. This ADR records the ratified verification contract. It does not assert that any pillar is implemented, that any corpus exists, that any tolerance table is written, or that any test has been run and passed. No defect count, no coverage figure and no performance figure is claimed.

The framing in §1 — that the Semantic Reference shares substrate with the native path and is therefore an oracle rather than a proof — is the load-bearing assumption of the whole ADR. If a future architecture removes the shared substrate (for example by giving the Semantic Reference an independent implementation of shape resolution), the balance of the pillars should be re-examined rather than assumed. The pillar set also interacts with ADR-0023, since the native path and the engine-kernel path must agree within the same tolerance tables, and with ADR-0024, whose canonical form is what makes artefact byte-identity checkable in the first place.
