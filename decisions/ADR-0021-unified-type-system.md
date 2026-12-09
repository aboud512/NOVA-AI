# ADR-0021 — A single type system shared by the request schema, the IR and the optional surface

| Field | Value |
|---|---|
| **ID** | ADR-0021 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Ratified by the project lead, session of 2026-11-13, by transcription of the session brief (see decisions/README.md §Change log). |
| **Scope** | One type lattice, projected into the Structured Request schema, the NOVA IR type table and the optional surface language. |
| **Related** | ADR-0013, ADR-0014, ADR-0019, ADR-0022, ADR-0029 · `PROJECT_SPEC.md` §5.1 (L3) · `ARCHITECTURE.md` §3.1, §10 · `spec/ir/` |

## 1. Context

NOVA presents several typed surfaces to its consumers, and each of them must agree on the same notions of type, shape and effect:

* **P1 — the Structured Request projection.** The request contract that agents write against, governed by the JSON schema ids `nova.request/1` and `nova.request.result/1`. This is the request contract, not the IR.
* **P2 — the NOVA IR (NIR) type table.** The internal central representation: a typed, non-Turing-complete dataflow graph stored in `.nir` containers (magic bytes `NIR\x01`, schema id `nova.ir/1`). The type table is what the Optimizer, the Native Code Generator, the Runtime and the engines consume.
* **P3 — the optional surface projection.** The textual surface language `.nv`, whose existence, optionality and lack of an EBNF commitment in Phase 0 are settled by ADR-0014.

When these three are specified independently, three specific defects appear. First, the same concept — a tensor of element type `T` with rank `D` — acquires three different spellings and three different validation rules, so a request accepted on one surface can be rejected on another for a reason that is not a real error. Second, the step from a validated Structured Request to a well-typed NIR module becomes an implicit, unversioned translation rather than a checked projection, and the property that "a request that validates can always be lowered" is lost as a design invariant. Third, the effect lattice — `pure`, `mem`, `io`, `fs`, `net`, `unsafe` — and the capability manifest described by `nova.capabilities/1` must be enforced identically across all three surfaces, otherwise the "one semantics, many executions" principle of `ARCHITECTURE.md` §1 (A2) and the capability-by-construction principle (A3) cannot both hold.

The vocabulary of the lattice is fixed in the project shared context: `tensor<T,D>`, `model`, `tokenizer`, `dataset`, `buffer`, `Result<T,E>`, `Option<T>`. Shape must be part of the type rather than a runtime value, because the tensor engine's blocked and panel layouts and the quantisation schemes `int8_sym`, `int4_sym_g128` and `int4_affine_g64` all constrain shape at the type level, and because the IR of ADR-0019 is a dataflow graph whose value types must be known statically.

## 2. Decision

**Proposal:** the NOVA type lattice is defined exactly once, in a single normative source, and is *projected* into the three representations above. The projections are views of one lattice, not independent type systems.

1. **Single source of truth.** One normative definition of the lattice, its constructors, its subtyping relation, its conversion rules and its effect rules. Every other document may only reference it.

2. **Total, checked projections.** The mapping from P1 to P2, and later from P3 to P2, must be total and checked:
   * *Total* — every well-formed value of a projection has an image; there is no input that validates and then fails to project.
   * *Checked* — the projection performs full type checking, including shape and effect checks, and reports failures as diagnostics in the `NOVA2xxx` range (types/schemas) rather than as an internal failure.
   * *Non-lossy where it matters* — the P2 image distinguishes exactly what the lattice distinguishes. Projection may add layout or lowering detail that the lattice does not model; it may not erase a distinction that the lattice makes.

3. **The forward guarantee.** A Structured Request that passes `nova.request/1` validation can always be lowered to a well-typed NIR module. A request that is rejected during lowering for a type reason indicates a defect in the projection, not a user error, and must be reported as a `NOVA2xxx` diagnostic during validation.

4. **The backward guarantee (later phase).** A surface-language program can be lowered to the same NIR, so P3 is a third view of the same lattice rather than a second language with its own type theory.

5. **Lattice shape.**
   * Nominal over the fixed set of type constructors listed above, parametric in element type and rank for `tensor<T,D>`.
   * `Result<T,E>` and `Option<T>` are closed constructors; `E` is drawn from the same error-value space as `nova.error/1`.
   * `buffer` is a **linear** resource type, consistent with the ownership model of `ARCHITECTURE.md` §3.1 and with the absence of a garbage collector.
   * `model`, `tokenizer` and `dataset` are resource types whose concrete descriptor is resolved at execution time from an artefact reference (ADR-0029), not embedded in the type.
   * Effect sets are part of the function signature. The effect of a call is checked against the caller's capability manifest at both compile time and at runtime (`nova.capabilities/1`).

6. **Shape and rank.** `D` is statically known. Dynamically shaped tensors are **not** members of this lattice; they are represented as `buffer` plus an explicit shape descriptor, so that shape specialisation remains a compiler concern and never a runtime surprise. This keeps the guarantee of ADR-0019 intact: every IR value has a statically known type.

7. **Versioning.** The lattice carries a **type-system version**, distinct from the IR schema version and from the request schema version. Every `.nir` container records the type-system version it was produced against, per ADR-0029, and `nova.request/1` is pinned to one type-system version.

## 3. Alternatives considered

* **Separate type systems per surface.** Rejected: drift and duplicated validation. The same error would be detected at three different stages with three different codes, and the guarantee that a valid request is lowerable could not be stated.
* **Structural-only typing.** Rejected: breaks the tensor-shape and effect guarantees. Structural typing alone cannot distinguish `tensor<f32,2>` from `tensor<f32,3>` at the type level, cannot keep `buffer` linear, and cannot express the difference between a permitted and a forbidden effect.
* **A single projection only — types live in the IR, requests carry untyped strings.** Rejected: request validation would degenerate into shape-free syntactic checks, and the "validation implies lowerability" property would be unenforceable.
* **Nominal, non-generic types.** Rejected: `tensor<T,D>` must be parametric over element type; a fixed set of monomorphic tensor types cannot express a mixed-precision pipeline such as `tensor<f16,2>` feeding `tensor<f32,2>`.
* **Unifying the surface language with the request contract into one syntax.** Rejected for Phase 0: ADR-0014 makes the textual surface optional and commits to no EBNF, so unification would either violate that decision or block it.

## 4. Rationale

NOVA is an AI-Native Computing System in which the primary consumer of the typed interface is a probabilistic caller. The central safety property of that arrangement is that the structured interface is *checkable* without trusting the caller: a Structured Request either conforms to the lattice or is rejected with a precise, machine-readable diagnostic in the `NOVA2xxx` range. That property is only meaningful if there is exactly one lattice to conform to.

The decision also preserves the separation between the request contract and the IR, which ADR-0013 established. A Structured Request describes *intent* — model architecture, tensor graph, inference or training configuration — while the NIR is the *internal central representation* produced by validating and lowering that request. Keeping them distinct, while tying them to one lattice, gives the best of both: the request stays readable and declarative for agents, the IR stays total, typed and non-Turing-complete for the Optimizer and the Runtime, and the relationship between them becomes a checked, testable projection rather than a matter of convention.

Finally, making P3 (the optional surface language) a projection of the same lattice means that the surface language is never a second language with a second type theory. It keeps the self-hosting decomposition of ADR-0017 tractable: when the optional surface becomes expressive enough to express the compiler, the compiler it compiles is typed by the same lattice it was typed by.

## 5. Consequences

### 5.1 Positive

* Validation errors are reported once, at the projection boundary, with stable `NOVA2xxx` codes.
* The property "a valid request is always lowerable" becomes an assertable, testable invariant rather than an aspiration.
* The Optimizer, the Native Code Generator and the engines receive a single, well-specified type vocabulary, so the contracts in `ARCHITECTURE.md` §10 stop being prose.
* The optional surface language inherits shape and effect guarantees instead of re-deriving them.
* Capability enforcement is uniform: the same effect lattice is checked whether a request came from an agent or from a surface program.

### 5.2 Costs and negative effects

* A single normative lattice specification is a mandatory deliverable and a permanent maintenance surface: any new type constructor or any change to shape rules requires updating the lattice source, the request schema, the IR schema and the type-system version.
* Projection machinery is additional compiler code and additional schema surface, and it must itself be validated by the verification stack of ADR-0025.
* Fixing the lattice early constrains later evolution. Adding a type constructor becomes a schema version bump with a migration story, not a free change.
* The prohibition on dynamically shaped tensors pushes a real capability into the `buffer` + descriptor idiom, which is less convenient to write than a bare `tensor<T,D>` with an inferred dimension.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| Projection and lattice drift, where the IR grows a type the request schema cannot express. | The type-system version is recorded in every `.nir` container (ADR-0029); a mismatch between container and toolchain is a `NOVA2xxx` diagnostic at load time. |
| The "validation implies lowering" guarantee is violated by a lowering bug rather than by a lattice gap. | Property test over the request corpus (ADR-0025) asserting that no request accepted by `nova.request/1` fails in lowering with a type diagnostic. |
| The lattice grows unbounded and becomes unfalsifiable. | Every added constructor must be justified by a concrete requirement in `PROJECT_SPEC.md`; the projection round-trip test (ADR-0025) must be extended in the same change. |
| The optional surface is later admitted with its own typing rules. | ADR-0014 keeps the surface optional; P3 is by definition a projection, and a surface that cannot be projected is not admitted. |

## 6. Compliance check

* **Document check:** the normative lattice specification must exist as a single section, and `PROJECT_SPEC.md` §5.1 (L3) and `ARCHITECTURE.md` §3.1 (Type checker) must both cite it rather than restating type rules. Verify with `grep -rn "tensor<T,D>" PROJECT_SPEC.md ARCHITECTURE.md` — a single normative source means the type vocabulary appears as a citation, not as a duplicated definition.
* **Schema check:** `grep -rn "nova.request/1\|nova.ir/1\|nova.capabilities/1" spec/` must show each schema id pinned to exactly one type-system version.
* **Future test suite:** `tests/types/projection_roundtrip.rs` — for each lattice constructor, project to the Structured Request form, validate it, lower it, and assert the resulting `.nir` type table equals the expected lattice image.
* **Future test suite:** `tests/types/validation_implies_lowering.rs` — property test asserting that every Structured Request accepted by `nova.request/1` validation is accepted by lowering without a `NOVA2xxx` diagnostic.
* **Future test suite:** `tests/types/surface_projection.rs` — when the optional surface language exists, asserts that a surface program and the equivalent Structured Request produce the same P2 type table.
* **Negative check:** `grep -rn "tensor<.*\[.*\]" spec/` must find no dynamically ranked tensor constructor in the lattice source; dynamic shapes are expressed as `buffer` plus a shape descriptor.

## 7. Status notes

Approved. This ADR records an approved decision, not an implemented type system. No claim is made here that a shared lattice, a projection or any conformance test exists. The lattice specification itself is not written at the time of this record; the verification items in §6 name the artefacts that must exist and the checks that must pass before the decision's obligations are discharged.

The ADR is expected to interact with ADR-0022 (the two-tier agent API), since both tiers of the agent interface must consume the same lattice, and with ADR-0029, which depends on the type-system version being recorded per container. If the lattice cannot be kept single, this ADR should be revisited rather than allowed to decay into ADR-0008-style ambiguity.

**Scope of the ratified lattice.** The type system ratified here is **version 1.0**, and 1.0 does **not** include the `Grad<T,D>` constructor. `Grad<T,D>` is **reserved for type system 1.1**; introducing it requires a type-system version bump and its own ratification. The IR specification (`NOVA_IR_SPEC.md` §4.3) and the training-engine specification (`TRAINING_ENGINE_SPEC.md` §2.2) carry the matching reservation.
