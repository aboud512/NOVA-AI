# ADR-0029 — Self-describing IR content and external artefact references

| Field | Value |
|---|---|
| **ID** | ADR-0029 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Directive from the project lead (2026-11-13) on the contents of the `.nir` container. |
| **Scope** | A `.nir` module carries everything needed to analyse and validate it without external data; model weights, datasets and tokenizers are referenced by stable identifier, hash, version and size rather than embedded. |
| **Related** | ADR-0009, ADR-0013, ADR-0021, ADR-0024, ADR-0025, ADR-0026 · `PROJECT_SPEC.md` §5.8 (S1, S5), §8 · `ARCHITECTURE.md` §3.5, §6 |

## 1. Context

The `.nir` container is the IR container produced by the Compiler and consumed by the Runtime and the engines. It has magic bytes `NIR\x01` and a schema id of `nova.ir/1`. Its contents are governed here.

The container sits at the boundary between two kinds of artefact that behave very differently:

* **The module itself** — the IR: the type table, the operation graph, the resource declarations, the capability manifest. This is small, it changes whenever the computation changes, and it must be analysable and validatable on its own.
* **The artefacts it depends on** — model weights (`.nvm`), datasets (`.nvd`) and tokenizers (`.nvt`). These are large, they change on a different schedule, and they are shared between many modules.

The question is where the boundary between them lies, and the decision has consequences in every direction. A container that cannot be analysed without the artefacts it references cannot be checked by a reviewer, a validator, a cache or a diff. A container that embeds the artefacts is enormous, uncacheable in any useful sense, and unreadable as a diff. A container that references artefacts by path alone provides no integrity guarantee and no reproducibility across machines, since the same path on two machines need not hold the same bytes.

The project's other commitments constrain the answer too. ADR-0024 requires the module to have a canonical, human-inspectable rendering — which is impossible if the rendering must traverse gigabytes of embedded weights. ADR-0025's reproducibility pillar requires that identical input yield byte-identical artefacts, which a path-only reference cannot satisfy. ADR-0009's independent versioning of the formats means each referenced artefact type carries its own version, which the module must record.

## 2. Decision

**Decision.** A `.nir` module must carry enough information to be analysed and validated **without loading external data**.

### 1. Module metadata

Identity and descriptive information about the module itself: its name, the producing toolchain and its version, the schema versions it was produced against, and any other descriptive metadata the module carries.

### 2. Schema versions it depends on

The module records the versions of every specification it depends on:

| Recorded version | Purpose |
|---|---|
| IR schema version | The version of the IR schema the module's structure conforms to. |
| Request schema version | The version of the request schema the module was lowered from. |
| Type-system version | The version of the shared type lattice (ADR-0021) the module's type table was produced against. |
| Effect-set version | The version of the effect lattice `pure mem io fs net unsafe` in force when the module's capabilities were computed. |
| Resource-descriptor version | The version of the resource declaration format (budgets, thread allowances, seeds). |

A mismatch between any recorded version and the consuming toolchain's corresponding version is a diagnostic, not a silent behaviour change.

### 3. The complete type table

The module carries the **complete** type table — not a summary, not a reference. Every type used by the module is present with its full definition, including element types, ranks, and the resource and effect attributes of each type. This is what makes the module independently analysable: a validator can check typing, effect membership and resource usage without consulting anything external.

The type table is exactly the IR type table of ADR-0021's P2 projection, in its canonical form (ADR-0024).

### 4. Resource declarations

The module declares the resources it requires and consumes:

* **Memory budgets** — the memory the computation needs, in the form the budget manager of the memory engine accounts for.
* **Thread allowances** — the concurrency the computation may use, bounded by the runtime's thread pool.
* **Seeds** — the explicit seeds for every operation whose result depends on randomness, consistent with the no-implicit-nondeterminism principle (`ARCHITECTURE.md` §1, A6).
* **Required capabilities** — the effect-level capabilities the module needs, drawn from `pure mem io fs net unsafe`.

These declarations are part of the module because they are what a validator checks before execution and what the budget manager charges against. They are not execution-time hints; they are contract.

### 5. The capability manifest

The module carries its **capability manifest**: the set of capabilities it holds and the set it requires, so that the Runtime can enforce the effect system against a per-program manifest (`PROJECT_SPEC.md` §5.3, R4). The manifest travels with the module because enforcement happens at execution time, against the module that is actually running.

### 6. External artefacts are referenced, not embedded — by default

Model weights, datasets and tokenizers are **not** embedded in the `.nir` module by default. They are referenced by:

| Field | Meaning |
|---|---|
| **Stable identifier** | A name that identifies the artefact independently of where it is stored. |
| **Content hash** | A hash of the artefact's bytes, with the hash **algorithm named explicitly** — the algorithm is part of the reference, not an implementation default. |
| **Explicit version** | The artefact's own version, which is independent of the container's version (ADR-0009). |
| **Byte size** | The artefact's size, which allows a pre-flight check against the memory budget before any load is attempted. |

### 7. Resolution happens at execution time, and the hash is verified before use

A reference is resolved when the computation is executed, not when the module is analysed. The content hash **must be verified before the artefact is used**. A resolution failure or a hash mismatch is a structured error in the `NOVA8xxx` (engines/formats) range, and the computation does not proceed with an unverified artefact.

### 8. Embedding remains possible for a bounded, self-contained bundle

A module **may** embed data when the size is bounded and the intent is a self-contained bundle. The bounds are what make this safe: an embedded artefact is subject to the same canonical-form and diffability rules as the rest of the module, and the same rationale applies — a small artefact that is genuinely part of the computation (a token vocabulary snippet, a small constant table) is more useful inline than as a dangling reference. The default remains reference; embedding is the exception, and the exception requires a stated reason.

## 3. Alternatives considered

* **Always embedding weights in the IR.** Rejected: enormous IR files, poor caching, poor diffability. The container would be as large as the model, would change whenever the weights change, would make the module impossible to review, and would defeat the canonical, diff-friendly rendering of ADR-0024.
* **Referencing artefacts by path only.** Rejected: no integrity guarantee and no reproducibility across machines. A path is a location, not an identity; the same path may hold different bytes, and nothing detects substitution.
* **Referencing by path plus an unqualified hash.** Rejected: the hash algorithm must be named, because an algorithm default changes between toolchain versions and silently changes what the hash means. Two modules could then carry hashes that are not comparable.
* **Embedding everything for full self-containment.** Rejected for the same reason as always embedding weights, and it additionally forecloses sharing an artefact across many modules.
* **Making the module reference an external manifest file that holds the references.** Rejected: the module would then not be analysable without external data, which is the property this decision exists to guarantee.
* **Embedding a type-table summary and requiring the compiler's schema for the rest.** Rejected: the summary would still need external data to interpret, and the type table is small. There is no size argument for a summary.
* **Verifying the content hash only at load time, asynchronously.** Rejected: the artefact must be verified before use, not merely checked at some point during loading.
* **Restricting embedding entirely.** Rejected: it would forbid small self-contained bundles that are genuinely more useful inline, and would be a rule without a stated benefit.

## 4. Rationale

The decision follows from a single observation: **the module and the artefacts are on different sides of a size boundary and on different change schedules.** The module is small and changes with the computation. The artefacts are large and change on their own schedule. A container format that embeds both inherits the worst properties of both.

The self-describing requirement — everything needed to analyse and validate without loading external data — is what makes the module useful to the components that matter. The Runtime can enforce the capability manifest without loading a model. The validator can check typing, effects and budgets without touching a dataset. A reviewer can read the module's rendering and understand exactly what it will do. A cache can key on the module's hash. A diff shows what changed in the computation, not what changed in the weights. Each of these is materially better than the alternative, and each would be impossible if the container required external data to be interpreted.

Referencing rather than embedding keeps the module small, cacheable and diffable, while the reference tuple — stable identifier, named-algorithm content hash, explicit version, byte size — preserves what path-only referencing would lose. The named algorithm matters: it makes the hash a portable, comparable statement about the bytes rather than a value whose meaning depends on which toolchain computed it. The byte size is what makes the memory budget enforceable before the load begins rather than after it fails.

Verifying the hash before use is what separates a reference from a claim. A reference whose integrity is not checked at the point of use is documentation.

The embedding exception exists because the rule would otherwise be too absolute. A small artefact that is genuinely part of the computation — a vocabulary, a constant table — is more useful inline, and the boundedness is exactly what keeps the exception from becoming the rule that was rejected.

## 5. Consequences

### 5.1 Positive

* A `.nir` module is independently analysable and validatable: the validator, the Runtime and a human reviewer need nothing but the module.
* The module stays small, cacheable and diffable, and its canonical rendering remains readable.
* Artefact integrity is checkable: the named-algorithm content hash gives a portable, comparable statement about the bytes.
* The memory budget can be checked against the declared byte sizes before any artefact is loaded.
* Artefacts are shared across modules instead of duplicated into each one.
* A version mismatch in any recorded schema version is detected explicitly rather than surfacing as a misinterpretation.

### 5.2 Costs and negative effects

* A module is not runnable in isolation: it carries a set of dependencies that must be resolved at execution time, and a missing dependency is a runtime failure rather than a build failure.
* Resolution and hash verification are runtime work on every execution, and must be designed so that verification does not dominate the cost of a small computation.
* The reference tuple is more verbose than a path, and requires the producer to compute and record hashes.
* Two artefact lifecycles now have to be coordinated: the module's version and the artefact's version are independent (ADR-0009), and a module may reference several artefact versions simultaneously.
* The embedding exception requires a stated reason, which is a small ongoing discipline on the producer side.
* A cached module must record the resolved identity of its references, otherwise cache hits can serve a module against different artefact bytes than it was validated against.

## 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| A module is analysed against a schema version it was not produced against. | The module records the IR schema, request schema, type-system, effect-set and resource-descriptor versions; the loader compares each against the toolchain's version and raises a diagnostic on mismatch. |
| An artefact is substituted between analysis and execution. | The content hash is verified before use, at resolution time, and a mismatch produces a structured `NOVA8xxx` error rather than a computation over unverified bytes. |
| The hash algorithm is changed by a toolchain update, silently invalidating comparisons. | The algorithm is named explicitly in the reference; a change of algorithm is a change of reference semantics and requires a format version bump. |
| Resolution and verification dominate small computations. | The resolution path is designed to cache verified artefacts by (identifier, version, hash) so that verification is paid once per artefact per environment, and this behaviour is asserted by a test. |
| Embedding creeps, and the module grows back toward the rejected design. | Embedding is bounded and requires a stated reason; a size bound on embedded content is part of the container specification, and the bound is enforced at write time. |
| A stale cache entry pairs a module with different artefact bytes. | The cache key includes the module's hash together with the resolved identity of every reference; a reference change invalidates the entry. |
| A module claims a capability it does not need, or omits one it does. | The capability manifest is generated from the module's own effect analysis and is checked against the resource declarations; the two must agree. |

## 6. Compliance check

* **Artefact check:** the `.nir` container specification must enumerate the required sections: module metadata, the five schema versions, the complete type table, resource declarations, the capability manifest, and the artefact reference table. Verify with `grep -rn "NIR" spec/ir/` — the container specification must define the magic bytes, the section list and the version fields.
* **Completeness check:** `grep -rn "type table\|type_table" spec/ir/` — the specification must state that the type table is complete and self-contained, and must not permit an external type-table reference.
* **Reference check:** `grep -rn "hash\|algorithm" spec/ir/` — the artefact reference must name the hash algorithm explicitly; a specification that states only "hash" without naming the algorithm is non-conforming.
* **Manifest check:** `grep -rn "nova.capabilities/1" spec/ir/` — the container must record the capability manifest that the runtime enforces, consistent with `PROJECT_SPEC.md` §5.3 (R4).
* **Consistency check:** the versions recorded in the container must match the schema ids `nova.ir/1` and `nova.request/1`, the type-system version of ADR-0021, the effect-set version covering `pure mem io fs net unsafe`, and the resource-descriptor version. Verify by inspecting the container writer and the loader for a shared constant table rather than duplicated literals.
* **Future test suite:** `tests/format/nir_self_contained.rs` — loads a `.nir` module with no external artefacts present and asserts that analysis, type validation, effect validation and budget validation all succeed, and that execution fails only at artefact resolution with a structured error.
* **Future test suite:** `tests/format/nir_reference_integrity.rs` — resolves a reference whose bytes do not match the recorded hash and asserts a structured `NOVA8xxx` error before any use of the artefact.
* **Future test suite:** `tests/format/nir_embedded_bound.rs` — asserts that content exceeding the specified embedded-size bound is rejected at write time.
* **Negative check:** `grep -rn "embed\|inline" spec/ir/` — every embedding allowance must be accompanied by the boundedness condition and the stated-reason requirement of §2.8; an unconditional embedding allowance is non-conforming.

## 7. Status notes

Approved (معتمد بالكامل) by directive of the project lead dated 2026-11-13, on the contents of the `.nir` container. The approval covers the self-describing requirement, the list of recorded schema versions, the complete type table, the resource declarations, the capability manifest, the reference tuple for external artefacts, hash verification before use, and the bounded embedding exception.

The approval does not assert that a container reader or writer exists, nor that any artefact resolution path has been implemented. The reference tuple's field set and the embedded-size bound are specified in this ADR as requirements; their concrete encodings belong to the `.nir` container specification, and this ADR should be revisited if that specification cannot express them without ambiguity. The decision interacts with ADR-0021 (the type-system version recorded here is the one that ADR-0021 defines), ADR-0024 (the canonical form of the module's contents), ADR-0025 (hash verification and artefact caching are part of the reproducibility obligations), and ADR-0009 (the independent versioning of the referenced artefact formats).
