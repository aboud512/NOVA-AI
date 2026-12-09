# ADR-0016 — Native Code Generator: phased role (kernel synthesis first)

| Field | Value |
|---|---|
| **ID** | ADR-0016 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Ratified by the project lead (2026-11-12, selection D-01). |
| **Scope** | The Native Code Generator is retained with a phased role: kernel synthesis first, whole-program native backend optional and measurement-gated. |
| **Related** | ADR-0013, ADR-0019, ADR-0025 · `COMPILER_SPEC.md` · `TENSOR_ENGINE_SPEC.md` · `ARCHITECTURE.md` §3.2 |

## 1. Context

The project has two execution paths that must agree: the Semantic Reference, a reference
interpreter over the NOVA IR, and a native path that compiles to machine code. The native path
is what makes the project meaningful on its target devices — a CPU-only, RAM-constrained
machine is exactly the place where a fused native kernel matters and an interpreted tensor
operation does not.

The pre-pivot architecture proposed a full native backend: legalisation to a low-level IR,
instruction selection, register allocation, scheduling and emission, for *arbitrary* graphs.
That is the highest-cost option in the whole system, and it is aimed at a general-purpose
compiler problem that the project's actual workloads do not pose. The dominant work in NOVA AI
is not arbitrary user code; it is a small number of highly repetitive numerical shapes:
fused elementwise chains, GEMM/GEMV inner loops, reduction and norm kernels, and training
inner loops over a fixed set of tensor ops.

The IR is graph-oriented and tensor-aware (ADR-0013, ADR-0019). The workloads it carries are
therefore structurally regular. Paying whole-program codegen costs across that regularity is
poorly matched to the problem.

There is also a constraint of a different kind: the native path must never become a source of
*silent* divergence from the reference. The reference interpreter is a differential-testing
oracle, not an absolute guarantee of correctness, so it is the only available ground truth.
Whatever the native path does, it must be checkable against that oracle within a defined
tolerance.

## 2. Decision

1. **The Native Code Generator is retained as a project-owned component.** It is not deferred,
   not outsourced, and not replaced by an external toolchain. `PROJECT_SPEC.md` §9 (X1, C9)
   forbids LLVM/Clang in the code-generation path, and that constraint continues to hold.

2. **Its role is phased.**

   | Phase of codegen | Scope | Status |
   |---|---|---|
   | Phase 1 of codegen — **kernel synthesis** | Generates specialised native code for a bounded, allow-listed set of patterns: fused elementwise chains and training inner loops. | **Normative for the first codegen phase.** |
   | Later — **whole-program native backend** | Compiles arbitrary graphs to machine code via a general backend (legalisation, instruction selection, register allocation, scheduling, emission). | **Optional path, pursued only if measurements justify it.** |

3. **Kernel synthesis draws from an allow-listed pattern set.** A pattern is admitted only if
   it is a recurring shape with a clear correctness contract and a measurable benefit. The
   allow-list is a reviewable artefact; admitting a pattern is a project decision, not an
   emergent consequence of the optimiser.

4. **Generated kernels are ordinary project code.** They are versioned, they have a scalar
   reference implementation, they carry a machine-readable accuracy specification, and they
   have a benchmark entry — consistent with the architectural principle that kernels are
   versioned and testable (`ARCHITECTURE.md` §1, A5).

5. **Execution tiers remain as defined.** Scalar (reference), SSE2, AVX2 (FMA), with AVX-512 as
   an optional future tier and NEON as a future tier. Kernel synthesis participates in this
   dispatch structure; it does not bypass it. Dispatch must always be able to fall back to a
   correct, slower tier.

6. **The whole-program backend is gated on measurement.** It is pursued only if measurements
   show that the kernel-synthesis path leaves performance on the table that matters for the
   project's objectives — i.e. only if a whole-program backend would measurably improve the
   user-visible outcome on the relevant hardware profiles. The decision to pursue it requires
   its own ADR, supported by recorded benchmarks under ADR-0011.

7. **Agreement with the reference is a hard requirement.** The Semantic Reference and the
   native kernels must agree within the tolerance table defined in ADR-0025. A native path
   that cannot be shown to agree with the reference within tolerance is not shippable, no
   matter how fast it is.

8. **The native path never bypasses validation.** Generated code is produced from IR that has
   been validated and lowered; it is not an independent execution path that could accept
   unvalidated input (ADR-0013).

## 3. Alternatives considered

| Alternative | Why rejected |
|---|---|
| Whole-program codegen only | Highest cost, weakest fit with the graph-oriented IR and with the regular, repetitive workloads the project actually runs. It also front-loads the register allocator and scheduler — the two components most likely to produce subtle miscompiles — before any of the engine-level value has been demonstrated. |
| No native codegen at all | Forfeits fusion and CPU efficiency on exactly the devices the project targets. It would also make the project's central claim (efficiency on weak hardware) untestable, since an interpreter cannot demonstrate the memory and throughput behaviour the vision invariants depend on. |
| Kernel synthesis only, permanently | Not rejected on merit, but it is too strong a commitment at this point: it forecloses a path that may become the right one, and it converts an open engineering question into a permanent constraint. The phased structure keeps the option open without taking it. |
| A general-purpose external compiler (LLVM, Cython, etc.) in the core path | Violates the independence constraint and the project-owned core invariant; it would also make the NOVA ABI and the IR the only things the project actually owns, while the performance-relevant core is outsourced. |
| Generate native code for any pattern the optimiser produces, with no allow-list | The pattern set would grow without review, each new pattern adding an untested correctness surface and a new divergence risk from the reference; the allow-list makes the addition of correctness surface an explicit, reviewable act. |
| Trust the native path without a reference comparison | The reference interpreter is the only available oracle; without the comparison there is no way to distinguish a fast wrong kernel from a fast right one, and numerical drift is undetectable. |

## 4. Rationale

The decision follows from the shape of the problem, not from a general preference for
simplicity. NOVA AI's numerical work is concentrated in a small number of operator patterns
that occur over and over across models, architectures and datasets. A whole-program backend
earns its cost when the program space is irregular and general; when the program space is
dominated by a handful of recurring shapes, targeted synthesis reaches the same performance
outcome for a fraction of the effort and a fraction of the miscompile surface.

This matters doubly given the project's memory-constrained target. Fusion is not only a
throughput win: fusing elementwise chains eliminates intermediate allocations, which directly
serves the RAM-efficiency invariant that the project exists to satisfy. The cheapest way to
capture that win is a kernel synthesiser that knows the recurring shapes, not a general
backend that must handle everything.

Phasing also protects the differential-testing story. A kernel synthesiser with an
allow-listed pattern set has a bounded, enumerable correctness surface: for each admitted
pattern there is a scalar reference, an accuracy specification and a tolerance entry. A
whole-program backend has an effectively unbounded correctness surface, spread across
instruction selection, register allocation, scheduling and emission. Introducing the
unbounded surface before the bounded one is proven would be a poor ordering of risk.

The gating of the whole-program backend on measurement is what keeps the decision honest. The
question "is a general native backend worth it?" is not answerable by argument; it is
answerable by comparing measured outcomes on the hardware profiles that matter. Recording that
condition in the ADR means the question stays open and must be answered with evidence when it
is raised, rather than being settled by whoever argues hardest.

Finally, the requirement that the native path agree with the Semantic Reference within the
ADR-0025 tolerance table reflects the role of the reference: it is a differential-testing
oracle, not an absolute guarantee. Because the oracle is itself an implementation, agreement
between it and the native path is evidence rather than proof — which is precisely why the
tolerance must be explicit, per operator, and enforced by a test that runs on every change.

## 5. Consequences

### 5.1 Positive

* The first codegen phase targets the workloads that dominate the project's actual use, and
  does so with the smallest possible correctness surface.
* Fusion of elementwise chains removes intermediate allocations, supporting the RAM-efficiency
  invariant directly.
* Register allocation, scheduling and the general backend — the most error-prone components —
  are deferred until the project has evidence that they are needed.
* Every admitted kernel pattern has a bounded, testable correctness surface with a scalar
  reference and a documented tolerance, which keeps the differential-testing regime practical.
* The whole-program path remains available as an option, so the decision is reversible under
  evidence rather than final by default.
* The project keeps ownership of the code-generation path, preserving the independence
  constraint and the project-owned core invariant.

### 5.2 Costs and negative effects

* Kernel synthesis requires a pattern-matching and fusion framework in the optimiser that
  must be developed, specified and tested — this is not a trivial component, and it is work
  that a general backend would partly have absorbed.
* Not every graph is a kernel; workloads that are irregular or control-heavy will execute
  through the slower path, and the boundary between the two must be designed carefully to
  avoid a large performance cliff.
* The allow-list introduces a maintenance and review obligation: pattern admission, regression
  testing per pattern, and removal of patterns that stop paying for themselves.
* If a whole-program backend is later adopted, the project pays both costs — the synthesis
  framework and the general backend — unless parts of the former are subsumed.
* The phased structure makes the roadmap less legible: two codegen paths must be described to
  stakeholders, and the second has no committed schedule.
* Restricting synthesis to allow-listed patterns means some opportunities for fusion are
  declined, and each refusal is a deliberate decision that must be recorded rather than a
  silent omission.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| A generated kernel diverges numerically from the reference. | Every admitted pattern has a scalar reference, a machine-readable accuracy specification and an entry in the ADR-0025 tolerance table; a conformance test compares reference and native output per op and per tier. |
| The synthesis path cannot cover the workloads that matter, and performance stalls. | The whole-program backend remains an option gated on measurement, so the gap is detectable and addressable without a re-architecture. |
| The pattern set grows without review, inflating the correctness surface. | Admission to the allow-list is an explicit reviewable decision, and the set is a versioned artefact. |
| An AVX2 or future tier is selected on a CPU that lacks the instruction set. | Dispatch always has a correct fallback tier; kernel selection is keyed by the canonical hardware profile feature set, and an unknown or mis-detected CPU degrades to the scalar/SSE2 path rather than failing. |
| Fusion changes numerical results through reassociation. | Reassociation-sensitive patterns are either excluded from the allow-list or carry an explicit tolerance entry; fusion is not applied blindly. |
| The "optional" whole-program backend is quietly de facto-committed by roadmap pressure. | Its status is stated in this ADR and its adoption requires a superseding ADR supported by recorded benchmarks under ADR-0011. |

## 6. Compliance check

Verification is by specification inspection and later by kernel conformance testing,
executed as the following procedures (not recorded outcomes):

1. **Phased structure is stated.** Procedure: inspect `COMPILER_SPEC.md` and confirm that the
   codegen section distinguishes the kernel-synthesis phase from the optional whole-program
   backend, and that the latter is marked optional and measurement-gated.
2. **Pattern allow-list exists and is versioned.** Procedure: inspect the optimiser/codegen
   specification for an enumerated, versioned list of admitted patterns covering fused
   elementwise chains and training inner loops.
3. **No external toolchain in the core path.** Procedure:
   `grep -rniE "\bllvm\b|\bclang\b" --include="*.md" .` and confirm every occurrence is a
   prohibition, a reference or a comparison, never a dependency in the code-generation path.
4. **Tiers and fallback are specified.** Procedure: inspect `TENSOR_ENGINE_SPEC.md` and
   `ARCHITECTURE.md` §7 and confirm the execution tiers (Scalar reference, SSE2, AVX2 with
   FMA, AVX-512 optional future, NEON future) and the mandatory safe fallback to a correct
   tier are stated.
5. **Reference agreement is required.** Procedure: inspect ADR-0025 and the accuracy
   specification referenced by it, and confirm that every kernel in the allow-list has a scalar
   reference and a tolerance entry, and that the conformance test is named.
6. **Validation precedes code generation.** Procedure: confirm in the compiler pipeline
   description that codegen consumes only IR that has passed validation and lowering
   (ADR-0013).
7. **Future automated check.** A future kernel conformance suite (working name
   `tests/codegen/kernel_conformance.rs`) is expected to assert, for every pattern in the
   allow-list and every available execution tier, that the native output matches the scalar
   reference within the tolerance table of ADR-0025.

## 7. Status notes

* **Approved in full.** Ratified by the project lead (2026-11-12, selection D-01).
* **Approved content.** The retention of the Native Code Generator as a project-owned
  component, the phased role, kernel synthesis as the first codegen phase, the allow-listed
  pattern set, the tier structure with mandatory fallback, the requirement of agreement with
  the Semantic Reference within the ADR-0025 tolerance table, and the measurement gate on the
  whole-program backend.
* **Not decided here.** The specific pattern set, the fusion algorithm, the code-generation
  strategy for each admitted pattern, the object format and the linking model, and the
  conditions under which a whole-program backend would be adopted.
* **Dependencies.** Depends on ADR-0013 for the canonical IR and ADR-0019 for the IR's
  graph-oriented, bounded shape; the reference-agreement requirement is defined in ADR-0025.
* **Re-review trigger.** A future ADR is required to adopt a whole-program native backend,
  and it must cite measured evidence under ADR-0011 showing that the synthesis path leaves
  material performance on the table.
* **Evidence discipline.** This ADR makes no performance or capability claim. It states which
  mechanisms must exist and what evidence would be needed to proceed; it does not assert that
  any of them has been built or measured.
