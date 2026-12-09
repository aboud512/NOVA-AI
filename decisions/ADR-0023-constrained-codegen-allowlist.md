# ADR-0023 — Constrained native code generation for agent-submitted graphs

| Field | Value |
|---|---|
| **ID** | ADR-0023 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Ratified by the project lead, session of 2026-11-13, by transcription of the session brief (see decisions/README.md §Change log). |
| **Scope** | Agent-submitted graphs may reach native code only through a versioned allow-list of fusable patterns; everything else executes through engine kernels. |
| **Related** | ADR-0013, ADR-0016, ADR-0022, ADR-0024, ADR-0026, ADR-0027 · `PROJECT_SPEC.md` §5.2 (C9) · `ARCHITECTURE.md` §3.4, §13 |

## 1. Context

NOVA's Native Code Generator is project-owned. ADR-0016 settled its phased role, beginning with kernel synthesis. Its input is the NOVA IR produced by the Compiler and Optimizer, and its output is native code executed under the NOVA ABI v0.

The question this ADR addresses is narrower than "how should the Native Code Generator work". It is: **when the origin of an IR module is an agent submission rather than a project-owned source artefact, what may be turned into native code?**

This matters because the caller of the Agent Interface is probabilistic. ADR-0026 places the AI Model and the Agent Host outside NOVA and makes NOVA's core fully usable with no model present — which is exactly why the boundary must be enforced by NOVA itself. NOVA cannot reason about the intent behind a submission. It can only reason about the structure of the submission. So the safety property must be structural.

Three kinds of risk are visible at the boundary:

* **Unbounded native code generation.** A submitted graph can express an enormous number of distinct operation sequences. Each distinct sequence that reaches the code generator is a distinct artefact to compile, validate and debug. If the set is unbounded and driven by a probabilistic caller, the compiler surface becomes unpredictable.
* **Injection of opaque code.** If a submission can carry inline assembly, a foreign function reference, or an opaque blob that the type system and effect system cannot describe, then all static guarantees about the module — typing, effect checking, capability checking — stop applying to it.
* **Inconsistent execution paths.** If some agent-submitted graphs are compiled natively and others are not, depending on which pattern they happen to match, then the behaviour of the system is not predictable from the submission, and the verification story of ADR-0025 becomes much harder to state.

## 2. Decision

**Proposal:** agent-submitted graphs may be lowered to native code **only** when their shapes fall inside an allow-listed set of fusable patterns. Everything else executes through the project-owned engine kernels.

**1. The allow-list.** The allow-list is a versioned artefact. Its initial proposed contents are:

| Pattern | Description |
|---|---|
| Elementwise chains | Fusable sequences of elementwise operations over matching shapes, where each operation is one the tensor engine already implements. |
| Reductions | Fusable reduction operations over a stated rank, with a stated reduction order. |
| Fixed-shape GEMM | Matrix multiplication over statically known shapes that fit the engine's blocked layout rules. |

The allow-list is expressed in the type lattice of ADR-0021 and in the operation vocabulary of the IR, so a pattern match is a typed decision, not a textual heuristic.

**2. Versioned and part of the capability surface.**

* The allow-list carries its own version, recorded in the `.nir` container alongside the other schema versions required by ADR-0029.
* The allow-list version is exposed through the discovery surface of the NOVA Agent Interface, so an agent can determine in advance which submissions will be compiled natively and which will fall back to engine kernels.
* Because the allow-list participates in the capability surface, the set of patterns may be extended or narrowed by decision, and narrowing it is a supported operation that changes capability, not a silent behaviour change.

**3. Default fallback.** A graph that does not match an allow-listed pattern is **not an error**. It is executed through the engine kernels. The tier of execution is therefore a property of the submission's structure, observable in advance, and recorded in the result and in the event stream.

**4. No injection channels.** Agents may not inject:

* inline assembly in any form,
* opaque foreign code or foreign function references,
* arbitrary linker or section directives,
* any construct outside the type lattice, the effect lattice and the operation vocabulary of the IR.

Any submission attempting this is rejected during validation with a diagnostic in the `NOVA3xxx` (effects/capabilities) or `NOVA5xxx` (IR/lowering) range.

**5. Structural trust boundary.** The allow-list is the trust boundary, and it is enforced by project-owned components — the Compiler, the Optimizer, the Native Code Generator and the Runtime — on the NOVA side. The Agent Host enforces the coarse-grained permissions around submission (ADR-0026); NOVA enforces the fine-grained structural rule. Neither substitutes for the other.

**6. Same semantics either way.** A graph executed through engine kernels and the same graph executed natively must agree within the tolerances of ADR-0025. The fallback is a difference in execution strategy, never a difference in semantics.

## 3. Alternatives considered

* **Unrestricted codegen for agents.** Rejected: unbounded native code generation from a probabilistic caller. The set of compilable artefacts is not bounded by the interface, the compiler's behaviour becomes unpredictable from the submission's structure, and the verification corpus of ADR-0025 cannot be exhaustive.
* **No codegen for agents at all.** Rejected: forfeits fusion benefits on the target devices. The hardware profiles HP-LEGACY, HP-SKY, HP-MODERN, HP-ARM and HP-TINY span a wide capability range, and the whole point of the native path is that fusable patterns are handled where the hardware can exploit them.
* **Agent-supplied native code or inline assembly.** Rejected: it voids the type and effect guarantees for exactly the submissions least likely to be correct, and moves the safety boundary from a checkable structural rule to a review of arbitrary machine code.
* **Structural analysis of the submission to decide fusability, without a fixed allow-list.** Rejected: unbounded in the same way as unrestricted codegen. The decision must be decidable by lookup against a versioned table, not by unbounded reasoning about a submitted graph.
* **Codegen decided per submission by the Agent Host.** Rejected: the Agent Host is outside NOVA (ADR-0026) and is a probabilistic caller itself; making it the author of the trust rule defeats the purpose. The rule must live in NOVA's own code.
* **Allow-list as a fixed, unversioned list.** Rejected: it would become a silent compatibility trap, since a submission's execution path would change with a toolchain update and nothing in the container would record why.

## 4. Rationale

The allow-list is a compromise chosen over both extremes, and the compromise is defensible because it aligns the trust boundary with a place where NOVA already has strong static machinery.

A fusable pattern — an elementwise chain, a reduction, a fixed-shape GEMM — is precisely a shape for which NOVA already knows: the operation set, the tensor layouts involved, the numeric tolerances to apply, and the reference implementation in the Scalar tier of ADR-0027. Pattern membership is therefore decidable from the type table and the operation vocabulary alone. That means the decision "native or engine kernels" is a *typed, versioned, lookup* — not a judgement call, and not a function of how large or strange the submission is.

At the same time, the fallback path is not a penalty: engine kernels are project-owned, memory-budget-aware, and themselves SIMD-dispatched across the Scalar, SSE2 and AVX2 tiers. An agent whose graph does not match the allow-list still gets correct, budgeted, fast-enough execution; it simply does not get a bespoke fused artefact.

Making the allow-list versioned and part of the capability surface closes the auditability gap. The pattern list, the container's record of it, and the discovery surface's report of it together mean that the execution path of any submission can be determined in advance from its canonical rendering (ADR-0024), which is exactly the property an audit of an agent's behaviour needs.

## 5. Consequences

### 5.1 Positive

* The set of natively compiled artefacts reachable from agent submissions is bounded, versioned and inspectable.
* Static guarantees — typing, effect checking, capability checking — continue to hold for every agent submission, because no opaque construct is admitted.
* The allow-list is a single place where fusion policy lives, decoupled from the request schema and from the compiler internals.
* Execution path is predictable from the submission and observable in advance, which supports both agents and auditors.
* The fallback path is always available, so no submission is ever rejected solely for failing to match a pattern.

### 5.2 Costs and negative effects

* The allow-list must be maintained: each pattern needs a definition, a typing rule, a reference implementation, a tolerance entry in the ADR-0025 tolerance tables, and a conformance test.
* Agent submissions outside the allow-list get no bespoke fusion, so their performance differs from the natively compiled path. This difference must be documented so that agents do not form incorrect expectations.
* The versioned allow-list adds a compatibility dimension to the container: a `.nir` module records which allow-list version it was built against, and a version mismatch has consequences for execution.
* Two execution paths must be kept semantically equivalent, which is a standing cost that falls directly on the verification stack of ADR-0025.
* The pattern language itself becomes a specification surface that needs a version of its own, which is a real ongoing tax.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| The allow-list grows without bound and becomes unrestricted codegen by another route. | Each new pattern requires an ADR or an amendment to this one, and must state its typing rule, its reference implementation and its tolerance entry. |
| The pattern matching is imprecise and misclassifies a graph. | Pattern matching is defined over the type table and operation vocabulary, not over textual structure; a graph either has a well-typed pattern image or it does not. |
| The native and engine paths diverge numerically. | Cross-path agreement is a required case of the differential testing of ADR-0025, within the per-operation tolerance tables. |
| A future legitimate need appears outside the allow-list and the only escape is to relax the rule informally. | The escalation path is explicit: a new pattern goes through this ADR, and the fallback remains available meanwhile. |
| The allow-list version in the container is ignored by the loader. | The loader validates the recorded version against the toolchain's version and raises a `NOVA5xxx` or `NOVA8xxx` diagnostic on mismatch rather than proceeding silently. |
| Capability framing is misused to claim a security boundary that it is not. | The allow-list is a *structural* trust boundary, not a sandbox; the process-level isolation controls remain those of the Security Model, and this ADR does not relax them. |

## 6. Compliance check

* **Artefact check:** a versioned allow-list artefact must exist and be referenced by the Compiler and the Native Code Generator. Verify with `grep -rn "fusable\|allowlist\|allow_list" spec/ compiler/` — every reference must resolve to the single versioned definition, and `grep -c` over the pattern definitions must show one list, not per-module copies.
* **Negative check:** `grep -rn "asm\|inline_asm\|foreign\|extern" spec/ir/` must find no construct that lets a Structured Request carry native or opaque code; such a construct, if added, must be accompanied by an amendment to this ADR.
* **Container check:** `grep -rn "allowlist_version\|allow_list_version" spec/ir/` must show the version recorded in the `.nir` container per ADR-0029, and the IR schema `nova.ir/1` must list it among the schema versions.
* **Discovery check:** the Agent Interface discovery surface must report the allow-list version; verify in the discovery section of the Agent Interface specification.
* **Future test suite:** `tests/codegen/allowlist_match.rs` — asserts that each allow-listed pattern is recognised for a matching graph and that the container records the expected allow-list version.
* **Future test suite:** `tests/codegen/allowlist_fallback.rs` — asserts that a graph outside the allow-list is accepted, executed through engine kernels, and reported as such in the result and the event stream rather than rejected.
* **Future test suite:** `tests/codegen/agent_submission_paths.rs` — asserts native-path and engine-path execution of the same submitted graph agree within the ADR-0025 tolerance table.

## 7. Status notes

Approved. This ADR records an approved decision; it does not assert that an allow-list exists, that any pattern has been implemented, or that any fusion has been demonstrated. No performance characteristic of any listed pattern is claimed here, and no claim is made that any target has been reached.

The decision interacts with ADR-0016, which fixes the Native Code Generator's phased role, and with ADR-0027, which fixes the execution tiers. It depends on ADR-0021, since pattern matching is defined over the shared type lattice, and on ADR-0022, since both tiers of the agent interface are subject to it. It also interacts with the Security Model: the allow-list is a structural control, and the process-level isolation controls remain independent of it. If a future requirement cannot be met inside the allow-list, the correct response is to extend the allow-list through this ADR rather than to add a side channel.
