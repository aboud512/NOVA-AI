# ADR-0019 — The IR is a typed, non-Turing-complete dataflow graph with bounded control regions

| Field | Value |
|---|---|
| **ID** | ADR-0019 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Ratified by the project lead (2026-11-12, selection D-02) and the pivot directive (2026-11-13). |
| **Scope** | The NOVA IR is a typed dataflow graph with bounded control regions and is deliberately not Turing-complete. |
| **Related** | ADR-0013, ADR-0016, ADR-0018, ADR-0025, ADR-0029 · `spec/ir/nir-format.md` · `ARCHITECTURE.md` §4 · `TENSOR_ENGINE_SPEC.md` |

## 1. Context

The IR is the central contract of the system (ADR-0013): everything the agent asks for is
lowered into it, the Optimizer rewrites it, the Runtime executes it, and the `.nir` container
stores it. Its shape therefore determines what can be validated, what can be optimised, what
can be cancelled, and what an agent can be told about its own work.

Two pressures pull in opposite directions on that shape.

**The expressiveness pressure.** The project must support from-scratch training, inference,
streaming data pipelines, and retry semantics. Training in particular involves loops,
conditionals, accumulating state across iterations, and data-dependent control flow. A
representation that can express nothing but straight-line tensor composition cannot express a
training step.

**The static-analysis pressure.** The IR is the contract with a machine consumer and the
artefact that must be provably bounded. The project wants to know, before execution, how much
memory a computation will need, how many iterations it can perform, whether it can be
cancelled, and whether it can be checked against the reference interpreter. Every one of those
questions is much easier to answer about a bounded graph than about a general program. The
project's architectural principle that memory is a budget rather than a heap (A4) depends on
being able to state a bound.

A general, Turing-complete IR resolves the expressiveness pressure by admitting arbitrary
recursion — which defeats the static-analysis pressure exactly where it matters, and does so
at the point where the machine consumer is least able to reason about what it has asked for.

The resolution is to distinguish *kinds* of control rather than to allow or forbid control in
general: a small set of region kinds, each with its own static discipline.

## 2. Decision

1. **The NOVA IR is a typed dataflow graph, not a general program.** Values flow between
   operations; operations are typed; the graph is subject to validation before execution.

2. **The IR provides the following region kinds:**

   | Region kind | Purpose | Static discipline |
   |---|---|---|
   | **Tensor-graph region** | Pure tensor operations — the bulk of the system. | No control flow beyond region structure; shapes and types are checked. |
   | **Bounded control region** | Loops and conditionals. | **Every** loop carries an explicit bound and a budget charge. |
   | **Specialised training-loop region** | The structure of a training step: forward, backward, optimiser update, loss accumulation, checkpointing points. | Iteration count is explicit or derived from a declared dataset length; state updates are declared; accumulator lifetimes are checked. |
   | **Runtime-orchestration region** | Sequencing of engine operations, retries, streaming data handling, checkpoint save/resume, cancellation and safepoint placement. | Retry counts are bounded; each retry carries a declared cost bound. |
   | **Declarative data-source specification** | How data is obtained and shaped — shard lists, tokenisation parameters, batching and shuffling policy, prefetch depth. | Contains **declarations only**; never dataset contents. |

3. **The IR is deliberately not Turing-complete.** Arbitrary imperative recursion is excluded.
   There is no unbounded loop, no unbounded recursion, and no mechanism to define an unbounded
   iteration from within the IR.

4. **The restriction must not prevent training or data processing.** This is a binding
   constraint on the region set: the specialised training-loop region and the runtime
   orchestration region exist precisely so that the excluded general recursion is not needed.
   If a workload can only be expressed with general recursion, the *region set* is deficient
   and must be extended by a superseding ADR — the restriction is not a licence to declare
   such workloads out of scope.

5. **Bounded control regions carry explicit bounds and budget charges.** A loop in the IR
   states its iteration bound and the resources it may consume; the validator checks the bound
   against the enclosing budget.

6. **Safepoints are part of the IR.** The IR marks the points at which execution may be
   suspended for cancellation and budget checks — region boundaries and points inside bounded
   loops (ADR-0018). Safepoints are a property of the representation, not an insertion by the
   runtime, so the reference interpreter and the native path agree on where interruption is
   permitted.

7. **Resource limits are declared in the IR.** Memory budgets, effect requirements and
   declared limits are carried by the IR as first-class declarations, which is what makes the
   IR self-describing (ADR-0029) and what allows a computation's cost to be assessed before
   it runs.

8. **The dataflow graph is optimisable.** Because the graph is typed, region-structured and
   free of unbounded control, the Optimizer can reason about it: fusion of elementwise
   chains, elimination of dead nodes, shape specialisation and constant propagation all have
   well-defined semantics (ADR-0016).

9. **The IR remains the single canonical representation.** The region structure does not
   create a family of parallel representations; all regions live in one IR with one schema
   (`nova.ir/1`) and one container (`.nir`).

## 3. Alternatives considered

| Alternative | Why rejected |
|---|---|
| General Turing-complete IR | Weakens static validation at the core of the system: bounds, budgets, cancellation points and termination would all become undecidable properties. Machine-generated graphs become harder to bound, and the guarantee that the runtime can refuse work it cannot afford (A4) degrades to a heuristic. It also makes the agent interface's central promise — knowing what will be executed before it runs — unverifiable. |
| Fully declarative IR with no control regions | Cannot express training loops, streaming data handling, retry semantics or checkpoint/resume control flow. Since from-scratch training is a vision invariant, a representation unable to express it would be a defect, not a simplification. |
| A general IR plus static annotations for the bounded cases | Equivalent in power to a general Turing-complete IR while adding annotation overhead; the annotations would be advisory unless the validator could enforce them, which it cannot in general. |
| A bytecode / instruction-stream IR | Loses the typed, region-structured, tensor-aware structure that the optimiser and the engines rely on; it also reintroduces an unbounded control-flow encoding by the back door. |
| Separating the tensor graph from a separate control IR | Two canonical representations, with the coordination between them unmodelled; it would also reintroduce the question of which one is authoritative, which ADR-0013 exists to settle. |
| Unbounded loops with a runtime-enforced iteration cap | The cap is not part of the artefact, so the bound is not visible to the validator, the Optimizer, the discovery document or the agent; it would be a runtime safety net masquerading as a static guarantee. |
| Making dataset contents part of the IR | The IR would become unbounded in size and would carry user data through the compiler and the container. The IR describes how to obtain and shape data, never the data itself. |
| Turing-complete IR with a separate "safe subset" | The subset would be the only region with guarantees, so the guarantee would not apply to the artefact as a whole; the same problem reappears in a different guise. |

## 4. Rationale

The decision turns on a distinction that is easy to state and hard to apply: *general
recursion is not the same capability as expressiveness*. A representation can be extremely
expressive while being non-Turing-complete, provided the constructs it offers are rich enough
for the domain and each carries its own static discipline.

For NOVA AI's domain, that richness is available. Training is not arbitrary recursion: it is
a loop with a known or declarable iteration count, a small set of state accumulators, and a
well-defined update rule — exactly a specialised training-loop region. Data processing is
streaming over a declared dataset with declared batching and prefetch — exactly a declarative
data-source specification plus a runtime-orchestration region. Retries are bounded counts with
declared costs. What none of these need is unbounded recursion.

The payoff is that every guarantee the project wants to make becomes checkable on the artefact
rather than on the running process. A validator can compute a bound on iterations; a runtime
can check a budget at a safepoint and refuse work it cannot afford; an agent can be told, from
the IR, that a request will terminate and roughly what it will cost; and the differential
testing regime can compare the reference and native paths at well-defined interruption points.
These properties are what make the agent interface a contract rather than an invocation
convention.

The inclusion of the specialised region kinds (rule 4) is the safeguard against the decision
degenerating into a restriction. Non-Turing-completeness is a design commitment, not a
licence to refuse work. If a legitimate workload cannot be expressed, the correct response is
to extend the region set with a new kind that carries its own static discipline — preserving
the property that matters — rather than to weaken the property by admitting general recursion.
Making that obligation explicit prevents the most likely failure mode of this decision, which
is gradual erosion under pressure.

Rule 5 (bounds and budget charges on every loop) is the practical enforcement point. An
unbounded loop is the single construct that would let a graph ignore its budget, and making
the bound a required field of the construct means that a graph with unbounded control cannot
even be constructed, rather than being constructed and then caught at run time.

Safepoints as IR properties (rule 6) deserve particular attention because they determine
whether cancellation can be uniform across execution paths. If safepoints were inserted by the
runtime at its own discretion, the reference interpreter and the native kernels would have
different interruption points and cancellation semantics would diverge — a divergence that
differential testing would flag intermittently and that would be hard to diagnose. Making them
explicit in the representation removes the class of problem.

Finally, rule 2's data-source specification being declarative-only is what keeps the IR
bounded in size and keeps user data out of the compiler's outputs and the `.nir` container. It
also preserves the project's separation between the compute system and the data it consumes.

## 5. Consequences

### 5.1 Positive

* Bounds, budgets, termination and cancellation points are properties of the artefact and can
  be validated statically, which strengthens the "memory is a budget" principle at the level
  where it matters — before execution.
* The IR remains optimisable in a way a general IR does not permit: fusion, dead-code
  elimination and shape specialisation have well-defined semantics over a bounded graph.
* The machine consumer can be told what will happen before it happens, which is the basis for
  the discovery contract in ADR-0015 and for the central-contract property in ADR-0013.
* Cancellation is uniform across the reference and native execution paths because safepoints
  are explicit.
* Training, inference and streaming data processing are all expressible, so the non-Turing
  restriction costs no required capability.
* The representation stays small enough to remain publishable and inspectable, which keeps the
  auditing property intact.

### 5.2 Costs and negative effects

* The region set is a designed surface: each kind needs a specification, a validator, a
  lowering rule, a reference-execution rule, and a native execution rule. That is five
  obligations per kind, and adding a kind later is proportionally expensive.
* Some workloads that a general IR could express — unbounded search, arbitrary recursive
  algorithms, dynamically generated control flow — cannot be expressed at all. If a user needs
  them, the answer is a separate mechanism outside NOVA AI, not a workaround inside it.
* The IR becomes more verbose, because bounds, budget charges and safepoints are explicit.
  This is a real cost for hand-authored IR, though it is largely invisible to agents, which
  compose Structured Requests rather than IR.
* Two optimisations that are easy in a general IR — loop unrolling decisions driven by
  unknown trip counts, and control-flow simplification across unbounded constructs — are
  restricted.
* The specialised training-loop region encodes a particular model of training; a training
  scheme that does not fit the region shape would require extending it.
* The restriction places a permanent tax on the compiler: every new IR feature must be
  re-checked against the non-Turing-completeness property, so the property needs an
  executable check rather than a review convention.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| The region set is extended until it is Turing-complete in all but name. | Each new region kind must carry its own static discipline — an explicit bound or a declared cost bound — as a condition of admission, and the admission is recorded in a superseding ADR. |
| A required workload cannot be expressed and the project declares it out of scope. | Rule 4 states that extension of the region set is the required response; the constraint is on the *form* of the extension, not on whether it happens. |
| The validator fails to enforce loop bounds. | Bounds are required fields of the bounded control region, so a loop without one is a validation error rather than a run-time check; the validator's negative test suite covers missing and inconsistent bounds. |
| Safepoint placement differs between the reference and the native path. | Safepoints are explicit in the IR, so both paths interrupt at the same declared points; the differential-testing corpus includes cancellation-interleaved cases. |
| The non-Turing-completeness property erodes through unrecorded exceptions. | A future conformance suite (working name `tests/ir/non_turing.rs`) is expected to assert that every construct admitted to the IR schema carries a bound or a declared cost, and that the validator rejects an unbounded loop. |
| The IR's verbosity penalises machine-generated requests. | Agents compose Structured Requests rather than IR, and the lowering path computes bounds and charges; verbosity in the IR is not exposed to the request composer. |
| The specialised training-loop region encodes one training model too rigidly. | The region is specified in terms of the training steps it must support (forward, backward, optimiser update, accumulation, checkpointing); an incompatible scheme is handled by extending the region rather than by generalising the IR into unbounded control. |

## 6. Compliance check

Verification is by specification inspection and, later, by IR conformance testing, executed as
the following procedures (not recorded outcomes):

1. **The region kinds are specified.** Procedure: inspect `spec/ir/nir-format.md` and the
   compiler specification for the region set — tensor-graph, bounded control, specialised
   training-loop, runtime-orchestration, and declarative data-source specification — and
   confirm that each is described with its static discipline.
2. **Bounded control requires explicit bounds.** Procedure: confirm that the bounded control
   region requires an explicit iteration bound and a budget charge as mandatory fields, and
   that the validator's specification rejects a loop that omits them.
3. **No unbounded control construct exists in the schema.** Procedure: inspect the IR schema
   for any loop or recursion construct without a bound; none may exist.
4. **Safepoints are an IR property.** Procedure: confirm the IR schema carries safepoint
   markers at region boundaries and inside bounded loops, and that both the reference
   interpreter and the native path specification interrupt at exactly those points.
5. **Declarative data sources only.** Procedure: confirm that the data-source region carries
   declarations — shard references, tokenisation parameters, batching, prefetch — and that
   the schema has no field for dataset contents.
6. **Resource declarations are present.** Procedure: confirm the IR carries memory budgets,
   effect requirements and declared limits, consistent with ADR-0029's self-describing
   requirement.
7. **The IR remains single and canonical.** Procedure: confirm one schema identifier
   (`nova.ir/1`) and one container (`.nir`, magic `NIR\x01`) cover all region kinds.
8. **Future automated check.** A future IR conformance suite (working name
   `tests/ir/regions.rs`) is expected to assert that every region kind in the schema has a
   validation rule, a lowering rule and a reference-execution rule, that every bounded loop
   in a corpus is rejected when its bound is removed, and that the corpus of test IR contains
   at least one instance of each region kind.

## 7. Status notes

* **Approved in full.** Ratified by the project lead (2026-11-12, selection D-02) and
  reinforced by the pivot directive (2026-11-13).
* **Approved content.** The IR is a typed dataflow graph; the region set and each region's
  static discipline; the deliberate non-Turing-completeness; the obligation that training and
  data processing remain expressible; explicit loop bounds and budget charges; safepoints as
  IR properties; declared resource limits; and the single canonical representation.
* **Not decided here.** The precise opcode set within each region kind, the exact spelling of
  bounds and charges in the schema, the safepoint density heuristic, and the detailed
  validation rules — these belong to `spec/ir/nir-format.md` and the compiler and runtime
  specifications.
* **Extension policy.** Adding a region kind is a schema change and requires a superseding
  ADR that states the new kind's static discipline. Adding a kind without a bound or a
  declared cost bound is out of process.
* **Dependencies.** Depends on ADR-0013 for canonicality and publication; enables ADR-0016
  (bounded graph → well-defined fusion and specialisation) and ADR-0018 (safepoint-bounded
  cancellation). ADR-0029 supplies the in-band metadata that makes these declarations
  self-contained.
* **Evidence discipline.** This ADR makes no performance or capability claim. It fixes the
  shape of the representation; the cost of that shape is to be measured under ADR-0011.
