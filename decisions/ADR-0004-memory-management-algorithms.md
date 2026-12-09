# ADR-0004 — Memory management algorithms: arenas, pools, paged regions, no garbage collector

| Field | Value |
|---|---|
| **ID** | ADR-0004 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Ratified by the project lead, session of 2026-11-13, by transcription of the session brief (see decisions/README.md §Change log). |
| **Scope** | The allocation strategy used by the NOVA Memory Engine: arena, pool, file-backed and paged allocators, the budget hierarchy, the failure mode, and the explicit exclusion of a garbage collector. |
| **Related** | ADR-0005, ADR-0006, ADR-0007, ADR-0010 · `MEMORY_ENGINE_SPEC.md`, `RUNTIME_SPEC.md`, `TENSOR_ENGINE_SPEC.md`, `INFERENCE_ENGINE_SPEC.md`, `SECURITY_MODEL.md` |

## 1. Context

NOVA AI's reason to exist is running and training neural models on CPU-only, RAM-constrained machines, where the binding constraints are weight residency, KV-cache growth, and activation memory — not raw arithmetic. A memory design that cannot state, before an operation starts, how many bytes the operation will need, cannot keep a workload inside a fixed budget. Nor can one whose peak resident set size is decided by a collector's heuristics rather than by the program's own accounting.

The project targets that include running a 1 B-parameter INT4 model on a 4 GB device and training a small model entirely within 4 GB RAM are **research targets, not proven capabilities**; no memory behaviour is claimed here to have been measured. The memory *algorithm* must nevertheless be chosen so that those targets remain reachable, because a design that cannot bound its own footprint cannot reach them regardless of how good the kernels are.

The candidate designs were: a tracing garbage collector; general-purpose system allocation throughout; a single allocator strategy; or a composed set of allocators matched to distinct lifetime classes.

## 2. Decision

The decision recorded here is a **proposal**; it is not in force until this ADR is ratified.

### 2.1 Four allocation strategies, matched to lifetime classes

| Strategy | Used for | Shape |
|---|---|---|
| **Bump arena** | per-thread and per-module transient data | allocate-forward pointer; free is a bulk arena reset; no per-object free |
| **Slab pool** | reusable fixed-size buffers, in particular activation buffers | free lists per size class; buffers are recycled rather than returned to the OS |
| **File-backed weight arena** | model weights | `mmap` of the `.nvm` file; pages are faulted in lazily; page residency is charged to the budget as pages are touched |
| **Paged region** | KV cache | fixed-size pages in a region; prefix sharing between sequences; eviction under pressure; optional quantised page format |

### 2.2 Hierarchical budgets with pre-flight reservation

Budgets are hierarchical: **process → model → layer → op**. An operation reserves what it needs *before* it starts; if the reservation cannot be granted at any level of the hierarchy, the operation does not begin. Budget accounting is the mechanism by which a workload stays inside a device's RAM, and it is the reason the allocator strategy above is chosen rather than a general-purpose heap.

### 2.3 Memory-pressure detection and degradation

The engine monitors pressure signals (resident-set size relative to budget, page-fault rate on the weight arena, pool reuse ratio, allocator metrics) and degrades gracefully — for example by reducing KV page residency, by shedding cached activations, or by reducing the working set — before reaching the hard limit. Degradation is a policy decision and must be observable in the engine's metrics; silent degradation is not acceptable.

### 2.4 Safe failure

When a reservation cannot be granted, the engine returns a structured **`OutOfBudget`** error (a `Result<T, E>` value) that reports the requested bytes, the available bytes, the budget level that refused, and the request that triggered it. The error codes for memory and budget conditions live in the `NOVA4xxx` range (ownership / memory / budgets). The engine never aborts on a budget refusal, and never silently proceeds past a reservation it could not obtain.

### 2.5 No garbage collector

**NOVA does not implement a tracing garbage collector.** A collector would defeat the deterministic budget guarantees: peak resident set size would become a function of collector heuristics and of allocation history rather than of the program's declared working set, and pauses would be inserted at points the program cannot predict or budget for. The no-collector rule is also a language-level rule, not only an engine-level one: memory is linear and explicitly managed in NOVA itself.

## 3. Alternatives considered

| Alternative | Outcome | Reason |
|---|---|---|
| **Tracing garbage collector** | Rejected | Unpredictable peak RSS, un-budgetable pauses, and no guaranteed budget — precisely the three properties the RAM-constrained research targets depend on. A GC would also have to be re-implemented and tuned for the compiler and runtime themselves, in a system whose entire premise is predictable resource control. |
| **System `malloc` for everything** | Rejected | Fragmentation and copy overhead dominate for workloads with many small, short-lived, high-churn buffers (activations, KV pages). It also gives the program no account of its own footprint, which is what the budget hierarchy is for. |
| **Slab pools only, without arenas** | Rejected | Long-lived and transient lifetimes differ in shape: long-lived data (weights) needs residency control and lazy paging, while transient data (activations) needs cheap allocation and bulk reclamation. A single strategy forces one of the two to pay the other's cost. |
| **A garbage-collected variant of NOVA as a separate profile** | Not decided here | The architecture document already excludes a GC variant from v1. If one is ever proposed, it must be a separate profile with its own spec and its own ADR; it may not be introduced under this ADR. |
| **Memory-mapped everything, including activations** | Rejected | Activations are short-lived and numerous; mapping them would multiply page-table pressure and defeat the pooling that reuse depends on. |
| **Reservation only at the process level, no per-op reservation** | Rejected | Per-op reservation is what allows an op to fail *before* it allocates rather than after it has already exceeded the budget; coarse reservation moves the failure later and makes it less informative. |

## 4. Rationale

* **Budgets require knowing sizes in advance.** Every workload NOVA targets has a computable working set: weights, KV pages, activation buffers, optimiser state. Pre-flight reservation turns "we hope it fits" into "we know what it costs".
* **Lifetime classes differ, so allocators differ.** A bump arena is the cheapest possible transient allocator; a slab pool is the cheapest possible reuse allocator; a file-backed arena turns "load the weights" into "map the file and charge pages as they are touched"; paged regions make KV growth incremental and shareable. Composing them is not complexity for its own sake — each one removes a specific failure mode.
* **Degradation beats failure.** On a 2 GB-class device, an operator that sheds cache and keeps serving is more useful than one that aborts. The pressure signals exist so that degradation can be a policy, not an accident.
* **A GC would make the headline targets unmeasurable.** The project is judged by measured evidence; a memory design whose peak RSS depends on collector heuristics would make the measurement depend on an implementation detail instead of on the workload.
* **No GC also simplifies the security model.** Explicit ownership means the runtime can account for every live byte and can bound a program that is handed an agent-authored artifact.

## 5. Consequences

### 5.1 Positive

* Peak footprint is a function of the declared working set, so budget accounting is meaningful.
* Activation buffers are recycled rather than reallocated, which is the behaviour a steady-state inference workload needs.
* Model weights are resident only as far as they are used, which is the mechanism that allows a large model on a small device.
* Failures are structured and attributable: an `OutOfBudget` error names the request that could not be afforded.

### 5.2 Costs and negative effects

* Four allocators, four sets of invariants, and four sets of metrics. The memory engine is a larger component than a single-allocator design would be.
* Arenas and pools return memory in bulk, so long-lived data must not be allocated from them by accident; the discipline is a source of whole classes of bug (use-after-reset) and must be enforced by the ownership rules and by review.
* File-backed arenas tie residency to the operating system's paging behaviour, so the engine's view of "bytes resident" can lag the process's true resident set size; the engine must therefore report its own accounting *and* the process-level measurement, and never conflate the two.
* Pre-flight reservation adds an accounting cost to the hot path, and the cost must be kept off the critical path of the tensor engine.
* No GC means library and engine code must be explicit about lifetimes; this is a real authoring burden for every future contributor.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| Reservation accounting drifts from actual allocation, so the budget stops being trustworthy | The memory engine owns a single allocator facade; all four allocators report to one accountant, and the accountant's totals are reconciled against process-level resident-set measurements in the benchmark harness. |
| Use-after-arena-reset bugs appear in engine or library code | Lifetimes are enforced by the language's ownership rules; the unsafe surface is confined to `nova_core` and the allocator internals; arena resets are single-owner operations with clear call sites. |
| Page residency is misreported and the workload appears to fit when it does not | The engine reports both its own accounted bytes and the observed process resident set size; the two are published together in every benchmark result, and divergence is treated as a defect, not a rounding detail. |
| Degradation policies silently change observable behaviour | Degradation decisions are recorded in the engine metrics and surfaced through the request/response schema `nova.request.result/1`, so an agent can see that a result was produced under a degraded configuration. |
| Budget refusal becomes the dominant failure mode and is hard to diagnose | The `OutOfBudget` error carries the requested size, the available size, the budget level, and the triggering request, and is reported with error codes in the `NOVA4xxx` range. |

## 6. Compliance check

Verification is by inspection of the normative documents and by future test suites. No result is claimed here.

1. **No-collector rule is stated:** `grep -n -i 'garbage' PROJECT_SPEC.md ARCHITECTURE.md` must locate only prohibition statements, and `MEMORY_ENGINE_SPEC.md` must state that the memory engine provides no tracing collector.
2. **Required allocation strategies are specified:** `grep -n -E 'arena|pool|paged|mmap' MEMORY_ENGINE_SPEC.md` must locate a section for each of the four strategies of §2.1, and `grep -n 'M1\|M2\|M3\|M5' PROJECT_SPEC.md` must locate the matching requirement identifiers.
3. **Budget hierarchy and failure mode:** `grep -n -E 'pre-flight|reservation|OutOfBudget|NOVA4' MEMORY_ENGINE_SPEC.md` must locate the hierarchical reservation rules and the structured failure; the error-code document (`AGENT_ERROR_CODES.md`) must allocate the memory/budget codes to the `NOVA4xxx` range.
4. **Future test suites (not yet written):**
   * `tests/memory/` — arena reset semantics; pool reuse accounting; budget refusal at each level of the hierarchy; refusal leaves the process state unchanged; paged KV prefix sharing and eviction correctness.
   * `tests/memory/accounting/` — reconciled allocator totals against process resident-set measurement, with any divergence reported as a failure of the check.
   * `tests/memory/malformed/` — no memory operation ever exceeds its granted reservation.

## 7. Status notes

**Approved.** The allocation strategy, the budget hierarchy, the degradation policy, and the no-collector exclusion are ratified. The following remain open as implementation-calibration items and are not settled by this ratification:

* The exact degradation policy set and its trigger thresholds.
* Whether pools are per-thread, per-model, or both, and how pool buffers are charged to the hierarchy.
* Whether activation buffers for training are checkpointed by default or opt-in (`MEMORY_ENGINE_SPEC.md` M6).
* Whether the file-backed weight arena is mandatory on all targets or only where a page cache is available.

This ratification also ratifies the no-garbage-collector position, which is a language-level constraint as well as an engine-level one; changing it later requires a new ADR and would invalidate the budget-dependent research targets' premises.
