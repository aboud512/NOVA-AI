# NOVA_GRAPH_EXECUTION_MODEL — NOVA AI

**Document ID:** NOVA-EXEC-001
**Version:** 0.1 (Phase 0)
**Status:** Ratified — project lead, 2026-11-14. *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)*
**Date:** 2026-11-13
**Depends on:** `PROJECT_SPEC.md`, `ARCHITECTURE.md`, ADR-0013, ADR-0026
**Related ADRs:** ADR-0003, ADR-0004, ADR-0005, ADR-0011, ADR-0012, ADR-0013, ADR-0019, ADR-0023, ADR-0025, ADR-0027

> Phase 0 is documentation-only: this document specifies requirements, not observed behaviour, and
> asserts no measured performance and no proven capability. Error codes are given by category
> (`NOVA4xxx` ownership/memory/budgets, `NOVA5xxx` IR/lowering, `NOVA7xxx` runtime, `NOVA8xxx`
> engines/formats); individual codes inside those ranges are reserved.

---

## 1. Purpose and scope

This document describes **how** a NOVA IR module is executed, region by region. The IR describes
**what** is computed; this describes the machinery that computes it. The IR's vocabulary, module
sections and typing rules are specified elsewhere. The unit of execution is the **IR module** produced
by validating and lowering a Structured Request (`nova.request/1`, magic `NRQ\x01`), serialised in the
`.nir` container with magic bytes `NIR\x01` and schema id `nova.ir/1`; agents may inspect that container
but may not author it (ADR-0013). Its sections — `header`, `meta`, `schema_versions`, `types`, `consts`,
`funcs`, `resources`, `externs`, `capabilities`, `debug`, `checksum` — are read by the loader before
execution begins. The op families are `const.*`, `shape.*`, `arith.*`, `cmp.*`, `select.*`, `reduce.*`,
`norm.*`, `act.*`, `matmul.*`, `attn.*`, `rope.*`, `embed.*`, `gather.*`, `scatter.*`, `cast.*`,
`quant.*`, `rand.*`, `mem.*`, `resource.*`, `model.*`, `ctl.*` and `io.*`; the region kinds are
`tensor_graph`, `control_region`, `train_loop`, `orchestration`, `data_source` and `safepoint`. The AI
Model and Agent Host (ADR-0026) are out of scope, and the Semantic Reference (`nova-vm`) is the IR's
normative semantics.

## 2. Execution units

The nesting is fixed: **module → regions → ops → kernel invocations**. A module contains regions; each
region is one of the six region kinds and contains ops; an op is realised by one or more kernel
invocations — into the tensor engine for a tensor op, the model engine for a `model.*` op, the dataset
engine for a `data_source` region, or the runtime's memory engine for a `mem.*` op. Scheduling a
`tensor_graph` region is a **ready-queue over dependencies**: an op becomes ready when all operands are
produced, and the scheduler dispatches ready ops onto the worker pool. This is not
statement-by-statement execution. A `tensor_graph` region has no control flow, so ordering follows
dependencies, not program order; the tensor engine's kernels operate on whole tensors with blocked and
panel layouts, so the unit of work is a tensor, not an element; and independent ops can be in flight
simultaneously, with elementwise chains fused into one kernel call. Only the `control_region` introduces
iteration, under mandatory static bounds — what keeps the IR non-Turing-complete. Compiled artefacts
(`.nvo`) and native code execute under the NOVA ABI v0.

## 3. Tensor graph execution

A `tensor_graph` region is evaluated **demand-driven**: a value is computed when a consumer requires it,
so dead code is never evaluated and unread intermediates are never materialised. Buffer allocation
follows the op's lifetime:

| Op class | Allocation strategy | Rationale |
|---|---|---|
| Activations and reusable fixed-size results | Pooled buffers, recycled by size class | Repeated shapes across steps must not churn the allocator. |
| Transient scalars, descriptors, short-lived intermediates | Arena allocation in the region's arena | Bulk release at region exit; no per-object free. |
| In-place eligible ops (`arith.*`, `act.*`, `norm.*` over an eligible operand) | In-place on the operand's buffer | Removes a copy and a buffer from the working set. |

**Fusion.** A chain of elementwise ops — for example `cast.*` → `norm.*` → `act.*` — that is
semantically equivalent to a single pass is executed as one kernel invocation over one output buffer,
and only where this is semantics-preserving, so the observable result never changes. The execution model
requires only that the unfused equivalent produce results within the declared tolerance of the op.

## 4. Bounded control regions

A `control_region` carries a **mandatory static `bound`** and a **budget charge**. A region without a
static bound is not a valid IR module and is rejected during validation with a `NOVA5xxx` diagnostic,
never at execution time.

| Aspect | Rule |
|---|---|
| Trip count | Derived from the static `bound`; the bound is the authority. |
| Loop-carried values | Typed and initialised at region entry; the per-iteration assignment is explicit. |
| Budget charge | Each iteration is charged to the enclosing budget before it runs. |
| Safepoint | Each iteration begins with a safepoint check: cancellation, budget and capability re-validation. |
| Early exit | A cancelled region exits at the iteration boundary and reports a cancelled outcome. |


## 5. Training loop execution

A `train_loop` region organises one training iteration:

1. **Batch assembly** — the region's `data_source` region yields a batch (§7).
2. **Forward** — the forward `tensor_graph` yields the loss and the backward activations.
3. **Backward** — the backward graph runs in reverse dataflow order, producing gradients.
4. **Accumulation** — gradients accumulate into the optimiser's gradient buffers.
5. **Step** — the optimiser applies the update and the step counter advances.

**Gradient accumulation.** When the accumulation count exceeds one, the batch is split into
micro-batches; steps 2–4 run per micro-batch and the optimiser update runs once per iteration over the
accumulated gradient — an explicit boundary, not an implementation detail.

**Activation checkpointing.** The checkpoint plan states which activations are retained for the backward
pass and which are recomputed by re-entering the forward graph for the affected sub-region. The plan is
part of the module, so a reviewer sees the memory cost of a configuration.

**Checkpoint boundary and resume.** Writing a checkpoint (`.nvc`, magic `NVC\x01`) is a stage boundary:
the iteration completes, the file is written atomically with an integrity check, and the counter and
optimiser state advance only after the write succeeds. Resume restores weights, optimiser state, step
counter and RNG state and continues at the next iteration boundary; a failed write leaves the previous
checkpoint and the in-memory state unchanged.

## 6. Orchestration execution

An `orchestration` region sequences **stages** — model load, prefill, decode, checkpoint, or the phases
of a training iteration — in the declared order, subject to declared data dependencies. Resources are
acquired and released in a **balanced** discipline: every acquisition by a stage is matched by a release
in the same stage or in the region's epilogue. The IR validation pass checks this balance **before
execution**; an unbalanced acquisition is a validation error (`NOVA5xxx`) against the offending stage,
not a runtime leak discovered afterwards. A stage that fails still releases what it acquired, in reverse
acquisition order.

## 7. Data source execution

A `data_source` region is a **specification** of a stream; contents live in `.nvd` shards.

| Stage | Rule |
|---|---|
| Shard streaming | Shards of a `.nvd` dataset (magic `NVD\x01`) are opened and read incrementally, in manifest order. |
| Tokenisation | Text is tokenised with the `.nvt` tokenizer (magic `NVT\x01`) named by the region. |
| Batching | A batch is assembled from the token stream, never from a pre-materialised corpus. |
| Shuffling | Uses the **declared seed** of the region, so a shuffled stream is reproducible from the module alone. |
| Prefetch | A bounded number of batches may be prepared ahead of consumption; the prefetch depth is charged to the budget. |

**The dataset is never fully materialised.** A data source region holds a bounded window of tokens — the
current batch plus the prefetch depth — and the budget charge for that window is taken before the window
grows, so a dataset larger than the budget is a supported case.

## 8. Scheduling and parallelism

Execution uses a shared **worker pool**. Work granularity depends on the region kind:

| Region kind | Granularity |
|---|---|
| `tensor_graph` | Per op, or per tile within an op whose kernel is internally parallel. |
| `control_region` | Per iteration, with a barrier between iterations when a loop-carried value has more than one producer. |
| `train_loop` | Per iteration and per micro-batch, with a barrier at the optimiser step. |
| `orchestration` | Per stage, with a barrier at stage boundaries. |
| `data_source` | Per shard chunk, executed by the prefetch worker. |

A **barrier** is the point at which all work of the enclosing scope has completed and its results are
visible to the enclosing scope; barriers are placed where data dependencies require them. `reduce_order`
is a declared property of reductions (`reduce.*` and any op whose result depends on a reduction), with
two values. `deterministic` fixes the reduction order in the module, so **the result does not depend on
the number of threads** — the same module run with a different worker count yields the same values.
`fast` lets the scheduler choose the reduction order for the available parallelism. The `deterministic`
order is a fixed partitioning of the reduction axis into a canonical number of partial results combined
in a canonical sequence, so the result is a function of the input and the module alone.

## 9. Resource accounting during execution

| Granularity | Charged for |
|---|---|
| Op | Output buffers, temporary workspace, and the residency of touched weight pages. |
| Iteration | The per-iteration budget of a `control_region` and of a `train_loop`. |
| Stage | The resources a stage of an `orchestration` region holds while it runs. |
| Request | The session-level reservation covering the whole submission. |

Every charge is taken **before** the resource is used. When a charge would exceed the session's budget,
the budget manager **refuses the charge** and the operation does not begin: the computation fails with a
structured `OutOfBudget` error in the `NOVA4xxx` range reporting the requested bytes, the available
bytes, the refusing budget level and the triggering operation. NOVA makes no claim that a workload can
never exhaust host memory: the mechanisms are memory budgeting, memory-pressure management and safe
failure, with degradation — shedding cached activations, reducing a working set — applied before the
hard limit, policy-driven and observable through the event stream, never silent.

## 10. Cancellation and timeouts

Cancellation is checked at region boundaries; at each iteration of a `control_region` and of a
`train_loop`; between kernel invocations within an op; before each budget charge; and at each
`safepoint` region. A kernel already executing is not interrupted mid-instruction-stream; it completes
or unwinds at its own boundary. A wall-clock timeout is a cancellation scoped to the request, with the
timeout recorded in the structured outcome. The client observes cancellation and timeout as a **distinct
outcome**, not a failure: a `nova.request.result/1` document with a cancelled status carrying a
`nova.error/1` payload with a `NOVA7xxx` runtime code, and a terminal event on the session stream. A
cancelled computation releases its reservations, leaving no arena, pool entry or mapping behind.

## 11. Failure propagation

An op that fails raises a structured error carrying: a stable code in the `NOVA0xxx`–`NOVA8xxx` space,
chosen by the failure category; the **region path** — the chain of enclosing region kinds and
identifiers — so the failure can be located without re-deriving the call structure; the failing op's
family and identity; and the budget or capability context when the failure was a refusal.

The error unwinds outward: a failed op fails its enclosing region, a failed region fails its parent, the
failing region releases the resources it holds, and the failure surfaces at the session as a failed
request. Partial results are discarded or reported as an explicitly partial result, as the module
declares. The Semantic Reference (`nova-vm`) must produce the same structured error for the same failing
module, within the tolerance rules of ADR-0025.

## 12. Determinism and reproducibility

Two distinct properties are separated here, and neither is an absolute claim.

**Deterministic Semantics.** Given the same IR module, the same input values, the same declared seeds,
the same declared `reduce_order` and the same execution tier, execution produces the same observable
results. This is a property of the *semantics*: it holds for the Semantic Reference and for every
execution path that agrees within the declared per-operation tolerances.

**Reproducible Execution.** Given a recorded module, the recorded inputs and seeds, the recorded schema
and toolchain versions and the recorded hardware profile, a later run can reproduce the earlier result.
Reproducibility is a property of a *record*, and it is what the checkpoint format (`.nvc`), the
canonical rendering of ADR-0024 and the benchmark record of ADR-0011 provide.

What is explicitly **not** guaranteed:

| Not guaranteed | Statement |
|---|---|
| Cross-tier bit-identity | With `reduce_order: fast`, the Scalar (reference), SSE2, AVX2 (FMA), optional future AVX-512 and future NEON tiers are each correct within the declared tolerance, not necessarily bit-identical to one another. |
| Thread-count insensitivity | With `reduce_order: fast`, results may differ between worker counts; with `reduce_order: deterministic`, they do not. |
| Cross-profile bit-identity | `HP-LEGACY`, `HP-SKY`, `HP-MODERN`, `HP-ARM` and `HP-TINY` differ in SIMD width and therefore in rounding. |
| Timing and addresses | No stability guarantee for wall-clock timings, allocator addresses, or internal buffer identity. |
| Undeclared behaviour | Any dependence on time, entropy, environment or scheduling must be declared as an effect and, where it affects results, seeded explicitly. |

## 13. Open questions

* The exact partitioning rule for `reduce_order: deterministic`, and its interaction with quantised
  weights (`int8_sym`, `int4_sym_g128`, `int4_affine_g64`) whose accumulation may itself be
  order-sensitive.
* The canonical form of the fused kernel contract, how a fused chain's equivalence to the unfused form
  is demonstrated for each op family, and whether the activation checkpoint plan is authored by the
  client or derived by the Optimizer.
* The retry policy for a failed checkpoint write, whether the previous checkpoint is retained, the size
  of the bounded prefetch window for a `data_source` region, and whether the `safepoint` region kind is
  required in every module or only where a client asks for an explicit cancellation point.

## 14. Conformance requirements

| ID | Requirement | Check |
|---|---|---|
| CR-E1 | A `control_region` without a static `bound` is rejected during validation, before execution. | `tests/exec/control_bound.rs` |
| CR-E2 | A `tensor_graph` is scheduled over a dependency ready-queue, not statement-by-statement, and demand-driven evaluation skips values with no consumer. | `tests/exec/ready_queue.rs` |
| CR-E3 | Fused elementwise chains produce results within the op's declared tolerance of the unfused form, and every iteration of a `control_region` and of a `train_loop` performs a budget charge and a safepoint check. | `tests/exec/fusion_equivalence.rs` |
| CR-E4 | An unbalanced acquisition in an `orchestration` region is a validation error, not a runtime leak. | `tests/exec/orchestration_balance.rs` |
| CR-E5 | A `data_source` region holds a bounded token window and never materialises the dataset, and with `reduce_order: deterministic` a reduction's result is independent of the worker count. | `tests/exec/streaming_window.rs` |
| CR-E6 | A refused budget charge yields a structured `OutOfBudget` error and the operation does not begin. | `tests/exec/budget_refusal.rs` |
| CR-E7 | A failed op unwinds to the session with the region path in the structured error. | `tests/exec/failure_propagation.rs` |
| CR-E8 | With `reduce_order: fast`, results may differ between tiers within the declared tolerance table; a cancelled computation releases its reservations and leaves no arena, pool entry or mapping behind. | `tests/exec/fast_order_tolerance.rs`, `tests/exec/cancel_cleanup.rs` |
