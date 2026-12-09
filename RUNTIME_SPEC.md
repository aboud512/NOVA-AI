# RUNTIME_SPEC — NOVA AI Runtime (`novart`)

**Document ID:** NOVA-RT-001
**Version:** 0.1 (Phase 0)
**Status:** Ratified — project lead, 2026-11-14. *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)*
**Date:** 2026-11-13
**Depends on:** `PROJECT_SPEC.md` (§5.5 T1–T6, §6 N3, N6–N8, §7.1), `ARCHITECTURE.md` (§3.1, §3.2, §7, §8, §10, §11), `MEMORY_ENGINE_SPEC.md`, `decisions/ADR-0009`, `decisions/ADR-0013`, `decisions/ADR-0018`, `decisions/ADR-0022`
**Related ADRs:** ADR-0004 (memory management algorithms) · ADR-0009 (versioning policy) · ADR-0013 (NOVA IR central contract) · ADR-0015 (agent interface) · ADR-0018 (agent session model) · ADR-0022 (two-tier agent API) · ADR-0023 (constrained codegen allowlist) · ADR-0025 (verification stack) · ADR-0026 (AI model / agent host / NOVA separation) · ADR-0027 (execution tiers)

> **Phase-0 note.** This is a specification, not a report. It states no measured result: no throughput, no latency, no call-overhead figure, no proven capability. Where a number would normally appear it is left to the benchmark harness. The reference machine is an Intel Core i5-7200U (AVX2 with FMA, **no** AVX-512); AVX-512 is an optional future target and is out of scope for the reference machine and for phases 1–9.

## 1. Purpose and scope

The runtime executes **validated NOVA IR** and provides the engine services that the compute engines need. Its input is a NOVA IR module — a typed, non-Turing-complete dataflow graph produced by validating a Structured Request — together with the capability manifest and resource declarations the module carries.

The runtime is **not a runtime for the optional surface language**. Interpreting NOVA *source* semantics is the job of the Semantic Reference (`nova-vm`, §11), which is a separate component with a separate artefact. The runtime consumes IR that has already been validated, typed, effect-checked and lowered; it never re-derives meaning from source text, and it never executes an agent-authored container (§11.4).

In scope: module loading and linking, the graph execution model, scheduling and threading, cancellation and safepoints, runtime capability enforcement, the error model, event reporting, metrics, and the **NOVA ABI v0** binary contract.

Out of scope: the IR schema and optimiser (`spec/ir/nir-format.md`, `COMPILER_SPEC.md`), allocator and budget internals (`MEMORY_ENGINE_SPEC.md`), kernel numerics and SIMD dispatch (`TENSOR_ENGINE_SPEC.md`), model-container parsing (`MODEL_FORMAT_SPEC.md`), and the Agent Host, which lives outside NOVA and owns session lifecycle and permission issuance (ADR-0026).

| Requirement | Covered in |
|---|---|
| R1 deterministic memory model, explicit alloc/free, budget enforcement | §4.2, §4.4, `MEMORY_ENGINE_SPEC.md` |
| R2 thread pool with configurable worker count | §5 |
| R3 cooperative cancellation and safepoints | §6 |
| R4 effect enforcement at runtime, capability manifest per program | §7 |
| R5 structured error propagation, no unwinding across NOVA frames | §3.4, §8 |
| R6 profiling counters | §10 |

## 2. Component map

| Component | Responsibility | Primary interface |
|---|---|---|
| Loader | map, validate and link `.nir` containers and modules | `novart_load`, `novart_link` |
| Graph runner (executor) | execute IR regions: dataflow scheduling, bounded loops, stage sequencing | `novart_execute_module` |
| Scheduler | worker pool, work splitting, barriers, region sequencing | `novart_sched_*` |
| Memory engine | allocators, budgets, paged KV, weight residency | `MEMORY_ENGINE_SPEC.md` |
| Tensor engine | ops and kernels behind a dispatch boundary | `novart_tensor_*` |
| Engine facades | inference, training, dataset and quantisation service surfaces | `novart_infer_*`, `novart_train_*`, `novart_data_*`, `novart_quant_*` |
| Capability enforcer | manifest checks, per-call effect checks, token minting and validation | `novart_cap_*` |
| Event bus | ordered `nova.events/1` stream, phase and progress events | `novart_events_*` |
| Metrics collector | counters, timers, samples, snapshot export | `novart_metrics_*` |

Dependency rule: upper layers call lower layers; the runtime never calls into the compiler, and the tensor engine never calls upward. The engine facades are the only surfaces through which a caller reaches a compute engine, and they are the only surfaces that carry a capability requirement.

## 3. NOVA ABI v0

### 3.1 Scope and versioning
The NOVA ABI v0 is the binary contract between compiled NOVA code and `novart`. It is a **separate version line** from the language version and from the toolchain version (ADR-0009): the ABI changes only when the binary contract changes. Every artefact records the ABI version it was built against. A runtime refuses to load an artefact whose required ABI major version differs, with a structured error in the `NOVA7xxx` family.

### 3.2 Calling convention
The x86-64 ABI is **System V AMD64**. The aarch64 slot is reserved for the `HP-ARM` profile and uses AAPCS64 when that platform is brought into scope. The ABI fixes: integer and pointer arguments in general-purpose registers (with the register/stack split as System V prescribes), floating-point arguments in SSE registers, aggregates classified and passed accordingly, and a fixed callee-saved set. The ABI does **not** define variable-argument lists, so the calling convention is total and checkable.

### 3.3 Argument passing
| Kind | Convention |
|---|---|
| Scalars (`i32`, `u32`, `i64`, `f32`, `f64`) | by value in the register class prescribed by System V |
| Booleans and small enums | as their integer class; the ABI fixes the encoding |
| Tensors (`tensor<T,D>`) | by pointer to a canonical descriptor; the descriptor is immutable for the duration of the call |
| Buffers (`buffer`) | by pointer to a canonical descriptor, plus the owning capability token when the buffer is capability-governed |
| Handles | by value as an opaque 64-bit word carrying an index and a generation counter |
| Capability tokens | by value as an opaque handle (§3.5) |

A tensor descriptor is a fixed-layout struct: data pointer, rank, element storage type (`f32`, `f16`, `bf16`, `i8`, `u8`, `i32`, `f64`), dimensions, strides and layout. The descriptor layout is part of the ABI version and is never inferred by the callee.

### 3.4 Return conventions and the error convention
* A scalar, handle or small aggregate is returned in the register class prescribed by System V.
* An aggregate larger than the register-passing limit is returned through a caller-provided pointer, per the System V memory-return convention.
* **`Result<T,E>` is returned through a caller-provided error out-parameter.** The callee writes the structured error into that slot when the result is an error and writes the payload into the result slot otherwise. The error out-parameter is always present and is always the callee's first-class obligation; there is no separate "error return register" whose use is optional.
* `Option<T>` is returned as a tag plus payload, or through an out-parameter when the payload is large.
* **No unwinding crosses a NOVA frame.** A NOVA function does not throw. An internal runtime failure is converted into an error value at the ABI boundary, so the unwinding discipline of the host language never applies across the boundary.

### 3.5 Capability token passing
A capability token is an opaque handle minted by the capability enforcer for a granted effect (`pure`, `mem`, `io`, `fs`, `net`, `unsafe`). The IR carries the *requirement*; the token is supplied by the session at run time and is not forgeable from IR. Runtime service entry points that perform an effectful operation take the token as an argument and validate it before acting. A token is scoped to a session and is invalidated when the grant is revoked.

### 3.6 Struct passing and alignment
Structs are classified by the System V rules: at most two eight-byte chunks in registers, otherwise passed in memory. NOVA structs have a canonical layout with explicit padding, and every field offset is part of the ABI version — the callee never guesses a layout. Alignment rules: tensor descriptors and SIMD-aligned buffers are **64-byte** aligned; scalars take their natural alignment; handles are 8-byte aligned. Buffers allocated by the memory engine satisfy the alignment the descriptor claims, and a descriptor whose alignment requirement is not met is rejected before use.

### 3.7 Stability policy
Within a major ABI version the binary contract does not change. A minor ABI revision may add entry points and may add trailing fields that older readers ignore, but it may not change an existing layout, calling convention or error convention. A breaking change requires a new major ABI version; artefacts built against the previous major version are then either supported through an explicit compatibility path or rejected with a clear diagnostic. The ABI is versioned independently of the language, so a language change does not invalidate deployed artefacts.

## 4. Graph execution model

The runtime executes NOVA IR modules. The IR is region-structured, and each region kind has its own execution discipline.

| Region kind | Execution discipline |
|---|---|
| `tensor_graph` | dataflow scheduling of ready nodes |
| `control_region` | bounded loop with a mandatory static `bound` and a budget charge |
| `train_loop` | iteration with a checkpoint boundary and resume support |
| `orchestration` | ordered stages with explicit resource acquire/release |
| `data_source` | a specification delegated to the dataset engine as a stream |
| `safepoint` | a designated observation point |

### 4.1 `tensor_graph`
A `tensor_graph` region is a dataflow graph. A node becomes **ready** when all of its operands have been produced and its memory reservation has been granted. The executor selects ready nodes according to the declared reduction-order mode and dispatches them: tensor operations go to the tensor engine, memory operations (`mem.*`) to the memory engine, I/O operations (`io.*`) to the runtime services, and `ctl.*` nodes to the scheduler. Resource declarations (`resource.*`) are honoured at the point of use, not merely recorded.

### 4.2 `control_region`
Every loop in a `control_region` carries a **mandatory static `bound`** and a **budget charge**. The bound is part of the IR's resource declarations and is statically checkable; an unbounded loop is not expressible in the IR. At each iteration boundary the executor checks the remaining iteration budget and the cancellation flag, and a `safepoint` observation is taken. A loop whose declared bound is exhausted ends the region normally; a loop whose budget charge cannot be granted ends it with the structured `OutOfBudget` error from the memory engine.

### 4.3 `train_loop`
A `train_loop` region carries an iteration count, an optimiser step, gradient accumulation state and a **checkpoint boundary**. At the boundary the training engine writes a `.nvc` checkpoint atomically, with integrity verification, and restores optimiser state, step counter and RNG state. Resuming from a checkpoint continues the run under the same seeds, so a resumed run is reproducible in the same sense as an uninterrupted one under the same toolchain and configuration.

### 4.4 `orchestration`
An `orchestration` region sequences stages. Each stage **declares the resources it acquires** — memory reservations, model handles, file handles, session-scoped services — and must release them at the end of the stage. Resources not released at the stage boundary are detected and reported. A stage that cannot acquire a declared resource fails with a structured error rather than proceeding partially. Stage boundaries are also safepoints and are natural cancellation points.

### 4.5 `data_source`
A `data_source` region is a **specification, never dataset contents**. It names an external artefact by `{kind, id, hash_alg, hash, version, size_bytes}` and delegates to the dataset engine, which yields a stream of batches. The runtime never materialises dataset contents into the IR, and the IR never embeds dataset bytes; a `data_source` therefore contributes a bound on the working set rather than the working set itself.

### 4.6 `safepoint`
A `safepoint` is an explicit observation point in the IR. The runtime performs cancellation checks, pressure sampling and metric flushing at every safepoint and at every region boundary.

## 5. Scheduling and threading

* **Thread pool.** The runtime owns one global worker pool. The worker count defaults to the number of **physical cores** of the active hardware profile and is configurable per session or request. The worker count in force is part of the run record.
* **Work splitting.** Tensor operations are split by output tiles; independent IR nodes may execute concurrently. Splitting is a scheduler concern; the IR does not encode thread counts.
* **Barriers at region boundaries.** No work crosses a region boundary without a barrier. The results of a region are complete before the next region begins, so a region's observable behaviour does not depend on the interleaving of unrelated regions.
* **Determinism policy.** Reductions carry an order mode: `deterministic` uses a fixed reduction tree, so results do not depend on the worker count or on scheduling; `fast` may differ in the last unit in the last place between runs with different worker counts. This is the boundary between **Deterministic Semantics** (same inputs → same defined outputs) and **Reproducible Execution** (same inputs *and* the same toolchain → byte-identical artefacts), which additionally requires identical toolchain version, seeds, order mode and hardware profile. The runtime claims the first and does not claim the second beyond it.
* **Oversubscription avoidance.** The tensor engine executes on the runtime's pool rather than spawning threads of its own; nested parallelism is either forbidden or serialised; the pool size is fixed at creation and is not multiplied by the number of regions. A worker never blocks waiting on another worker's task.

## 6. Cancellation and safepoints

* **Token model.** A cancellation token is an opaque handle owned by the session and attached to a request. It carries an atomic cancel flag and a reason code. Cancellation is **cooperative**: nothing is killed asynchronously.
* **Observation points.** The runtime observes cancellation at region boundaries, at `control_region` and `train_loop` iteration boundaries, at kernel call boundaries, at I/O wait points, and at explicit `safepoint` regions. A long-running kernel must either be interruptible at tile granularity or declare itself non-interruptible; in the latter case cancellation takes effect at the next safepoint. That latency is documented and reported, never hidden.
* **Structured cancellation result.** A cancelled request ends with a **cancellation status**, not an abort and not a partial result presented as success. The status carries a code in the `NOVA7xxx` family distinct from other runtime failures, the reason, the region in which the cancellation was observed, and the resources released. A `phase_end` event with reason `cancelled` is emitted, and the final `nova.request.result/1` records the cancelled state.

## 7. Capability enforcement at runtime

* **Manifest check before execution.** Every IR module declares a capability manifest. The session holds a granted capability set. Before any region executes, the enforcer verifies that the module's required effects are a subset of the granted set. A mismatch is a structured error in the `NOVA3xxx` family, **and nothing executes** — the check precedes execution, not merely accompanies it.
* **Per-call checks for `io`, `fs` and `net`.** Runtime service entry points re-check the specific effect at call time, because a grant may have been narrowed or revoked while the request is in flight. The static manifest bounds what *may* be called; the per-call check bounds what *is* called now.
* **`unsafe`.** Operations carrying the `unsafe` effect require the `unsafe` capability, must be declared in the IR at the point where they occur, and are marked as such in the event stream. In the implementation, `unsafe` code is confined to `nova_core` and to the allocator internals.
* **Revocation.** Revoking a grant takes effect at the next observation point, and the resulting failure is reported as a capability error naming the revoked effect.
* **Authority.** The runtime **enforces** capabilities; it never **issues** them. Grants, narrowing and revocation belong to the Agent Host, which is outside NOVA (ADR-0026).

## 8. Error model

* **Taxonomy.** Error codes follow the project-wide scheme `NOVA0xxx`..`NOVA8xxx` (0 lex/syntax, 1 names/modules, 2 types/schemas, 3 effects/capabilities, 4 ownership/memory/budgets, 5 IR/lowering, 6 backend/codegen, 7 runtime, 8 engines/formats). Runtime-generated failures are in the `NOVA7xxx` family; budget and memory failures are `NOVA4xxx`; capability failures are `NOVA3xxx`. A code is never reused for a different meaning and never renumbered.
* **Propagation.** Errors are values carried in `Result<T,E>` and propagated with `?`. Nothing unwinds across a NOVA frame; internal runtime failures are converted into error values at the ABI boundary, so the host language's unwinding discipline never applies across it.
* **Top-level handler.** The session layer converts the final error into `nova.error/1` and the final result into `nova.request.result/1`. Error attribution distinguishes a failure originating inside NOVA from a failure in the host's translation of a request into a Structured Request.
* **Recoverable versus fatal.** A **recoverable** error is an error value: it propagates to the top-level handler, the request ends with a structured failure, and the process remains usable. A **fatal fault** — a runtime invariant violation, a stack overflow, a runtime assertion failure, or an access that escaped its reservation — aborts the process with a **structured report**. The runtime never continues after a fatal fault and never leaves silent corruption behind.

## 9. Event and progress reporting

* **Event kinds.** `phase_start`, `phase_end`, `progress`, `warning`, `error`, and a cancellation notice. Each event names the phase or region it belongs to.
* **Schema.** Events conform to `nova.events/1`. Every event carries `session_id`, `request_id`, a strictly increasing `seq`, a monotonic timestamp, the `kind`, the region or operation identifier, and a kind-specific payload.
* **Ordering guarantees.** Within a request the `seq` establishes a total order. A `phase_end` always follows its `phase_start`; progress values within a phase are monotonic. Events emitted from parallel regions may interleave, but each remains attributable to its region, so interleaving never makes the stream ambiguous.
* **Degradation and cancellation are visible.** Memory-pressure degradation (§5 of `MEMORY_ENGINE_SPEC.md`) and cancellation (§6) are reported as events; neither is silent.

## 10. Metrics and instrumentation

* **Counters.** Operation counts by op family, region counts, budget refusals, cancellation observations, pool utilisation, queue wait depth, and the allocator counters defined in `MEMORY_ENGINE_SPEC.md` §9.
* **Timers.** Per-region and per-operation elapsed times from a monotonic clock; sampled rather than accumulated per event once a region's duration exceeds the sampling threshold, to keep instrumentation off the hot path.
* **Sampling.** Counters are exact. Timers are aggregated per region and reported as totals and distributions; pressure samples are taken at observation points.
* **Consumption by the benchmark engine.** The harness reads counters and timers through the metrics interface and writes a result file recording the hardware profile, toolchain versions, seeds, git revision and command line. Runtime metrics **never substitute** for the process-level resident-set measurement: both are published, and divergence between the engine's accounting and the process-level observation is reported rather than reconciled silently.

## 11. Loading and linking

### 11.1 Tool roles
| Tool | Role |
|---|---|
| `nova` | The driver and command-line front end: validates a Structured Request, drives the compiler, and launches execution. It is the process-level entry point and links `novart`. |
| `novart` | The runtime library implementing the NOVA ABI v0, the memory engine, the scheduler, the capability enforcer and the engine facades. Linked into every NOVA executable and used by the reference interpreter. |
| `nova-vm` | The **semantic reference**: a deterministic interpreter over the NOVA IR, used as the numeric oracle for differential testing. It executes IR with reference semantics and never executes machine code. |

### 11.2 Container loading
`.nir` containers are memory-mapped and validated before any region executes: the magic bytes `NIR\x01`, the IR schema identifier `nova.ir/1`, and the container's integrity metadata must all be present and consistent. A malformed or truncated container is rejected with a structured error; an unsupported major version is rejected explicitly rather than parsed on a best-effort basis; unknown sections are skipped and left intact, per the forward-compatible reader rules.

### 11.3 Module linking
Modules are linked at the IR level, statically. Linking merges each module's metadata, schema versions, type table, resource declarations (budgets and seeds) and capability manifest. Conflicting resource declarations or a manifest that exceeds the session's grants are reported at link time, before execution.

### 11.4 Provenance
Containers are **compiler output**. The runtime does not accept an agent-authored container as an execution input; any such import path would require a separate decision record with an explicit validation contract (ADR-0013, rules 6–7). The only route to execution is a Structured Request that has been validated and lowered.

## 12. Open questions

1. What is the default worker-count policy when the hardware profile's physical-core count conflicts with an explicit session configuration?
2. Is a fixed reduction tree sufficient for `deterministic` mode, or must the tree itself be derived from the declared shape?
3. At what granularity are long-running kernels interruptible, and which kernels must declare themselves non-interruptible?
4. Is the event bus in-process only, or does the optional out-of-process transport (ADR-0015) carry `nova.events/1` directly?
5. What is the sampling threshold and distribution shape for per-operation timers?
6. Within "NOVA ABI v0", what is the policy for adding trailing fields to a struct — is a minor revision always forward-compatible for existing readers?
7. Does `nova-vm` share the runtime's memory engine, or does it use an independent accountant so that differential testing is not confounded by a shared allocator?
8. Is the `unsafe` effect permitted in a submitted request at all, or only in artefacts produced by the project's own toolchain?

## 13. Conformance requirements

Verification is by inspection of the normative documents and by future test suites. **No outcome is claimed here.**

| # | Requirement | Verification (future) |
|---|---|---|
| R1 | Deterministic memory model, explicit alloc/free, budget enforcement | `tests/runtime/memory.rs` — allocations go through the memory engine; refusals are structured |
| R2 | Thread pool with configurable worker count | `tests/runtime/threads.rs` — worker count honoured; no oversubscription; no worker-to-worker blocking |
| R3 | Cooperative cancellation and safepoints | `tests/runtime/cancel.rs` — cancellation observed at safepoints; cancelled result is structured; resources released |
| R4 | Effect enforcement at runtime, capability manifest per program | `tests/runtime/capability.rs` — manifest mismatch blocks execution; per-call checks catch mid-run revocation |
| R5 | Structured error propagation, no unwinding across NOVA frames | `tests/runtime/errors.rs` — errors propagate as values; no unwind crosses an ABI boundary |
| R6 | Profiling counters | `tests/runtime/metrics.rs` — counters are exact and exported in a snapshot |
| — | ABI version independence | `tests/runtime/abi.rs` — an artefact built against another ABI major version is rejected with a diagnostic |
| — | No unwinding across NOVA frames under fault injection | fault-injection suite — a forced runtime failure surfaces as an error value, not as an unwind |
| — | Container provenance | `tests/runtime/provenance.rs` — a container not produced by the project's own compiler is not accepted as an execution input |
| — | Determinism wording | Document check — "Deterministic Semantics" and "Reproducible Execution" are not conflated; no absolute determinism claim |
| — | Execution tiers | Document check — AVX-512 appears only as an optional future target, out of scope for phases 1–9 and for the i5-7200U reference machine |

**Ratification note.** This document is **Proposed — awaiting ratification**. It records design intent and contractual obligations, not measurement. Ratifying it ratifies the NOVA ABI v0 stability policy and the error-return convention together, since artefacts already built against the ABI depend on both.
> *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)*
