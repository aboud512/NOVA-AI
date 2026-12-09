# TRAINING_ENGINE_SPEC — NOVA AI

**Document ID:** NOVA-TRN-001
**Version:** 0.1 (Phase 0)
**Status:** Ratified — project lead, 2026-11-14. *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)*
**Date:** 2026-11-13
**Depends on:** `PROJECT_SPEC.md` §5.9 (D1–D7), §5.10 (S1–S4), §7.1 · `ARCHITECTURE.md` §4.2, §6.3, §7, §8 · `TENSOR_ENGINE_SPEC.md` · `INFERENCE_ENGINE_SPEC.md` · `MODEL_FORMAT_SPEC.md` (`.nvd`, `.nvc`)
**Related ADRs:** ADR-0004, ADR-0005, ADR-0006, ADR-0011, ADR-0012, ADR-0013, ADR-0021, ADR-0022, ADR-0023, ADR-0025, ADR-0029

> **Phase-0 note.** This document specifies intent, contracts and proposed policies. It contains no measurement and asserts no achieved capability. The training research target in §12 is a target, not a capability.
> *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)*

## 1. Purpose and scope

The Training Engine is the project-owned component that turns a dataset and a model definition into updated weights: it evaluates a forward pass, computes a loss, differentiates that loss with respect to the trainable parameters, applies an optimiser update, and writes checkpoints that let the run continue exactly where it stopped.

**In scope:** the differentiation model and the differentiability of the operation set; the forward and backward passes; the supported losses; the optimisers and their state layouts; the training loop as an IR region; the memory strategy that keeps a run inside a budget; dataset streaming; checkpointing and resume; numerical-stability policy; and the agent-facing operations that expose these capabilities.

**Out of scope:** the tensor kernels themselves (`TENSOR_ENGINE_SPEC.md`); the inference engine's model-loading and sampling machinery, except where the training path reuses the same forward evaluation; the byte-level layouts of `.nvd` and `.nvc` (`MODEL_FORMAT_SPEC.md`); and the Agent Interface transport.

**Boundary.** The engine consumes IR regions of kind `train_loop`, `data_source`, `tensor_graph` and `control_region`. It owns the optimiser state, the gradient buffers, the data cursor and the checkpoint writer. Every allocation it requests is charged to the budget hierarchy and refused with the structured `OutOfBudget` error when it cannot be granted.

**Error surface.** Failures are values of `Result<T, E>`, reported through the request result contract: `NOVA4xxx` for budget refusals (`NOVA4001` `memory_budget_exceeded`, `NOVA4002` `reservation_failed`), `NOVA7xxx` for runtime and numerical-stability faults, `NOVA8xxx` for dataset and checkpoint format faults (`NOVA8016` `dataset_invalid`, `NOVA8017` `checkpoint_invalid`), `NOVA2xxx` for schema errors in the request. The engine never aborts the host process on a numerical fault; it stops the run at a defined point and reports why.

## 2. Differentiation model

### 2.1 Reverse-mode AD over an explicit op set

The engine implements **reverse-mode automatic differentiation** over an explicit, enumerated set of differentiable operations. Differentiation is not inferred from arbitrary code: a Structured Request names the operations, and only those operations in the differentiable set contribute to the backward pass.

The mechanism is a **graph recorder over the IR**. During forward evaluation the engine executes the IR region and records, for every differentiable operation, its operands, their shapes and the operation identity. The recorded graph is then traversed in reverse topological order to produce the adjoints. Because the IR is already a typed dataflow graph, the recorder's output is a dataflow graph over adjoints rather than a separate symbolic representation — the same op vocabulary, the same shape rules and the same kernels apply to the backward pass.

### 2.2 The `Grad` type — reserved for type system 1.1

Differentiated values carry a dedicated lattice constructor:

```
Grad<T,D> { value: tensor<T,D>, adjoint: tensor<T,D> }
```

`Grad<T,D>` pairs a primal tensor with its cotangent of the same shape.

**Reservation.** `Grad<T,D>` is **not** part of type system **1.0**. It is **reserved for type system 1.1**, and introducing it is a **type-system version change** under ADR-0021 that requires its own ratification; the version in force is recorded in every `.nir` container produced by the training path (`type_system_version`, `spec/ir/nir-format.md` §6.2). The reservation is mirrored in the lattice source, `NOVA_IR_SPEC.md` §4.3.

A `Grad` is a compile-time construct: where it is admitted, it exists inside the training loop and is consumed by the optimiser; it does not cross the Structured Request boundary as a value of type `tensor<T,D>` except through an explicit, declared operation.

### 2.3 Differentiable and non-differentiable operations

| Class | Operations | Rule |
|---|---|---|
| Differentiable | `arith.*`, `act.*`, `norm.*`, `reduce.*`, `matmul.*`, `act.softmax`, `attn.scaled_dot_product`, `rope.apply`, `cast.to_f32` / `cast.to_i32` (between differentiable element types), `embed.lookup` (with respect to the embedding table, not to the index), `shape.*` | adjoint defined analytically; for the shape operations the adjoint is the identity — the cotangent passes through unchanged, reshaped to the input's shape |
| Conditional | `gather.rows`, `scatter.rows` | adjoint accumulates into the base tensor at the indexed positions; the index itself has no gradient |
| Selection | `select.cond`, `cmp.*` | the adjoint is routed to the selected branch; the predicate contributes no gradient, and a predicate whose inputs are themselves differentiated has no defined derivative — the engine reports this rather than inventing one |
| Non-differentiable by construction | `rand.*`, `mem.*`, `resource.*`, `io.*`, `ctl.*` | the value passes through unchanged; no adjoint is produced |
| Quantised | `quant.quantize`, `quant.dequantize` | gradients do not flow through a quantised representation directly; if training with quantised weights is required, the supported approach is a straight-through estimator, which must be declared explicitly in the configuration because it changes the optimisation problem |
| Sampling | any sampling operation | **not differentiable**; sampling belongs to inference, and a training request that asks for a gradient through sampling is rejected with a `NOVA2xxx` schema error |

The differentiable set is versioned with the type system. Adding an operation to it is a specification change: it requires an adjoint definition, a tolerance entry, and a conformance test.

## 3. Forward and backward

**Forward.** The forward pass evaluates the IR region under the recorder, producing the activations, the loss value and the recorded graph. The recorder's overhead is accounted separately from compute so that it is visible in the metrics.

**Loss.** The loss is computed as part of the forward pass, through the same IR operation vocabulary (§4), so the loss expression is inspectable in the canonical IR rendering rather than hidden in engine code.

**Backward.** The backward pass traverses the recorded graph in reverse topological order and applies the adjoint of each operation. Adjoints reuse the forward kernels wherever the operation is symmetric (`matmul` is its own adjoint up to operand transposition; a reduction adjoint is a broadcast; a softmax adjoint is a Jacobian-vector product), so the backward pass does not introduce a separate, unvalidated numerical family.

**Gradient accumulation.** When a step is composed of several micro-batches, the gradients of the micro-batches are **accumulated** into the parameter gradient buffers before the optimiser applies an update. Accumulation is an `arith.add` on the gradient tensors and obeys the reduction-order rule of the Tensor Engine: in `deterministic` mode the accumulation order is fixed, so the accumulated gradient does not depend on the order in which micro-batches completed.

**Gradient clipping.** Clipping is by **global norm**: the engine computes the L2 norm over all gradient tensors jointly, and if the norm exceeds a configured threshold, every gradient tensor is scaled by `threshold / norm`. The global norm is itself a reduction across buffers and is performed in `deterministic` order, so that the clipping factor does not depend on thread scheduling.

**Zeroing.** After an optimiser step, the gradient buffers are zeroed in place, without reallocation, so that the next accumulation window starts from a known state. A run that resumes from a checkpoint restores zeroed gradients: an accumulation window is never carried across a restart.

## 4. Supported losses

| Loss | Definition | Stability rule |
|---|---|---|
| Cross-entropy | over class logits and integer targets | computed via the log-sum-exp form with the maximum logit subtracted before exponentiation; the fused softmax-cross-entropy form avoids materialising the probability tensor |
| Mean-squared error | between a prediction and a target | computed in `f32` even when the prediction is stored as `f16` or `bf16`; the mean is taken over the declared axes with a declared reduction order |
| KL divergence | between a teacher distribution and a student distribution | the teacher distribution is normalised before the divergence is taken; log terms are evaluated only for positive probabilities, and a zero probability yields a zero contribution rather than an infinite term |

General numerical rules: a loss is always accumulated in `f32`; a loss value that is not finite is a stability fault (§10), not a value to be propagated; and the loss expression, its normalisation and its reduction axes are declared in the request rather than defaulted silently.

## 5. Optimizers

| Optimizer | Update rule (schematically) | Per-parameter state |
|---|---|---|
| SGD with momentum | `v ← μ·v + g`; `p ← p − η·v` (optionally Nesterov) | one momentum buffer |
| Adam | moment estimates with bias correction | two buffers (first and second moment) |
| AdamW | Adam with decoupled weight decay | two buffers, plus the decoupled decay applied to the weights directly |
| RMSprop | exponentially-averaged squared gradient | one buffer |

**Master weights in `f32`.** When a model's weights are stored in a reduced-precision format (`f16`, `bf16`, `int8`, `int4`), the optimiser keeps an **f32 master copy** of the trainable weights, applies the update to the master copy, and casts the result back to the storage precision. This costs one extra f32 copy of the parameter set and is what makes a mixed-precision update well defined.

**State memory cost.** The optimiser state is proportional to the parameter count: one buffer for SGD-with-momentum and RMSprop, two for Adam and AdamW, each of the master-weight precision. The static footprint of a training run is therefore computable up front from the parameter count, and that computation is part of the planning step in §7.

**Configuration.** The learning rate, the momentum or beta terms, the epsilon, the weight decay and the gradient-clipping threshold are configuration values, recorded in the run configuration and written into every checkpoint, so that a resumed run uses the values it was started with.

## 6. Training loop

**The `train_loop` region.** The training loop is expressed as an IR region of kind `train_loop`, containing the forward, the loss, the backward, the accumulation boundary, the clipping step, the optimiser update and the loop control. Making the loop a region rather than engine-internal control flow means the whole training computation is inspectable in the canonical IR rendering and can be diffed between runs.

**Steps and batches.** The configuration states the number of steps (`training.steps`, which is the `bound` of the `train_loop` region), the batch strategy and token budget, the micro-batch size, the number of accumulation micro-batches per optimiser step (`training.batch.accumulation`), the gradient-clipping threshold (`training.clip.max_norm`), the checkpoint interval (`training.checkpoint.every_steps`) and the evaluation interval. The step counter is the unit of scheduling: the learning-rate schedule, the data cursor and the checkpoint are all keyed by it.

**Learning-rate schedules.** Warmup (linear or constant) followed by decay; cosine decay with an optional minimum learning rate is the second supported form. The schedule is a pure function of the step index and the recorded configuration, so a resumed run continues the schedule at exactly the right point without needing to replay it.

**Deterministic seeding and RNG streams.** A run has a **master seed**, from which **separate streams** are derived for distinct purposes — data shuffling, dropout, and any other stochastic operation. Deriving separate streams rather than sharing one means that changing the amount of data consumed in one place does not perturb the draws in another. The derivation function and the master seed are recorded in the run configuration and in every checkpoint. The engine records which stream produced which draw, so that a divergence between two runs is attributable to a specific stream.

## 7. Memory strategy

**Gradient accumulation.** A step that is too large to run in one piece is split into micro-batches whose gradients accumulate into the parameter buffers; the optimiser applies one update per accumulation window.

**Micro-batching.** The micro-batch size (`training.batch.micro_batch`) is the lever that trades throughput against activation memory: activations for a micro-batch are proportional to the micro-batch size and the sequence length. The batch strategy itself may be a token budget rather than a fixed count, so the effective batch is bounded by tokens rather than by sequences.

**Activation checkpointing.** Checkpointing is applied at **segment granularity**: the model is partitioned into segments (for a decoder-only Transformer, the natural segment is one block), and only the segment boundaries are retained during the forward pass; the interior activations of a segment are recomputed during the backward pass. The segmentation is chosen by the planner (§below) from the memory budget and the measured activation footprint of a segment, and the choice is recorded — the recompute cost of a segmentation is a trade the planner makes explicitly, not an accident of implementation.

**Optimiser state offload.** As an option, optimiser state may be offloaded to a file and streamed back in during the update. This trades I/O for resident memory; the choice is a configuration value, and the resulting memory and time behaviour must be measured rather than assumed.

**Planning the run up front.** Before the first step, a planner computes the run's **static footprint** — trainable weights, f32 master weights, optimiser state, gradient buffers — plus the **activation peak** implied by the segmentation, the micro-batch size and the sequence length, and compares the total with the declared budget. If the plan does not fit, the run **does not start**: it returns the structured `OutOfBudget` error (`NOVA4001` `memory_budget_exceeded`) naming the requested and available bytes and the component that does not fit. NOVA does not promise to prevent out-of-memory conditions; it commits to budgeting, to memory-pressure management, and to failing safely with a legible error rather than to a crash.

## 8. Dataset streaming

**Format.** A dataset is a `.nvd` container (magic bytes `NVD\x01`) organised as a **manifest plus per-shard token streams**. The manifest lists the shards with their record counts, token counts and checksums, records the tokenizer reference, and carries dataset-level metadata. Each shard section holds pre-tokenised token ids in a fixed-stride record layout and carries its own checksum.

**Tokenisation.** Shards are pre-tokenised. The manifest records the tokenizer reference; a mismatch between the manifest's tokenizer and the tokenizer attached to the run is refused with `NOVA8016` `dataset_invalid` rather than silently mis-trained.

**Never materialised.** The dataset is **always streamed**: a shard is read incrementally, and the resident working set is bounded by the shuffle buffer and the batch, not by the corpus size. There is no "load the entire dataset" mode. The streaming discipline is a property of the format's layout, not a convention a caller may or may not follow.

**Bucketing by length.** Records are grouped by length so that a batch contains records of similar length, which limits padding waste. The bucketing policy is engine policy over the stream and is recorded in the metrics, because it changes the effective batch composition and therefore the loss trajectory.

**Shuffle buffer.** A bounded buffer of records is drawn ahead of the consumer and shuffled within the buffer. The buffer size is a configuration value; it bounds the randomness of the ordering and the resident data footprint simultaneously.

**Prefetch.** The Dataset Engine prefetches shards and records ahead of the consumer, with a configurable depth. Prefetch depth is engine policy and is exposed as such rather than hidden; the training metrics report data-wait time so that a data-bound run is distinguishable from a compute-bound one.

**Data cursor.** The cursor records the shard id, the record index within that shard, and the position within the shuffle buffer, so that a resumed run continues at the same point in the data stream rather than restarting the epoch.

## 9. Checkpointing

### 9.1 Contents

A `.nvc` checkpoint (magic bytes `NVC\x01`) contains:

| Part | Content |
|---|---|
| Header | magic, container version, producer version, section table |
| Weights | the model state, in the storage precision used by the run |
| Optimiser state | the buffers of §5, plus the f32 master weights where they exist |
| Step counter | the global step index |
| RNG states | the state of every derived stream, and the master seed |
| Data cursor | the shard id, record index and shuffle-buffer position of §8 |
| Configuration | the run configuration and the schedule parameters, with a digest |
| Integrity | checksum over the content sections |

### 9.2 Atomic write

A checkpoint is written to a **temporary file, flushed with `fsync`, and then `rename`d into place**, with the containing directory flushed afterwards. `rename` within a directory is atomic, so a crash at any point leaves either the previous checkpoint or the new one — never a partially written file presented as a checkpoint.

### 9.3 Checksum and crash safety

The content checksum is verified when a checkpoint is loaded; a mismatch refuses the load with `NOVA8017` `checkpoint_invalid`, naming the section. A checkpoint whose completion flag is absent is treated as incomplete and is rejected rather than resumed from. A leftover temporary file from an interrupted write is inert and is removed on the next successful write. A checkpoint that was never completed is never visible through the load path.

### 9.4 Resume procedure

Resume loads the checkpoint, verifies the checksum, restores the weights, the optimiser state and the master weights, restores every RNG stream, restores the data cursor, sets the step counter, and re-derives the learning-rate schedule position from the step counter. The restored configuration is compared against the configuration supplied with the resume request; a mismatch is refused, because silently running with different hyper-parameters is worse than failing.

### 9.5 Resume-equivalence requirement

**Resuming must reproduce the same trajectory as an uninterrupted run, within tolerance.** Concretely: with the same configuration, the same seed and the same data, a run that is interrupted at step *k* and resumed must produce, for every subsequent step, a loss within the tolerance of the op class concerned, a parameter set within the accumulated tolerance of the update path, and the same RNG-derived draws (because the stream states were restored rather than restarted). This is a requirement on the implementation, not a measured property; the conformance suite of §14 is the procedure that would test it.

## 10. Numerical stability

**NaN and Inf detection.** The Tensor Engine's check-non-finite mode is applied to the loss and to the gradient buffers, at a configurable frequency (every step by default). A non-finite value is a stability fault: the run stops at a defined step with a structured `NOVA7xxx` error naming the tensor, the step and the value. It is not a crash, and it is not a silently skipped batch.

**Gradient explosion.** Global-norm clipping (§3) is the primary control. A configuration may additionally set a hard gradient-norm threshold above which the optimiser step is **skipped** and the event recorded; skipping is an explicit, recorded decision, and the number of skipped steps is reported in the run summary so that a run's loss curve is never silently distorted.

**Loss divergence policy.** A run tracks its best loss so far. If the loss exceeds a configured multiple of that best value for a configured number of consecutive steps, the run stops and reports divergence, with the step index, the loss trajectory and the configuration that produced it. The policy is configurable and is recorded in the run configuration.

**Mixed-precision policy.** Weights and activations may be stored in `f16` or `bf16`; **accumulation across optimiser steps is always `f32`**, the loss is always computed in `f32`, the master weights are always `f32` (§5), and no optimiser state is ever held in a reduced-precision format. Within a step, `f16` and `bf16` inputs are promoted to `f32` for accumulation. The precision of each tensor is a property of the IR value, and the promotion rules are part of the operation's definition rather than of the kernel's discretion.

## 11. Agent-facing operations

The request intents of `nova.request/1` are `describe_model`, `build_graph`, `configure_inference`, `configure_training`, `run_benchmark` and `inspect`; the table names the engine capabilities those intents reach.

| Capability | Reached by | Input | Result | Typical error |
|---|---|---|---|---|
| Define an architecture | `configure_training` (`architecture`) | architecture descriptor, parameter counts, precision policy | a trainable model definition | `NOVA2xxx` schema error; `NOVA4001` budget error |
| Attach a dataset | `configure_training` (`data`) | artefact reference for a `.nvd`, plus the tokenizer reference | a dataset handle | `NOVA8016` format or tokenizer-mismatch error |
| Configure the optimiser | `configure_training` (`training.optimizer`) | optimizer kind, learning rate, betas, epsilon, weight decay, clipping threshold, schedule, seed | an optimiser configuration handle | `NOVA2xxx` schema error |
| Run N steps | `configure_training` (`training.steps`) | model handle, optimiser handle, dataset handle, step count, micro-batch size | step count, loss values, metrics, counters | `NOVA4002` budget error; `NOVA7xxx` stability fault |
| Checkpoint | `configure_training` (`training.checkpoint`) | model handle, optimiser handle, dataset handle, target path | the checkpoint path and its checksum | `NOVA8017` write or checksum error |
| Resume | `inspect` / `configure_training` | checkpoint path, configuration | a restored training session | `NOVA8017` checksum or format error; `NOVA2xxx` configuration mismatch |
| Release | teardown of any intent | any handle | freed resources, final counters | `NOVA7xxx` runtime error |

Errors surface through `nova.error/1` with the code, the failing stage, the step index where applicable, and — for budget failures — the requested and available bytes. The training research target of §12 is not exposed as an operation; it is a direction of travel, and the engine exposes only the mechanisms a caller can drive explicitly.

## 12. Research target and size ladder

### 12.1 The research target

The training research target is **`R-TRAIN-4GB`**: train a small model from scratch entirely within 4 GB RAM, with a documented steps/s figure and a convergence curve. It is a **target — unproven**. It may be discussed, pursued and partially approached, but it is never presented as an achieved capability, and no text in this document states or implies that it has been reached.

### 12.2 Incremental size ladder

| Rung | Model | Purpose |
|---|---|---|
| 1 | character-level MLP | the first training target (ADR-0005): exercises data → forward → autodiff → backward → optimiser → checkpoint → resume with a workload small enough to inspect by hand, and with few enough degrees of freedom that a regression is visible in a curve |
| 2 | small decoder-only Transformer | introduces attention, the KV cache, RoPE and GQA/MQA, and the activation memory that attention brings |
| 3 | larger configurations of rung 2 | the regime in which memory-budget planning, checkpointing and offload are exercised |

### 12.3 Measurement discipline per rung

Each rung is reported with the same record: parameter count; activation memory (peak, and the segmentation used); gradient memory; optimiser-state bytes and master-weight bytes; sequence length; batch size and micro-batch size; steps/s with its measurement window and repetition policy; the loss curve; peak RSS and the engine's accounted bytes; the hardware profile id, the forced tier, the worker count, the seed and the toolchain versions.

The ladder is a measurement instrument: a rung is not "done" because it trains, but because it trains within its declared budget and its record is complete. No rung in this ladder has been executed at the time of writing, and no figure for any rung appears here.

## 13. Open questions

- **Q1.** Should the backward pass be expressed as IR (and therefore inspectable and optimisable) or as engine-internal adjoint code driven by the recorded graph? Expressing it as IR costs graph size but buys auditability and the Optimizer's reach.
- **Q2.** Should `Grad<T,D>` be a first-class lattice constructor, or should gradients be plain `tensor<T,D>` values with the adjoint association held in the recorder? The first is more explicit; the second keeps the lattice smaller. **Deferred, not open-ended:** `Grad<T,D>` is **reserved for type system 1.1** and is not part of 1.0 (§2.2). The question is therefore *when* 1.1 introduces it and in what form, not *whether* it may be introduced; a version bump and its own ratification are required before it enters the lattice.
- **Q3.** How is activation-checkpoint segment granularity chosen automatically from a budget, and what is the planner's objective when the trade is between recompute time and resident memory?
- **Q4.** Should the global gradient norm be computed exactly, or is an estimate acceptable under a fixed budget? An estimate changes the clipping factor and therefore the trajectory.
- **Q5.** Is quantised training (straight-through estimator) in scope for the first usable version, or is it deferred to keep the differentiable op set small?
- **Q6.** Should the data cursor include the exact contents of the shuffle buffer, so that a resume is bit-identical even if the buffer was partially drained, or is a shard-and-index cursor sufficient within tolerance?
- **Q7.** What is the retention policy for checkpoints — how many are kept, and is rotation an engine policy or a caller responsibility?

## 14. Conformance requirements

An implementation conforms when all of the following hold. The checks are procedures to be executed; no result is recorded here.

1. **Differentiable set is explicit and closed.** The set of differentiable operations is enumerated, versioned with the type system, and every operation outside it produces no adjoint. *Procedure:* for each catalogue row of `TENSOR_ENGINE_SPEC.md` §3, the backward pass either produces an adjoint or is recorded as non-differentiable; sampling produces a `NOVA2xxx` error when a gradient is requested.
2. **Gradient correctness against the Scalar reference.** For every differentiable operation, the adjoint is compared against a finite-difference check on the Scalar tier within the tolerance of the op class, and against the analytic adjoint. *Procedure:* the finite-difference suite runs on small tensors with a step small enough that truncation error stays inside the tolerance.
3. **Accumulation is order-independent within tolerance.** Accumulated gradients over micro-batches match a single-batch gradient within the op-class tolerance, in both `deterministic` and `fast` reduction modes, the latter within the wider bound. *Procedure:* the accumulation suite compares micro-batch accumulation against the equivalent single batch.
4. **Clipping and zeroing.** Global-norm clipping scales every gradient tensor by the same factor, and the buffers are zeroed in place after each step without reallocation. *Procedure:* inspect the buffer allocation counters across a step boundary.
5. **Optimiser state correctness.** Each optimiser's update matches its reference formula on a fixed vector sequence, and the f32 master weight is authoritative when storage precision is reduced. *Procedure:* the optimiser suite replays a fixed gradient sequence and compares against the reference update.
6. **Training loop is inspectable.** The loop appears as a `train_loop` region in the canonical IR rendering, with the schedule position derivable from the step counter alone. *Procedure:* `nova ir --json` output of a training request shows the region and its schedule parameters.
7. **Budget is planned before the first step.** A run whose static footprint plus activation peak exceeds the declared budget is refused before training starts, with the structured `OutOfBudget` error naming the component that does not fit. *Procedure:* the budget suite submits an over-budget run and asserts that no step was executed.
8. **Streaming discipline.** The resident data footprint stays bounded by the shuffle buffer and the batch while traversing a dataset larger than the budget, and no mode exists that materialises the corpus. *Procedure:* the streaming suite traverses a corpus larger than the declared budget and samples the resident set.
9. **Checkpoint integrity and atomicity.** A checkpoint contains the parts of §9.1, is written atomically, and refuses to load on a checksum mismatch. *Procedure:* the crash-safety suite interrupts writes at each stage and asserts that the previous checkpoint remains loadable and the partial file is never presented as a checkpoint.
10. **Resume equivalence.** An interrupted-and-resumed run reproduces the uninterrupted run's trajectory within tolerance, and the same RNG-derived draws, from the same seed and data. *Procedure:* the resume suite runs a short training loop twice — once uninterrupted, once interrupted and resumed — and compares the loss curves, the parameters and the draw sequence.
11. **Stability faults are structured.** A non-finite loss or gradient stops the run with a `NOVA7xxx` diagnostic naming the step and the tensor; a skipped step is recorded; a divergence stop reports the trajectory. *Procedure:* inject a non-finite value into the gradient path and assert the error shape.
12. **No achievement language.** No document states that the training research target has been reached, and no figure appears without a benchmark run id. *Procedure:* `grep -rniE "achieved|already runs|proven to" --include="*.md" .` and check each hit against ADR-0011 §2.4.
