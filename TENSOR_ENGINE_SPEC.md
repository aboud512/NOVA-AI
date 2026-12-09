# TENSOR_ENGINE_SPEC — NOVA AI

**Document ID:** NOVA-TNS-001
**Version:** 0.1 (Phase 0)
**Status:** Ratified — project lead, 2026-11-14
**Date:** 2026-11-13
**Depends on:** `PROJECT_SPEC.md` §5.7 (X1–X7), §5.12 (H1–H2), §6, §7.1 · `ARCHITECTURE.md` §4.2, §7, §8 · `spec/ir/nir-format.md` (schema `nova.ir/1`)
**Related ADRs:** ADR-0004, ADR-0005, ADR-0011, ADR-0012, ADR-0013, ADR-0021, ADR-0022, ADR-0023, ADR-0025, ADR-0027

> **Phase-0 note.** This document specifies intent, contracts and proposed policies. It contains no measurement and asserts no achieved capability. §7 was ratified by the project lead on 2026-11-14 — every numeric value in §7 is a *ratified tolerance value*, not a result. The research target named in §8.4 remains a target.

## 1. Purpose and scope

The Tensor Engine is the project-owned component that defines and executes *tensor values* and *tensor operations*. It is the numerical substrate beneath the Inference, Training and Quantisation Engines, and it decides how a tensor operation maps onto a concrete CPU execution tier.

**In scope:** the tensor descriptor and its storage layouts; the operation catalogue with shape and broadcasting rules; the execution tiers and the dispatch mechanism; blocking, tiling and threading policy; numerical policy (tolerances, FMA contraction, NaN/Inf propagation); quantised kernel structure and the *procedure* for evaluating accuracy; the autotuning interface; and the verification requirements the engine must satisfy.

**Out of scope:** the container layouts of `.nvm`, `.nvt`, `.nvd` and `.nvc`; the normative IR schema (`nova.ir/1`); the Agent Interface transport and discovery; and the orchestration policies of the Inference and Training Engines. Where this document names an IR operation, that name refers to the IR schema, which remains the single normative source for the opcode set.

**Boundary.** The engine consumes IR regions of kind `tensor_graph`, `control_region` and `safepoint`. It owns neither the IR, the memory hierarchy nor the model formats. Every allocation it needs comes from the Memory Engine facade and is charged to the budget hierarchy.

**Error surface.** Engine failures are values of `Result<T, E>` and never abort the host process. A budget refusal is the structured `OutOfBudget` error (`NOVA4002` `reservation_failed`), not an out-of-memory crash. A deviation from the reference beyond a published tolerance is `NOVA8022` `numerical_tolerance_exceeded`; a disagreement with the semantic reference is `NOVA8024` `differential_mismatch`; a result that changes between identical runs is `NOVA8025` `reproducibility_violation`; a missing kernel for a shape class is `NOVA8021` `kernel_not_found`. Numeric faults in the runtime use the `NOVA7xxx` range, and tier-selection faults use `NOVA6xxx`.

## 2. Tensor representation

### 2.1 Descriptor

A tensor value is a descriptor plus optional storage metadata:

```
TensorDescriptor {
    ptr:       *u8          // base pointer of the owning allocation
    shape:     [D]u32       // extent of each axis, in elements
    strides:   [D]i64       // element stride of each axis
    dtype:     StorageType  // f32 | f16 | bf16 | i8 | u8 | i32 | f64
    layout:    LayoutTag    // row_major | blocked_gemm | panel_gemv | quant_packed | broadcast
    offset:    u64          // element offset of axis 0 origin from ptr
    ownership: OwnershipTag // owned | borrowed | pooled
}
```

Strides and offset are counted in **elements**, not bytes, so a descriptor is dtype-independent and can be reinterpreted by `cast.to_storage` without a repack. `layout.broadcast` denotes a stride-0 view: an axis with stride zero repeats its extent; broadcast views are read-only, and materialising one is an explicit `mem.copy`. `ownership` records whether the value owns its storage, borrows it from a caller, or holds a pooled buffer returned to the slab pool on release. A `tensor<T,D>` is linear with respect to `buffer`: it is moved, not aliased, unless the descriptor is explicitly a borrowed view. The element (storage) types are `f32`, `f16`, `bf16`, `i8`, `u8`, `i32`, `f64`. The lattice is `tensor<T,D>` with statically known rank `D` (ADR-0021); dynamically shaped tensors are not members of the lattice and are expressed as `buffer` plus an explicit shape descriptor.

### 2.2 Layouts

| Layout | Structure | Used by |
|---|---|---|
| `layout.row_major` | contiguous; stride of axis `i` is the product of the extents of axes `i+1..D-1` | elementwise ops, norms, reductions, casts |
| `layout.blocked_gemm` | operands stored as micro-tiles of `MC × KC` and `KC × NC`; the K axis blocked at `KC` | `matmul.gemm` in the blocked path |
| `layout.panel_gemv` | weight stored as column panels of `K × P`; the N axis contiguous within a panel | `matmul.gemv`, the Decode path |
| `layout.quant_packed` | quantised payload packed along the quantised axis; per-group scales held separately | `int8_sym`, `int4_sym_g128`, `int4_affine_g64` storage |

Layout conversion is never implicit inside a kernel. If an operation needs a layout it does not have, the engine either selects a kernel variant that accepts that layout, or performs an explicit conversion — a `mem.*` operation, charged to the budget, visible in the canonical IR rendering. Conversion cost is therefore never hidden inside a numeric result.

### 2.3 Quantised packing

`int8_sym` — one signed byte per element, symmetric scale (per tensor or per channel, as recorded in the model metadata). `int4_sym_g128` — two elements per byte along the quantised axis; every group of 128 elements along that axis carries one f32 scale. `int4_affine_g64` — two elements per byte along the quantised axis; every group of 64 elements carries one f32 scale and one integer zero-point. The group size is part of the scheme name and is recorded in the artefact metadata. Mixing scales across schemes, or applying a group size other than the recorded one, is a defect and not a tolerance.

## 3. Operation catalogue

Operations are namespaced in the IR vocabulary: `const.*`, `shape.*`, `arith.*`, `cmp.*`, `select.*`, `reduce.*`, `norm.*`, `act.*`, `matmul.*`, `attn.*`, `rope.*`, `embed.*`, `gather.*`, `scatter.*`, `cast.*`, `quant.*`, `rand.*`, `mem.*`, `resource.*`, `model.*`, `ctl.*`, `io.*`. The table is the engine's working catalogue; the IR schema `nova.ir/1` is normative for the opcode set and operand encoding.

**Quantisation affinity.** *Exact* means the result is bit-identical whether operands are stored quantised or in the float reference form, and the operation may be evaluated directly on quantised storage. *Inexact* means evaluation on quantised storage changes the result; such operations dequantise on the fly or accumulate in `f32` and are validated against the float reference within the tolerance of §7.

| Op | Signature | Shape rules | Broadcasting | Quant affinity |
|---|---|---|---|---|
| `const.scalar`, `const.shape`, `const.tensor` | `T → tensor<T,0>`, shape table, `buffer → tensor<T,D>` | rank 0; shape table fixed at validation time; shape from descriptor | none | Exact |
| `shape.reshape`, `shape.transpose`, `shape.squeeze` | `tensor<T,D> → tensor<T,D'>` | equal element count; axis permutation; unit axes removed | none | Exact |
| `shape.expand`, `shape.slice`, `shape.concat` | `tensor<T,D> → tensor<T,D'>` | right-aligned expansion of unit axes; static ranges; one concat axis | per operand | Exact |
| `arith.add`, `arith.sub`, `arith.mul`, `arith.div` | `tensor<T,D> × tensor<T,D> → tensor<T,D>` | equal rank or right-aligned | numpy-style, rank-aware | Inexact |
| `arith.neg`, `arith.abs`, `arith.min`, `arith.max` | `tensor<T,D> × tensor<T,D> → tensor<T,D>` | elementwise; `min`/`max` are binary | numpy-style | Inexact (exact for integer `min`/`max`) |
| `cmp.eq`, `cmp.ne`, `cmp.lt`, `cmp.le`, `cmp.gt`, `cmp.ge` | `tensor<T,D> × tensor<T,D> → tensor<u8,D>` | broadcast to common shape | numpy-style | Exact (predicate) |
| `select.cond` | `tensor<T,D> × tensor<u8,D> × tensor<T,D>` | mask and values broadcast together | numpy-style | Exact (selection) |
| `reduce.sum`, `reduce.mean`, `reduce.max`, `reduce.min`, `reduce.argmax`, `reduce.argmin` | `tensor<T,D> → tensor<T,D'>` | reduces the declared axes; `keep_dims` optional | none | Inexact (exact for integer `max`/`min`) |
| `norm.rms`, `norm.layer`, `norm.batch` | `tensor<T,D> × tensor<T,1> → tensor<T,D>` | normalised axes declared by the op | none | Inexact |
| `act.relu`, `act.gelu`, `act.silu`, `act.sigmoid`, `act.tanh` | `tensor<T,D> → tensor<T,D>` | elementwise | none | Inexact |
| `act.swiglu` | `tensor<T,D> × tensor<T,D> → tensor<T,D>` | gate and up share shape | none | Inexact |
| `act.softmax` | `tensor<T,D> → tensor<T,D>` | normalises over the last axis | none | Inexact |
| `matmul.gemm` | `tensor<T,2> × tensor<T,2> → tensor<T,2>` | inner dims must match | none | Inexact |
| `matmul.gemv` | `tensor<T,2> × tensor<T,1> → tensor<T,1>` | inner dims must match | none | Inexact |
| `matmul.bmm` | `tensor<T,D> × tensor<T,D> → tensor<T,D>` | leading dims broadcast | numpy-style | Inexact |
| `attn.scaled_dot_product`, `attn.causal_mask`, `attn.grouped` | `tensor<T,D> × tensor<T,D> × tensor<T,D> → tensor<T,D>` | head and head-dimension extents must match | none | Inexact |
| `rope.apply`, `rope.rotate_half` | `tensor<T,D> × tensor<T,D> → tensor<T,D>` | head dimension divisible by the rotary period | none | Inexact |
| `embed.lookup` | `tensor<i32,1> × tensor<T,2> → tensor<T,2>` | index count equals result rows | none | Exact (gather) |
| `gather.rows`, `scatter.rows` | `tensor<T,D> × tensor<i32,1> → tensor<T,D>` | index shape defines the result rows | none | Exact (indexed access) |
| `cast.to_f32`, `cast.to_i32`, `cast.to_storage` | `tensor<T,D> → tensor<U,D>` | rank preserved | none | Exact (defined conversion) |
| `quant.quantize`, `quant.dequantize` | `tensor<T,D> ↔ tensor<Q,D>` | group size must divide the quantised axis | none | Inexact (by construction) |
| `rand.uniform`, `rand.normal` | `tensor<T,D>` + seed/stream | extent from the op | none | Exact (given stream) |
| `mem.alloc`, `mem.free`, `mem.copy`, `mem.fill`, `mem.view` | `tensor<T,D> → tensor<T,D>` | shape preserved; a view may adjust offset and strides | none | Exact |
| `resource.acquire_model`, `resource.acquire_tokenizer`, `resource.acquire_dataset` and the matching `resource.release_*` | resource handle | descriptor resolved at execution time | none | Exact |
| `model.forward`, `model.layer_stats` | `model` + `tensor<i32,1>` → `tensor<T,1>` | architecture-specific | none | Inexact |
| `ctl.br`, `ctl.cond_br`, `ctl.yield`, `ctl.break` | control region only | bounded regions | none | Exact |
| `io.read`, `io.write` | byte streams | effect `io` or `fs` | none | Exact |

Effect discipline: the tensor operations are `pure` except `mem.*` (effect `mem`), `io.*` (effects `io` or `fs`), `resource.acquire_*` and `resource.release_*` (effect `mem` for residency, and `fs` where the artefact is file-backed), `rand.*` (requires an explicit seeded stream, so it is not `pure` when the seed is not a constant) and `model.forward` (carries `mem` for the artefact residency it reserves).

## 4. Kernel tiers

The execution tiers are, in increasing capability: **Scalar (reference)**, **SSE2**, **AVX2 (FMA)**, **AVX-512 (optional future)** and **NEON (future)**.

| Tier | Availability | Detection signal | Role |
|---|---|---|---|
| Scalar (reference) | always | none required | The numeric oracle for every operation; the definition of correctness |
| SSE2 | guaranteed on `x86-64` | architectural baseline | Baseline vector path; the floor for `HP-LEGACY` |
| AVX2 (FMA) | when the CPU reports it | `avx2` + `fma` | Selected on `HP-SKY`, `HP-MODERN`, `HP-TINY` when present |
| AVX-512 (optional future) | only on devices that support it | `avx512f` | Optional future target; required by no phase-0 gate |
| NEON (future) | `aarch64` | `neon` | Future target for `HP-ARM` |

**The reference machine (Intel Core i5-7200U, profile `HP-SKY`) supports AVX2 with FMA and does not support AVX-512.** AVX-512 is therefore an optional future target for devices that support it, never a requirement of the reference configuration.

**The Scalar tier is always available** and is not a degraded mode: it is the specification of what every other tier must reproduce. A tier is never selected merely because it is the fastest available; it is selected because it satisfies the dispatch key and its results fall within the tolerance of §7.

**Mandatory fallback chain: `AVX2 → SSE2 → Scalar`.** If CPU feature detection is wrong, ambiguous, or reports an unknown combination, the engine degrades to SSE2 and then to Scalar. It never executes an instruction the CPU does not support, and it never fails to execute merely because a higher tier was unavailable.

## 5. Kernel dispatch

### 5.1 Dispatch key

The dispatch key is the tuple `(op_id, dtype, shape_class, layout, quant_scheme, tier)`.

- `op_id` — the namespaced IR operation.
- `dtype` — the element storage type of the operation.
- `shape_class` — a coarse class of the operand shapes (e.g. `matmul:(M,N,K)`, `elementwise`, `reduce:last_axis`, `broadcast:scalar`, `batch:{1,2,3}`). The class deliberately excludes exact extents so that a kernel is reusable across a shape family.
- `layout` — the operand layout tag.
- `quant_scheme` — `none`, `int8_sym`, `int4_sym_g128` or `int4_affine_g64`.
- `tier` — the execution tier.

### 5.2 Detection

CPU feature detection is performed **once per process**, at runtime initialisation, and the result is frozen into the Hardware Profile. The profile id (`HP-LEGACY`, `HP-SKY`, `HP-MODERN`, `HP-ARM`, `HP-TINY`, or a specific profile hash) is the stable kernel-selection key. No dispatch path may re-query CPU features at call time: a mid-run change of the detected feature set would make the execution tier depend on execution history.

### 5.3 Forcing a tier

A tier override is a **required mechanism**, because cross-backend validation is impossible without it (ADR-0025, Pillar 4). The override is an **internal, test-only facility**: it is established by the test harness before execution — through the environment or a runtime configuration entry that a Structured Request cannot reach — so that a CI job runs the same corpus under Scalar, SSE2 and AVX2 in turn, on the same input, in the same process. A test asserts that an ordinary submission cannot select a tier.

A Structured Request may declare a **minimum** tier requirement (`hardware.min_tier` in the IR), which is a lower bound and not a selection: the runtime may use any tier at or above it, and because the Scalar tier is always available the requirement is always satisfiable. An override that is active is recorded in the run metrics and in the canonical result, so a result produced under a forced tier is distinguishable from a naturally selected one. A forced tier the device does not support is a configuration error reported as a `NOVA6xxx` diagnostic; it is never silently ignored.

### 5.4 Kernel cache

Resolved kernels are cached per Hardware Profile, keyed by the dispatch key. The cache is populated lazily, invalidated only by a change of profile or of engine version, and lookup must not allocate in steady state; misses are resolved under the normal budget rules.

## 6. Blocking and threading

### 6.1 GEMM blocking

The blocked GEMM path partitions the output into `MC × NC` tiles and the reduction axis into `K`-blocks of size `KC`. The parameters `MC`, `KC`, `NC` are selected per shape class and per tier. The `K`-blocking is **cache-aware**: `KC` is chosen so the `MC × KC` and `KC × NC` working sets stay within the cache level the profile reports, and the selection is a function of the profile only — not of the data, the thread count or the call history.

### 6.2 GEMV path

The Decode path (`matmul.gemv`) is memory-bandwidth bound: the weight matrix is streamed once per token and the arithmetic intensity is low. It therefore uses the `layout.panel_gemv` layout, a panel-oriented traversal and vectorised dot products over the contiguous axis. The GEMV path is **not** the blocked GEMM path with `N = 1`; it exists because the access pattern and the blocking parameters differ.

### 6.3 Parallel-for over output tiles

Multi-threaded execution is a **parallel-for over output tiles**: tiles are independent and a barrier occurs at the operation boundary. Tile partitioning is static (tile index → worker) by default, so the partition of the output does not depend on scheduling.

### 6.4 Determinism options

Reductions carry `reduce_order: deterministic | fast`, default `deterministic`.

- `deterministic` — the reduction tree and the tile partition are fixed by the shape class and the worker count, so the same input under the same configuration produces the same defined output regardless of thread scheduling. The worker count is part of the recorded configuration; changing it may change the result within tolerance.
- `fast` — the reduction order may follow the actual schedule, and the result may differ in the last units in the last place between runs with different thread counts. This mode is opt-in and is recorded in the metrics.

**Deterministic Semantics** means: the same inputs produce the same defined outputs under a fixed configuration. **Reproducible Execution** means: the same inputs *and* the same toolchain and configuration produce byte-identical artefacts. The engine guarantees the former within the tolerances of §7, and the latter only where the artefact is a pure function of the recorded configuration. No absolute determinism is claimed.

## 7. Numerical accuracy

### 7.1 Tolerance table

The Scalar tier is the oracle; every other tier is compared against it, and the Scalar tier is the named reference from which every bound is derived (ADR-0025, Pillar 3). The values below are **ratified tolerance values** — specification values, not measurements — ratified by the project lead on 2026-11-14, independently of any benchmark result.

The table is normative, versioned alongside the operation vocabulary, and applied by the comparison harness itself. A bound is stated per operation class, and the values below are the class defaults for the well-conditioned regime. Where the conditioning of an operation depends on the shape — the accumulation depth of a matmul, the reduced extent of a reduction — the published normative table carries a per-regime refinement, because a bound that is only valid for well-conditioned inputs must say so rather than be applied silently everywhere.

> *`attn.*` — bounded by the `act.softmax` class (1e-5); `rope.apply` inherits the elementary-function class (1e-6); `act.swiglu` belongs to the elementwise class (1e-6). (`attn.causal_mask` performs no floating-point arithmetic — a `0.0`/`-inf` fill — and is exact, like the selection class.)*
> *`reduce.argmax`/`reduce.argmin` — exact integer index; ties resolve to the first occurrence (lead ruling 2026-11-14, mirroring the `nova-vm` reference).*

| Op class | Relative bound | Absolute bound | Rationale |
|---|---|---|---|
| Integer ops, `shape.*`, `mem.copy`, `mem.fill`, `gather.*`, `scatter.*`, `embed.lookup` | exact (bit-identical) | exact | No floating-point arithmetic occurs; any deviation is a defect, not a tolerance |
| `cmp.*`, `select.*` | exact on the predicate result | exact | Integer or boolean semantics; a differing predicate is a correctness defect |
| Elementwise float (`arith.*`, `act.*`) | `1e-6` | `1e-7` | A single correctly-rounded operation has no summation error; the bound absorbs FMA contraction only |
| Reductions (`reduce.sum`, `reduce.mean`) | `1e-5` | `1e-6` | Accumulation length grows with the reduced extent; the bound scales with accumulation steps rather than being fixed for all extents |
| `reduce.argmax`, `reduce.argmin` | exact (الفهرس) | exact | مخرج صحيح بقيمة فهرسة؛ التعادل يُحسم للظهور الأول (قرار القائد 2026-11-14؛ مطابق لمرجع nova-vm) |
| `matmul.gemm`, `matmul.bmm`, `matmul.gemv` | `1e-4` | `1e-5` | The longest accumulation chain in the engine; blocking changes the order of the accumulation steps |
| `act.softmax` | `1e-5` | `1e-7` | A normalisation divides by a sum computed under an exponent shift; the bound absorbs the propagated relative error of that sum |
| `act.swiglu` | `1e-6` | `1e-7` | Elementwise class — `gate · silu(up)` is a composition of correctly-rounded single operations, inheriting the elementwise bound (declared explicitly so the catalogue is complete) |
| `attn.scaled_dot_product` | `1e-5` | `1e-6` | Bounded by the `act.softmax` class — the attention normalisation divides by a sum computed under an exponent shift; the bound is inherited from the feeding softmax (v. reference, `act.softmax`) |
| `attn.grouped` | `1e-5` | `1e-6` | The same class — per-head application of the softmax-normalised attention; head-group repetition does not widen the bound |
| `norm.rms`, `norm.layer`, `norm.batch` | `1e-5` | `1e-6` | A square root and a division applied to a reduced sum; the bound is inherited from the feeding reduction |
| `rope.apply` | `1e-6` | `1e-7` | A rotation built from elementary trigonometric functions; the bound is that of the elementary functions, not of an accumulation |
| `quant.*` | per scheme, see §8.3 | per scheme, see §8.3 | Quantisation is inexact by construction and is evaluated against the float reference of the *same* values |

Tolerances are **not** a licence for divergence. A result outside the bound is a failure, reported as `NOVA8022` `numerical_tolerance_exceeded`; a bound is never widened to make a failing test pass.

### 7.2 FMA contraction policy

FMA contraction is permitted only where it is declared, and the declaration is recorded in the kernel metadata.

- `fma_policy: forbid` — the default for elementwise operations. The Scalar reference for `arith.mul` followed by `arith.add` performs two separately rounded operations, and the vector tier performs the same two roundings, so the two agree exactly.
- `fma_policy: allow` — permitted inside the blocked GEMM/GEMV inner loops, where the fused multiply-add removes an intermediate rounding per step. This is the dominant source of the `1e-4` matmul bound and the reason the matmul class is separated from the elementwise class.

The policy is part of the dispatch key, so a kernel compiled with contraction and one compiled without are different kernels with different declared bounds.

### 7.3 NaN and Inf propagation

IEEE-754 semantics are preserved. No fast-math reassociation, no flush-to-zero, no assumption that inputs are finite. A NaN input produces a NaN output for every arithmetic operation; the specific NaN payload is not part of the contract, but the classification (NaN vs. finite) is. `Inf - Inf`, `Inf × 0` and `0 × Inf` produce NaN, per IEEE-754. Signed zero is preserved: `-0.0` does not become `+0.0` under a copy or a cast. `reduce.max` and `reduce.min` propagate NaN if any input element is NaN, rather than skipping it — specified explicitly because "skip NaN" is a common default elsewhere and would silently change a model's behaviour. Detection of non-finite values is a separate, explicit capability: an operation may run under a check-non-finite mode that produces a structured diagnostic rather than letting a NaN propagate silently into a model. The Training Engine's stability checks use this mode (`TRAINING_ENGINE_SPEC.md` §10).

## 8. Quantised kernels

### 8.1 Two strategies

| Strategy | Description | Cost profile |
|---|---|---|
| Dequantise-on-the-fly | quantised storage is unpacked and scaled during the operation | per-element dequantisation cost on the critical path; no float copy of the weight is materialised |
| Pre-dequantised | the weight is materialised in `f32` once and reused | amortises dequantisation over many operations; requires the float copy to fit the budget |

Both are supported. The choice is a **policy decision made by the caller** (the Inference or Training Engine), is declared in the request configuration, and is recorded in the metrics — it is never inferred silently. When the dequantised copy does not fit the budget, the pre-dequantised strategy is refused by the budget check and the caller must use dequantise-on-the-fly; the failure is the structured `OutOfBudget` error.

### 8.2 Scheme-specific kernels

- **`int8_sym`** — symmetric scale; the dequantised value is `scale × q`. An `i8` accumulator path exists only where it is provably exact (e.g. `int8 × int8` products accumulated in `i32`); every other case accumulates in `f32`.
- **`int4_sym_g128`** — symmetric scale per group of 128 elements along the quantised axis; the dequantised value is `scale_group × q`, where `q` is a 4-bit two's-complement value.
- **`int4_affine_g64`** — affine scale and zero-point per group of 64 elements; the dequantised value is `scale_group × (q - zero_point)`.

Each scheme has its own unpack kernel and its own scale handling. A kernel may not be shared between schemes; the scheme is part of the dispatch key (§5.1) and of the kernel cache key.

### 8.3 Accuracy evaluation procedure (method only)

Quantisation accuracy is **evaluated**, never asserted. The procedure:

1. Select a calibration set and an evaluation set of input tensors, and record their identity (digest, shape family, tokenisation) with the result.
2. Compute the reference result with the Scalar tier in `f32`.
3. Compute the result of the quantised kernel.
4. Report, per scheme and per shape class: maximum absolute deviation, mean absolute deviation, the relative deviation distribution, and — where a distributional comparison is meaningful — the divergence between the reference and the quantised output distributions.
5. File the outcome as a measurement record under the benchmark discipline of ADR-0011 (profile, toolchain versions, seeds, command line, run id).

No accuracy figure appears in this specification, and no accuracy claim may be made from a document that does not carry a run id. A result is reported as a deviation from the reference, never as a statement about model quality; a scheme that exceeds its declared accuracy budget raises `NOVA8023` `quantisation_accuracy_degraded`.

### 8.4 Research target

The inference research target `R-1B-4GB` — running a 1 B-parameter INT4 model on a 4 GB device — is a **target, not a capability**. The quantised kernels defined here are the mechanism that would make it reachable; no claim is made that the mechanism exists, works, or is sufficient.

## 9. Kernel autotuning interface

The autotuner is an internal component that selects among *numerically equivalent* candidates.

1. **Candidate enumeration.** For a dispatch key, the engine enumerates the registered kernel variants that satisfy it — several `MC/KC/NC` triples, several vector widths, and both the blocked and panel layouts where both apply. Candidates are enumerated statically from the registry; the tuner generates no new code.
2. **Measurement.** Each candidate is executed on a representative input for the shape class and timed. Noise is handled by repeating the measurement and discarding the fastest outlier according to the repetition policy of the benchmark plan.
3. **Cache key.** The winner is cached under `(profile_id, kernel_id, shape_class)`, where `profile_id` is the Hardware Profile id, `kernel_id` identifies the operation family, and `shape_class` is the coarse shape family of §5.1. The cache is stored per profile and is invalidated by a change in engine version.
4. **Numerical neutrality.** **Autotuning must not change numerical results beyond the tolerance of §7.** A candidate whose output deviates from the Scalar reference by more than the bound for its op class is not a candidate: it is excluded and reported as a defect. The tuner records the observed deviation for the selected candidate so that a later behaviour change is attributable.

The tuner is advisory. A run with autotuning disabled must produce results within the same tolerances; the difference between the two modes is a performance difference, not a semantic one.

## 10. Verification requirements

The engine's correctness rests on five pillars. Each is a requirement, not an achievement.

1. **Fuzzing.** The engine is fuzzed with malformed and adversarial inputs: invalid descriptors, inconsistent strides, out-of-range offsets, mismatched shapes, non-canonical layouts, and arithmetic edge cases (subnormals, infinities, NaN payloads, extreme magnitudes). No input may cause a crash, a read or write outside a descriptor's bounds, or an abort. A violation is a defect, and the fuzz corpus is retained.
2. **Differential testing against the Scalar reference.** Every operation is executed under the Scalar tier and every available tier over a shared input corpus, and the results are compared using the §7 policy. The same corpus is additionally executed through the Semantic Reference (`nova-vm`, the deterministic interpreter over the NOVA IR), so that a divergence is attributable to a kernel, to the lowering, or to the IR semantics rather than left as a single undifferentiated disagreement. Integer, shape and copy operations must match bit-exactly. The corpus must cover the layout, dtype, broadcast and quantisation-scheme combinations of the catalogue, not a sample of them.
3. **Numerical tolerances.** The tolerance table of §7 is machine-readable and applied by the comparison harness itself, so a test cannot pass by using a looser bound than the specification. A tolerance change is a specification change and requires ratification.
4. **Cross-backend validation.** The same corpus runs under a forced tier (§5.3) on every tier the device supports, and the results are compared pairwise. This is the mechanism by which the AVX2 path is shown to agree with the Scalar reference and with the SSE2 path, and by which an SSE2-only `HP-LEGACY` device is shown to produce the same defined outputs as an AVX2 device.
5. **Reproducibility tests.** For a fixed input set, configuration and toolchain, the engine's outputs are compared across repeated runs and across separate processes; a disagreement is `NOVA8025` `reproducibility_violation` and a disagreement with the semantic reference is `NOVA8024` `differential_mismatch`. The requirement is byte-identical artefacts and identical defined outputs under `reduce_order: deterministic`; under `reduce_order: fast` the requirement is agreement within the tolerance of §7. Recorded configurations include the profile id, the forced tier, the worker count, the reduction order and the RNG seeds.

## 11. Open questions

- **Q1.** Must `shape.reshape` be guaranteed to be a view, or is materialisation permitted and observable? A view-preserving rule is cheaper but rules out some shape transitions.
- **Q2.** Should the blocking parameters (`MC`, `KC`, `NC`) be part of the IR, or chosen by the engine from the profile? Engine-owned parameters keep the IR portable; IR-owned parameters make the tile geometry auditable.
- **Q3.** Is an `i32` accumulation acceptable for `int8_sym` matmul where it is provably exact, or is `f32` accumulation required everywhere? The former is cheaper but doubles the kernels to validate.
- **Q4.** Should the engine expose a fused elementwise-chain kernel, or restrict fusion to the allow-listed patterns of ADR-0023?
- **Q5.** How are mixed-precision operand pairs (for example `f16` input with `f32` scale) typed in the lattice: as a distinct operation, or as a `cast.*` inserted by the lowering pass?
- **Q6.** Does `reduce_order: deterministic` remain deterministic when the worker count changes, or must the worker count be part of the recorded configuration for reproducibility?

## 12. Conformance requirements

An implementation conforms when all of the following hold. The checks are procedures to be executed; no result is recorded here.

1. **Catalogue coverage.** Every operation in §3 has a Scalar reference kernel, and every op is classified `exact` or `inexact` for quantisation affinity. *Procedure:* the kernel registry contains one reference entry per catalogue row.
2. **Tier availability and fallback.** The Scalar tier is available unconditionally; SSE2 is available on `x86-64`; the fallback chain is `AVX2 → SSE2 → Scalar`; AVX-512 is used only when the device reports `avx512f`. *Procedure:* run the corpus on a device without AVX-512 and confirm no AVX-512 kernel is selected; force `Scalar` and confirm all results remain within §7.
3. **Dispatch key completeness.** The dispatch key contains all six components of §5.1; a forced tier override changes the selected kernel and is recorded in the run metrics. The override is an internal test-only facility and is **not** reachable from a Structured Request. *Procedure:* force each available tier in turn and confirm the selected kernel id differs and the recorded configuration shows the override; submit an ordinary request that attempts to select a tier and confirm it is refused.
4. **Reference agreement.** Every tier agrees with the Scalar reference within the bound of its op class, and integer, shape and copy operations agree bit-exactly. *Procedure:* the differential harness compares against the §7 table; a tolerance outside the specification is a harness defect and fails the run.
5. **Reduction order.** A reduction with `reduce_order: deterministic` produces identical outputs across repeated runs and separate processes; `reduce_order: fast` produces outputs within the §7 bound. *Procedure:* run the reduction corpus at two worker counts in each mode and compare.
6. **Budget discipline.** Every operation reserves from the budget hierarchy before it starts; a refusal produces the structured `OutOfBudget` error with the requested bytes, the available bytes, the refusing budget level and the triggering operation; no operation proceeds past a refused reservation, and no process aborts on a budget refusal.
7. **Quantisation correctness.** Each scheme has a distinct unpack kernel; the scheme is part of the dispatch key and the kernel cache key; a group size that does not match the recorded metadata is an error rather than a tolerance. *Procedure:* `grep -rn "int8_sym\|int4_sym_g128\|int4_affine_g64" TENSOR_ENGINE_SPEC.md` must locate the three schemes and no fourth.
8. **Autotuning neutrality.** A run with autotuning enabled and a run with it disabled agree within the §7 bound for the same op class. *Procedure:* the reproducibility suite runs both modes over the same corpus.
9. **Effect discipline.** Tensor operations are `pure` except the four categories declared in §3; a `mem.*` operation reserves and releases against the budget. Kernels reached from natively compiled code cross the **NOVA ABI v0** boundary and carry the same dispatch key and the same tolerance declaration as the engine path. *Procedure:* inspect the effect annotation of every registered kernel.
10. **No achievement language.** This document and its descendants state no measured throughput, latency, footprint or accuracy result. Any future figure must carry a benchmark run id. *Procedure:* `grep -rniE "achieved|proves|reaches [0-9]+ " --include="*.md" .` and check each hit against ADR-0011 §2.4.
