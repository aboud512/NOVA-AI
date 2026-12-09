# NOVA IR SPEC — The Central Internal Representation

**Document ID:** NOVA-IR-001
**Version:** 0.1 (Phase 0)
**Status:** Ratified — project lead, 2026-11-14. *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)*
**Date:** 2026-11-13
**Depends on:** `ARCHITECTURE.md`, `STRUCTURED_REQUEST_SCHEMA.md`, `NOVA_AGENT_INTERFACE_SPEC.md`
**Related ADRs:** ADR-0013, ADR-0017, ADR-0019, ADR-0024, ADR-0025, ADR-0029
**Binary container:** `spec/ir/nir-format.md`

> **AR:** الـ IR هو التمثيل الداخلي المركزي في NOVA. ليس واجهة للكتابة، بل العقد الذي يجمع التحقق والتحسين والتنفيذ. كل ما يدخله يمرّ من Structured Request مُتحقَّق منه.

---

## 1. Role of the IR

The NOVA IR (NIR) is the single canonical internal representation of a computation.

```
Structured Request ──validate──► NOVA IR ──optimise──► LIR ──lower──► kernels ──► CPU
     (public contract)            (central contract)      (internal)      (execution)
```

Three properties define its role:

| Property | Meaning |
|---|---|
| **Central** | It is the only representation the optimizer, the runtime and the engines agree on. There is no second execution semantics. |
| **Validated** | Nothing enters the IR without passing schema, type, effect, capability and resource validation. Invalid IR is not representable. |
| **Inspectable** | The IR has a canonical serialisation and a deterministic human-readable rendering (principle R1, ADR-0024). An operator can always see exactly what was built. |

### 1.1 What the IR is *not*

* It is **not** a language surface. Agents do not author IR text.
* It is **not** a byte-level format agents may emit. Binary `.nir` files enter the system only through the compiler's own writer; agent input is always a Structured Request (ADR-0013).
* It is **not** Turing-complete. See §5.

### 1.2 Separation of the three contracts

| Contract | Audience | Stability | Where specified |
|---|---|---|---|
| **NOVA Agent Interface** | Any AI agent or agent host | Public; stable across minor versions | `NOVA_AGENT_INTERFACE_SPEC.md` |
| **Structured Request** | Any client producing requests | Public; versioned (`nova.request/1`) | `STRUCTURED_REQUEST_SCHEMA.md` |
| **NOVA IR** | Project internals; auditors (read-only) | Internal; versioned by the `.nir` format version | this document |

A Structured Request is *intent*; the IR is *reality*. They are different artefacts with different lifecycles, and the system never conflates them.

## 2. Design constraints

| # | Constraint | Consequence in the IR |
|---|---|---|
| C1 | Typed | Every value has a type from the lattice in §4; every op has a typed signature. |
| C2 | Non-Turing-complete | Only bounded control structures exist (§5). No unbounded recursion, no unbounded loops. |
| C3 | Deterministic semantics | Given the same IR, the same external inputs, the same seeds and the same reduction order, results are bit-identical (§9). |
| C4 | Reproducible execution | The same IR, produced by the same toolchain version, serialises to byte-identical `.nir` (§11). |
| C5 | Self-describing | The module carries its metadata, schema versions, type table and resource declarations, so it can be analysed and validated standalone (ADR-0029). |
| C6 | Explicit effects | Every function and region declares the effects it may perform; the module declares the union as a capability manifest (§7). |
| C7 | Explicit resources | Every allocation and region declares a budget charge; the runtime enforces it (§8). |
| C8 | Auditable | Every op is attributable to a request field; there are no implicit or synthesised operations. |

## 3. Module structure

```
NIR Module
├── header            magic, format version, endianness, flags
├── meta              name, producer, toolchain version, provenance
├── schema_versions   ir / request / type-system / effect-set / resource-descriptor / codegen-ABI
├── types             complete type table (see §4)
├── constants         scalars, shape tables, tensor literals, architecture descriptors
├── functions         top-level functions; each is a region tree
├── resources         declared budgets, seeds, hardware requirements, capability requirements
├── externs           external artefact references (weights, datasets, tokenizers)
├── capabilities      the module's effect manifest (union of all regions)
├── debug             optional source spans and op provenance
└── checksum          section checksums
```

Module-level rules:

* Exactly one entry function is marked `entry` per module (the runtime's starting point).
* Functions may reference only declared externs and only declared capabilities.
* The type table is closed: every type used by an op is present in it.

## 4. Type lattice

### 4.1 Scalar types

| Type | Width | Notes |
|---|---|---|
| `bool` | 1 byte | No implicit numeric conversion. |
| `i8 i16 i32 i64` | 1/2/4/8 | Signed integers, two's complement. Overflow is rejected by the validator, never wrapped. |
| `u8 u16 u32 u64` | 1/2/4/8 | Unsigned integers. |
| `f32 f64` | 4/8 | IEEE-754 binary32/binary64. |

### 4.2 Tensor element (storage) types

`f32`, `f16`, `bf16`, `i8`, `u8`, `i32`, `f64`

* `f16` and `bf16` are **storage-only**: arithmetic on them is performed in `f32` and results are rounded back on store. They are not first-class value types.
* `i4` is not an element type. 4-bit packing is a *quantisation scheme* over `u8` storage, described by quantisation metadata (§8.2).

### 4.3 Composite and resource types

| Type | Shape | Ownership |
|---|---|---|
| `tensor<T, D>` | Static rank `D`; `tensor<T, *>` for dynamic rank | Owned; linearly transferred |
| `tensor<T>` | Dynamic shape | Owned |
| `buffer<T>` | Flat byte buffer with explicit length | Owned |
| `str` | UTF-8, immutable | Owned |
| `model` | Handle to a loaded model | Owned resource |
| `tokenizer` | Handle to a tokenizer | Owned resource |
| `dataset` | Handle to a streaming dataset | Owned resource |
| `fn(A1..An) -> R` | Function type | Borrowed reference |
| `Option<T>` | Optional value | — |
| `Result<T, E>` | Fallible value | — |
| `Grad<T, D>` | A primal tensor paired with its cotangent of the same shape; a compile-time construct of the training path | Owned; never crosses the Structured Request boundary as a value |

> **Reserved for type system 1.1 — not part of 1.0.** `Grad<T, D>` is **not** a constructor of type system **1.0**. It is reserved for **1.1**, whose introduction is a **type-system version change** under ADR-0021 and requires its own ratification. A module produced against type system 1.0 does not carry `Grad` in its type table; the version actually in force is recorded per container in `type_system_version` (`spec/ir/nir-format.md` §6.2). The training path carries the reservation in `TRAINING_ENGINE_SPEC.md` §2.2.

### 4.4 Numeric typing rules

* No implicit narrowing.
* Implicit widening is permitted only between integer types where the target range contains the source range exactly (`i8→i16→i32→i64`, `u8→u16→u32→u64`).
* **No** implicit integer↔float conversion in either direction. Explicit conversion ops (`cast.to_f32`, `cast.to_i32`) are required.
* Float literals in a request are `f64` by default and narrow to `f32` only when the context requires it; the request schema records the resolved type in the produced IR.
* Operations mixing integer and float operands require an explicit cast, inserted by the validator's normalisation step and recorded in the IR.

## 5. Region kinds — the seven boundaries

The IR is organised into **regions**. Each region has a kind, a budget declaration and an effect set. There are six region kinds plus safepoint markers.

| Kind | Purpose | Control | Notes |
|---|---|---|---|
| `tensor_graph` | Pure tensor computation | None | Straight-line dataflow; the bulk of the IR |
| `control_region` | Bounded loop or branch | Bounded | Every loop carries `bound` and `budget_charge` |
| `train_loop` | Training iteration | Bounded by `steps` | Specialised: batch spec, optimizer spec, checkpoint policy, gradient accumulation |
| `orchestration` | Engine-level sequencing | Bounded steps | Stage list with explicit resource acquisition/release ordering |
| `data_source` | Declarative dataset specification | n/a | Describes a *stream*, never its contents |
| `safepoint` | Cancellation / pause point | n/a | Marker inside any region |

### 5.1 Bounded control regions

```
control_region {
    kind: loop
    bound: 64                    # mandatory, static
    index: tensor<i32, 1>        # the loop variable
    budget_charge: { mem_bytes: 0, ops: 64 }
    effects: { pure }
    body: tensor_graph { ... }
}
```

Rules:

* `bound` is **mandatory and static**. The validator rejects a control region without one (`NOVA5012`).
* `bound` may be `unknown` only inside an `orchestration` region, where the engine — not the IR — defines the iteration count; such a region must instead declare a wall-clock budget.
* Loop-carried values are explicit; there is no hidden state.
* A `control_region` may not contain another unbounded `control_region`; nesting depth is capped at 4 (`NOVA5013`).

### 5.2 Training loops

`train_loop` is a first-class region, not a generic loop with extra parameters. It exists so that:

* the optimizer can recognise it and apply training-specific passes (activation checkpointing, gradient accumulation, optimizer-state planning);
* the memory engine can reserve the full activation budget up-front instead of discovering it incrementally;
* the runtime can checkpoint at a well-defined boundary and support exact resume.

Required fields: `steps`, `batch_spec`, `optimizer_spec`, `loss_spec`, `checkpoint_policy`, `accumulation`, `memory_plan`.

**Constraint:** the IR expresses *what* the training loop is; it never contains dataset contents.

### 5.3 Orchestration regions

```
orchestration {
    stages: [
        { op: resource.acquire_model, ref: "m1",  out: $model },
        { op: tokenizer.encode,       in: $text, out: $ids },
        { op: inference.prefill,      in: $model, $ids, out: $kv, $logits },
        { op: inference.decode_step,  in: $model, $kv, out: $next },
        { op: sampling.apply,         in: $logits, out: $token },
        { op: resource.release_model, ref: "m1" }
    ]
}
```

* Stages are ordered; data flow between them is explicit.
* Resource acquisition and release are explicit, so the memory engine can prove the release path and reject unbalanced acquisitions at validation time.
* An orchestration region may not loop indefinitely; engine-level iteration (decode steps) is expressed as a bounded `control_region` inside the stage list.

### 5.4 Data sources

```
data_source {
    spec: {
        artifact:   { kind: "dataset",   id: "ds://corpus/v1",  hash_alg: "sha256", hash: "...", version: "1.0.0" },
        tokenizer:  { id: "tk://bpe/32k",  hash_alg: "sha256", hash: "...", version: "1" },
        streaming: true,
        batching: { strategy: "token_budget", tokens: 4096 },
        shuffle: { buffer: 10000, seed: 12345 },
        prefetch: 2
    }
}
```

* The data source is a **specification**. The dataset engine streams it; the IR never holds the data.
* `streaming` defaults to `true` and may not be set to `false` without a declared memory budget covering the full materialised size.
* Shuffle uses an explicit seed so training is reproducible.

### 5.5 Cancellation

* Every region may contain `safepoint` markers; the runtime checks the cancellation token at each marker and at every loop iteration boundary.
* Long-running engine ops (`inference.decode_step`, `train_loop` iteration) are interruptible at their internal boundaries.
* Cancellation produces a structured result (a `nova.error/1` payload with code `NOVA7009`), never a crash.

### 5.6 Resource limits

Every region and every allocation site carries a budget charge:

```
budget_charge: { mem_bytes: 67108864, ops: 4096, threads: 1, wall_ms: 0 }
```

The runtime enforces these against the session budget (§8, and `MEMORY_ENGINE_SPEC.md`).

## 6. Operation catalogue

Operations are namespaced by family. The catalogue below is the normative set for the first implementation; new families require an ADR. **Note (P3-W3, 2026-11-13): the project lead added the operations `tokenizer.encode` and `sampling.apply` to the existing `resource` and `model` families (no family was added); both carry `mem` effects and `quant_affinity` false.**

| Family | Purpose | Representative operations |
|---|---|---|
| `const` | Constants | `const.scalar`, `const.shape`, `const.tensor` |
| `shape` | Shape manipulation (no data movement where avoidable) | `shape.reshape` (view), `shape.slice`, `shape.concat`, `shape.transpose`, `shape.expand`, `shape.squeeze` |
| `arith` | Elementwise arithmetic | `arith.add`, `arith.sub`, `arith.mul`, `arith.div`, `arith.neg`, `arith.abs`, `arith.min`, `arith.max` |
| `cmp` / `select` | Comparison and selection | `cmp.eq`, `cmp.ne`, `cmp.lt`, `cmp.le`, `cmp.gt`, `cmp.ge`, `select.cond` |
| `reduce` | Reductions | `reduce.sum`, `reduce.mean`, `reduce.max`, `reduce.min`, `reduce.argmax`, `reduce.argmin` |
| `norm` | Normalisation | `norm.rms`, `norm.layer`, `norm.batch` |
| `act` | Activations | `act.relu`, `act.gelu`, `act.silu`, `act.swiglu`, `act.sigmoid`, `act.tanh`, `act.softmax` |
| `matmul` | Matrix products | `matmul.gemm`, `matmul.gemv`, `matmul.bmm` |
| `attn` | Attention | `attn.scaled_dot_product`, `attn.causal_mask`, `attn.grouped` |
| `rope` | Positional encoding | `rope.apply`, `rope.rotate_half` |
| `embed` | Embedding lookup | `embed.lookup` |
| `gather` / `scatter` | Indexed access | `gather.rows`, `scatter.rows` |
| `cast` | Explicit conversions | `cast.to_f32`, `cast.to_i32`, `cast.to_storage` |
| `quant` | Quantisation | `quant.quantize`, `quant.dequantize` |
| `rand` | Seeded randomness | `rand.uniform`, `rand.normal` |
| `mem` | Explicit memory | `mem.alloc`, `mem.free`, `mem.copy`, `mem.fill`, `mem.view` |
| `resource` | External resource handling | `resource.acquire_model`, `resource.acquire_tokenizer`, `resource.acquire_dataset`, `resource.release_model`, `resource.release_tokenizer`, `resource.release_dataset`, **`tokenizer.encode`** (added by P3-W3 per the project lead's instruction, 2026-11-13) |
| `model` | Model-level ops | `model.forward`, `model.layer_stats`, **`sampling.apply`** (added by P3-W3 per the project lead's instruction, 2026-11-13) |
| `ctl` | Control (only inside `control_region`) | `ctl.br`, `ctl.cond_br`, `ctl.yield`, `ctl.break` |
| `io` | I/O (requires `io` or `fs` effects) | `io.read`, `io.write` |

### 6.1 Op-level rules

* Every op declares: name, operand types, result types, shape rules, effect requirements, budget charge, and an optional `quant_affinity` (whether the op is exact in a quantised domain).
* Ops whose shape inference is ambiguous are rejected unless shapes are statically resolvable (`NOVA5021`).
* Ops that would require materialising more memory than the region's budget allows are rejected at validation time, not at runtime (`NOVA4021`).
* Reduction ops carry a `reduce_order` attribute: `deterministic` (fixed tree order, reproducible across thread counts) or `fast` (may vary in the last ULP). The default is `deterministic`.

## 7. Effects and the capability manifest

### 7.1 Effect set

`pure`, `mem`, `io`, `fs`, `net`, `unsafe`

* `mem` — allocation and mutation of owned memory. Implicit in any region that allocates; must be declared.
* `io` / `fs` — I/O and filesystem access.
* `net` — network access.
* `unsafe` — raw memory, foreign code, or any operation that can violate the memory budget.

### 7.2 Capability manifest

Each module carries `capabilities`: the union of the effects of all its regions, plus hardware requirements.

```
capabilities: {
    effects: { mem, fs },
    hardware: { min_tier: "sse2", features: [ "avx2" ], threads: 4 },
    budget: { mem_bytes: 536870912 },
    externs: [ "ds://corpus/v1", "m://model/alpha" ]
}
```

* The runtime checks the module's manifest against the session's granted capability set **before** execution starts (`NOVA3001`).
* A request requiring an effect the session does not hold is rejected during validation, with a code naming the missing capability (`NOVA3002`).
* `hardware.min_tier` is the **minimum** SIMD tier the module requires; the runtime guarantees at least that tier is available, because the Scalar tier is always available.

## 8. Resource declarations and external references

### 8.1 Resource declarations

```
resources: [
    { id: "r_act",  kind: "arena",    scope: "train_loop", mem_bytes: 268435456, reuse: true },
    { id: "r_kv",   kind: "kv_cache", scope: "session",    mem_bytes: 134217728, page_tokens: 32, quant: "int8_sym" },
    { id: "r_seed", kind: "seed",     scope: "module",     value: 12345 },
    { id: "r_time", kind: "time",     scope: "session",    wall_ms: 600000 }
]
```

Kinds: `arena`, `pool`, `kv_cache`, `seed`, `time`, `thread_pool`, `scratch`.

* Declaration is mandatory for anything that reserves memory. The memory engine charges reservations against the session budget *before* execution, so a request that cannot fit is refused up front rather than failing mid-run.
* `seed` resources make randomness reproducible; an RNG op without a seed resource is rejected (`NOVA5017`).

### 8.2 External artefact references

Weights, datasets and tokenizers are **referenced**, not embedded, by default:

```
externs: [
    {
        kind: "model",              // model | weights | dataset | tokenizer
        id: "m://models/alpha-1b",   // stable identifier
        uri: "file:///models/alpha-1b.nvm",   // optional resolution hint, not authoritative
        hash_alg: "sha256",
        hash: "9f2c...c41a",
        version: "1.0.0",
        size_bytes: 548173824,
        quant: { scheme: "int4_sym_g128", group: 128 },
        role: "read"
    }
]
```

Rules:

1. **Identity** is the `id`; the `uri` is only a hint and is never trusted for integrity.
2. **Integrity** is the `hash` plus the named `hash_alg`. The runtime verifies it before use; a mismatch is a hard error (`NOVA8012`).
3. **Version** is explicit and is compared against the artefact's own version field. A mismatch is an error, not a warning.
4. **Size** is declared so the memory engine can refuse an over-budget load before mapping anything.
5. **Embedding is allowed** when the artefact is small and a self-contained bundle is intended; the same fields are then used with `kind: "inline"`.
6. A `.nir` module can therefore be analysed and validated **without** the external artefacts present; they are needed only for execution.

This satisfies ADR-0029 and keeps the IR small, diffable and reproducible.

## 9. Deterministic semantics

The IR defines semantics, not performance. For a given module, external inputs, seeds and `reduce_order = deterministic`:

* **Tensor ops** are defined in terms of exact real arithmetic on the element type, with that type's rounding rules, evaluated in a defined order.
* **Reductions** with `reduce_order: deterministic` use a fixed binary tree over the reduction axis, independent of thread count.
* **Fused** operations must produce results within the tolerance of the unfused equivalent (`TENSOR_ENGINE_SPEC.md`).
* **Quantised** operations are defined on the dequantised value, then requantised with the declared scheme; the `quant_affinity` attribute states whether an op is exact in the quantised domain.
* **Randomness** is drawn only from a seeded stream bound to a `seed` resource; two runs with the same seed and the same execution order produce the same stream.
* **Float contraction** (FMA) is permitted where the hardware tier provides it, subject to the tolerance table.

> This is *Deterministic Semantics*. It is not a promise of bit-identical results across different hardware tiers when `reduce_order: fast` is used, nor across different accumulation widths. Those cases are governed by the cross-backend tolerance policy (ADR-0025).

## 10. Static validation

The validator rejects a module when any of the following holds. Each rejection carries a stable code from `AGENT_ERROR_CODES.md`.

| Check | Example code |
|---|---|
| Type mismatch at an op | `NOVA2104` |
| Shape incompatibility | `NOVA2107` |
| Implicit narrowing or integer↔float conversion | `NOVA2101` |
| Unbounded loop / missing `bound` | `NOVA5012` |
| Loop nesting deeper than the cap | `NOVA5013` |
| Op requiring an effect the module does not declare | `NOVA3003` |
| Allocation exceeding the declared budget | `NOVA4021` |
| Missing seed for a random op | `NOVA5017` |
| Unresolved external reference | `NOVA5024` |
| Type used but absent from the type table | `NOVA2029` |
| Capability requirement not satisfiable by the session | `NOVA3002` |

Validation is **complete** for the rules above: a module that passes validation satisfies them by construction, not by inspection.

## 11. Canonical form and reproducibility

* A module has exactly one canonical serialisation (`spec/ir/nir-format.md`), and the writer emits it deterministically: sorted tables, no hash-map iteration order, no implicit timestamps, no absolute paths.
* The same IR, produced by the same toolchain version, yields byte-identical `.nir` output. The toolchain version is recorded in `meta`.
* The canonical human-readable rendering (R1) is a deterministic function of the canonical form — the IR can always be shown as a stable, diff-friendly listing.

## 12. Versioning

* The IR has its own schema version (`ir_schema_version`), independent of the toolchain version and of the request schema version.
* A reader must reject an IR whose major schema version it does not implement, and may skip unknown *minor* additions that are marked optional in the section flags.
* The module records every schema version it depends on (§3), so a mismatch is diagnosable without guessing.

## 13. Open questions

| # | Question | Planned resolution |
|---|---|---|
| Q1 | Should the IR expose a stable instruction-level API for external tools, or stay internal? | Phase 2 — internal, with a read-only inspection surface (`nova.ir/1`). |
| Q2 | What is the exact tolerance table for fused versus unfused ops? | `TENSOR_ENGINE_SPEC.md`, Phase 5. |
| Q3 | Should `orchestration` regions express engine-level retry loops? | Phase 3 — likely yes, with a bounded retry count. |
| Q4 | How are quantisation parameters attached to IR tensors versus external weight files? | Phase 6 — provisionally: scheme and group in the extern entry, scales in the weight file. |

## 14. Conformance

A conforming implementation:

1. Rejects every module violating §10.
2. Produces byte-identical canonical output for the same logical module (§11).
3. Executes a module with `reduce_order: deterministic` identically across thread counts and across the Scalar, SSE2 and AVX2 tiers, within the published tolerances (§9).
4. Refuses to execute a module whose capability manifest exceeds the session grants (§7).
5. Verifies external artefact hashes before use and refuses on mismatch (§8.2).
