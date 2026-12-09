# ADR-0005 — First supported model architecture: decoder-only Transformer

| Field | Value |
|---|---|
| **ID** | ADR-0005 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Decoder-only Transformer ratified by the project lead as the first architecture (2026-11-12). |
| **Scope** | Which neural architecture the Inference and Training engines support first, the structural choices inside it, and how the `.nvm` container keeps the door open for later architectures. |
| **Related** | ADR-0004, ADR-0006, ADR-0009 · `INFERENCE_ENGINE_SPEC.md`, `TRAINING_ENGINE_SPEC.md`, `MODEL_FORMAT_SPEC.md`, `TENSOR_ENGINE_SPEC.md` |

## 1. Context

The project's primary objective is running and training neural models locally on CPU-only, RAM-constrained machines. The first architecture must therefore be one that:

* exercises the whole engine stack — model loading, tokenisation, prefill, decode, KV cache, sampling, and training — without requiring a GPU;
* has a KV cache whose growth is a first-class memory concern rather than an afterthought (ADR-0004);
* is implementable from a scalar reference kernel upward through the execution tiers (Scalar (reference), SSE2, AVX2 (FMA), AVX-512 (optional future), NEON (future));
* is expressive enough to be a meaningful training target, and small enough to be trained end to end inside a tight budget;
* does not require a format change when a second architecture is added later.

The candidate set was: decoder-only Transformer; encoder-decoder Transformer; a tiny MLP only; and a multimodal architecture.

## 2. Decision

### 2.1 The first architecture is the decoder-only Transformer

The Inference and Training engines support, first, a decoder-only Transformer with the following structural choices:

| Component | Choice | Note |
|---|---|---|
| **Blocks** | pre-norm | normalisation applied before the attention and feed-forward sub-blocks |
| **Normalisation** | RMSNorm | no mean subtraction, no learned bias |
| **Positions** | RoPE | rotary embeddings applied to the query and key projections |
| **Feed-forward** | SwiGLU | gated linear unit with a projection up/down pair |
| **Attention** | multi-head, with **GQA / MQA** support | grouped and multi-query attention reduce KV-cache size, which is the memory constraint that matters most for long contexts |
| **Embeddings** | tied or untied | both configurations are supported and distinguished by the architecture descriptor |
| **Weight quantisation** | optional | `int8_sym`, `int4_sym_g128`, `int4_affine_g64` |

The parameterisation of each choice is described by an explicit architecture descriptor in the model file, so a loader never has to infer it.

### 2.2 A deliberately tiny character-level MLP as the first training target

The Training Engine's first end-to-end target is a **tiny character-level MLP network** — not a Transformer. Its purpose is narrow and explicit:

* it exercises the full training loop (data → forward → autodiff → backward → optimiser → checkpoint → resume) with a workload small enough to be inspected by hand;
* it gives the training engine a correctness oracle that does not depend on attention, KV cache, or long-context memory behaviour;
* it makes a training regression visible as a change in a curve with very few degrees of freedom.

This MLP is a **training** target. It is not the first architecture in the general sense and does not displace the decoder-only Transformer as the architecture the Inference Engine supports.

### 2.3 The `.nvm` container carries an explicit architecture id

The `.nvm` model container (magic bytes `NVM\x01`) records an **explicit architecture id** and an architecture descriptor (block count, head count, head dimension, KV head count, feed-forward width, normalisation and position types, vocabulary size, tying flags, and the quantisation scheme).

Consequences of that choice:

* A reader can dispatch on the architecture id without heuristics, and can reject an unknown architecture with a clear error rather than misinterpreting the file.
* Adding a second family later (a new attention mechanism, a different normalisation, a multimodal adapter) is an **extension of the descriptor vocabulary**, not a format break. The reader's forward-compatible behaviour — skip unknown sections and fields, reject only unsupported major versions — is what makes this safe.
* The descriptor is the single place where architectural truth lives; the engines must not carry a second, divergent copy of it.

## 3. Alternatives considered

| Alternative | Outcome | Reason |
|---|---|---|
| **Encoder-decoder Transformer** | Rejected | Heavier on CPU: it requires both an encoder pass and a decoder pass, and its cross-attention adds a second attention structure and a second set of kernels for no benefit in the target workloads. Its KV handling is also more complex, and cross-attention state is a second memory consumer alongside the decoder cache. |
| **Only a tiny MLP first** | Rejected | It delays the primary inference objective. The Inference Engine's hardest requirements — prefill/decode split, paged KV cache, sampling, long-context memory pressure — are never exercised by an MLP, so the architecture that carries the project's risk would remain unvalidated. The MLP is therefore adopted as the *first training target* (§2.2) rather than as the only architecture. |
| **Multimodal (image/audio) architecture** | Rejected | Out of scope for the first usable version: it adds encoder families for non-text modalities, new format sections, and new input pipelines, none of which the CPU-only, text-focused objective requires yet. |
| **Convolutional / state-space sequence model** | Rejected for the first version | Attractive for CPU efficiency, but it requires a different attention-free kernel family and a different KV/cache model, so it would be a parallel implementation effort rather than an extension. It remains a candidate for a later architecture id. |
| **Unifying everything behind one generic graph** | Rejected | The architecture descriptor is deliberately explicit and typed. A generic graph would be flexible but would push architectural knowledge into the format, making every reader responsible for interpreting it. |

## 4. Rationale

* **It is the workload the objective names.** A decoder-only Transformer with a KV cache is exactly the shape whose memory and throughput characteristics the project is trying to control; choosing anything else would leave the real problem unsolved.
* **Attention kernels are the reason to have SIMD tiers.** Attention, GEMM and GEMV are the operations that dominate both prefill and decode, so they are where the execution tiers pay off. An architecture that avoids them would avoid the project's core engineering problem too.
* **GQA/MQA address the binding constraint.** On a small device, the KV cache can grow faster than the weights do. Supporting grouped and multi-query attention from the start means the cache layout, the page format, and the eviction policy are designed for it, instead of being retrofitted.
* **RMSNorm and SwiGLU are simple, regular, and vectorisable**, which keeps the scalar-reference-to-SIMD path short and makes the accuracy tolerances defensible.
* **RoPE keeps position handling out of the embedding table**, so context extension is a parameter choice rather than an interpolation exercise.
* **The tiny MLP gives training a tractable first correctness case** without claiming anything about training quality; it is a harness for the loop, not a result.
* **An explicit architecture id keeps the format honest.** Formats outlive implementations; an id makes "we do not support this model" a first-class, reportable condition.

## 5. Consequences

### 5.1 Positive

* The Inference and Training engines have a single, well-understood architecture to implement first.
* The architecture descriptor makes model loading a data-driven dispatch rather than a set of guesses.
* Later architectures can be added as new ids with new descriptor fields, without invalidating existing `.nvm` files.
* The training engine gets a small, inspectable oracle for the autodiff and optimiser code paths.

### 5.2 Costs and negative effects

* Supporting GQA/MQA, tied and untied embeddings, and three quantisation schemes multiplies the configuration matrix that the kernels and the tests must cover. The configuration space is the main driver of test-suite size in the engine phase.
* The architecture descriptor is a schema that must be versioned and kept in step with the engines (ADR-0009), and the format spec and the engine spec both reference it.
* Attention implementations are the hardest part of the stack, and choosing an attention-heavy architecture front-loads that difficulty into the earliest phases.
* The tiny MLP training target adds a second model family to the training engine even though it is not a shipping architecture; it must be clearly scoped so it is not mistaken for one.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| The configuration matrix causes a kernel to be wrong for one variant only | Every op has a scalar reference and an accuracy spec; the differential and equivalence suites must enumerate the configuration matrix explicitly rather than sampling it. |
| The architecture descriptor drifts from the engine's actual expectations | The descriptor is the single source of truth and is validated against the engine's accepted descriptor schema at load time; a mismatch is an error in the `NOVA8xxx` range, not a fallback. |
| The quantisation schemes are treated as interchangeable | Each scheme (`int8_sym`, `int4_sym_g128`, `int4_affine_g64`) has its own scaling rules recorded in the model metadata and its own dequantisation kernel; mixing scales across schemes is a defect. |
| GQA/MQA support is nominally present but the KV layout differs per mode, causing cache bugs | The KV page layout is fixed per architecture configuration and is exercised by the paged-KV test suite for each supported head configuration. |
| The tiny MLP is mistaken for the first architecture | It is documented as the first *training target* in this ADR, in `TRAINING_ENGINE_SPEC.md`, and in the model-format spec; the architecture descriptor marks it distinctly. |

## 6. Compliance check

Verification is by inspection of the normative documents and by future test suites. No result is claimed here.

1. **Architecture descriptor is normative:** `grep -n -E 'arch_id|architecture' MODEL_FORMAT_SPEC.md` must locate the architecture id field and the descriptor contents; `grep -n 'NVM' MODEL_FORMAT_SPEC.md` must locate the container magic.
2. **Structural choices are specified:** `grep -n -E 'RMSNorm|RoPE|SwiGLU|GQA|MQA|pre-norm' INFERENCE_ENGINE_SPEC.md TENSOR_ENGINE_SPEC.md` must locate a description of each supported choice.
3. **Quantisation schemes are consistent:** `grep -rn 'int8_sym\|int4_sym_g128\|int4_affine_g64' .` must show the same three scheme names in the model-format spec, the tensor engine spec, and the inference engine spec, and no fourth scheme.
4. **Training target is scoped:** `grep -n -E 'MLP|character-level' TRAINING_ENGINE_SPEC.md` must locate the tiny character-level MLP as the first training target, and the spec must state that it is not the first shipping architecture.
5. **Future test suites (not yet written):**
   * `tests/model/descriptor/` — descriptor round-trip; unknown architecture id rejected; unsupported major version rejected; unknown optional field skipped.
   * `tests/inference/config_matrix/` — the architecture configuration matrix (head counts, KV head counts, tied/untied, quantisation scheme) exercised end to end against the scalar reference.
   * `tests/training/mlp/` — training loop, checkpoint, and resume equivalence for the tiny character-level MLP.

## 7. Status notes

**Approved.** The decoder-only Transformer is the first supported architecture, with the structural choices of §2.1, and the tiny character-level MLP is the first training target.

This approval covers the **architecture family and the container's extensibility mechanism**; it does not cover any performance or capability claim about running or training such a model. The research targets in `PROJECT_SPEC.md` remain targets until a benchmark result exists.

Open items to settle during the implementation phases: the exact descriptor field list and its versioning, whether multimodal adapters are introduced as a new architecture id or as an optional `.nvm` section, and the precise set of kernel configurations the matrix tests must enumerate.
