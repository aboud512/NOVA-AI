# INFERENCE_ENGINE_SPEC — NOVA AI

**Document ID:** NOVA-INF-001
**Version:** 0.1 (Phase 0)
**Status:** Ratified — project lead, 2026-11-14. *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)*
**Date:** 2026-11-13
**Depends on:** `PROJECT_SPEC.md` §5.8 (F1–F7), §7.1 · `ARCHITECTURE.md` §4.2, §6.2, §7 · `MODEL_FORMAT_SPEC.md` (`.nvm`, `.nvt`) · `TENSOR_ENGINE_SPEC.md`
**Related ADRs:** ADR-0004, ADR-0005, ADR-0006, ADR-0011, ADR-0012, ADR-0013, ADR-0021, ADR-0022, ADR-0023, ADR-0029

> **Phase-0 note.** This document specifies intent, contracts and proposed policies. It contains no measurement and asserts no achieved capability. The inference research target in §11 is a target, not a capability, and the training research target is out of scope here.
> *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)*

## 1. Purpose and scope

The Inference Engine loads a model artefact, turns text into tokens, executes the model's forward pass, maintains the state that a decoder model needs between tokens, samples the next token, and reports what it did. It is the component that makes a model *usable* on a device whose RAM is the binding constraint.

**In scope:** model loading and artefact verification; the tokenizer interface; the supported model architectures; the two-stage execution model (Prefill and Decode); the paged KV cache; the sampling algorithms; memory behaviour under a budget; the metric definitions; and the agent-facing operations that expose these capabilities.

**Out of scope:** training, autodiff, optimisation and checkpointing (`TRAINING_ENGINE_SPEC.md`); the tensor kernels themselves (`TENSOR_ENGINE_SPEC.md`); the byte-level container layouts of `.nvm` and `.nvt` (`MODEL_FORMAT_SPEC.md`); and the transport and discovery protocol of the Agent Interface.

**Boundary.** The engine consumes IR regions of kind `orchestration` and `data_source`, and the `model.*`, `embed.*`, `attn.*`, `rope.*`, `matmul.*` and `gather.*` operations inside them. It owns the KV cache, the sampling state and the residency accounting for the model it holds. It does not own the model format, the tensor kernels or the memory allocators: every allocation it requests is charged to the budget hierarchy.

**Error surface.** Failures are values of `Result<T, E>` carrying `Option<T>` where absence is meaningful, and are reported through the request result contract. Malformed or mismatched artefacts use the `NOVA8xxx` (engines/formats) range — `NOVA8004` `format_checksum_mismatch`, `NOVA8007` `format_unknown_architecture`, `NOVA8012` `artefact_hash_mismatch`, `NOVA8015` `tokenizer_invalid`; budget refusals use `NOVA4xxx` (`NOVA4002` `reservation_failed`); runtime faults use `NOVA7xxx`; capability failures use `NOVA3xxx`. The engine never aborts the host process and never proceeds with an artefact it could not verify.

## 2. Model loading

### 2.1 Mapping

A `.nvm` model container (magic bytes `NVM\x01`) is mapped read-only with `mmap`. The file is **not** copied into the heap: the mapping is the weight store, and pages become resident as they are touched. The container's section table is validated structurally before any section is used — offsets within the file, lengths consistent with the file size, no overlapping sections, and a known section kind for each entry. Unknown sections are skipped, not fatal; an unsupported major container version is a refusal.

### 2.2 Per-section checksum verification

Each section carries a checksum over its bytes. Verification is part of the read path, not an optional audit step: a section's checksum is verified before its contents are used for computation. A mismatch is `NOVA8004` `format_checksum_mismatch`, reported with the section kind and offset; the section is not used.

### 2.3 Lazy weight paging

Weights are faulted in lazily. Residency is charged to the budget as pages become resident, and the engine tracks resident weight bytes separately from the file size. When the resident-weight budget is exceeded, the engine applies memory-pressure management (see §8) rather than exceeding the budget.

### 2.4 Verification of external artefacts

A model, dataset or tokenizer is referenced as `{kind, id, hash_alg, hash, version, size_bytes}`. Before an external artefact is used, its content hash is computed with the declared algorithm and compared with the recorded hash. **A mismatch is a refusal:** the engine does not load, does not partially load, and does not substitute the artefact. The refusal is a structured error naming the artefact id, the declared hash algorithm, the expected hash and the observed hash.

The refusal is `NOVA8012` `artefact_hash_mismatch`; a version disagreement is `NOVA8013` `artefact_version_mismatch`. This is the mechanism that binds a model to the tokenizer it was trained with: a `.nvm` and a `.nvt` that do not agree are not a recoverable situation, and the engine treats it as one.

### 2.5 Architecture descriptor validation

The container carries an explicit architecture id and an architecture descriptor (§4). The descriptor is validated against the engine's accepted descriptor schema at load time. A descriptor the engine does not implement is `NOVA8007` `format_unknown_architecture` — a refusal with a clear "unsupported architecture" error, never a best-effort interpretation.

## 3. Tokenizer interface

The tokenizer is a **native byte-level BPE** implemented inside NOVA's own code, stored in a `.nvt` container (magic bytes `NVT\x01`) containing the vocabulary, the ordered merge list, the named special tokens, and an integrity checksum over the vocabulary and merge sections.

**Encode and decode.** `encode(bytes) → token ids` and `decode(ids) → bytes` are total and lossless over byte sequences: every byte value is representable, so no input can fail to encode and no output can be unrepresentable. The mapping is table-driven, with the merge list stored explicitly, so encoding is a deterministic procedure.

**Special tokens.** Special tokens are named, carry their ids, and declare their treatment (`added`, `never_split`, and the like). Recognition of a special token inside user-supplied text is a declared policy of the tokenizer configuration, not an accident of implementation: the default is to recognise configured special-token sequences literally before BPE segmentation, and the configuration records that choice.

**Streaming encode.** The encoder accepts byte chunks and emits token ids incrementally. A token may straddle a chunk boundary, so the encoder holds back the trailing partial candidate and emits it only when the boundary is unambiguous; the interface exposes that hold-back so a caller can reason about latency rather than guessing at it. A flush operation emits the remainder.

**No Python dependency.** No external tokenizer runtime appears in any core execution path. External tools may *produce* a `.nvt` file or act as a comparison oracle in tests, and such use is recorded per ADR-0010, but the runtime path invokes nothing outside the project.

## 4. Model architecture support

The first supported architecture is a **decoder-only Transformer** with the following structural choices, each recorded explicitly in the `.nvm` architecture descriptor so that the loader never infers it:

| Component | Choice | Note |
|---|---|---|
| Blocks | pre-norm | normalisation applied before the attention and feed-forward sub-blocks |
| Normalisation | RMSNorm | no mean subtraction, no learned bias |
| Positions | RoPE | rotary embeddings applied to the query and key projections |
| Feed-forward | SwiGLU | gated linear unit with an up/down projection pair |
| Attention | multi-head with GQA / MQA support | grouped and multi-query attention reduce KV-cache size, which is the memory constraint that matters most at long context |
| Embeddings | tied or untied | both configurations supported and distinguished by the descriptor |
| Weight quantisation | optional | `int8_sym`, `int4_sym_g128`, `int4_affine_g64` |

The **tiny character-level MLP** is the first end-to-end *test* target of this engine: it exercises load → tokenise → forward → sample without attention, KV-cache or long-context behaviour, which makes a failure attributable. ADR-0005 designates it as the first *training* target; the two roles are complementary, and it is not the first shipping architecture.

Attention configuration is not a free parameter: the KV-head count, the head dimension and the quantisation scheme together determine the KV page layout, so a change of configuration changes the cache layout and is exercised by the configuration-matrix tests rather than sampled from.

## 5. Execution model

The engine has **two separate execution paths**, and they are not two code paths through one routine.

### 5.1 Prefill

Prefill consumes the prompt tokens as a sequence. It performs **batched GEMM** over the prompt, running in parallel over sequence tiles, and produces (a) the KV-cache entries for every processed position and (b) the logits for the final position (and, on request, for every position). Prefill is the compute-intensive phase: the arithmetic per token is high because the batch dimension is wide.

### 5.2 Decode

Decode consumes **one token per step**. It uses the **GEMV** path (`matmul.gemv`) against the resident weights and the KV cache, appends one KV entry, and produces the logits for the next token. Decode is **memory-bandwidth bound**: the weights must be streamed for every token, and the arithmetic intensity is low. This is why the Tensor Engine has a separate panel layout and kernel path for GEMV rather than reusing the blocked GEMM path.

### 5.3 The boundary between the stages

Prefill produces the KV cache and the first logits; decode consumes them. The two stages are separately scheduled, separately metered and separately cancellable, and their durations are reported separately in the metrics of §9. A session that interleaves several sequences switches between the stages per sequence according to the session's scheduling policy; that policy is an orchestration concern, and its outcome is visible in the event stream.

**Cross-check path.** The same computation can be executed through the Semantic Reference — `nova-vm`, the deterministic interpreter over the NOVA IR, which never executes machine code and is the numeric oracle for differential testing. Comparing the engine's result against that path is the inference-side instance of the differential-testing discipline of `TENSOR_ENGINE_SPEC.md` §10, and it is the mechanism by which a divergence between the engine kernels and the IR semantics is made visible rather than assumed absent.

### 5.4 Cancellation and safepoints

Prefill is decomposed into sequence tiles, so a long prefill is interruptible at a tile boundary through the IR's `safepoint` region kind; decode is interruptible between steps. Cancellation is cooperative and observable: a cancelled stage reports how far it had progressed, and a partially completed prefill leaves the KV cache in a state the engine either retains as a valid prefix or discards explicitly — it is never left in an ambiguous state.

## 6. KV cache

**Paged layout.** The KV cache is a paged region: the cache is divided into fixed-size pages, and the page size is expressed in **tokens** (`kv_cache.page_tokens` in the request schema — a whole number of positions of one layer's KV), configurable and recorded in the session configuration. A page is the unit of allocation, residency, sharing and eviction. Pages come from the Memory Engine's paged region, and because the budget is charged at page granularity, the granularity of the budget matches the granularity of eviction.

**Page table.** Each sequence owns a page table: an ordered list of page ids, plus, for each page, the position range it covers. The page table is the only structure that maps a sequence's logical history onto physical pages, so eviction and sharing are invisible to the model.

**Prefix sharing by content hash.** Pages are content-addressed by a hash of their KV content. Two sequences whose prompt prefixes produce identical pages share the physical pages, with reference counting; a divergent write to a shared page triggers a copy-on-write of that page. Sharing is therefore an allocation optimisation that does not change what the model computes.

**LRU eviction.** Under memory pressure, the least-recently-used pages are evicted first, subject to the constraint that a page still referenced by a live sequence cannot be evicted. Eviction decisions are counted and reported, because an eviction that silently changes a result's context would be a correctness problem rather than a tuning decision.

**Optional quantised KV.** The KV cache may be stored as `int8` with a symmetric scale per head. Quantisation of the cache is a session-level policy, recorded in the configuration and in the metrics; it changes the numerics of attention and is therefore validated against the same tolerance discipline as any other quantised path (see `TENSOR_ENGINE_SPEC.md` §8).

**Sliding window and context shifting.** A sliding window (`context.policy: sliding_window`) limits the attention span to the most recent *W* positions. When the window is exceeded, context shifting drops the oldest positions from the cache and advances the sequence's position origin. Which positions are dropped, and the resulting position offset, are recorded, because they are observable in the model's output and in the KV-cache accounting.

## 7. Sampling

Supported strategies, named as the `inference.sampling.strategy` enumeration of `nova.request/1`: `greedy`, `temperature`, `top_k`, `top_p`, `min_p` and `repetition_penalty`. The order in which they are applied is canonical and specified, because a different order yields a different token from the same logits: repetition penalty is applied to the logits first, then temperature scaling, then top-k truncation, then top-p truncation, then min-p truncation, then selection from the surviving distribution.

**Seeded RNG.** An explicit seed is required for a reproducible sampling decision. The seed is carried at the envelope level of the Structured Request and governs every RNG stream the request uses, including sampling; when the caller supplies one it is echoed in the result, and when the caller does not, the engine draws a seed — and the seed actually used is always recorded. The RNG *stream* — its identity and derivation — is part of the reproducibility contract: the same seed, the same stream derivation, the same logits and the same reduction order produce the same token sequence.

**Determinism.** Sampling is deterministic given the seed and the reduction order used to compute the logits. When the forward pass ran with `reduce_order: fast`, the logits may differ within tolerance between runs, and consequently the sampled token may differ; the engine records the reduction order alongside the seed so that the two facts are never conflated. **Deterministic Semantics** (same inputs → same defined outputs) and **Reproducible Execution** (same inputs + same toolchain + same configuration → byte-identical artefacts) are kept distinct, and no absolute determinism is claimed.

## 8. Memory behaviour

**Budgeted weight residency.** The weight store is mapped and its resident pages are charged to the budget hierarchy. A session declares its residency budget; the engine keeps the accounted residency within it, and the accounted bytes are reported next to the process-level resident set size so the two are never conflated (ADR-0004).

**Activation buffers from pools.** Activation buffers are taken from the Memory Engine's slab pool and returned to it on release. In the steady state of a decode loop, the engine performs **no per-step heap allocation**: every buffer a step needs is already resident in the pool. The allocation counters of §9 make this observable.

**Streaming of weights.** When the model does not fit in the residency budget, the engine streams weights: layers are faulted in as they are needed and evicted under pressure, so that the working set — not the model size — is what the budget constrains. This is the mechanism that would make the research target of §11 reachable; no claim is made that it has been achieved.

**Memory-pressure management and safe failure.** The engine monitors pressure signals — resident-set ratio to budget, page-fault rate on the weight arena, pool reuse ratio — and degrades before reaching the hard limit, for example by shedding cached KV pages, reducing the resident context, or reducing the working set. Degradation is a recorded decision, surfaced in the metrics and in the request result, never silent. When a reservation cannot be granted, the engine returns the structured **`OutOfBudget`** error (`NOVA4002` `reservation_failed`) reporting the requested bytes, the available bytes, the budget level that refused, and the request that triggered it; a degradation applied on the way there is reported separately as `NOVA4014` `memory_pressure` and `NOVA4015` `degradation_applied`. NOVA does not promise that out-of-memory conditions are prevented; it commits to budgeting, to pressure management, and to failing safely and legibly when the budget is genuinely exhausted.

## 9. Metrics

| Metric | Definition | Measurement source |
|---|---|---|
| Model load time | duration of map, structural validation, checksum verification and artefact hash verification | monotonic clock in the runtime (`novart`), recorded in the load result |
| TTFT (time to first token) | duration from the start of the prefill stage to the first sampled token of that step | monotonic clock, split by stage and reported separately |
| Prefill tokens/s | prompt tokens processed ÷ prefill duration | derived from the prefill stage counters |
| Decode tokens/s | tokens produced ÷ decode duration, over the steady-state steps of the measurement window | derived from the decode stage counters |
| Peak RSS | high-water mark of the process resident set | `getrusage(RUSAGE_SELF).ru_maxrss` and `/proc/self/status` `VmHWM`; both reported |
| Accounted resident bytes | bytes the engine believes it holds (weights, KV pages, activations) | Memory Engine accounting, reported *next to* peak RSS and never as a substitute for it |
| KV cache bytes | bytes of KV pages resident, and the number of pages shared / evicted | engine counters |
| Allocation counts | allocations, bytes, pool hits and misses, reuse ratio | runtime counters |

Every metric record carries the configuration that produced it: hardware profile id, forced tier, worker count, reduction order, quantisation scheme, seed and toolchain versions. This is the measurement discipline of ADR-0011: the definitions above are specified here, the values exist only as measurements taken under that discipline, and no value is stated in this document.

## 10. Agent-facing operations

The capabilities of §2–§8 are exposed through the NOVA Agent Interface, which is the public surface. A Structured Request (schema `nova.request/1`; serialised request container magic `NRQ\x01`) carries these capabilities; the result follows `nova.request.result/1` and the event stream follows `nova.events/1`. The request intents of `nova.request/1` are `describe_model`, `build_graph`, `configure_inference`, `configure_training`, `run_benchmark` and `inspect`; the table names the engine capabilities those intents reach.

| Capability | Reached by | Input | Result | Typical error |
|---|---|---|---|---|
| Build a model | `configure_inference` (`architecture`) | architecture descriptor, dimensions, quantisation scheme, weight reference | a model handle | `NOVA2xxx` schema error; `NOVA4001` budget error |
| Load a model | `configure_inference` (`architecture.weights`) | artefact reference `{kind, id, hash_alg, hash, version, size_bytes}` | a model handle | `NOVA8004` checksum error; `NOVA8012` hash-mismatch refusal |
| Attach a tokenizer | `configure_inference` | artefact reference for a `.nvt` | a tokenizer handle | `NOVA8015` `tokenizer_invalid` |
| Prefill | `configure_inference` (`inference.prompt`) | model handle, token ids, cache policy | logits handle, KV cache handle, prefill counters | `NOVA4002` budget error; `NOVA7xxx` runtime error |
| Decode | the decode step of a configured session | model handle, token id, cache handle | logits handle, decode counters | `NOVA4002` budget error; `NOVA7xxx` runtime error |
| Sample | `configure_inference` (`inference.sampling`) plus the envelope `seed` | logits handle, sampling configuration, seed | token id, the seed used, the RNG stream id | `NOVA2xxx` configuration error |
| Release | teardown of any intent | any handle | freed resources, final counters | `NOVA7xxx` runtime error |

Errors surface as structured `nova.error/1` documents carrying the code, the failing stage, the offending artefact or request field, and — for budget failures — the requested and available bytes. An error is a value in the result contract, not an exception the caller must parse out of a transcript.

The declarative (model-builder) tier covers the operations above. The low-level graph tier, when granted, may submit explicit tensor graphs for the same capabilities (ADR-0022); it is capability-gated, and its absence is reported in discovery rather than discovered by a failed submission.

## 11. Research targets

The inference research target is **`R-1B-4GB`**: running a 1 B-parameter INT4 model on a 4 GB device with a defined context length, and reporting peak RSS. It is a **target — unproven**. It may be discussed, pursued and partially approached, but in NOVA AI documents it is never presented as an achieved capability, and no text here states or implies that it has been reached.

The **training** research target (a small model trained from scratch within 4 GB RAM) is out of scope for this document and is specified in `TRAINING_ENGINE_SPEC.md` §12, where it is likewise labelled a target.

## 12. Open questions

- **Q1.** Should the page size of the KV cache be fixed per architecture configuration, or be a session-level parameter that may be tuned per context length and memory budget?
- **Q2.** Is prefix sharing restricted to whole pages, or should partial-page sharing be supported at the cost of a more complex page table?
- **Q3.** What is the eviction interaction between shared pages and reference counting under memory pressure — is a page evictable while still referenced, with re-fault on use?
- **Q4.** Should quantised KV be permitted while the model's weights are also quantised, or is the combination to be excluded because the error budget compounds?
- **Q5.** How is the position origin after context shifting represented in the page table and in the RoPE offset, so that the model sees a consistent position?
- **Q6.** Does the session scheduler interleave Prefill and Decode across sequences, or does it run a session's stages to completion before switching?
- **Q7.** Which parts of the sampling configuration (for example repetition-penalty window) belong in the request schema `nova.request/1` and which are engine policy?

## 13. Conformance requirements

An implementation conforms when all of the following hold. The checks are procedures to be executed; no result is recorded here.

1. **Loading integrity.** The container is mapped, structurally validated and checksum-verified per section before use; unknown sections are skipped; an unsupported major version is refused. *Procedure:* `grep -n "NVM" MODEL_FORMAT_SPEC.md` locates the magic and the section list; the malformed-input suite covers truncation, a bad section checksum and an out-of-range section offset.
2. **Artefact refusal.** A hash mismatch refuses the load entirely; the error names the artefact, the algorithm, the expected hash and the observed hash. *Procedure:* load a model against a deliberately altered tokenizer and confirm the refusal and that no partial model is usable.
3. **Tokenizer properties.** Encoding and decoding are total and lossless over byte sequences, including invalid UTF-8; special tokens are named and treated as declared; streaming encode holds back a straddling candidate. *Procedure:* the fixed reference vectors from ADR-0006 §6 are checked byte for byte.
4. **Architecture coverage.** The descriptor-driven configuration matrix — head counts, KV-head counts, tied and untied embeddings, quantisation scheme — is exercised end to end against the Scalar reference. *Procedure:* the configuration-matrix suite enumerates the matrix rather than sampling it.
5. **Stage separation.** Prefill and Decode are separate execution paths with separate kernel selection, separate counters and separate durations; a prefill never reports decode counters and vice versa. *Procedure:* inspect the result payload of each stage.
6. **KV accounting.** Every KV byte is accounted to a page; page tables are consistent with the shared/evicted counters; the accounted KV bytes never exceed the cache budget without a recorded eviction. *Procedure:* reconcile the engine's KV accounting with the memory engine's totals.
7. **Sampling determinism.** Given the same seed, the same stream derivation and the same reduction order, the sampled token sequence is identical across repeated runs and across processes. *Procedure:* the reproducibility suite runs each sampling strategy repeatedly and compares.
8. **Seed disclosure.** The seed actually used is present in every sampling result, including when the engine generated it. *Procedure:* `grep -n "seed" nova.request.result/1` in the schema locates the field.
9. **Budget behaviour.** Reservations precede execution; refusals produce the structured `OutOfBudget` error with requested bytes, available bytes and the refusing level; no process aborts on a budget refusal. *Procedure:* the budget suite drives the session past its budget and asserts the error shape.
10. **Steady-state allocation.** A decode loop over a fixed number of steps performs no per-step heap allocation once the pools are warm. *Procedure:* the allocation counters are sampled before and after the loop.
11. **Metric completeness.** Every metric record carries the profile id, tier, worker count, reduction order, quantisation scheme, seed and toolchain versions. *Procedure:* inspect a recorded metric record for the full field set.
12. **No achievement language.** No document states that the inference research target has been reached, and no figure appears without a benchmark run id. *Procedure:* `grep -rniE "achieved|already runs|proven to" --include="*.md" .` and check each hit against ADR-0011 §2.4.
