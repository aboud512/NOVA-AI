# ADR-0006 — Tokenizer and dataset formats: byte-level BPE (`.nvt`) and streamed shards (`.nvd`)

| Field | Value |
|---|---|
| **ID** | ADR-0006 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Ratified by the project lead, session of 2026-11-13, by transcription of the session brief (see decisions/README.md §Change log). |
| **Scope** | The tokenizer format (`.nvt`) and the dataset format (`.nvd`), including the decision to implement byte-level BPE natively inside NOVA and to stream datasets rather than materialise them. |
| **Related** | ADR-0004, ADR-0005, ADR-0009, ADR-0010 · `MODEL_FORMAT_SPEC.md`, `TRAINING_ENGINE_SPEC.md`, `INFERENCE_ENGINE_SPEC.md` |

## 1. Context

Two format decisions gate both the Inference and the Training engines.

**Tokenization.** The Inference Engine must turn text into token ids without depending on anything outside the project: the project-owned core includes the compiler, optimizer, native code generator, runtime, the memory / tensor / inference / training / quantization / dataset engines, model storage, the security model, and the benchmark engine, and nothing in a core execution path may rely on an external framework or an external Python runtime. A tokenizer that must be loaded through a Python process therefore disqualifies itself. The tokenizer must also be lossless at the byte level, so that any byte sequence can be tokenized and reconstructed, and so that partially-seen text never fails.

**Dataset handling.** The Training Engine must consume corpora larger than the memory budget of the target devices. If a dataset must be loaded into RAM before training begins, the largest trainable corpus is bounded by RAM rather than by disk, and the whole training objective is constrained by the wrong resource. Datasets therefore need a sharded, streamable layout, and the streaming discipline needs to live in the format rather than in a convention.

The candidate tokenizers were SentencePiece/Unigram, byte-level BPE, and a Python-loaded BPE; the candidate dataset layouts were a monolithic file, sharded binary shards with a manifest, and a text corpus tokenised on the fly.

## 2. Decision

The decision recorded here is a **proposal**; it is not in force until this ADR is ratified.

### 2.1 The tokenizer is byte-level BPE, implemented natively

The tokenizer is a **byte-level BPE** implemented inside NOVA's own code, with **no Python dependency** and no external tokenizer runtime in any core path.

* **Byte-level.** The unit of tokenization is the byte. Every byte value has a representation, so the mapping text ↔ token ids is total and lossless: any input can be encoded and decoded without failure, and unknown input never triggers an error path.
* **BPE.** Merges are learned ahead of time and stored explicitly, so encoding is a deterministic table-driven procedure with no training-time dependency inside the runtime.

### 2.2 The `.nvt` container

The tokenizer is stored in a `.nvt` container with magic bytes `NVT\x01`, containing:

| Part | Content |
|---|---|
| Header | magic, container version, producer version, section table |
| Vocabulary | token strings and their ids, including the special tokens |
| Merge list | the ordered BPE merge rules |
| Special tokens | explicit, named, with their ids and their treatment (added, never split, etc.) |
| Integrity | checksum over the vocabulary and merge sections |

The merge list and the vocabulary are both required: the merge list defines how text is segmented, the vocabulary defines the id space, and the checksum binds them together so a truncated or edited file is detected rather than silently mis-encoded.

### 2.3 Datasets are sharded binary `.nvd` shards, always streamed

A dataset is a `.nvd` container with magic bytes `NVD\x01`, organised as a **manifest plus per-shard token streams**:

| Part | Content |
|---|---|
| Header | magic, container version, producer version, section table |
| Manifest | shard list with per-shard record counts, token counts, and checksums; tokenizer reference; dataset-level metadata |
| Shard sections | pre-tokenised token id streams, one per shard, each with its own checksum |

Datasets are **always streamed**. A shard is read incrementally; the dataset is never fully materialised into RAM. The streaming discipline is a property of the format's layout — fixed-stride token records inside shard sections — not of a convention that a caller may or may not follow.

### 2.4 Batching, shuffling, and prefetching are engine concerns, not IR content

Batching, shuffling, and prefetching are the **Dataset Engine's** responsibility. They are runtime policy over a stream and are deliberately **not** part of the NOVA IR (NIR): the NIR describes the computation (a tensor graph), not the data-supply strategy that feeds it. A batch size or a shuffle seed that leaked into the IR would make the IR depend on data-supply details and would prevent the same graph from being reused across sampling strategies.

What *does* cross into the IR is the shape contract: the graph consumes tensors of a declared shape, and the dataset engine is responsible for producing them.

### 2.5 Runtime independence

Tokenization and dataset reading run inside the project-owned engines. External tools may be used to *produce* a `.nvt` or `.nvd` file, or as a comparison oracle in tests, but the runtime path itself must not invoke an external tokenizer or an external data pipeline. Such uses must be recorded per ADR-0010.

## 3. Alternatives considered

| Alternative | Outcome | Reason |
|---|---|---|
| **SentencePiece / Unigram** | Rejected | Harder to reimplement natively without taking a dependency: Unigram's segmentation relies on a large probabilistic model and specific normalisation behaviour, both of which are hard to reproduce bit-exactly. Byte-level BPE is simpler, fully specified by its merge list, and lossless over bytes. |
| **Tokenizers loaded via a Python process** | Rejected | Breaks runtime independence: it would put a Python interpreter in the inference path, add a process boundary to the hot loop, and make the tokenizer a non-project-owned dependency in a project whose stated goal is an independent compute stack. |
| **One monolithic dataset file** | Rejected | Poor streaming and poor shard parallelism: a monolithic file cannot be read concurrently by data-loader threads without either duplicating the file or serialising access, and it offers no per-shard checksum. |
| **Text corpora tokenised on the fly** | Rejected as the primary format | On-the-fly tokenisation makes the corpus text the source of truth and pushes tokenisation into the training hot path. Pre-tokenised shards make the data path reproducible and independent of the tokenizer version in use. Text remains an acceptable *input* to a build step that produces `.nvd`. |
| **Storing raw text inside `.nvd` shards** | Rejected | Defeats the purpose of pre-tokenisation and forces the training loop to depend on the tokenizer. |
| **Putting batch/shuffle policy in the IR** | Rejected | It couples the computation description to a data-supply strategy and prevents graph reuse across sampling policies. The IR keeps shape contracts; the engine keeps policy. |
| **A `.nvt` that stores only the vocabulary and derives merges at load time** | Rejected | Deriving merges from a vocabulary is ambiguous when the merge order matters; the merge list must be stored explicitly so encoding is exactly reproducible. |

## 4. Rationale

* **Byte-level tokenization is total.** Every byte has a token, so the tokenizer can never fail on input — important for a system whose inputs include agent-generated and user-supplied text of arbitrary encoding.
* **A stored merge list makes encoding deterministic and reproducible.** The same `.nvt` must always produce the same ids; this is required for a repeatable training run and for a comparable inference result.
* **Streaming is the only way the training objective is reachable on small devices.** A resident corpus would make RAM, not disk, the bound on corpus size; sharded streaming makes corpus size a disk question and keeps the resident working set inside the budget hierarchy of ADR-0004.
* **Shard-level checksums localise corruption.** A damaged shard is detected and reported as a shard-level fault rather than failing the whole dataset.
* **Separating the dataset engine's policy from the IR keeps the IR reusable.** The same optimized NIR graph serves different sampling strategies, and the graph remains a description of computation rather than of data logistics.
* **Native implementation preserves independence**, which is a project constraint rather than a preference.

## 5. Consequences

### 5.1 Positive

* The tokenizer is lossless, deterministic, and has no external dependency in the inference path.
* Datasets of arbitrary size can be consumed within a fixed resident footprint.
* Per-shard checksums make corruption detectable and localisable.
* The IR stays free of data-supply policy, so graphs are reusable and the IR spec stays small.
* The `.nvt` / `.nvd` formats are ordinary versioned containers with the same forward-compatible reader rules as the other project formats.

### 5.2 Costs and negative effects

* A native byte-level BPE implementation, including training the merge list and handling the byte-to-unicode mapping correctly, is a real component with real edge cases (multi-byte UTF-8, boundary behaviour, special tokens inside user text).
* Producing `.nvd` files requires a build step over the raw corpus; the corpus and the shard set must both be stored or regenerated deterministically.
* Sharded streaming adds I/O scheduling complexity to the training engine: shard ordering, prefetch depth, and the interaction between prefetch and budget accounting must all be specified.
* A pre-tokenised dataset is tied to the tokenizer version used to produce it; the manifest must record that reference, and a mismatch must be detected rather than silently mis-trained.
* Byte-level tokenization produces slightly longer id sequences than a word-level or vocabulary-level scheme would for natural-language text, which is a cost paid in the model's context budget and in the size of the `.nvd` shards.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| A dataset is produced with one tokenizer and consumed with another | The `.nvd` manifest records the tokenizer reference and its checksum; loading must verify the reference and reject a mismatch with an error in the `NOVA8xxx` range. |
| Streaming I/O starves the compute pool, making training data-bound in an uncontrolled way | The Dataset Engine owns prefetch depth and shard ordering explicitly, and exposes them as engine policy rather than as hidden behaviour; the training engine's metrics must report data-wait time so the behaviour is observable. |
| The byte-level BPE encoder diverges subtly from a reference implementation, corrupting a corpus | The encoder must be validated against a recorded reference implementation as a test oracle only, with fixed test vectors committed to the test suite; divergences are defects, not acceptable variations. |
| The corpus and its shards drift apart | The build step records the source corpus digest in the manifest, and a rebuild from an unchanged corpus must produce identical shard bytes. |
| Shard checksums are computed but not verified on the read path | The reader must verify the checksum of each shard it opens; verification is part of the read path, not an optional step. |

## 6. Compliance check

Verification is by inspection of the normative documents and by future test suites. No result is claimed here.

1. **Format documents exist and are specific:** `grep -n 'NVT' MODEL_FORMAT_SPEC.md` must locate the `.nvt` magic, the vocabulary, the merge list, the special tokens, and the checksum; `grep -n 'NVD' MODEL_FORMAT_SPEC.md` must locate the `.nvd` magic, the manifest, and the shard layout.
2. **Streaming is mandatory:** `grep -n -E 'stream|resident' TRAINING_ENGINE_SPEC.md` must locate the statement that datasets are streamed and never fully materialised; the spec must not permit a "load entire dataset" mode.
3. **Policy placement is correct:** `grep -n -E 'batch|shuffle|prefetch' NOVA_IR_SPEC.md` must locate **no** statement defining batching or shuffling as IR content; those terms may appear only as excluded-from-IR notes.
4. **Independence:** `grep -rn -i 'sentencepiece\|python' MODEL_FORMAT_SPEC.md TRAINING_ENGINE_SPEC.md` must locate only statements that external tokenizers are prohibited or usable solely as test oracles, consistent with ADR-0010.
5. **Future test suites (not yet written):**
   * `tests/format/nvt/` — round-trip; unknown section skip; checksum-mismatch rejection; truncation rejection; encoding determinism across repeated runs.
   * `tests/tokenizer/` — losslessness over arbitrary byte sequences, including invalid UTF-8; special-token handling; fixed reference vectors.
   * `tests/format/nvd/` — manifest and shard round-trip; per-shard checksum rejection; tokenizer-reference mismatch rejection; rebuild byte-identity.
   * `tests/dataset/streaming/` — resident set stays bounded while traversing a dataset larger than the budget.

## 7. Status notes

**Approved.** The byte-level BPE tokenizer in a `.nvt` container and the sharded, streamed `.nvd` dataset container are ratified.

Open items that this ratification does not settle: the exact container section layout for both formats, the byte-to-unicode mapping convention (implementation-defined versus specified normatively — specifying it is preferred, since it affects reproducibility across implementations), the shard record encoding (fixed-stride versus length-prefixed), and whether a `.nvd` may reference a tokenizer by identifier or only by checksum.

Ratifying this ADR ratifies the runtime-independence position for tokenization; introducing an external tokenizer runtime would require a new ADR and would contradict ADR-0010.
