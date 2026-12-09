# NOVA AI — Model, Tokenizer, Dataset and Checkpoint Container Formats

| Field | Value |
|---|---|
| **Document ID** | NOVA-FMT-001 |
| **Title** | Model, Tokenizer, Dataset and Checkpoint Container Formats (`.nvm`, `.nvt`, `.nvd`, `.nvc`) |
| **Status** | Ratified — project lead, 2026-11-14. *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)* |
| **Document version** | 0.1 |
| **Date** | 2026-11-13 |
| **Related** | ADR-0005, ADR-0006, ADR-0009, ADR-0013, ADR-0021 · `spec/ir/nir-format.md` (NOVA-IRFMT-001) |
| **Normative scope** | On-disk layout, integrity, versioning and reader obligations for the four native artefact containers. |

## 1. Purpose and scope

NOVA AI is an AI-Native Computing System. Its execution stack consumes artefacts that must be stored, copied, hashed, verified and streamed without relying on any external runtime. This document specifies the four native artefact containers:

| Extension | Artefact | Magic | Primary consumer |
|---|---|---|---|
| `.nvm` | Model | `NVM\x01` | Inference Engine, Training Engine |
| `.nvt` | Tokenizer | `NVT\x01` | Inference Engine, Dataset Engine |
| `.nvd` | Dataset | `NVD\x01` | Dataset Engine, Training Engine |
| `.nvc` | Training checkpoint | `NVC\x01` | Training Engine |

The NOVA IR container is specified separately in `spec/ir/nir-format.md` (NOVA-IRFMT-001). Kernel implementations and the agent-facing JSON surfaces are out of scope here; those are governed by the schema ids `nova.request/1`, `nova.request.result/1`, `nova.error/1`, `nova.events/1`, `nova.session/1`, `nova.capabilities/1` and `nova.ir/1`.

The container versions described here are **independent version lines** (§7). They are not the toolchain version of `nova`, `novart` or `nova-vm`, and they are not the version of the "NOVA ABI v0".

**Evidence discipline.** Phase 0 is documentation only. This document states layout and reader obligations; it states no benchmark result, no measured throughput and no proven capability.

## 2. Conventions

| # | Convention | Requirement |
|---|---|---|
| 1 | Byte order | Every multi-byte scalar is little-endian; signed integers are two's complement. There is no big-endian variant of any format. |
| 2 | Magic and version byte | Every container begins with a 4-byte ASCII magic followed by a 1-byte version discriminator: `NVM\x01`, `NVT\x01`, `NVD\x01`, `NVC\x01`. The `\x01` byte is the *format version byte*, not part of the ASCII mnemonic; a reader must match all five bytes. |
| 3 | Endianness marker | Every header carries a 4-byte endianness marker whose bytes are literally `01 02 03 04`. Any other value must cause refusal, never a byte-swap heuristic. |
| 4 | Alignment | Tensor payloads and bulk payload blocks begin at an 8-byte-aligned offset relative to the start of the file. Padding bytes between sections are zero-filled. |
| 5 | Integrity | Each section carries a CRC32C (Castagnoli) checksum over the section payload bytes, excluding the checksum field itself. The header carries a CRC32C over the header bytes preceding the header checksum field. |
| 6 | Forward-compatible readers | A reader must skip unknown *optional* sections and unknown optional fields, preserving them byte-for-byte if it rewrites the file, and must reject an unsupported major version explicitly with a distinct reported cause. Skipping applies to unknown content only: a section whose checksum fails is an **error**, not a skip. |
| 7 | Self-description | Each container carries enough metadata, schema versions and structural declarations to be analysed and validated standalone. A container that needs an out-of-band side file in order to be *understood* is invalid. |
| 8 | External artefacts | Weights, datasets and tokenizers may be referenced rather than embedded. A reference is always **logical id + hash + explicit version + declared size**, never a path. A path-like hint may be recorded for convenience but is **never trusted** for integrity, resolution or existence. |
| 9 | No absolute paths | No container stores an absolute filesystem path. The only path-like field permitted is a relative URI hint, governed by rule 8. |
| 10 | Budget awareness | A reader operates inside a session budget (§8.2). A container that declares more data than the budget permits is **refused**, not partially mapped. |
| 11 | Type vocabulary | The NOVA types that appear in these containers are `tensor<T,D>`, `model`, `tokenizer`, `dataset`, `buffer`, `Result<T,E>` and `Option<T>`. A model file uses `tensor<T,D>` for parameters and the resource types for the artefacts it declares. |
| 12 | Effect vocabulary | The effect set of an artefact-handling operation is drawn from `pure`, `mem`, `io`, `fs`, `net` and `unsafe`. Reading a model requires `fs`; resolving a network-backed artefact reference requires `net`; the `unsafe` effect is never implied by a model file. |

## 3. The `.nvm` model container

### 3.1 Header layout

| Field | Type | Size | Description |
|---|---|---|---|
| `magic` | bytes | 4 | `NVM\x01` |
| `format_major` | u16 | 2 | Container major version (§7) |
| `format_minor` | u16 | 2 | Container minor version (§7) |
| `flags` | u32 | 4 | Bit 0 `EMBEDDED_WEIGHTS`; bits 1–31 reserved, must be zero |
| `endianness_marker` | bytes | 4 | `01 02 03 04` (§2.3) |
| `producer_toolchain` | string | var | Toolchain that wrote the file, e.g. `nova 0.x.y` |
| `architecture_id` | u32 | 4 | Architecture family id (§3.4) |
| `parameter_count` | u64 | 8 | Total scalar parameter count declared by the model |
| `tensor_count` | u32 | 4 | Number of entries in the tensor directory |
| `quant_scheme_id` | u16 | 2 | Quantisation scheme id (§3.5) |
| `metadata_length` | u32 | 4 | Length in bytes of the META section payload |
| `header_length` | u32 | 4 | Total header size including this field and the checksum |
| `section_table_offset` | u64 | 8 | Absolute offset of the section table |
| `section_count` | u32 | 4 | Number of section table entries |
| `header_checksum` | u32 | 4 | CRC32C over all preceding header bytes |

### 3.2 Section table

Each entry is 40 bytes: `name` (16 bytes, UTF-8, NUL-padded, not NUL-terminated), `offset` (u64, absolute), `size` (u64), `checksum` (u32, CRC32C over the payload), `flags` (u32: bit 0 `OPTIONAL`, bit 1 `PAYLOAD_INLINE`, bits 2–31 reserved). The table is ordered by the canonical section-name order (§7).

### 3.3 Tensor directory

Tensor element (storage) types are exactly `f32`, `f16`, `bf16`, `i8`, `u8`, `i32`, `f64`. A tensor's NOVA type is `tensor<T,D>` with `T` an element type and `D` a statically known rank.

| Field | Type | Size | Description |
|---|---|---|---|
| `name` | bytes | 32 | Tensor name, UTF-8, NUL-padded |
| `dtype` | u16 | 2 | Element type id (§3.3 list) |
| `rank` | u32 | 4 | `D`, the static rank; must be > 0 |
| `shape` | u64[rank] | 8·D | Dimension sizes, row-major |
| `layout` | u32 | 4 | 0 = row-major contiguous, 1 = blocked, 2 = panel |
| `strides` | u64[rank] | 8·D | Stride in elements, consistent with `layout` |
| `quant_params` | struct | 16 | Scale, zero-point, group size, flags (§3.5) |
| `offset` | u64 | 8 | Absolute offset of the payload, or 0 in external mode |
| `size` | u64 | 8 | Payload size in bytes |
| `checksum` | u32 | 4 | CRC32C over the payload bytes |

### 3.4 Architecture descriptor block

A single section present in every `.nvm`, so that a reader never infers structure. It carries: block count, head count, head dimension, KV head count, feed-forward width, normalisation type, position type, vocabulary size, embedding-tying flags, and the quantisation scheme id. The first supported architecture is a decoder-only Transformer; a tiny character-level MLP is the first training target and is marked by a distinct architecture id. An unknown architecture id is a reportable rejection, not a best-effort parse.

### 3.5 Quantisation metadata block

Records the scheme (`int8_sym`, `int4_sym_g128`, `int4_affine_g64`), the group size, whether scales are symmetric, where scales and zero-points live, and the element width used for the stored payload. Each scheme has its own scaling rules and its own dequantisation path; the scheme recorded here is authoritative, and a loader must not mix scales across schemes.

### 3.6 Embedded weights versus external references

* **Embedded mode** (`flags` bit 0 set): tensor payloads live inside the container at the offsets given by the tensor directory.
* **External mode** (bit 0 clear): the directory still describes every tensor — name, dtype, rank, shape, layout, quantisation parameters — so the model stays analysable standalone, but the payload is replaced by an artefact reference record (id, hash, explicit version, size). The referenced artefact is verified by hash before use.

Both modes carry the same architecture descriptor and quantisation metadata, so a reader can validate a model's structure without loading any weight bytes.

## 4. The `.nvt` tokenizer container

The tokenizer is a byte-level BPE implemented inside NOVA's own code, with no external tokenizer runtime in any core path.

| Section | Content |
|---|---|
| Vocabulary | Byte strings and their ids; ids are dense over `0..V-1`; the byte alphabet is total, so any byte sequence is tokenizable and reconstructible |
| Merge list | The ordered BPE merge rules, stored explicitly; the merge list defines segmentation, the vocabulary defines the id space, and the checksum binds them |
| Special tokens | Named entries with their ids and treatment flags (added, never split, control) |
| Normaliser rules | Normalisation profile id, case-folding flag, pre-tokenisation rule set id, byte-to-unicode mapping version |
| Integrity | CRC32C over the vocabulary and merge sections |

The vocabulary, the merge list and the normaliser rules are mandatory. A tokenizer that cannot be evaluated byte-exactly is rejected. Special tokens are matched before normalisation and are never split.

## 5. The `.nvd` dataset container

**Manifest** (mandatory): the shard list; per-shard record count, token count and CRC32C; the tokenizer reference, given as **id + hash + explicit version + size** and never as a path; the source corpus digest; and a **provenance and licence field**, mandatory and non-empty for a dataset intended for training.

**Shard layout.** A shard section contains a pre-tokenised token id stream and an optional length index. The stream uses a fixed stride of 4 bytes per token id, so a reader advances by record without parsing. The optional length index gives per-document lengths, letting a consumer seek to a document boundary without scanning.

**Streaming requirement.** Datasets are **always streamed**. A shard is read incrementally; the dataset is never fully materialised into RAM. The streaming discipline is a property of the layout, not a convention a caller may or may not follow: the resident footprint of a traversal is bounded by the prefetch depth chosen by the Dataset Engine, and no format operation requires the whole dataset to be resident. Shard ordering, batching, shuffling and prefetch depth are **engine policy**, deliberately not part of the container format and not part of the NOVA IR.

**Checksums.** Each shard has its own CRC32C, verified by the reader on the read path as a mandatory step, not an optional one. A failing shard is reported as a shard-level fault rather than aborting the whole dataset.

## 6. The `.nvc` training checkpoint container

| Component | Content |
|---|---|
| Weights | The full parameter set, laid out as tensor directory entries (§3.3) |
| Optimiser state | Per-parameter optimiser state in the producing optimiser's layout, with the optimiser kind recorded |
| Step counter | The global training step, so that resume is exact |
| RNG states | The state of each RNG stream plus its stream counter, so that data-order randomness is reproducible |
| Data cursor | Dataset reference (id + hash + version), shard index, sample index within the shard |
| Toolchain and format versions | Producing toolchain version, checkpoint format version, and the IR and schema versions the run depended on |

**Atomicity rules.** A checkpoint is written to a temporary name in the destination directory, fully written, flushed and closed, and only then atomically renamed into place. The container's final section records a *completion* flag; a checkpoint whose completion flag is absent is treated as incomplete and is rejected rather than resumed from. Resume requires that the checkpoint's toolchain and format versions match the resuming run, or that an explicit, recorded migration path is taken.

Writing a checkpoint requires the `fs` effect; the capability that grants it is checked against the capability manifest through `nova.capabilities/1`.

## 7. Versioning policy

Each format carries its own **independent** integer major/minor version. A format version changes only when the format itself changes — never because the toolchain changed, and never because the "NOVA ABI v0" changed. The JSON schemas carry their own `nova.*/1` ids, and the NOVA ABI carries "NOVA ABI v0"; all three version lines are separate from the four container version lines.

| Condition | Reader behaviour |
|---|---|
| Unknown **optional** section | Skip it; preserve it byte-for-byte if the file is rewritten |
| Unknown **mandatory** section | Reject explicitly |
| Unknown optional field within a known section | Skip it |
| `format_major` greater than supported | Reject explicitly with a distinct cause |
| `format_major` lower than supported | Read using the historical layout rules for that major |
| `format_minor` greater than supported, same major | Read the known sections; reject only if a mandatory section added in the newer minor is required for validity |

A major-version mismatch is never a best-effort parse.

## 8. Safety

### 8.1 Validation before mapping

A reader must complete these checks **before** any payload byte is mapped or resident.

| # | Check |
|---|---|
| 1 | Magic bytes match exactly, including the version byte. |
| 2 | `format_major` is supported. |
| 3 | The endianness marker is exactly `01 02 03 04`. |
| 4 | Every section offset and length lies within the file, computed with **overflow-safe size arithmetic** — no unchecked multiplication or addition may wrap. |
| 5 | Every payload-section offset satisfies the 8-byte alignment rule. |
| 6 | The section count and tensor count do not exceed the reader's configured maxima. |
| 7 | No declared size exceeds the reader's configured maximum declared size. |
| 8 | The declared tensor count equals the number of tensor directory entries present. |
| 9 | Every section checksum verifies; a failing checksum is an error, not a skip. |
| 10 | Each tensor's declared size is consistent with its shape volume times the element width, or with the stored width recorded in `quant_params`, with overflow-safe arithmetic. |

### 8.2 Budget, pressure and safe failure

The system does **not** promise out-of-memory prevention, and no container format can deliver it. The system does promise a structured discipline:

* **Budget.** A session has a budget derived from its hardware profile (`HP-LEGACY`, `HP-SKY`, `HP-MODERN`, `HP-ARM`, `HP-TINY`) and its configuration.
* **Pressure management.** Under memory pressure the runtime reduces resident working sets according to its own policy — for example by releasing the resident dataset shard and re-reading it later, or by evicting cold KV pages — and reports the pressure as an observable condition.
* **Safe structured failure.** When the budget cannot accommodate the work, the operation fails with a structured error in the `NOVA4xxx` range (ownership/memory/budgets), naming the requested amount, the available amount and the responsible object. It does not abort, does not silently truncate, and does not return a partial result as if it were complete.

A container whose declared size exceeds the session budget is **refused to map**, with a budget-range diagnostic. The refusal is reported, not hidden.

### 8.3 Behaviour on corrupt or malicious input

| Input condition | Behaviour |
|---|---|
| Truncated file | Reject; report the first section that exceeds the file length |
| Bad magic | Reject; do not interpret the payload as any other format |
| Unsupported major version | Reject with a distinct, reported cause |
| Offset beyond EOF, or a size overflow in a computed length | Reject the referencing section; the arithmetic must not wrap |
| Inconsistent tensor count | Reject; the count is a validated cross-reference |
| Mismatched checksum | Reject the affected section; never continue with the bytes |
| Absurd declared size | Reject before allocation; if within the format maximum but over the session budget, refuse with a budget diagnostic |

All container-level violations are reported in the `NOVA8xxx` range (engines/formats) and budget refusals in the `NOVA4xxx` range. Sub-code allocation within those ranges is tracked in the project error-code registry and is provisional at this stage.

## 9. Reference-reader obligations

A reference reader answers questions about a container **without loading payload data**. It must:

1. Open the file, read the header, and validate §8.1 items 1–3 and 6.
2. Enumerate the section table and report name, offset, declared size and checksum per section, without reading any payload.
3. Enumerate the tensor directory and report name, dtype, rank, shape, layout and quantisation parameters, without reading any weight bytes.
4. Report the architecture descriptor, the quantisation metadata and the artefact reference records, without resolving a single external reference.
5. Distinguish an external reference from an embedded payload and report each declared size.
6. Verify section checksums only for the sections it actually reads.
7. Report the declared footprint and the requested footprint, so a caller can compare them against its budget **before** any mapping occurs.

The `nova` tool must be able to produce this inventory for `.nvm`, `.nvt`, `.nvd` and `.nvc` without evaluating the model, tokenising text or materialising a dataset.

## 10. Open questions

1. Whether the `.nvd` token stream uses the fixed 4-byte stride in all cases or gains a length-prefixed variant; the fixed stride is the baseline here.
2. Whether a `.nvc` may reference an external optimiser-state blob as external weights are referenced, and how such a reference would be atomicity-checked.
3. The exact architecture id numbering, and whether an id is assigned centrally or by the producing toolchain.
4. Whether the byte-to-unicode mapping used by the byte-level BPE vocabulary is fixed normatively here or recorded by version inside the `.nvt` container. The container field is specified; the normative choice is open.
5. Whether a `.nvm` may carry more than one architecture id for a multi-architecture checkpoint.
6. The maximum declared size and maximum tensor count each reader enforces. These are configuration, not format constants, and their defaults are not fixed at Phase 0.
7. Whether a shard-level length index is mandatory for datasets intended for exact document-level resumption.

## 11. Conformance requirements

A conforming implementation must exhibit the behaviour below. No claim is made here that any implementation currently does so; the table is the specification a future conformance suite will assert.

| # | Malformed input | Detection point | Expected behaviour | Error class |
|---|---|---|---|---|
| 1 | Truncated file (shorter than the header, or shorter than a referenced section) | Header / section table validation | Reject without reading payload; name the first out-of-range section | `NOVA8xxx` |
| 2 | Bad magic (wrong mnemonic, or correct mnemonic with wrong version byte) | Byte 0 | Reject; no fallback interpretation | `NOVA8xxx` |
| 3 | Unsupported major version | `format_major` | Reject with a distinct "unsupported major version" cause, distinguishable from a corrupt file | `NOVA8xxx` |
| 4 | Offset beyond EOF | Section table scan | Reject the referencing section; no read is attempted | `NOVA8xxx` |
| 5 | Size overflow (declared length or computed tensor length wraps) | Overflow-safe arithmetic during validation | Reject; the arithmetic must not wrap and must not yield a small "successful" value | `NOVA8xxx` |
| 6 | Inconsistent tensor count (header count differs from the directory entry count) | Cross-reference check | Reject | `NOVA8xxx` |
| 7 | Mismatched checksum on a section or payload | CRC32C verification of the read section | Reject the affected section; never skip it and never continue with the bytes | `NOVA8xxx` |
| 8 | Absurd declared size (over the reader's maximum, or over the session budget while within the format maximum) | Pre-mapping validation | Reject before allocation; report a budget diagnostic in the `NOVA4xxx` range when budget is the cause | `NOVA8xxx` / `NOVA4xxx` |
| 9 | Unknown optional section | Section table scan | Skip the section; preserve it byte-for-byte on rewrite | — (accepted) |
| 10 | Unknown mandatory section | Section table scan | Reject explicitly | `NOVA8xxx` |

Two further rejection cases are specified elsewhere and are equally mandatory: a tokenizer-reference mismatch in a `.nvd` manifest (§5) and an incomplete `.nvc` checkpoint (§6) are rejected, never tolerated.

Further obligations for a future conformance suite (not yet written):

* `tests/format/nvm/` — header and section round-trip; unknown-section skip; unsupported-major rejection; checksum-mismatch rejection; external-reference mode with no payload file present; reference-reader inventory with payload bytes unread.
* `tests/format/nvt/` — vocabulary and merge round-trip; byte-level losslessness over arbitrary byte sequences including invalid UTF-8; special-token handling; fixed reference vectors.
* `tests/format/nvd/` and `tests/format/nvc/` — manifest and shard round-trip; per-shard checksum rejection; tokenizer-reference mismatch rejection; rebuild byte-identity from an unchanged corpus; checkpoint round-trip, resume equivalence, atomic-rename behaviour, and rejection of an incomplete checkpoint.
* `tests/format/fuzz/` — malformed containers never panic a reader and never produce a partially mapped artefact.
