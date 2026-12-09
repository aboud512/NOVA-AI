# NOVA IR Container Format (`.nir`)

| Field | Value |
|---|---|
| **Document ID** | NOVA-IRFMT-001 |
| **Title** | Normative binary layout of the NOVA IR container |
| **Status** | Ratified — project lead, 2026-11-14. *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)* |
| **Document version** | 0.1 |
| **Date** | 2026-11-13 |
| **Related** | ADR-0001, ADR-0009, ADR-0013, ADR-0019, ADR-0021 · `MODEL_FORMAT_SPEC.md` (NOVA-FMT-001) |
| **Normative scope** | The on-disk layout of the NOVA IR container. IR semantics (op families, region kinds, type lattice) are normative elsewhere and only referenced here. |

## 1. Purpose and scope

The NOVA IR (NIR) is the single canonical internal representation of NOVA AI: a typed, non-Turing-complete dataflow graph. This document specifies how a NIR module is serialised into the `.nir` container, so that it can be produced, inspected, diffed, hashed, validated and executed without access to the tool that produced it.

In scope: the container header, the section table, the section types, the self-description requirements, the external artefact reference record, the canonical form rules, the compatibility rules and the reader obligations. Out of scope: operation semantics, the type lattice itself, the optimizer pass set, and the agent-facing JSON surfaces, which are governed by the schema ids `nova.request/1`, `nova.request.result/1`, `nova.error/1`, `nova.events/1`, `nova.session/1`, `nova.capabilities/1` and `nova.ir/1`.

The container version is an **independent** version line. It is not the toolchain version of `nova`, `novart` or `nova-vm`, not the request schema version, and not the version of the "NOVA ABI v0".

**Evidence discipline.** Phase 0 is documentation only. This document states layout and reader obligations; it states no benchmark result, no measured throughput and no proven capability. **Authoring status.** The container is compiler output: inspectable, verifiable and publishable in a read-only form, but not an authoring format for agents. NIR enters the system through validation and lowering of a Structured Request.

## 2. Design goals

1. **Self-describing.** A `.nir` container carries enough metadata, schema versions, type declarations and resource declarations to be *analysed and validated standalone*. Analysis MUST NOT require loading any external file. External artefacts — model weights, datasets, tokenizers — are referenced by a record carrying id, hash, explicit version and size, and are never trusted by path.
2. **Reproducible.** The same IR graph produced by the same producer version serialises to identical bytes, so byte-identity is an assertable property.
3. **Forward-compatible.** A reader skips unknown optional sections and unknown optional fields, preserves them if it rewrites the file, and rejects an unsupported major version explicitly with a distinct cause.
4. **Inspectable and integrity-checked.** The structure is flat and table-driven with a documented section inventory, so an agent or a human can enumerate the contents without interpreting a graph. Every section carries a CRC32C, and a trailing checksum section covers the whole container.
5. **Bounded by construction.** Every region carries a static bound, and a `control_region` additionally charges a budget.

## 3. Container overview

```
offset 0
+==================================================================+
| Header (32 bytes): magic "NIR\x01" | major/minor | endianness    |
| flags | section_count | section_table_offset | header_checksum   |
+==================================================================+
| Section table: section_count x 32 bytes                          |
|   name_id | type_id | flags | offset | size | checksum          |
+==================================================================+
| 1 META | 2 SCHEMA_VERSIONS | 3 TYPES | 4 CONSTS | 5 FUNCS           |
| 6 RESOURCES | 7 EXTERNS | 8 CAPABILITIES | 9 DEBUG | 10 CHECKSUM(last)|
+==================================================================+
EOF
```

All multi-byte scalars are little-endian. Sections are laid out contiguously in the canonical order (§5.1), each starting at an 8-byte-aligned offset; padding bytes are zero-filled. Section payloads may be zero-length.

## 4. Header

| Field | Type | Size | Description |
|---|---|---|---|
| `magic` | bytes | 4 | `NIR\x01`. The `\x01` byte is the container version discriminator, not part of the mnemonic; all five bytes must match. |
| `format_major` | u16 | 2 | Container major version. A reader that does not support this major MUST reject the file. |
| `format_minor` | u16 | 2 | Container minor version. A newer minor may be read if all mandatory sections remain understood. |
| `endianness_marker` | bytes | 4 | Literally `01 02 03 04`. Any other value MUST cause refusal; no byte-swap heuristic is permitted. |
| `flags` | u32 | 4 | Bit 0 `DEBUG_SECTIONS_PRESENT`; bits 1–31 reserved and MUST be zero. |
| `section_count` | u32 | 4 | Number of entries in the section table. |
| `section_table_offset` | u64 | 8 | Absolute file offset of the section table. |
| `header_checksum` | u32 | 4 | CRC32C over the 28 header bytes preceding it. |

The header is exactly 32 bytes. `section_table_offset` MAY be greater than 32 to permit future header extension; a reader MUST reject a file whose header length is inconsistent with `format_major`.

## 5. Section table

| Field | Type | Size | Description |
|---|---|---|---|
| `name_id` | u16 | 2 | Stable identifier of the section name (an index into the name registry, not a string). |
| `type_id` | u16 | 2 | Section type id (§5.1). |
| `flags` | u32 | 4 | Bit 0 `MANDATORY` — an unknown type with this bit set MUST be rejected; bit 1 `EMPTY` — the section is present with a zero-length payload; bits 2–31 reserved and MUST be zero. |
| `offset` | u64 | 8 | Absolute file offset of the section payload. |
| `size` | u64 | 8 | Payload size in bytes. |
| `checksum` | u32 | 4 | CRC32C over the payload bytes. |

### 5.1 Canonical section ordering rule

Sections MUST appear in the section table and in the payload area in ascending `type_id` order, with one exception: the `CHECKSUM` section (type id 10) MUST be last. Sections of an unknown `type_id` MUST follow all known sections, in ascending `type_id` order. Within a section, entries MUST be ordered by the canonical key defined for that section type (§9).

| `type_id` | Section | Mandatory | Content |
|---|---|---|---|
| 0 | RESERVED | — | Must not be used; a reader MUST reject a section carrying this type id. |
| 1 | META | yes | Module identity and provenance. |
| 2 | SCHEMA_VERSIONS | yes | The six schema and contract versions the module depends on. |
| 3 | TYPES | yes | The complete type table. |
| 4 | CONSTS | no | The constant pool. |
| 5 | FUNCS | yes | Function and region records, including the operation lists. |
| 6 | RESOURCES | yes | Resource declarations and artefact references. |
| 7 | EXTERNS | no | The external artefact reference table. |
| 8 | CAPABILITIES | yes | The capability manifest and the module effect set. |
| 9 | DEBUG | no | Non-semantic annotations for human and agent inspection. |
| 10 | CHECKSUM | yes | CRC32C over every preceding byte of the container. |

## 6. Section types

### 6.1 META

A key-value registry of `(key_id, value)` entries, the key drawn from a stable name registry and the value a length-prefixed UTF-8 byte string. Mandatory entries are the producer toolchain name and version, the module name, the originating request id, and the IR schema identifier `nova.ir/1`. The section MUST NOT contain an implicit creation timestamp; a producer that wishes to record one MUST do so as an explicit user-supplied metadata field, and that field is excluded from canonical byte comparison (§9).

### 6.2 SCHEMA_VERSIONS

A table of entries `(key_id u16, major u16, minor u16)`, sorted by `key_id` ascending. Six keys are mandatory and MUST be present: `ir_schema_version`, `request_schema_version`, `type_system_version`, `effect_set_version`, `resource_descriptor_version`, `codegen_abi_version`. The `codegen_abi_version` key records the ABI contract the module was produced against; the "NOVA ABI v0" line is referenced by this key and is not the container version.

### 6.3 TYPES

The complete type table, sorted by `type_id` ascending, with type ids dense from 0. Each entry carries `type_id u32`, a constructor tag, an argument count and the constructor arguments. The constructors are `tensor<T,D>`, `model`, `tokenizer`, `dataset`, `buffer`, `Result<T,E>` and `Option<T>`. For `tensor<T,D>` the arguments are the element type and the static rank `D`, and the entry MAY carry an optional shape descriptor. Element (storage) types are exactly `f32`, `f16`, `bf16`, `i8`, `u8`, `i32`, `f64`. Dynamically ranked tensors are not representable: a dynamic shape is expressed as `buffer` plus a shape descriptor.

### 6.4 CONSTS

The constant pool, sorted by `const_id` ascending. Each entry carries `const_id u32`, `type_id u32`, a storage element type, a flags word selecting inline or offset storage, a byte length, and either the inline bytes or an absolute offset into the payload area together with its checksum. A constant of type `tensor<T,D>` carries its shape descriptor alongside the element type, so its type is derivable without loading any external data. Embedding content inline is the exception rather than the default: it is permitted only when the embedded content stays within the container's embedded-size bound and the producer states the reason; exceeding the bound MUST be rejected at write time.

### 6.5 FUNCS

Function records, sorted by `func_id` ascending. A record carries `func_id u32`, a name reference into the name registry, a signature type id, an effect set, a region kind, parameter and result type lists, and the operation list of the region.

- **Region kinds** are `tensor_graph`, `control_region`, `train_loop`, `orchestration`, `data_source` and `safepoint`. A `control_region` MUST carry a mandatory static `bound` and a budget charge; a region with neither is invalid.
- **Operation families** are `const.*`, `shape.*`, `arith.*`, `cmp.*`, `select.*`, `reduce.*`, `norm.*`, `act.*`, `matmul.*`, `attn.*`, `rope.*`, `embed.*`, `gather.*`, `scatter.*`, `cast.*`, `quant.*`, `rand.*`, `mem.*`, `resource.*`, `model.*`, `ctl.*` and `io.*`. An operation record carries an op id, a family id, an opcode within the family, typed operand references, a result type id and a family-specific attribute block (for example the quantisation scheme id for a `quant.*` operation).
- **Effect sets** are drawn from `pure`, `mem`, `io`, `fs`, `net` and `unsafe`. A function's effect set is the union of the effects of the operations it contains.

### 6.6 RESOURCES

Resource declarations, sorted by `resource_id` ascending. Each entry carries `resource_id u32`, a resource kind (`model`, `tokenizer`, `dataset`, `buffer`), an ownership mode, a lifetime annotation, a declared size, and the execution contracts the validator checks before the module runs: declared memory budgets, thread allowances, the explicit seeds for every operation whose result depends on randomness, hardware requirements, and the capability requirements of the module. These declarations are contract, not execution-time hints. Optional quantisation metadata may be attached to a resource.

### 6.7 EXTERNS

The external artefact reference table, sorted by `extern_id` ascending. Each entry carries `extern_id u32`, a name reference, an artefact kind (model weights, dataset, tokenizer), and an artefact reference record (§8) naming the stable identifier, the hash algorithm and digest, the explicit version and the byte size. This section is optional only when the module references no external artefact; when it is present, every entry MUST be a complete reference record. Resolution happens at execution time, and the content hash MUST be verified before the artefact is used.

### 6.8 CAPABILITIES

The capability manifest: the module's declared effect set — the union of the effects of all its regions — the capability identifiers it holds, the capability identifiers it requires from the host, and the binding to the capability schema `nova.capabilities/1`. The manifest MUST be a superset of the effect set computed from the `FUNCS` section, and it MUST agree with the capability requirements declared in `RESOURCES`. A reader that finds a required capability absent from the host grant MUST reject the module rather than downgrade the requirement.

### 6.9 DEBUG

Optional, non-semantic annotations: source spans, human-readable operation names, line tables and free-form module notes. The DEBUG section MUST NOT affect the meaning of the module and MUST be excluded from canonical byte comparison (§9).

### 6.10 CHECKSUM

The final section. Its payload holds the CRC32C of every byte of the container preceding the start of the CHECKSUM section. A reader MUST verify it before trusting the container.

## 7. Self-describing content requirements

For a module to be analysable and validatable **standalone**, all of the following MUST be present. A module missing any of these is invalid, even if it would execute correctly; loading an external artefact is not a substitute for self-description, and analysis, type checking, effect checking and budget analysis MUST be possible with no external file present.

| # | Required content | Where it lives |
|---|---|---|
| 1 | Module metadata | `META` (§6.1) |
| 2 | The six schema versions: `ir_schema_version`, `request_schema_version`, `type_system_version`, `effect_set_version`, `resource_descriptor_version`, `codegen_abi_version` | `SCHEMA_VERSIONS` (§6.2) |
| 3 | The complete type table — every type referenced by any value, constant, operand, result or resource is defined | `TYPES` (§6.3) |
| 4 | Resource declarations — declared budgets, seeds, hardware requirements and capability requirements | `RESOURCES` (§6.6) |
| 5 | The external artefact reference table — every artefact the module consumes is referenced by id, hash algorithm, digest, explicit version and size | `EXTERNS` (§6.7) |
| 6 | The capability manifest — the effect set is complete and covers every function | `CAPABILITIES` (§6.8) |

## 8. External artefact reference record

A resource that is not embedded in the container is described by a reference record. The record is self-contained: it names the artefact, proves which artefact it is, states which version it is, and states how large it is.

| Field | Type | Size | Description |
|---|---|---|---|
| `kind` | u16 | 2 | `model`, `tokenizer` or `dataset`. |
| `id` | string | var | The stable logical identifier of the artefact. Never a path. |
| `uri_hint` | string | var | A relative location hint, advisory only. |
| `hash_alg` | u16 | 2 | The digest algorithm identifier. |
| `hash` | bytes | var | The digest, of the length implied by `hash_alg`. |
| `version` | string | var | The explicit version of the artefact. |
| `size_bytes` | u64 | 8 | The declared size in bytes. |
| `quantisation` | struct | 16 | Scheme id, group size, scale and zero-point placement, flags. The scheme is one of `int8_sym`, `int4_sym_g128`, `int4_affine_g64`. |
| `role` | u16 | 2 | How the module uses the artefact: weights, tokenizer, corpus, optimizer state. |

**Integrity rules.** The `uri_hint` is **never trusted** for integrity, resolution or existence — it is a convenience for a human or a cache, and a reader resolves the artefact by `id` and verifies it against `hash`. The `hash` is authoritative: an artefact whose digest does not match the record MUST be rejected, not warned about. The `version` MUST be explicit, and a record with an empty version is invalid. The `size_bytes` MUST be compared against the artefact's actual size before it is admitted to the session budget. The `role` states intent and is checked against the kind the consuming resource expects.

## 9. Canonical form rules

The canonical form is the byte sequence produced for a given IR graph by a given producer version. Two producers of the same graph MUST produce identical bytes.

1. **Deterministic table ordering.** Every table has a canonical key — `type_id`, `const_id`, `func_id`, `resource_id`, `extern_id`, `key_id`, `op_id`, `name_id` — and entries are ordered by that key ascending, with no producer discretion.
2. **Stable op ids.** Operation ids are assigned by a deterministic traversal of the region graph, not by allocation order and not by hash-map iteration.
3. **No implicit timestamps and no absolute paths.** No field records when a module was built unless the producer explicitly supplied that value as user metadata, and timestamps are excluded from canonical comparison. No field records an absolute filesystem path; only the relative `uri_hint` of §8 may appear, and it is never trusted.
4. **No hash-map iteration order.** Nothing in the encoding depends on the iteration order of a hash map, a hash set or any other unordered container. Name and key registries are sorted.
5. **Fixed-width encoding.** All integers are fixed-width and little-endian; padding is zero-filled; strings are length-prefixed UTF-8 with no trailing NUL.
6. **DEBUG is excluded.** The `DEBUG` section is not part of the canonical form and is excluded from canonical byte comparison. Sections otherwise appear in the canonical order of §5.1, with the `CHECKSUM` section last.

## 10. Compatibility

| Condition | Reader behaviour |
|---|---|
| `format_major` differs from the reader's supported major | If greater, reject explicitly with a distinct reported cause — never a best-effort parse. If lower, read using the historical layout rules for that major version. |
| `format_minor` greater than the reader's supported minor, same major | Read the sections it understands; reject only if a section added in the newer minor is mandatory for validity. |
| Unknown section type, `MANDATORY` flag set | Reject explicitly. |
| Unknown section type, `MANDATORY` flag clear, or an unknown optional field inside a known section | Skip it; preserve it byte-for-byte if the file is rewritten. |
| A recorded version differs from the reader's own | Both are valid; the recorded version governs and the reader MUST NOT substitute its own version. If the recorded version is one the reader cannot support, reject with a diagnostic in the range of that version line (`NOVA2xxx` schemas, `NOVA3xxx` effect set, `NOVA4xxx` resource descriptors, `NOVA6xxx` ABI). |
| Section checksum mismatch | Reject the affected section. A checksum failure is an error, never a skip. |

The skip rule and the reject rule are separate obligations and MUST be implemented and tested separately. Skipping applies to unknown content within a supported major version; an unsupported major version is an error.

## 11. Validation checklist

A reader performs these structural checks before trusting any part of the file.

1. The magic is exactly `NIR\x01`, including the version byte.
2. `format_major` is supported; `format_minor` is tolerated under §10.
3. The endianness marker is exactly `01 02 03 04`.
4. The header checksum verifies.
5. `section_count` is within the reader's configured maximum, and `section_table_offset` plus `section_count * 32` does not exceed the file length, computed with **overflow-safe arithmetic**; likewise every section `offset` and `size` lies within the file and no offset plus size may wrap.
6. Every section payload offset is 8-byte aligned, and section offsets neither overlap nor violate the ordering of §5.1.
7. Every section checksum verifies, and the `CHECKSUM` section is present, is last, and its digest covers the preceding bytes.
8. The `SCHEMA_VERSIONS` section carries all six mandatory keys, and every type id, op id, const id, func id and resource id referenced anywhere is defined.
9. Every `control_region` carries a static `bound` and a budget charge.
10. The `CAPABILITIES` effect set covers the union of the `FUNCS` effect sets.
11. Every resource that references an external artefact has a record with a non-empty id, an explicit version, a hash algorithm and a hash.

## 12. Open questions

1. The name registry encoding, and whether the `type_id` space is global across a module or per function.
2. Whether `train_loop`, `orchestration` and `safepoint` regions need mandatory fields beyond the `bound` and budget charge that `control_region` requires, and whether a `safepoint` carries a resume descriptor in the container or only in the runtime's own state.
3. The attribute block encoding for each operation family, and whether attributes are self-describing or schema-versioned.
4. The maximum `section_count`, the maximum op count and the embedded-content size bound that a reader or writer enforces. These are configuration, not format constants, and their defaults are not fixed at Phase 0.
5. Whether a future minor version may add a mandatory section without a major bump, and under what conditions the §10 rule would then reject an otherwise valid file.

## 13. Conformance requirements

A conforming reader MUST exhibit the behaviour below. No claim is made here that any implementation currently does so; the table is the specification a future conformance suite will assert.

| # | Malformed or unsupported input | Expected behaviour | Error class |
|---|---|---|---|
| 1 | Truncated file (shorter than the header or than a referenced section) | Reject; name the first out-of-range section | `NOVA8xxx` |
| 2 | Bad magic (wrong mnemonic, or correct mnemonic with wrong version byte) | Reject; no fallback interpretation | `NOVA8xxx` |
| 3 | Unsupported major version | Reject with a distinct "unsupported major version" cause | `NOVA8xxx` |
| 4 | Section offset beyond EOF, or overlapping or misordered sections | Reject the referencing section; no read is attempted | `NOVA8xxx` |
| 5 | Size overflow in a computed offset or length | Reject; the arithmetic must not wrap | `NOVA8xxx` |
| 6 | Mismatched section checksum, or a failing container checksum | Reject the affected section, then the container; never skip it | `NOVA8xxx` |
| 7 | Missing one of the six mandatory schema versions | Reject; the module is not self-describing | `NOVA2xxx` |
| 8 | Undefined type id referenced by any value, constant, operand or result | Reject; the type table is incomplete | `NOVA2xxx` |
| 9 | `control_region` without a static `bound` or without a budget charge | Reject | `NOVA5xxx` |
| 10 | Capability manifest not covering the module effect set | Reject | `NOVA3xxx` |
| 11 | Reference record with an empty id or an empty version, or an external artefact whose digest does not match the record | Reject; never continue with the bytes | `NOVA8xxx` |
| 12 | Unknown optional section | Skip it; preserve it byte-for-byte on rewrite | — (accepted) |
| 13 | Unknown mandatory section | Reject explicitly | `NOVA8xxx` |

Further obligations for a future conformance suite (not yet written): `tests/ir/container/` (header and section round-trip; byte-identity across two serialisations of the same graph; canonical ordering checks on every table); `tests/ir/selfdescribe/` (a container analysed and validated with no external file present; a container missing any required item from §7 is rejected); `tests/ir/compat/` (unknown-optional-section skip; unknown-mandatory-section rejection; unsupported-major rejection; checksum failure rejection as a distinct path from skip); `tests/ir/fuzz/` (malformed containers never panic a reader and never produce a partially trusted module).
