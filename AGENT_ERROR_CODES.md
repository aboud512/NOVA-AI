# AGENT ERROR CODES — The Stable Diagnostic Registry

**Document ID:** NOVA-ERR-001
**Version:** 0.1 (Phase 0)
**Status:** Ratified — project lead, 2026-11-14. *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)*
**Date:** 2026-11-13
**Depends on:** `NOVA_AGENT_INTERFACE_SPEC.md`, `STRUCTURED_REQUEST_SCHEMA.md`
**Related ADRs:** ADR-0024, ADR-0025

> **AR:** كل خطأ في NOVA له كود ثابت. الكود هو العقد بين النظام والـ Agent: لا يتغير مع إعادة صياغة الرسائل، ولا يُحذف. الرسالة توضيح، والكود هو ما يعتمد عليه البرنامج.

---

## 1. Purpose and rules

1. **Codes are stable.** A code, once published, keeps its meaning for the lifetime of the major schema version. A meaning change requires a new code.
2. **Codes are machine-readable.** The code is the primary field; the message is human-facing and may be reworded at any time.
3. **Codes are specific.** A code identifies one condition. "Something went wrong" is not a code.
4. **Codes are stable across transports.** The same condition yields the same code in-process and over IPC.
5. **Severity** is one of `error` (the request failed), `warning` (the request succeeded with a degradation or caveat), `note` (informational).
6. **Stage** names the pipeline stage that produced the code, so a client can react at the right level.

### 1.1 Code space

```
NOVA <family> <serial>
      │       └── 3 digits, unique within the family
      └────────── family, 1 digit
```

| Family | Area | Typical producer |
|---|---|---|
| `NOVA0xxx` | Lexical / syntactic / deserialisation | Request decoder |
| `NOVA1xxx` | Names, identifiers, catalogue, versioning | Resolver / discovery |
| `NOVA2xxx` | Types, schemas, shapes | Type and schema validator |
| `NOVA3xxx` | Effects, capabilities, permissions | Capability validator |
| `NOVA4xxx` | Ownership, memory, budgets, pressure | Resource validator / memory engine |
| `NOVA5xxx` | IR structure, regions, lowering, canonical form | IR builder / validator |
| `NOVA6xxx` | Backend, kernel selection, code generation | Optimiser / codegen |
| `NOVA7xxx` | Runtime, scheduling, execution, cancellation | Runtime |
| `NOVA8xxx` | Engines and file formats | Tensor / inference / training / dataset / format layers |

### 1.2 Reserved ranges

Each family reserves `NOVA<x>990`–`NOVA<x>999` for internal diagnostics that must never be exposed to clients (they indicate a NOVA bug rather than a client error). Encountering one is a bug report, not a client error.

## 2. Registry

### 2.1 `NOVA0xxx` — lexical, syntactic, deserialisation

| Code | Name | Severity | Meaning | Remedy |
|---|---|---|---|---|
| `NOVA0101` | `malformed_document` | error | The request bytes could not be decoded. | Re-serialise from the canonical form. |
| `NOVA0102` | `unexpected_token` | error | A token appeared where the grammar does not allow it. | Check the JSON structure at the reported path. |
| `NOVA0103` | `unterminated_string` | error | A string literal was not closed. | Fix the escaping. |
| `NOVA0104` | `invalid_number` | error | A numeric literal is malformed or out of range for its type. | Use a representable value. |
| `NOVA0105` | `invalid_escape` | error | An unsupported escape sequence in a string. | Use a supported escape. |
| `NOVA0106` | `duplicate_key` | error | The same key appears twice in one object. | Remove the duplicate. |
| `NOVA0107` | `trailing_content` | error | Content follows the end of the request document. | Send exactly one document. |
| `NOVA0108` | `depth_limit_exceeded` | error | Nesting exceeded the decoder's depth limit. | Flatten the structure. |
| `NOVA0109` | `size_limit_exceeded` | error | The request exceeded the maximum accepted size. | Split the work into several requests. |

### 2.2 `NOVA1xxx` — names, catalogue, versioning

| Code | Name | Severity | Meaning | Remedy |
|---|---|---|---|---|
| `NOVA1001` | `unknown_operation` | error | The operation id is not in the capability catalogue. | Call discovery; use a published id. |
| `NOVA1002` | `unknown_field` | error | A field is not part of the schema for this version. | Remove it or upgrade the schema. |
| `NOVA1003` | `unknown_enum_value` | error | An enum value is not defined in this version. | Use a published value. |
| `NOVA1004` | `operation_not_available` | error | The operation exists in the catalogue but is unavailable on this machine or in this session. | Check `hardware.tiers` and the session grants. |
| `NOVA1005` | `operation_deprecated` | warning | The operation is deprecated and may be removed. | Migrate to the replacement listed in the catalogue. |
| `NOVA1006` | `missing_field` | error | A required field is absent. | Add the field. |
| `NOVA1007` | `invalid_identifier` | error | An identifier does not match the required syntax. | Use the documented form. |
| `NOVA1010` | `schema_version_unsupported` | error | The schema id is not supported by this instance. | Use a supported `nova.*/1` id. |
| `NOVA1011` | `reader_version_unsupported` | error | The requested minimum reader version cannot be satisfied. | Use the advertised versions. |
| `NOVA1012` | `minor_version_required` | error | The request uses a field added in a newer minor version. | Upgrade the client or remove the field. |
| `NOVA1013` | `catalogue_stale` | warning | The cached catalogue is older than the server's. | Re-fetch discovery. |

### 2.3 `NOVA2xxx` — types, schemas, shapes

| Code | Name | Severity | Meaning | Remedy |
|---|---|---|---|---|
| `NOVA2001` | `type_mismatch` | error | A value has a type the field does not accept. | Correct the value's type. |
| `NOVA2002` | `value_out_of_range` | error | A numeric value is outside the permitted range. | Clamp or choose another value. |
| `NOVA2003` | `enum_violation` | error | A value is outside the permitted set for a non-enum field. | Choose a valid value. |
| `NOVA2004` | `shape_rank_mismatch` | error | A tensor rank does not match the expected rank. | Reshape the tensor. |
| `NOVA2005` | `shape_dimension_mismatch` | error | A tensor dimension does not match the expected dimension. | Check the producer of the operand. |
| `NOVA2006` | `element_type_mismatch` | error | Tensor element types are incompatible for the operation. | Insert an explicit cast. |
| `NOVA2007` | `broadcast_incompatible` | error | Shapes cannot be broadcast together. | Align the dimensions explicitly. |
| `NOVA2008` | `symbol_unresolved` | error | A symbolic dimension could not be resolved. | Provide a concrete shape or a binding. |
| `NOVA2009` | `symbol_unknown` | error | A symbolic dimension name is not in the published symbol set. | Use a published symbol. |
| `NOVA2101` | `implicit_conversion_forbidden` | error | An implicit narrowing or integer↔float conversion was attempted. | Insert an explicit `cast.*` op. |
| `NOVA2104` | `operand_type_mismatch` | error | An operand's type does not match the operation's signature. | Correct the operand type. |
| `NOVA2107` | `shape_incompatible` | error | Operand shapes are incompatible for the operation. | Reshape or broadcast explicitly. |
| `NOVA2029` | `type_not_declared` | error | A type is used but absent from the module's type table. | Rebuild the module's type table. |

### 2.4 `NOVA3xxx` — effects, capabilities, permissions

| Code | Name | Severity | Meaning | Remedy |
|---|---|---|---|---|
| `NOVA3001` | `manifest_exceeds_grants` | error | The module's capability manifest exceeds the session's grants. | Request a narrower grant or a broader one explicitly. |
| `NOVA3002` | `capability_not_granted` | error | A required effect is not granted to the session. | Obtain the grant; the code names the effect. |
| `NOVA3003` | `effect_not_declared` | error | An operation requires an effect the module does not declare. | Declare the effect in the module manifest. |
| `NOVA3004` | `unsafe_not_permitted` | error | The `unsafe` effect was required but is not available to the session. | Do not request `unsafe` operations from an untrusted session. |
| `NOVA3005` | `network_not_permitted` | error | A network access was required but `net` is not granted. | Grant `net` explicitly or avoid the operation. |
| `NOVA3006` | `filesystem_scope_violation` | error | A path falls outside the session's allowed roots. | Use a permitted path. |
| `NOVA3007` | `grant_revoked` | error | The capability grant was revoked while the request was in flight. | Re-request with current grants. |

### 2.5 `NOVA4xxx` — ownership, memory, budgets, pressure

| Code | Name | Severity | Meaning | Remedy |
|---|---|---|---|---|
| `NOVA4001` | `memory_budget_exceeded` | error | The request's declared memory exceeds the session envelope. | Reduce the request or request a larger envelope. |
| `NOVA4002` | `reservation_failed` | error | A pre-flight reservation could not be satisfied. | Reduce sizes or free resources. |
| `NOVA4003` | `allocation_failed` | error | An allocation failed at runtime despite reservation. | Report as an internal fault; the runtime degrades. |
| `NOVA4014` | `memory_pressure` | warning | The host is under memory pressure; a degradation was applied. | Inspect `notes` for what was changed. |
| `NOVA4015` | `degradation_applied` | warning | A documented degradation (smaller batch, shorter context, prefetch reduction) was applied. | Accept, or request a smaller workload explicitly. |
| `NOVA4021` | `budget_charge_exceeded` | error | An operation's budget charge exceeds the region's declared budget. | Raise the declared budget or split the work. |
| `NOVA4022` | `thread_limit_exceeded` | error | The request requires more threads than the session allows. | Reduce parallelism or widen the envelope. |
| `NOVA4023` | `wall_clock_exceeded` | error | The request exceeded its wall-clock budget. | Reduce the workload or request a longer budget. |
| `NOVA4024` | `resource_leak_detected` | error | Resources were not released on an error path. | Internal fault; report it. |

### 2.6 `NOVA5xxx` — IR structure, regions, lowering, canonical form

| Code | Name | Severity | Meaning | Remedy |
|---|---|---|---|---|
| `NOVA5001` | `invalid_region_kind` | error | A region kind is not one of the defined kinds. | Use a published region kind. |
| `NOVA5002` | `region_not_permitted` | error | A region kind is not permitted in this context. | Move the region or change the intent. |
| `NOVA5010` | `op_unknown` | error | An operation name is not in the catalogue. | Use a published op. |
| `NOVA5011` | `op_not_permitted` | error | The operation is not permitted for this session's tier or grants. | Use a permitted operation. |
| `NOVA5012` | `unbounded_loop` | error | A control region has no static bound. | Declare the bound. |
| `NOVA5013` | `nesting_too_deep` | error | Region nesting exceeds the published cap. | Flatten the graph. |
| `NOVA5014` | `bound_exceeds_limit` | error | The declared bound exceeds the published maximum. | Reduce the bound. |
| `NOVA5015` | `effect_requirement_unmet` | error | An op's effect requirement is not satisfied by the enclosing region. | Declare the effect. |
| `NOVA5016` | `dataflow_cycle` | error | The graph contains a cycle that the dataflow model forbids. | Remove the cycle. |
| `NOVA5017` | `missing_seed` | error | A randomness operation has no bound seed resource. | Provide a seed. |
| `NOVA5018` | `provenance_missing` | error | An op has no request-path provenance record. | Rebuild the module through the IR builder. |
| `NOVA5021` | `shape_not_statically_resolvable` | error | Shapes cannot be resolved at validation time. | Provide concrete shapes or bindings. |
| `NOVA5022` | `canonical_form_violation` | error | The module is not in canonical form. | Rewrite through the canonical writer. |
| `NOVA5023` | `schema_version_mismatch` | error | A recorded schema version conflicts with the module's content. | Rebuild from source. |
| `NOVA5024` | `unresolved_extern` | error | A referenced external artefact could not be resolved. | Provide the artefact or adjust the reference. |
| `NOVA5025` | `duplicate_identifier` | error | Two nodes or resources share an identifier. | Rename one. |

### 2.7 `NOVA6xxx` — backend, kernel selection, code generation

| Code | Name | Severity | Meaning | Remedy |
|---|---|---|---|---|
| `NOVA6001` | `no_kernel_available` | error | No kernel implements the operation for the given shapes and tier. | Use the Scalar tier or adjust the shapes. |
| `NOVA6002` | `pattern_not_allowlisted` | error | A fusion pattern is outside the allow-list for agent-submitted graphs. | Submit it as separate ops. |
| `NOVA6003` | `codegen_failed` | error | Native code generation failed. | Fall back to the semantic reference path. |
| `NOVA6004` | `tier_not_available` | error | The requested execution tier is not present on this machine. | Use an available tier. |
| `NOVA6005` | `abi_mismatch` | error | A generated artefact does not match the runtime ABI version. | Rebuild with the matching toolchain. |
| `NOVA6006` | `link_failed` | error | Linking failed. | Report the linker diagnostic. |
| `NOVA6007` | `autotune_unstable` | warning | Autotuning produced inconsistent measurements; the previous choice was kept. | Re-run on a quieter machine. |

### 2.8 `NOVA7xxx` — runtime, scheduling, execution, cancellation

| Code | Name | Severity | Meaning | Remedy |
|---|---|---|---|
| `NOVA7001` | `runtime_unavailable` | error | The runtime could not be initialised. | Check the installation. |
| `NOVA7002` | `session_closed` | error | The session was closed while the request was in flight. | Open a new session. |
| `NOVA7003` | `execution_failed` | error | Execution failed for a reason not covered by a more specific code. | Inspect the event stream. |
| `NOVA7004` | `deadline_exceeded` | error | The request exceeded its deadline. | Reduce the workload. |
| `NOVA7005` | `resource_not_found` | error | A referenced resource could not be found. | Check the identifier. |
| `NOVA7006` | `dependency_unavailable` | error | A required external artefact is unavailable. | Provide the artefact. |
| `NOVA7007` | `thread_pool_exhausted` | warning | The request was queued because the thread pool was busy. | Wait, or reduce concurrency. |
| `NOVA7008` | `event_buffer_overflow` | warning | The event buffer overflowed; older events were dropped. | Consume events faster. |
| `NOVA7009` | `cancelled` | error | The request was cancelled (by the client or by the runtime). | Re-submit if still wanted. |
| `NOVA7010` | `fatal_fault` | error | An internal fault occurred; the process aborted with a structured report. | Report the bug with the report contents. |
| `NOVA7011` | `numeric_trap` | error | A numeric fault (NaN or Inf where it is not permitted) was raised. | Inspect the input values and the tolerance policy. |
| `NOVA7012` | `reducibility_violation` | error | An operation violated a declared invariant (for example an unbalanced resource release). | Report the bug with the request id. |

### 2.9 `NOVA8xxx` — engines and file formats

| Code | Name | Severity | Meaning | Remedy |
|---|---|---|---|---|
| `NOVA8001` | `format_bad_magic` | error | The file does not carry the expected magic bytes. | Use the correct format. |
| `NOVA8002` | `format_unsupported_version` | error | The file's format version is not supported. | Convert the file. |
| `NOVA8003` | `format_truncated` | error | The file is shorter than its declared size. | Re-transfer the file. |
| `NOVA8004` | `format_checksum_mismatch` | error | A section checksum does not match. | Re-transfer; the file is corrupt. |
| `NOVA8005` | `format_bounds_violation` | error | A declared offset or length falls outside the file. | The file is malformed or hostile. |
| `NOVA8006` | `format_size_overflow` | error | Size arithmetic overflowed while validating the file. | The file is malformed or hostile. |
| `NOVA8007` | `format_unknown_architecture` | error | The architecture id is not supported. | Use a supported architecture. |
| `NOVA8008` | `format_unknown_quantisation` | error | The quantisation scheme is not supported. | Convert the weights. |
| `NOVA8009` | `format_missing_section` | error | A mandatory section is absent. | The file is malformed. |
| `NOVA8010` | `format_alignment_invalid` | error | A payload is not aligned as the format requires. | The file is malformed. |
| `NOVA8012` | `artefact_hash_mismatch` | error | An external artefact's content hash does not match the declared hash. | Obtain the correct artefact. |
| `NOVA8013` | `artefact_version_mismatch` | error | The artefact's version differs from the declared version. | Use the matching version. |
| `NOVA8014` | `artefact_too_large` | error | The artefact's declared size exceeds the session budget. | Use a smaller artefact or a larger envelope. |
| `NOVA8015` | `tokenizer_invalid` | error | The tokenizer file is inconsistent (for example a merge referencing a missing token). | Repair the tokenizer. |
| `NOVA8016` | `dataset_invalid` | error | The dataset manifest or a shard is inconsistent. | Repair the dataset. |
| `NOVA8017` | `checkpoint_invalid` | error | The checkpoint is inconsistent or its checksum fails. | Re-take the checkpoint. |
| `NOVA8021` | `kernel_not_found` | error | No kernel matches the operation and shape class. | Change the shape or the tier. |
| `NOVA8022` | `numerical_tolerance_exceeded` | warning | A result deviates from the reference beyond the published tolerance. | Investigate; treat the result as suspect. |
| `NOVA8023` | `quantisation_accuracy_degraded` | warning | The quantised path exceeded the accuracy budget for this model. | Use a higher-precision scheme. |
| `NOVA8024` | `differential_mismatch` | error | The execution path disagreed with the semantic reference beyond tolerance. | Report the bug; the artefact is not trustworthy. |
| `NOVA8025` | `reproducibility_violation` | error | The same inputs produced different results across runs. | Report the bug; determinism is broken. |

## 3. Stability policy

| Change | Allowed? | Requirement |
|---|---|---|
| Adding a new code | Yes | Must be documented here before use. |
| Changing a message | Yes | Messages are not a contract. |
| Changing a severity | Only in a major schema version | Clients may branch on severity. |
| Changing the meaning of a code | **No** | Allocate a new code instead. |
| Removing a code | Only in a major schema version | Keep it reserved afterwards. |
| Changing a code's stage | Only in a major schema version | Clients may branch on stage. |

## 4. Client guidance

A client should:

* branch on `code`, never on `message`;
* treat `NOVA1004` (operation not available) and `NOVA1001` (unknown operation) as a signal to re-run discovery;
* treat `NOVA4015` (degradation applied) as a *success with a caveat*, reading `notes` to learn what changed;
* treat `NOVA4021`, `NOVA4001` and `NOVA4022` as retryable after reducing the request;
* treat `NOVA8024` and `NOVA8025` as correctness failures that must be reported, not retried;
* log the whole `errors` array, including `context`, to make an issue reproducible.

## 5. Conformance

A conforming implementation:

1. Emits only codes listed in this registry, or a reserved internal code that is never surfaced to clients.
2. Assigns each code the documented severity and stage.
3. Includes a `path` locator and a `hint` for every client-visible error.
4. Returns the full error array rather than only the first error, where more than one condition was detected.
