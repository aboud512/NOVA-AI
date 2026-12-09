# AGENT CAPABILITY DISCOVERY SPEC

**Document ID:** NOVA-DISC-001
**Version:** 0.1 (Phase 0)
**Status:** Ratified — project lead, 2026-11-14. *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)*
**Date:** 2026-11-13
**Depends on:** `NOVA_AGENT_INTERFACE_SPEC.md`, `STRUCTURED_REQUEST_SCHEMA.md`
**Related ADRs:** ADR-0015, ADR-0022, ADR-0027, ADR-0024

> **AR:** الاكتشاف هو حجر الزاوية. بدونه، الـ Agent سيخمّن أسماء العمليات وحدود الجهاز. القاعدة: **لا يُطلب ما لم يُعلن** — كل عملية وكل نوع وكل قيد يجب أن يكون معرّفاً في وثيقة القدرات قبل استخدامه.

---

## 1. Purpose

Capability discovery answers, for a given NOVA instance and a given machine:

1. **What operations exist** — their names, signatures, semantics and cost characteristics.
2. **What types exist** — the type lattice, opcodes, shapes and conversions.
3. **What is constrained** — limits, budgets, defaults, deprecations.
4. **What this machine supports** — SIMD tier, features, memory, cores.
5. **What versions are in play** — schema, IR, catalogue and toolchain versions.

The output is a single document, `nova.capabilities/1`, served by the Agent Interface.

## 2. The capability-first rule

> **A client may only use an operation, type or constraint that appears in the capability document it received.** Anything else is rejected with `NOVA1004`.

This rule exists because an agent that guesses an operation name produces an error at best and a silent misinterpretation at worst. Discovery turns a guessing problem into a lookup.

Consequences:

* The catalogue is **authoritative**: an operation not in the catalogue does not exist.
* The catalogue is **versioned** alongside the schemas, so a client can detect when its cached catalogue is stale.
* The catalogue **includes device-specific availability**: an operation may exist in the catalogue but be unavailable on this machine (for example a fused kernel that requires AVX2 on a machine without it). The document distinguishes *existence* from *availability here*.

## 3. Document structure

```
{
  "schema": "nova.capabilities/1",
  "generated_at_ms": 0,
  "versions": {
    "capabilities": "1.0",
    "request_schema": "1.0",
    "ir_schema": "1.0",
    "type_system": "1.0",
    "effect_set": "1.0",
    "resource_descriptor": "1.0",
    "toolchain": "0.1.0",
    "catalogue": "2026-11-13"
  },
  "hardware": { ... },
  "operations": [ ... ],
  "types": { ... },
  "constraints": { ... },
  "formats": { ... },
  "quantization_schemes": [ ... ],
  "benchmarks": [ ... ]
}
```

### 3.1 `versions`

Every version the client may need in order to decide whether its own documents are still acceptable. `generated_at_ms` is a monotonic offset since process start, not wall-clock time, so the document stays reproducible.

### 3.2 `hardware`

```
"hardware": {
  "profile_id": "HP-SKY",
  "arch": "x86_64",
  "cpu": { "vendor": "GenuineIntel", "model": "Core i5-7200U", "cores_physical": 2, "threads_logical": 4 },
  "features": { "sse2": true, "sse41": true, "avx": true, "avx2": true, "fma": true, "f16c": true, "avx512f": false },
  "tiers": [ "scalar", "sse2", "avx2" ],
  "max_tier": "avx2",
  "ram_total_bytes": 17179869184,
  "ram_available_bytes": 8589934592,
  "cache": { "l1d_bytes": 32768, "l2_bytes": 262144, "l3_bytes": 3145728 },
  "os": { "kernel": "Linux", "arch": "x86_64" }
}
```

* `tiers` lists the execution tiers actually usable here. The Scalar tier is always present; SSE2 is guaranteed on x86-64; AVX2 appears only when detected; AVX-512 appears only on devices that support it (ADR-0027).
* `max_tier` is the fastest tier usable for a *whole workload* — it is a property of this machine, not a recommendation.
* `ram_available_bytes` is the currently available amount at discovery time; it is advisory, and the real check is the session's budget envelope.

### 3.3 `operations`

```
{
  "id": "inference.decode_step",
  "title": "Decode one token",
  "tier": "high",
  "since": "1.0",
  "deprecated": false,
  "summary": "Runs a single decoding step for a decoder-only model and appends to the KV cache.",
  "signature": {
    "inputs":  [ { "name": "model", "type": "model" }, { "name": "kv", "type": "buffer" } ],
    "outputs": [ { "name": "logits", "type": { "kind": "tensor", "element": "f32", "rank": 2 } } ]
  },
  "effects": [ "mem" ],
  "requires_hardware": { "min_tier": "scalar" },
  "resources": { "mem_bytes_hint": 1048576, "scratch_bytes_hint": 262144 },
  "errors": [ "NOVA3002", "NOVA4021", "NOVA8012" ],
  "notes": "Prefill and decode are separate operations with different cost profiles."
}
```

Required fields per operation:

| Field | Purpose |
|---|---|
| `id` | The authoritative name used in requests |
| `tier` | `high` (model-builder level) or `low` (graph level) — maps to ADR-0022's two tiers |
| `summary` | One sentence, in the vocabulary of the catalogue, not marketing language |
| `signature` | Input and output types, exactly as the request schema expresses them |
| `effects` | The effect set the operation requires — the basis of capability enforcement |
| `requires_hardware` | Minimum tier and required features |
| `resources` | Memory hints used for early budget estimation; hints, not guarantees |
| `errors` | The codes this operation can produce, so a client can react specifically |

Two operation tiers are exposed (ADR-0022):

* **High tier** — `describe_model`, `configure_inference`, `configure_training`, `run_benchmark`: declarative, convenience-shaped, the common path.
* **Low tier** — `build_graph` and the tensor operations: full control, gated behind a capability grant.

### 3.4 `types`

```
"types": {
  "scalars": [ "bool", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f32", "f64" ],
  "storage_elements": [ "f32", "f16", "bf16", "i8", "u8", "i32", "f64" ],
  "composites": [ { "name": "tensor", "params": [ "element", "rank" ] }, { "name": "buffer", "params": [ "element" ] } ],
  "resources": [ "model", "tokenizer", "dataset" ],
  "constructors": [ "Option", "Result" ],
  "conversions": [
    { "from": "i32", "to": "f32", "explicit": true, "op": "cast.to_f32" },
    { "from": "i8",  "to": "i32", "explicit": false }
  ],
  "broadcast_rules": "...",
  "shape_symbols": [ "batch", "seq", "d_model", "d_ff", "vocab" ]
}
```

* `conversions` makes the numeric rules machine-readable, so an agent does not have to guess whether a conversion is legal.
* `shape_symbols` is the closed set of symbolic dimension names the validator accepts.

### 3.5 `constraints`

```
"constraints": {
  "max_control_bound": 1048576,
  "max_region_nesting": 4,
  "max_graph_nodes": 100000,
  "max_request_bytes": 16777216,
  "max_events_buffered": 4096,
  "default_threads": 2,
  "max_threads": 4,
  "min_tier": "scalar",
  "data_source_max_prefetch": 8,
  "notes": "Loop bounds and nesting are hard limits enforced by the validator."
}
```

These are the values the validator actually enforces. Publishing them lets an agent shape a valid request on the first attempt instead of discovering the limit through an error.

### 3.6 `formats` and `quantization_schemes`

```
"formats": [
  { "kind": "model", "extension": ".nvm", "magic": "NVM\\x01", "version": "1.0", "readable": true, "writable": true },
  { "kind": "tokenizer", "extension": ".nvt", "magic": "NVT\\x01", "version": "1.0", "readable": true, "writable": true },
  { "kind": "dataset", "extension": ".nvd", "magic": "NVD\\x01", "version": "1.0", "readable": true, "writable": true },
  { "kind": "checkpoint", "extension": ".nvc", "magic": "NVC\\x01", "version": "1.0", "readable": true, "writable": true },
  { "kind": "ir", "extension": ".nir", "magic": "NIR\\x01", "version": "1.0", "readable": true, "writable": false }
]
```

`writable: false` for `.nir` is deliberate and reflects ADR-0013: agents may read an IR module, never author one.

```
"quantization_schemes": [
  { "id": "int8_sym", "bits": 8, "group": null, "zero_point": false },
  { "id": "int4_sym_g128", "bits": 4, "group": 128, "zero_point": false },
  { "id": "int4_affine_g64", "bits": 4, "group": 64, "zero_point": true }
]
```

### 3.7 `benchmarks`

The publishable benchmark catalogue with ids, required inputs and the profile they target — the mechanism by which the `run_benchmark` intent is bounded (`BENCHMARK_PLAN.md`).

## 4. Discovery protocol

### 4.1 Obtaining the document

| Transport | Method |
|---|---|
| In-process | `capabilities()` |
| IPC | `nova.discover` |
| CLI | `nova discover --json` |

The document is served from a cache built at process start (hardware detection) plus the static catalogue. It is cheap to fetch and stable for the lifetime of the process.

### 4.2 Refresh and drift

* Hardware features do not change during a process lifetime; the hardware section is computed once.
* The catalogue can change between versions; `versions.catalogue` changes with it.
* A client that caches the document **must** re-fetch when `versions.request_schema` no longer matches what it was built against, or when a request is rejected with `NOVA1004` (unknown operation).
* There is no push notification for catalogue changes in v1; re-fetch on demand.

### 4.3 Version negotiation

* A client may send `min_reader_version` in a request. If the server cannot satisfy it, the request is rejected with `NOVA1012` naming the supported versions.
* A client may ask for a filtered document (`operations(filter)`) to reduce payload size; filtering never changes the authoritative set, only the view.

## 5. The discovery-before-action pattern

The intended agent workflow:

```
1. nova_discover              → learn operations, types, constraints, hardware
2. compose Structured Request  → using only catalogue identifiers
3. nova_submit                → handle
4. nova_events / nova_status  → observe progress
5. nova_result                → artefacts + metrics, or structured errors
6. nova_inspect               → what was actually built (read-only IR)
```

Steps 1 and 6 bracket the execution: the client knows what it asked for and can verify what it got.

## 6. Anti-patterns this specification forbids

| Forbidden | Why |
|---|---|
| An operation existing but not being discoverable | The agent would have to guess. |
| Hard-coded operation names in a client | Defeats versioning and the capability-first rule. |
| Silent availability changes (an operation present but always failing on this machine) | Availability must be visible in the document. |
| Publishing limits that the validator does not enforce | The catalogue must be truthful. |
| A discovery document containing machine-specific secrets | Discovery describes capability, not credentials. |

## 7. Conformance

A conforming implementation:

1. Serves a `nova.capabilities/1` document containing all seven sections.
2. Publishes exactly the constraints the validator enforces.
3. Reports the hardware tier set accurately, including AVX-512 only when the device supports it.
4. Rejects any use of an operation absent from the catalogue (`NOVA1004`).
5. Marks `.nir` as non-writable for clients.
6. Keeps the document's version fields sufficient for a client to detect staleness.
