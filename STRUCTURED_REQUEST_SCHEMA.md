# STRUCTURED REQUEST SCHEMA — The Request Contract

**Document ID:** NOVA-REQ-001
**Version:** 0.1 (Phase 0)
**Status:** Ratified — project lead, 2026-11-14. *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)*
**Date:** 2026-11-13
**Depends on:** `NOVA_AGENT_INTERFACE_SPEC.md`, `NOVA_IR_SPEC.md`
**Related ADRs:** ADR-0013, ADR-0015, ADR-0021, ADR-0022, ADR-0024, ADR-0029
**Schema id:** `nova.request/1`

> **AR:** Structured Request هو عقد الطلب العام: وثيقة مُنمَّطة ومُصدَّرة بإصدار تصف **النيّة** (ماذا يُطلب). لا تحتوي IR، ولا تتجاوز إلى تفاصيل التنفيذ، وتُحال دائماً إلى التحقق قبل أي تنفيذ.

---

## 1. Purpose and scope

The Structured Request is the **public request contract** of NOVA AI. It is what an AI agent (or any client) submits to ask NOVA to do something.

```
Agent ──► Structured Request ──► Validation ──► NOVA IR ──► Optimise ──► Execute
          (intent, public)         (capability)  (reality, internal)
```

A request states *what is wanted*. It never states *how to implement it* at the instruction level, and it never contains IR structures, opcodes, or binary artefacts.

### 1.1 Design rules

| # | Rule | Consequence |
|---|---|---|
| R1 | **Versioned and self-describing** | Every request carries `schema`, `request_id` and the versions it depends on. |
| R2 | **Canonical** | Exactly one canonical encoding per request; the same logical request always produces the same bytes (principle R1, ADR-0024). |
| R3 | **Transport-neutral** | The same request is expressible as canonical JSON and as a binary TLV form. Neither is privileged. |
| R4 | **Typed, not free-form** | Every field is typed and validated; unknown *values* are errors, unknown *fields* in a newer minor version are ignored. |
| R5 | **Capability-aware** | A request declares what it needs; the validator compares that against the session grants. |
| R6 | **Budget-aware** | A request declares its resource envelope; the memory engine refuses early if it cannot fit. |
| R7 | **Inspectable** | A request can be rendered as a stable, diff-friendly human-readable listing. |
| R8 | **Provenance-preserving** | The compiled IR keeps, for each op, the request field that produced it. |

### 1.2 What a request may not contain

* IR opcodes, IR regions, or `.nir` payloads (ADR-0013).
* Raw pointers, addresses, or native code.
* Unbounded iteration counts, unbounded allocations, or unbounded recursion (ADR-0019).
* Effects that exceed the session's grants.
* An executable payload of any kind.

## 2. Envelope

```
{
  "schema": "nova.request/1",
  "request_id": "r-8f2c1a...",         // opaque, unique per client
  "client": { "name": "agent-host", "version": "0.3" },
  "intent": "build_and_run",           // see §3
  "requires": {
      "effects": [ "mem", "fs" ],      // capabilities the request needs
      "hardware": { "min_tier": "sse2" },
      "externs": [ "m://models/alpha-1b" ]
  },
  "resources": {
      "mem_bytes": 536870912,
      "threads": 4,
      "wall_ms": 600000
  },
  "seed": 12345,                       // optional but required if randomness is used
  "payload": { ... }                   // per-intent body
}
```

Field rules:

| Field | Required | Meaning |
|---|---|---|
| `schema` | yes | Exactly `nova.request/1` for this version. |
| `request_id` | yes | Opaque identifier; used in events, errors and provenance. |
| `client` | yes | Who sent it; recorded in provenance and audit. |
| `intent` | yes | One of the intents in §3. |
| `requires.effects` | yes | The effect set the request needs. The validator intersects it with the session grants. |
| `requires.hardware` | optional | Minimum SIMD tier and required CPU features. |
| `requires.externs` | when applicable | Identifiers of external artefacts the request depends on. |
| `resources` | yes | The resource envelope; exceeding it is a structured refusal, never an OOM. |
| `seed` | conditional | Required when the payload uses randomness. |
| `payload` | yes | Intent-specific body. |

## 3. Intents

| Intent | Purpose | Main payload |
|---|---|---|
| `describe_model` | Validate and normalise an architecture descriptor | `architecture` |
| `build_graph` | Submit a tensor graph for lowering | `graph` |
| `configure_inference` | Prepare an inference session | `architecture`, `inference` |
| `configure_training` | Prepare a training run | `architecture`, `training`, optional `data` |
| `run_benchmark` | Execute a measurement from the benchmark catalogue | `benchmark`, `overrides` |
| `inspect` | Read back an existing IR module, capability set, or result | `target` |

Every intent produces one of:

* a **plan** (a validated IR module plus its resource and capability summary), or
* a **result** (execution output plus metrics), or
* an **error** (structured, `nova.error/1`).

## 4. Payload schemas

### 4.1 Architecture descriptor

```
"architecture": {
  "family": "decoder_transformer",
  "params": {
    "vocab_size": 32000,
    "d_model": 512,
    "n_layers": 6,
    "n_heads": 8,
    "n_kv_heads": 8,
    "d_ff": 1376,
    "max_context": 2048,
    "tie_embeddings": true
  },
  "norm": "rms",
  "activation": "swiglu",
  "position": "rope",
  "quantization": { "scheme": "int4_sym_g128", "group": 128 },
  "weights": { "id": "m://models/alpha-1b", "version": "1.0.0", "hash_alg": "sha256", "hash": "..." }
}
```

Rules:

* `family` is an architecture identifier stored in the `.nvm` container; adding a family requires an ADR and a new `arch_id`, never a silent reuse.
* `weights` may be omitted for training-from-scratch, in which case the architecture is instantiated with randomly initialised weights under a declared seed.
* `quantization` describes how weights are stored; it does not change the mathematical architecture.
* Unknown fields are rejected in the *same* minor version and ignored in a newer minor version (R4).

### 4.2 Tensor graph

```
"graph": {
  "inputs": [
    { "id": "x",  "type": { "kind": "tensor", "element": "f32", "rank": 2, "shape": [ "batch", "d_model" ] } }
  ],
  "nodes": [
    { "id": "n1", "op": "norm.rms",
      "inputs": [ "x" ],
      "attrs": { "axis": -1, "epsilon": 1e-6 },
      "out": { "id": "y", "type": { "kind": "tensor", "element": "f32", "rank": 2 } } }
  ],
  "outputs": [ "y" ]
}
```

Rules:

* Node ids are unique within the graph; edges reference node ids or input ids only.
* `op` must be a known operation from the catalogue the session is entitled to use (`AGENT_CAPABILITY_DISCOVERY_SPEC.md`).
* Shapes may be partially symbolic (`"batch"`); the validator resolves them against the declared runtime shapes, and rejects any graph whose shapes cannot be resolved statically (`NOVA5021`).
* The graph is straight-line dataflow. Iteration is expressed by the surrounding `control_region` / `train_loop` intent, never by edges inside the graph.

### 4.3 Inference configuration

```
"inference": {
  "prompt": { "kind": "text", "value": "..." },
  "sampling": {
    "strategy": "top_p",
    "temperature": 0.7,
    "top_k": 40, "top_p": 0.9, "min_p": 0.05,
    "repetition_penalty": 1.1,
    "max_tokens": 256
  },
  "context": { "max_context": 2048, "policy": "sliding_window" },
  "kv_cache": { "page_tokens": 32, "quantization": "int8_sym", "prefix_sharing": true },
  "batching": { "prefill_tokens": 4096 }
}
```

Rules:

* `strategy` is one of `greedy`, `temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`; they may be combined, in which case the order of application is fixed and specified.
* `seed` at the envelope level governs every RNG stream used, including sampling; the same seed and the same request must produce the same tokens.

### 4.4 Training configuration

```
"training": {
  "steps": 1000,
  "batch": { "strategy": "token_budget", "tokens": 4096, "accumulation": 4 },
  "optimizer": { "kind": "adamw", "lr": 3e-4, "betas": [0.9, 0.95], "weight_decay": 0.1, "warmup": 100, "schedule": "cosine" },
  "loss": { "kind": "cross_entropy" },
  "clip": { "kind": "global_norm", "max_norm": 1.0 },
  "checkpoint": { "every_steps": 500, "keep_last": 3, "path": "ckpt/" }
}
```

Rules:

* `steps` is the loop bound and is mandatory; it is the `bound` of the `train_loop` IR region (ADR-0019).
* `accumulation` implements gradient accumulation; `micro_batch` may be given when activation memory requires it.
* `checkpoint.path` requires the `fs` effect.

### 4.5 Data source (training)

```
"data": {
  "dataset": { "id": "ds://corpus/v1", "version": "1.0.0", "hash_alg": "sha256", "hash": "..." },
  "tokenizer": { "id": "tk://bpe/32k", "version": "1", "hash_alg": "sha256", "hash": "..." },
  "streaming": true,
  "shuffle": { "buffer": 10000, "seed": 12345 },
  "prefetch": 2
}
```

The dataset is always streamed; the request never carries dataset contents.

### 4.6 Benchmark intent

```
"benchmark": { "id": "tensor.matmul.gemm", "profile": "HP-SKY", "overrides": { "shape": [512, 512, 512] } },
```

The benchmark catalogue is defined by `BENCHMARK_PLAN.md`. Only benchmarks whose id is published in the catalogue may be requested; overrides are validated against the catalogue entry.

## 5. Validation pipeline

A request passes through these stages, in order. Each stage may reject with a structured error; the first rejection is returned with the full diagnostic set where possible.

| # | Stage | Checks | Error family |
|---|---|---|---|
| 1 | Envelope | schema id, required fields, id format | `NOVA1xxx` |
| 2 | Deserialisation | types, ranges, unknown enum values, canonicalisation | `NOVA0xxx`, `NOVA2xxx` |
| 3 | Schema | payload conformance against the intent's schema | `NOVA2xxx` |
| 4 | Capability | `requires.effects` vs session grants; op-level effect requirements | `NOVA3xxx` |
| 5 | Resource | `resources` vs session envelope; shape-driven memory estimate | `NOVA4xxx` |
| 6 | Type / shape | operand types, shape inference, broadcasting rules | `NOVA2xxx` |
| 7 | IR construction | region legality, loop bounds, provenance records | `NOVA5xxx` |
| 8 | Emission | canonical serialisation of the resulting IR module | `NOVA5xxx` |

Validation is deterministic: the same request against the same catalogue produces the same diagnostics in the same order.

## 6. Errors and diagnostics

A rejected request produces a `nova.error/1` payload:

```
{
  "schema": "nova.error/1",
  "request_id": "r-8f2c1a...",
  "ok": false,
  "errors": [
    {
      "code": "NOVA3002",
      "severity": "error",
      "stage": "capability",
      "message": "Request requires effect 'net' which the session does not hold.",
      "path": "requires.effects[1]",
      "hint": "Request a session grant for 'net' or remove the network access.",
      "context": { "required": "net", "granted": [ "mem", "fs" ] }
    }
  ]
}
```

Rules:

* `code` is stable across versions; the registry is `AGENT_ERROR_CODES.md`.
* `path` is a JSON-pointer-like locator into the request.
* `hint` is a machine-usable suggestion; it is advisory and never a substitute for the code.
* Multiple errors may be returned; they are ordered by pipeline stage, then by path.

## 7. Canonical form and forward compatibility

* One request has exactly one canonical JSON encoding: keys ordered by the schema's canonical order, no insignificant whitespace differences beyond the specified formatting, numbers in a fixed textual form, and strings with a fixed escaping policy.
* The binary form (`NRQ\x01`) encodes the same content as a typed TLV stream with a section table, and is byte-identical in meaning — the canonical JSON is the reference form for comparison.
* **Minor version additions** introduce new optional fields and new enum values. An older reader ignores unknown fields but rejects unknown enum values with a code that names the required version (`NOVA1012`).
* **Major version changes** introduce a new schema id; the old id is rejected explicitly rather than guessed.
* A request may carry a `min_reader_version` hint; the server answers with its actual supported versions if it cannot satisfy the hint.

## 8. Provenance

The IR produced from a request records, for every op:

```
provenance: { request_id, request_path, intent, ordinal }
```

`request_path` is the locator of the request field that produced the op. This makes the IR auditable against the request, which is the mechanism behind principle R1 and the security model's auditability requirement.

## 9. Examples

### 9.1 Minimal inference run

```json
{
  "schema": "nova.request/1",
  "request_id": "r-0001",
  "client": { "name": "example-host", "version": "0.1" },
  "intent": "configure_inference",
  "requires": { "effects": [ "mem" ], "externs": [ "m://models/tiny" ] },
  "resources": { "mem_bytes": 268435456, "threads": 2, "wall_ms": 60000 },
  "seed": 7,
  "payload": {
    "architecture": {
      "family": "decoder_transformer",
      "params": { "vocab_size": 4096, "d_model": 256, "n_layers": 4, "n_heads": 4,
                  "n_kv_heads": 4, "d_ff": 688, "max_context": 1024, "tie_embeddings": true },
      "norm": "rms", "activation": "swiglu", "position": "rope",
      "weights": { "id": "m://models/tiny", "version": "1.0.0", "hash_alg": "sha256", "hash": "..." }
    },
    "inference": {
      "prompt": { "kind": "text", "value": "hello" },
      "sampling": { "strategy": "greedy", "max_tokens": 32 }
    }
  }
}
```

### 9.2 A graph request

```json
{
  "schema": "nova.request/1",
  "request_id": "r-0002",
  "client": { "name": "example-host", "version": "0.1" },
  "intent": "build_graph",
  "requires": { "effects": [ "mem" ] },
  "resources": { "mem_bytes": 67108864, "threads": 1, "wall_ms": 10000 },
  "payload": {
    "graph": {
      "inputs": [ { "id": "x", "type": { "kind": "tensor", "element": "f32", "rank": 2, "shape": [ "n", 8 ] } } ],
      "nodes": [
        { "id": "a", "op": "act.relu", "inputs": [ "x" ],
          "out": { "id": "b", "type": { "kind": "tensor", "element": "f32", "rank": 2 } } }
      ],
      "outputs": [ "b" ]
    }
  }
}
```

## 10. Conformance

A conforming implementation:

1. Accepts every request conforming to `nova.request/1` and produces a validated IR module or a structured error.
2. Rejects every request violating §1.2, with a code from the registry.
3. Produces byte-identical canonical output for the same logical request.
4. Ignores unknown optional fields from a newer minor version and rejects unknown enum values with a version-naming code.
5. Preserves provenance for every IR op it produces.
6. Never allocates, executes or resolves an external artefact before the resource and capability stages have passed.
