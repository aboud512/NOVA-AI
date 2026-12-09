# NOVA AGENT INTERFACE SPEC — The Public Interface

**Document ID:** NOVA-AGT-001
**Version:** 0.1 (Phase 0)
**Status:** Ratified — project lead, 2026-11-14. *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)*
**Date:** 2026-11-13
**Depends on:** `STRUCTURED_REQUEST_SCHEMA.md`, `AGENT_CAPABILITY_DISCOVERY_SPEC.md`, `AGENT_SESSION_MODEL.md`
**Related ADRs:** ADR-0015, ADR-0022, ADR-0026, ADR-0012

> **AR:** هذه هي **الواجهة العامة** لـ NOVA. تختلف عن Structured Request (عقد الطلب) وعن NOVA IR (التمثيل الداخلي). كل ما يلمسه الـ Agent هو هنا فقط.

---

## 1. Role of the Agent Interface

The NOVA Agent Interface is the **public surface** of the system. It is the only thing an AI agent needs to know in order to use NOVA.

```
┌──────────────────────────────────────────────────────────────────┐
│ A. AI Model (LLM)            — outside NOVA                     │
│    decides WHAT to ask for                                     │
└───────────────────────────┬──────────────────────────────────────┘
                            │ tool-call intent
┌───────────────────────────▼──────────────────────────────────────┐
│ B. Agent Host              — outside NOVA                       │
│    manages tool calls, permissions, sessions, retries           │
└───────────────────────────┬──────────────────────────────────────┘
                            │ Structured Request (nova.request/1)
┌───────────────────────────▼──────────────────────────────────────┐
│ C. NOVA Agent Interface     — the public surface (this document) │
│    discover · submit · status · cancel · events · capabilities  │
└───────────────────────────┬──────────────────────────────────────┘
                            ▼
                    validation → NOVA IR → optimise → execute
```

### 1.1 The three contracts, restated

| Contract | Who defines it | Who consumes it | Mutable by the agent? |
|---|---|---|---|
| **NOVA Agent Interface** (this document) | NOVA | Agents and hosts | No — it is the API |
| **Structured Request** (`nova.request/1`) | NOVA | Agents produce it | Yes — it is the payload |
| **NOVA IR** (internal) | NOVA | Optimiser, runtime, engines | No — agents never write it |

An agent's entire view of NOVA is: *discover what exists → build a request → submit it → observe the outcome*.

### 1.2 Responsibilities

The interface must provide:

1. **Discovery** of available operations, types, constraints, formats and hardware capabilities (`AGENT_CAPABILITY_DISCOVERY_SPEC.md`).
2. **Request submission** with structured, versioned requests (`STRUCTURED_REQUEST_SCHEMA.md`).
3. **Structured error reporting** with stable codes (`AGENT_ERROR_CODES.md`).
4. **Session management** with capability grants, resource envelopes, isolation and cancellation (`AGENT_SESSION_MODEL.md`).
5. **Progress and event streaming** so a long operation is observable.
6. **Result retrieval** in a typed, inspectable form.
7. **Capability inspection** of the host machine, so a request can be shaped to what the device supports.

### 1.3 Non-responsibilities

The interface does **not**:

* accept `.nir` binaries or any IR-level input from agents (ADR-0013);
* embed or require an LLM (ADR-0026);
* embed or require an agent host — a host may be any process implementing this interface;
* guarantee that a request will succeed — validation may reject it, and that rejection is a first-class, structured outcome;
* promise that memory exhaustion is impossible — it is budgeted, detected and handled safely (`MEMORY_ENGINE_SPEC.md`).

## 2. Interface shapes

The normative semantics are defined once; they are exposed through two transports.

| Transport | Status | Use |
|---|---|---|
| **In-process typed API** | Normative core | An agent host embedding NOVA (recommended). Typed, no serialisation cost. |
| **Local IPC (stdio)** | Optional extension | An external agent process. Frames the same documents over stdin/stdout using JSON-RPC-style envelopes. |
| **MCP-compatible mapping** | Proposed, not ratified | Mapping the discovery and submit operations onto an MCP server so existing agent hosts can drive NOVA without custom glue. |

The **document schemas are identical** across transports. `nova.request/1` is the request document, `nova.request.result/1` the result document, `nova.error/1` the error document, `nova.events/1` the event stream, `nova.capabilities/1` the discovery document, `nova.session/1` the session document.

### 2.1 In-process API surface

```
trait NovaAgentInterface {
    // Discovery
    fn capabilities(&self) -> CapabilityDocument;          // nova.capabilities/1
    fn operations(&self, filter: OperationFilter) -> Vec<OperationDescriptor>;

    // Sessions
    fn open_session(&self, grants: CapabilityGrants) -> Result<SessionHandle>;
    fn session_info(&self, s: &SessionHandle) -> SessionDocument;   // nova.session/1
    fn close_session(&self, s: &SessionHandle) -> Result<SessionReport>;

    // Execution
    fn submit(&self, s: &SessionHandle, req: StructuredRequest) -> Result<RequestHandle>;
    fn status(&self, h: &RequestHandle) -> RequestStatus;
    fn result(&self, h: &RequestHandle) -> Result<ResultDocument>;  // nova.request.result/1
    fn cancel(&self, h: &RequestHandle) -> Result<()>;
    fn events(&self, h: &RequestHandle) -> EventStream;             // nova.events/1

    // Introspection (read-only)
    fn inspect_ir(&self, h: &RequestHandle) -> IrInspection;        // nova.ir/1
    fn inspect_capabilities(&self) -> CapabilityDocument;
}
```

Naming note: the trait is written here in Rust syntax for clarity, but the **semantics** are transport-independent; ADR-0028 keeps the implementation language of the engines open, and the interface semantics must not depend on that choice.

### 2.2 IPC framing

```
→ {"method": "nova.submit",  "params": <nova.request/1>,  "id": "c1"}
← {"result": <nova.request.result/1>, "id": "c1"}
← {"error":  <nova.error/1>,        "id": "c1"}
→ {"method": "nova.events.subscribe", "params": {"request_id": "..."}, "id": "c2"}
```

Methods: `nova.discover`, `nova.session.open`, `nova.session.close`, `nova.submit`, `nova.status`, `nova.result`, `nova.cancel`, `nova.events.subscribe`, `nova.ir.inspect`.

### 2.3 Tool-call mapping (for hosts)

A host that drives NOVA from an LLM tool-calling loop maps one tool call to one method:

| Tool call | Method | Result |
|---|---|---|
| `nova_discover` | `nova.discover` | capability document |
| `nova_submit` | `nova.submit` | request handle + status |
| `nova_status` | `nova.status` | status document |
| `nova_result` | `nova.result` | result document |
| `nova_cancel` | `nova.cancel` | acknowledgement |
| `nova_inspect` | `nova.ir.inspect` | IR inspection |

The host is responsible for translating the model's output into a well-formed request. The interface provides the catalogue and the schemas so that translation can be mechanical; it does not translate for the host.

## 3. Session-bound execution

All execution is session-bound (`AGENT_SESSION_MODEL.md`):

* A session holds a **capability grant set**, a **resource envelope** (memory, threads, wall clock, temp files) and a **cancellation token**.
* A request submitted in a session is validated against that session's grants and envelope.
* A request that exceeds the envelope is rejected with a structured error naming the limit that was exceeded — the system does not silently shrink the work.

## 4. Result and error contract

### 4.1 Result

```
{
  "schema": "nova.request.result/1",
  "request_id": "r-0001",
  "ok": true,
  "kind": "inference",
  "artifacts": [
    { "id": "text", "kind": "text", "value": "..." },
    { "id": "plan", "kind": "ir_plan", "value": { ... } }
  ],
  "metrics": {
    "ttft_ms": null, "decode_tokens_per_s": null,
    "peak_rss_bytes": null, "model_load_ms": null,
    "allocation_count": null, "reserved_bytes": null
  },
  "notes": []
}
```

* `artifacts` is a typed list; `kind` selects the payload schema.
* `metrics` are **null** when the metric was not measured in this run. A null metric is never replaced by an estimate.
* `notes` carries non-fatal advisories (degradations applied, warnings).

### 4.2 Error

```
{
  "schema": "nova.error/1",
  "request_id": "r-0001",
  "ok": false,
  "errors": [ { "code": "NOVA4021", "severity": "error", "stage": "resource",
                "message": "...", "path": "resources.mem_bytes", "hint": "...", "context": { ... } } ],
  "partial": []
}
```

* `partial` carries artefacts that were successfully produced before the failure, so a host can inspect state without re-running.
* The error taxonomy and code registry live in `AGENT_ERROR_CODES.md`.

### 4.3 Events

```
{
  "schema": "nova.events/1",
  "request_id": "r-0001",
  "events": [
    { "kind": "phase_start",  "phase": "validate", "at_ms": 0 },
    { "kind": "phase_end",    "phase": "validate", "at_ms": 1, "ok": true },
    { "kind": "progress",     "phase": "execute", "at_ms": 12, "detail": { "step": 3, "of": 100 } },
    { "kind": "warning",      "code": "NOVA4014", "message": "..." },
    { "kind": "error",        "code": "NOVA7009", "message": "..." }
  ]
}
```

Ordering guarantee: events for one request are emitted in a single total order. `at_ms` is a monotonic offset from request start, measured by the runtime, not wall-clock time.

## 5. Discovery

Discovery is a **first-class operation**, not a convenience. Without it, an agent would have to guess operation names, argument shapes and device limits.

The interface exposes:

* `capabilities()` — the full capability document (`nova.capabilities/1`): operation catalogue, type catalogue, constraint catalogue, supported formats and quantisation schemes, hardware profile summary, and version information.
* `operations(filter)` — a filtered view for large catalogues.

See `AGENT_CAPABILITY_DISCOVERY_SPEC.md` for the document structure and the capability-first rule.

## 6. Introspection of what was built

`inspect_ir` returns a read-only rendering of the IR produced for a request (`nova.ir/1`):

```
{
  "schema": "nova.ir/1",
  "request_id": "r-0001",
  "ir_schema_version": "1.0",
  "regions": [
    { "kind": "orchestration", "stages": [ { "op": "resource.acquire_model", "request_path": "payload.architecture.weights" } ] }
  ],
  "capabilities": { "effects": [ "mem" ], "hardware": { "min_tier": "sse2" } },
  "resources": [ { "id": "r_kv", "kind": "kv_cache", "mem_bytes": 134217728 } ],
  "externs": [ { "id": "m://models/tiny", "version": "1.0.0", "hash_alg": "sha256", "hash": "..." } ]
}
```

This is the mechanism behind principle R1 (ADR-0024): an operator can always see exactly what was built, which capabilities it needs, what it will allocate, and which external artefacts it will touch — before or after execution.

## 7. Concurrency, backpressure and fairness

* A session may have many in-flight requests; the runtime schedules them fairly so that one session cannot starve another.
* Submission returns immediately with a handle; execution proceeds asynchronously and progress is observable through the event stream.
* A request that cannot start because the session's thread allowance is exhausted is *queued*, not rejected, unless the request declares a deadline that would be missed — in which case the queue rejects it with a structured error.
* Backpressure from a slow consumer of the event stream must not block execution: events are buffered per request with a bounded ring, and overflow is reported as a `warning` event rather than dropped silently.

## 8. Versioning and compatibility

* Every document carries its schema id and version (`nova.*/1`).
* The interface is versioned independently of the IR and of the toolchain (`ADR-0009`).
* A client that sends an unknown schema id receives an explicit rejection naming the supported versions — never a best-effort interpretation.
* Within a major version, additive changes (new optional fields, new operations) are permitted; the capability document advertises what is actually available, so a client can discover the delta rather than guess it.

## 9. Security posture

* The interface is the trust boundary. Everything beyond it is the agent's responsibility; everything inside it is NOVA's.
* Capability grants are the coarse control; resource envelopes are the fine control; validation is the correctness control; the runtime capability check is the enforcement control.
* The interface never exposes raw pointers, host memory, or an operation that bypasses validation.
* `unsafe` effects are not available to a session unless explicitly granted, and are never implied by another grant.
* Details: `SECURITY_MODEL.md`.

## 10. Conformance

A conforming implementation:

1. Exposes discovery, submit, status, result, cancel, events and session management, with the semantics above.
2. Accepts `nova.request/1` documents and returns `nova.request.result/1` or `nova.error/1` documents.
3. Never accepts IR-level or binary input from a client.
4. Rejects every request exceeding the session grants or envelope, naming the limit.
5. Emits events in a single total order per request.
6. Provides a read-only IR inspection that matches the executed module.
7. Works with no LLM and no agent host present in the process.
