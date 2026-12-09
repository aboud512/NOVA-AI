# AGENT_SESSION_MODEL — NOVA AI

**Document ID:** NOVA-SESS-001
**Version:** 0.1 (Phase 0)
**Status:** Ratified — project lead, 2026-11-14. *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)*
**Date:** 2026-11-13
**Depends on:** `PROJECT_SPEC.md`, `ARCHITECTURE.md`, ADR-0013, ADR-0015, ADR-0026
**Related ADRs:** ADR-0004, ADR-0011, ADR-0012, ADR-0015, ADR-0018, ADR-0022, ADR-0024, ADR-0026

> Phase 0 is documentation-only: this document states requirements, not observed behaviour. It
> asserts no measured performance and no proven capability. Error codes are given by category
> (`NOVA3xxx` effects/capabilities, `NOVA4xxx` ownership/memory/budgets, `NOVA7xxx` runtime).

---

## 1. Purpose and scope

This document specifies how an AI agent interacts with NOVA AI **over time**. The NOVA Agent Interface
is the public interface surface of NOVA AI (ADR-0015); a *session* is the container in which its
interactions happen, owning an identity, a capability manifest, a resource envelope, a cancellation
scope and an event stream. It covers lifecycle, identity, capability grants, the resource envelope,
isolation, cancellation, concurrency, observability, teardown and failure handling. Out of scope:
transport framing, error-code allocation, the ADR-0004 allocators, the IR execution model, `.nir`
contents, the optional textual surface, and the AI Model and Agent Host, outside NOVA (ADR-0026). Role
separation is load-bearing: the **Agent Host** (outside NOVA) creates sessions, issues grants and
manages lifetime; **NOVA** enforces the capability manifest travelling with a submission, enforces
budgets and executes the validated NOVA IR, embedding neither an AI Model nor an Agent Host.

## 2. Session lifecycle

States progress as `created → capabilities granted → ready → busy → draining → closed`. A session may
return from `busy` to `ready`; `draining` may be entered from any non-closed state.

| State | Meaning, and what the client may do | Entered when |
|---|---|---|
| `created` | Identity issued; no manifest, no budget consumed. Inspect, install grants, close. | The Agent Host creates the session; NOVA issues the identity. |
| `capabilities granted` | Capability manifest attached. Inspect, narrow or revoke grants, declare an envelope, close. | The first capability manifest is installed. Without one, no effect beyond `pure` is held. |
| `ready` | Submissions accepted. Submit, cancel, observe events, close. | A resource envelope is accepted. |
| `busy` | At least one accepted request executing. Submit subject to the concurrency limit, cancel, observe. | A Structured Request passes admission and is scheduled. |
| `draining` | No new submissions; in-flight work finishing or cancelled, resources released. Observe, cancel, await closure. | The client requests closure, or a terminal condition of §11 is reached. |
| `closed` | Terminal. Resources released, accounting report emitted. Read the final report and the retained stream. | All in-flight work has finished or been cancelled and every resource is released. |

The session returns to `ready` when the last in-flight request completes, fails or is cancelled; a
closed session cannot be reopened — resumption is a property of checkpoints (`.nvc`). The session record
and its lifecycle conform to the schema `nova.session/1`.

## 3. Session identity and ownership

* A session is created by exactly one **client**, the Agent Host. NOVA issues the identity; it does not
  choose the owner. The identity is an opaque, stable, non-guessable handle carrying no authority by
  itself: authority comes from the capability manifest attached to the session. A session is **not** a
  process, a container or a thread — it spans an arbitrary number of requests, and its lifetime is
  independent of any individual request's lifetime.
* A session is scoped to one client for its whole lifetime. **A session cannot be shared implicitly** —
  two clients presenting the same session identity cannot both have submissions admitted; another party
  acting in a session must hold its own session, and transferring work between them is the client's
  business, not a NOVA operation.
* The capability manifest travels with every submission, bound to the session identity. NOVA
  re-validates that binding at admission; a mismatch is rejected with a `NOVA3xxx` diagnostic before any
  validation, lowering or budget charge.
* NOVA enforces capabilities; the Agent Host issues them (ADR-0026). A client cannot promote itself to
  issuer.

## 4. Capability grants

The effect set is `pure mem io fs net unsafe`. `pure` denotes absence of side effects and needs no
grant; the other five each require an explicit grant.

* **Issuance.** Granted by the Agent Host and installed on the session. The manifest declares the
  granted effect set, the artefact paths the session may open, and applicable limits.
  `nova.capabilities/1` reflects the current grant state, so an agent can learn what it may submit
  before attempting it.
* **Narrowing.** The owning client may narrow the granted effect set or its path scopes. A grant may
  never be *widened* by the client; widening requires a new grant from the Agent Host. Narrowing applies
  to admissions after it is accepted.
* **Revocation.** Immediate for admission. For in-flight work, the revoked effect is not permitted at
  the next safepoint or region boundary. Effects already performed are not rolled back: NOVA has no
  transactional model for `fs` or `net`.
* **Exceeding a grant.** A request whose declared effect set is not a subset of the granted set is
  rejected at admission with a `NOVA3xxx` diagnostic naming the missing effect, the requested set and
  the granted set; rejection precedes validation, lowering and any budget charge, so a rejected request
  costs the session nothing.

## 5. Resource envelope

Each session carries an envelope declared by the client when the session becomes `ready`:

| Component | Unit | Meaning |
|---|---|---|
| Memory budget | bytes | Maximum the session may hold resident or reserved at any instant. |
| Thread allowance | count | Maximum worker threads the session may hold concurrently. |
| Wall-clock budget | monotonic duration | Maximum elapsed execution time the session may consume. |
| Temporary-file quota | bytes | Maximum size of temporary files the session may create. |

The envelope is the agent-facing view of the hierarchical budget of ADR-0004: the session level sits
between the process level and the per-request, per-op levels beneath it. A reservation is always taken
**before** the work needing it starts. When a reservation cannot be granted, the work fails with a
structured **`OutOfBudget`** error in the `NOVA4xxx` range reporting the requested amount, the available
amount, the refusing component and the triggering request; NOVA neither aborts the process on a refusal
nor proceeds past a reservation it could not obtain. NOVA makes no claim that a session can never
exhaust host memory: the mechanisms are memory budgeting, memory-pressure management and safe failure,
with degradation — shedding cached activations or shrinking a working set — applied before the hard
limit, and degradation is policy-driven and observable, never silent.

## 6. Isolation model

* Every session owns its arenas, pools and reservations. A buffer allocated in one session is never
  readable, writable or transferable into another.
* There is **no shared mutable state between sessions**. NOVA provides no cross-session shared-memory
  channel; cross-session communication is the client's business.
* Read-only artefacts (`.nvm` models, `.nvt` tokenizers, `.nvd` datasets — magic bytes `NVM\x01`,
  `NVT\x01`, `NVD\x01`) are not session state. A session opens them under the `fs` effect, subject to
  the grant's path scopes and to integrity checking before use; two sessions opening the same artefact
  hold separate descriptors and charges.
* **Optional process-level isolation.** A session marked untrusted executes behind a process boundary
  with OS-level separation. The observable contract is unchanged: same schemas, same error codes, same
  event vocabulary.

## 7. Cancellation

Cancellation is cooperative and scoped: a **request scope** cancels one accepted request; a **session
scope** cancels all in-flight work and begins draining.

| Observation point | Response granularity |
|---|---|
| Region boundaries | The current region completes or unwinds, then the token is checked. |
| Loop iterations | Every iteration of a bounded `control_region` checks the token. |
| Engine op boundaries | Checked between kernel invocations; a running kernel is not interrupted mid-stream. |
| Budget checkpoints | Checked before every reservation. |

The client observes cancellation as a **distinct outcome**, not a failure: a `nova.request.result/1`
document with a cancelled status carrying a `nova.error/1` payload with a `NOVA7xxx` runtime code, plus
a terminal event on the session stream. Cancellation leaves no resources reserved: reservations taken by
the cancelled unit are released, partially executed operations unwind through their own cleanup paths,
arenas are reset or returned to their pools, and budget accounting returns to its pre-request state; a
cancelled request leaves the session `ready`, and a session-scope cancellation moves it to `draining`.

## 8. Concurrency

* A session may keep several requests in flight, up to a limit that is part of its envelope.
* Sessions share one worker pool sized from the detected hardware profile (`HP-LEGACY`, `HP-SKY`,
  `HP-MODERN`, `HP-ARM`, `HP-TINY`); pool size is not a per-session quantity. A session holds at most
  its **thread allowance** of workers at any moment, so it cannot grow to occupy the pool by itself.
* **Fairness policy.** The scheduler serves session run queues round-robin at the granularity of
  schedulable work items; a work item borrowed from one session's queue for another session's worker
  counts against neither allowance. Waiting work is aged, so an item waiting beyond a scheduler-defined
  threshold is promoted ahead of younger items of the same session; a session submitting a long stream
  of work therefore cannot starve another session's short request.

## 9. Observability

Each session has an event stream described by the schema `nova.events/1`. Event kinds: session lifecycle
(including grant changes); request admission (accepted or rejected); phase start and phase end;
progress; budget warning; budget exhaustion; cancellation; error; completion. Ordering guarantees: (1)
events in one session stream carry a monotonically increasing sequence number; (2) events of a single
request are totally ordered within that request; (3) lifecycle events are totally ordered within the
session; (4) events of different sessions have **no** ordering relationship; (5) the stream is
append-only, and a closed session's stream is retained read-only for the retention period.

## 10. Session teardown

Teardown is deterministic and complete. Entering `draining` starts the release sequence: no new
submissions are accepted; in-flight work finishes or is cancelled according to the close reason; every
reservation is returned to the budget; arenas are reset and pooled buffers returned; file mappings are
unmapped; worker threads are released to the pool; temporary files are removed. A **final accounting
report** is emitted before `closed`, reporting at minimum: bytes reserved, peak bytes reserved, bytes
released, operations executed, wall-clock time consumed, requests accepted, rejected, completed, failed
and cancelled, and events emitted. The governing rule is that **teardown must not leave mappings or
threads behind**; a residual mapping, thread or reservation is a defect, and the residual check is a
conformance item (§13).

## 11. Failure handling

* A request that fails does **not** fail the session. The failure is reported structurally: a
  `nova.request.result/1` document with a failed status and a `nova.error/1` payload carrying a stable
  code in the `NOVA0xxx`–`NOVA8xxx` space, plus context locating the failure.
* The session returns to `ready` after a failed request, unless the failure shows the session envelope
  itself is unsound — an accounting inconsistency, say, or an allocator invariant violation. Then the
  session transitions to `draining` and closes with an accounting report recording the fault.
* A session-level fault must not terminate the host process silently; it is reported through the
  session's error channel and the event stream, with a structured report. Failures are never
  communicated only as free text or only as a process abort.

## 12. Open questions

* Retention period and storage location for closed-session records and event streams.
* Whether a session may be delegated to a second client, and under what auditable protocol.
* Default resource envelope per hardware profile, and whether a client may request less.
* Granularity at which mid-flight revocation of `fs` or `net` bites an operation already past admission;
  whether wall-clock budgets count only monotonic time; whether a request-level idempotency key belongs
  to the session contract; whether the accounting report is attested.

## 13. Conformance requirements

| ID | Requirement | Check |
|---|---|---|
| CR-S1 | The capability manifest is bound to the session identity and re-validated at admission. | `tests/session/manifest_binding.rs` |
| CR-S2 | A submission exceeding the grant is rejected before validation, lowering and budget charge; a grant may be narrowed or revoked by the owner, never widened by the client. | `tests/session/grant_discipline.rs` |
| CR-S3 | A budget refusal yields a structured `OutOfBudget` error and never aborts the process. | `tests/session/out_of_budget.rs` |
| CR-S4 | Cancellation is observed at region boundaries, loop iterations and engine op boundaries, and a cancelled request releases its reservations and returns the session to `ready`. | `tests/session/cancellation.rs` |
| CR-S5 | No mutable state is shared between two sessions. | `tests/session/isolation.rs` |
| CR-S6 | A session cannot exceed its thread allowance, nor starve another session's short request. | `tests/session/fairness.rs` |
| CR-S7 | The event ordering rules of §9 hold for every session stream. | `tests/session/event_order.rs` |
| CR-S8 | Teardown leaves no mapping, thread or reservation behind and emits the accounting report. | `tests/session/teardown_residue.rs` |
| CR-S9 | A failed request leaves the session `ready` and reports a structured error, and every lifecycle transition of §2 is reachable and observable. | `tests/session/failure_and_states.rs` |
| CR-S10 | The specification set does not contradict the capability-issuance boundary of ADR-0026. | Document inspection of §3–§4 against ADR-0026 §2. |
