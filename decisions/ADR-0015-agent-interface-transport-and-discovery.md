# ADR-0015 — NOVA Agent Interface: transport model and discovery protocol

| Field | Value |
|---|---|
| **ID** | ADR-0015 |
| **Status** | Partially approved (معتمد جزئياً) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | In-process typed core ratified by the project lead (2026-11-12, selection D-03). The optional IPC transport and any MCP-compatible mapping are proposed and not ratified. Ratified by the project lead, session of 2026-11-13, by transcription of the session brief (see decisions/README.md §Change log). The status is confirmed unchanged: the in-process core is approved, and the IPC/MCP transport remains an optional, unratified extension. |
| **Scope** | The NOVA Agent Interface is the public surface of NOVA AI; its normative core is a typed in-process API, with discovery mandatory and transport optional. |
| **Related** | ADR-0012, ADR-0013, ADR-0018, ADR-0024 · `AGENT_CAPABILITY_DISCOVERY_SPEC.md` · `SECURITY_MODEL.md` · `PROJECT_SPEC.md` §5.2 (C8), §5.3 (R3, R4) |

## 1. Context

The pivot (ADR-0012) makes the NOVA Agent Interface the primary interface surface of the
project. That places an unusual burden on it: it is simultaneously the product's main entry
point, the integration boundary with external AI agents, and the enforcement point for the
capability model. Three design questions follow, and they must be answered separately rather
than as one bundle.

**What is in the interface?** The set of operations an agent needs to do anything useful:
start and end work, find out what the system can do, submit a request, cancel work in
progress, observe what happens, grant and revoke capabilities, and understand failures.

**How is it carried?** A typed in-process API is the simplest possible transport, and it has
the useful property that it cannot be used across an untrusted boundary without additional
work. A wire protocol is needed if the agent is to live in a different process — but adopting a
wire protocol as the *normative core* would mean freezing the semantics before they have been
settled, and would make every semantic change a protocol change.

**How does an agent know what exists?** The most common failure mode of machine-facing APIs is
not a broken operation but an unknown one: the agent guesses an operation name, gets a
not-found error, guesses again, and burns its budget on discovery by trial. Discovery is
therefore not a convenience feature; it is load-bearing for the primary consumer.

The project also has an established precedent for machine-readable surfaces: the tooling verbs
in `ARCHITECTURE.md` §12 (`nova check|doc|fmt|ir|run`) with schema-versioned JSON output. The
agent interface should be continuous with that precedent rather than an unrelated design.

## 2. Decision

1. **The NOVA Agent Interface is the public surface of NOVA AI.** It is the primary way to
   use the system, and it is the surface the project's capabilities are exposed through.

2. **The interface consists of seven capability areas:**

   | Area | Purpose |
   |---|---|
   | Session lifecycle | Create, inspect, and tear down a working session; obtain its identity, budgets and granted capabilities. |
   | Capability discovery | Enumerate the operations, types, constraints, versions and hardware capabilities available, before composing any request. |
   | Request submission | Submit a Structured Request — the typed, versioned document describing intent — and receive a request handle. |
   | Cancellation | Cancel an in-flight request or a session; cancellation is cooperative and takes effect at safepoints. |
   | Event streaming | Receive structured progress, diagnostic and lifecycle events during execution. |
   | Capability grants / revocation | Grant, narrow or revoke permissions for a session, subject to the Security Model. |
   | Structured error reporting | Return failures as typed, machine-readable errors with stable codes, not as text or as a crash. |

3. **The normative core is a typed in-process API.** This is the ratified part of the decision:
   the semantics of the interface are defined by typed operations and typed values, in
   process, with no wire format in the normative path. Anything that must be expressed about
   the interface — operation names, argument and result types, error types, capability
   requirements — is defined once and is transport-independent.

4. **An optional out-of-process transport is defined as an extension.** A local stdio transport
   carrying JSON-RPC framing over the versioned schemas `nova.request/1`,
   `nova.request.result/1` and `nova.error/1` is specified as an extension layer above the
   in-process core. It is explicitly **not** ratified as the normative definition of the
   interface: it is a convenience for agents that cannot be linked into the process, and it
   carries no authority over the semantics.

5. **Any MCP-compatible mapping is proposed, not ratified.** If an agent ecosystem requires an
   MCP-shaped façade, it is added as an additional mapping over the same typed core, and it is
   governed by its own decision record. It must not be allowed to define the semantics.

6. **Discovery is normative.** `AGENT_CAPABILITY_DISCOVERY_SPEC.md` specifies how an agent
   enumerates, before composing a request:

   * the available **operations** and their signatures,
   * the available **types** and their structure,
   * the **constraints** that apply (budgets, budgets per hardware profile, supported
     quantisation schemes, model architectures),
   * the **versions** of the schemas, the ABI and the hardware profiles in force,
   * the **hardware capabilities** of the target machine — that is, which hardware profile
     (`HP-LEGACY`, `HP-SKY`, `HP-MODERN`, `HP-ARM`, `HP-TINY`) applies and which execution
     tiers are available.

7. **The interface is schema-versioned.** The schemas `nova.capabilities/1`,
   `nova.request/1`, `nova.request.result/1`, `nova.error/1`, `nova.events/1` and
   `nova.session/1` carry their version in the identifier, and a version is never reused for
   incompatible content.

8. **Errors are structured and stable.** Error codes follow the project-wide scheme
   `NOVA0xxx`..`NOVA8xxx` (0 lex/syntax, 1 names/modules, 2 types/schemas, 3
   effects/capabilities, 4 ownership/memory/budgets, 5 IR/lowering, 6 backend/codegen, 7
   runtime, 8 engines/formats), so an agent can branch on a code rather than parse a message.

9. **The interface is the only route to execution.** Combined with ADR-0013, an agent submits
   a Structured Request; the system validates and lowers it into the NOVA IR and executes it.
   There is no second, unwrapped path.

## 3. Alternatives considered

| Alternative | Why rejected |
|---|---|
| stdio/MCP-first — make the wire protocol the normative core | Adds a network-shaped surface — framing, reconnection, ordering, partial delivery — before the semantics are settled. Every semantic change becomes a protocol change, and the protocol's incidental constraints start dictating the semantics. Rejected *as the core*; retained as an optional extension. |
| No discovery at all | Agents would have to guess operation names, argument shapes and constraint limits, and would discover them by trial and error. This wastes an agent's budget and produces brittle agents that break when the surface evolves. |
| A single monolithic "run this" operation with everything inside | Offers no lifecycle, no cancellation, no capability negotiation and no eventing. It cannot express "start a session with these permissions, then submit several requests, then cancel the slow one", which is precisely the usage the primary consumer has. |
| A REST-over-TCP server as the primary interface | Requires a listening socket, port management and a network security model, for what is fundamentally a local, single-user computation system. Unnecessary exposure and unnecessary complexity. |
| Expose the compiler's internal API directly to agents | Leaks implementation detail, gives agents the ability to bypass validation, and couples the public contract to compiler internals that must remain free to change. |
| Make the extension transport normative but versioned loosely | A transport that is normative but loosely versioned is the worst of both: it freezes semantics without the benefits of formal versioning. |
| Allow agents to bypass discovery when they "already know" the surface | Keeps a second, unversioned knowledge channel alive; when the surface changes, the bypassing agent breaks silently. Discovery is mandatory. |

## 4. Rationale

The interface is a *semantic* contract first and a *transport* contract second. The evidence
for that ordering is in the project's own architecture: the tooling surface in
`ARCHITECTURE.md` §12 is already defined in terms of JSON output with schema versions, and the
cross-component contract table in §10 treats the compiler-to-agent channel as "stable within a
major language version" — that is, a semantic stability statement, not a socket statement.
Defining the typed in-process core first keeps the interface consistent with that pattern.

Making discovery normative follows from the nature of the primary consumer. A human developer
reads documentation; an agent reads a machine-readable description of the same thing. If the
description is optional, the agent either guesses or relies on out-of-band knowledge that will
rot. Requiring discovery before request composition also makes the constraint set — budgets,
supported quantisation schemes, hardware profile, available execution tiers — available at
composition time, so an agent can select a configuration that the target device can actually
execute, instead of discovering infeasibility after submission.

Splitting the transport out as an optional extension is what makes the interface safe to
evolve. The extension's purpose is narrow and concrete: some agents cannot be linked into the
host process. It is defined in terms of the versioned schemas, so it inherits the semantics
rather than redefining them, and the ratified statement is about the typed core.

Keeping MCP-shaped compatibility *proposed* rather than ratified reflects that a mapping is a
convenience for one ecosystem, not a definition of the contract. Ratifying it early would
allow an external ecosystem's incidental shape to become the project's contract by default.

The decision to make the interface the only route to execution ties this ADR to ADR-0013:
with a single canonical representation reachable only through validation, the capability model,
the effect enforcement and the budget accounting all hold for every executed computation.

## 5. Consequences

### 5.1 Positive

* The public contract is defined in terms of types and semantics, so it can evolve without
  renegotiating a wire format.
* External agents can integrate without linking into the host process, via the optional stdio
  extension, without that extension becoming load-bearing for the core.
* Agents can discover what is possible, so request composition is informed rather than
  exploratory, and budget waste on failed guesses is avoided.
* Errors are branchable by code, so an agent can distinguish "budget exceeded" from "unknown
  operation" from "capability not granted" without parsing prose.
* The interface is continuous with the existing JSON tooling surface, so agents already
  accustomed to `nova check|doc|ir|run --json` have a consistent model.
* The capability model has a single enforcement point, because there is only one path to
  execution.

### 5.2 Costs and negative effects

* Two layers must be specified and kept in step: the typed core and the stdio extension. Every
  semantic change must be expressed in the core and then projected onto the extension's
  framing, or the two drift.
* Discovery requires maintaining a machine-readable description of the entire operation and
  type surface, which is an ongoing obligation that grows with the system.
* Schema versioning across six schemas (`nova.capabilities/1`, `nova.request/1`,
  `nova.request.result/1`, `nova.error/1`, `nova.events/1`, `nova.session/1`) imposes
  compatibility discipline and backport work.
* Cancellation and event streaming are asynchronous by nature, which adds state-machine
  complexity, ordering questions and race-handling burden to the interface.
* Capability grants and revocation are stateful and must be race-safe against in-flight
  requests — a revocation that lands mid-execution must have a defined effect.
* Making the interface primary raises the cost of every semantic change, because the public
  contract is now the thing users depend on most directly.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| The stdio extension's framing semantics start to define the interface by accident. | The extension is specified as a projection over the typed core, with the core normative; any change of authority requires a superseding ADR. |
| Discovery descriptions drift from the actual implementation. | Discovery is generated from the same definitions the typed core and the compiler use, and a future conformance suite (working name `tests/agent/discovery.rs`) is expected to assert that every exposed operation appears in the discovery document with a matching signature. |
| An agent bypasses discovery and hard-codes operation names, then breaks on a change. | Operation names and schema identifiers are versioned; discovery is mandatory, and the docs state that the discovery document is the authoritative surface. |
| An MCP-style mapping is added and becomes the de facto contract. | Mapping is proposed, not ratified; adding it requires its own ADR with an explicit statement that it carries no authority over the semantics. |
| Event ordering and duplication are mishandled by an agent. | `nova.events/1` specifies event identity, ordering guarantees and delivery semantics; the interface contract is explicit about what is and is not guaranteed. |
| Revocation of a capability does not take effect for an in-flight request. | The capability model defines the check points (request admission and safepoints); the session model in ADR-0018 and the Security Model define the timing of revocation effects. |
| Interface complexity grows without bound as features are added. | The interface is defined as seven capability areas with a stable shape; a new operation must fit an existing area or require an ADR extending the set. |

## 6. Compliance check

Verification is by specification inspection and, later, by interface conformance testing,
executed as the following procedures (not recorded outcomes):

1. **The seven capability areas are all specified.** Procedure: inspect the agent interface
   specification and confirm coverage of session lifecycle, discovery, submission, cancellation,
   event streaming, capability grants/revocation and structured errors.
2. **Discovery is normative and complete.** Procedure: inspect
   `AGENT_CAPABILITY_DISCOVERY_SPEC.md` and confirm it enumerates operations, types,
   constraints, versions and hardware capabilities, and that the specification states that
   discovery precedes request composition.
3. **Schemas are versioned as specified.** Procedure:
   `grep -rn "nova.capabilities/1\|nova.request/1\|nova.request.result/1\|nova.error/1\|nova.events/1\|nova.session/1" --include="*.md" .`
   and confirm each identifier appears with a consistent meaning.
4. **Error codes follow the project scheme.** Procedure:
   `grep -rnE "NOVA[0-8][0-9]{3}" --include="*.md" .` and confirm the codes are drawn from
   `NOVA0xxx`..`NOVA8xxx` and are used consistently with the category meanings.
5. **The transport is marked optional.** Procedure: confirm that the stdio/JSON-RPC extension is
   documented as an extension over the typed in-process core, and that no core semantic is
   defined only in terms of the extension's framing.
6. **No MCP mapping is presented as ratified.** Procedure: `grep -rni "mcp" --include="*.md" .`
   and confirm each occurrence is marked proposed or subordinate to the typed core.
7. **Single path to execution.** Procedure: inspect the request submission path and confirm it
   routes through request validation and lowering into the NOVA IR (ADR-0013), with no
   alternative route that bypasses validation.
8. **Future automated check.** A future interface conformance suite (working name
   `tests/agent/interface.rs`) is expected to assert that every typed operation in the core is
   reachable through the extension with identical observable semantics, and that every error
   emitted by the core carries a code in the `NOVA0xxx`..`NOVA8xxx` range.

## 7. Status notes

* **Approved in part.** The in-process typed core, the composition of the seven capability
  areas, and the normative status of discovery are ratified (2026-11-12, selection D-03).
  The stdio extension transport and any MCP-compatible mapping remain **proposed** and require
  separate ratification. The project lead confirmed this split in the session of 2026-11-13:
  the in-process core is approved; the IPC/MCP transport is an **optional extension** and is
  **not ratified**. The stdio extension is therefore built as an explicitly optional,
  non-normative layer over the typed core (ADR-0015 §2.4) and carries no authority over the
  interface semantics.
* **Separable approval.** The extension's framing, its reconnection and partial-delivery
  semantics, and the MCP mapping are each open questions and are explicitly not settled by
  this ADR.
* **Downstream.** The session isolation, budget, thread allowance, cancellation-token and
  teardown semantics of the interface are proposed in ADR-0018 and are not settled here.
* **Related specifications.** `AGENT_CAPABILITY_DISCOVERY_SPEC.md` is the normative home of
  the discovery contract; `SECURITY_MODEL.md` governs capability grants, revocation and the
  isolation of untrusted workloads.
* **Interface with the pivot.** This ADR implements the primary-surface requirement of
  ADR-0012 and depends on ADR-0013 for the single route to execution.
* **Evidence discipline.** This ADR makes no performance or capability claim; the discovery and
  submission paths are subject to the measurement discipline of ADR-0011.
