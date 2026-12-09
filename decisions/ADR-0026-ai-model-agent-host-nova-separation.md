# ADR-0026 — Separation of AI Model, Agent Host and NOVA

| Field | Value |
|---|---|
| **ID** | ADR-0026 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Directive from the project lead (2026-11-13) on the AI integration responsibilities. |
| **Scope** | The AI Model, the Agent Host and NOVA are three distinct roles with a defined boundary; NOVA does not embed an LLM or an agent host. |
| **Related** | ADR-0012, ADR-0015, ADR-0018, ADR-0022, ADR-0023, ADR-0024 · `PROJECT_SPEC.md` §9 (X2) · `ARCHITECTURE.md` §12, §16 |

## 1. Context

NOVA AI is an AI-Native Computing System, not primarily a programming language. That designation raises an immediate question: where does the AI sit relative to the compute system?

The question is easy to answer wrongly in two opposite directions. The first wrong answer embeds a language model inside NOVA, so that NOVA becomes "a language with a model in it" and the compute system inherits the model's dependency, footprint and failure modes. The second wrong answer leaves the interface between the model and the compute system undefined, so that "the model decides what to compute" becomes an informal intention rather than a specified contract, and the request contract becomes ambiguous about who produces it.

The project's own constraints already point at the boundary. `PROJECT_SPEC.md` §9 (X2) states that the compiler must not depend on an AI model for semantic decisions. `ARCHITECTURE.md` §16 reserves *external agent integration* as an extension point with "no internal coupling", and §12 makes the agent-facing surface a narrow set of JSON tooling verbs with schema-versioned output. ADR-0012 pivoted the project to an AI-Native Computing System, which sharpens the role of the AI in the loop without dissolving the boundary between the model and the machine.

What the project needs is a precise division of the three roles that appear in an AI-driven compute workflow, and an explicit statement of what NOVA does *not* contain.

## 2. Decision

**Decision.** Three distinct roles exist, with the boundary between them as follows.

### (A) AI Model (LLM) — outside NOVA

The AI Model understands the task and decides which operations to request.

* It reasons about intent: what computation is needed, in what order, over what data.
* It **never speaks the IR and never speaks the ABI**. It does not produce NOVA IR, does not reference the NOVA ABI v0, and has no knowledge of the internal representation.
* It produces, at most, an expression of intent that an Agent Host can turn into a Structured Request.
* It is not a dependency of any NOVA component. No NOVA component consults a model to make a semantic decision.

### (B) Agent Host — outside NOVA

The Agent Host hosts the model, manages tool calls, and mediates between the model and NOVA.

Its responsibilities are:

* **Hosting the model** — loading, running and supervising the AI Model.
* **Managing tool calls** — deciding which NOVA capability to invoke and with what arguments.
* **Translating model output into Structured Requests** — this is the translation layer, and it is the *only* place where model output becomes a request. The Structured Request is a typed, versioned document conforming to `nova.request/1`; the translation is what makes it well-formed.
* **Enforcing permissions and quotas** — including the capability grants that ADR-0022 requires for the low tier of the agent interface.
* **Managing the session** — session lifecycle, and the session-scoped state described in ADR-0018 and in `nova.session/1`.
* **Presenting results and errors back to the model** — turning `nova.request.result/1`, `nova.error/1` and the `nova.events/1` stream into a form the model can consume.

The Agent Host is where the model's intent meets NOVA's guarantees. NOVA guarantees what it accepts; the Agent Host guarantees that what it forwards was actually intended.

### (C) NOVA — inside the project

NOVA owns:

* **Validation** — of Structured Requests against the request schema, the type lattice (ADR-0021) and the effect and capability model (`nova.capabilities/1`).
* **IR construction** — lowering a validated request into a well-typed NOVA IR module (ADR-0013, ADR-0019).
* **Optimisation** — the Optimizer pass pipeline.
* **Execution** — the Runtime, and the memory, tensor, inference, training, quantisation and dataset engines, under the NOVA ABI v0.
* **Structured results** — `nova.request.result/1`, `nova.error/1` with codes in the `NOVA0xxx`–`NOVA8xxx` space, and the `nova.events/1` stream.

NOVA does **not** necessarily contain an LLM or an agent host. They may be shipped as optional, separable components — but they are not part of NOVA, and NOVA's core is fully usable with no model present.

### Boundary summary

| Role | Inside NOVA? | Speaks the IR/ABI? | Owns session and permissions? |
|---|---|---|---|
| (A) AI Model (LLM) | No | No | No |
| (B) Agent Host | No | No | Yes |
| (C) NOVA | Yes | Yes | No — it enforces capabilities, it does not issue grants |

The last column matters. NOVA *enforces* the capability manifest that travels with a submission; the Agent Host *issues* the grant and manages the session. Both halves are required for the guarantee to mean anything, and neither substitutes for the other.

### What the separation buys

* The core is usable, testable and deployable with no model present — which is what makes the verification stack of ADR-0025 possible without a probabilistic component in the loop.
* The AI Model can be replaced, upgraded or omitted without touching NOVA.
* A request's validity is decided by deterministic rules, never by a model.
* The AI Model's presence in the loop is observable: it appears at the edges of the interface, in the Agent Host, and nowhere in the semantic layer.

## 3. Alternatives considered

* **Embedding an LLM inside NOVA.** Rejected: it breaks independence, forces a model dependency into the core, and confuses the compute system with the model. It would also make the verification stack of ADR-0025 impossible in its intended form, since a model in the acceptance path would make acceptance non-deterministic.
* **Leaving the translation layer undefined.** Rejected: the request contract would be ambiguous. If it is not specified who converts model output into a Structured Request, then the request schema has no well-defined producer, error attribution between the host and NOVA becomes impossible, and the contract's guarantees cannot be stated.
* **The AI Model inside the Agent Host, with NOVA unaware of both.** Rejected: it is close to the decision, but it under-specifies the case where a host wants NOVA to validate a request it constructed itself. NOVA's validation is valuable exactly when it is applied to requests whose provenance is uncertain, including requests produced by a host that is itself driven by a model.
* **The Agent Host inside NOVA.** Rejected: it would put session management, permission issuance and model hosting into the compute system, giving NOVA a dependency on a model runtime and a mandate to hold model weights in a system designed for tight memory budgets.
* **A third boundary role — a "planner" inside NOVA that decides what to compute.** Rejected: this is a semantic decision made inside the system, which `PROJECT_SPEC.md` §9 (X2) forbids and which would make the Compiler's behaviour depend on a probabilistic component.
* **NOVA depending on the AI Model only in tooling, not in the core.** Rejected: any dependency, however soft, makes the "usable with no model present" property conditional and complicates reproducible builds.

## 4. Rationale

The separation is a statement about where *authority* lies, not about where code runs.

NOVA's value proposition to an agent is that a Structured Request is checkable: it either conforms to the schema, the type lattice, the effect system and the budget model, or it is rejected with a precise diagnostic. That proposition is only credible if the component performing the checking is deterministic and independent of the component that produced the request. Putting the model inside NOVA would make the checker and the requester the same system, and every guarantee would become conditional on the model's behaviour.

The corollary is that someone must own the translation. The Agent Host is that role, and specifying it explicitly resolves several practical problems at once: error attribution is clear (a malformed request is the host's translation fault; a rejected-but-well-formed request is NOVA's verdict); permissions have an owner (the host issues grants, NOVA enforces them); and the session has a lifecycle owner (the host), which is what makes ADR-0018's session model and ADR-0022's capability-gated low tier implementable.

The separation also keeps NOVA's resource profile honest. NOVA targets hardware profiles from HP-TINY upwards, on RAM-constrained devices. A model in the loop consumes the same RAM that the weights, the KV cache and the activation budget need. Keeping the model outside means the compute system's memory budget is entirely its own, and the project's stated independence goal (`PROJECT_SPEC.md` §3, G4) is preserved in a form that can be checked.

Finally, the separation is what makes the AI-Native framing coherent rather than decorative. NOVA is not a language that happens to be usable by AI; it is a compute system whose interface is designed for an AI caller, with the model deliberately placed outside the trust boundary and the trust boundary made explicit by the type, effect and capability systems.

## 5. Consequences

### 5.1 Positive

* The NOVA core is fully usable with no model present, which makes deterministic testing of the whole stack possible.
* A model can be substituted, upgraded, or omitted without modifying NOVA.
* Validation verdicts are deterministic and reproducible, independent of the model's behaviour.
* The AI Model's role is confined to the edges of the interface, where it can be observed and where its influence is auditable.
* Capability enforcement has a clear issuer (the Agent Host) and a clear enforcer (NOVA), with no overlap.
* The memory budget of the compute system is not shared with a model runtime, which matters on the small-RAM hardware profiles.

### 5.2 Costs and negative effects

* The project does not ship a single turnkey "model talks to NOVA" product as a core component; that has to be assembled from the optional, separable components, and the assembly guidance becomes a deliverable in its own right.
* The Structured Request schema is now a contract *between two independently specified systems*, which means both sides need conformance tests and both need version-pinning discipline.
* The translation layer is a place where model-specific quirks can leak into request shape; keeping it outside NOVA makes it visible and reviewable, but it also makes it somebody's responsibility.
* NOVA cannot offer "suggested" or "auto-repaired" requests as a core feature, because that would require a model inside the acceptance path.
* Error reporting must distinguish host-side translation failures from NOVA-side validation failures, which requires an error-attribution convention across the boundary.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| A model or host becomes a de facto dependency of the core through a convenience path. | `PROJECT_SPEC.md` §9 (X2) forbids model-dependent semantic decisions in the compiler; the boundary is checked by a dependency audit of the core's build graph. |
| The translation layer produces requests that are formally valid but semantically not what was intended. | NOVA cannot detect this and does not claim to; the mitigation is the Agent Host's own review and the human-inspectable canonical rendering of ADR-0024, which makes the submitted request reviewable. |
| The host becomes a monolithic component that accumulates too much responsibility. | The role is defined by responsibility, not by a single implementation; session management, permission issuance and translation are separable concerns and may be implemented separately. |
| The boundary blurs when an optional component is bundled as if it were core. | The optional components ship as optional and separable; the packaging must not make a model present by default, and the "usable with no model present" property is asserted by a test that runs the core with no model component installed. |
| Protocol evolution between the host and NOVA desynchronises. | Schema ids are versioned (`nova.request/1`, `nova.session/1`, `nova.events/1`, `nova.error/1`, `nova.request.result/1`, `nova.capabilities/1`) and pinned by both sides; a mismatch is a diagnostic, not a silent behaviour change. |

## 6. Compliance check

* **Dependency check:** the NOVA core's build graph must contain no AI-model dependency. Verify by inspecting the core workspace manifest for model-runtime dependencies and by running the core build in an environment with no model component present. The constraint is stated at `PROJECT_SPEC.md` §9 (X2).
* **Structural check:** no NOVA component may produce or consume IR on behalf of a model. Verify with `grep -rn "model\|llm\|host" spec/` against the boundary table in §2 — the three roles must be named with their boundaries, and no component description may assign IR-production or session-issuance duties to NOVA.
* **Interface check:** `grep -rn "nova.request/1\|nova.request.result/1\|nova.error/1\|nova.events/1\|nova.session/1\|nova.capabilities/1" spec/` — the six schema ids must be the only cross-boundary contracts, and the request schema must be identified as produced by the Agent Host and consumed by NOVA.
* **Textual check:** the AI-Native framing must not reintroduce an embedded model. Verify by grepping the specification set for statements that NOVA embeds or requires an LLM: `grep -rni "embedded llm\|built-in model" spec/ ARCHITECTURE.md` — each hit must be a denial of that property, not an assertion of it.
* **Future test suite:** `tests/boundary/core_without_model.rs` — builds and runs the core's acceptance path with no model or host component present, asserting that request validation, lowering, execution and structured results all function.
* **Future test suite:** `tests/boundary/schema_pinning.rs` — asserts that a host and NOVA built against different schema versions produce a version-mismatch diagnostic rather than a silent success.

## 7. Status notes

Approved (معتمد بالكامل) by directive of the project lead dated 2026-11-13, on the AI integration responsibilities. The approval covers the separation itself, the three role definitions, and the statement that NOVA does not embed an LLM or an agent host and remains usable with no model present.

The approval does not extend to the mechanics of the Agent Host, to the session model (still open under ADR-0018), or to the transport and discovery protocol of the Agent Interface (partially settled by ADR-0015). Those remain subject to their own decisions. ADR-0022 builds directly on the role split, since capability-granting belongs to the Agent Host while capability enforcement belongs to NOVA.
