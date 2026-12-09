# ADR-0030 — Capability catalogue replaces the file-based module system

| Field | Value |
|---|---|
| **ID** | ADR-0030 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Ratified by the project lead, session of 2026-11-13, by transcription of the session brief (see decisions/README.md §Change log). |
| **Scope** | The unit of organisation for NOVA's capabilities and how libraries reach consumers: a versioned capability catalogue replaces the file-based module system, which survives only as an optional internal detail. |
| **Related** | ADR-0001, ADR-0012, ADR-0013, ADR-0015, ADR-0018, ADR-0021, ADR-0022, ADR-0024, ADR-0029 · **Supersedes: ADR-0008** · `AGENT_CAPABILITY_DISCOVERY_SPEC.md`, `NOVA_AGENT_INTERFACE_SPEC.md`, `SECURITY_MODEL.md` |

## 1. Context

ADR-0008 recorded the founding brief's answer to "how are NOVA programs organised into modules, and how are libraries distributed": file-based modules, explicit imports, static linking, a `nova_std` written in NOVA, and no package registry. It also recorded, without deciding, the direction that replaces it — a **Capability Catalog** — and left three positions open for Phase 1–3 to settle.

That question was open when Phase 0 closed, and the AI-Native pivot is what made it unavoidable rather than academic. NOVA AI is now an **AI-Native Computing System** whose primary consumer is an AI agent (ADR-0012). The agent's question is not "which file do I import" but "**which capability namespace exists, what does it provide, and what does it require me to hold?**" A file-based module graph answers that question only indirectly: the agent must read and interpret source to discover what exists.

Three decisions settled between Phase 0 and now make the catalogue the only workable unit:

* **ADR-0013** made the NOVA IR the central representation and the single route to execution, so a client may read an IR module but never author one. The unit an agent *names* cannot be a source file the agent writes.
* **ADR-0015** made the NOVA Agent Interface the public surface, with **discovery normative** — the catalogue is not documentation, it is the interface.
* **ADR-0022** settled the two-tier agent API on the same floor: both tiers consume the same lattice, the same effect and capability model, and the same budgets.

The alternative — keeping the file-based module model as the primary abstraction — would also have required the discovery surface to be generated from source files rather than published as a document, which reintroduces exactly the "read the source to learn what exists" burden the pivot removed.

ADR-0008 explicitly required that this settlement "be recorded as a new ADR (or as an explicit amendment to this one) rather than as an undocumented design change". This record is that ADR. ADR-0008 is retained, with its status unchanged, and marked as superseded.

## 2. Decision

**The capability catalogue replaces the file-based module system as the unit of organisation for NOVA's capabilities.**

1. **The catalogue is a set of named, versioned capability namespaces.** Each namespace is a machine-described scope of capability, named with a dotted identifier and carrying its own version independent of the toolchain and of every other namespace. The v1 namespace set is:

   | Namespace | Scope |
   |---|---|
   | `nova.tensor` | Tensor types, shapes, the operation catalogue, the execution tiers |
   | `nova.inference` | Model loading, prefill and decode, sampling, KV-cache behaviour |
   | `nova.memory` | Budgets, reservations, arenas, pools, paged regions, pressure management |
   | `nova.training` | Autodiff, optimisers, the training loop, checkpointing and resume |
   | `nova.dataset` | Streaming shards, batching, shuffling, the data cursor |
   | `nova.tokenizer` | Tokenisation, the `.nvt` format |
   | `nova.model` | The `.nvm` container, architecture descriptors, artefact references |
   | `nova.quant` | Quantisation schemes, calibration, accuracy evaluation |
   | `nova.runtime` | Sessions, capability grants, budgets, cancellation, events |

   The set is **open**: adding a namespace is a catalogue change with a version bump, and a new family of *operations* requires an ADR (the rule already fixed for the IR operation catalogue in `NOVA_IR_SPEC.md` §6).

2. **Each namespace is described by a machine-readable document, not by prose.** A namespace publishes the types it provides, the operations it offers, the effects those operations require, the capabilities a caller must hold, and its preconditions. The description is published through the discovery surface of the NOVA Agent Interface under the schema id `nova.capabilities/1` (ADR-0015, `AGENT_CAPABILITY_DISCOVERY_SPEC.md`). An agent cannot bind to prose; it binds to a schema-versioned document.

3. **Discovery is the mechanism of binding.** A caller enumerates namespaces and their descriptions through the discovery surface before composing a request. The **capability-first rule** holds: a client may use only an operation, type or constraint that appears in the capability document it received; anything else is rejected with `NOVA1001` / `NOVA1004` and never silently substituted. A Structured Request declares the capabilities it needs; the validator compares that declaration against the session's grants and denies what is not granted, by name, before any work begins.

4. **Files are an optional internal detail.** The catalogue is the abstraction that the public surface exposes. Whether an implementation lays a namespace down as source files, as a compiled artefact, or as a set of built-in services is **not part of the public contract** and is not discoverable. A file-based layout may exist underneath; it is an implementation choice, it is optional, and it creates no obligation on any other implementation or on any caller. Human-readable source organisation, for the optional NOVA Surface Language (ADR-0014) and for human review of the project itself, is unaffected by this decision.

5. **Grants are per session and per namespace.** A namespace's capabilities are granted to a session explicitly, scoped, revocable, and auditable, consistent with `SECURITY_MODEL.md` §4 and the session model of ADR-0018. A grant is issued by the Agent Host (ADR-0026); NOVA never issues one. A caller binds to the capabilities it holds, and the binding is validated before execution.

6. **No package registry and no network resolution in v1.** Libraries reach consumers by being **present locally** — as source, as a built artefact, or as part of the implementation — and are pinned by version and checksum and recorded in the dependency manifest, per ADR-0010 §2.2. There is no central index, no network resolution step, and no dependency whose availability depends on the state of a remote service.

7. **The dependency closure stays closed and statically known.** A request's capability set is knowable before it runs, because the closure is fixed rather than resolved at execution time. This property is inherited from the original ADR-0008 proposal and is retained unchanged.

8. **`nova_std` remains a goal, not a mechanism.** Writing the standard library in NOVA wherever the language is expressive enough remains desirable (ADR-0002's scoping of Rust to the toolchain and the runtime core). It is **not** a reason to reintroduce a module system as the public unit of organisation, and it does not affect this decision.

## 3. Alternatives considered

| Alternative | Outcome | Reason |
|---|---|---|
| **Keep file modules as the primary abstraction** | Rejected as primary | An agent must read and interpret source to discover what exists, which is precisely the burden the AI-Native pivot removed. The public surface would be generated from source rather than published as a document, and the capability-first rule could not be enforced against a published catalogue. |
| **A package registry with network resolution** | Rejected | Contradicts the independence goal, adds a supply-chain surface to a security model built on explicit capability grants, and makes a build depend on the state of a network service — an unacceptable nondeterminism for a system whose core must be deterministic. A registry is a resolution mechanism; the question before us is one of *unit of organisation*. |
| **The catalogue as the only abstraction, with no source files at all** | Not adopted as a requirement | Position 1 of ADR-0008 §2.3. The file layout is not observable through the public contract, so forbidding it internally would constrain implementation without changing what any caller or agent can see. Decision §2.4 leaves it optional. |
| **A file-based source module system existing alongside the catalogue as a visible second abstraction** | Rejected | Two visible abstractions double the documentation surface and invite drift. If files exist at all they are internal, and the catalogue is generated from or backed by them — never maintained as a second hand-written description. |
| **The catalogue as a curated description of a smaller set of capabilities, with no general mechanism** | Not adopted | Position 3 of ADR-0008 §2.3. A curated subset is acceptable as a v1 starting point but leaves the unit of organisation undefined for anything outside the curated set, which is the ambiguity this record exists to remove. |
| **Dynamic loading at runtime (`.so`-style plugins)** | Rejected | Weakens the closed-dependency-closure property that makes the capability surface knowable in advance, and introduces loader state that is hard to make deterministic and hard to audit. |
| **A flat, monolithic namespace with no namespacing** | Rejected | A flat namespace offers no unit for enumerating, binding or granting subsets of capabilities, which is what discovery and the grant model require. |

## 4. Rationale

* **The agent's primary operation is discovery, not import.** The NOVA Agent Interface is defined around sessions, discovery, submit, cancel, events and capability grants. A module system whose unit is a file does not map onto "discover what I can use"; a versioned namespace does.
* **A description must be bindable.** The security model requires that a missing capability is always a named rejection and that no operation is silently performed without its effect. That can only be checked against a published, machine-readable description — which is what the catalogue is, and what a file is not.
* **Static closure remains valuable.** Fixed dependency closure is what allows the effect surface and the capability grants of a request to be determined before execution, a precondition of the security model. The catalogue preserves it, and the registry alternative would have destroyed it.
* **Naming must be versioned independently of implementation.** A namespace description that an agent relies on has to carry its own version, exactly as the request, result, error, event and session schemas do (`nova.request/1`, `nova.request.result/1`, `nova.error/1`, `nova.events/1`, `nova.session/1`), and independently of the toolchain (ADR-0009).
* **The agent interface is already the catalogue's home.** ADR-0015 made the capability document normative and the discovery operation required. This decision does not create a new concept; it names the thing that already exists and settles how it relates to modules and libraries.
* **Deferring further would have been the expensive choice.** ADR-0008 warned that deferring risks discovering late that none of its three positions is workable. Phase 1 must publish the capability document and the validator that enforces it, so the unit of organisation had to be settled before that work began.

## 5. Consequences

### 5.1 Positive

* The agent-facing surface is discoverable without reading source, and the discovery document is the authoritative catalogue.
* Capability grants become the unit of access control, aligned with the effect system of `SECURITY_MODEL.md` §4 and the session model of ADR-0018.
* The dependency-closure and no-registry properties are preserved, so the security model and the reproducibility pillar of ADR-0025 are unaffected.
* The document set gains one clear home for "what NOVA can do", distinct from "how NOVA source is organised".
* The catalogue is versioned per namespace, so an agent can detect that its cached catalogue is stale instead of guessing (ADR-0015 §4.2, `NOVA1013`).
* Two open questions are closed with one record: the unit of organisation and the future of file modules.

### 5.2 Costs and negative effects

* A catalogue is additional machinery: a description schema, a version per namespace, a discovery surface, and a binding step that must validate requests against the published description.
* The public contract now includes namespace names and their versions, so adding or renaming a namespace is a compatibility event, not a local edit.
* Human authors lose the familiar way of organising a large source tree as a *public* concept; file layout survives only as an internal detail, and it must be documented as such to avoid the belief that it is part of the contract.
* The catalogue must be kept truthful against the implementation, or the capability-first rule degrades into a promise the system cannot keep. This is a permanent maintenance obligation, and it is the cost the "publishing limits the validator does not enforce" anti-pattern in `AGENT_CAPABILITY_DISCOVERY_SPEC.md` §6 exists to prevent.
* Versioning namespaces independently means the version bookkeeping has one more dimension than a single toolchain version would.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| The catalogue drifts from the implementation | The catalogue is generated from the same definitions the validator and the implementation use, never hand-maintained separately; a conformance test asserts that every published operation validates and that every published constraint is the one the validator enforces. |
| A published namespace is read as a promise of availability or performance | A description states what a namespace provides and requires; it claims no performance and no capability attainment. Descriptions carry no benchmark result, and any figure requires a run id (ADR-0011). |
| A caller binds to a namespace it was not granted | Binding validation rejects an ungranted capability explicitly, by name, in the `NOVA3xxx` range, before validation, lowering or any budget charge (ADR-0018 §4, ADR-0022 §2.6). |
| The absence of a registry is read as the absence of distribution | Distribution is a deployment question, not a resolution question: artefacts are present locally, pinned by version and checksum, and recorded in the manifest (ADR-0010 §2.2, §2.3). |
| File layout is mistaken for the public contract | The capability-first rule and the `nova.capabilities/1` document are the public surface; the decision states that file layout is not observable and creates no obligation. |
| A namespace is added without a decision record | Adding a namespace is a catalogue change with a version bump; adding an operation family requires an ADR, extending the rule already fixed for the IR operation catalogue. |

## 6. Compliance check

Verification is by specification inspection and by the future conformance suite. No result is claimed here.

1. **This ADR supersedes ADR-0008 visibly:** `grep -n 'ADR-0008' decisions/ADR-0030-capability-catalogue-replaces-file-based-module-system.md` must locate the supersession reference, `decisions/ADR-0008-modules-and-libraries.md` must locate its own "Superseded by ADR-0030" pointer, and both files must exist in `decisions/`.
2. **The catalogue is the discovery surface:** `AGENT_CAPABILITY_DISCOVERY_SPEC.md` must define the capability document under the schema id `nova.capabilities/1` and `NOVA_AGENT_INTERFACE_SPEC.md` must list discovery among the interface operations.
3. **Namespaces are versioned:** the capability document must carry a version per namespace, independently of the toolchain version, and the schema ids must remain `nova.*/1`.
4. **No registry is specified anywhere:** `grep -rn -i 'registry' --include="*.md" .` must locate only statements rejecting a package registry with network resolution.
5. **The capability-first rule is enforced, not merely stated:** the validator must reject an operation absent from the published catalogue, and the conformance suite must assert that every published operation validates and that every published constraint is the constraint the validator enforces.
6. **Future checks (not yet performed):** a binding-validation suite exercising grant, denial and partial-grant cases per namespace, and a consistency check comparing the published catalogue against the implementation's own definitions.

## 7. Status notes

* **Approved.** The capability catalogue replaces the file-based module system as the unit of organisation. Ratified by the project lead in the session of 2026-11-13.
* **Supersedes ADR-0008.** The three positions ADR-0008 left open are settled: the catalogue is the abstraction the public surface exposes; source files, if they exist, are an optional internal detail (§2.4); and no package registry or network resolution exists in v1 (§2.6). ADR-0008 is retained with its status unchanged and marked as superseded.
* **What this decision does not assert.** It does not assert that any namespace, description, discovery endpoint or binding mechanism is implemented. It asserts a unit of organisation and the properties that follow from it.
* **Evidence discipline.** This ADR makes no performance or capability claim. The namespace set and the catalogue's shape are subject to the same evidence policy as the rest of the project (ADR-0011): a description states what a namespace provides and requires, never that a target has been reached.
* **Interaction with the rest of the record.** ADR-0013 remains the central representation and the single route to execution; ADR-0015 remains partially approved, with the IPC/MCP transport unratified; ADR-0018 settles the session and grant model this decision binds to; ADR-0022 settles the two-tier API that consumes the catalogue; ADR-0029 fixes the container contents that make a submission reviewable.
