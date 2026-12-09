# ADR-0008 — Module system and library distribution

| Field | Value |
|---|---|
| **ID** | ADR-0008 |
| **Status** | Needs re-evaluation (يحتاج إعادة تقييم) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | none — superseded in intent by ADR-0013 and ADR-0015; the file-based module model no longer fits an agent-facing capability catalog. Ratified by the project lead, session of 2026-11-13, by transcription of the session brief (see decisions/README.md §Change log). Superseded by ADR-0030. |
| **Scope** | How NOVA code units are organised and how libraries reach consumers — the original file-based module model, and the capability-catalog direction that replaces it. |
| **Related** | ADR-0001, ADR-0012, ADR-0013, ADR-0015 · **Superseded by ADR-0030** · `SURFACE_LANGUAGE_SPEC.md`, `NOVA_AGENT_INTERFACE_SPEC.md`, `AGENT_CAPABILITY_DISCOVERY_SPEC.md`, `SECURITY_MODEL.md` |

## 1. Context

The founding brief assumed a conventional language project and posed the question: how are NOVA programs organised into modules, and how are libraries distributed?

The original proposal, which this ADR records for history, was:

* **File-based modules.** Each `.nv` file is a module; modules are named by path; imports are explicit and resolved at compile time.
* **Static linking.** A program is a closed set of modules resolved at build time; there is no dynamic loading and no runtime package resolution.
* **`nova_std` written in NOVA.** The standard library is written in NOVA itself wherever the language is expressive enough.
* **No package registry.** Libraries are distributed as source or as local artifacts; there is no central index and no network resolution.

Two of these choices were made for good reasons and remain sound: **static linking** is consistent with the capability model, because a program's effect surface is known once its dependency closure is fixed; and **no registry** is consistent with the independence goal, since a registry is a supply-chain surface.

But the *unit* of organisation was chosen for a world in which a human writes NOVA source in files. Under the AI-Native direction, the primary consumer of NOVA's capabilities is an agent, and the agent's problem is not "which file do I import" but "**which capability namespace exists, what does it provide, and what does it require me to hold?**" A file-based module graph answers that question indirectly, by requiring the agent to read source files to discover what exists.

The AI-Native pivot also changed what NOVA *is*: it is an AI-Native Computing System whose primary interface is the NOVA Agent Interface — the public surface for agents covering sessions, discovery, submit, cancel, events, and capability grants — with the Structured Request as the request contract and the NOVA IR (NIR) as the internal central representation.

## 2. Decision

**No final decision is recorded. The original proposal is superseded in intent, and this ADR is retained to document both the original position and the direction that replaces it.**

### 2.1 The original proposal (recorded, not in force)

File-based modules with explicit imports, static linking, a `nova_std` written in NOVA, and no package registry.

### 2.2 The replacement direction: a Capability Catalog

The direction that replaces the file-based model is a **Capability Catalog**: named, versioned, machine-described capability namespaces, discovered by agents through the discovery surface rather than by reading source files.

Sketch of the direction (not a ratified design):

| Element | Description |
|---|---|
| **Namespace** | A named capability scope such as `nova.tensor`, `nova.inference`, `nova.memory`, `nova.model`, `nova.data`, `nova.tokenizer`, each with its own version |
| **Description** | A machine-readable description of what the namespace provides: types, operations, effects required, capabilities granted, and preconditions |
| **Discovery** | Agents enumerate namespaces and their descriptions through the discovery surface of the NOVA Agent Interface, using a versioned JSON schema (`nova.capabilities/1`) |
| **Grant model** | A namespace's capabilities are granted per session; the grant is explicit and auditable, consistent with the capability model of `SECURITY_MODEL.md` |
| **Binding** | A Structured Request binds to the capabilities it needs; the bind is validated before execution and denied capabilities are reported, not silently dropped |

### 2.3 The open question

**Whether file-based source modules survive as an implementation detail of the catalog is an open question to be settled in Phase 1–3.** There are at least three coherent positions, and this ADR does not choose among them:

1. The catalog is the only abstraction; source files are an internal packaging detail invisible to agents.
2. The catalog is the agent-facing abstraction; a file-based source module system exists underneath for humans and for the optional surface language, and the catalog is generated from it.
3. The catalog is a curated description of a smaller set of capabilities, and there is no general module mechanism at all in the first version.

Position 2 is the most conservative, but it is not chosen here: choosing it now would prejudge the catalog design, and the catalog is the part that the AI-Native direction actually requires.

### 2.4 What is retained regardless

These elements of the original proposal survive the transition because they are independent of the unit of organisation:

* **Static linking / closed dependency closure** — a request's capability set is knowable in advance.
* **No package registry, no network resolution** — independence and the absence of a supply-chain surface.
* **`nova_std` written in NOVA wherever the language is expressive enough** — consistent with ADR-0002's scoping of Rust to the toolchain and the runtime core.

## 3. Alternatives considered

| Alternative | Outcome | Reason |
|---|---|---|
| **Keep file modules as the primary abstraction** | Rejected as primary | An agent must read and interpret source to discover what exists. The primary unit of NOVA's public surface is now the capability namespace, and the discovery surface must be answerable without parsing source. |
| **File modules retained as an implementation detail of the catalog** | Open (see §2.3) | Plausible and conservative; the decision depends on the catalog's shape, which is not yet settled. |
| **A package registry with network resolution** | Rejected | Contradicts the independence goal, adds a supply-chain surface to a security model built on explicit capability grants, and introduces a resolution step whose result depends on network state — an unacceptable nondeterminism for a system whose core must be deterministic. |
| **Dynamic loading at runtime (`.so`-style plugins)** | Rejected | It weakens the closed-dependency-closure property that makes the capability surface knowable, and it introduces loader state that is hard to make deterministic and hard to audit. |
| **A flat, monolithic standard library with no namespacing** | Rejected | A flat namespace does not scale to capability discovery: agents need to enumerate subsets, bind subsets, and grant subsets, and flat naming offers no unit for that. |
| **Publishing capability descriptions as documentation only (prose)** | Rejected | An agent cannot bind to prose; the description must be machine-readable and schema-versioned. |

## 4. Rationale

* **Discovery is the agent's primary operation.** The NOVA Agent Interface is defined around sessions, discovery, submit, cancel, events, and capability grants. A module system whose unit is a file does not map onto "discover what I can use".
* **Static closure remains valuable.** Fixed dependency closure is what allows the effect surface and the capability grants of a request to be determined before execution, which is a precondition for the security model.
* **A registry would undo the independence goal.** NOVA's stated value is a self-contained compute stack; a registry makes correctness depend on a network service and adds a trust anchor the project has decided not to have.
* **Naming must be versioned independently of implementation.** A namespace description that an agent relies on has to carry its own version, like the request/response schemas (`nova.request/1`, `nova.request.result/1`, `nova.error/1`, `nova.events/1`, `nova.session/1`).
* **Deferring the choice is correct, not evasive.** The catalog's shape determines whether source modules are even needed as a concept. Deciding now would either constrain the catalog or leave a dead mechanism in the design.

## 5. Consequences

### 5.1 Positive

* The agent-facing surface becomes discoverable without reading source.
* Capability grants become the unit of access control, aligned with the effect system.
* The dependency-closure and no-registry properties are preserved.
* The document set gains a clear home for "what NOVA can do", distinct from "how NOVA source is organised".

### 5.2 Costs and negative effects

* This ADR is deliberately undecided, so the module/library story remains open across phases; Phase 1–3 work that depends on it must be scheduled with that in mind.
* A capability catalog is additional machinery: a description schema, a version, a discovery endpoint, and a binding step that must validate requests against it.
* If file modules survive as an implementation detail, two abstractions coexist and the documentation burden doubles; if they do not, human authors lose the familiar way of organising a large source tree.
* Deferring the choice risks discovering late that none of the three positions in §2.3 is workable, which would be an expensive discovery at the end of Phase 3.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| The catalog's shape is discovered too late | The catalog is part of the agent-facing interface work; it must be settled before the discovery surface is implemented, and the roadmap must place that before any work that assumes it. |
| Two parallel systems (files and namespaces) drift apart | If both survive, the catalog description must be *generated* from the source model, not hand-maintained, so that they cannot disagree; a consistency check must compare them. |
| Capability descriptions are read as a promise of availability | A description states what a namespace provides and requires; it does not claim that any performance or capability target has been met. Descriptions must not carry benchmark claims. |
| Agents attempt to bind to a namespace they were not granted | Binding validation must reject an ungranted capability explicitly, reporting it in the `nova.error/1` schema and in an error code in the `NOVA3xxx` range (effects/capabilities). |
| The absence of a registry is read as the absence of distribution | Distribution is a deployment question, not a resolution question; artifacts are copied, pinned by version and checksum, and recorded in the manifest per ADR-0010. |

## 6. Compliance check

Verification is by inspection of the normative documents. No result is claimed here.

1. **This ADR's status is visible:** `grep -n 'Needs re-evaluation' decisions/ADR-0008-modules-and-libraries.md` must locate the status, and the ADR must not contain a "Decision" section that states a ratified module model.
2. **Superseding direction is documented:** `grep -n 'ADR-0013\|ADR-0015' decisions/ADR-0008-modules-and-libraries.md` must locate the supersession references, and both referenced ADRs must exist in `decisions/`.
3. **Discovery surface is specified:** `AGENT_CAPABILITY_DISCOVERY_SPEC.md` must define the discovery operation and its schema id (`nova.capabilities/1`), and `NOVA_AGENT_INTERFACE_SPEC.md` must list discovery among the interface operations (sessions, discovery, submit, cancel, events, capability grants).
4. **No registry is specified anywhere:** `grep -rn -i 'registry' .` must locate only statements rejecting a package registry with network resolution.
5. **Future checks (not yet performed):** a binding-validation test suite that exercises grant, denial, and partial-grant cases for the capability catalog, and a consistency test that compares the catalog description against the underlying source model if both survive.

## 7. Status notes

**Needs re-evaluation.** The original file-based module model is recorded for history and is superseded in intent by ADR-0013 and ADR-0015. The file-based module model no longer fits an agent-facing capability catalog.

**Superseded by ADR-0030** ("Capability catalogue replaces the file-based module system"),
ratified by the project lead in the session of 2026-11-13. This status is retained to mark the
supersession explicitly; the open question below is settled by ADR-0030, not by this record.

The specific question left open: **whether file-based source modules survive as an implementation detail of the Capability Catalog, and which of the three positions in §2.3 is adopted.** This is to be settled in Phase 1–3, and the settlement must be recorded as a new ADR (or as an explicit amendment to this one) rather than as an undocumented design change.

Static linking, the absence of a registry, and the `nova_std`-in-NOVA goal are settled and are not re-opened by this status.
