# ADR-0012 — Pivot to an AI-Native Computing System

| Field | Value |
|---|---|
| **ID** | ADR-0012 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Pivot directive from the project lead (2026-11-13) and the resulting architecture review. |
| **Scope** | NOVA AI is an AI-Native Computing System; the agent interface is primary and the textual language is an optional surface. |
| **Related** | ADR-0013, ADR-0014, ADR-0015, ADR-0016, ADR-0017, ADR-0019, ADR-0020 · `PROJECT_SPEC.md` §1 · `ARCHITECTURE.md` |

## 1. Context

NOVA AI was founded as a programming language project: the founding documents in
`PROJECT_SPEC.md` §1 and `README.md` §2 describe an AI-first programming language (NOVA) plus
an independent neural-compute stack. Under that framing, the *language* is the product, the
compiler and runtime exist to compile and run it, and an AI agent is a first-class consumer of
the syntax but not the centre of the design.

That framing carries a structural cost. Every artefact the agent must produce or repair — a
source file in a textual grammar with a lexical structure, a module system, an ownership
discipline, an effect discipline — is a tax paid on the agent's side of the interface. The
agent pays the full syntax cost of the language on every request it composes, and the shape of
the public interface stays human-shaped: humans read code, so the code is shaped for reading.
Machine consumers are, in effect, given a human interface with a JSON veneer.

The alternative framing was raised and reviewed: NOVA AI is not a language that happens to have
an agent API, but an **AI-Native Computing System** — a system whose primary interface surface
is organised and structured for AI agents, and whose textual programming language is one
optional surface among several.

This ADR records that pivot, and the constraints it places on the rest of the project. It does
not describe what the agent interface contains (ADR-0015), how the internal representation is
organised (ADR-0013, ADR-0019), or how the language is treated (ADR-0014); it is the parent
decision that those follow from.

## 2. Decision

1. **NOVA AI is an AI-Native Computing System.** It is not primarily a programming language,
   and the project name, the roadmap and the documentation must stop presenting it as one.

2. **The NOVA Agent Interface is the primary way to use NOVA.** It is the public interface
   surface for AI agents: session lifecycle, capability discovery, request submission,
   cancellation, event streaming, capability grants and revocation, and structured error
   reporting. An agent that never touches the textual language is a first-class user of NOVA
   AI, not a degraded one.

3. **The textual programming language becomes an optional surface.** It is retained for
   debugging, testing, and expressing expectations — writing a human-readable statement of
   what should happen, so that intent can be captured as a fixture or an assertion rather than
   only as an opaque request. Its grammar, tooling and ecosystem are not on the critical path
   for the system's primary use.

4. **The compiler, the IR and the runtime are retained and become the internal core.** The
   pivot changes what NOVA AI *is*; it does not discard the machinery that already has a
   coherent design. The internal core is owned by the project and remains project-owned:
   Compiler, Optimizer, Native Code Generator, Runtime, and the Memory, Tensor, Inference,
   Training, Quantization and Dataset engines, Model Storage, the Security Model and the
   Benchmark Engine.

5. **The IR is promoted from an intermediate artefact to the central contract.** What
   Structured Requests lower into, what the Optimizer rewrites, what the Runtime executes and
   what the `.nir` container stores is the one canonical internal representation. This is
   developed in ADR-0013.

6. **The AI Model (LLM) and the Agent Host are outside NOVA.** NOVA does not embed an LLM and
   does not embed an agent host. NOVA is the system those external components drive; the
   boundary is a security boundary and a dependency boundary, not a missing feature.

7. **Vision invariants.** The pivot does not alter the project's long-term direction. The
   following remain the invariants that any architectural change must preserve:

   * **Local model execution** — models run on the user's own machine; no hosted-inference
     dependency is introduced.
   * **From-scratch training** — the training path is a first-class objective, not an
     afterthought, and is not traded away for convenience.
   * **RAM/CPU efficiency priority** — on memory-constrained and CPU-only devices, fitting in
     memory outranks marginal speed.
   * **Old-device support** — the hardware profiles `HP-LEGACY`, `HP-SKY`, `HP-MODERN`,
     `HP-ARM` and `HP-TINY` remain in scope; the weakest supported device sets the floor.
   * **Project-owned core implementations** — the core execution path remains implemented by
     this project; external tools are references and oracles only.

8. **Documentation and naming follow the pivot.** The project-level name is NOVA AI; the
   optional textual surface is the NOVA Surface Language (ADR-0020). The "NOVA AI Computing
   Language" framing is retired as the project-level description.

## 3. Alternatives considered

| Alternative | Why rejected |
|---|---|
| Keep the language as the primary product, with an agent wrapper on top | The agent pays the full syntax cost on every composed request, and the interface stays human-shaped. The wrapper would be a façade over a design whose centre of gravity is the wrong one; the marginal value of the agent path would be limited to syntax relief, which is one of several possible reliefs. |
| Drop the textual language entirely and permanently | Loses the debugging, audit and expressiveness benefits: the ability to write a human-readable statement of expected behaviour, to hand a colleague a readable fixture, and to express tests in a form that is legible without the structured-request tooling. It also forecloses the self-hosting option described in ADR-0017. |
| Pivot to "AI framework" — wrap an existing inference or training engine | Directly violates the project-owned core invariant and the independence constraint (`PROJECT_SPEC.md` §9, X1). The project's value is in owning the memory model, the kernel path and the agent-facing contract, which a wrapper does not provide. |
| Pivot only at the interface, keeping the language's design and roadmap as the centre | A half-pivot produces two competing centres of gravity: the roadmap would still schedule grammar work as a first-class deliverable while the system is actually consumed through the agent interface. The optional status of the language must be reflected in priority, not only in prose. |
| Make the LLM part of NOVA so the system "is" AI-native by construction | Conflates the compute system with the model that drives it. It would make the core depend on a model it is supposed to run, destroy the determinism of the semantic layer, and turn a security boundary into an internal dependency. |

## 4. Rationale

The reasoning that drove the pivot is that the interface is the product. A consumer of a
computing system interacts with it exclusively through an interface; everything behind that
interface is implementation. In the original framing, NOVA AI's interface was a textual
grammar — an excellent interface for a human author, and a burdened one for a machine author.
The pivot moves the interface to a shape that matches how the primary consumer actually
operates: composing typed, versioned requests against a discovered capability surface, and
observing structured results and events.

A pivot is expensive; the justification must be more than stylistic. Three substantive
consequences follow from it:

* **The internal core becomes load-bearing for the public contract.** If the agent interface
  is the product, then the IR — the artefact that determines what actually gets executed — must
  be first-class, inspectable and auditable. A system whose agent-facing surface cannot be
  explained to the agent cannot be debugged by the agent.
* **The optional language stops being a schedule risk.** A grammar is only cheap to specify
  while it is cheap to change; committing to one early, for a surface that is now secondary,
  converts a low-cost option into a high-cost obligation.
* **The scope of the machine is honest.** Making the language optional allows the project to
  spend its effort on the parts that the vision invariants actually name: memory behaviour,
  training capability, ownership of the core, and support for weak hardware.

The invariants in §2.7 matter because a pivot is exactly the moment at which a project can
quietly change what it is for. By writing them into the decision, any later change that
improves the agent interface at the cost of local execution, from-scratch training, memory
efficiency, old-device support or core ownership is visibly a violation of this ADR rather
than an unremarkable reprioritisation.

The separation from the LLM and the Agent Host is equally deliberate. NOVA is the instrument;
the model and the host are separate systems that use it. Embedding them would make the
system's behaviour depend on a component that is external, probabilistic, and unavailable on
many of the target devices — while simultaneously destroying the capability boundary that
makes the agent interface safe to expose.

## 5. Consequences

### 5.1 Positive

* The interface is designed for its actual primary consumer, which removes avoidable work from
  the agent's request-composition path.
* The IR becomes the central, auditable contract, giving both agents and humans a way to see
  what was actually built — the property that makes a structured system trustworthy.
* The project can prioritise the engine, memory and kernel work that the vision invariants
  name, rather than grammar and tooling work for a secondary surface.
* The internal core is preserved and strengthened rather than discarded, so the existing
  architecture work (compiler stages, engines, formats, hardware profiles) remains valid.
* Keeping the textual surface optional preserves the debugging and expressiveness benefits
  without making them a dependency of the primary path.

### 5.2 Costs and negative effects

* Existing Phase 0 framing must be revised across documents; "AI-first programming language"
  descriptions become inaccurate and create a maintenance burden until updated.
* Two interfaces must be maintained for some period: the agent interface (primary) and the
  optional textual surface. Divergence between them is a maintenance cost and a source of
  inconsistent semantics if not carefully controlled.
* Dropping the language to "optional" risks under-investing in it, which then makes it useless
  where it matters most — debugging and expressing expectations. The optional surface must be
  funded, not abandoned.
* Some stakeholders and users expect a language. The project will be perceived as having
  changed its product, and some interest will not follow the pivot.
* The agent interface carries the burden of being a *good* interface instead of a thin
  wrapper: versioning, discovery, error semantics and event models all become first-class
  engineering work with no human-readable syntax to paper over gaps.
* Internal and external expectations about priorities must be re-baselined; work that was
  scheduled as critical (grammar, formatter, language tooling) becomes deferrable, and that
  reallocation carries its own disruption cost.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| The optional language is never funded and the debugging path is lost. | The optional surface has named purposes — debugging, assertions, human-readable expected outputs, regression fixtures — and each phase gate that depends on it must justify the investment explicitly. |
| The agent interface turns into a bag of ad hoc RPC methods. | The interface is designed as a small set of coherent capabilities (ADR-0015), with a normative discovery mechanism and versioned schemas (`nova.capabilities/1`, `nova.request/1`, `nova.request.result/1`, `nova.error/1`, `nova.events/1`, `nova.session/1`). |
| Two interfaces drift semantically. | Both must lower into the same IR through the same validation path; a divergence is a compiler-level defect, observable by differential testing against the Semantic Reference. |
| The pivot is read as "the engine work is now optional". | The vision invariants (§2.7) and the project-owned core list (§2.4) are binding and restated in the roadmap. |
| The embedded-LLM reading reappears in future proposals. | §2.6 fixes the boundary: the AI Model and the Agent Host are external; NOVA embeds neither. Any proposal to change this requires a superseding ADR. |
| Capability claims are made through the new interface without measurement. | ADR-0011 applies unchanged: a capability requires a recorded benchmark and a run id, and research targets remain unproven targets. |

## 6. Compliance check

Verification is a document-level inspection, executed as the following checks (procedures to be
run, not recorded outcomes):

1. **No language-first framing remains in project-level documents.** Scan the top-level
   documents and README for the retired framing.
   Procedure: `grep -rniE "AI-first programming language|programming language whose primary user|NOVA AI Computing Language" --include="*.md" .`
   Each hit must be either replaced or explicitly marked as historical.
2. **The agent interface is described as the primary surface.** Confirm that the agent
   interface and the Structured Request appear before the textual language in the project's
   document map and that the language is marked optional.
   Procedure: inspect `README.md` §3 and §5 and `PROJECT_SPEC.md` §1.
3. **IR is treated as the central contract.** Confirm that the lowering path
   Structured Request → NOVA IR → Optimizer/Runtime is stated normatively.
   Procedure: inspect ADR-0013 and the IR schema document `spec/ir/nir-format.md`; confirm
   the `.nir` container and magic bytes `NIR\x01` are described as the serialised form of the
   central representation.
4. **The LLM/agent-host boundary is respected.** Confirm no component in the architecture
   depends on an embedded model or agent host.
   Procedure: `grep -rniE "embed(ding|ded)? (an |the )?(LLM|language model|agent host)" --include="*.md" .`
   and inspect the dependency rule in `ARCHITECTURE.md` §2.
5. **The optional surface remains optional in the roadmap.** Confirm the surface language is
   not a prerequisite of any agent-interface phase gate.
   Procedure: inspect the phase dependency tables in `ROADMAP.md` for dependencies on the
   grammar artefact `spec/grammar/nova.ebnf`.
6. **Vision invariants are traceable.** Confirm each invariant of §2.7 maps to at least one
   spec section and one measurable gate.
   Procedure: cross-check `PROJECT_SPEC.md` §3 goals against the gate tables in `ROADMAP.md`.

## 7. Status notes

* **Approved in full.** The pivot directive from the project lead (2026-11-13) and the
  resulting architecture review are the approval evidence.
* **Scope of the change.** This ADR changes the product framing and the priority order of the
  project. It does not by itself change any specification; each affected specification must be
  revised to match, and the revision must land with the change it describes.
* **Supersession.** Where the pre-pivot documents describe NOVA AI primarily as a programming
  language, those descriptions are superseded by this ADR and must be updated in the same
  change set. Prior ADRs that remain valid (notably ADR-0001 through ADR-0010) continue to
  apply, reinterpreted against the agent-first framing.
* **Downstream decisions.** This ADR is the parent of ADR-0013 (IR as central contract),
  ADR-0014 (optional surface language), ADR-0015 (agent interface transport and discovery),
  ADR-0016 (phased native codegen), ADR-0017 (self-hosting decomposition), ADR-0019 (bounded
  non-Turing-complete IR) and ADR-0020 (naming).
* **Not decided here.** The transport and discovery details of the agent interface, the IR
  schema, the session isolation model and the numeric phase gates are decided in their own
  ADRs and remain subject to their own ratification.
* **Evidence discipline.** Nothing in this ADR asserts a measured capability. The pivot is an
  architectural decision, and its consequences are to be measured under ADR-0011.
