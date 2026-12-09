# ADR-0022 — Two-tier agent API: model builder and graph API

| Field | Value |
|---|---|
| **ID** | ADR-0022 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Ratified by the project lead, session of 2026-11-13, by transcription of the session brief (see decisions/README.md §Change log). |
| **Scope** | The NOVA Agent Interface exposes a declarative model-builder tier and a low-level graph tier, both lowering to the same NOVA IR. |
| **Related** | ADR-0013, ADR-0015, ADR-0018, ADR-0021, ADR-0023, ADR-0029 · `PROJECT_SPEC.md` §5.2 (C8) · `ARCHITECTURE.md` §12 |

## 1. Context

The NOVA Agent Interface is the public interface surface for AI agents: sessions, discovery, submit, cancel, events and capability grants. Its central act is submission — an agent hands NOVA a Structured Request and receives a structured result (`nova.request.result/1`), a structured error (`nova.error/1`) and an event stream (`nova.events/1`).

The agents that will use this interface are not uniform. Two populations dominate and they want genuinely different things:

* **Ordinary agents** — those constructing a model, configuring inference or training, and asking NOVA to build and execute it. Their natural vocabulary is declarative: *a decoder-only transformer with these dimensions, this context length, this quantisation scheme, this batch size*. They do not think in dataflow graphs and should not have to.
* **Specialised agents** — those designing a custom kernel path, experimenting with an unusual fusion, or writing a graph whose shape and op sequence are not expressible declaratively. Their natural vocabulary is a low-level tensor graph.

Forcing both populations through one interface fails in one of two directions. A single flat, high-level interface blocks the specialists and stalls the research workflow; a single flat, low-level interface burdens the ordinary agents with graph construction and pushes validation errors back onto the caller — precisely the failure mode that a structured, machine-readable interface exists to prevent.

A second constraint shapes the design: the request contract is a request, not the IR. Whatever an agent submits must be validated and lowered to a well-typed NOVA IR module by project-owned components — the Compiler, the Optimizer, the Native Code Generator, the Runtime and the engines. NOVA itself embeds no AI Model and no Agent Host (ADR-0026), so the interface cannot rely on an embedded model to translate between abstraction levels on the caller's behalf.

## 2. Decision

**Proposal:** the NOVA Agent Interface exposes two tiers, differing only in the level of abstraction an agent must operate at, and identical in everything else.

**Tier 1 — Model builder (high tier, the common path).** A declarative builder that expresses:

* model architecture and its parameters,
* the tensor graph at the level of named tensors and composed operations,
* inference configuration (context length, batching, sampling parameters, paged KV settings),
* training configuration (optimiser, schedule, gradient accumulation, checkpointing),
* quantisation scheme selection from `int8_sym`, `int4_sym_g128`, `int4_affine_g64`,
* the external artefacts the computation depends on, referenced per ADR-0029.

The high tier is intended to be sufficient for the majority of submissions. An agent that can describe *what* it wants computed should not have to describe *how* it is decomposed.

**Tier 2 — Graph API (low tier).** Submission of fully-formed low-level graphs: explicit operations, explicit shapes, explicit data dependencies, explicit control regions within the bounded regions of ADR-0019. This tier exists for specialised work — custom fusion candidates, novel operator sequences, and research workflows that the declarative builder cannot yet express.

**Shared properties of both tiers.**

1. **Same target.** Both tiers lower to the same NOVA IR. A high-tier submission and an equivalent low-tier submission must produce the same IR module modulo explicitly recorded normalisation.
2. **Same validation.** Both tiers are checked against the same request schema lineage (`nova.request/1` and successor schema ids), the same type lattice (ADR-0021), the same effect and capability model (`nova.capabilities/1`) and the same resource budgets.
3. **Same budgets and accounting.** Memory budgets, thread allowances, seeds and required capabilities are declared in the same way regardless of tier, and are charged identically.
4. **Same result contract.** Both tiers return `nova.request.result/1`, raise `nova.error/1` with the same `NOVA0xxx`–`NOVA8xxx` code space, and emit the same `nova.events/1` event vocabulary.
5. **Same observability.** Both tiers produce a canonical, human-inspectable rendering (ADR-0024) and a canonical `.nir` container (ADR-0029), so a submission can be reviewed regardless of tier.
6. **Capability-gated low tier.** The low tier is available only to sessions holding the corresponding capability grant. The grant is issued by the Agent Host (ADR-0026), which owns session management and permission enforcement, and is expressed in the session's capability manifest. A low-tier submission without the grant is rejected with a `NOVA3xxx` effect/capability diagnostic at submit time — before validation, before lowering, and before any budget is charged.
7. **Discovery is tier-aware.** The discovery surface advertises the high tier always, and the low tier only to sessions holding the grant, so that an agent can determine what it may submit without attempting a forbidden submission.

**Explicitly not in scope.** The interface does not permit an agent to submit machine code, inline assembly, opaque foreign objects, or anything the type lattice and effect system cannot describe. Native code generation from agent-submitted graphs is separately constrained by ADR-0023.

## 3. Alternatives considered

* **Single flat API.** Rejected: a single API is either too high-level for specialists, who then cannot express their work, or too low-level for ordinary agents, who then must construct graphs by hand and absorb validation errors that NOVA could have prevented.
* **High tier only.** Rejected: blocks custom architectures and research workflows. It would also freeze the declarative builder's feature set as a permanent ceiling on what NOVA can be asked to compute.
* **Low tier only.** Rejected: pushes the entire burden of graph construction onto the agent, which both ordinary agents and the AI Model in ADR-0026 role (A) handle poorly — the model decides *what* to request, and should not be required to specify a dataflow graph.
* **Three or more tiers (add a scripting or command tier).** Rejected for now: each additional tier is a separate surface that must be validated, versioned, rendered canonically and documented; the marginal value did not justify the surface area, and this option remains open if usage shows a genuine third population.
* **Tier selection by content sniffing.** Rejected: the interface must not guess a tier from the shape of a submission. The tier is an explicit, declared property of the submission and is gated by an explicit grant.
* **Tier as a one-way upgrade path.** Rejected: it would privilege the high tier as the only supported end state, which conflicts with the low tier's purpose. Both tiers are first-class and permanently supported.

## 4. Rationale

The NOVA Agent Interface is the project's principal point of contact with a probabilistic caller. Two properties of that situation drive this decision.

The first is **graduated authority**. An agent that asks for a standard architecture should be able to do so in one structured call with no risk of emitting a malformed graph. An agent that asks for something unusual should be able to express it precisely. These are not different kinds of agent; they are different amounts of specification, and the interface should make the amount explicit rather than infer it.

The second is **a single semantic floor**. If the two tiers had separate validation paths, separate type rules or separate budget accounting, the guarantee that the IR of ADR-0019 is typed and non-Turing-complete would hold for one tier and be aspirational for the other. By making "same validation, same budgets, same results, same rendering" an explicit part of the decision, the interface keeps one floor under both tiers.

Capability-gating the low tier completes the picture. Low-level graph submission is the part of the interface where a hallucinated or malformed structure is most damaging, so it is the part that should carry an explicit, session-scoped, revocable grant rather than being merely discouraged. The grant is enforced by the Agent Host, which sits outside NOVA (ADR-0026), and is observable inside NOVA through the capability manifest that travels with the submission.

## 5. Consequences

### 5.1 Positive

* Ordinary agents get a short, declarative path that exercises the structured validation the interface exists to provide.
* Specialists retain full expressivity, and the research workflow is not gated on the declarative builder's roadmap.
* One semantic floor across tiers: one type lattice (ADR-0021), one capability model (`nova.capabilities/1`), one error-code space (`NOVA0xxx`–`NOVA8xxx`), one event vocabulary (`nova.events/1`), one result schema (`nova.request.result/1`).
* Capability grants give the low tier a defensible access-control story without penalising the high tier.
* Because both tiers lower to the same IR, the Optimizer, the Native Code Generator and the engines see no distinction between submissions — there is one execution path to verify.

### 5.2 Costs and negative effects

* Two surfaces means twice the schema, twice the documentation and twice the conformance work in the interface layer.
* The equivalence between tiers ("a high-tier submission and an equivalent low-tier submission produce the same IR") is a property that must be maintained and tested, and it is easy to let it drift.
* Capability grants add a session-management concern that must be modelled, revoked, audited and surfaced in discovery. ADR-0018 (session model) is a prerequisite for this.
* Two tiers risk fragmenting the ecosystem of tools and examples, so the documentation must make the high tier the obvious default.
* A gate that blocks low-tier submissions is a hard failure for an agent that believes it holds the grant; grant state must therefore be accurately reflected in discovery.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| The high tier becomes a leaky abstraction and the low tier becomes the default in practice. | Instrument and report the tier mix per session; the high tier remains the documented common path, and the low tier requires an explicit grant. |
| Tier equivalence drifts (the two tiers no longer lower to the same IR). | A conformance test that lowers one scenario through both tiers and compares the resulting IR modules modulo recorded normalisation. |
| Capability-grant state becomes stale relative to the Agent Host's decision. | Grant state is carried in the session capability manifest and re-validated at submit time; a stale manifest yields a `NOVA3xxx` diagnostic rather than an accepted submission. |
| The low tier becomes a channel for unchecked behaviour. | ADR-0023 restricts what may be lowered to native code; ADR-0024 makes every submission reviewable in canonical form. |
| The interface grows a third tier under pressure. | Any new tier requires a new ADR that states its validation path, its capability requirements and its relationship to the shared floor. |

## 6. Compliance check

* **Schema check:** the request schema family must declare both tiers and their common fields. Verify with `grep -rn "nova.request/1" spec/` — the request schema must name a tier discriminator and must not define tier-specific validation rules outside the shared lineage.
* **Capability check:** `grep -rn "nova.capabilities/1\|NOVA3" spec/` — the capability schema must name a grant covering low-tier graph submission, and the error-code space must reserve a `NOVA3xxx` code for a missing grant.
* **Documentation check:** the interface reference must document the high tier before the low tier, and must state that the low tier requires a capability grant. Verify in the interface reference section of the Agent Interface specification.
* **Future test suite:** `tests/interface/tier_equivalence.rs` — lowers one scenario through both tiers and compares the emitted IR modules modulo recorded normalisation.
* **Future test suite:** `tests/interface/low_tier_grant.rs` — submits a low-tier request without the grant and asserts rejection with a `NOVA3xxx` diagnostic and with no budget charged; repeats with the grant present.
* **Future test suite:** `tests/interface/discovery_tier_visibility.rs` — asserts the discovery surface advertises the low tier only to sessions holding the grant.
* **Negative check:** `grep -rn "asm\|machine code\|foreign object" spec/ir/` must find no construct that permits an agent to submit native or opaque code through either tier.

## 7. Status notes

Approved. This ADR records an approved design decision; it does not assert that either tier exists, that any grant mechanism is implemented, or that the two tiers have been shown to be equivalent. The interface surface described here is the NOVA Agent Interface, whose transport model and discovery protocol are partially settled by ADR-0015 and whose session model is settled by ADR-0018.

**Precondition met.** ADR-0018 settles session identity and grant lifetime, so "a session holding the corresponding capability grant" is a meaningful notion and this decision may be implemented against it. It also depends on ADR-0021 for the shared lattice and on ADR-0029 for the container contents that make a submission reviewable. If the two tiers cannot be held to a single semantic floor, this decision should be withdrawn rather than allowed to become two interfaces with two sets of guarantees.
