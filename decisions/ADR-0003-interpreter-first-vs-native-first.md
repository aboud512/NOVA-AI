# ADR-0003 — Interpreter-first versus native-first compiler pipeline

| Field | Value |
|---|---|
| **ID** | ADR-0003 |
| **Status** | Cancelled (ملغى) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Superseded by ADR-0016 after the AI-Native pivot (2026-11-13); the question itself no longer applies. |
| **Scope** | Whether the NOVA compiler pipeline should ship a bytecode virtual machine first or a native backend first — a question this ADR retains only as history. |
| **Related** | ADR-0001, ADR-0002, ADR-0016 · `COMPILER_SPEC.md`, `NOVA_IR_SPEC.md`, `NOVA_GRAPH_EXECUTION_MODEL.md`, `BENCHMARK_PLAN.md` |

## 1. Context

In the founding brief, the project was framed as a programming language with a conventional toolchain, and one structural question was flagged for a decision: in which order should the execution back ends be built?

The two candidate shapes were:

| Option | Shape |
|---|---|
| **Interpreter-first** | Build a bytecode compiler and a bytecode virtual machine first, treat the VM as the primary shipping execution path, and add a native backend later as an optimisation. |
| **Native-first** | Build a native backend first, treat the VM (if any) as a debugging or portability aid. |

The framing was reasonable for a conventional language project. Under the AI-Native direction it is not, because the decisive facts changed:

1. **The IR, not the back end, is the centre of the system.** NOVA IR (NIR) is the internal central representation: a typed, non-Turing-complete dataflow graph produced by validating and lowering a Structured Request and stored in `.nir` files.
2. **The pipeline is now fixed by ADR-0016:** Structured Request → IR → optimizer → (semantic reference interpreter | native kernels).
3. **The Semantic Reference is a verification oracle, not a product path.** Its role is differential testing against the native path — a reference interpreter over NIR that provides a differential-testing oracle, and explicitly **not** an absolute correctness guarantee.

## 2. Decision

**This ADR is cancelled and retained for history only.** The underlying question is void.

The pipeline that replaces it is:

```
Structured Request  (typed, versioned request contract)
        │  validate + lower
        ▼
NOVA IR (NIR)  — typed, non-Turing-complete dataflow graph  →  .nir
        │  optimize
        ▼
optimized NIR
        ├──────────────────────────────┬─────────────────────────────┐
        ▼                              ▼                             │
Semantic Reference interpreter      Native code generator → kernels  │
(verification oracle)              (SSE2 / AVX2 (FMA) tiers, …)      │
        └────────────── differential comparison ─────────────────────┘
```

Two properties follow, and they are the reason the original question no longer applies:

* **There is no bytecode artefact.** The original "interpreter-first" option presupposed a bytecode format as a first-class shipping artefact — a compiled `.nvo`-style bytecode program plus a VM to run it. The pipeline no longer has that stage: the IR is consumed directly by the Semantic Reference and by the native code generator.
* **There is no "first back end" to choose.** The Semantic Reference and the native path are *sibling* consumers of the same optimized IR, and the native path is the one that serves execution. Calling the Semantic Reference a "product path" would misstate its role: it exists so that the native path can be checked.

## 3. Alternatives considered

| Original option | Final status | Reason |
|---|---|---|
| **Interpreter-first** (bytecode compiler + VM as the primary shipping path, native backend later) | **Cancelled** | The bytecode stage is not part of the pipeline. A separate shipping execution target would add a format to version, a loader to maintain, and a second set of semantic risks, in exchange for portability that the native path does not currently need — and which the execution tiers (Scalar (reference), SSE2, AVX2 (FMA), AVX-512 (optional future), NEON (future)) already address at the kernel level. |
| **Native-first** (native backend as the primary path, VM as an aid) | **Cancelled as a decision** | The substance survives — the native path is the execution path — but it no longer describes a choice between two shippable alternatives, so it cannot remain a live decision. The live statement of the pipeline is ADR-0016. |

Both original options are recorded here so that the history of the question is legible, and so that a reader encountering the "interpreter versus native" framing in earlier drafts can find the answer.

## 4. Rationale

* **A cancelled decision is a real outcome.** The framing question assumed a product split that the AI-Native direction removed. Keeping a live ADR for it would imply an open choice that no longer exists.
* **The pivot changed the object of the decision.** What mattered in the original framing was *which target to ship first*. What matters now is *which representation is central* — and that is settled by ADR-0016.
* **History prevents re-litigation.** Agents working from older documents will encounter the interpreter/native framing. This record answers it directly, with a pointer to the ADR that replaced it.

## 5. Consequences

### 5.1 Positive

* The pipeline has a single description (ADR-0016), and no orphaned references to a bytecode VM remain in the normative documents.
* The verification story is explicit: the Semantic Reference is a differential-testing oracle, not a guarantee of correctness, and its scope is not confused with a shipping target.
* Implementation effort is not spent on a bytecode format, a bytecode loader, or a bytecode ABI.

### 5.2 Costs and negative effects

* Portability is now carried by the native code generator and the execution tiers rather than by an architecture-neutral bytecode; each new target means a new backend. This is a deliberate trade, not a free win.
* The absence of a bytecode artefact removes one convenient debugging surface; debugging must rely on the Semantic Reference, structured diagnostics, and the IR dump instead.
* Older documents and issue threads that reference "the VM" or "the bytecode" become ambiguous and require cross-referencing against this record.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| A later contributor reintroduces a bytecode VM as "just a debugging aid" | The status notes of this ADR are explicit: a bytecode VM is not a separate shipping target. Any proposal to add one requires a new ADR with its own scope. |
| The Semantic Reference is mistaken for the reference implementation of NOVA (i.e. for a runtime target) | The Semantic Reference is described in `NOVA_IR_SPEC.md` and the graph execution model as a differential-testing oracle; documentation must use that wording consistently. |
| "The native path is the only path" is read as "the native path is verified" | Verification is differential against the Semantic Reference; a differential corpus is required, and no single path is self-evidently correct. |

## 6. Compliance check

Verification is by inspection of the normative documents. No result is claimed here.

1. **Pipeline shape:** `grep -n 'Structured Request' ADR-0016` (the superseding ADR) must locate the Structured Request → IR → optimizer → (Semantic Reference | native) pipeline, and the pipeline in this ADR must match it exactly.
2. **No bytecode shipping target:** the compiler specification must not define a bytecode format as a deliverable. `grep -n 'bytecode' COMPILER_SPEC.md` should locate only statements that a bytecode VM is *not* a target, or nothing at all.
3. **Semantic Reference wording:** `grep -n 'Semantic Reference' NOVA_IR_SPEC.md NOVA_GRAPH_EXECUTION_MODEL.md` must locate statements that describe it as a differential-testing oracle and explicitly not an absolute correctness guarantee.
4. **Cross-reference integrity:** `grep -rn 'ADR-0003' .` must show only references that mark this ADR as cancelled or historical; any document that presents it as a live decision is non-compliant.
5. **Future checks (not yet performed):** the differential corpus suite (`tests/differential/`) must compare Semantic Reference execution against native execution, and no suite may exist that executes a bytecode VM.

## 7. Status notes

**Cancelled — do not implement a bytecode VM as a separate shipping target.**

The question is retained for history only. The decision that replaces it is ADR-0016. No part of the pipeline, the artifact list, the format set (`.nv`, `.nvo`, `.nir`, `.nvm`, `.nvt`, `.nvd`, `.nvc`), or the versioned schemas is to be changed on the basis of this record; if a future proposal requires a bytecode stage, it must be raised as a new ADR that explicitly supersedes this one.
