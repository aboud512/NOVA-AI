# ADR-0027 — Execution tiers: Scalar reference, SSE2, AVX2, and optional future AVX-512

| Field | Value |
|---|---|
| **ID** | ADR-0027 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Directive from the project lead (2026-11-13) on hardware targets. |
| **Scope** | The tier set for the native execution path: Scalar as the always-available numeric reference, SSE2 as the x86-64 baseline, AVX2 with FMA as a detected optimised path, AVX-512 optional future, NEON later. |
| **Related** | ADR-0007, ADR-0016, ADR-0023, ADR-0025, ADR-0029 · `PROJECT_SPEC.md` §4, §5.5 (T2, T3) · `ARCHITECTURE.md` §7, §13 |

## 1. Context

NOVA targets CPU-only, RAM-constrained machines across a deliberately wide hardware range. `PROJECT_SPEC.md` §4 defines five hardware profiles:

| Profile | Class | CPU | RAM | SIMD |
|---|---|---|---|---|
| `HP-LEGACY` | Old desktop/laptop | Core 2 Duo / early Core i3 | 2–4 GB | SSE2 (no AVX) |
| `HP-SKY` | Primary lab | i5-7200U (2C/4T) | 16 GB | SSE2, SSE4.2, AVX, AVX2+FMA |
| `HP-MODERN` | Modern desktop | Intel 12th+ / Zen 3+ | 16–32 GB | AVX2, AVX-512 optional |
| `HP-ARM` | ARM64 | A-series / Snapdragon | 4–8 GB | NEON |
| `HP-TINY` | Constrained | Any x86-64 | 2 GB | Any |

A single kernel path cannot serve that range. `HP-LEGACY` has SSE2 but no AVX at all; `HP-SKY` and `HP-MODERN` have AVX2 with FMA; `HP-MODERN` may additionally have AVX-512; `HP-ARM` has NEON on a different architecture entirely. `PROJECT_SPEC.md` §2 (P7) names this as a first-class problem: "a single kernel path either assumes AVX2 or is unusably slow."

Two requirements pull in opposite directions. The semantic layer must be portable — no x86-specific behaviour above the dispatch boundary, so that the same semantics hold on every target (principle A1 in `ARCHITECTURE.md` §1). At the same time, the project wants the fusion and vectorisation benefits of the native path on the hardware that has them, and ADR-0016 gives the Native Code Generator the phased role of kernel synthesis.

The reference machine for this project is an Intel Core i5-7200U, which supports AVX2 with FMA but **not** AVX-512. That fact is decisive for scoping: an AVX-512-requiring design would exclude the machine on which the project is developed and measured, and on the largest part of the target range.

## 2. Decision

**Decision.** The native execution path is organised into execution tiers, selected at runtime by CPU feature detection.

### 1. Scalar — the numeric reference, always available

The Scalar implementation is the **numeric reference for every operation** and is always available on every target. It defines the expected value of each operation and is the anchor for the tolerance tables of ADR-0025.

Consequences: an operation must have a Scalar implementation before it can have any optimised implementation; the Scalar path is the fallback of last resort; and the Scalar path must never be removed or specialised away, because removing it would remove the reference.

### 2. SSE2 — the guaranteed x86-64 baseline

SSE2 is guaranteed by the x86-64 baseline and is therefore an optimised path available on **every** x86-64 machine, including `HP-LEGACY` with no AVX. It is a required target, not an optional one: `HP-LEGACY` is the correctness and efficiency floor of the project, and an SSE2 path that is missing or slow would make that floor unattainable.

### 3. AVX2 with FMA — a detected optimised path

AVX2 with FMA is an optimised path, selected when CPU feature detection finds both features. It is present on `HP-SKY` (the reference machine) and on `HP-MODERN`. It is not assumed, not required, and never assumed at compile time — selection is a runtime decision.

### 4. AVX-512 — an optional future target

AVX-512 is an **OPTIONAL FUTURE** target for devices that support it. It is explicitly **out of scope** for the current reference machine (Intel Core i5-7200U, which supports AVX2 but not AVX-512) and for phases 1 to 9.

This is a scoping decision, not a rejection. AVX-512 remains a legitimate later target on the subset of `HP-MODERN` devices that have it, and its inclusion later requires no change to the tier architecture below.

### 5. NEON — a later platform target

NEON for ARM64 (`HP-ARM`) is a later platform target, gated behind the platform scope of ADR-0007. It is not part of the current tier set.

### 6. The mandatory fallback chain

A fallback chain of **AVX2 → SSE2 → Scalar** must exist and must be tested.

* The chain is a requirement on the dispatch mechanism: a missing feature never prevents an operation from executing.
* The chain must be *testable*, not merely present. That requires a mechanism to force a tier during testing, which is Pillar 4 of the verification stack in ADR-0025.
* A tier is selected by the CPU feature set recorded in the Hardware Profile (`ARCHITECTURE.md` §7), and the profile ID is a stable kernel-selection key.

### 7. An unknown CPU must never crash the runtime

If feature detection is inconclusive, if the CPU is unknown, or if detection is wrong, the runtime degrades to the Scalar or SSE2 path and continues. It must not crash, must not abort, and must not produce an undefined result. `ARCHITECTURE.md` §7 states this as a standing rule, and it is restated here because it is a safety property of the dispatch path rather than a performance preference.

### 8. Determinism across tiers

Tiers are execution strategies, not different semantics. The same operation on the same input must produce the same result across tiers within the tolerance declared for that operation in ADR-0025. The deterministic reduction-order option governs ordering-dependent results independently of the tier.

### Tier summary

| Tier | Availability | Role | Phase scope |
|---|---|---|---|
| Scalar | Always, every target | Numeric reference | Phases 1–9 |
| SSE2 | All x86-64 (baseline) | Optimised path, correctness floor | Phases 1–9 |
| AVX2 (FMA) | Detected at runtime | Optimised path | Phases 1–9 |
| AVX-512 | Optional future | Optimised path | Out of scope for phases 1–9 and the reference machine |
| NEON | ARM64, later | Optimised path | Later platform target |

## 3. Alternatives considered

* **AVX2-only kernels.** Rejected: breaks on Core 2 class devices without AVX. `HP-LEGACY` would have no vectorised path at all, and the project's own correctness and efficiency floor would be unreachable on exactly the hardware it was defined for.
* **Requiring AVX-512.** Rejected: excludes most of the target device range, and excludes the project's own reference machine (Intel Core i5-7200U). It would also mean that the development machine could not run the native path the project is designed around.
* **Scalar only.** Rejected: forfeits the vectorisation and fusion benefits that the native path exists to provide on `HP-SKY` and `HP-MODERN`, and would make the Native Code Generator's role largely ornamental.
* **Compile-time dispatch only (separate binaries per ISA).** Rejected: it multiplies artefacts, breaks the "one artefact, many machines" property, and reintroduces the portability problem in the semantic layer. Runtime dispatch keeps a single `.nir`-derived artefact usable across the whole profile range.
* **Detecting features at compile time and assuming the host.** Rejected: the same binary must run on `HP-TINY` and `HP-MODERN`; assumptions baked in at build time are assumptions about the deployment, which the project cannot make.
* **No Scalar reference, using SSE2 as the reference.** Rejected: the reference must be the simplest, most obviously-correct implementation, or the reference inherits the complexity it is supposed to be checking. The Scalar tier's role is to be uncontroversially correct.
* **AVX-512 in scope from the start.** Rejected for the current phases on the directive grounds above: out of scope for the reference machine and for phases 1 to 9. The architectural slot is reserved so that adding it later is not a redesign.
* **Hand-written dispatch per operation.** Rejected: a single, uniform dispatch mechanism keyed on the Hardware Profile is auditable and testable; per-operation dispatch logic multiplies the places a fallback bug can hide.

## 4. Rationale

The tier structure separates two concerns that are easy to conflate. The **semantics** of every operation are defined once, at the Scalar tier, and are tier-independent. The **strategies** for evaluating them are tier-specific and are selected at runtime. This is the concrete form of principle A1 ("semantic layer is portable") and A2 ("one semantics, many executions") in `ARCHITECTURE.md` §1, and it is the property that makes the differential-testing approach of ADR-0025 meaningful: two tiers agreeing is evidence about the implementations, while the Semantic Reference agreeing with a tier is evidence about the lowering.

The ordering of the tiers is deliberate. Scalar-first establishes that the reference is not itself an optimisation of something else. SSE2 second establishes the floor that the project promises on `HP-LEGACY`. AVX2 third establishes the path that the reference machine and the modern profiles use. AVX-512 and NEON are last and are explicitly deferred, which keeps the current phases scoped to the hardware that can actually be tested on.

The most consequential clause in this ADR is not the tier list but the fallback chain requirement together with the "unknown CPU must never crash" rule. A dispatch mechanism that can fail is a runtime that can crash on a device nobody tested. Making the chain mandatory *and testable* — through forced dispatch, per ADR-0025 Pillar 4 — converts "the fallback exists" from a claim about code into a property exercised by the suite on whatever machine the suite runs on.

Finally, the explicit exclusion of AVX-512 from the current scope protects the project's evidence discipline. `PROJECT_SPEC.md` §7.1 lists targets as "unproven" precisely because untestable claims must not be presented as capabilities. A tier that cannot be exercised on the reference machine cannot be verified, and therefore must not be part of the current scope.

## 5. Consequences

### 5.1 Positive

* One artefact runs across the whole hardware range, from `HP-TINY` to `HP-MODERN`, with no per-ISA builds.
* The project has a stated floor (SSE2 on x86-64, Scalar everywhere) and a stated ceiling path (AVX2, and AVX-512 later) with no gap between them.
* The Scalar tier gives the verification stack a stable, uncontroversial reference for every operation.
* Dispatch is a single auditable mechanism rather than scattered per-operation logic.
* AVX-512 and NEON are reserved slots in the architecture, so adding them later is an implementation task rather than a redesign.
* A mis-detected or unknown CPU degrades safely instead of failing.

### 5.2 Costs and negative effects

* Every operation must be written and maintained at least twice — once in Scalar and once in an optimised tier — and each additional tier multiplies the maintenance surface.
* Tier-specific code is where divergence between semantics will show up, so the cross-backend validation of ADR-0025 becomes a permanent cost proportional to the number of tiers.
* Forced dispatch for testing is a test-only facility that reaches into the runtime's internals and must be gated and reviewed.
* A tier that is present but unexercised on any available machine (AVX-512 today) is a source of untested code in the tree and must be structured so that it cannot be mistaken for a working path.
* The tier set constrains the hardware profiles the project can support; adding a tier later is cheap, but removing or redefining one is not.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| A kernel is written only for the optimised tier and has no Scalar counterpart. | The rule that every operation has a Scalar implementation first is a precondition for admission to the optimised tier; the operation inventory is checked against the tier table. |
| Dispatch selects an unsupported tier after a mis-detection. | Feature detection is performed once at runtime start and recorded in the Hardware Profile; the dispatch table is consulted only through validated profile entries, and the fallback chain is exercised by forced dispatch. |
| An unknown CPU causes a crash rather than a degradation. | The unknown-CPU path is explicitly specified to degrade to Scalar or SSE2; a test asserts that an empty or minimal feature set yields a valid profile and a functioning runtime. |
| Divergence between tiers goes unnoticed. | Cross-backend validation is Pillar 4 of ADR-0025, with forced dispatch; every operation must have a tier-equivalence test. |
| AVX-512 code paths accumulate untested. | AVX-512 is explicitly out of scope for phases 1–9 and for the reference machine; any AVX-512 code must be gated so that it cannot execute unless the feature is detected, and must not be added before the machine to test it exists. |
| The reference machine's capabilities become an implicit scope limit. | The scope limits are written down — AVX-512 out of scope for the reference machine and phases 1–9 — so they are revisited by decision rather than by accident. |

## 6. Compliance check

* **Artefact check:** the Hardware Profile and the dispatch table must be defined in the specification set, and the tier list must be enumerated there. Verify with `grep -rn "Scalar\|SSE2\|AVX2\|AVX-512\|NEON" spec/ ARCHITECTURE.md` — the same five tiers must appear, and the tier-to-profile mapping must match `PROJECT_SPEC.md` §4.
* **Fallback check:** the specification must state the AVX2 → SSE2 → Scalar chain and the unknown-CPU degradation rule. Verify with `grep -rn "fallback\|degrade" spec/ ARCHITECTURE.md`; both `ARCHITECTURE.md` §7 and the tier specification must state the rule.
* **Reference-check:** the Scalar tier must be identified as the numeric reference for every operation. Verify with `grep -rn "scalar reference" spec/` — the tensor engine specification must name it, matching `PROJECT_SPEC.md` §5.5 (T2).
* **Scope check:** `grep -rn "AVX-512\|AVX512" spec/` — every occurrence must state that the tier is an optional future target and out of scope for phases 1–9 and the reference machine (Intel Core i5-7200U). Any occurrence presenting it as a current or available path is a violation.
* **Future test suites:** `tests/tensor/tier_equivalence.rs` (every operation across the available tiers, using forced dispatch); `tests/runtime/unknown_cpu.rs` (a minimal or empty feature set yields a valid profile and a functioning runtime); `tests/runtime/fallback_chain.rs` (forcing each tier in turn yields a valid result within the ADR-0025 tolerances).
* **Negative check:** the build configuration must not enable AVX-512 code paths for the current phases. Verify by inspecting the backend's target-feature configuration and asserting that AVX-512 is not among the enabled features for the phase 1–9 build profile.

## 7. Status notes

Approved (معتمد بالكامل) by directive of the project lead dated 2026-11-13, on hardware targets. The approval covers the tier set, their roles, the mandatory AVX2 → SSE2 → Scalar fallback chain, the unknown-CPU degradation rule, and the explicit deferral of AVX-512 (for the reference machine and phases 1–9) and NEON (later platform target).

The approval does not assert that any tier's kernels exist, that any operation has a Scalar implementation, or that any tier has been exercised. No performance characteristic of any tier is claimed here; throughput measurement belongs to the Benchmark Engine and is recorded separately with its hardware profile and toolchain versions. The tier set interacts with ADR-0025, whose tolerance tables are anchored to the Scalar tier, and with ADR-0023, whose native path and engine-kernel path must agree within those same tolerances.
