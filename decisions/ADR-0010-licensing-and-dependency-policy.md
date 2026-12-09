# ADR-0010 — Licensing and dependency policy

| Field | Value |
|---|---|
| **ID** | ADR-0010 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Apache-2.0 ratified by the project lead (2026-11-12). |
| **Scope** | The licence of every project-owned component, and the rules governing which external dependencies may enter the core execution paths and how any external tool use must be recorded. |
| **Related** | ADR-0002, ADR-0006, ADR-0007, ADR-0008 · `PROJECT_SPEC.md`, `README.md`, `SECURITY_MODEL.md`, `BENCHMARK_PLAN.md` |

## 1. Context

NOVA AI is an AI-Native Computing System. Two of its defining properties constrain everything this ADR decides:

* **Independence.** The project-owned core — Compiler, Optimizer, Native Code Generator, Runtime, the Memory / Tensor / Inference / Training / Quantization / Dataset engines, Model Storage, the Security Model, and the Benchmark Engine — must stand on its own. No core execution path may depend on LLVM, PyTorch, llama.cpp, or TensorFlow.
* **Reuse and adoption.** The project is meant to be used, extended, and embedded. Its licence determines who may do that and under what terms.

Dependency policy is not a formality here, because the natural way to build a tensor engine or a code generator is to reach for an existing one. If the rules are not explicit, the dependency boundary erodes one convenience at a time, and the independence property is lost without any decision ever being made.

## 2. Decision

### 2.1 All project-owned components are licensed Apache-2.0

Every component owned by the project is released under the **Apache License 2.0**. This includes:

* the language specification and the optional surface language;
* the compiler, optimizer, native code generator, and IR tooling;
* the runtime and `nova_core`;
* the Memory, Tensor, Inference, Training, Quantization, and Dataset engines;
* the format specifications and their reference implementations (`.nir`, `.nvm`, `.nvt`, `.nvd`, `.nvc`, and the "NOVA ABI v0" contract);
* the tools `nova`, `novart`, and `nova-vm`;
* the documentation set, the specification documents, and the benchmark harness.

### 2.2 Dependency policy for the core

* The **compiler** and the **runtime core** use the **Rust standard library** plus a **minimal, explicitly allowlisted** set of system-interaction primitives.
* Every dependency must be **recorded in the manifest** with its **version, licence, and role**.
* A dependency that is not on the allowlist may not be added without a recorded decision. The allowlist is part of the repository, not a matter of local convention.
* **Core execution paths must never depend on LLVM, PyTorch, llama.cpp, or TensorFlow.** This is a hard prohibition, consistent with the project constraint that no such framework appears in any core path, and with the independence goal of the project specification.

### 2.3 External tools: permitted roles only

External tools — including C, Rust, Python, llama.cpp, and PyTorch — may be used **only** in one of three roles:

1. **Build tools** — invoked during a build to produce an artifact that the project then owns.
2. **Test oracles** — used to generate expected values or to cross-check the project's own implementation in a test.
3. **Comparison baselines** — used as a reference point in the benchmark plan.

Any such use must be **recorded**: which tool, which version, in which role, and where it appears in the build or test process. The recording requirement applies even when the use is legitimate and expected.

An external tool that appears in a core execution path is a defect, not a configuration choice; it must be removed or the decision must be revisited explicitly.

### 2.4 Licence compatibility as an admission criterion

A dependency is admissible only if its licence is compatible with Apache-2.0 **and** with the dependency policy above. Licence compatibility alone is not sufficient: a permissively licensed library may still violate the independence rule (for example, an inference engine that links a third-party tensor library) or the allowlist rule. Both gates must be passed.

The `nova_std` standard library is written in NOVA wherever the language is expressive enough; where it is not, the implementation language of that part is bounded by ADR-0002 (toolchain and runtime core) and ADR-0028 (engines and kernels), and the licensing rules of this ADR apply to the result in either case.

## 3. Alternatives considered

| Alternative | Outcome | Reason |
|---|---|---|
| **MIT** | Rejected | No explicit patent grant. For a project whose artifacts are specification documents and format definitions that others are expected to implement, the absence of an express patent licence leaves the most important ambiguity unresolved. |
| **AGPL** | Rejected | Its network-use clause is incompatible with the independence and adoption goals: it would impose copyleft obligations on organisations that deploy NOVA-derived systems over a network, discouraging exactly the adoption the project wants. |
| **Per-component licences** | Rejected | Unnecessary fragmentation. A uniform licence makes the project simple to adopt, to vendor, and to contribute to; there is no component here with a licensing requirement that Apache-2.0 fails to satisfy. |
| **GPL-3.0 / MPL-2.0** | Rejected | The strong copyleft of GPL-3.0 has the same adoption problem as AGPL; MPL-2.0's file-level copyleft would require per-file relicensing decisions for anyone combining the code with Apache-licensed material, which is friction with no offsetting benefit here. |
| **Dual licence (Apache-2.0 OR MIT)** | Rejected | Redundant — MIT is materially a subset of the Apache-2.0 grant for the purposes at hand — and dual licensing complicates contribution and third-party compliance for no additional permission in practice. |
| **A permissive licence with a non-compete or field-of-use restriction** | Rejected | Such restrictions are not accepted by the OSI and would undermine the adoption goal. |
| **Unrestricted external dependencies, reviewed case by case** | Rejected | A case-by-case policy without an allowlist is indistinguishable from no policy; the allowlist plus the recording requirement is what makes the boundary checkable. |

## 4. Rationale

* **Apache-2.0 grants patent rights explicitly.** The project publishes format specifications and interface contracts that third parties are expected to implement; an express patent grant is the right instrument for that.
* **Permissive licensing maximises adoption of an independent stack.** The value of an independent compute stack is realised when people embed it, which permissive terms make easy.
* **A recorded, allowlisted dependency set is auditable.** Independence is a claim that must be checkable by a third party; the manifest plus the CI check makes it checkable rather than asserted.
* **The "build tool / test oracle / baseline" trichotomy keeps external tools useful but fenced.** Reference implementations and comparison baselines are genuinely valuable for correctness and for honest benchmarking — but only when they are outside the core path.
* **Recording use prevents drift.** Unrecorded convenience uses are how a boundary erodes; the recording requirement converts each use into a decision point.

## 5. Consequences

### 5.1 Positive

* A uniform, permissive licence with an explicit patent grant makes the project straightforward to adopt and to contribute to.
* The independence property is verifiable from the repository rather than asserted in prose.
* Contributors have a clear rule for what may be introduced: allowlisted, recorded, licence-compatible, and outside the core execution path.
* The documentation and specification files, which are a substantial part of the project's value, are permissively reusable.

### 5.2 Costs and negative effects

* The allowlist constrains implementation choices, and some conveniences must be re-implemented rather than imported. This is the intended cost of the independence goal.
* Recording external-tool uses creates a maintenance obligation: the manifest and the recording must be updated whenever the build or test process changes.
* The no-LLVM/no-framework rule means the native code generator and the tensor kernels are written by this project, which is the largest single engineering commitment in the project.
* An Apache-2.0 licence file and per-file headers must be maintained across every repository and every distributed artifact.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| A dependency enters a core path without being noticed | The dependency manifest is the authoritative list; a CI check compares the actual dependency graph against the allowlist and fails on any difference. |
| A dependency is added with an incompatible or unknown licence | The manifest records the licence of every dependency, and admission requires an explicit licence-compatibility decision, not a default. |
| A benchmark comparison is mistaken for an implementation dependency | Baseline and oracle roles are recorded in the manifest and in the benchmark plan, which states that the baseline is never linked into a shipped artifact. |
| The `LICENSE` file is absent while the licence is ratified | **The `LICENSE` file must exist before Phase 0 is declared complete.** Phase 0 is a documentation phase, and a ratified licence that is not present in the repository is not actually in force. |
| Code copied from an external source lands without attribution | The provenance of any imported or adapted code is recorded, including the source, its licence, and the modification; unattributed third-party code is a defect. |

## 6. Compliance check

Verification is by inspection of the repository and by future CI checks. No result is claimed here.

1. **Licence file exists and is Apache-2.0:** `test -f LICENSE` must succeed, and `grep -n 'Apache License' LICENSE` must locate the Apache-2.0 text. This check must pass before Phase 0 is declared complete.
2. **Documentation states the licence:** `grep -n -i 'licen' README.md` must locate the licence statement, replacing the current pending-ratification wording, and it must name Apache-2.0.
3. **Prohibited dependencies are absent from core crates:** `grep -rn -E 'llama_cpp|llama-cpp|torch|tensorflow|llvm-sys|inkwell' crates/` must return no matches once the implementation exists; the same pattern applied to the repository must match only prohibition statements and benchmark-baseline configuration.
4. **Dependency manifest is complete:** every entry in the dependency manifest must carry a version, a licence, and a role; a CI check must fail on any entry missing one of the three.
5. **Allowlist is enforced:** a CI job must compare the resolved dependency graph against the allowlist and fail on any dependency not present on it.
6. **External tool use is recorded:** `grep -rn -E 'llama\.cpp|llama-cpp|PyTorch' BENCHMARK_PLAN.md` must locate entries that state the baseline role explicitly, and every such entry must be traceable to a manifest record.

## 7. Status notes

**Approved.** Apache-2.0 is the licence for all project-owned components, the dependency policy for the core is as stated in §2.2, and external tools are limited to the build-tool, test-oracle, and comparison-baseline roles with mandatory recording.

Two operational notes:

* The `LICENSE` file must exist before Phase 0 is declared complete; until it exists, the ratified licence is recorded here but is not yet in force in the repository.
* ADR-0002's scoping of Rust to the toolchain and runtime core, and ADR-0028's ownership of the engines' implementation language, do not affect this ADR: the licensing rules apply identically to components implemented in any language.

Any change to the licence, to the allowlist mechanism, or to the prohibition on core-path dependencies requires a new ADR.
