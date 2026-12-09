# SECURITY_MODEL — Threat model, capability model and isolation for NOVA AI

| Field | Value |
|---|---|
| **Document ID** | NOVA-SEC-001 |
| **Version** | 0.1 (Phase 0) |
| **Status** | Ratified — project lead, 2026-11-14. *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)* |
| **Date** | 2026-11-13 |
| **Depends on** | `PROJECT_SPEC.md`, `ARCHITECTURE.md`, `COMPILER_SPEC.md`, ADR-0013, ADR-0016, ADR-0021, ADR-0022, ADR-0023, ADR-0024, ADR-0025, ADR-0026 |
| **Related ADRs** | ADR-0011 (evidence policy), ADR-0013 (NOVA IR as central contract), ADR-0015 (agent interface transport and discovery), ADR-0016 (phased native codegen), ADR-0022 (two-tier agent API), ADR-0023 (constrained codegen allow-list), ADR-0024 (reviewability), ADR-0025 (verification stack), ADR-0026 (separation of AI Model / Agent Host / NOVA) |
| **Scope** | The threat model, the capability/effect model, the enforcement rules, isolation options, hardening rules, agent permissions and the verification checklist for NOVA AI. |

> **Status note.** Phase 0 is documentation only. This document specifies controls that must exist; it asserts no implementation, no
> audit result and no assurance property. NOVA is a local compute system and is **not** a sandbox by itself: isolation reduces blast
> radius, while the static guarantees — typing, effects, budgets — come from the compiler and the runtime.

## 1. Purpose and scope

This document states, for the NOVA AI system:

This document states, for the NOVA AI system: the **threat model** — what can go wrong, and which component owns each class of failure; the **capability model** — the effect lattice, and how capabilities are declared, granted, checked and enforced; the **boundaries** between NOVA, the Agent Host and the AI Model, with the trust level of every component; the **hardening rules** that every reader, parser and loader must satisfy; and the **verification checklist** — the artefacts that must exist for each claimed control.

NOVA is an AI-Native Computing System. Its primary consumer is an AI agent, whose output is probabilistic and may be malformed, mistaken or hostile. The security posture is therefore built on a structural rule: **every
executed artefact was produced by project-owned components from a validated Structured Request.** An agent may request; it may not author executable content, and it may not bypass validation, typing, effect checking or budget
accounting (ADR-0013 rule 6).

Two things are explicitly out of scope for this document: the security of the AI Model itself (it is outside NOVA), and the security of the Agent Host's own process (it is semi-trusted and outside NOVA). What NOVA guarantees
is that whatever arrives at its boundary is validated, metered and enforced.

## 2. System boundaries and trust levels

| Component | Trust level | Reason |
|---|---|---|
| AI Model (LLM) | **Untrusted** | Probabilistic and prompt-injectible; outside NOVA (ADR-0026). It expresses intent and never authority, never IR, never the ABI. |
| Agent Host | **Semi-trusted** | Outside NOVA. It hosts the model, translates model output into Structured Requests, owns sessions and **issues** capability grants. It may misbehave, but NOVA independently re-checks every grant at its own boundary. |
| NOVA Agent Interface | **Trusted** (implementation) / **untrusted** (payload) | The interface code is project-owned and versioned; the request payloads it accepts are untrusted until validation completes. |
| Request validator (compiler frontend) | **Trusted** | Deterministic, project-owned, and the only gate through which IR may be created (ADR-0013). |
| Compiler and Optimizer | **Trusted** | Project-owned and deterministic; correctness is checked differentially against the Semantic Reference (ADR-0025). |
| Native code generator | **Trusted**, with constrained output | Generated code derives only from validated IR and the allow-listed patterns of ADR-0023; it cannot introduce an effect the manifest does not declare. |
| Runtime (`novart`) | **Trusted** | The only OS boundary. Every effect passes through it and is checked there. |
| Compute engines (memory, tensor, inference, training, dataset, quantisation) | **Trusted** | Project-owned; enforce budgets and capabilities and never act on unvalidated input. |
| File formats (`.nir`, `.nvm`, `.nvt`, `.nvd`, `.nvc`) and the request format | **Readers trusted, contents untrusted** | The parsers are project-owned and hardened; the bytes may originate anywhere, including from a hostile agent. |
| Operating system | **Trusted** | Supplies process, memory and file isolation primitives; NOVA depends on it for sandboxing but does not require any specific confinement mechanism. |

## 3. Threat model

| # | Threat | Description | Primary controls |
|---|---|---|---|
| (a) | Malformed container files | A hostile or corrupted `.nvm`, `.nvd` or `.nvc` (and likewise `.nvt`, `.nir`) file is fed to a reader. It may carry a bad magic, an impossible length field, a truncated section, a mismatched checksum or a deliberately crafted shape that triggers an overflow. | Validation before mapping (§7), overflow-safe arithmetic, per-field allocation limits, checksum verification, fuzz targets for every reader (ADR-0025). |
| (b) | Untrusted Structured Requests | An agent submits a request that is well-formed JSON but semantically hostile: enormous tensors, unbounded loops, forbidden effects, unknown schema versions, injection attempts through the tier discriminator. | Schema, type, effect, capability and budget validation (§3–§5 of `COMPILER_SPEC.md`), depth and size limits, named rejection codes. |
| (c) | Compromised or prompt-injected Agent Host | The host is compromised and submits requests that exceed what the user intended, or attempts to obtain capabilities it was never granted. | NOVA enforces the capability manifest independently of the host's intent; tier gating, quotas, budgets and audit records; the host cannot widen its own grants (ADR-0022, ADR-0026). |
| (d) | Hostile local environment | Another local process tampers with artefacts, races a file, plants a symlink, or fills the machine to force failure. | Path normalisation and allowlists (§9), artefact checksums, no reliance on shared writable state, safe structured failure under memory pressure (§7). |
| (e) | Resource exhaustion | A submission demands memory, CPU time, file space or thread count beyond what the machine can give, or produces unbounded intermediate tensors. | Memory budgeting and memory-pressure management, per-session budgets, `control_region` static bounds with budget charges, `RLIMIT`/cgroup limits where deployed, structured `OutOfBudget` failure rather than a crash. |
| (f) | Information disclosure across sessions | One session observes another's artefacts, buffers, events or results. | Per-session arenas and budgets, per-session capability manifests, no shared mutable globals, session-tagged event and error streams, no cross-session buffer reuse without a charge. |
| (g) | Supply-chain risk in dependencies | A compromised or substituted dependency introduces a backdoor into the toolchain, the runtime or the engines. | Dependency allowlist, pinned versions with checksums, licence compatibility, provenance records, reference tools never used as runtime dependencies (§10). |

The model distinguishes *malicious* input from *erroneous* input: both are rejected by the same mechanism, because the compiler cannot tell them apart and does not try to.

## 4. Capability model

### 4.1 The effect set

| Effect | Meaning | Typical operations |
|---|---|---|
| `pure` | No observable side effect; deterministic given the same inputs and configuration. | Tensor computation, shape arithmetic, constant folding. |
| `mem` | Allocates or releases memory under a budget, or maps a buffer. | Arena and pool allocation, buffer creation, KV-cache growth. |
| `io` | Reads or writes byte streams that are not the filesystem. | Standard output and error, in-process streams. |
| `fs` | Accesses the filesystem. | Opening, reading and writing files; data-source resolution. |
| `net` | Communicates over a network. | Sockets, DNS, any remote endpoint. |
| `unsafe` | Breaks the normal memory-safety and shape-safety guarantees. | Raw reinterpretation, unchecked shape assumptions, foreign calls. |

`pure` is the absence of the others; it is never *granted*, it is the default. There is no implication between effects: `fs` does not imply `net`, and `mem` does not imply `unsafe`. A request that needs two effects needs
both.

### 4.2 Declaration, grant and enforcement

| Stage | Rule |
|---|---|
| Declaration | A request declares the capabilities it requires. The compiler lowers them into the IR module's `capabilities` section, which is part of the module's signed content and covered by its checksum. |
| Granting | The **Agent Host** issues grants; NOVA never issues grants (ADR-0026). A grant is scoped to a session and names the permitted effects and their scope (paths, destinations, budgets, tier). |
| Checking at validation | At submit time the required effect set is computed and compared against the session manifest. A missing grant is a **rejection with a named `NOVA3xxx` code** — never a silent downgrade, never a silently narrowed effect. |
| Checking at load | A loaded `.nir` module must declare a capability set that is a subset of the session's grants; a mismatch is a `NOVA3xxx` diagnostic, not a warning. |
| Checking at runtime | Every effectful operation passes a runtime check against the effective manifest. The runtime is the enforcement point; the compiler's static analysis is an optimisation of that check, not a substitute for it. |
| Checking at safepoints | Grants are re-checked at safepoints so a revocation takes effect on a running workload at a bounded point, not only at admission. |

The effect of a missing capability is always a structured rejection carrying the capability name and the requesting module. There is no "best effort" mode in which an operation is silently performed without its effect.

## 5. Effect enforcement rules

| Operation class | Required effect | Mechanism | Failure |
|---|---|---|---|
| Tensor computation, shape and index arithmetic, constant folding | `pure` | Static effect analysis; the module manifest records the (empty) effect set | — |
| Allocation of tensors, arenas, pools, KV-cache pages | `mem` | Compile-time manifest + runtime budget charge and check | `NOVA4xxx` on budget exhaustion; `NOVA3xxx` if `mem` is not granted |
| Streaming output to standard output/error | `io` | Compile-time manifest + runtime check | `NOVA3xxx` |
| Reading or writing a file, resolving a `data_source` | `fs` | Compile-time manifest + runtime path policy (§9) | `NOVA3xxx`; `NOVA8xxx` on a malformed artefact |
| Any socket, DNS query or remote endpoint | `net` | Compile-time manifest + runtime check, default-deny | `NOVA3xxx` |
| Raw memory reinterpretation, foreign call, unchecked shape | `unsafe` | Compile-time manifest + runtime check | `NOVA3xxx` |
| Sampling or other entropy use | declared effect + explicit seed | Static check that a seed is supplied; the RNG is seeded per session | `NOVA2xxx` on a missing seed |

Static analysis establishes the *required* set; the runtime establishes the *actual* set. Both must agree, and the compiler emits a diagnostic when a module's static effect set cannot be proven to be a subset of its declared
manifest.

## 6. Sandbox and isolation

Isolation is a deployment concern layered on top of the static guarantees. It reduces the blast radius of a defect; it does not substitute for validation.

### 6.1 Process-level isolation

| Control | Purpose | Notes |
|---|---|---|
| Address-space limit (`RLIMIT_AS`) | Bound the memory a workload can reserve | Paired with the in-runtime budget, which accounts rather than merely limits |
| CPU-time limit (`RLIMIT_CPU`) | Bound compute | Cancellation at safepoints remains the preferred mechanism |
| Process-count limit (`RLIMIT_NPROC`) | Bound process creation | A workload that does not need `net`/`unsafe` cannot spawn helpers |
| File-size, descriptor and core limits (`RLIMIT_FSIZE`, `RLIMIT_NOFILE`, `RLIMIT_CORE`) | Bound artefact writes, handle leakage and core dumps | |
| cgroup v2 memory cap (`memory.max`) | Bound the whole cgroup, as used for the HP-TINY-style constrained profile | Preferred over `RLIMIT_AS` for page-cache accounting |
| Linux namespaces (mount, pid, net, ipc, user) | Optional confinement | A **deployment choice**, not a core dependency |
| seccomp-BPF syscall filtering | Optional confinement | A **deployment choice**; the core must remain correct without it |

The core must run correctly *under* these controls and must not require them. A deployment that executes untrusted submissions should enable the process-level limits and, where available, the namespace and seccomp options.

### 6.2 Session-level isolation inside one process

Each session has its own capability manifest, its own budget accounting, its own arena and pool reservations, and its own tagged event and error streams. The runtime keeps no global mutable state that couples sessions;
cross-session buffer reuse is permitted only when it is charged to the owning session's budget. A session that exceeds its budget fails with a structured `OutOfBudget` error, leaving other sessions unaffected.

### 6.3 Recommendation for untrusted workloads

Run each untrusted submission in a **separate process** with: a minimal capability set (typically `pure` and `mem` only), no `net`, a read-only `fs` allowlist, no `unsafe`, explicit CPU and memory limits, and an explicit
wall-clock limit. Prefer a fresh process per submission when the submission is generated by a probabilistic caller, since a defect in the runtime then cannot persist state into a later submission.

## 7. Input validation and hardening

### 7.1 Container and request validation

| Artefact | Magic | Checks performed before any mapping |
|---|---|---|
| Structured Request | `NRQ\x01` | Magic; schema id and version; field presence and ranges; tier discriminator; declared sizes against limits |
| `.nir` IR container | `NIR\x01` | Magic; IR schema id and version; section table bounds and overlap; per-field maxima; checksum; recorded capability set ⊆ session grants |
| `.nvm` model container | `NVM\x01` | Magic; container version; section table bounds; per-tensor shape and element-type consistency; quantisation metadata consistency; checksum |
| `.nvt` tokenizer container | `NVT\x01` | Magic; version; vocabulary bounds and overlap; vocabulary index ordering; checksum |
| `.nvd` dataset container | `NVD\x01` | Magic; version; shard table bounds; record framing; index consistency; checksum |
| `.nvc` checkpoint container | `NVC\x01` | Magic; version; tensor inventory against the declared model; optimiser-state consistency; checksum |

### 7.2 Hardening rules

* **Overflow-safe arithmetic.** All size, offset, element-count and shape computations use checked arithmetic; an overflow is a structured error, never a wrap-around and never a panic.
* **No allocation from an untrusted length.** Every deserialiser declares the maximum structure it will allocate from an untrusted length field and refuses beyond it. Allocation sizes are computed with saturating or checked arithmetic before use.
* **Depth limits.** Parser nesting depth, region nesting depth, operation count, tensor rank and encoded request size all have declared maxima, published in the discovery surface so an agent can check before submitting.
* **Bounded resources.** A malformed input cannot cause unbounded recursion, unbounded memory growth, or a busy loop: every loop-carried structure is bounded by the IR's mandatory static `bound` and by budget charges.
* **Never panic.** The compiler and the runtime **must never panic, abort or unwind on malformed input**. Every failure path produces a structured error in the `nova.error/1` schema with a code in the `NOVA0xxx`–`NOVA8xxx` space. Fuzz targets assert this property for every reader (ADR-0025, pillar 1).
* **Safe failure under memory pressure.** NOVA does **not** promise OOM prevention. It uses memory budgeting and memory-pressure management, and when a request cannot be afforded it fails with a structured `OutOfBudget` error naming the requested and the available bytes. It does not claim that the operating system will never fail an allocation; it claims that such a failure is surfaced as a structured, attributable error rather than a crash.
* **Deterministic diagnostics.** The same malformed input produces the same diagnostic every time, so failures are reproducible and comparable.

## 8. Agent permission model

**An agent may**: create and close a session through the Agent Host; read the discovery surface before composing a request; submit requests that fit the capabilities granted to its session; use the low-tier graph submission
only where a grant permits it (ADR-0022); cancel its own in-flight work; inspect the canonical rendering, the IR and the results of its own submissions.

**An agent may never**:

* author or supply a `.nir` container, or any executable artefact, as an input path (ADR-0013 rule 6);
* bypass schema, type, effect, capability or budget validation;
* obtain arbitrary native code execution — no inline assembly, no foreign function references, no opaque blobs, no linker or section directives, and nothing outside the type and effect lattices (ADR-0023);
* escalate capabilities: a grant is issued by the Agent Host, is session-scoped, is revocable, and cannot be widened by the agent;
* observe another session's artefacts, buffers, budgets, events or results;
* exceed the session's memory, time, thread or artefact quotas;
* choose its execution path in a way that changes semantics — the native path and the engine-kernel path agree within the same tolerances.

**How a host scopes an agent**: by issuing a narrow capability set, by gating the low tier behind a specific grant, by attaching path allowlists and network restrictions to `fs` and `net` grants, by attaching budgets to the
session, and by recording every grant, submission and revocation in the audit log (§11).

## 9. Filesystem and network policy

**Filesystem (`fs`).** Access is deny-by-default and scoped to an allowlist of roots. Every path is normalised before use: the resolved absolute path must lie inside an allowlisted root; `..` traversal, symlink escapes, empty
paths and ambiguous relative paths are rejected; writes require an explicit grant and an explicit writable-path scope, read access being the default; file size is bounded by the session budget and by `RLIMIT_FSIZE` where
deployed. A `data_source` names an artefact by resolved reference — a request may never embed dataset contents or arbitrary bytes.

**Network (`net`).** Deny by default: without a `net` grant no socket is opened and no name resolution is performed. Where granted, the destination set and the port set are restricted by the grant, link-local and
cloud-metadata endpoints are excluded, and egress is recorded in the audit log. `net` is never implied by `fs`, and a submission that requires both must be granted both.

**Streams (`io`).** Standard output and error are available by default; redirection to files requires `fs`.

## 10. Supply-chain policy

| Rule | Statement |
|---|---|
| S1 | Every dependency in the toolchain, runtime or engines is on an explicit allowlist recorded in the dependency manifest, with version, source, checksum and licence. |
| S2 | Versions are pinned through a lockfile; a build must not resolve versions implicitly. |
| S3 | Licences must be compatible with the project licence (Apache-2.0). A licence report is produced per release and reviewed. |
| S4 | Provenance is recorded per artefact: dependency identity, origin, integrity value, licence and purpose. |
| S5 | **Reference tools are never runtime dependencies.** C, Rust, Python, llama.cpp, PyTorch and comparable frameworks may appear only as build tools, test oracles or comparison baselines, and every such use is recorded here and in the benchmark artefacts of `BENCHMARK_PLAN.md` §8. |
| S6 | Builds require no network access by default; vendored sources are used where a dependency must be fetched, and the vendored copy is reviewed and checksum-pinned. |
| S7 | A software-bill-of-materials artefact is produced for each release and is reviewable independently of the binaries. |
| S8 | A dependency that cannot be pinned, audited or licence-checked is not admitted; the core is expected to remain small enough that this is practical. |

## 11. Auditability and incident response

**What is recorded.** Structured errors (`nova.error/1`) with code, message and location; the event stream (`nova.events/1`) with session id, request id, phase transitions, budget decisions and capability checks; the
**provenance chain** from the canonical request hash to the IR module hash to the emitted artefact hash; and capability grant records naming the session, the granted set, the scope, the issuer and the grant and
revocation times.

**Retention.** Diagnostics, events, canonical request forms and grant records are retained for the retention period defined by the deployment policy; raw tensor payloads and model contents are **not** retained by default;
artefact hashes are retained so a build can be re-identified later.

**Redaction.** Secrets, credentials and user content that is not required for diagnosis are not written to logs; paths are recorded in normalised form.

**Incident response.** An incident is reproducible from the recorded chain: the canonical request hash, the toolchain version and build revision, the seeds, the hardware profile id and the artefact hashes. Because the
compiler produces byte-identical artefacts for the same request and toolchain version (`COMPILER_SPEC.md` §9), a reported failure can be replayed exactly. Because the Semantic Reference is a differential-testing oracle
rather than a proof (ADR-0025), an incident is triaged by differential comparison between `nova-vm` and the native path, with cross-backend comparison and fuzzing covering the shared-substrate residue.

## 12. Security verification checklist

Each row states what must be demonstrated and the artefact that must exist to satisfy it. Existence of the artefact is the check; the document records no outcome.

| # | Check | Artefact that must exist |
|---|---|---|
| V1 | Every reader is fuzzed and no input causes a panic, abort, unbounded recursion or unbounded allocation | `tests/fuzz/parsers/<format>/` with a retained corpus and a triage log, one target per format in §7.1 |
| V2 | Malformed input yields a named diagnostic, never a crash and never a silent acceptance | `tests/security/malformed_inputs.md` — a table mapping each malformed class to its expected `NOVA0xxx`–`NOVA8xxx` code |
| V3 | Capability enforcement is total: every effect × grant combination behaves as specified, and no silent downgrade occurs anywhere in the pipeline | `tests/security/capability_matrix.rs` — the enforcement matrix, including the "missing grant ⇒ named rejection" case and the absence of fallback paths in effectful operations |
| V4 | Path traversal and symlink escape are impossible | `tests/security/path_traversal.rs` — traversal, symlink, absolute-path and encoded-path cases |
| V5 | Resource limits and `OutOfBudget` behaviour are enforced, and a budget breach fails safely | A documented sandbox profile (limits, cgroup configuration) plus `tests/security/budget_exhaustion.rs` |
| V6 | The toolchain contains no unallow-listed dependency and no reference tool in a runtime path | The dependency manifest, the licence report and the SBOM artefact (§10) |
| V7 | The provenance chain is complete from request to artefact | `tests/security/provenance_chain.rs` — asserts request hash → IR hash → artefact hash linkage |
| V8 | An agent cannot supply an executable artefact or native code | `tests/interface/no_direct_ir.rs` and the negative check `grep -rn "asm\|machine code\|foreign object" spec/ir/` |
| V9 | The discovery surface reports the enforced limits, the allow-list version and the grant state accurately | `tests/agent/discovery.rs` — asserts every exposed limit matches the enforced value |
| V10 | Logs and events contain no secret material and are session-tagged | `tests/security/log_redaction.rs` plus the retention policy document (§11) |

## 13. Open questions

| # | Question | Resolution trigger |
|---|---|---|
| Q1 | What is the exact sandbox profile per hardware profile, and which limits are mandatory rather than optional? | Deployment profile specification |
| Q2 | Is a network grant ever appropriate for a local compute system, or should `net` be reserved for a future distributed mode? | Architecture review |
| Q3 | How are capability grants revoked in flight, and what is the bound on the delay between revocation and effect? | Session model (ADR-0018) and the safepoint contract |
| Q4 | What is the retention period for diagnostics and audit records in the default deployment? | Deployment policy |
| Q5 | Does the low tier require a distinct capability from the high tier, or only a distinct grant? | ADR-0022 ratification |

## 14. Conformance requirements

| # | Requirement | Artefact that must exist | Check |
|---|---|---|---|
| K1 | All executable content enters through validation and lowering | The compiler pipeline and the loader contract | `tests/boundary/core_without_model.rs`; inspection of the loader contract |
| K2 | Capabilities are declared, granted, checked and enforced as specified in §4 | The `capabilities` section of the IR schema; the session manifest implementation | `tests/security/capability_matrix.rs` |
| K3 | A missing capability is always a named rejection | Diagnostic catalogue with `NOVA3xxx` entries | `grep -rn "NOVA3" spec/` resolves to the capability checker |
| K4 | All readers validate before mapping, and no reader or compiler path may panic on malformed input | The format-reader contracts in the format specifications | The V1 and V2 artefacts of §12; negative check: no specification statement permits a panic in a reader |
| K5 | Resource failures are structured, not crashes | The memory-budget contract and the `OutOfBudget` error definition | `tests/security/budget_exhaustion.rs` |
| K6 | Reference tools are never runtime dependencies | The dependency manifest and the SBOM | Dependency-graph inspection; build in an environment with the reference tools absent |
| K7 | The audit chain links every executed artefact to a request and a toolchain version | Provenance records in the IR `debug` section; the audit log format | `tests/security/provenance_chain.rs` |
| K8 | The isolation options are deployment choices and are not required for correctness | The deployment profile document | Running the core with no namespace or seccomp configuration |
