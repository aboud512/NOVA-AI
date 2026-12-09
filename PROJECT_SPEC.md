# PROJECT_SPEC — NOVA AI

**Document ID:** NOVA-SPEC-001
**Version:** 0.2 (Phase 0)
**Status:** Ratified — project lead, 2026-11-14. *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)*
**Date:** 2026-11-13
**Depends on:** `ARCHITECTURE.md`, `decisions/ADR-0001..0029`

> **AR:** NOVA AI منظومة حوسبة AI-Native. هذا المستند يعرّف النطاق والمتطلبات القابلة للقياس ومعايير القبول، ويفصل بوضوح بين **الأهداف البحثية** (غير مثبتة) و**القدرات** (لا تُثبت إلا بالقياس).

---

## 1. Purpose

NOVA AI is a project to build an **AI-Native Computing System**: a complete compute stack designed from the outset to be operated by AI agents through organised, typed interfaces, and capable of running and training neural models on CPU-only, RAM-constrained machines.

It comprises:

1. **A public agent interface** — discovery, structured requests, session control, structured errors, events and metrics.
2. **A request contract** — a typed, versioned document describing intent, validated before anything executes.
3. **A central internal representation** — the NOVA IR: a typed, self-describing, non-Turing-complete dataflow graph.
4. **A project-owned core** — compiler, optimiser, native code generation, runtime, and the memory, tensor, inference, training, dataset and quantisation engines.
5. **An optional textual surface language** — for debugging, testing and expressing expectations. Not required to use NOVA.

The project is judged by **measured evidence**. No design intent is a capability.

## 2. Problem statement

| # | Constraint | Effect today |
|---|---|---|
| P1 | Weight residency in RAM | Large models do not fit on 4 GB devices |
| P2 | KV-cache growth | Long contexts exhaust the memory budget before weights do |
| P3 | CPU-bound matrix work | Token throughput is bounded by the CPU; GPU is unavailable on the target devices |
| P4 | Training memory | Activations, gradients and optimiser states exceed small-device budgets |
| P5 | Copy and allocation overhead | General-purpose stacks allocate and copy far more than the algorithm needs |
| P6 | Opaque machine-facing surfaces | Generic frameworks give an AI agent no structured, discoverable API to program against |
| P7 | Heterogeneous CPUs | A single kernel path either assumes AVX2 or is unusably slow |
| P8 | Unauditable machine behaviour | When an agent causes a failure, the cause is often not reconstructible |

NOVA addresses P1–P8 at the level of the interface, the IR, the runtime and the kernels — not by wrapping an existing engine.

## 3. Goals

| ID | Goal | Measured by |
|---|---|---|
| **G0** | **The organised interface is the primary way to use NOVA** | An agent completes a task using discovery + structured requests only, with no code generation |
| G1 | Run a local AI model with minimal RAM | Peak RSS, weight bytes, tokens/s on the defined hardware profiles |
| G2 | Train a neural model from scratch on CPU | steps/s, peak RSS, convergence on a fixed dataset |
| G3 | High CPU efficiency | GEMM throughput, tokens/s, allocation overhead, memory-bandwidth utilisation |
| G4 | Independence | No LLVM, PyTorch, llama.cpp or TensorFlow in any core execution path |
| G5 | Machine-auditable behaviour | Every IR op traceable to a request field; every failure a stable code |
| G6 | Support for old and new hardware | Per-profile behaviour with a mandatory fallback chain |
| G7 | Long-term optional self-hosting | IR self-description; compiler expressible in the optional surface language; reproducible rebuild |

### 3.1 Goal priority (conflict resolution)

```
G4 (independence) > G0 (interface primacy) > G1/G2 (memory & training) > G3 (speed) > G5 (auditability) > G6 (breadth)
```

Rationale: a fast engine that is a wrapper is not NOVA; a NOVA that fits in memory is worth more than one that is marginally faster but exhausts the budget; and a system an agent cannot drive or audit is not an AI-native system.

### 3.2 Explicit non-goals for the first usable version

* GPU/CUDA execution (may be explored as an optional backend; never a dependency).
* Distributed or multi-device training.
* Image, audio or multimodal architectures beyond text.
* A package registry or ecosystem (v1 uses a local capability catalogue).
* Windows support before the platform-expansion phase.
* A committed grammar for the optional surface language.

## 4. Target hardware classes

| Profile ID | Class | CPU | RAM | SIMD | Notes |
|---|---|---|---|---|---|
| `HP-LEGACY` | Old desktop/laptop | Core 2 Duo class | 2–4 GB | SSE2 only | Correctness and efficiency floor |
| `HP-SKY` | **Primary lab** | Intel Core i5-7200U (2C/4T) | 16 GB | SSE2, SSE4.2, AVX, **AVX2 + FMA** | Main development and benchmark target |
| `HP-MODERN` | Modern desktop | Recent Intel/AMD | 16–32 GB | AVX2, optionally AVX-512 | Performance ceiling |
| `HP-ARM` | ARM64 | A-series / Snapdragon | 4–8 GB | NEON | Later phase |
| `HP-TINY` | Constrained | Any x86-64 | 2 GB | Any | "Does it run at all" target |

The reference machine supports **AVX2 but not AVX-512**. AVX-512 is an optional future target for devices that support it; it is out of scope for phases 1–9.

## 5. Functional requirements

### 5.1 Agent interface and discovery

| ID | Requirement |
|---|---|
| A1 | A public interface exposing discovery, request submission, status, results, cancellation, events and session control |
| A2 | A capability document (`nova.capabilities/1`) enumerating operations, types, constraints, formats, quantisation schemes, benchmarks and the hardware profile |
| A3 | The capability-first rule: a client may only use what the catalogue publishes; anything else is rejected with a stable code |
| A4 | Machine-readable output for every operation, with schema ids and version fields |
| A5 | Read-only inspection of the IR that was built for a request |
| A6 | An in-process typed core as the normative transport, with an optional local IPC extension |
| A7 | No embedded LLM or agent host in the core |

### 5.2 Structured request contract

| ID | Requirement |
|---|---|
| R1 | A versioned, self-describing request envelope with intent, requirements, resources, seed and payload |
| R2 | Intents covering model description, graph building, inference configuration, training configuration, benchmarking and inspection |
| R3 | Exactly one canonical encoding per request; the same logical request yields the same bytes |
| R4 | Forward compatibility: unknown optional fields ignored, unknown enum values rejected with a version-naming code |
| R5 | A validation pipeline whose stage order is fixed and deterministic |
| R6 | Rejection of any request containing IR-level structures, raw pointers or unbounded work |
| R7 | Provenance: every IR op records the request field that produced it |

### 5.3 NOVA IR

| ID | Requirement |
|---|---|
| I1 | A typed, self-describing, non-Turing-complete dataflow graph |
| I2 | A closed type lattice with explicit conversion rules and no implicit narrowing or integer↔float conversion |
| I3 | Region kinds `tensor_graph`, `control_region`, `train_loop`, `orchestration`, `data_source`, `safepoint` |
| I4 | Mandatory static bounds on every loop and a capped nesting depth |
| I5 | A complete type table, resource declarations, schema versions and a capability manifest in every module |
| I6 | External artefacts referenced by identifier, hash algorithm, hash, explicit version and size — never by trusted path |
| I7 | Complete static validation with stable error codes |
| I8 | Deterministic semantics with an explicit reduction-order policy |
| I9 | One canonical serialisation producing byte-identical output for the same logical module |

### 5.4 Compiler and optimiser

| ID | Requirement |
|---|---|
| C1 | A deterministic pipeline from a validated request to IR, with no AI involvement in any semantic decision |
| C2 | Multi-error reporting; never an abort on invalid input |
| C3 | A pass framework in which every pass has a correctness obligation and a before/after measurement before being enabled by default |
| C4 | Passes covering constant folding, dead-code elimination, common-subexpression elimination, shape specialisation, layout selection, elementwise and operator fusion, quantisation-aware folding, memory planning and allocation hoisting |
| C5 | Kernel selection and a phased native code generation path — kernel synthesis first, whole-program backend later and optional |
| C6 | An allow-list governing which fusion patterns agent-submitted graphs may use |
| C7 | A CLI and library surface emitting the `nova.*/1` JSON documents |

### 5.5 Runtime

| ID | Requirement |
|---|---|
| T1 | NOVA ABI v0 between compiled artefacts and the runtime, versioned independently of the toolchain |
| T2 | Execution of every IR region kind, with explicit resource acquisition and release |
| T3 | A fair thread scheduler, cancellation at safepoints, and a per-session resource envelope |
| T4 | Capability enforcement at runtime, with a manifest check before execution starts |
| T5 | Structured error propagation and fatal-fault reporting that never corrupts silently |
| T6 | Event and metric collection feeding the benchmark engine |

### 5.6 Memory engine

| ID | Requirement |
|---|---|
| M1 | Explicit, budgeted, deterministic ownership with no garbage collector |
| M2 | A hierarchical budget with pre-flight reservation, so unaffordable work is refused before it starts |
| M3 | Memory-pressure detection with a documented, reported degradation ladder |
| M4 | Safe failure through a structured `OutOfBudget` error carrying requested versus available bytes |
| M5 | Bump arenas, fixed-size pools, aligned allocation, and an mmap-backed file-backed weight arena with lazy paging |
| M6 | A paged KV cache with prefix sharing and optional quantised KV |
| M7 | Allocator metrics: allocation count, bytes reserved and peak, reuse ratio |

### 5.7 Tensor engine

| ID | Requirement |
|---|---|
| X1 | A tensor descriptor with row-major base layout plus blocked and panel layouts |
| X2 | A Scalar reference implementation as the numeric oracle for every operation |
| X3 | SSE2 and AVX2 kernel tiers selected by runtime CPU feature detection, with a mandatory AVX2 → SSE2 → Scalar fallback chain |
| X4 | An operation catalogue covering elementwise, reduction, normalisation, activation, matrix multiplication, attention, positional encoding, gathering, casting and quantisation |
| X5 | Blocking and threading tuned for both the prefill (GEMM) and decode (GEMV) regimes |
| X6 | Published numerical tolerances per operation class, and cross-tier agreement within them |
| X7 | An autotuning interface whose results may never change outcomes beyond tolerance |

### 5.8 Inference engine

| ID | Requirement |
|---|---|
| F1 | Model loading by mmap with per-section checksum verification and artefact hash checking |
| F2 | A native byte-level BPE tokenizer with no external dependency |
| F3 | **Separate prefill and decode execution paths** with distinct cost profiles |
| F4 | Decoder-only transformer support: RMSNorm, RoPE, GQA/MQA, SwiGLU, optional tied embeddings |
| F5 | Paged KV cache with eviction, prefix sharing, sliding window and context shifting |
| F6 | Sampling strategies with a mandatory explicit seed |
| F7 | Metrics: TTFT, prefill tokens/s, decode tokens/s, load time, peak RSS, KV bytes |

### 5.9 Training engine

| ID | Requirement |
|---|---|
| D1 | Reverse-mode automatic differentiation over an explicit differentiable operation set |
| D2 | Optimisers: SGD with momentum, Adam, AdamW, RMSprop, with f32 master weights |
| D3 | A streaming dataset pipeline with batching, bucketing, shuffling and prefetch |
| D4 | Gradient accumulation, micro-batching and activation checkpointing |
| D5 | Atomic, checksummed checkpoints with optimizer state, RNG state and a data cursor |
| D6 | Resume equivalence: a resumed run must reproduce the uninterrupted trajectory within tolerance |
| D7 | Stability controls: gradient clipping, NaN/Inf detection, learning-rate schedules, mixed-precision policy |

### 5.10 Dataset engine

| ID | Requirement |
|---|---|
| S1 | Streaming shard access with never-full materialisation |
| S2 | Tokenisation, batching by token budget, length bucketing and prefetch |
| S3 | Deterministic shuffling driven by an explicit seed |
| S4 | A data cursor that supports exact resume |

### 5.11 Quantisation engine

| ID | Requirement |
|---|---|
| Q1 | FP32, FP16, BF16, INT8, INT4 storage with a documented scheme registry |
| Q2 | Calibration and dequantisation procedures |
| Q3 | Accuracy evaluation as a measured procedure; lower precision is never treated as automatically better |
| Q4 | Quantisation-aware folding that may not alter results beyond tolerance |

### 5.12 CPU intelligence and adaptive intelligence

| ID | Requirement |
|---|---|
| H1 | One-time detection of CPU features, cache sizes, core counts and available memory |
| H2 | A canonical Hardware Profile used as the dispatch and cache key |
| H3 | Adaptive selection of kernel, quantisation scheme, batch size, cache policy and context limits from the profile |
| H4 | Thermal and pressure awareness, with safe fallbacks on unknown hardware |

### 5.13 AutoTuning

| ID | Requirement |
|---|---|
| U1 | Candidate enumeration per operation and shape class |
| U2 | Measurement with repetition, a per-profile cache, and stability checks |
| U3 | A guarantee that tuning cannot change numerical outcomes beyond tolerance |

### 5.14 Model and data formats

| ID | Requirement |
|---|---|
| V1 | `.nvm` model containers carrying metadata, architecture, tensor directory, quantisation metadata and integrity data |
| V2 | `.nvt` tokenizers, `.nvd` datasets and `.nvc` training checkpoints |
| V3 | Independent versioning per format, with forward-compatible readers |
| V4 | Validation before any mapping, including overflow-safe arithmetic and budget checks |
| V5 | An explicit convention of a four-byte magic plus a version byte, little-endian, with per-section CRC32C |

### 5.15 Optional surface language

| ID | Requirement |
|---|---|
| L1 | Specified at requirement level only; **no grammar is committed in Phase 0** |
| L2 | A projection onto the same type lattice and effect set as the request schema and the IR |
| L3 | The ability to express the same computation as a Structured Request, differentially testable against it |
| L4 | Deterministic canonical formatting, so generated code can be diffed |
| L5 | No requirement on the system's usability — NOVA must work without it |

### 5.16 Security model

| ID | Requirement |
|---|---|
| E1 | An explicit trust boundary between the AI Model, the Agent Host and NOVA |
| E2 | A capability model in which effects are declared, granted and enforced, never silently downgraded |
| E3 | Bounded decoders and hardened validators that never panic on malformed input |
| E4 | Validation of every external file before mapping, with safe rejection of hostile files |
| E5 | Session isolation, resource envelopes and optional process-level sandboxing for untrusted workloads |
| E6 | An audit trail linking every op to the request field that produced it |

### 5.17 Benchmark engine

| ID | Requirement |
|---|---|
| B1 | A fixed, versioned benchmark catalogue with published ids |
| B2 | Identical conditions across comparisons, with repeated runs and reported variance |
| B3 | Result artefacts carrying a run id, profile, toolchain versions, revision, seeds and raw samples |
| B4 | A rules-based harness that prevents favourable-seed and mismatched-model comparisons |

## 6. Non-functional requirements

| ID | Requirement | Target |
|---|---|---|
| N1 | Compiler and validator correctness | No miscompilation in the differential corpus; no panic on fuzzed input — measured, not asserted |
| N2 | Frontend throughput | A request-validation rate that keeps the agent loop interactive on `HP-SKY` — to be calibrated |
| N3 | Runtime overhead | A runtime service call should cost a small, measured, constant number of nanoseconds — to be calibrated |
| N4 | Allocation overhead | Pooled-buffer reuse in the steady state — to be calibrated |
| N5 | Memory safety | A NOVA program cannot exceed its budget without a structured refusal |
| N6 | Determinism | Same source and toolchain version → byte-identical artefacts; same seed and reduction order → identical results |
| N7 | Reproducible measurement | Every result records profile, toolchain versions, revision, seeds, command line and raw samples |
| N8 | Portability | No CPU-specific behaviour in the semantic layer; SIMD confined to dispatch boundaries |

All numeric thresholds are **PROPOSED** until ratified with `ROADMAP.md` (ADR-0011).

## 7. Acceptance criteria

### 7.1 Research targets — not capabilities

| ID | Target | Status |
|---|---|---|
| R-1B-4GB | Load and run a 1 B-parameter INT4 model on a 4 GB device at a defined context length, with peak RSS measured | **Target — unproven** |
| R-TRAIN-4GB | Train a small model from scratch entirely within 4 GB RAM, with a documented steps/s and convergence curve | **Target — unproven** |
| R-LEGACY | Meet a defined tokens/s floor on `HP-LEGACY` for a fixed small model | **Target — unproven** |
| R-SPEED | Match or exceed an external reference engine's decode throughput on `HP-SKY` for the same model and quantisation | **Target — unproven** |
| R-SELFHOST | Express the compiler's algorithms in the optional surface language and rebuild reproducibly | **Target — unproven, suspended** |

### 7.2 Proven-capability criteria

A feature is "done" only when:

* every optimiser pass has a unit test **and** a before/after measurement;
* every tensor operation agrees with the Scalar reference within its published tolerance;
* every format reader rejects malformed and truncated input without crashing;
* every claimed throughput number exists in `bench/results/` with a run id;
* the Semantic Reference and the production path agree within tolerance across the differential corpus;
* the capability document publishes exactly the constraints the validator enforces.

## 8. Deliverable formats

| Deliverable | Format |
|---|---|
| Structured request | `nova.request/1` (JSON) · `NRQ\x01` (binary) |
| Capability document | `nova.capabilities/1` |
| Result document | `nova.request.result/1` |
| Error document | `nova.error/1` |
| Event document | `nova.events/1` |
| Session document | `nova.session/1` |
| IR inspection | `nova.ir/1` |
| Formatter output | `nova.fmt/1` |
| IR container | `.nir` (`NIR\x01`) |
| Model / tokenizer / dataset / checkpoint | `.nvm` / `.nvt` / `.nvd` / `.nvc` |
| Surface language source | `.nv` (optional component) |
| Benchmark result | JSON plus Markdown |

## 9. Constraints

| ID | Constraint |
|---|---|
| X1 | No LLVM, PyTorch, llama.cpp or TensorFlow in any core execution path; usable only as build tools, test oracles or comparison baselines, with the use recorded |
| X2 | The compiler never consults an AI model to decide what a program means |
| X3 | No GPU is required for any success criterion |
| X4 | Phase 0 produces no executable code |
| X5 | Reference machine: i5-7200U / 16 GB / Nobara Linux 44 |
| X6 | Bootstrap language limited to Rust `std` plus `libc` for the toolchain and runtime core; the engine and kernel language policy is open (ADR-0028) |
| X7 | Project components are licensed Apache-2.0 |
| X8 | The surface language is optional and must never become a prerequisite for using NOVA |
| X9 | Clients may not author IR; all IR enters through validation |

## 10. Stakeholders and roles

| Role | Entity | Responsibility |
|---|---|---|
| Architecture owner | Project lead | Ratifies ADRs, approves phase gates |
| Engineering agent | OpenCode agent | Implements to spec, keeps `STATE.md` current |
| Agent consumer | External AI agents and hosts | Drive NOVA through the Agent Interface |

## 11. Requirement traceability

| Group | Specified in | Verified by |
|---|---|---|
| A1–A7 | `NOVA_AGENT_INTERFACE_SPEC.md`, `AGENT_CAPABILITY_DISCOVERY_SPEC.md` | `tests/agent/`, capability-document conformance |
| R1–R7 | `STRUCTURED_REQUEST_SCHEMA.md` | `tests/request/`, canonical-form tests |
| I1–I9 | `NOVA_IR_SPEC.md`, `spec/ir/nir-format.md` | `tests/ir/`, region-legality tests |
| C1–C7 | `COMPILER_SPEC.md` | `tests/compiler/`, per-pass benchmarks |
| T1–T6 | `RUNTIME_SPEC.md` | `tests/runtime/` |
| M1–M7 | `MEMORY_ENGINE_SPEC.md` | `tests/memory/`, budget and pressure tests |
| X1–X7 | `TENSOR_ENGINE_SPEC.md` | `tests/tensor/`, tolerance and cross-tier matrices |
| F1–F7 | `INFERENCE_ENGINE_SPEC.md` | `tests/inference/`, end-to-end model runs |
| D1–D7 | `TRAINING_ENGINE_SPEC.md` | `tests/training/`, resume-equivalence test |
| S1–S4 | `TRAINING_ENGINE_SPEC.md`, `MODEL_FORMAT_SPEC.md` | `tests/data/` |
| Q1–Q4 | `MODEL_FORMAT_SPEC.md`, `TENSOR_ENGINE_SPEC.md` | `tests/quant/`, accuracy evaluations |
| H1–H4, U1–U3 | `TENSOR_ENGINE_SPEC.md` | `tests/dispatch/`, autotuning stability tests |
| V1–V5 | `MODEL_FORMAT_SPEC.md` | `tests/format/`, malformed-input fuzzing |
| L1–L5 | `SURFACE_LANGUAGE_SPEC.md` | Deferred with the component |
| E1–E6 | `SECURITY_MODEL.md` | `tests/security/`, review checklist |
| B1–B4 | `BENCHMARK_PLAN.md` | `bench/` harness and result archive |

## 12. Change control

1. Any change to this document requires a new version, a rationale, and an ADR when it affects architecture.
2. Spec and implementation changes land together; no spec may lag the implementation by more than one phase.
3. `STATE.md` records the accepted spec version per document.
4. No completion claim is made without a filesystem verification recorded in `STATE.md` §5.
