# ROADMAP — NOVA AI

**Document ID:** NOVA-RM-001
**Version:** 0.2 (Phase 1)
**Status:** Phase ladder accepted as a plan; the numeric gates are **Approved — project lead, 2026-11-14** (ADR-0011)
**Date:** 2026-11-13
**Depends on:** `PROJECT_SPEC.md`, `ARCHITECTURE.md`
**Related ADRs:** ADR-0011, ADR-0012, ADR-0014, ADR-0016, ADR-0017

> **AR:** 11 مرحلة، لكل واحدة بوابة دخول وبوابة خروج قابلة للتحقق. **لا مرحلة تُفتح قبل اجتياز بوابة سابقتها.** الأرقام في هذا المستند **معتمدة من القائد (2026-11-14)** (ADR-0011)؛ يبقى القياس مطلوبًا قبل تسجيل أي ادعاء كمتحقق.
>
> **EN:** Eleven phases, each with a checkable entry and exit gate. **No phase opens before the previous one's gate is passed.** The numbers in this document are **Approved by the project lead, 2026-11-14** (ADR-0011); measurements remain required before any claim is recorded as achieved.

---

## 1. Phase map

| Phase | Name | Primary output |
|---|---|---|
| 0 | AI-Native Architecture Foundation | The Phase 0 document set and the ratified decision record |
| 1 | Agent Interface, Schema and Discovery | An agent can discover, compose, be rejected, and observe — against a stub executor |
| 2 | IR Foundation and Semantic Reference | A self-describing IR with a reference implementation that executes it |
| 3 | Request→IR Builder and Benchmark Harness | Validated requests lower to IR; the measurement infrastructure exists |
| 4 | Runtime and Memory Engine | Budgeted, pressure-aware, safely failing execution |
| 5 | Tensor Engine | Scalar reference, SSE2 and AVX2 kernels with published tolerances |
| 6 | Model Format and Inference | A real model runs, with prefill and decode measured separately |
| 7 | Training Engine and Dataset | A small model trains from scratch and resumes exactly |
| 8 | Optimisation Stack and Kernel Synthesis | Adaptive selection, autotuning, quantisation, fusion and native kernels |
| 9 | Optional Surface Language and Self-Hosting | The optional surface, and the self-hosting question answered with measurements |
| 10 | Platform Expansion | ARM64, then Windows, then Android — each behind its own gate |

## 2. Phase details

### Phase 0 — AI-Native Architecture Foundation

| | |
|---|---|
| **Purpose** | Convert the vision into a coherent, ratified set of specifications. |
| **Entry** | The founding brief. |
| **Tasks** | Write the specification set; record the decisions; establish the manifest; verify consistency and links. |
| **Exit** | All 57 tracked files present and non-empty; no broken internal links; every ADR classified with evidence; consistency audit closed; no code; no capability claims. |
| **Effort** | Documentation only. |
| **Risk** | Scope creep into implementation. Mitigation: the no-code constraint, enforced by the manifest and by the absence of any `crates/` directory. |
| **Status (2026-11-14)** | **Audited 2026-11-14 (S-ALL).** No code; `PHASE0_REPORT.md` unchanged. |

### Phase 1 — Agent Interface, Schema and Discovery

| | |
|---|---|
| **Purpose** | Make the organised interface real. |
| **Entry** | Phase 0 exit criteria met and the Phase 0 report reviewed. **Met on 2026-11-13** — the project lead reviewed `PHASE0_REPORT.md` and ruled on the fourteen open decisions; see `STATE.md` §2.1. |
| **Tasks** | Implement `nova.capabilities/1`; the request deserialiser and canonical writer; the validation pipeline with the error registry; session lifecycle with grants and budgets; the event stream; the in-process API and the optional IPC transport; the stub executor. |
| **Exit** | An agent completes discovery → compose → submit → observe → structured error using only the published catalogue; the capability document publishes exactly the constraints the validator enforces; every rejection carries a registered code. |
| **Effort** | Substantial. |
| **Risk** | The interface becomes a thin wrapper over an internal API and drifts from what agents actually need. Mitigation: the capability-first rule and an external-agent usability review before the gate. |
| **Status (2026-11-13)** | **Accepted 2026-11-13 — see `PHASE1_REPORT.md` and `STATE.md`.** W1 recorded the ruling and established the Rust workspace (13 crates, zero external dependencies). W2…W7 implemented the seven remaining crates: `nova-types`, `nova-canonical`, `nova-errors`, `nova-request`, `nova-budget`, `nova-capabilities`, `nova-session`, `nova-events`, `nova-validate` and `nova-agent-interface`. W8 implemented `nova-ipc` (the optional stdio JSON-RPC extension of NOVA_AGENT_INTERFACE_SPEC §2.2 — in-process parity proven), `nova-stub-executor` (the production stub: deterministic, engine-free) and `nova-conformance` (six conformance suites, exit criteria as tests). The Phase 1 exit criteria are recorded as evidence in `STATE.md` (T-64…T-71) and are **functional**, not numeric, because the benchmark harness lands in Phase 3 and no Phase 1 result may be presented as a performance or capability claim (ADR-0011). Phase 2 does not open until the project lead orders it. **Audited 2026-11-14 (S-ALL).** |

### Phase 2 — IR Foundation and Semantic Reference

| | |
|---|---|
| **Purpose** | Establish the central contract. |
| **Entry** | Phase 1 exit criteria met. |
| **Tasks** | The IR schema and type lattice; region kinds and their bounds; the validator; the `.nir` container; the canonical writer; the `nova-vm` semantic reference interpreter; provenance records. |
| **Exit** | A module can be analysed and validated standalone from its `.nir` alone; the reference interpreter executes it; the canonical writer is byte-stable; every validation rule rejects with a registered code. |
| **Effort** | Substantial. |
| **Risk** | The IR grows into a general-purpose language. Mitigation: the region-kind boundary list, and the rule that a new region kind requires an ADR. |
| **Status (2026-11-13)** | **Accepted 2026-11-13** — see `PHASE2_REPORT.md` and `STATE.md`. P-W1…P-W5 delivered the IR core (lattice, module model, validator, `.nir` container, `nova-vm` reference interpreter) and the exit-criteria evidence; the project lead accepted the phase on the strength of it. Phase 3 does not open until the project lead orders it explicitly. **Audited 2026-11-14 (S-ALL).** |

### Phase 3 — Request→IR Builder and Benchmark Harness

| | |
|---|---|
| **Purpose** | Connect the public contract to the internal representation, and start measuring. |
| **Entry** | Phase 2 exit criteria met. |
| **Tasks** | The IR builder with provenance; the optimiser framework with the first passes; legalisation and kernel selection; the benchmark catalogue, harness and result format; the environment capture. |
| **Exit** | A valid request produces an IR module with complete provenance; every optimiser pass has a correctness obligation and a measurement; the benchmark harness produces a result artefact with a run id. |
| **Effort** | Substantial. |
| **Status (2026-11-13)** | **Accepted 2026-11-13 — see PHASE3_REPORT.md and STATE.md.** P3-W1…P3-W7 delivered the IR builders (`build_graph`, `configure_inference`, `configure_training`, `describe_model`, `run_benchmark`, `inspect`) with provenance, the optimizer framework with `OP-CONST`, `OP-DCE`, `OP-CSE`, `OP-SHAPE-SPEC` (registered, disabled), the legalisation plan and the kernel-selection table (descriptors only — no code is generated), and the benchmark harness with its §8 result artefacts. Phase 3 accepted by the project lead on 2026-11-13, with one exit criterion — "every optimiser pass has a correctness obligation and a measurement" — reported as **not met** (no measurement has been recorded; `STATE.md` `O-phase3-04` stays open); Phase 4 does not open until the project lead orders it explicitly. **Audited 2026-11-14 (S-ALL).** |

### Phase 4 — Runtime and Memory Engine

| | |
|---|---|
| **Purpose** | Make execution safe, budgeted and observable. |
| **Entry** | Phase 3 exit criteria met. |
| **Tasks** | The runtime and the NOVA ABI; the graph runner; arenas, pools and the weight arena; the hierarchical budget with pre-flight reservation; memory-pressure detection and the degradation ladder; cancellation and safepoints. |
| **Exit** | A workload that cannot fit its budget is refused with a structured `OutOfBudget` error rather than an out-of-memory kill; a degraded run reports what was degraded; session teardown releases everything. |
| **Effort** | Large. |
| **Risk** | Memory behaviour is tuned on one machine only. Mitigation: the `HP-TINY` profile and a `HP-LEGACY` build path in the benchmark plan. |
| **Status (2026-11-13)** | **Accepted 2026-11-13 — see PHASE4_REPORT.md and STATE.md.** Re-audited 2026-11-14 — see `PHASE4_REPORT.md` §10; acceptance unchanged (2026-11-13). The runtime core and the memory-engine foundation landed (`nova-runtime`): the NOVA ABI v0 semantic contract, the allocator facade over the hierarchical ledger, the arena/pool/aligned/scratch/fallback paths and the counters. The **graph runner** landed with them: the execution zones per region kind, the readiness rule, the pre-flight reservation, the cooperative cancellation, the resource registry, the event trace and the teardown accounting. **P4-W3 added** the streaming weight arena (no `mmap`; CRC-checked chunks charged as residency) and the paged KV cache (token-sized pages with prefix sharing by content hash, copy-on-write, LRU eviction). **P4-W4 added** memory-pressure management and the degradation ladder (prefetch → batch → context → quant → refuse), each step a `nova.events/1` warning carrying `NOVA4014`. The binary ABI surface is deferred (`STATE.md` `O-phase4-01`). No engine, no thread, no scheduler execution, no measurement. Phase 5 opens only by order of the project lead. **Audited 2026-11-14 (S-ALL).** |

### Phase 5 — Tensor Engine

| | |
|---|---|
| **Purpose** | Make the arithmetic fast and provably correct. |
| **Entry** | Phase 4 exit criteria met. |
| **Tasks** | The tensor descriptor and layouts; the operation catalogue; the Scalar reference for every operation; the SSE2 and AVX2 tiers; the dispatch table and tier forcing; blocking and threading; the tolerance tables. |
| **Exit** | Every operation agrees with the Scalar reference within its published tolerance; the tiers agree with each other; the fallback chain is exercised on every profile. |
| **Effort** | Large. |
| **Risk** | Optimisation for one shape class only. Mitigation: shape-class-aware dispatch and the autotuning interface. |
| **Status (2026-11-14)** | **Accepted with recorded conditions (2026-11-14) — see PHASE5_REPORT.md §15.** `nova-tensor` landed: the tensor descriptor (`Tensor<T>`, `Shape`, `Layout`, `DataType`/`TensorElement`) plus `TensorView`/`TensorViewMut` zero-copy views (P5-W1). **P5-W2 added** SSE2 kernels for arith (`add`, `sub`, `mul`, `div`, `neg`, `abs`, `min`, `max`) and reduce (`sum`, `mean`), the SSE2 + Scalar dispatch table (`Policy::{Auto, ForceScalar, ForceSse2}`, `Tier::{Scalar, Sse2}`), SSE2 availability detection via `std::arch::is_x86_feature_detected!("sse2")`, and refusal `NOVA6004` when SSE2 is forced but unavailable. **P5-W3 added** AVX2 kernels for the same arith and reduce operations, extended the dispatch table to three tiers (`AVX2 → SSE2 → Scalar`) via `Policy::{Auto, ForceScalar, ForceSse2, ForceAvx2}`, `Tier::{Scalar, Sse2, Avx2}`, AVX2 availability detection via `std::arch::is_x86_feature_detected!("avx2")`, and refusal `NOVA6004` when AVX2 is forced but unavailable. **P5-W4 added** threading & blocking: fixed-size thread pool (one worker per physical core) with `parallel_for` over output tiles and `Barrier` for region boundaries; GEMM 64x64 tiles with K-blocking 256 and separate GEMV path; `ReduceOrder::{Deterministic, Fast}` (default deterministic). **P5-W5 added** operator fusion (`FusedChain` for elementwise chains), adaptive intelligence (`AdaptiveIntelligence` with `HardwareProfile` and kernel selection), auto-tuning (`Autotuner` with candidate kernels, measurement, per-profile caching), and quantization calibration (`calibrate` for `int8_sym`, `int4_sym_g128`, `int4_affine_g64` scales with `NOVA8023` refusal). **P5-W6 added** the benchmark harness reworked to the `nova.bench-result/1` result schema: the paired runner (pass-enabled vs pass-disabled) executed through the `nova-vm` reference interpreter, raw samples per arm (nanos from the injected clock, operations, allocation count, in-memory artefact bytes, warm-ups flagged), the §8 artefact set (`result.json` source of truth, `summary.md`, `env.json`, `command.txt`, `stdout.log`) under `bench/results/<date>/<profile>/<benchmark-id>/`, deterministic FNV-1a-64 run ids, and environment capture (CPU features, total/available RAM, `rustc`/`cargo` versions, git revision). No measurement engine, no engine benchmark, no `.nir` on disk, no performance claim. **P5-W7 added** the Phase 5 closure: `PHASE5_REPORT.md` — delivered for review, not accepted; the exit criteria are recorded honestly (R3 and B1–B3 are not met in full); no engine, no kernel beyond the listed ones, no AVX-512. **Repair pass (v1.1)**: the SSE2/AVX2 kernels are real `_mm_add_ps`/`_mm256_add_ps`-class intrinsics (remainder tails handled; availability-checked safe wrappers); fusion is a lanewise single-pass fused kernel with a 1e-6-relative fallback to the unfused path; the autotuner measures candidates (`std::time::Instant`, warm-up + 9 timed repetitions, median) and caches per (shape class, profile); GEMM/GEMV run on the central thread pool (no ad-hoc threads; job count capped by pool size); the **proposed** tolerance table is `TENSOR_ENGINE_SPEC.md` §7 (elementwise `1e-6`); **HP-LEGACY is simulated** (`--features legacy-mode`, `legacy_simulation` suite) and **HP-TINY is exercised under a cgroup v2 2 GiB scope**. Activation/normalisation/attention kernels are implemented (R1–R4; `O-phase5-03` addressed). **W1 added** constitutional coherence: the tolerances of every crate literal point at `TENSOR_ENGINE_SPEC.md` §7 (`1e-6` elementwise); `OP-DCE` is strict (unknown/unparseable op is not pure); the Phase 4 acceptance is recorded uniformly (`PHASE4_REPORT.md` §Status «Accepted — project lead, 2026-11-13»; `STATE.md` header/§1.2.1/§3.3/T-rows; ROADMAP unchanged). **W2 added** the `nova-core` OS-boundary crate: the audited layer `ARCHITECTURE.md` §3.5/§10, `ADR-0002` §2.2, `ADR-0007` §2.4, `ADR-0010` §2.2 and `PROJECT_SPEC.md` X6 require — `procfs`/`sysfs`/`cmd`/`fs`; every direct OS access in the workspace relocated into it (hardware/memory-pressure/weight-arena/bench-harness); enforced by a workspace boundary scan test (`tests/boundary.rs`). **W3 added** the vertical spine: `agent → validate → IR → nova-vm → result(ok:true)` executes end to end in `crates/nova-conformance/tests/spine_vertical.rs` through the new `nova-vm-executor` crate (`NovaVmExecutor`); the `Executor` trait now carries the validated document; no stub is on this path; other intents are refused honestly (`NOVA7003`). **W1 added** constitutional coherence (§7 is the single tolerance source; `OP-DCE` strict; the Phase 4 acceptance recorded uniformly); **W2 added** the `nova-core` audited single OS boundary (`/proc`, `/sys`, `std::fs`, `std::process::Command`, `std::env::var*` — everything relocated into it; workspace scan enforced). **Accepted with recorded conditions (2026-11-14) — project lead.** §15 of `PHASE5_REPORT.md` records the decision verbatim with the eight conditions: §7 stays proposed (not ratified); B2 met at unit level only (no native engine); B3 met locally only (publication undecided); B4 partial (no autotuned production path); R3 partial (HP-SKY local, HP-LEGACY/HP-MODERN simulated, HP-TINY cgroup; **HP-ARM deferred to Phase 10 (ADR-0027)**); Phase 6 stays closed without explicit lead order; open items unchanged (O-03, O-phase4-01/02, O-phase3-04); this is not a production-readiness declaration — only the Tensor Engine was delivered. `PHASE5_REPORT.md` v1.8 records W1/W2/W3/W4, R1, R2, R3, R4, R5, R6 and R7 and the exit-criteria verdicts. `0226e7a` R1 — activation/normalization kernels; R2 (`183a01b`) — `nova-vm` delegates its f32 `arith.*`/`reduce.sum|mean` path to `nova-tensor`, bitwise-proven; **R3 (`2706895`)** — catalogue completion: `act.swiglu`, `rope.apply`/`rope.rotate_half`, `attn.scaled_dot_product`/`attn.causal_mask`/`attn.grouped` (GQA/MQA), all forced-SIMD requests refused `NOVA6004`; all four active optimizer passes measured once each on HP-SKY — local observations of the host, **not published claims** — `O-phase3-04` partially closed. **R4** — `norm.batch` (population variance per feature column across the batch; `NOVA2005` zero batch) and **`modern-mode`** (HP-MODERN *detection* simulation; `avx512f_available()` ⇒ true; `host_tier()`/`Policy::Auto` serve the `Avx512f` tier **via the AVX2 kernels — no AVX-512 instruction exists or executes**; features mutually exclusive via `compile_error!`; `legacy-mode` untouched). **B1 Met** (full catalogue families exist including `norm.batch`); **B2 Met at unit level** (nova-vm → nova-tensor bridge bitwise-proven; no native engine exists); **B3 Met, locally only** (4 passes × 1 measurement; nothing published); **B4 Partial** (selection via profile; no autotuned production path). **R3 Partial** (HP-SKY local observation, HP-LEGACY simulated, HP-MODERN simulated, HP-TINY cgroup; **HP-ARM pinned as unavailable — AArch64 is a later platform target (`ADR-0027`); unsupported on this host**). **No AVX-512, no GPU, no engine. v1.8: R7 — catalogue closure — `reduce.argmax`/`reduce.argmin` implemented (first-max / first-min, ties to first occurrence — lead ruling 2026-11-14); `nova-vm`'s f32 arg lanes delegate to `nova-tensor` bitwise; §7 gains one exact row (additions only). Audit complete and catalogue complete; the only open items are the lead's rulings (§7 ratification, Phase 5 acceptance). Phase 5 NOT accepted.** **Audited 2026-11-14 (S-ALL).** **§7 ratified (2026-11-14).** |

### Phase 6 — Model Format and Inference

| | |
|---|---|
| **Purpose** | Run a real model. |
| **Entry** | Phase 5 exit criteria met. |
| **Tasks** | The `.nvm` reader; the byte-level BPE tokenizer; the prefill path (GEMM) and the decode path (GEMV); the paged KV cache; sampling with an explicit seed; inference metrics. |
| **Exit** | A model runs end to end; prefill and decode throughput are measured separately; peak RSS and load time are recorded; the output is reproducible for a fixed seed. |
| **Effort** | Large. |
| **Risk** | The 1B/4 GB target is treated as a commitment. Mitigation: it stays labelled a research target and is reported as achieved or not achieved with a run id. |
| **Status (2026-11-14)** | **Accepted with recorded conditions (2026-11-14) — see PHASE6_REPORT.md §15.** Opened by the project-lead's explicit order 2026-11-14 («هسه ندخل على مرحله 6») — P6-W1 done (containers and read-validation) · P6-W2 done (the native byte-level BPE tokenizer) · P6-W3 done (the synthetic forward pass — `ids` in, `logits` out — a **path sample**, not a supported architecture, no §4 claim) · P6-W4 done (the seeded sampler) · P6-W5 done (prefill/decode path + paged KV — F32 pages, content-hash prefix sharing, LRU, COW) · P6-W5.1 done — unified K/V contract (`V := q`) · P6-W6 done — measurements **local only** (HP-SKY; artefact gitignored; not published). **Addendum P6-A1 done (2026-11-14)** — the §4-shaped random fixture (architecture id `2`, GQA shapes, tied embeddings, `parameter_count` 263,104, Gaussian 1/sqrt(fan_in) weights from splitmix64(20260813)): built into `crates/nova-models`; no forward pass, no sampling, no measurement, no capability claim. **Addendum P6-A2 done (2026-11-14)** — the §4 real forward pass (pre-norm + RMSNorm + RoPE + SwiGLU + GQA, tied embeddings, causal; dispatched path bitwise-matched to its scalar reference) over that fixture: a path sample on random weights — no KV cache, no sampling, no EOS, no measurement, no capability claim; see `PHASE6_REPORT.md` §17. **Addendum P6-A4 done (2026-11-14)** — real-path generation over the paged KV cache (K≠V, RoPE before storage, 4-token pages of 4096 B, content-hash prefix sharing, COW, LRU, budget charging; incremental ≡ one-shot bit for bit): a path sample on random weights — no EOS, no tokenizer wiring, no measurement, no capability claim; see `PHASE6_REPORT.md` §18. **Addendum P6-A6 done (2026-11-14)** — EOS stop (derived from the tokenizer’s special-token table; prompt-borne EOS never terminates generation) + the full chain (bytes → native BPE → generate → decode of the generated ids only): a path sample on random weights — no measurement, no capability claim; see `PHASE6_REPORT.md` §19. **Addendum P6-A8 done (2026-11-14)** — local probe of the real §4-shaped fixture on HP-SKY (median timings, peak RSS, 5/5 reproducible, artefact gitignored; local observation only — not published, no capability claim); see `PHASE6_REPORT.md` §20. **Addendum complete & closed (2026-11-14)** — see `PHASE6_REPORT.md` §21; the §15 acceptance is unchanged; **Phase 7 remains closed**. **Addendum P6-A10 done (2026-11-15)** — the real engine no longer carries fixed §4 dimension constants: every dimension is read at load from `ARCH_DESC` (`hidden` = `head_count × head_dim`; KV page geometry computed at load; norm/position/tying/quant ids validated at load; registered error codes unchanged; id 2 stays «§4-shaped») — **infrastructure only**; see `PHASE6_REPORT.md` v0.15 §23. Entry met: Phase 5 accepted with recorded conditions (2026-11-14) — `PHASE5_REPORT.md` §15. `crates/nova-models` landed: the `.nvm`/`.nvt` readers and the native byte-level BPE tokenizer — §8.1-style read-validation, the synthetic random-seed fixture (20260813), byte-deterministic per seed, literal special-token recognition (CONTROL never from raw text), `ChunkedEncoder` with hold-back — with **no forward pass, no sampling, no measurement and no `model.*` execution; no inference engine exists and no model capability is claimed**. `MODEL_FORMAT_SPEC.md` stays draft-documented; `INFERENCE_ENGINE_SPEC.md` stays proposed-documented; ratification is the project lead's decision. See `PHASE6_REPORT.md` v0.15 (§15 acceptance frozen verbatim; §16 = P6-A1; §17 = P6-A2; §18 = P6-A4; §19 = P6-A6; §20 = P6-A8; §21 = closure; §22 = P6-RAT; §23 = P6-A10). **§7 ratified (2026-11-14).** The 1B/4 GB research target remains labelled a research target — not a commitment, never claimed achieved. **Phase 7 remains closed.** |

### Phase 7 — Training Engine and Dataset

| | |
|---|---|
| **Purpose** | Train from scratch, and resume exactly. |
| **Entry** | Phase 6 exit criteria met. |
| **Tasks** | The autodiff tape; the differentiable operation set; optimisers; the streaming dataset engine; the training loop; gradient accumulation, micro-batching and activation checkpointing; atomic checkpoints and resume. |
| **Exit** | A small model trains from scratch; a resumed run reproduces the uninterrupted trajectory within tolerance; the memory budget of a run is planned before it starts. |
| **Effort** | Large. |
| **Risk** | The training/4 GB target is conflated with fine-tuning. Mitigation: the two are separate tracks with separate measures and separate reports. |
| **Status (2026-11-14)** | **Opened by the project lead's explicit order 2026-11-14; the training architecture is ruled: architecture id 2 (the §4-shaped decoder-only Transformer, tied, GQA kv 2, vocab 262) — see PHASE6_REPORT.md §15 and §21. `O-phase7-01` closed (P7-W1, 2026-11-14) — the data source is a small hand-authored Latin/Arabic corpus (in-tree, test fixtures, no external content). P7-W2 executed (2026-11-14): the autodiff training core exists (`nova-training`; hand-written reverse-mode gradients for the §4-shaped architecture; 200-step Adam loop on the corpus). P7-W3 done — tiny-corpus Q/A replies via seeded training — path sample (2026-11-14). **P7-W4 done — `.nvc` checkpoint container (NVC\x01) + bitwise resume-equivalence proof — path sample (2026-11-15).** Entry met: Phase 6 accepted with recorded conditions (2026-11-14) — PHASE6_REPORT.md §15. **P7-W5 done — pre-flight memory budget planning; refusal (`NOVA4001`) before the first step — path sample (2026-11-15); the third (final) Phase 7 exit criterion is met.** **Delivered for review — NOT accepted yet — see `PHASE7_REPORT.md` §14 (P7-W6 done 2026-11-15). P7-W7 done (focused Q/A) — the pipeline reached an exact Arabic Q/A completion (`ما اسمك؟\n` → `اسمي نوفا-1 .`) on the QA-only curriculum; the English side did not land (`who are you ?` → `i am novar name ?`); honest path sample, not a capability; acceptance is the lead's ruling alone (2026-11-15).** Entry met: Phase 6 accepted with recorded conditions (2026-11-14) — PHASE6_REPORT.md §15. Next: the lead's review ruling on Phase 7; Phase 8 remains closed. |

### Phase 8 — Optimisation Stack and Kernel Synthesis

| | |
|---|---|
| **Purpose** | Extract the performance that the structure made possible. |
| **Entry** | Phase 7 exit criteria met. |
| **Tasks** | Adaptive intelligence and the Hardware Profile; autoTuning with a per-profile cache; the quantisation engine with calibration and accuracy evaluation; elementwise and operator fusion; the kernel-synthesis path and its allow-list; the engine-language policy study. |
| **Exit** | Every optimisation is measured before and after; tuning cannot change results beyond tolerance; the language-policy study reports measurements, not opinions. |
| **Effort** | Large. |
| **Risk** | Optimisations accumulate without attribution. Mitigation: per-pass measurements are a Phase 3 precondition and a Phase 8 exit criterion. |

### Phase 9 — Optional Surface Language and Self-Hosting

| | |
|---|---|
| **Purpose** | Decide, with measurements, whether the optional surface language and self-hosting are worth building. |
| **Entry** | Phase 8 exit criteria met. |
| **Tasks** | The grammar study; the surface language implementation if justified; the differential testability of a surface program against the equivalent request; the self-hosting experiment; the reproducible rebuild. |
| **Exit** | Either the optional surface exists with a committed grammar and passes its conformance requirements, or it is formally deferred with the reason recorded; the self-hosting question is answered with a measurement. |
| **Effort** | Unknown — this is why the target is optional. |
| **Risk** | Scope explosion at the end of the project. Mitigation: the exit criterion explicitly permits a formal deferral. |

### Phase 10 — Platform Expansion

| | |
|---|---|
| **Purpose** | Reach more devices. |
| **Entry** | Phase 9 exit criteria met. |
| **Tasks** | The ARM64 backend and the NEON tier; then Windows; then Android. Each platform is a separate sub-phase with its own gate. |
| **Exit** | Each platform passes the same conformance requirements as x86-64, with its own benchmark profile. |
| **Effort** | Large per platform. |
| **Risk** | Platform work begins before the core is solid. Mitigation: the strict phase order. |

## 3. Dependency chains

```
Phase 0 ──► Phase 1 ──► Phase 2 ──► Phase 3 ──► Phase 4 ──► Phase 5 ──► Phase 6 ──► Phase 7 ──► Phase 8 ──► Phase 9 ──► Phase 10
   │           │           │           │           │           │           │           │           │           │
 specs     interface      IR        builder      runtime     tensor     inference   training   optimise   optional
 + ADRs    + discovery   + ref      + bench     + memory    + kernels    + format    + dataset   + synth     + hosting
```

Hard dependencies that cannot be reordered:

* The IR must exist before the request builder, because the builder's output is the IR.
* The Semantic Reference must exist before the native path is trusted, because it is the oracle.
* The memory budget must exist before the engines, because they must charge against it.
* The benchmark harness must exist before the engines are optimised, or the optimisation cannot be attributed.

## 4. Risk gates

| Gate | Trigger | Action |
|---|---|---|
| G-1 | The Agent Interface proves unusable for a real agent task | Stop and revise Phase 1 before proceeding |
| G-2 | The IR cannot express the training loop within its boundaries | Amend the region model through an ADR before Phase 7 |
| G-3 | The memory budget cannot fit the target workload on `HP-SKY` | Re-profile the design before Phase 6; record the finding |
| G-4 | The kernel synthesis path cannot outperform the engine path | Record the measurement; keep the engine path and defer synthesis |
| G-5 | The optional surface language proves unable to express the compiler | Formally defer self-hosting with the measurement attached |

## 5. Numeric thresholds — Approved (project lead, 2026-11-14; ADR-0011)

**Approved by the project lead, 2026-11-14 (ADR-0011)**; measurements remain required before any claim is recorded as achieved. Each row names the metric, the profile and the phase where it becomes binding.

> *Ratified by the project lead on 2026-11-14. Values become binding at their phase gate; measurement is still required for any claim (ADR-0011 §4).*

| Phase | Metric | Profile | Threshold | Status |
|---|---|---|---|---|
| 1 | Request validation round trip | HP-SKY | to be calibrated | **Approved — 2026-11-14 (ADR-0011)** |
| 2 | IR validation throughput | HP-SKY | to be calibrated | **Approved — 2026-11-14 (ADR-0011)** |
| 3 | Canonicalisation stability | all | byte-identical output across 100 runs | **Approved — 2026-11-14 (ADR-0011)** |
| 4 | Budget refusal correctness | HP-TINY | zero out-of-memory kills for budgeted workloads | **Approved — 2026-11-14 (ADR-0011)** |
| 5 | GEMM agreement with the Scalar reference | HP-SKY | within the published tolerance table | **Approved — 2026-11-14 (ADR-0011)** |
| 6 | Prefill and decode throughput | HP-SKY | to be calibrated; published per profile | **Approved — 2026-11-14 (ADR-0011)** |
| 7 | Resume equivalence | HP-SKY | trajectory match within tolerance | **Approved — 2026-11-14 (ADR-0011)** |
| 8 | Per-optimisation gain | HP-SKY | measured and recorded; no pass enabled without it | **Approved — 2026-11-14 (ADR-0011)** |
| 9 | Rebuild reproducibility | HP-SKY | byte-identical artefacts | **Approved — 2026-11-14 (ADR-0011)** |

The research targets (R-1B-4GB, R-TRAIN-4GB) are **not** thresholds in this table: they are outcomes to be reported, achieved or not achieved, with a run id.

## 6. Change control

The roadmap changes only through an ADR and a version bump of this document. A phase may not be skipped; it may only be formally deferred with the reason recorded.
