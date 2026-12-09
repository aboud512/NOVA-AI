# BENCHMARK_PLAN — Measurement protocol for NOVA AI

| Field | Value |
|---|---|
| **Document ID** | NOVA-BEN-001 |
| **Version** | 0.1 (Phase 0) |
| **Status** | Ratified — project lead, 2026-11-14. *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)* |
| **Date** | 2026-11-13 |
| **Depends on** | `PROJECT_SPEC.md`, `ARCHITECTURE.md`, `COMPILER_SPEC.md`, `SECURITY_MODEL.md`, ADR-0011, ADR-0016, ADR-0025, ADR-0027 |
| **Related ADRs** | ADR-0011 (numeric success criteria and evidence policy), ADR-0013 (NOVA IR as central contract), ADR-0016 (phased native codegen), ADR-0023 (constrained codegen allow-list), ADR-0024 (reviewability), ADR-0025 (verification stack), ADR-0026 (separation of AI Model / Agent Host / NOVA), ADR-0028 (bootstrap language scope) |
| **Scope** | The fixed measurement protocol, the hardware profiles, the benchmark groups, the metric definitions, the statistical method, the result artefacts, the phase gates and the anti-gaming rules. |

> **Status note.** Phase 0 is documentation only. This document defines **how** measurements must be taken. It contains **no results**: no
> throughput, no latency, no benchmark number and no proven capability is asserted anywhere in it. Numeric values appear only as
> *proposed* gates, marked PROPOSED and unratified under ADR-0011.

## 1. Purpose and scope

This plan is the single measurement protocol for NOVA AI. Its purpose is narrow and binding:

* every performance or capability claim made about NOVA must cite a **run id** produced under this protocol;
* any measurement taken outside this protocol is not a result and may not be quoted as one;
* the protocol is fixed before the measurement, so that the measurement cannot be shaped to fit the expectation.

The plan covers the compiler, the runtime, the memory subsystem, the tensor engine, inference, training and the file formats. It does not cover the AI Model or the Agent Host, which are outside NOVA
(ADR-0026). It does not define the numeric phase gates themselves; those live in `ROADMAP.md` and are ratified under ADR-0011, and this plan defines the *procedure* by which they are evaluated.

Two distinctions are maintained throughout, because conflating them is how measurement plans become dishonest:

* **Deterministic semantics** — the same inputs produce the same defined outputs under a fixed configuration (tier, thread count, reduction order).
* **Reproducible execution** — the same inputs and the same toolchain version produce byte-identical artefacts.

A measurement is of a *configuration*, never of "the system". Every result records the configuration it was taken in.

## 2. Principles

| # | Principle | Statement |
|---|---|---|
| P1 | Same hardware | A result is valid only for the hardware profile it names; results from different profiles are never merged into one figure. |
| P2 | Same model and weights | The same model identifier, the same weights artefact and the same content hash are used for every compared run. |
| P3 | Same quantisation | The same quantisation scheme (`int8_sym`, `int4_sym_g128`, `int4_affine_g64`) and the same group size are used wherever quantisation is involved. |
| P4 | Same context and batch | Context length, batch size and sequence length are fixed per benchmark case and recorded. |
| P5 | Same thread count | Thread count, thread-affinity policy and reduction order are fixed per case and recorded; they are parameters, not incidental. |
| P6 | Repeated runs | Every case is run repeatedly; single-shot results are not reported. |
| P7 | Median and p95 | The median is the headline statistic; the 95th percentile is always reported alongside it. |
| P8 | Failures are documented | A failed, aborted or budget-rejected run is recorded in the result file with its reason and is counted in the summary. |
| P9 | No cherry-picking | Runs are not selected after the fact; the raw sample list is published in full, including unfavourable samples. |
| P10 | No result without a run id | Every published figure carries the run id of the result file it came from. |
| P11 | Configuration is part of the result | A figure that cannot be reproduced from the recorded configuration is not a result. |
| P12 | External tools are references only | C, Rust, Python, llama.cpp, PyTorch and comparable frameworks may be measured as external references; they are never core dependencies and never a substitute for a NOVA measurement. |

## 3. Hardware profiles

A **hardware profile** is a canonical, hashable description of the execution environment: architecture, CPU model, feature set, core counts, RAM, OS and kernel. The profile identifier `HP-*` names a
*class* of machine; the `profile_id` recorded in a result is the hash of the canonical feature set of the machine that actually ran, so two different machines of the same class never share a
`profile_id`.

| Profile | Hardware class | RAM / OS | Identification | Reproduction | What may be measured |
|---|---|---|---|---|---|
| `HP-LEGACY` | SSE2-only class (no AVX) | as the host | Canonical feature set contains SSE2 and lacks AVX/AVX2/FMA | On the reference machine, by **building the Scalar and SSE2 tiers explicitly** and forcing tier dispatch through the test-only override (ADR-0025, pillar 4); results are labelled `HP-LEGACY (simulated on HP-SKY)` | Scalar and SSE2 kernel behaviour, tier-equivalence, fallback paths, memory behaviour; not AVX2-dependent claims |
| `HP-SKY` | Intel Core i5-7200U (Kaby Lake, 2C/4T, AVX2 + FMA, **no** AVX-512) | 16 GB DDR4, Nobara Linux 44 | The reference machine; canonical feature set contains AVX2 and FMA, and no AVX-512 | Direct execution; the primary lab for every group | All groups; the default profile for any claim |
| `HP-MODERN` | AVX2 / AVX-512 class | as the host | Canonical feature set contains AVX-512 | Requires such a host; results are labelled with the actual `profile_id` and never merged with HP-SKY | AVX-512 tier behaviour when the tier exists; modern-CPU baselines |
| `HP-TINY` | Constrained memory class | 2 GB | cgroup v2 `memory.max` set to the constrained limit on an otherwise identified host | Reproduced on `HP-SKY` by running the workload inside a cgroup v2 group with `memory.max` set to the profile limit | Memory-pressure behaviour, budget enforcement, constrained inference and training; results labelled `HP-TINY (constrained on HP-SKY)` |
| `HP-ARM` | ARM64 class | as the host | Canonical feature set contains NEON | Requires ARM64 hardware; the NEON tier is a future item | Nothing until ARM64 hardware and the NEON tier exist; no ARM result may be reported before then |

Rules for the profile table:

* The **tier** (Scalar reference, SSE2, AVX2 with FMA, AVX-512 optional future, NEON future) is recorded per run and is a parameter of the measurement, never an inference from the machine.
* A forced tier dispatch is a **test-only facility** and is never reachable from a Structured Request.
* A simulated profile (HP-LEGACY on HP-SKY, HP-TINY on HP-SKY) is always labelled as simulated in the result file and in every figure derived from it.
* The reference machine is fixed: Intel Core i5-7200U, AVX2 + FMA, no AVX-512, 16 GB RAM, Nobara Linux 44.

## 4. Benchmark groups

| Group | What is measured | Metrics | Procedure | Artefacts produced |
|---|---|---|---|---|
| `compiler` | Validation, IR construction, optimisation, legalisation, emission, and the incremental cost of each optimiser pass | Compile time (per stage and end-to-end), artefact size, allocation count and bytes, pass-level before/after deltas | Submit a fixed request set; for each pass, a paired run with the pass enabled and disabled in the same process | `result.json`, `summary.md`, pass-level comparison table, canonical IR artefacts with hashes |
| `runtime` | Request admission, scheduling, safepoint handling, cancellation, event emission, error propagation | Admission latency, safepoint responsiveness, event count and ordering, cancellation latency, error-path latency | Submit requests with a declared budget; cancel in-flight work at a recorded point; verify event ordering against `nova.events/1` | `result.json`, `summary.md`, event-stream captures, ordered event trace |
| `memory` | Allocation behaviour, arena and pool use, budget accounting, buffer reuse, memory pressure | Allocation count and bytes, allocation overhead, peak RSS, budget rejections, reuse ratio | Run cases inside a cgroup v2 group with a declared memory limit; submit an over-budget case to confirm structured failure | `result.json`, `summary.md`, RSS traces (`VmHWM`), over-budget failure records |
| `tensor` | Operation kernels across the execution tiers, layout effects, fusion effects | GEMM GFLOPS, elementwise throughput, numerical deviation versus the Scalar reference, tier-equivalence margins | Run every operation on every available tier using forced dispatch on identical inputs; compare against the Scalar reference under the ADR-0025 tolerance table | `result.json`, `summary.md`, per-op and per-tier tables, deviation reports |
| `inference` | Model loading, prefill, decode, sampling, KV-cache behaviour | Model load time, TTFT, prefill tokens/s, decode tokens/s, peak RSS, context scaling curve | Fixed model, weights, quantisation, context length, batch size, thread count and seed; sweep context length for the scaling curve | `result.json`, `summary.md`, context-scaling series, per-configuration summaries |
| `training` | Training-step throughput, checkpointing, resume behaviour, optimiser state | Training steps/s, checkpoint time, resume equivalence, peak RSS, numerical deviation versus the Scalar reference | Fixed dataset shard, batch size, sequence length and seed; a checkpoint-and-resume pair whose output is compared with the uninterrupted run | `result.json`, `summary.md`, step-time series, checkpoint artefacts, resume-equivalence comparison |
| `format` | Reading and writing every container format, including hostile inputs | Load time, validation time, rejection rate on the malformed corpus, time to reject a malformed artefact | Parse each format's corpus (valid and malformed); record rejection behaviour and absence of crashes | `result.json`, `summary.md`, per-format load timings, malformed-corpus rejection table |

Benchmark identifiers are namespaced by group: `BM-COMP-*`, `BM-RUN-*`, `BM-MEM-*`, `BM-TENSOR-*`, `BM-INFER-*`, `BM-TRAIN-*`, `BM-FMT-*`. The optimiser-pass entries named in `COMPILER_SPEC.md` §5
(`BM-COMP-PASS-*`) belong to the `compiler` group.

## 5. Metric definitions

| Metric | Definition | Unit | Measurement method | Notes |
|---|---|---|---|---|
| TTFT | Time from the submission of a request to the availability of the first generated token | ms | Monotonic clock around the request; reported per case | Reported together with the context length and batch size it was taken at |
| Prefill throughput | Tokens processed in the prefill phase per unit time | tokens/s | Token count divided by the measured prefill interval | Same context and batch as the paired decode measurement |
| Decode throughput | Tokens produced in the decode phase per unit time | tokens/s | Token count divided by the measured decode interval | Includes sampling overhead unless a case declares otherwise |
| GEMM throughput | Arithmetic performed by the matrix-multiply kernel per unit time | GFLOPS | FLOP count defined by the case, divided by the measured kernel interval | The FLOP definition is fixed per case and published with it |
| Peak RSS | Maximum resident set size of the process | bytes | `getrusage(RUSAGE_SELF).ru_maxrss`, cross-checked against `VmHWM` in `/proc/self/status` | The two values are recorded together; a disagreement is itself a recorded observation |
| Allocation count | Number of allocator calls in the measured region | count | Counter in the memory engine | Distinguishes arena, pool and heap allocations |
| Allocated bytes | Total bytes requested from the allocator in the measured region | bytes | Counter in the memory engine | Reported alongside the count |
| Allocation overhead | Time attributable to allocation and deallocation | ms | Difference between the measured interval with allocation and with pre-reserved buffers | Reported as an interval, not a percentage of an unknown denominator |
| Compile time | Wall time of a compiler stage or of the whole pipeline | ms | Monotonic clock per stage; the end-to-end figure is the sum of the stages plus artefact emission | Staged timings are published, not only the total |
| Artefact size | Size of the emitted artefact | bytes | File length of the emitted `.nir` or native object | Paired with its content hash |
| Model load time | Time to load and prepare a model for execution | ms | Monotonic clock around the load call | Includes checksum verification and any mapping |
| Training throughput | Completed training steps per unit time | steps/s | Step count divided by the measured interval | Uses a fixed dataset shard and sequence length |
| Checkpoint time | Time to write a checkpoint | ms | Monotonic clock around the write | Paired with the artefact size of the checkpoint |
| Resume equivalence | Agreement between an interrupted-and-resumed run and an uninterrupted run | exact / within tolerance | Compare the final state and the metric outputs under the deterministic reduction order | Recorded as exact only when the comparison is exact; otherwise the applicable tolerance entry is named |
| Context scaling curve | The inference metrics measured across a sweep of context lengths | series | Repeat the inference case at each declared context length under otherwise identical settings | One series per profile and configuration |
| Numerical deviation | Difference between a tier's output and the Scalar reference output | relative / absolute | Compared under the ADR-0025 tolerance table, per operation, per element type | Integer and shape operations are compared exactly; a float operation without a tolerance entry is not eligible for the native path |

## 6. Fairness rules

| # | Rule |
|---|---|
| F1 | The same model, the same weights artefact and the same weights content hash are used in every compared run. |
| F2 | The same quantisation scheme and group size are used wherever quantisation is involved; quantised and unquantised results are never compared directly. |
| F3 | The same context length, batch size and sequence length are used in every compared run. |
| F4 | The same thread count, affinity policy and reduction order are used in every compared run; a different thread count is a different configuration, not a better one. |
| F5 | The same seeds are used for sampling, shuffling and any randomised initialisation. |
| F6 | The same build configuration is used for the binaries being compared; build flags are recorded in the result file. |
| F7 | Warm-up handling is identical for both sides of a comparison, and warm-up runs are recorded rather than silently discarded. |
| F8 | The same harness measures both sides; a comparison across harnesses is invalid. |
| F9 | The reference path and the native path are compared on the same input, in the same process, under the same tolerance table (ADR-0025). |
| F10 | An external tool is measured as an **external reference**, labelled as such, with its own configuration, version and command line recorded. |
| F11 | An external reference never becomes a core dependency, never substitutes for a NOVA measurement, and never appears in a core path. |
| F12 | NOVA is never described as faster than Rust, C or any other implementation without a measurement taken under this protocol; comparisons against external tools are targets to be measured, not claims. |
| F13 | Any deviation from this protocol is recorded in the result file with its reason, rather than being applied silently. |

## 7. Statistical method

**Repetitions.** Every case is executed repeatedly under one configuration. The minimum number of repetitions is **PROPOSED** at five measured runs for stable metrics and twenty for variance-sensitive
metrics; the value is ratified under ADR-0011. The number actually used is recorded in the result file.

**Warm-up.** Warm-up runs exist to page in code and data and to let the allocator reach steady state. The number of warm-up runs is **PROPOSED** at two or more, they are executed identically to the
measured runs, and they are recorded in the result file with a `warmup` flag rather than being discarded without trace. A case with no warm-up says so.

**Statistics.** The **median** of the measured samples is the headline value. The **95th percentile** is always reported. The minimum, maximum, standard deviation and interquartile range are reported
with the sample count, so a reader can judge dispersion without rerunning anything.

**Outliers.** No sample is deleted. A sample is marked as an outlier only when a physical cause is recorded — a thermal excursion, a foreign process, a background job, a budget rejection — and the
marking includes that cause. Outlier-marked samples remain in the raw list and in the reported statistics.

**Machine state.** Before and after each case the harness records the load average, the CPU frequency governor, the thermal zone temperature and the set of running foreground processes. A run whose
recorded machine state violates the case's declared conditions is re-run, and the re-run is recorded alongside the original.

**Variance reporting.** Where two configurations are compared, the report states the difference of medians, the difference of p95 values and the overlap of the two sample ranges. A claimed difference
that lies within the observed spread is reported as inconclusive rather than as an improvement.

## 8. Result artefacts

```
bench/results/<date>/<profile>/<benchmark-id>/
├── result.json      # the source of truth
├── summary.md       # a human-readable projection of result.json
├── env.json         # environment and machine-state capture
├── stdout.log       # raw stdout and stderr of the run
└── command.txt      # the exact command line, as executed
```

`result.json` carries, at minimum:

| Field | Content |
|---|---|
| `schema` | The schema id of the envelope (`nova.request.result/1`, per `COMPILER_SPEC.md` §11) |
| `benchmark_id` | The namespaced benchmark identifier, e.g. `BM-TENSOR-GEMM-AVX2` |
| `run_id` | The unique identifier of this run; every published figure cites it |
| `profile_id` | The `HP-*` class identifier, and separately the hash of the canonical feature set of the machine that ran |
| `simulated` | Whether the profile was simulated on another host, and on which host |
| `toolchain` | The `nova` version, the runtime version, the compiler version, the language-toolchain versions, the build profile |
| `git_revision` | The revision of the toolchain build used for the run |
| `seeds` | Every seed used, by role (sampling, shuffling, initialisation) |
| `command_line` | The exact command line as executed |
| `config` | Model id and weights hash, quantisation scheme, context length, batch size, sequence length, thread count, tier, reduction order, memory budget |
| `raw_samples` | Every measured sample, warm-up runs included and flagged, with any outlier marking and its recorded cause |
| `summary` | Median, p95, min, max, standard deviation, interquartile range, sample count |
| `status` | `ok`, `failed` or `budget_rejected`, with `failure_reason` when applicable |
| `environment` | The contents of `env.json`: OS, kernel, CPU, RAM, governor, thermal readings, load average |

**The JSON is the source of truth.** The Markdown summary is a projection of it, generated by the harness, and is never edited by hand. A disagreement between the summary and the JSON is a defect in
the harness. Artefacts are stored under the date on which the run was executed and under the profile that ran it, so that a figure is always traceable to exactly one result file.

## 9. Acceptance thresholds

The table below states the **proposed** phase gates and the procedure by which each is evaluated. Every threshold is **PROPOSED** until ratified under ADR-0011; none of them is a measurement, and none
of them asserts that any threshold has been met.

| Gate | Phase | Metric | PROPOSED threshold | Profile | Procedure |
|---|---|---|---|---|---|
| G1 | Compiler | End-to-end build time for a request of 10 000 operations | ≤ 2 s | `HP-SKY` | `compiler` group, median of ≥ 5 runs |
| G2 | Compiler | Artefact reproducibility | Byte-identical `.nir` for the same request and toolchain version | any | Rebuild ≥ 5 times; compare content hashes |
| G3 | Compiler | Robustness against the malformed corpus | Zero panics, zero aborts; every case yields a named diagnostic | any | `format` and `compiler` corpora, including the fuzz corpus |
| G4 | Runtime | Safepoint responsiveness | Cancellation observed within ≤ 100 ms of the cancel request | `HP-SKY` | `runtime` group, median of ≥ 5 runs |
| G5 | Runtime | Event ordering | Every emitted event sequence conforms to `nova.events/1` | any | Every run in every group, checked automatically |
| G6 | Memory | Budget enforcement | An over-budget request fails with a structured `OutOfBudget` error; no run exceeds the declared budget | `HP-SKY`, `HP-TINY` | `memory` group with an explicit over-budget case |
| G7 | Memory | Constrained execution | The `HP-TINY` case completes inside its cgroup limit | `HP-TINY` | `memory` group inside the constrained cgroup |
| G8 | Tensor | Numerical agreement | Every operation agrees with the Scalar reference within the ADR-0025 tolerance, on every available tier | `HP-SKY` | `tensor` group with forced tier dispatch |
| G9 | Inference | Measurement published | TTFT, prefill and decode metrics recorded and published with a run id for the declared configuration | `HP-SKY` | `inference` group; the gate is the existence and integrity of the measurement, not an absolute figure |
| G10 | Inference | **Research target** — 1B-parameter INT4 model on a 4 GB device at a defined context length | Reported as achieved or not-achieved, with a run id, never as a capability | `HP-TINY` | `inference` group under the constrained profile |
| G11 | Training | **Research target** — small-model training within 4 GB RAM | Reported as achieved or not-achieved, with a run id, never as a capability | `HP-TINY` | `training` group under the constrained profile |
| G12 | Training | Resume equivalence | A resumed run matches the uninterrupted run exactly under the deterministic reduction order | `HP-SKY` | `training` group, checkpoint-and-resume pair |
| G13 | Format | Artefact rejection | Every malformed artefact is rejected with a named diagnostic; no panic; checksum mismatch always detected | any | `format` group over the malformed corpus |

The research targets of G10 and G11 are **targets**, not capabilities. They are reported only as achieved or not-achieved, and only with the run id of the measurement that supports the statement. A
target that has not been measured is reported as unmeasured, never as failed and never as achieved.

## 10. Reproducing a result

```
# run a case on the reference machine
nova bench --profile HP-SKY --group tensor --case BM-TENSOR-GEMM-AVX2 \
           --repeat 5 --warmup 2 --out bench/results/2026-11-13/HP-SKY/BM-TENSOR-GEMM-AVX2/

# run the same case on the constrained profile
nova bench --profile HP-TINY --group memory --case BM-MEM-BUDGET-LIMIT \
           --repeat 5 --out bench/results/2026-11-13/HP-TINY/BM-MEM-BUDGET-LIMIT/

# re-check an existing result against the current toolchain
nova bench --verify bench/results/2026-11-13/HP-SKY/BM-TENSOR-GEMM-AVX2/result.json
```

The environment capture, run before and after every case and stored as `env.json`:

```
uname -a
lscpu
cat /proc/cpuinfo | grep -m1 "model name"
cat /proc/meminfo | head -3
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
cat /sys/class/thermal/thermal_zone0/temp
uptime
nova --version
rustc --version
cargo --version
```

The toolchain revision is recorded from the build itself, not from the working tree, so that a result identifies the code that produced it. A reproduced result is a new run with a new run id that
matches the original within the declared tolerance and configuration; it is never presented as the original run.

## 11. Anti-gaming rules

| # | Forbidden practice | Why it is forbidden | Prevention or detection |
|---|---|---|---|
| A1 | Selecting favourable seeds after the fact | The seed is part of the configuration, not a tunable outcome | Seeds are declared in the benchmark definition before the run and copied into the result file; a result whose seeds differ from the case definition is rejected by the harness |
| A2 | Comparing different models, weights or tokenizers | The comparison would not be between implementations but between artefacts | The model id and the weights content hash are recorded per run and compared across the runs of a case; a mismatch fails the comparison |
| A3 | Measuring with the optimiser disabled to flatter a kernel | It presents a partial configuration as the product | Both configurations are recorded in the same result file; a figure that cites only the favourable configuration is invalid under P11 |
| A4 | Excluding warm-up dishonestly, or excluding unfavourable samples | It misrepresents the distribution | All samples are published in `raw_samples`, warm-up runs flagged, outlier marking requires a recorded physical cause |
| A5 | Comparing across thread counts, tiers or quantisation schemes | The configuration is part of the result | `config` is recorded per run; the harness refuses to aggregate runs with differing configurations |
| A6 | Measuring on a machine that is thermally throttled or busy | The measurement reflects the machine state, not the implementation | Machine state is captured before and after each case; a violating run is re-run and both are recorded |
| A7 | Tuning a kernel only on the benchmark machine and shipping the tuned artefact | It is an overfit to the measurement environment | The auto-tuning cache is keyed by the canonical profile id and shipped separately from the binary; a result on a different profile re-tunes |
| A8 | Comparing an external tool under different settings and calling it a comparison | It is not a comparison | External reference runs carry their own configuration and are labelled `external reference` in the summary |
| A9 | Publishing a figure without a run id | It cannot be checked | The harness emits figures only from a result file, and the summary generator refuses a result without a run id |
| A10 | Reporting a research target as a capability | It converts a goal into a claim | Targets are reported with the explicit `research target` label and a run id, and only as achieved or not-achieved |

## 12. Open questions

| # | Question | Resolution trigger |
|---|---|---|
| Q1 | What is the minimum repetition count per metric family, and what counts as a variance-sensitive metric? | Ratification of the statistical method under ADR-0011 |
| Q2 | Which FLOP definition is normative for each GEMM shape class? | The tensor engine specification |
| Q3 | How is the p95 defined when the sample count is small — nearest-rank or interpolated? | The harness specification |
| Q4 | How long are raw result files retained, and what is the archive format? | Deployment and retention policy |
| Q5 | Which HP-MODERN and HP-ARM hosts are designated as reference lab machines? | Lab designation record |
| Q6 | Is the `HP-LEGACY` simulation on `HP-SKY` sufficient for a capability claim, or must a physical SSE2-class host be designated? | Architecture review of the claim-evidence policy |
| Q7 | Does a checkpoint-and-resume comparison count as one run or two in the statistics? | The harness specification |

## 13. Conformance requirements

| # | Requirement | Artefact that must exist | Check |
|---|---|---|---|
| N1 | Every published figure carries a run id and the configuration it was taken in | The result-file schema and the summary generator | The generator refuses a figure without a run id |
| N2 | Results are stored under `bench/results/<date>/<profile>/<benchmark-id>/` with the JSON as the source of truth | The harness output layout and the generator | Directory-layout inspection; the summary is regenerated from the JSON |
| N3 | Every run records the profile, the `profile_id` hash, the tier, the thread count, the reduction order and the seeds | The `config` and `environment` fields | Schema validation of every result file |
| N4 | A simulation is always labelled as a simulation | The `simulated` field and the summary template | Inspection of published HP-LEGACY and HP-TINY results |
| N5 | Warm-up runs are recorded, and no sample is deleted | The `raw_samples` array | Comparison of the sample count with the repetition count |
| N6 | Failures and budget rejections are recorded, not hidden | The `status` and `failure_reason` fields | Inspection of a result file containing a failure |
| N7 | External reference measurements are labelled and recorded separately from NOVA results | The `external reference` label in the summary and the run's `config.kind` field | Inspection of any comparison involving an external tool |
| N8 | A research target is never reported as a capability | The threshold table's target labels and the reporting template | Review of every published statement that mentions a target |
| N9 | The protocol is fixed before measurement and deviations are recorded | The case definitions and the `deviation` field in the result file | Comparison of the case definition with the recorded configuration |
| N10 | No comparison with an external tool is presented as a NOVA capability | The fairness rules and the reporting template | Review of every published comparison |
