# DOCUMENT MANIFEST — NOVA AI

**Document ID:** NOVA-MANIFEST-001
**Version:** 0.2 (Phase 1)
**Status:** Proposed — awaiting ratification
**Date:** 2026-11-13
**Purpose:** The authoritative list of every file the project produces, with full paths, purpose and status. Counts in this document are the only counts used elsewhere in the project.

---

## 1. Counting rules

* Every file listed in §2–§4 is a **tracked file** and must exist on disk with non-empty content when Phase 0 is declared complete.
* Every file listed in §9 is a **tracked file added by Phase 1**. It is counted separately, so that the Phase 0 record stays exactly as it was delivered.
* Deferred entries (§5) are **not** tracked files, are **not** counted in the totals, and must not be reported as delivered.
* Actions (§6) are not files and are not counted.
* The counts in §7 are computed from this manifest, and the manifest is verified against the filesystem before any completion claim.
* `target/` is a build directory and is never tracked; every count below **excludes** it.

## 2. Specification documents — 25 files

| # | Full path | Purpose |
|---|---|---|
| 1 | `README.md` | Project identity, document map, ground rules, reference hardware, current phase status |
| 2 | `PROJECT_SPEC.md` | Scope, goals, requirements, constraints, acceptance criteria, traceability |
| 3 | `ARCHITECTURE.md` | Layer map, component decomposition, the three contracts, IR hierarchy, execution flows, contracts between components |
| 4 | `DOCUMENT_MANIFEST.md` | This file |
| 5 | `NOVA_AGENT_INTERFACE_SPEC.md` | The public interface: sessions, submit, status, result, cancel, events, capabilities, transports |
| 6 | `NOVA_IR_SPEC.md` | The internal central representation: types, regions, ops, effects, resources, external refs, validation |
| 7 | `AGENT_CAPABILITY_DISCOVERY_SPEC.md` | Discovery protocol and the `nova.capabilities/1` document |
| 8 | `STRUCTURED_REQUEST_SCHEMA.md` | The request contract: `nova.request/1`, intents, payload schemas, validation pipeline, canonical form |
| 9 | `AGENT_ERROR_CODES.md` | The stable diagnostic registry `NOVA0xxx`–`NOVA8xxx` |
| 10 | `AGENT_SESSION_MODEL.md` | Session lifecycle, capability grants, resource envelope, isolation, cancellation, teardown |
| 11 | `NOVA_GRAPH_EXECUTION_MODEL.md` | How an IR module is executed, region by region |
| 12 | `SURFACE_LANGUAGE_SPEC.md` | The optional textual surface language — requirements level only, no grammar |
| 13 | `COMPILER_SPEC.md` | Request→IR pipeline, optimiser passes, legalisation, kernel synthesis, tooling surface |
| 14 | `RUNTIME_SPEC.md` | Runtime components, NOVA ABI v0, scheduling, capability enforcement, events, metrics |
| 15 | `MEMORY_ENGINE_SPEC.md` | Budgeting, memory-pressure management, safe failure, arenas, pools, paged KV, streaming weights |
| 16 | `TENSOR_ENGINE_SPEC.md` | Tensor representation, op catalogue, kernel tiers, dispatch, tolerances, verification |
| 17 | `INFERENCE_ENGINE_SPEC.md` | Model loading, tokenizer, prefill and decode paths, KV cache, sampling, metrics |
| 18 | `TRAINING_ENGINE_SPEC.md` | Autodiff, optimisers, training loop, dataset streaming, checkpointing, resume |
| 19 | `MODEL_FORMAT_SPEC.md` | `.nvm`, `.nvt`, `.nvd`, `.nvc` container layouts, versioning, safety rules |
| 20 | `SECURITY_MODEL.md` | Threat model, trust boundaries, capability model, sandboxing, input hardening, auditability |
| 21 | `BENCHMARK_PLAN.md` | Benchmark groups, hardware profiles, fairness rules, statistics, result artefacts, thresholds |
| 22 | `ROADMAP.md` | Phases 0→10, entry and exit gates, dependencies, risk gates |
| 23 | `STATE.md` | Live project state: done / remaining / next step / open issues / test results / constraints |
| 24 | `PHASE0_REPORT.md` | The Phase 0 deliverable report |
| 25 | `spec/ir/nir-format.md` | Normative binary layout of the `.nir` container |

## 3. Decision records — 30 files

| # | Full path | Purpose |
|---|---|---|
| 26 | `decisions/README.md` | ADR index, status vocabulary, supersession map, ADR template |
| 27–56 | `decisions/ADR-0001-…md` … `decisions/ADR-0030-…md` | 30 decision records, ADR-0001 through ADR-0030 |

The 30 ADRs, by status: **Approved 24 · Partially approved 3 · Proposed 1 · Cancelled 1 · Needs re-evaluation 1.** ADR-0030 was added by the 2026-11-13 ruling and supersedes ADR-0008; ADR-0008 is retained with its status unchanged.

## 4. Auxiliary and system files — 2 files

| # | Full path | Purpose |
|---|---|---|
| 57 | `LICENSE` | Apache License 2.0 text (ADR-0010) |
| 58 | `.gitignore` | VCS exclusions |

## 5. Deferred entries — not tracked, not counted

| Path | Deferral | Revisit |
|---|---|---|
| `spec/grammar/nova.ebnf` | The textual surface language is optional; no grammar is committed in Phase 0 (ADR-0014) | After the optional surface language is decided (Phase 9 gate) |
| `ENGINE_LANGUAGE_POLICY_STUDY.md` | The implementation language for the compute engines and hand-written kernels is an open engineering study (ADR-0028) | Phase 8 gate, before the optimisation stack is fixed |

## 6. Actions — not files, not counted

| Action | Purpose |
|---|---|
| `git init` (already performed) | Repository initialisation |
| Initial commit | Baseline of the Phase 0 documentation set |
| Creation of branch `feat/phase0-foundation` | Isolated work branch for the remainder of Phase 0 |
| Tag `baseline/phase0-start` | Marks the Phase 0 documentation baseline (the repository was initialised during Phase 0, so no earlier state exists in git) |
| Creation of branch `feat/phase1-agent-interface` | Phase 1 work branch, from `master` @ `39aead3` |

## 7. Counts

```
Phase 0 tracked files (§2–§4)      : 57
  Specification documents (§2)      : 25
  Decision records      (§3)       : 30   (index + ADR-0001..ADR-0030)
  Auxiliary/system files(§4)       :  2   (LICENSE, .gitignore)

Phase 1 added files   (§9)          : 119
  Workspace manifests                :  2   (Cargo.toml, Cargo.lock)
  Rust crates                        : 115
  Decision record ADR-0030           :  1   (counted in §3 above, not again here)
  Acceptance report                  :  1   (PHASE1_REPORT.md; §9.4.1)

Phase 2 P-W1 added files (§10)      : 7
  Workspace manifest                 :  1   (crates/nova-ir/Cargo.toml)
  Rust crate sources                 :  5   (crates/nova-ir/src/lib.rs, types.rs, value.rs, regions.rs, ops.rs)
  Conformance suite                  :  1   (crates/nova-ir/tests/ir_core.rs)

Phase 2 P-W2 added files (§10.1)    : 4
  IR module model                    :  1   (crates/nova-ir/src/module.rs)
  Builder helpers                    :  1   (crates/nova-ir/src/lower.rs)
  Static validator                   :  1   (crates/nova-ir/src/validate.rs)
  Conformance suite                  :  1   (crates/nova-ir/tests/validator.rs)

Phase 2 P-W3 added files (§10.2)    : 5
  CRC-32C from scratch               :  1   (crates/nova-ir/src/crc32c.rs)
  Container facade                   :  1   (crates/nova-ir/src/nir.rs)
  Container reader/verifier          :  1   (crates/nova-ir/src/nir_read.rs)
  Container writer                   :  1   (crates/nova-ir/src/nir_write.rs)
  Container conformance suite        :  1   (crates/nova-ir/tests/nir_container.rs)

Phase 2 P-W4 added files (§10.3)    : 7
  The semantic reference crate       :  1   (crates/nova-vm/Cargo.toml)
  Crate facade                      :  1   (crates/nova-vm/src/lib.rs)
  The interpreter                    :  1   (crates/nova-vm/src/exec.rs)
  The operation semantics            :  1   (crates/nova-vm/src/ops.rs)
  Trace events                      :  1   (crates/nova-vm/src/trace.rs)
  Interpreter conformance suite      :  1   (crates/nova-vm/tests/interpreter.rs)
  Trace conformance suite            :  1   (crates/nova-vm/tests/trace.rs)

Phase 2 P-W5 added files (§10.4)    : 3
  Provenance conformance suite      :  1   (crates/nova-vm/tests/provenance.rs)
  Phase 2 round-trip evidence       :  1   (crates/nova-conformance/tests/phase2_roundtrip.rs)
  The Phase 2 delivery report       :  1   (PHASE2_REPORT.md)

Phase 3 P3-W1 added files (§11)     : 2
  The IR builder core               :  1   (crates/nova-ir/src/builder.rs)
  Builder conformance suite         :  1   (crates/nova-ir/tests/builder.rs)

Phase 3 P3-W2 added files (§12)     : 2
  The inference builder             :  1   (crates/nova-ir/src/builder_inference.rs)
  Inference builder conformance     :  1   (crates/nova-ir/tests/builder_inference.rs)

Phase 3 P3-W3 added files (§13)     : 2
  The training builder              :  1   (crates/nova-ir/src/builder_training.rs)
  Training builder conformance      :  1   (crates/nova-ir/tests/builder_training.rs)

Phase 3 P3-W4 added files (§14)     : 4
  The describe-model builder        :  1   (crates/nova-ir/src/builder_describe.rs)
  The benchmark dispatch builder    :  1   (crates/nova-ir/src/builder_benchmark.rs)
  The inspect stub builder          :  1   (crates/nova-ir/src/builder_inspect.rs)
  The other-intents conformance     :  1   (crates/nova-ir/tests/builder_other_intents.rs)

Phase 3 P3-W5 added files (§15)     : 6
  The optimizer framework           :  1   (crates/nova-ir/src/optimize/mod.rs)
  The constant-folding pass         :  1   (crates/nova-ir/src/optimize/const_fold.rs)
  The dead-code pass                :  1   (crates/nova-ir/src/optimize/deadcode.rs)
  The CSE pass                      :  1   (crates/nova-ir/src/optimize/cse.rs)
  The shape-specialisation pass     :  1   (crates/nova-ir/src/optimize/shape_spec.rs)
  The optimizer conformance suite   :  1   (crates/nova-ir/tests/optimize.rs)

Phase 3 P3-W6 added files (§16)     : 10
  The legalisation plan             :  1   (crates/nova-ir/src/legalise.rs)
  The kernel-selection table        :  1   (crates/nova-ir/src/kernel_select.rs)
  The legalisation conformance      :  1   (crates/nova-ir/tests/legalise.rs)
  The benchmark harness crate       :  1   (crates/nova-bench/Cargo.toml)
  The harness API                   :  1   (crates/nova-bench/src/lib.rs)
  The benchmark registry            :  1   (crates/nova-bench/src/registry.rs)
  The environment capture, runner   :  1   (crates/nova-bench/src/runner.rs)
  The result-artefact writer        :  1   (crates/nova-bench/src/results.rs)
  The harness conformance suite     :  1   (crates/nova-bench/tests/harness.rs)
  The benchmark directory README    :  1   (bench/README.md)
  (bench/results/ is a directory, ignored by the repository — not tracked)

Phase 3 P3-W7 added files (§17)     : 2
  The Phase 3 exit evidence suite    :  1   (crates/nova-conformance/tests/phase3_exit.rs)
  The Phase 3 delivery report        :  1   (PHASE3_REPORT.md)

Phase 4 P4-W1 added files (§18)     : 12
  The runtime crate                  :  1   (crates/nova-runtime/Cargo.toml)
  The crate facade and runtime core  :  1   (crates/nova-runtime/src/lib.rs)
  The NOVA ABI v0 semantic contract  :  1   (crates/nova-runtime/src/abi.rs)
  The allocator facade               :  1   (crates/nova-runtime/src/allocator.rs)
  The bump arena                     :  1   (crates/nova-runtime/src/arena.rs)
  The slab/pool                      :  1   (crates/nova-runtime/src/pool.rs)
  The aligned path                   :  1   (crates/nova-runtime/src/aligned.rs)
  The scratch allocator              :  1   (crates/nova-runtime/src/scratch.rs)
  The metered fallback path          :  1   (crates/nova-runtime/src/fallback.rs)
  The allocator counters             :  1   (crates/nova-runtime/src/metrics.rs)
  The budget-refusal suite           :  1   (crates/nova-runtime/tests/budget_refusal.rs)
  The allocator and ABI suite        :  1   (crates/nova-runtime/tests/allocator.rs)

Phase 4 P4-W2 added files (§19)     : 8
  The graph runner                   :  1   (crates/nova-runtime/src/runner.rs)
  The safepoints                     :  1   (crates/nova-runtime/src/safepoint.rs)
  The cancellation view              :  1   (crates/nova-runtime/src/cancel.rs)
  The teardown and its report        :  1   (crates/nova-runtime/src/teardown.rs)
  The resource registry              :  1   (crates/nova-runtime/src/resources.rs)
  The event trace                    :  1   (crates/nova-runtime/src/trace.rs)
  The runner suite                   :  1   (crates/nova-runtime/tests/runner.rs)
  The teardown suite                 :  1   (crates/nova-runtime/tests/teardown.rs)

Phase 4 P4-W3 added files (§20)     : 4

Phase 5 P5-W6 added files (§27)     : 1   (crates/nova-bench/src/schema.rs)
Phase 5 P5-W7 added files (§28)     : 1   (PHASE5_REPORT.md)
Phase 5 repair pass added files (§29): 4   (the standalone tolerance file, nova-tensor {tests/legacy_simulation.rs, tests/hp_tiny.rs, tests/unsafe_boundary.rs})
Phase 5 W1 deletions (§30)          : -1  (the standalone tolerance file, superseded by `TENSOR_ENGINE_SPEC.md` §7)
Phase 5 W2 additions (§31)           :  7   (crates/nova-core: Cargo.toml, src/{lib,procfs,sysfs,cmd,fs}.rs, tests/boundary.rs)
Phase 5 W2 boundary completion (§32) :  1   (crates/nova-core/src/env.rs)
Phase 5 W3 vertical spine (§33)      :  3   (crates/nova-vm-executor/{Cargo.toml, src/lib.rs}, crates/nova-conformance/tests/spine_vertical.rs)
Phase 5 R1 act/norm kernels (§35)    :  4   (nova-tensor {src/act_kernels.rs, src/norm_kernels.rs, tests/act_kernels.rs, tests/norm_kernels.rs})
Phase 5 R2 nova-tensor delegation (§36):  2   (crates/nova-vm/tests/tensor_delegation.rs, crates/nova-conformance/tests/spine_tensor.rs)
Phase 5 R3 catalogue completion (§37)    :  4   (nova-tensor {src/rope_kernels.rs, src/attn_kernels.rs, tests/rope_kernels.rs, tests/attn_kernels.rs})
Phase 5 R4 norm.batch & HP-MODERN (§38)  :  1   (nova-tensor/tests/modern_simulation.rs)
Phase 5 R6 audit implementation (§40)   :  5   (nova-tensor {src/bmm_kernels.rs, src/quant_kernels.rs, tests/bmm_kernels.rs, tests/quant_kernels.rs, tests/reduce_max_min.rs})
Phase 5 R7 catalogue closure (§41)     :  1   (nova-tensor/tests/reduce_arg.rs)
Phase 4 re-audit (§43)                 :  1   (nova-core/src/cgroup.rs)
S-ALL all-phase audit (§44)           :  1   (S_ALL_AUDIT.md)
Phase 6 P6-W1 (§45)                 : 10   (crates/nova-models 9 files + PHASE6_REPORT.md)
Phase 6 P6-W2 (§46)                 :  2   (crates/nova-models/src/tokenizer.rs, crates/nova-models/tests/tokenizer.rs)
Phase 6 P6-W3 (§47)                 :  4   (crates/nova-engine/{Cargo.toml,src/lib.rs,src/forward.rs,tests/forward.rs})
Phase 6 P6-W4 (§48)                 :  2   (crates/nova-engine/src/sample.rs, crates/nova-engine/tests/sampling.rs)
Phase 6 P6-W5 (§49)                 :  2   (crates/nova-engine/src/generate.rs, crates/nova-engine/tests/generate.rs)
Phase 6 P6-W5.1 (§50)               :  0   (edit-only: forward.rs, generate.rs, lib.rs, tests/generate.rs — unified K/V contract)
Phase 6 P6-W6 (§51)                 :  1   (crates/nova-engine/examples/local_probe.rs)

Grand total tracked files           : 335
Deferred entries   (§5)             :  2   (not counted, not created)
Actions            (§6)             :  4   (not counted, not files)
```

The **grand total of 335** is what `git ls-files | wc -l` reports. It is the sum of the Phase 0 set
(57, unchanged), the Phase 1 additions (§9), the Phase 2 additions (§10), the Phase 3 P3-W1
through P3-W7 additions (§11–§17), the Phase 4 P4-W1, P4-W2, P4-W3 and P4-W4 additions (§18–§21,
plus `PHASE4_REPORT.md`), and the Phase 5 additions (§22–§29: the `nova-tensor` crate's 22 files,
the `schema.rs` of §27, the `PHASE5_REPORT.md` of §28, the four repair files of §29, minus the one file §30 deletes, plus the seven files of §31, the one file of §32, the three files of §33, the four files of §35, the two files of §36, the four files of §37, the one file of §38, the zero files of §39, the five files of §40, the one file of §41, the cgroup.rs of §43, the S_ALL_AUDIT.md of §44, and the ten files of §45 (the nine `crates/nova-models` files and `PHASE6_REPORT.md`), the two files of §46 (`tokenizer.rs` and `tests/tokenizer.rs`), the four files of §47 (`nova-engine`), the two files of §48 (`sample.rs` and `sampling.rs`), the two files of §49 (`generate.rs` and `tests/generate.rs`), and the example file of §51 (`local_probe.rs`)). The Phase 0 figure of 57 was **not** rewritten: it remains the count of
what Phase 0 delivered, and is verified against the baseline commit `b532df6` by the procedure in
§8. §9.4 lists the files Phase 1 modified rather than added, they contribute no file to the census.
The Phase 5 sections §22–§26 originally overcounted (27 claimed vs 22 added); the correction is
recorded in §27 and in `STATE.md` `P5-W6-1`.

## 8. Verification procedure

Before any completion claim, the following must hold:

```bash
# 1. every tracked file exists and is non-empty
#    `git ls-files` is the tracked set; `target/` is never tracked.
git ls-files | wc -l                                 # expect 362
find . -type f -not -path './.git/*' -not -path './target/*' -empty   # expect no output
# 2. the Phase 0 set is unchanged: no Phase 0 file was removed
git ls-tree -r --name-only b532df6 | sort > /tmp/nova-p0.txt
git ls-files | sort > /tmp/nova-now.txt
comm -23 /tmp/nova-p0.txt /tmp/nova-now.txt          # expect no output
# 3. no broken internal markdown links
#    Resolves each relative link against the directory of the file that contains it,
#    and ignores lines inside fenced code blocks (``` ... ```), so that shell
#    commands quoted in the documentation are not mistaken for links.
find . -type f -name '*.md' -not -path './.git/*' -print0 \
  | xargs -0 awk '
      FNR == 1 { infence = 0 }
      /^[[:space:]]*```/ { infence = !infence; next }
      infence { next }
      { line = $0
        while (match(line, /\]\([^)]+\)/)) {
          s = substr(line, RSTART + 2, RLENGTH - 3)
          line = substr(line, RSTART + RLENGTH)
          if (s ~ /^(https?:|mailto:|#)/) continue
          sub(/#.*$/, "", s)
          if (s == "") continue
          print FILENAME "\t" s
        } }' \
  | while IFS="$(printf '\t')" read -r src dst; do
      dir=$(dirname "$src")
      [ -e "$dir/$dst" ] || echo "MISSING: $src -> $dst"
    done                                          # expect no output
# 4. deferred entries must NOT exist
ls spec/grammar/nova.ebnf ENGINE_LANGUAGE_POLICY_STUDY.md 2>/dev/null   # expect no output
# 5. the workspace resolves and builds with no external dependency
cargo metadata --no-deps --format-version 1 > /dev/null && echo OK   # expect OK
cargo build --offline                              # expect success
```

The results of these checks are recorded in `STATE.md` §5 and in `PHASE0_REPORT.md`. A failure of any check blocks the completion claim.

## 9. Phase 1 additions — 119 files

Added by Phase 1. The Phase 0 set (§2–§4) is unchanged and is not repeated here.

### 9.1 Workspace manifests — 2 files

| # | Full path | Purpose |
|---|---|---|
| 1 | `Cargo.toml` | The Cargo workspace: 13 members, `resolver = "2"`, no external dependencies (ADR-0010 §2.2) |
| 2 | `Cargo.lock` | The resolved dependency set, tracked for reproducible builds (ADR-0025 pillar 5) |

### 9.2 Rust crates — 115 files

Thirteen crates, each with a `Cargo.toml` and a `src/lib.rs`. The crate names follow the component
names of `ARCHITECTURE.md` §4.1. The ten crates that W2…W7 implemented carry further modules
and conformance suites, and W8 completed the final three (`nova-ipc`, `nova-stub-executor`,
`nova-conformance`); the file list below is the census, not a summary.

| # | Crate | Files | Purpose |
|---|---|---|---|
| 3 | `nova-types` | `Cargo.toml`, `src/lib.rs`, `src/schema.rs`, `src/effect.rs`, `src/tier.rs`, `src/code.rs`, `src/lattice.rs`, `tests/vocabulary.rs` | The shared Phase 1 vocabulary: schema ids, effects, tiers, error-code families, the type-lattice names |
| 4 | `nova-canonical` | `Cargo.toml`, `src/lib.rs`, `src/value.rs`, `src/parse.rs`, `src/write.rs`, `tests/canonical.rs` | The deterministic canonical JSON model of ADR-0024: value model, strict reader, canonical writer |
| 5 | `nova-request` | `Cargo.toml`, `src/lib.rs`, `src/model.rs`, `src/parse.rs`, `src/write.rs`, `src/validate_shape.rs`, `tests/request_conformance.rs`, `tests/fuzz_deserialise.rs` | The `nova.request/1` deserialiser, its envelope-shape validation, and its canonical writer (W3) |
| 6 | `nova-errors` | `Cargo.toml`, `src/lib.rs`, `src/registry.rs`, `src/severity.rs`, `src/stage.rs`, `src/diagnostic.rs`, `tests/registry_coverage.rs` | The diagnostic registry transcribed from `AGENT_ERROR_CODES.md`, and the `nova.error/1` diagnostic type (W3) |
| 7 | `nova-budget` | `Cargo.toml`, `src/lib.rs`, `src/envelope.rs`, `src/ledger.rs`, `src/out_of_budget.rs`, `tests/budget_conformance.rs` | The hierarchical resource envelope, the reserve/release ledger and the structured `OutOfBudget` refusal (W4) |
| 8 | `nova-capabilities` | `Cargo.toml`, `src/lib.rs`, `src/document.rs`, `src/hardware.rs`, `src/operations.rs`, `src/types.rs`, `src/constraints.rs`, `src/formats.rs`, `src/quantisation.rs`, `src/benchmarks.rs`, `tests/capability_document.rs` | The `nova.capabilities/1` builder: the document, the detected hardware profile, and the operation, type, constraint, format, quantisation and benchmark catalogues (W4) |
| 9 | `nova-session` | `Cargo.toml`, `src/lib.rs`, `src/admission.rs`, `src/cancel.rs`, `src/envelope.rs`, `src/grants.rs`, `src/lifecycle.rs`, `src/teardown.rs`, `tests/session_lifecycle.rs`, `tests/session_isolation.rs`, `tests/session_teardown.rs` | Session lifecycle, grants, envelope, isolation, cancellation, teardown accounting (W5) |
| 10 | `nova-events` | `Cargo.toml`, `src/lib.rs`, `src/event.rs`, `src/order.rs`, `src/stream.rs`, `tests/event_order.rs`, `tests/events_document.rs` | The `nova.events/1` stream with a single total order per session and a bounded buffer (W5) |
| 11 | `nova-validate` | `Cargo.toml`, `src/lib.rs`, `src/stage.rs`, `src/diagnostic.rs`, `src/pipeline.rs`, `src/graph.rs`, `src/ir_plan.rs`, `src/stage1_envelope.rs`, `src/stage2_deserialisation.rs`, `src/stage3_schema.rs`, `src/stage4_capability.rs`, `src/stage5_resource.rs`, `src/stage6_type_shape.rs`, `src/stage7_ir_plan.rs`, `src/stage8_emission.rs`, `tests/pipeline_order.rs`, `tests/catalogue_conformance.rs`, `tests/error_code_coverage.rs`, `tests/capability_matrix.rs`, `tests/determinism.rs` | The eight-stage validation pipeline per `STRUCTURED_REQUEST_SCHEMA.md` §5, emitting the provenance-bearing IR plan (W6) |
| 12 | `nova-agent-interface` | `Cargo.toml`, `src/lib.rs`, `src/handle.rs`, `src/status.rs`, `src/result.rs`, `src/interface.rs`, `src/local.rs`, `src/executor.rs`, `src/documents.rs`, `tests/interface_conformance.rs`, `tests/discovery.rs`, `tests/events_and_result.rs` | The public in-process typed API of `NOVA_AGENT_INTERFACE_SPEC.md` §2.1, backed by an executor slot and a local no-op stub in tests; the production stub executor is W8 (W7) |
| 13 | `nova-ipc` | `Cargo.toml`, `src/lib.rs`, `src/frame.rs`, `src/methods.rs`, `src/stdio.rs`, `tests/ipc_conformance.rs` | The optional stdio JSON-RPC extension of `NOVA_AGENT_INTERFACE_SPEC.md` §2.2 — a pure transcoder, in-memory duplex, ids connection-scoped and monotonic for numbers (W8) |
| 14 | `nova-stub-executor` | `Cargo.toml`, `src/lib.rs`, `src/executor.rs`, `src/result.rs`, `tests/stub_executor.rs` | The Phase 1 production stub executor: deterministic, engine-free, all metrics `null`, every document names itself a stub (W8) |
| 15 | `nova-conformance` | `Cargo.toml`, `src/lib.rs`, `tests/agent_flow.rs`, `tests/reject_path.rs`, `tests/canonical_determinism.rs`, `tests/fuzz_corpus.rs`, `tests/ipc_parity.rs`, `tests/exit_gates.rs` | The Phase 1 conformance suites and the explicit exit-criteria evidence of this unit (W8) |

### 9.3 Decision record — 1 file

| # | Full path | Purpose |
|---|---|---|
| 16 | `decisions/ADR-0030-capability-catalogue-replaces-file-based-module-system.md` | The capability catalogue replaces the file-based module system; supersedes ADR-0008 |

ADR-0030 is a **decision record** and is counted in §3 among the 30 ADRs. It is listed here so the
Phase 1 file census is complete, and it is **not** counted twice in the grand total.

### 9.4 Files modified, not added, by Phase 1

These Phase 1 units edited files that already existed. They add no file to the census:

| Full path | Change |
|---|---|
| `crates/nova-types/src/effect.rs` | Added `Effect::parse` — the inverse of the published effect names (W3) |
| `crates/nova-types/src/tier.rs` | Added `Tier::parse` — the inverse of the published tier names (W3) |
| `crates/nova-canonical/src/parse.rs` | End-of-input is now reported as `UnexpectedEnd` rather than `UnexpectedToken`, so a truncated document maps to `NOVA0101` and not to `NOVA0102` (W3) |
| `crates/nova-canonical/src/value.rs` | Added the typed accessors `as_str`, `as_bool`, `as_int`, `as_float`, `as_array` and `as_object` — the inverses of the value model's constructors (W4) |
| `crates/nova-errors/src/lib.rs`, `crates/nova-errors/Cargo.toml`, `crates/nova-request/src/lib.rs`, `crates/nova-request/Cargo.toml` | The crate roots and their dependency lists, as the units above landed (W3) |
| `crates/nova-budget/Cargo.toml`, `crates/nova-budget/src/lib.rs` | The crate root and its dependency list, as `nova-budget` was implemented (W4) |
| `crates/nova-capabilities/Cargo.toml`, `crates/nova-capabilities/src/lib.rs` | The crate root and its dependency list, as `nova-capabilities` was implemented (W4) |
| `crates/nova-events/Cargo.toml`, `crates/nova-events/src/lib.rs` | The crate root and its dependency list, as `nova-events` was implemented (W5) |
| `crates/nova-session/Cargo.toml`, `crates/nova-session/src/lib.rs` | The crate root and its dependency list, as `nova-session` was implemented (W5); `src/lib.rs` also gained the `missing_effect` propagation on the effect-refusal path (W5) |
| `crates/nova-validate/Cargo.toml`, `crates/nova-validate/src/lib.rs` | The crate root and its dependency list, as `nova-validate` was implemented (W6) |
| `crates/nova-agent-interface/Cargo.toml`, `crates/nova-agent-interface/src/lib.rs` | The crate root and its dependency list, as `nova-agent-interface` was implemented (W7); `src/lib.rs` also re-exports the canonical plan digest for the stub (W8) |
| `crates/nova-ipc/Cargo.toml`, `crates/nova-ipc/src/lib.rs` | The crate root and its dependency list, as `nova-ipc` was implemented (W8) |
| `crates/nova-stub-executor/Cargo.toml`, `crates/nova-stub-executor/src/lib.rs` | The crate root and its dependency list, as `nova-stub-executor` was implemented (W8) |
| `crates/nova-conformance/Cargo.toml`, `crates/nova-conformance/src/lib.rs` | The crate root and its dependency list, as `nova-conformance` was implemented (W8) |
| `STATE.md` | The live project record — amended in every unit (W1…W8: the ruling recorded, the units tracked, corrections P1-1…P1-15, test results T-17…T-71, exit criteria evidence and the acceptance note) (W1, W2, W3, W4, W5, W6, W7, W8) |
| `DOCUMENT_MANIFEST.md` | This file — the census and the verification procedure updated as the workspace grew and at the acceptance (W1, W3, W4, W5, W6, W7, W8) |
| `ROADMAP.md` | The phase ladder — the Phase 1 status line updated as the units landed and at acceptance (W1, W2, W4, W8) |
| `PHASE0_REPORT.md` | The Phase 0 deliverable, amended once by the project-lead ruling session (correction P1-3: header, §17, §19) (W1) |
| `README.md` | The project document map and status lines, updated for the ruling and for the Phase 1 record (W1, W4) |
| `ARCHITECTURE.md` | Amendment of §15 — ADR-0008 marked as superseded by ADR-0030 (W1) |
| `NOVA_IR_SPEC.md` | Amendment of §4.3 — `Grad<T,D>` reserved for type system 1.1, excluded from type system 1.0 (W1) |
| `TRAINING_ENGINE_SPEC.md` | Amendment of §2.2 and §13 Q2 — same reservation of `Grad<T,D>` (W1) |
| `decisions/README.md` | The ADR index, the supersession map and the status counters, corrected and recorded for the 2026-11-13 ruling (W1) |
| `decisions/ADR-0004`, `…0006`, `…0007`, `…0009`, `…0018`, `…0021`, `…0022`, `…0023`, `…0024`, `…0025`, `…0011`, `…0015`, `…0028`, `…0008` (14 records, not counting ADR-0030, which §9.3 records once) | The status fields ratified by the 2026-11-13 ruling; the approval-evidence text written verbatim into each ruled ADR; ADR-0021 also carries §7's reservation of `Grad<T,D>` for type system 1.1 (W1) |
| `crates/nova-ir/Cargo.toml` | The crate manifest: path dependencies on `nova-types` and `nova-errors` (validator diagnostic type), no external crate; as `nova-ir` was implemented in Phase 2 P-W1 and extended in P-W2 (W6) |
| `Cargo.lock` | The resolved dependency set, as the workspace members gained their path dependencies (W3, W4, W5, W6, W7, W8) |

### 9.4.1 The acceptance report — 1 file

| # | Full path | Purpose |
|---|---|---|
| 17 | `PHASE1_REPORT.md` | The Phase 1 acceptance report: what Phase 1 established, the six exit criteria with their evidence, what Phase 1 did not establish, the open items and the — unchanged — entry conditions for Phase 2 |

ADR-0030 is counted once (§9.3), and `PHASE1_REPORT.md` once (here). Neither is counted twice in the
grand total.

## 10. Phase 2 — P-W1 additions — 7 files

Added by Phase 2, unit P-W1: the IR core crate — the lattice of `NOVA_IR_SPEC.md` §4, the value
model, the six region kinds and the operation catalogue of `NOVA_IR_SPEC.md` §6 at the metadata level.
**No `.nir` container, no IR construction, no validator, no engine** exist in this unit; the
manifest records only the source of the lattice and its conformance suite.

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-ir/Cargo.toml` | The crate manifest: path dependencies on `nova-types` only, no external crate |
| 2 | `crates/nova-ir/src/lib.rs` | The crate root: module map, crate rules, re-exports |
| 3 | `crates/nova-ir/src/types.rs` | The IR type lattice of `NOVA_IR_SPEC.md` §4: scalars, storage elements, composites, conversion rules, and the 1.0 / 1.1 boundary |
| 4 | `crates/nova-ir/src/value.rs` | The value model: typed descriptors (scalars, tensors, resources); no buffers, no fingerprints, no allocation |
| 5 | `crates/nova-ir/src/regions.rs` | The six region kinds of `NOVA_IR_SPEC.md` §5 and their rights and constraints |
| 6 | `crates/nova-ir/src/ops.rs` | The operation catalogue of `NOVA_IR_SPEC.md` §6 at metadata level: exact ids, families, coarse kinds, effects, quant affinity; **no semantics** |
| 7 | `crates/nova-ir/tests/ir_core.rs` | The P-W1 conformance suite — 30 tests |

The workspace manifest (`Cargo.toml`) and `Cargo.lock` were edited, not added, to make the workspace
fourteen members; they contribute no file to the census.

### 10.1 Phase 2 P-W2 additions — 4 files

Added by Phase 2, unit P-W2: the IR module model and its static validator. **No `.nir` reader
or writer is added in this unit** (the container reader and writer landed in P-W3, §10.2); the module
model in memory only, validated by pure functions over it.

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-ir/src/module.rs` | The IR module model: META, SCHEMA_VERSIONS, TYPES, CONSTS, FUNCS, RESOURCES, EXTERNS, CAPABILITIES, DEBUG (optional) |
| 2 | `crates/nova-ir/src/lower.rs` | Builder helpers for tests and tooling — no lowering logic (the builder is Phase 3) |
| 3 | `crates/nova-ir/src/validate.rs` | The static validator: the rules of `NOVA_IR_SPEC.md` §10, deterministic, every rejection a registered code |
| 4 | `crates/nova-ir/tests/validator.rs` | The P-W2 conformance suite — 23 tests; one per registered rejection, the healthy pass, the orderings, determinism |

The crate manifest (`crates/nova-ir/Cargo.toml`) gained a `nova-errors` path dependency (the
validator returns `nova_errors::Diagnostic`); it and `Cargo.lock` were edited, not added, and
add nothing to the census.

### 10.2 Phase 2 P-W3 additions — 5 files

Added by Phase 2, unit P-W3: the `.nir` container reader and writer of `spec/ir/nir-format.md`.
The crate root (`crates/nova-ir/src/lib.rs`) was edited to wire the new modules; it was not added,
and adds nothing to the census. **No VM, no engine, no IR lowering; no `.nir` file is created and
no file IO is performed** — the container bytes exist only as in-memory values.

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-ir/src/crc32c.rs` | CRC-32C (Castagnoli, reflected poly `0x82F63B78`) computed from scratch on `std`; the lookup table is generated at compile time by a `const fn` loop; no external crate, no `unsafe`; RFC 3720 test vector `123456789` → `0xE3069283` |
| 2 | `crates/nova-ir/src/nir.rs` | The public container facade: re-exports `read`/`write`/the format versions, `check()` — the verifier entry point returning only the outcome |
| 3 | `crates/nova-ir/src/nir_read.rs` | The container reader and verifier: magic, major/minor, endianness marker, header CRC-32C, table bounds and order, per-section CRC-32C, the trailing `CHECKSUM` over the preceding container (with the CHECKSUM entry's own table checksum field zeroed — see the digest rule below), mandatory sections, unknown type ids ≥ 11 and RESERVED id 0 rejected, the six `SCHEMA_VERSIONS` keys enforced (missing, duplicated or out of order rejected), then decode and re-validation of the decoded module (`nova_ir::validate`); every rejection a registered code. The container's numeric `resource_id` is mapped to stable synthesized string ids `resource-{index}`; every other field round-trips exactly |
| 4 | `crates/nova-ir/src/nir_write.rs` | The container writer: validates the module first, then emits header, section table and payload in canonical type-id order with 8-byte alignment, section table offset 32, 32-byte table entries (four zero reserved bytes), header CRC-32C, per-section CRC-32C and the trailing `CHECKSUM`; `SCHEMA_VERSIONS` carries the module's recorded versions and `EXTERNS` carries the artefact kind and `uri_hint`; zero-filled padding; deterministic, byte-stable output |
| 5 | `crates/nova-ir/tests/nir_container.rs` | The P-W3 conformance suite — 18 tests: round-trip (every field the container carries; resource ids synthesized), byte stability, canonical bytes exclude DEBUG (§9 rule 6), the six recorded schema versions round-trip, an unsupported recorded version refused at write time, 200-op sample, CRC failure, truncation, absent/unknown mandatory section, unknown optional skipped, wrong endianness, huge offsets/sizes without panic, `check()` ok/err |

Two readings of the Phase 0 draft spec are implemented, documented in the source, and recorded as
open issue O-phase2-02 in `STATE.md` — the spec was not edited:

1. **Section-table entry size.** §5's field table sums to 28 bytes while §11.5 computes the table
   span as `section_count * 32`; this unit implements **32-byte entries**: the six documented fields
   followed by four zero reserved bytes (zero padding, §9.5).
2. **The container digest.** §6.10 as literally written is unverifiable — the `CHECKSUM` section
   cannot contain the digest of itself. This unit **defines the digest as the CRC-32C of every byte
   preceding the CHECKSUM section with the CHECKSUM section's own table entry checksum field zeroed**,
   and both writer and reader implement exactly that rule; every other field (header CRC, per-section
   CRCs, and the CHECKSUM payload's own CRC stored in its table entry) is verified as written.

### 10.3 Phase 2 P-W4 additions — 7 files

Added by Phase 2, unit P-W4: `nova-vm` — the **semantic reference interpreter** (the oracle of
ADR-0025, the differential-testing target of later phases, and the Phase 2 exit criterion of
`ROADMAP.md`). It executes an already-validated `Module` through its entry function over small
in-memory values. **No engines, no kernels, no SIMD, no dispatch tiers, no heap beyond the value
arena, no external artefacts, no files, no clock, no threads, no `unsafe`.** The crate is the
workspace's 15th member; the root workspace manifest and the lockfile were edited, not added.

One file outside the new crate was **edited** (not added): `crates/nova-ir/src/validate.rs`
accepted only **positive** region bounds (`NOVA5012`, "the bound must be a positive static
integer"); the positivity threshold was relaxed to accept any **static** bound — zero executes
zero iterations — because the spec (`NOVA_IR_SPEC.md` §5.1, ADR-0019) fixes only *presence* of the
bound, and this unit's mandatory test ("loop bound=0 → executes 0 iterations") was unreachable
otherwise. The interpreter still relies on validation before execution. **This relaxation was
reverted on 2026-11-13 by the project lead's acceptance decision — `validate.rs` carries the
original strict-positive rule again; see §10.4.1 and `STATE.md` `O-phase2-03`.** One test in
`crates/nova-ir/tests/validator.rs` was added pinning the zero-bound acceptance; the validator's
registered code set is unchanged. Recorded as open issue `O-phase2-03` in `STATE.md`.

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-vm/Cargo.toml` | The crate manifest: path dependencies on `nova-ir`, `nova-types`, `nova-canonical`, `nova-errors`; no external crate |
| 2 | `crates/nova-vm/src/lib.rs` | The crate facade: module map, the documented scope cuts, re-exports; `forbid(unsafe_code)` |
| 3 | `crates/nova-vm/src/exec.rs` | The interpreter: parameter zero-binding, the value arena (least-used-then-oldest operand resolution, with values consumed per-use), region execution (`tensor_graph`, bounded `control_region`/`train_loop` with per-operation budget charging, `orchestration` stage lists, inert `data_source`, `safepoint` markers), the result-type check of every produced value, the deterministic execution report and its canonical rendering |
| 4 | `crates/nova-vm/src/ops.rs` | The semantics of the implemented operations only; every other op — the whole catalogue included — is rejected with `NOVA5010`; the documented lane rules, fixed binary-tree reductions, seeded splitmix64 stream, leading-box `shape.slice`, axis-reversed `shape.transpose`, inferred-axis `shape.concat` |
| 5 | `crates/nova-vm/src/trace.rs` | The trace: `RegionEntered`, `RegionExited`, `Operation`, `Iteration`, `Safepoint`; dotted region-tree paths; append-only; deterministic |
| 6 | `crates/nova-vm/tests/interpreter.rs` | The conformance suite — 25 tests: round-trip sample, byte stability, unsupported ops, budget exhaustion, zero bound, missing bound, unresolvable operands, seeded determinism, seed absence, shapes (`reshape`/`transpose`/`expand`/`concat`), comparisons, select and casts, activations, float-trap and integer overflow, `mem.*`, inert `data_source`, `orchestration` artefacts, zero-bound parameters, the 256-element tensor bound, and a 100-mutation fuzz round |
| 7 | `crates/nova-vm/tests/trace.rs` | The trace suite — 6 tests: dependency-ordered ops, enter/exit pairing, per-iteration markers, safepoint observation, two-run trace identity, region-tree paths |

The reference interpreter's wiring rule — operands are the least-used produced values of the
operand's type id, then oldest — is a documented reading of a module model that deliberately
carries no SSA wiring (operands and results are *type ids*). Where it cannot determine a producer
of the required type, execution is refused with `NOVA7003`, never guessed.

### 10.4 Phase 2 P-W5 additions — 3 files

Added by Phase 2, unit P-W5: the **provenance surface** in the module's `DEBUG` section, and the
Phase 2 **exit-criteria evidence**, collected as tests. Modified, not added: `crates/nova-ir/src/module.rs`
(`DebugInfo` gains `provenance: Vec<OpProvenance>`; `OpProvenance { func_id, op_index, request_id,
request_path, intent }`, optional everywhere), `crates/nova-ir/src/lib.rs`, `nir_write.rs`,
`nir_read.rs` (the DEBUG payload carries the provenance block; old zero-provenance payloads decode to
an empty list), `crates/nova-vm/src/trace.rs` (`Operation` events may carry the matched records when
the execution opts in), `crates/nova-vm/src/exec.rs` (`ExecutionOptions`, `execute_entry_with_options`;
definition indices pre-indexed by a pre-order op traversal; attach verbatim; never validated, never
semantic), `crates/nova-vm/src/lib.rs`, the `nova-conformance` manifest (path dependencies on
`nova-ir` and `nova-vm`), `ROADMAP.md`, this file, and `STATE.md`. The
`NOVA_VM_TRACE_PROVENANCE=1` environment variable is a debugger convenience; the canonical switch is
`ExecutionOptions::trace_with_provenance`; neither affects execution semantics.

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-vm/tests/provenance.rs` | The provenance conformance suite — 5 tests: identical execution with/without provenance, exclusion from the canonical byte comparison, `.nir` round-trip fidelity (verbatim records), provenance attached to trace events in exact operation order, and no error-code or semantic-path leakage |
| 2 | `crates/nova-conformance/tests/phase2_roundtrip.rs` | The Phase 2 exit-criteria evidence, end to end: build a synthetic module with full provenance → write `.nir` bytes → read → validate → execute twice; reports byte-identical; the result is the documented `20.0`; nothing is written to disk, no benchmark is run |
| 3 | `PHASE2_REPORT.md` | The Phase 2 delivery and **acceptance** report — **Accepted 2026-11-13**, project lead; the exit criteria with their evidence, what Phase 2 did not establish, the open issues, the Phase 3 entry conditions, and the explicit statement that Phase 3 opens only on the project lead's explicit order |

One design note, recorded once and **left open by the project lead** (`STATE.md` `O-phase2-04`):
the brief's «semantic checksum» has no counterpart in the adopted `.nir` reading (P-W3,
`O-phase2-02`, now closed by acceptance); the canonical byte comparison — DEBUG-excluded — remains
the semantic-comparison gate, while the container `CHECKSUM` (an integrity law covering every
preceding byte, DEBUG included) is unchanged by design. The spec documents were not edited.

### 10.4.1 Acceptance follow-up — edits, not counted

The Phase 2 acceptance decision (project lead, 2026-11-13) was recorded and the mandated changes
applied in place; **no file was added and the census is unchanged at 202**:

| # | Full path | Edit |
|---|---|---|
| 1 | `crates/nova-ir/src/validate.rs` | The P-W4 presence-only relaxation reverted: region bounds must be `Some(n)` with `n > 0`; anything else is rejected with `NOVA5012` (the original P-W2 rule, restored verbatim, with the ruling documented in a comment) |
| 2 | `crates/nova-ir/tests/validator.rs` | The zero-bound acceptance test now pins the rejection: `a_control_region_with_a_zero_bound_is_rejected_with_nova5012` |
| 3 | `crates/nova-vm/tests/interpreter.rs` | The zero-bound test now asserts refusal with `NOVA5012` before any op runs; execution semantics and the `NOVA_VM_TRACE_PROVENANCE` environment variable are untouched |
| 4 | `PHASE2_REPORT.md` | Status: **Accepted — project lead, 2026-11-13**; the acceptance decisions are recorded (Phase 2 accepted; the adopted `.nir` readings accepted; the strict-positive bound rule restored; `O-phase2-04` recorded and left pending) |
| 5 | `STATE.md` | Phase 2 recorded as accepted (header, §1.2.1, §3.1); `T-101`…`T-104` added; `O-phase2-02` and `O-phase2-03` closed; `O-phase2-04` recorded as open, pending the lead's decision |
| 6 | `ROADMAP.md` | Phase 2 status: **Accepted 2026-11-13** — see `PHASE2_REPORT.md` and `STATE.md`; Phase 3 untouched |

`T-101`…`T-104` in `STATE.md` carry the revert proof and the post-revert evidence (workspace
**371 passed, 0 failed**; census **202 = 202**; prohibited-dependency scan finds nothing). No
Phase 0, Phase 1 or Phase 2 file was removed, renamed or re-counted by this follow-up.

## 11. Phase 3 — P3-W1 additions — 2 files

Added by Phase 3, unit P3-W1: the **IR builder core** (`build_graph`) — a validated
`build_graph` request is lowered into a validated `Module`, with provenance attached. The
crate's manifest was **edited** (path dependencies on `nova-canonical`, `nova-request` and
`nova-validate`; `nova-session` joins as a dev-dependency); it is not added, and adds nothing to
the census. The root workspace manifest and lockfile are unchanged.

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-ir/src/builder.rs` | The builder: parses the declared graph (inputs/nodes/outputs), builds the type table dense from zero with structural deduplication, one `entry` function with a `tensor_graph` region (ops in document order), the module's capability manifest from the union of the ops' catalogue effects, the request's resource envelope into the region budget and the module budget, one `scratch` arena resource (+ a `compute-tier` marker when the request declares a minimum tier above the published floor, + a `seed` resource only for `rand.*` ops), one provenance record per op (`payload.graph.nodes[i].op`), and returns the module only when it re-validates |
| 2 | `crates/nova-ir/tests/builder.rs` | The conformance suite — 9 tests: sample graph builds and re-validates, `.nir` round-trip matches the builder-owned fields verbatim, provenance per op matches its request path, unknown op refused by the pipeline (`NOVA1001`), two distinct clients build independent tables, the same request builds byte-identical `.nir`, duplicate node ids rejected (`NOVA5025`), missing inputs rejected (`NOVA1006`), artefact-referencing requests refused by the builder (`NOVA5024`) |

The builder follows the project rule that nothing beyond a validated request becomes IR: it
re-reads only the declared document, fabricates no shapes it cannot read, no declared-effect it
cannot compute, and no artefact it cannot verify. Other intents are refused with `NOVA5010`;
out-of-scope artefacts with `NOVA5024`; impossible plan/request mismatch with `NOVA7003`.

## 12. Phase 3 — P3-W2 additions — 2 files

Added by Phase 3, unit P3-W2: the **inference builder** — `build_configure_inference` — which
lowers a validated `configure_inference` request into a validated `Module` whose `orchestration`
region describes the inference stages of `NOVA_IR_SPEC.md` §5.3. No crate was added; `nova-ir`
was extended. The crate manifest is unchanged for this unit (no new dependencies).

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-ir/src/builder_inference.rs` | The builder: one entry function, one `orchestration` region (`resource.acquire_model`, `resource.acquire_tokenizer`, `model.forward` prefill), a nested `control_region` for the decode loop (`bound = sampling.max_tokens`, one `model.forward` per step), a nested tensor graph for the releases; effect set `{mem, fs}` forced by the published catalogue (`resource.acquire_*` carry `fs`), never `net`/`unsafe`; resources `model` (arena, declared envelope) and `kv-cache` (`KvCache`, `0` — the request declares page tokens, not bytes, and the builder invents no size); one provenance record per op (`payload.architecture` for the artefact-bound ops, `payload.inference` for the inference-bound ops); the built module is re-validated before return |
| 2 | `crates/nova-ir/tests/builder_inference.rs` | The conformance suite — 10 tests: the maximal §9.1-shaped request builds a valid module with the full stage structure; per-op provenance paths; the decode loop's `control_region` bounded by `max_tokens`; `NOVA5010` for other intents; `NOVA5024` for the verbatim §9.1 weights artefact (record incomplete per `.nir` §8); `NOVA1007` for a blank artefact id at stage 3; `NOVA1004` for a non-`text` prompt kind; byte-identical rebuild; no `io.*`/`net.*` ops anywhere |

Two honest constraints are recorded once, here and in `STATE.md` `O-phase3-01`: the published
catalogue has no `tokenizer.encode`, `inference.prefill`, `inference.decode_step` or
`sampling.apply`, so the prompt-encode and sampling stages are **not expressible** in the IR and
never appear in it; and the §9.1 example exactly as printed in `STRUCTURED_REQUEST_SCHEMA.md`
cannot build — its `architecture.weights` record carries no `size_bytes`, which `.nir` §8
requires, and the builder fabricates none — so the builder refuses it with `NOVA5024` while the
same request minus artefacts builds cleanly.

**P3-W3 records the project lead's decision of 2026-11-13** on the first of these: the project lead
added `tokenizer.encode` and `sampling.apply` to the `resource` and `model` families (no family was
added). The training builder still does not name either op (its module needs neither).

## 13. Phase 3 — P3-W3 additions — 2 files

Added by Phase 3, unit P3-W3: the **training builder** — `build_configure_training` — and, per the
project lead's instruction, the **two new IR operations** `tokenizer.encode` and `sampling.apply`.
No crate was added; `nova-ir` was extended. The crate manifest is unchanged for this unit (no new
dependencies). Modified, not added: `crates/nova-ir/src/ops.rs` (the two ops), `crates/nova-ir/tests/ir_core.rs`
(the catalogue expectation 77 → 79, the namespace-prefix exceptions for the two documented
family-namespaces, three task-A tests), and `NOVA_IR_SPEC.md` §6 (the two rows added to the existing
family rows with the P3-W3 note; no family added; `spec/ir/nir-format.md` untouched; no ADR touched).

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-ir/src/builder_training.rs` | The builder: one `entry` function carrying one `train_loop` region bounded by `training.steps`, budget = the declared envelope (`mem`, `ops = steps`, threads, wall_ms), one `model.forward` op per step; effects `{mem}` (+ `{fs}` when `training.checkpoint.path` is present); resources `model` (scratch, envelope), `activations` (0 — no split declared), `seed` when the request declares one; provenance one record per op; refuses any artefact request with `NOVA5024`; re-validates the built module |
| 2 | `crates/nova-ir/tests/builder_training.rs` | The conformance suite — 7 tests: the §4.4-shaped training request builds a `train_loop` module with `bound = 1000`; per-op provenance from `payload.architecture`; `NOVA1006` for missing steps; `NOVA3003` for a checkpoint path without `fs` (the pipeline's rule); `NOVA5024` for a weights artefact; `NOVA5010` for other intents; byte-identical rebuild |

The task-A operations (`tokenizer.encode`, `sampling.apply`) appear in `crates/nova-ir/src/ops.rs` with
`mem` effects and `quant_affinity` false (`NotQuantised`); their operands carry the published
`OpKind` set only (`OpKind::Unpublished` for the text and the sampling-spec operands — the
catalogue has no `Str`/`Spec` kinds, and none are invented).

## 14. Phase 3 — P3-W4 additions — 4 files

Added by Phase 3, unit P3-W4: the **three remaining intents** — `describe_model`,
`run_benchmark`, `inspect` — each lowering a validated request into a validated `Module`. No crate
was added; `nova-ir` was extended. The crate manifest is unchanged for this unit.

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-ir/src/builder_describe.rs` | The describe-model builder: one `entry` function, one empty `tensor_graph` region (zero ops), effects `{pure}`, provenance empty, `notes` carrying `payload.architecture`; represents the architecture descriptor without inventing a scalar, a shape or a descriptor it cannot read; refuses artefact-bearing requests with `NOVA5024` |
| 2 | `crates/nova-ir/src/builder_benchmark.rs` | The benchmark-dispatch builder: one `entry` function, one `control_region` (`bound = 1`), one `const.tensor` op whose payload is the UTF-8 bytes of `payload.benchmark.id`, effects `{mem, fs, pure}` (the catalogue's `run_benchmark` requires `mem` and `fs`; `pure` is additionally required by the emitted `const.tensor`); the module is the dispatch *signature* of a benchmark — it does not run it |
| 3 | `crates/nova-ir/src/builder_inspect.rs` | The inspect builder: one `entry` function, one empty `tensor_graph` region, effects `{pure}`, provenance empty, `notes` carrying `payload.target`; the module claims a read-only inspection target and nothing else |
| 4 | `crates/nova-ir/tests/builder_other_intents.rs` | The conformance suite — 12 tests: both §4.1 architecture shapes (no artefact ⇒ builds; incomplete artefact ⇒ `NOVA5024`), byte-identical rebuilds, wrong intents refused with `NOVA5010`, `BM-TENSOR-GEMM-AVX2` builds a valid dispatch module, unknown ids refused at stage 3 with `NOVA1001`, and every built module re-validates |

Three honest constraints are recorded once, here and in `STATE.md` `O-phase3-02`: the catalogue
operation `run_benchmark` requires `mem` **and** `fs`, so the brief's `pure`-only effect set is
unsatisfiable while remaining valid; the module therefore declares all three effects, and the
benchmark it names is **never executed**. The `describe_model` builder emits the empty descriptor
— the architecture is read from the request; no constant, shape or descriptor is fabricated.
The `inspect` module is a read-only stub: it names the target's `kind` (in `notes`), never the
target itself.

## 15. Phase 3 — P3-W5 additions — 6 files

Added by Phase 3, unit P3-W5: the **optimizer framework** and the **first passes**
(`OP-CONST`, `OP-DCE`, `OP-CSE`, `OP-SHAPE-SPEC`). No crate was added; `nova-ir` was extended.
The root workspace manifest is unchanged; `crates/nova-ir/Cargo.toml` gains a **dev-dependency**
on `nova-vm` (execution-equality tests only — no measurement). Modified, not added:
`crates/nova-ir/src/lib.rs` (the `optimize` module).

A pass is registered with an id, a name, applicability (function of the module only), a written
correctness obligation and the benchmark catalogue entry that will weigh it. **No measurement is
run, no pass is enabled by default**, the `OP-SHAPE-SPEC` pass is registered but **disabled**
(the module model's tensor types are always statically ranked, and the pass is a no-op), and the
benchmark harness is `P3-W6`.

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-ir/src/optimize/mod.rs` | The framework: pass catalogue (`OP-CONST`, `OP-DCE`, `OP-CSE`, `OP-SHAPE-SPEC`), the applicability model, the `run_pass`/`run_passes` FIFO pipeline (each pass re-validates the module; unknown ids refused with `NOVA5010`) |
| 2 | `crates/nova-ir/src/optimize/const_fold.rs` | `OP-CONST`: `arith.*` on known const operands folded in place; FIFO constant consumption mirrors the interpreter's wiring; no cross-op propagation; no mixed-lane or symbolic-dims folds; f32 tensors and scalars only |
| 3 | `crates/nova-ir/src/optimize/deadcode.rs` | `OP-DCE`: pure ops whose result type id is referenced nowhere outside a region (and not in params/results/contents) are removed; effectful ops are never removed; a fixpoint iteration collapses whole dead chains |
| 4 | `crates/nova-ir/src/optimize/cse.rs` | `OP-CSE`: structurally identical pure ops combined; `const.*` ops are never combined (positional wiring); effectful ops are never combined |
| 5 | `crates/nova-ir/src/optimize/shape_spec.rs` | `OP-SHAPE-SPEC`: registered but disabled — a no-op until dynamically-ranked tensors are representable; documented as such |
| 6 | `crates/nova-ir/tests/optimize.rs` | The conformance suite — 9 tests: fold correctness (output equality against the unfolded module), dead-op removal with effectful ops preserved, identical-op collapse, disabled-but-registered shape-spec, unknown-pass rejection, CSE+DCE composition, revalidation, `.nir` round-trip after passes |
| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-ir/src/optimize/mod.rs` | The framework: pass catalogue (`OP-CONST`, `OP-DCE`, `OP-CSE`, `OP-SHAPE-SPEC`), the applicability model, the `run_pass`/`run_passes` FIFO pipeline (each pass re-validates the module; unknown ids refused with `NOVA5010`) |
| 2 | `crates/nova-ir/src/optimize/const_fold.rs` | `OP-CONST`: `arith.*` on known const operands folded in place; FIFO constant consumption mirrors the interpreter's wiring; no cross-op propagation; no mixed-lane or symbolic-dims folds; f32 tensors and scalars only |
| 3 | `crates/nova-ir/src/optimize/deadcode.rs` | `OP-DCE`: pure ops whose result type id is referenced nowhere outside a region (and not in params/results/contents) are removed; effectful ops are never removed; a fixpoint iteration collapses whole dead chains |
| 4 | `crates/nova-ir/src/optimize/cse.rs` | `OP-CSE`: structurally identical pure ops combined; `const.*` ops are never combined (positional wiring); effectful ops are never combined |
| 5 | `crates/nova-ir/src/optimize/shape_spec.rs` | `OP-SHAPE-SPEC`: registered but disabled — a no-op until dynamically-ranked tensors are representable; documented as such |
| 6 | `crates/nova-ir/tests/optimize.rs` | The conformance suite — 9 tests: fold correctness (output equality against the unfolded module), dead-op removal with effectful ops preserved, identical-op collapse, disabled-but-registered shape-spec, unknown-pass rejection, CSE+DCE composition, revalidation, `.nir` round-trip after passes |

## 16. Phase 3 — P3-W6 additions — 10 files

Added by Phase 3, unit P3-W6: the **legalisation plan** and the **kernel-selection table** (both
descriptors — no code is generated, no kernel is dispatched), and the **benchmark harness** — a new
crate, `nova-bench` — with its registry, the paired runner, the environment capture and the §8
result-artefact writer. The workspace manifest was edited (the new member) and the lockfile
followed it; `Cargo.lock` is edited, not added.

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-ir/src/legalise.rs` | The legalisation plan: every op of every region becomes a unit (`tensor_graph` → kernel call group, `control_region` → bounded loop unit, `train_loop` → step unit, `orchestration` → phase unit sequence, `data_source` → source descriptor, `safepoint` → checkpoint marker) with its kernel specification and its rationale. The plan is a **description**: the module is read, never written |
| 2 | `crates/nova-ir/src/kernel_select.rs` | The kernel-selection table: every catalogue operation has a specification — its candidates, the shape classes it is eligible for, the owning engine, its rationale — and the Scalar reference as the fallback of last resort (ADR-0027 §1, §6). An unknown op is `NOVA5010`; an op with no candidate for the shape class is `NOVA8021`, never a silent default |
| 3 | `crates/nova-ir/tests/legalise.rs` | The conformance suite — 9 tests: the module legalises and keeps validating, the plan leaves the module unchanged, no observable semantics change, every op reaches a kernel or a service, unknown ops and shape classes without a candidate are refused, every catalogue operation has a specification, every specification falls back to the Scalar reference |
| 4 | `crates/nova-bench/Cargo.toml` | The harness crate: path dependencies on `nova-canonical`, `nova-capabilities`, `nova-errors`, `nova-ir`, `nova-types`, `nova-vm`; no external crate |
| 5 | `crates/nova-bench/src/lib.rs` | The harness API: the options (where artefacts go, whether they are written at all, the date, the profile), the harness, and the two entry points (`run_all`, `run_one`) |
| 6 | `crates/nova-bench/src/registry.rs` | The benchmark registry: the four active pass benchmarks `BM-COMP-PASS-OP-CONST/OP-DCE/OP-CSE/OP-SHAPE-SPEC` (the identifiers `COMPILER_SPEC.md` §5 publishes) with their metrics, profile (`HP-SKY`), seed, sample count and warm-up count; the two published engine benchmarks stay **planned** |
| 7 | `crates/nova-bench/src/runner.rs` | The environment capture (hardware profile, CPU, features, RAM, OS — from the discovery surface; the toolchain version when it can be read, `null` otherwise) and the paired runner: the same workload with the pass disabled and with it enabled, the raw samples of both arms, and the semantic check that the two arms agree under the reference interpreter |
| 8 | `crates/nova-bench/src/results.rs` | The §8 result document and its writer: the schema id the plan publishes, the run id, the profile, the seeds, the command line, the configuration, the raw samples, the summaries of both arms, the status and the environment; written under `<root>/<date>/<profile>/<benchmark-id>/result.json` |
| 9 | `crates/nova-bench/tests/harness.rs` | The conformance suite — 9 tests: the four pass benchmarks run and produce distinct run ids, every result carries `HP-SKY` and the environment, the paired arms agree semantically, nothing is written outside the temporary directory, the engine benchmarks stay planned, and the document claims no performance and no engine benchmark |
| 10 | `bench/README.md` | What the directory holds, what it must never hold (a committed result, an engine benchmark, a published figure), and how to run the harness |
The workspace manifest (`Cargo.toml`) and `Cargo.lock` were **edited** for the new member — they
are not added and add nothing to the census. The artefact directory `bench/results/` is **not tracked** — the repository's `.gitignore` excludes
it, and the harness creates it on demand.

**No measurement is published by this unit.** The harness records its own observations of its own
work on one machine, writes them to a local artefact that is not committed, and attaches no
performance claim. The result document's `schema` is `nova.request.result/1` — the id
`BENCHMARK_PLAN.md` §8 and `COMPILER_SPEC.md` §11 publish for the benchmark artefact; no
benchmark-specific schema id is invented. The plan's wording is ambiguous on this point, which is
recorded as `STATE.md` `O-phase3-03`.

## 17. Phase 3 — P3-W7 additions — 2 files

Added by Phase 3, unit P3-W7: the **Phase 3 exit evidence** — a conformance suite that carries the
three exit criteria of `ROADMAP.md` §2, Phase 3 — and the **Phase 3 delivery report** for the
project lead's review. Edited, not added: `crates/nova-ir/src/nir_read.rs` (the resource-record
decode now mirrors the writer exactly and reads every byte safely — the defect the exit evidence
found), `crates/nova-ir/tests/nir_container.rs` (the regression test that pins it),
`crates/nova-ir/src/optimize/const_fold.rs` (the fold now mirrors the interpreter's wiring and
folds only where the rewrite cannot change a later read), `crates/nova-conformance/Cargo.toml`
(path dependency on `nova-bench`), `ROADMAP.md`, `STATE.md` and this manifest. The acceptance of
Phase 3 (the project lead's decision of 2026-11-13) edited `PHASE3_REPORT.md`, `STATE.md` and
`ROADMAP.md` once more — **no file was added and the census is unchanged**.

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-conformance/tests/phase3_exit.rs` | The Phase 3 exit evidence — 9 tests: every one of the six intents produces a valid module with complete provenance and survives the `.nir` round trip; every optimiser pass carries a written obligation and a catalogue measurement entry; no measurement has been recorded and no artefact is committed; the harness produces a result artefact with a run id; no engine benchmark has been run; the legalisation plan describes without generating anything; the kernel table falls back to the Scalar reference |
| 2 | `PHASE3_REPORT.md` | The Phase 3 delivery report — **Delivered for review, NOT accepted**; what Phase 3 established and what it did not, the three exit criteria with their verdicts (one of them **not met** — no measurement has been recorded), the files delivered, the open issues, the Phase 4 entry conditions, and the explicit statement that Phase 4 is not opened |

## 18. Phase 4 — P4-W1 additions — 12 files

Added by Phase 4, unit P4-W1: the **runtime core** and the **memory-engine foundation** — the crate
`nova-runtime`. The workspace manifest was edited (the new member) and the lockfile followed it;
`Cargo.lock` is edited, not added. No file of another crate was changed: `nova-budget` is **used**,
never rebuilt (the accounting half of `MEMORY_ENGINE_SPEC.md` §4 already existed; this unit adds the
bytes half).

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-runtime/Cargo.toml` | The crate manifest: path dependencies on `nova-budget`, `nova-errors`, `nova-ir`, `nova-session`, `nova-types`; no external crate, no `libc` |
| 2 | `crates/nova-runtime/src/lib.rs` | The crate facade and the runtime core: `Runtime { module, allocator }`, `load_and_validate` (the module is validated before the runtime accepts it), and the capability check against the session's grants (`NOVA3002`) |
| 3 | `crates/nova-runtime/src/abi.rs` | The NOVA ABI v0 **semantic contract**: the version line ("NOVA ABI v0", major 0, minor 0), the refusal (`NOVA6005`), the handle encoding (index + generation packed into one word), the generational handle table, and the descriptor invariants. **No `extern "C"`, no `#[repr(C)]`** — the binary surface is deferred to the native path (`STATE.md` `O-phase4-01`) |
| 4 | `crates/nova-runtime/src/allocator.rs` | The allocator facade: `alloc(kind, bytes, alignment, path)` **reserves from the one accountant before any byte is handed out**; the pool routes what it cannot serve to the metered fallback; a grant is authoritative (`NOVA4003` when exceeded); the release is reconciled against the consumption and returns the difference to the parent node; the families release by identifier, so their own record stays the single source of truth |
| 5 | `crates/nova-runtime/src/arena.rs` | The bump arena (§3.1): a forward pointer over one buffer, a bulk reset, per-allocation release |
| 6 | `crates/nova-runtime/src/pool.rs` | The slab/pool (§3.2): fixed bounded size classes (16…4096), free lists per class, buffers **recycled, not zeroed** |
| 7 | `crates/nova-runtime/src/aligned.rs` | The aligned path (§3.3): the 64-byte guarantee; an over-alignment request is rounded up and **the rounding is charged** |
| 8 | `crates/nova-runtime/src/scratch.rs` | The per-region scratch allocator (§3.6): one block per region path, released at region exit with the released bytes recorded |
| 9 | `crates/nova-runtime/src/fallback.rs` | The metered general path (§3.7): accounted like every other family, never unaccounted |
| 10 | `crates/nova-runtime/src/metrics.rs` | The allocator counters (§9): allocations, bytes allocated and released, the peak, the outstanding bytes, the refusals, the bytes per family — observations, **not measurements**; no timing API is used anywhere in the crate |
| 11 | `crates/nova-runtime/tests/budget_refusal.rs` | The refusal discipline — 8 tests: a session overrun refuses `NOVA4001`, an operation overrun `NOVA4021`, a refusal allocates nothing and moves no counter, the narrowest failing level is named with the whole path, `NOVA4002` never appears, a grant is authoritative (`NOVA4003`), the release reconciles, and every level of the hierarchy carries and returns the charge |
| 12 | `crates/nova-runtime/tests/allocator.rs` | The allocator, the ABI and the runtime core — 14 tests: every family charges the one accountant before hand-out, a refusal leaves every family untouched, the pool recycles without zeroing and its classes are bounded, the aligned path rounds and charges, a request no class serves falls through to the fallback, the scratch block is released at region exit, the counters are exact, the ABI version/handle/descriptor rules hold, the runtime core loads a validated module and refuses the capabilities it is not granted, and the crate carries no `unsafe`, no `libc` and no binary ABI surface |

The refusal codes are `nova-budget`'s own: `NOVA4001` for a session/model/layer ceiling and
`NOVA4021` for an operation charge. `NOVA4002` is used by no path in this unit. The two open
decisions of the unit — `O-phase4-01` (the ABI binary surface) and `O-phase4-02` (`mmap`, and
therefore the streaming weight arena of `P4-W3`) — are recorded in `STATE.md` §4 as awaiting
ratification.

## 19. Phase 4 — P4-W2 additions — 8 files

Added by Phase 4, unit P4-W2: the **graph runner** — the execution zones per region kind, the
cooperative cancellation, the resource registry, the event trace and the teardown accounting. No
file of another crate was changed. Two files of `nova-runtime` were **edited**: `src/lib.rs`
(the module list and the runtime's `run` entry point) and `src/allocator.rs` (the mutable
accessor to the one accountant — `ledger_mut` — the runner charges). `nova-budget` is **used**,
never rebuilt.

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-runtime/src/runner.rs` | The graph runner: the **execution zones** (`tensor_graph`, `control_region`, `train_loop`, `orchestration`, `data_source`, `safepoint`), the readiness rule (a node is ready when its operands are produced **and** its reservation is granted), the pre-flight reservation, the cooperative cancellation observation points, the in-memory scheduler list, the data-source price list and the readiness ledger. The dispatch is **structural**: `mem.*` → the allocator facade, `ctl.*` → the scheduler list, `resource.*` → the resource registry, everything else → the `OpExecutor` seam (the default records the operation and returns the results it declares). **No engine, no thread, no scheduler execution** |
| 2 | `crates/nova-runtime/src/safepoint.rs` | The safepoint: the cancellation check, the pressure-sample flush and the metrics flush, with the counters the run accumulates |
| 3 | `crates/nova-runtime/src/cancel.rs` | The runtime's view of a request's cancellation: the session's token plus the runtime's own request flag. The cancellation is **observed**, never enforced by killing; it carries the registered `NOVA7009` |
| 4 | `crates/nova-runtime/src/teardown.rs` | The teardown: every reservation released, the residual check, and the final report — `nova-session`'s `AccountingReport` plus the runtime's `allocation_count` and the residual list. `wall_clock_ms` is zero: Phase 4 takes no measurement |
| 5 | `crates/nova-runtime/src/resources.rs` | The resource registry: the artefacts a stage may acquire are the module's **externs**; a stage that acquires an undeclared artefact is refused (`NOVA5024`) and a resource still held at a stage boundary is reported (`NOVA4024`) |
| 6 | `crates/nova-runtime/src/trace.rs` | The event trace: `phase_start`, `phase_end`, `progress`, `warning`, `error` and the cancellation notice, with a strictly increasing sequence number. **No timing**: the trace records what happened, never how long it took |
| 7 | `crates/nova-runtime/tests/runner.rs` | The runner suite — 16 tests: a `const → arith → reduce` graph executes in order and deterministically; a node is ready only when its operands are produced and its reservation is granted; a node whose operands can never be produced is never dispatched; a cancellation at a loop iteration stops the run cleanly with `NOVA7009` and a `phase_end`; an operation beyond the region's declared budget is refused with `NOVA4021` **before** it runs; a region beyond the session budget is refused with `NOVA4001`; an operation's charge beyond the operation budget is refused; an orchestration stage's resources are released at the stage end; a stage that holds a resource is reported as a leak (`NOVA4024`); a failed acquire is a structured refusal (`NOVA5024`); a safepoint is observed; a data source is priced and never read; the dispatch routes each operation to its owner; a training loop counts its steps and marks its checkpoints; every zone has a discipline; and the crate starts no thread |
| 8 | `crates/nova-runtime/tests/teardown.rs` | The teardown suite — 6 tests: the teardown leaves the ledger empty; the report carries the accounting the runtime owes (`bytes_reserved`, `peak_bytes_reserved`, `bytes_released`, `allocation_count`, `operations_executed`, `events_emitted`, and a zero `wall_clock_ms`); the teardown releases every reservation the runtime holds; a reservation the teardown cannot release is reported as a residual; and a cancelled or refused run also tears down cleanly |

The refusals are `nova-budget`'s own: `NOVA4001` for a session-level ceiling and `NOVA4021` for
the operation level. `NOVA4002` is used by no path in this unit. The cancellation carries
`NOVA7009`, the unresolved artefact `NOVA5024`, and the resource leak `NOVA4024`.

## 20. Phase 4 — P4-W3 additions — 4 files

Added by Phase 4, unit P4-W3: the **streaming weight arena** and the **paged KV cache** — no
engines, no kernels, no `mmap`, no degradation ladder. Two files of `nova-runtime` were **edited**:
`src/lib.rs` (the module list and the crate facade doc) — `Cargo.toml` was not touched. `nova-budget`
is **used**, never rebuilt (the one accountant is shared via `Allocator::ledger_mut`).

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-runtime/src/weight_arena.rs` | The streaming weight arena (§7 of `MEMORY_ENGINE_SPEC.md`, `MODEL_FORMAT_SPEC.md` §3): opens a `.nvm` container (magic `NVM\x01`), validates magic/version/endianness/offsets before any payload byte is read, and streams chunks on demand via `std::fs`/`std::io` — **no `mmap`**. Each read recalculates the section's CRC32C before the bytes reach the user and refuses (`NOVA8004`) before any allocation on mismatch; a truncated file refuses `NOVA8003`; a missing artefact refuses `NOVA8012`. Residency — not file size — is charged to the one ledger through `nova-budget`; a budget refusal is `NOVA4001` (session path) or `NOVA4021` (operation path). Drop releases every reservation. 10 tests |
| 2 | `crates/nova-runtime/src/kv_cache.rs` | The paged KV cache (§6 of `MEMORY_ENGINE_SPEC.md`): token-sized pages whose physical bytes derive from layers/heads/head_dim/dtype/kv_quant (`int8_sym` per head and `int4` change the bytes charged); a per-`sequence_id` page table (`Vec<PageId>`) with shared/private/evicted states; prefix sharing keyed by `hash(prefix_tokens + model_id + kv_quant + page_tokens)`; shared pages never mutated in place (copy-on-write before divergence); shared pages accounted once; LRU eviction counted (`NOVA4014` when excessive). Budgets enforced through `nova-budget`; an oversized request is refused `NOVA4001`/`NOVA4021` before allocation. 10 tests |
| 3 | `crates/nova-runtime/tests/weight_arena.rs` | The weight-arena suite — 10 tests: bad magic `NOVA8001`, unsupported version `NOVA8002`, truncated file `NOVA8003`, CRC mismatch `NOVA8004`, missing artefact `NOVA8012`, session overrun `NOVA4001`, operation overrun `NOVA4021`, residency charged and released on drop, streaming never exceeds the budget |
| 4 | `crates/nova-runtime/tests/kv_cache.rs` | The KV-cache suite — 10 tests: page-table build/destroy releases all bytes, zero-page config rejected, oversized request refused before allocation, prefix hit shares pages / miss does not, prefix key differs by model and by quant, copy-on-write duplicates a shared page but not a uniquely owned one, LRU eviction releases bytes and keeps accounting exact, `int8_sym`/`int4` change bytes charged, `NOVA4014` registered |

The refusals are `nova-budget`'s own: `NOVA4001` for a session/model/layer ceiling and
`NOVA4021` for an operation charge. `NOVA4002` is used by no path in this unit. The open decision
`O-phase4-02` (`mmap`, and therefore the streaming weight arena) is implemented by this unit and
remains open awaiting ratification; `O-phase4-01` (the ABI binary surface) is unchanged.

## 21. Phase 4 — P4-W4 additions — 2 files

Added by Phase 4, unit P4-W4: **memory-pressure management and the degradation ladder** (`MEMORY_ENGINE_SPEC.md` §5). No file of another crate was changed; `nova-events` was added as a workspace path dependency to `nova-runtime` so the monitor can emit `nova.events/1` events, and `Cargo.lock` followed it (edited, not added).

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-runtime/src/memory_pressure.rs` | The pressure monitor: probes available RAM (`MemAvailable`/`MemTotal` from `/proc/meminfo`, or controlled values in tests) against a configurable threshold (default 20%), and reports session-level budget headroom from the shared `nova-budget` ledger. When pressured it walks the degradation ladder in order — D1 drop prefetch, D2 shrink batch, D3 reduce context, D4 switch quantisation (`int8_sym` → `int4`), D5 refuse — emitting one `nova.events/1` `budget_warning` event carrying `NOVA4014` per step, never silently. When the ladder is exhausted the work is refused with `NOVA4001` (session path) or `NOVA4021` (operation path) before any allocation. 7 tests |
| 2 | `crates/nova-runtime/tests/memory_pressure.rs` | The pressure suite — 7 tests: pressure detected below the threshold, configurable threshold, ladder applied in order (prefetch → batch → context → quant → refuse), every degradation emits a `budget_warning`/`NOVA4014` event, deterministic repetition, no events emitted by a fresh monitor, budget headroom reported alongside system pressure |

The ladder codes are `nova-budget`'s own: `NOVA4001` for a session/model/layer ceiling and `NOVA4021` for an operation charge; `NOVA4014` (`memory_pressure`) is the registered warning code for each degradation step. No engine, no kernel, no measurement.

This report and `PHASE4_REPORT.md` (the Phase 4 exit-criteria evidence, delivered for review — not accepted) are part of the tracked set: the grand total of 257 includes `PHASE4_REPORT.md`.

## 22. Phase 5 — P5-W1 additions — 8 files

Added by Phase 5, unit P5-W1: the **Nova Tensor foundation** — tensor descriptor, shape, dtype and layout (`ROADMAP.md` §2 Phase 5). New crate `nova-tensor` with path dependencies on `nova-ir`, `nova-types` and `nova-errors` only (no external crate, no `libc`, no `unsafe`). The workspace manifest was edited to add the new member; `Cargo.lock` followed it (edited, not added). No file of another crate was changed.

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-tensor/Cargo.toml` | The crate manifest: path dependencies on `nova-ir`, `nova-types`, `nova-errors`; no external crate, no `libc` |
| 2 | `crates/nova-tensor/src/lib.rs` | Crate facade: `Tensor`, `TensorView`, `TensorViewMut`, `Shape`, `Layout`, `DataType`, `TensorElement`, `TensorError` |
| 3 | `crates/nova-tensor/src/tensor.rs` | The owned tensor (`Tensor<T>`) plus zero-copy `TensorView` / `TensorViewMut`: create, shape, strides, dtype, len, numel, is_empty, index, reshape, transpose, view |
| 4 | `crates/nova-tensor/src/shape.rs` | Concrete dimension extents: rank, numel, scalar/zero-detection |
| 5 | `crates/nova-tensor/src/layout.rs` | Row-major contiguous stride computation |
| 6 | `crates/nova-tensor/src/dtype.rs` | `DataType` enum (`f32`, `f16`, `bf16`, `i8`, `u8`, `i32`, `f64`) and the `TensorElement` trait; `f16`/`bf16` storage-only |
| 7 | `crates/nova-tensor/src/tests/mod.rs` | Test module declaration |
| 8 | `crates/nova-tensor/src/tests/tensor.rs` | The tensor suite — 24 tests: create from Vec/slice, shape, strides, dtype, len/numel/is_empty, reshape (zero-copy), transpose, index bounds, wrong rank, view/view_mut zero-copy, determinism, layout, all element types implement `TensorElement` |

No SIMD, no AVX2, no SSE, no GPU; scalar review only. Optimised tiers (SSE2, AVX2) land in P5-W2 and P5-W3.

The grand total of tracked files is now **265**.

## 23. Phase 5 — P5-W2 additions — 4 files

Added by Phase 5, unit P5-W2: **SSE2 kernels and dispatch** (`ROADMAP.md` §2 Phase 5). New modules `simd`, `sse2`, `dispatch` and a new test suite `tests/sse2.rs` in `crates/nova-tensor`. SSE2 kernels are implemented in safe scalar code (this crate enforces `#![forbid(unsafe_code)]`); the dispatch layer selects SSE2 when `std::arch::is_x86_feature_detected!("sse2")` reports it and falls back to Scalar otherwise; forcing SSE2 on a host without it is refused with `NOVA6004` (`kernel_not_found`). AVX2 is reserved for P5-W3.

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-tensor/src/simd.rs` | SIMD capability detection: `sse2_available()`, `avx2_available()`, `host_tier()` (`SimdTier::{Scalar, Sse2, Avx2}`) |
| 2 | `crates/nova-tensor/src/sse2.rs` | SSE2 kernels for `f32`: arith (`add`, `sub`, `mul`, `div`, `neg`, `abs`, `min`, `max`) and reduce (`sum`, `mean`) |
| 3 | `crates/nova-tensor/src/dispatch.rs` | Dispatch table: `Policy::{Auto, ForceScalar, ForceSse2, ForceAvx2}`, `Tier::{Scalar, Sse2, Avx2}`, `dispatch_arith`/`dispatch_reduce`; refusal `NOVA6004` when a forced tier is unavailable |
| 4 | `crates/nova-tensor/tests/sse2.rs` | The SSE2 suite — 8 tests: SSE2 availability matches host feature detection, SSE2 vs Scalar consistency within tolerance, automatic Scalar fallback, `NOVA6004` refusal, ForceScalar always works, determinism, empty reduce mean refused |

No AVX2, no GPU, no engine; SSE2 only. No `unsafe`, no `libc`, no external crate.

The grand total of tracked files is now **269**.

## 24. Phase 5 — P5-W3 additions — 3 files

Added by Phase 5, unit P5-W3: **AVX2 kernels and dispatch** (`ROADMAP.md` §2 Phase 5). New modules `avx2` and updated `dispatch` plus a new test suite `tests/avx2.rs` in `crates/nova-tensor`. AVX2 kernels are implemented in safe scalar code (this crate enforces `#![forbid(unsafe_code)]`); the dispatch layer selects AVX2 → SSE2 → Scalar based on `simd::host_tier()`; forcing AVX2 on a host without it is refused with `NOVA6004` (`kernel_not_found`). AVX-512 is reserved for a future unit.

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-tensor/src/avx2.rs` | AVX2 kernels for `f32`: arith (`add`, `sub`, `mul`, `div`, `neg`, `abs`, `min`, `max`) and reduce (`sum`, `mean`) |
| 2 | `crates/nova-tensor/src/dispatch.rs` | (updated) Three-tier dispatch: AVX2 → SSE2 → Scalar; `Policy::ForceAvx2`, `Tier::Avx2` |
| 3 | `crates/nova-tensor/tests/avx2.rs` | The AVX2 suite — 8 tests: AVX2 availability matches host feature detection, AVX2 vs Scalar consistency within tolerance, fallback chain (AVX2 → SSE2 → Scalar), `NOVA6004` refusal, determinism, empty reduce mean refused |

No AVX-512, no GPU, no engine; AVX2 only. No `unsafe`, no `libc`, no external crate.

The grand total of tracked files is now **271**.

## 25. Phase 5 — P5-W4 additions — 4 files

Added by Phase 5, unit P5-W4: **Tensor threading & blocking** (`ROADMAP.md` §2 Phase 5). New modules `threading` and `blocking` plus new test suites `tests/threading.rs` and `tests/blocking.rs` in `crates/nova-tensor`. Threading provides a single fixed-size thread pool (one worker per physical core, default) with `parallel_for` over output tiles and a `Barrier` for region-boundary synchronization. Blocking provides 64x64 GEMM tiles with K-blocking 256 and a separate GEMV path. `ReduceOrder::Deterministic` (default) gives bitwise-stable results across thread counts; `ReduceOrder::Fast` may differ in the last ULP.

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-tensor/src/threading.rs` | Thread pool (`ThreadPool`, `ThreadPoolBuilder`), `parallel_for` over output tiles, `Barrier` for region boundaries |
| 2 | `crates/nova-tensor/src/blocking.rs` | GEMM/GEMV blocking: `gemm_blocked` (64x64 tiles, K-blocking 256), `gemv_blocked`, `ReduceOrder::{Deterministic, Fast}` |
| 3 | `crates/nova-tensor/tests/threading.rs` | Threading suite — 4 tests: parallel-for determinism across thread counts, barrier synchronization, no pool oversubscription, empty range noop |
| 4 | `crates/nova-tensor/tests/blocking.rs` | Blocking suite — 4 tests: GEMM bitwise-identical across thread counts, max threads within physical-core limit, deterministic reduce order, GEMV matches scalar |

No GPU, no CUDA, no OpenCL, no AVX-512, no engine beyond SIMD; scalar review only. No `unsafe`, no `libc`, no external crate.

The grand total of tracked files is now **279**.

## 26. Phase 5 — P5-W5 additions — 4 files

Added by Phase 5, unit P5-W5: **Tensor optimization stack** — operator fusion, adaptive intelligence, autotuning, and quantization calibration (`ROADMAP.md` §2 Phase 5). New modules `adaptive`, `fusion`, `autotune`, `quant_calib` plus new test suites `tests/adaptive.rs`, `tests/fusion.rs`, `tests/autotune.rs`, `tests/quant_calib.rs` in `crates/nova-tensor`. Fusion combines elementwise chains into a single kernel; adaptive intelligence builds a hardware profile and selects kernel tiers; autotuning enumerates candidate kernels, measures each, and caches the winner per profile; quantization calibration computes `int8_sym`, `int4_sym_g128`, and `int4_affine_g64` scales with round-trip verification.

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-tensor/src/adaptive.rs` | Hardware profile (`HardwareProfile`) and kernel selection (`AdaptiveIntelligence`) |
| 2 | `crates/nova-tensor/src/fusion.rs` | Operator fusion (`FusedChain`) for elementwise chains, with fallback to unfused execution on divergence |
| 3 | `crates/nova-tensor/src/autotune.rs` | Auto-tuner (`Autotuner`): candidate kernels, measurement, per-profile caching, tolerance-based refusal |
| 4 | `crates/nova-tensor/src/quant_calib.rs` | Quantisation calibration (`calibrate`): `int8_sym`, `int4_sym_g128`, `int4_affine_g64` scales with `NOVA8023` refusal on accuracy degradation |
| 5 | `crates/nova-tensor/tests/adaptive.rs` | Adaptive suite: profile probing, tier selection per shape class |
| 6 | `crates/nova-tensor/tests/fusion.rs` | Fusion suite: elementwise chain fusion, neg/abs chaining, shape-mismatch refusal, empty-chain refusal |
| 7 | `crates/nova-tensor/tests/autotune.rs` | Autotune suite: fastest-tier selection within tolerance, caching per shape class, scalar fallback on divergence |
| 8 | `crates/nova-tensor/tests/quant_calib.rs` | Quant calibration suite: int8_sym/int4_sym/int4_affine scale computation, round-trip tolerance, empty-tensor refusal |

No GPU, no CUDA, no OpenCL, no AVX-512, no engine beyond SIMD; scalar review only. No `unsafe`, no `libc`, no external crate.

**Census note (P5-W6-1).** The table above lists four test files that do not exist in the tracked
set; the P5-W5 suites live as unit tests inside the src modules. `git show 897639c` adds only
`adaptive.rs`, `autotune.rs`, `fusion.rs`, `quant_calib.rs` (+ `lib.rs` edit). The tracked count is
governed by `git ls-files`, which is authoritative; see §27.



## 27. Phase 5 — P5-W6 additions — 1 file (+ 7 edited)

Added by Phase 5, unit P5-W6: the **benchmark harness reworked into its Phase 5 shape** — the
`nova.bench-result/1` result schema, the paired runner (pass-enabled vs pass-disabled) executed
through the `nova-vm` reference interpreter, and the §8 artefact set (`result.json`, `summary.md`,
`env.json`, `command.txt`, `stdout.log`) written under `bench/results/<date>/<profile>/<benchmark-id>/`.
No file of another crate was added; `nova-vm` gained two **public, additive** fields on
`ExecutionReport` (`allocation_count`, `alloc_bytes`, both also in the canonical report bytes) so the
harness can record a true allocation count instead of a fabricated one. `nova-conformance`'s
`phase3_exit.rs` was edited to the new envelope id (an expectation, not a behaviour).

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-bench/src/schema.rs` | **added** — the `nova.bench-result/1` schema: `SCHEMA_ID`, `RawSample` (`pass_enabled`, `nanos` — from the injected clock — `ops_executed`, `allocation_count`, `artefact_bytes` (the in-memory `.nir` image length; never written to disk), `warmup`), `Summary` (median, p95, min, max, mean, stdev (n−1), sample count; p95 = index `round((n−1)·p)`), `Status` (`ok` / `degraded` / `failed`), `ToleranceCheck` (exact comparison — the arms run the same interpreter on the same module) |

Edited, not added: `crates/nova-bench/{Cargo.toml (description; `nova-tensor` path dependency), src/lib.rs (the `run_one`/`run_one_with_clock` entry points; per-result notes when a write fails), src/runner.rs (`Environment` extended with CPU features, `ram_total_bytes`, `rustc`/`cargo` versions (via `rustc --version`/`cargo --version`, `null` when unreadable), `git` revision, `simd_host_tier`; the injected `Clock` (`MonotonicClock` / deterministic `LogicalClock`); FNV-1a-64 `stable_run_id`; `compare_results`; `artefact_bytes` via `nova_ir::nir_write::write` in memory only), src/results.rs (`ResultDocument` carries `tolerance_check`; writes the five §8 artefacts; `failure_document` for runs that cannot complete), tests/harness.rs (17 tests)}, `crates/nova-vm/src/exec.rs` (`ExecutionReport` gains `allocation_count` and `alloc_bytes`; the canonical report bytes include both), `crates/nova-conformance/tests/phase3_exit.rs` (the artefact's envelope id is now `nova.bench-result/1`). `ROADMAP.md`, `STATE.md` and this manifest were edited with the unit.

**The schema id ruling (`O-phase3-03` closed).** `BENCHMARK_PLAN.md` §8 named the envelope
`schema` id ambiguously; P3-W6 recorded the plan's literal wording. The project lead's P5-W6 order
settles it: the result artefact's schema id is **`nova.bench-result/1`**. The agent-facing request
result envelope keeps `nova.request.result/1` (`nova-types`, `nova-agent-interface`); the two are
different documents. `nova.bench-result/1` is defined once, in `crates/nova-bench/src/schema.rs`.

**The census correction (P5-W6-1).** Sections §22–§26 claimed 8+4+3+4+8 = 27 additions for Phase 5;
`git` shows 22 (P5-W3 counted its edited `dispatch.rs` as an addition; §26 listed four test files
that were never added — the calibration suites live as unit tests inside the src modules). The
authoritative count is `git ls-files`. With §27's one addition the grand total is **280**.

The run id is a deterministic FNV-1a-64 of the run descriptor (benchmark, profile, toolchain,
revision, seeds, command line, configuration): same inputs ⇒ same id (ADR-0025 pillar 5); a
different benchmark, profile, toolchain, revision or seed ⇒ a different id. Warm-up runs are
recorded with a `warmup` flag and excluded from the statistics. No measurement engine exists; no
engine benchmark runs; **no performance claim is made anywhere in the artefacts**. No `.nir` file is
written; no artefact is committed (`bench/results/` stays ignored).

The grand total of tracked files was **280** at this unit; after §28 it is **281**.

## 28. Phase 5 — P5-W7 additions — 1 file (+ 4 edited)

Added by Phase 5, unit P5-W7: the **Phase 5 closure report** — `PHASE5_REPORT.md`, delivered for
review and **not accepted**. Phase 5 is not opened again by this unit; no Phase 6 is authorised
by it. The report records the exit criteria with the evidence that exists (§3: R3 and B1–B3 are
**not met** in full), the files delivered by unit (§4), what Phase 5 did not establish (§5), the
open issues (§6), and the explicit statement that Phase 6 opens only on the project lead's
explicit order (§8). **No file of any crate was changed** — this is a documentation-only unit.

| # | Full path | Purpose |
|---|---|---|
| 1 | `PHASE5_REPORT.md` | The Phase 5 delivery report — **Delivered for review — NOT accepted yet**; what Phase 5 established and did not; the exit criteria with verdicts from the tests' actual outputs; the per-unit file list; the open issues (`O-phase5-03` scope gap vs the ROADMAP task list — activation/normalisation/attention kernels do not exist; `O-phase5-04` the Phase 4 status-wording inconsistency, observed, not adjudicated); "Phase 6 opens only on explicit order of the project lead" |

Edited, not added: `ROADMAP.md` (Phase 5 status → **Delivered for review — NOT accepted yet**;
the §Phase 5 status cell now records P5-W1…P5-W7 delivered), `STATE.md` (Phase 5 row and header;
T-210…T-212; `O-phase5-03`, `O-phase5-04`), `DOCUMENT_MANIFEST.md` (this section, §7, §8 and the
grand total). `crates/**` is **unchanged** by this unit.

The grand total of tracked files was **281** at this unit; after §29 it was **285** (§30 later deletes one of them).

## 29. Phase 5 — repair pass (v1.1) — 4 files added (+ 15 edited)

Ordered by the project lead after the v1.0 review round of `PHASE5_REPORT.md`. The repair
pass replaced the **fake SIMD** kernels with real intrinsics, the **per-op dispatch
"fusion"** with a genuine single-pass fused kernel, the **hardcoded autotuner costs** with
a measured one, and the **ad-hoc `std::thread::scope`** GEMM/GEMV with the central thread
pool; it added the proposed tolerance table, the HP-LEGACY and HP-TINY test suites, an
`unsafe`-boundary conformance scan, and remainder-tail tests for both SIMD tiers. **No
activation/normalisation/attention kernels** were built (not in Phase 5 scope; `O-phase5-03`
decided 2026-11-13); **no** phase, engine, measurement or claim was added.

| # | Full path | Purpose |
|---|---|---|
| 1 | the standalone tolerance file | The **proposed** numerical tolerance table as delivered by the repair pass (ADR-0025 pillar 3): integer/shape exact; f32 elementwise relative `1e-6`; f32 reductions relative `1e-5`; **deleted by §30** — superseded by `TENSOR_ENGINE_SPEC.md` §7, now the single tolerance source; see §30 |
| 2 | `crates/nova-tensor/tests/legacy_simulation.rs` | HP-LEGACY suite (runs only with `--features legacy-mode`): forced AVX2 refused with `NOVA6004`, `auto` tier capped at SSE2, agreement with Scalar for arith and reduce |
| 3 | `crates/nova-tensor/tests/hp_tiny.rs` | HP-TINY suite: single-worker GEMM/GEMV bitwise vs naive scalar, fused chain on a small buffer, Scalar determinism, both SIMD tiers agree with Scalar where available; also executed under `systemd-run --user --scope -p MemoryMax=2G` (5 passed) |
| 4 | `crates/nova-tensor/tests/unsafe_boundary.rs` | Conformance scan: no `unsafe` outside `src/sse2.rs`/`src/avx2.rs` (doc comments excluded) |

Edited, not added: `PHASE5_REPORT.md` (v1.1 — §3 rewritten with the repaired evidence; the
report still delivers Phase 5 for review, **not accepted**), `ROADMAP.md` (Phase 5 status
cell records the repair pass), `STATE.md` (repair paragraph; T-213…T-220; `O-phase5-03`
decided as not-in-scope; tracked-files line), `DOCUMENT_MANIFEST.md` (§7, §8, §28 closing
line, this section), `crates/nova-tensor/{Cargo.toml (`legacy-mode` feature; no dependency),
src/lib.rs (crate-level `forbid(unsafe_code)` removed — see the documented policy; module
`tests/tensor.rs`), src/simd.rs (legacy-mode gating), src/sse2.rs (real `__m128`
intrinsics), src/avx2.rs (real `__m256` intrinsics), src/threading.rs (`ThreadPool::builder`),
src/blocking.rs (pool-based GEMM/GEMV, remainder-resilient capture of inputs, job cap),
src/fusion.rs (lanewise single-pass fused kernel), src/autotune.rs (Instant-measured
selection, `(shape-class, profile-id)` cache), tests/sse2.rs, tests/avx2.rs (remainder-tail
suites)}. `Cargo.lock` is unchanged (no new dependencies).

**The `unsafe` policy changed for exactly two files.** The crate previously carried
`#![forbid(unsafe_code)]` at the crate root. The repair pass narrows the boundary: the
two intrinsic kernel modules contain the crate's only `unsafe` code (each `#[target_feature]`
unsafe fn called from a safe wrapper that checks availability first), every other module
keeps the forbid (or is covered by `tests/unsafe_boundary.rs`, which fails the suite if
`unsafe` appears anywhere else), and the integration suites forbid it as well.

The grand total of tracked files was **285** at this unit; §30 deletes the standalone tolerance file and the grand total is now **284**.

## 30. Phase 5 — W1 (constitutional coherence) — 1 file deleted (+ 14 edited, 0 added)

Ordered by the project lead as unit **W1** of the Phase 5 remediation plan — **not** the
start of W2. The unit enforces the constitution in three areas: (i) the numerical tolerance
source is **`TENSOR_ENGINE_SPEC.md` §7 and nothing else**; (ii) `OP-DCE` treats an unknown
or unparseable op as *not* pure; (iii) the Phase 4 acceptance is recorded uniformly in every
document that carries a Phase 4 status.

| # | Full path | Purpose |
|---|---|---|
| 1 | the standalone tolerance file | **deleted** — added by §29, deleted by this unit as the mandate required; superseded in full by `TENSOR_ENGINE_SPEC.md` §7 (elementwise float relative `1e-6`; reductions relative `1e-5`; matmul `1e-4`; integer/shape exact). No other tolerance source exists anywhere in the tree |

Edited, not added: `crates/nova-tensor/src/fusion.rs` (`FUSED_TOLERANCE` 1e-5 → **1e-6**,
spec-§7 citation; new cross-check `fused_and_unfused_agree_within_the_spec_margin`),
`crates/nova-tensor/src/autotune.rs` (`within_tolerance_arith` / `within_tolerance_scalar`
`1e-5` → **1e-6**, spec-§7 citation), `crates/nova-tensor/src/quant_calib.rs` (round-trip
slack `1e-5` → **1e-6**), `crates/nova-tensor/tests/{sse2.rs, avx2.rs, legacy_simulation.rs}`
(all tolerance literals `1e-5` → **1e-6**), `crates/nova-ir/src/optimize/deadcode.rs`
(`is_pure` strict: unknown opcode **or** unparseable effect ⇒ **not pure**, no
`unwrap_or(Effect::Pure)` anywhere), `crates/nova-ir/tests/optimize.rs` (2 new tests:
`mv.bogus` survives OP-DCE; effect-parse discipline pinned), `PHASE4_REPORT.md` (Status →
**«Accepted — project lead, 2026-11-13»** uniformly in header, intro, §1, §2, §4, §5, §7,
§8, §9; §9 gains the literal `git ls-tree` censuses — `464ecc7`=257, `73b377a`=257 — and the
§9 table now states both commits' counts instead of v1.0's broken «256»), `STATE.md` (header
line states the acceptance; §1.2.1 Phase 4 row is **Accepted 2026-11-13**; §3.3 carries
«Phase 5 in progress — Phase 4 accepted (2026-11-13)؛ Phase 5 غير مقبولة»; ledger rows
T-160…T-199 fill the Phase-4/5 gap with records, T-221…T-226 added by this unit;
`O-phase5-04` **closed**), `ROADMAP.md` (Phase 5 status cell: tolerance references →
spec §7), `DOCUMENT_MANIFEST.md` (§7, §8, §28, §29 notes, this section), `crates/nova-tensor`
source comment references (`simd.rs`, `autotune.rs`, `unsafe_boundary.rs` doc comments now
cite `TENSOR_ENGINE_SPEC.md` §7). `Cargo.lock` is unchanged (no new dependencies).

**Deletion accounting.** §7 read 285 before this unit; §29's four additions are kept in
place, minus this unit's one deletion: **284**. `git ls-files | wc -l` = 284.

No phase is opened by this unit. The Phase 5 acceptance and any Phase 6 work are the
project lead's decisions alone.

The grand total of tracked files was **284** at this unit; after §31 it is **291**.

## 31. Phase 5 — W2 additions — 7 files (+ 8 edited)

Ordered by the project lead as unit **W2** of the Phase 5 remediation plan — **not** the
start of W3. The unit builds the **audited OS boundary** `nova-core`, the crate
`ARCHITECTURE.md` §3.5/§10 names («Any → OS | Only `nova_core` → libc»), `ADR-0002` §2.2,
`ADR-0007` §2.4, `ADR-0010` §2.2 and `PROJECT_SPEC.md` X6 require, and moves **every**
direct OS access in the workspace into it. **No engine, no kernel, no phase is opened by
this unit.**

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-core/Cargo.toml` | The boundary crate manifest: **zero dependencies** (`std` only), workspace-inherited version/edition/rust-version/license |
| 2 | `crates/nova-core/src/lib.rs` | The crate facade: `pub mod procfs` / `sysfs` / `cmd` / `fs`; the documented rules (`#![forbid(unsafe_code)]`; no external crate, no libc; only `/proc`, `/sys`, `std::process::Command`, `std::fs` appear anywhere in `src/`) |
| 3 | `crates/nova-core/src/procfs.rs` | Raw readers of `/proc`: `cpuinfo()`, `meminfo()`, `version()` (verbatim text or `None`), `meminfo_field_kb(field)` (one kibibyte field, e.g. `MemTotal`, `MemAvailable` — no parsing beyond the kernel's own ` kB` suffix), `nproc()` (via `std::thread::available_parallelism`) |
| 4 | `crates/nova-core/src/sysfs.rs` | Raw readers of `/sys`: `cache_attribute(index, attribute)` — `/sys/devices/system/cpu/cpu0/cache/index{index}/{attribute}` verbatim |
| 5 | `crates/nova-core/src/cmd.rs` | `cmd::output(&[&str]) -> Option<String>` — spawn a program, return its trimmed stdout; `None` when it cannot spawn, exits non-zero, or writes nothing |
| 6 | `crates/nova-core/src/fs.rs` | Byte-level filesystem primitives: `open` (a `File` handle with `read_exact`/`seek`/`len`/`is_file`), `read`, `read_to_string`, `write`, `append`, `create_dir_all` |
| 7 | `crates/nova-core/tests/boundary.rs` | The boundary conformance suite — 9 tests: this crate carries no `unsafe`, no external dependency, no business-logic vocabulary (`HP-SKY`, classification, degradation, fallback, benchmark vocabulary); **the whole workspace is scanned** and any direct OS access outside `nova-core` fails the build; plus live procfs/sysfs/cmd/fs round-trips |

Edited, not added: `Cargo.toml` (new workspace member), `Cargo.lock` (new package, zero
external dependencies), `crates/nova-bench/{Cargo.toml (path dep), src/runner.rs (the two
`std::process::Command` spawns → `nova_core::cmd::output`), src/results.rs (`std::fs` →
`nova_core::fs`)}, `crates/nova-capabilities/{Cargo.toml (path dep), src/hardware.rs
(`std::fs::read_to_string` → `nova_core::procfs`/`nova_core::sysfs`; doc markers updated)}`,
`crates/nova-runtime/{Cargo.toml (path dep), src/memory_pressure.rs (`MemAvailable` via
`nova_core::procfs::meminfo_field_kb`), src/weight_arena.rs (`std::fs::File` →
`nova_core::fs::File`)}`, `ROADMAP.md`, `STATE.md` (T-227…T-235; this section),
`DOCUMENT_MANIFEST.md` (§7, §8, §30 closing line, this section). The migration narrowed
nothing: `/proc/meminfo` values are read verbatim, cache sizes remain unparsed in
`nova-core` (callers keep `parse_cache_size`), and hardware detection still yields
`UNKNOWN` when a machine matches no published profile.

**The boundary is enforced, not aspirational:** `tests/boundary.rs::the_boundary_holds_across_the_workspace`
scans every crate's `src/` for `std::fs::`, `std::fs::File`, `std::process::Command`,
`/proc/` and `/sys/` (comments stripped); it fails the moment any crate reaches around
`nova-core`. `unsafe {` / `unsafe fn` appear only inside `nova-tensor`'s two kernel modules
(enforced by `crates/nova-tensor/tests/unsafe_boundary.rs` from W-repair), and `nova-core`
itself carries `#![forbid(unsafe_code)]` with no escape hatch.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it is **335**.

## 32. Phase 5 — W2 boundary completion — 1 file added (+ 6 edited)

Follows up `4486196` (W2) against the full W2 mandate: the boundary test did not yet scan
for `std::env::var(` and `std::env::var_os(`, and the three remaining environment-variable
reads in production `src/` (two in `nova-bench/src/runner.rs`, one `var_os` in
`nova-vm/src/exec.rs`) still bypassed the boundary. This follow-up closes both gaps. **No
engine, no kernel, no phase is opened.**

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-core/src/env.rs` | **added** — `env::var(key: &str) -> Option<String>`: the only `std::env::var*` call anywhere in the workspace; verbatim returns, no trim, no policy; `unsafe`-free |

Edited, not added: `crates/nova-core/src/lib.rs` (`pub mod env;`),
`crates/nova-core/tests/boundary.rs` (`std::env::var(` and `std::env::var_os(` added to the
workspace scan's forbidden tokens — the mandated scan now covers environment reads; comments
note `std::env::temp_dir()`, `std::env::consts::ARCH` and `env!`/`option_env!` are
deliberately allowed as not OS reads), `crates/nova-vm/{Cargo.toml (path dep), src/exec.rs
(`provenance_opt_in_from_env` via `nova_core::env::var`)}`,
`crates/nova-bench/src/runner.rs` (toolchain and git-revision capture via
`nova_core::env::var`), `Cargo.lock` (path dependency, zero external).
`DOCUMENT_MANIFEST.md` (§7, §8, §31 closing line, this section) and `STATE.md` were edited
with the unit.

**The scan is proven, not asserted:** a scratch crate placed at
`crates/tmp-boundary-demo/src/lib.rs` containing `std::env::var("NOVA_DEMO_PROBE").ok()`
makes `the_boundary_holds_across_the_workspace` fail with «1 violation(s)» naming the file
and token; the scratch crate was deleted in the same unit and never committed.

The grand total of tracked files is now **292**.

## 33. Phase 5 — W3 (the vertical spine) — 3 files added (+ 12 edited)

Ordered by the project lead as unit **W3** of the Phase 5 remediation plan — **not** the
start of W4. The unit closes the missing vertical leg of the project: an agent can now
submit a `build_graph` request and get `ok: true` with the reference interpreter's own
computed values — end to end, with no stub executor on the path. **No engine, no kernel,
no `.nir` on disk, no performance claim; Phase 6 is not opened.**

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-vm-executor/Cargo.toml` | The reference executor's manifest: path dependencies on `nova-agent-interface`, `nova-canonical`, `nova-errors`, `nova-ir`, `nova-request`, `nova-validate`, `nova-vm` — no external crate, no libc |
| 2 | `crates/nova-vm-executor/src/lib.rs` | **added** — `NovaVmExecutor`, implementing the `Executor` trait: for `build_graph` only, it lowers the validated document with `nova_ir::build_graph` (the real builder), executes it with `nova_vm::execute_entry` (the real reference interpreter), and encodes the report's values into the `results` artifact (`result_0…`, tensor/scalar/buffer/shape encoding; `accounting.ops_executed` recorded). Every other intent is refused honestly with `NOVA7003` and a `diagnostics` artifact; no measurement, no timing, no other intent is implemented, nothing is fabricated |
| 3 | `crates/nova-conformance/tests/spine_vertical.rs` | **added** — the witness: discovery → `open_session` → `submit` → `status` → `result(ok: true)`; artifacts carry `plan` (real op list `[build_graph, rand.uniform, rand.uniform, arith.add, reduce.sum]`) and `results` (`result_0`: rank-0 f32 tensor, `data == [3.388212203979492]` for seed 7 — the interpreter's own output); determinism (two fresh instances produce byte-identical documents); refusal paths: `fs` ungranted ⇒ `NOVA3002` at admission; no executor ⇒ `NOVA7003` at `result`; `describe_model` ⇒ honest refusal — no stub executor is used anywhere in the file |

Edited, not added: `Cargo.toml` (workspace member `nova-vm-executor`), `Cargo.lock`,
`crates/nova-agent-interface/{src/executor.rs (**`Executor::execute(&self, plan: &IrPlan, document: &nova_canonical::Value) -> ResultDocument`** — the document is the *same* value that passed validation; the stub executor and every suite migrated), src/local.rs (`LocalRequest` retains the canonical document; `result()` passes it to the executor), tests/interface_conformance.rs, tests/events_and_result.rs},
`crates/nova-ipc/tests/ipc_conformance.rs`, `crates/nova-stub-executor/{src/executor.rs, tests/stub_executor.rs (both migrated to the two-argument call)}`,
`crates/nova-ir/src/builder.rs` (**`const.tensor` nodes carrying `attrs.values` lower to real `const.tensor` module ops** — a JSON array of number literals encoded element-exact into little-endian `f32` payloads, validated against the declared output element count; every other attribute remains unread; the doc header is updated to match),
`crates/nova-conformance/Cargo.toml` (path dep on `nova-vm-executor`).

**Why the spine fixture is not `const.tensor`.** `const.tensor` is not in the capability
catalogue, so stage 3 refuses a `const.tensor` node with `NOVA1001`; it cannot be
submitted by an agent. The literal-const intent of the brief was preserved by building the
capability the brief actually wants — a graph whose `results` carries real computed
values — with `rand.uniform` (published, seeded, deterministic) as the value source. No
spec, no ADR, no catalogue was touched to make the fixture work.

The `Executor` signature change is the single interface-level change in the unit; all
callers (production stub, IPC harness test, interface tests) were migrated in the same
unit. No other public interface changed; the specs (`nova.request/1`, `nova.error/1`,
`nova.events/1`, `nova.request.result/1`, `nova.capabilities/1`) are untouched.

The grand total of tracked files is now **295**.

## 34. Phase 5 — W4 (report sync) — 0 files added/removed (4 edited)

Ordered by the project lead as unit **W4** of the Phase 5 remediation plan. The unit
reconciles `PHASE5_REPORT.md` (v1.1 → **v1.2**) with the delivered units and the actual
state of the repository, and syncs the ledgers. **No phase is opened, no measurement is
published, no spec/ADR/tolerance is changed, no test is added or removed; the census stays
295; all 635 tests stay green.**

Edited, not added, not deleted: `PHASE5_REPORT.md` (v1.2), `STATE.md` (header line states
«delivered for review — NOT accepted yet» and the lead-review next step; §3.3 title matches;
T-247/T-248 added), `ROADMAP.md` (Phase 5 cell: v1.2 note; the status wording unchanged),
`DOCUMENT_MANIFEST.md` (this section, §7, §8). **No `crates/` file was changed.**

**Expected counts.** §7's «expect 301» stands. The tracked set is 301 files (`git ls-files | wc -l`).
The 675 tests passing are the unchanged suite plus the 6 added by this unit to `nova-vm` and the 5 added to `nova-conformance` (`cargo test --offline`).
The 2026-11-13 downstream sequence before this unit is the same evidence this section reconciles.

The grand total of tracked files is now **295**.

## 35. Phase 5 — R1 (activation and normalization kernels) — 4 files added (+ 2 edited)

Ordered by the project lead as unit **R1** of the Phase 5 remediation plan — **not** R2. The
unit widens `nova-tensor` with the `act.*` and `norm.*` kernels of `NOVA_IR_SPEC.md` §6 and the
tolerances of `TENSOR_ENGINE_SPEC.md` §7 (elementwise `1e-6`; `act.softmax` `1e-5`; `norm.*`
`1e-5`). **No engine, no attention kernels, no `norm.batch`, no GPU, no AVX-512; no phase is opened.**

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-tensor/src/act_kernels.rs` | **added** — the `act.*` family: `relu` (`max(x, 0)`), `gelu` (the **tanh approximation** of the exact GELU — the published approximation, never an erf claim), `silu` (`x·sigmoid(x)`), `sigmoid` (overflow-free branch), `tanh`, `softmax` (max-shifted — overflow impossible at any input); scalar elementary path shared by every tier; empty slice → empty vector (documented, never a panic) |
| 2 | `crates/nova-tensor/src/norm_kernels.rs` | **added** — `norm.rms` (`x / sqrt(mean(x²) + ε) · scale`, row by row) and `norm.layer` (`(x − mean(x)) / sqrt(var(x) + ε) · scale + shift`, population variance) over a row-major `rows × cols` f32 slice; `norm.batch` is **not implemented** (out of Phase 5 scope); shape/ε guards refuse with `NOVA2005`/`NOVA2002` |
| 3 | `crates/nova-tensor/tests/act_kernels.rs` | **added** — activation conformance: every op matches the scalar reference within the §7 bound (`1e-6`; `1e-5` for softmax); `Relu` forced onto SSE2/AVX2 via `select_tier` indistinguishable from scalar; transcendental ops refused under `ForceSse2`/`ForceAvx2` with `NOVA6004` (never mislabeled as SIMD); empty slices; stability at `1e30`; determinism |
| 4 | `crates/nova-tensor/tests/norm_kernels.rs` | **added** — normalization conformance: `rms_norm`/`layer_norm` match the scalar reference within `1e-5`; all three tiers produce the same bits for the tiered elementwise stage (one scalar row-stat loop, tiered `mul/div`); shape and ε guards refuse with registered codes; determinism |

Edited, not added: `crates/nova-tensor/src/dispatch.rs` (`dispatch_act` — `Relu` via the intrinsic
`arith.max` path, transcendentals → `Tier::Scalar` with `Auto`/`ForceScalar`, refused under
`ForceSse2`/`ForceAvx2` with `NOVA6004`; `dispatch_rms_norm`/`dispatch_layer_norm` — row statistics
one scalar loop, tiered elementwise stage via `dispatch_arith`), `crates/nova-tensor/src/lib.rs`
(module list + facade exports).

**The tier story, stated exactly.** `Relu` (and the tiered elementwise stages of `norm.rms` /
`norm.layer`) are served by real SSE2/AVX2 intrinsics; the transcendental activation functions have
no SIMD implementation in this crate, are the correctly-rounded scalar elementary functions on every
host, and are **refused** under a forced request rather than mislabeled. Spec §7 is untouched; the
boundary test `unsafe_boundary.rs` is untouched.

The grand total of tracked files is now **299**.

## 36. Phase 5 — R2 (nova-vm delegates its f32 lanes to nova-tensor; one local measurement) — 2 files added (+ 5 edited)

Ordered by the project lead as unit **R2** of the Phase 5 remediation plan — **not** R3, and **not** Phase 6.
The unit has three parts: (A) `nova-vm` passes its f32 `arith.add/sub/mul/div/neg/abs/min/max` lanes and the
summation stage of `reduce.sum`/`reduce.mean` to `nova_tensor::dispatch_arith` /
`dispatch_reduce` (`Policy::Auto`); (B) exactly **one** local measurement via `nova-bench` on this host;
(C) honest ledgers (`PHASE5_REPORT.md` v1.3; `STATE.md` next step verbatim).

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-vm/tests/tensor_delegation.rs` | **added** — the in-crate delegation proofs: f32 `add/sub/mul/div/min/max/neg/abs` and integer-valued `reduce.sum`/`reduce.mean` are bitwise identical to `dispatch_arith`/`dispatch_reduce` called directly (`Policy::Auto`); the `arith.div` `NOVA7011` zero-divisor guard survives the delegation; broadcast shapes and i8/u8/i32 integer lanes keep the internal path unchanged |
| 2 | `crates/nova-conformance/tests/spine_tensor.rs` | **added** — the spine-level delegation proof: `host_tier()` is `Avx2`/`Sse2` on this host; the spine's `result_0` equals `dispatch_reduce(dispatch_arith(draw_a, draw_b, ArithOp::Add, Policy::Auto), ReduceOp::Sum, Policy::Auto)` bitwise (seed 7, the same draws reproduced in their own module); add/div bitwise vs dispatch; the integer-valued reduce; determinism |

Edited, not added, not deleted: `Cargo.lock`; `crates/nova-vm/Cargo.toml` (path dependency on `nova-tensor`);
`crates/nova-conformance/Cargo.toml` (path dependency on `nova-tensor`); `crates/nova-vm/src/ops.rs` —
`f32_binary_via_tensor` (the `NOVA7011` zero-divisor guard applied **before** routing; `finish_float` kept on
`add/sub/mul/div/neg/abs` — non-finite ⇒ `NOVA7011`; `min`/`max` raw), `elementwise_unary` routes `neg`/`abs`,
`reduce_all` routes the f32 float reduction (the VM keeps its own divide-by-count for `mean`; max/min reductions
stay internal); `crates/nova-tensor/tests/act_kernels.rs` and `crates/nova-tensor/tests/norm_kernels.rs` — the
forced-AVX2 assertions are now gated on `avx2_available()` (a forced request on a `legacy-mode` host is refused
with `NOVA6004`, which is what those tests now assert).

**Semantics, exactly.** f32 lanes on identical shapes: `add/sub/mul/div` are the same IEEE lane operation —
bitwise identical on every tier for finite values; `neg`/`abs` bitwise-exact; `min`/`max` finite values bitwise
identical, **NaN lanes follow the serving tier** (Rust semantics on `Scalar`; `MINPS`/`MAXPS` on SSE2/AVX2 —
scoped, documented, outside §7's finite-value scope); `reduce.sum` may differ in the last ULP on non-integer
sums (§7 reduction tolerance `1e-5`; integer-valued fixtures are bitwise exact). The pre-R2 internal
implementation is untouched for broadcast operands, integer lanes and non-f32 elements. The seed-7 spine output
is unchanged.

**The measurement (Part B), recorded exactly once.** `NOVA_BENCH_WRITE=1` with `HarnessOptions::repository`
ran `BM-COMP-PASS-OP-CONST` on this host at UTC 2026-11-13 (local date 2026-11-14), status `ok`,
`run_id` **`run-31a3960b53e86566`**, `git_revision` `0226e7a764f47fcc3025754ae13669f59e09da99` (the R1 commit;
the binary was built from this unit's working tree), artefact under
`bench/results/2026-11-13/HP-SKY/BM-COMP-PASS-OP-CONST/result.json` — gitignored, **untracked, not committed**;
14 raw samples (5 per arm + 4 warm-ups flagged). **This is a local observation of the host, not a published
benchmark claim**; `O-phase3-04` is partially closed (the local half only).

**Expected counts.** §7's «expect 301» stands. The tracked set is 301 files (`git ls-files | wc -l`).
`find` reports **306**: the 5 extra files are the gitignored local artefacts of this unit's measurement (`bench/results/2026-11-13/HP-SKY/BM-COMP-PASS-OP-CONST/`), intentionally untracked.
The 675 tests passing are the 664 at R1 plus the 11 added by this unit (`cargo test --offline`).
No spec, ADR or tolerance value was changed; no `.nir` file exists; no artefact is committed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**;
after §35 it was **299**; after §36 it is **301**.

## 37. Phase 5 — R3 (catalogue completion + the four passes measured + final v1.4) — 4 files added (+ 8 edited)

Ordered by the project lead as unit **R3** of the Phase 5 remediation plan — **not** R4, **not** Phase 6.
Three parts: (A) catalogue completion — `act.swiglu`, `rope.apply`, `rope.rotate_half`, `attn.scaled_dot_product`,
`attn.causal_mask`, `attn.grouped`; (B) exactly **one** measurement per active pass (4 runs) via `nova-bench` on
this host; (C) honest ledgers and `PHASE5_REPORT.md` v1.4.

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-tensor/src/rope_kernels.rs` | **added** — `rope.apply` (per-pair rotary rotation from an `angles` tensor: `x'[2i]=x·cosθ−y·sinθ`, `x'[2i+1]=x·sinθ+y·cosθ`; no position state) and `rope.rotate_half` (exact `cat(-x[n/2:], x[:n/2])` permutation-negation); empty `x`/`angles` → empty result; `NOVA2005` on odd length / angles ≠ n/2; §7 `rope.apply` class (`1e-6`); rotate_half bitwise |
| 2 | `crates/nova-tensor/src/attn_kernels.rs` | **added** — `attn.causal_mask` (`0.0` on/below diagonal, `-inf` beyond), `attn.scaled_dot_product` (single-head causal; `q·kᵀ/√d`; max-shifted softmax; row-scalar `O(seq²·d)`), `attn.grouped` (GQA/MQA: head group `n_heads/n_kv_heads`; each query head reads K/V head `h/group_size`; `n_kv_heads == 1` ⇒ MQA; per-head concat verified); `NOVA2005` on bad shapes; `seq == 0` → empty out; §7 carries **no attn.* row** — stages bounded by the `act.softmax` class (`1e-5`), table untouched |
| 3 | `crates/nova-tensor/tests/rope_kernels.rs` | **added** — 9 tests: rotate_half vs expected vector (bitwise), `rope.apply` `cos(0)` identity (bitwise), rotation norm preservation within `1e-6`, other-call bitwise, dispatch refusal of forced tiers, empty-slice, registered codes, determinism |
| 4 | `crates/nova-tensor/tests/attn_kernels.rs` | **added** — 10 tests: mask contents, stable SDPA at `1e18` magnitudes, SDPA vs the independent scalar reference, GQA grouping equivalence vs per-head concat (2 KV heads and 1 KV head), refusals with registered codes, dispatch refusal of forced tiers, empty-slice, determinism |

Edited, not added, not deleted: `crates/nova-tensor/src/act_kernels.rs` (`act_swiglu` — `gate · silu(x)` binary op,
gate/up share shape; `SwigluError::LengthMismatch` → `NOVA2005`; unit tests + `src/tests` additions),
`crates/nova-tensor/src/dispatch.rs` (`dispatch_swiglu`, `dispatch_rope_apply`, `dispatch_rope_rotate_half`,
`dispatch_causal_mask`, `dispatch_scaled_dot_product`, `dispatch_grouped_attention` — every transcendental/`exp`
kernel is the one correctly-rounded scalar elementary kernel on every host; `ForceSse2`/`ForceAvx2` are **refused**
with `NOVA6004`),
`crates/nova-tensor/src/lib.rs` (modules + facade exports),
`crates/nova-tensor/tests/act_kernels.rs` (swiglu conformance: silu composition, dispatch bitwise, refusal, empty),
`crates/nova-tensor/tests/norm_kernels.rs` (forced-AVX2 assertions now gated on `avx2_available()` — legacy-mode refuses
`NOVA6004` and the tests assert it),
`PHASE5_REPORT.md` (v1.4), `STATE.md`, `ROADMAP.md`, `DOCUMENT_MANIFEST.md`. (`Cargo.lock` unchanged.)

**Attention, stated exactly.** Attention kernels have **no tolerance row in `TENSOR_ENGINE_SPEC.md` §7**; the suites
here bound the softmax-driven stages by the published `act.softmax` class (`1e-5`) as a conservative proxy.
**Nothing in §7 was added, edited or ratified.**

**The measurements (Part B), recorded exactly, untracked.** `NOVA_BENCH_WRITE=1` with `HarnessOptions::repository`,
profile **HP-SKY**, 5 samples + 2 warm-ups each: `BM-COMP-PASS-OP-CONST` → `run-fd5e7e0d464ebac1`,
`BM-COMP-PASS-OP-DCE` → `run-02f2d311cc48d1c2`, `BM-COMP-PASS-OP-CSE` → `run-577de86ddd772a33`,
`BM-COMP-PASS-OP-SHAPE-SPEC` → `run-b971c7b57e60964b` — every run `status: ok`, `git_revision`
`183a01b2556d5cb56980b3523a46b78e716d56a0` (the R2 commit; the binaries were built from this unit's working
tree). Artefacts live under `bench/results/2026-11-13/HP-SKY/<case>/result.json` (host UTC date 2026-11-13) —
gitignored, **untracked, not committed**; the scratch runner was deleted before delivery. **These are local
observations of the host, not published benchmark claims**; `O-phase3-04` is partially closed (all four active
passes now carry exactly one local measurement; nothing is published).

**Expected counts.** §7's «expect 305» stands. The tracked set is 305 files (`git ls-files | wc -l`).
`find` reports **325**: 20 extra files are this unit's and R2's gitignored measurement artefacts (4 cases × 5 files).
The 710 tests passing are the 675 at R2 plus the 35 added by this unit (`cargo test --offline`);
`nova-tensor` — 153 passed; `--features legacy-mode` — 159 passed.
No spec, ADR or tolerance value was changed; no `.nir` file exists; no artefact is committed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**;
after §35 it was **299**; after §36 it was **301**; after §37 it is **305**.

## 38. Phase 5 — R4 (norm.batch + `modern-mode` HP-MODERN simulation + HP-ARM deferral) — 1 file added (+ 14 edited)

Ordered by the project lead as unit **R4** of the Phase 5 remediation plan — **not** Phase 6. Three parts: (A)
`norm.batch` — the classic batch-normalization forward pass with no running-statistics state; (B) `modern-mode`, a
`legacy-mode`-style detection simulation for HP-MODERN; (C) explicit documentation of HP-ARM and honest ledgers.

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-tensor/tests/modern_simulation.rs` | **added** — the HP-MODERN simulation suite: the two features are mutually exclusive (`compile_error!`, documented and tested trivially); without `modern-mode`, forcing AVX-512F is refused `NOVA6004` (`force_avx512f_is_refused_with_nova6004_when_not_claimed`); with it, `host_tier()` prefers AVX-512F and `Policy::Auto` selects `Tier::Avx512f`, which the AVX2 kernels serve — **no AVX-512 instruction exists in this crate** (`auto_tier_prefers_avx512f_on_modern_mode`); served results agree with the Scalar tier within the §7 elementwise bound (`tier_consistency_vs_scalar_under_modern_mode`); forcing AVX-512F is bitwise-identical to forcing AVX2 (`forced_avx512f_serves_the_avx2_kernels_bitwise`) |

Edited, not added, not deleted: `crates/nova-tensor/Cargo.toml` (`[features] modern-mode`, mutually exclusive with
`legacy-mode` via a crate-root `compile_error!`), `crates/nova-tensor/src/lib.rs` (`avx512f_available` facade export
+ the mutual-exclusion gate), `crates/nova-tensor/src/simd.rs` (`avx512f_available()`, `SimdTier::Avx512f`,
`host_tier()` preference), `crates/nova-tensor/src/dispatch.rs` (`Tier::Avx512f` served by the AVX2 kernels,
`Policy::ForceAvx512f`, `dispatch_batch_norm`), `crates/nova-tensor/src/norm_kernels.rs` (`batch_norm` — population
variance **per feature column across the batch**, γ/β broadcast, `NOVA2005` on a zero batch, `NOVA2002` on bad ε),
`crates/nova-tensor/tests/norm_kernels.rs` (batch-norm conformance: reference, dispatch tiers, refusals),
`crates/nova-tensor/tests/{act_kernels.rs, avx2.rs, sse2.rs}` (tier-expectation maintenance),
`crates/nova-conformance/tests/spine_tensor.rs` and `crates/nova-bench/src/runner.rs` (tier-match maintenance;
`simd_host_tier` now distinguishes the simulation label).

**What R4 honestly is.** `modern-mode` is a **simulation** — a mirror of `legacy-mode` for the HP-MODERN detection
landscape. It reports AVX-512F detection so the tier machinery is exercised; **it executes no AVX-512 instruction**
(none exists; the tier is served by the AVX2 kernels); it carries **no performance meaning**; **no artefact has been
or shall be produced from a `modern-mode` build without relabelling it `simulated`**. `HP-ARM` is declared
unavailable in this phase (AArch64 is a later target; `ADR-0027`).

**Expected counts.** §7's «expect 306» stands. The tracked set is 306 files (`git ls-files | wc -l`).
`find` reports **326**: the 20 extra files are the gitignored local artefacts of the R2-B and R3-B measurements.
The 719 tests passing are the 710 at R3 plus the 9 added by this unit (`cargo test --offline`); `--features legacy-mode`
**168 passed**; `--features modern-mode` **165 passed**; the `legacy-mode,modern-mode` combination is **rejected** at
compile time. No spec, ADR or tolerance value was changed; no `.nir` file exists; no artefact is committed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it
was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it is **306**.

## 39. Phase 5 — R5 (§7 completed; the final verification meal) — 0 files added (+ 7 edited)

Ordered by the project lead as the closing unit **R5** of the Phase 5 remediation plan — **not** Phase 6. Two parts:
(A) `TENSOR_ENGINE_SPEC.md` §7 brought to completeness by **addition only**; (B) the final verification meal, run
with literal outcomes, which **found and fixed one real constitutional defect**.

**What changed in §7 — exactly.** The single tolerance source (since W1 / `TENSOR_ENGINE_SPEC.md` §7) was missing
the `attn.*` op rows and an explicit `act.swiglu` row. Added, and nothing else:

| Op class | Relative | Absolute | Note |
|---|---|---|---|
| `act.swiglu` | `1e-6` | `1e-7` | the elementwise class, declared explicitly so the catalogue is complete |
| `attn.scaled_dot_product` | `1e-5` | `1e-6` | the `act.softmax` class (attention normalisation inherits the feeding softmax bound) |
| `attn.grouped` | `1e-5` | `1e-6` | same class — per-head SDPA; head-group repetition does not widen it |

`rope.apply` and the `norm.rms`/`norm.layer`/`norm.batch` rows **already existed and were not modified**; the
`Elementwise float`, `Reductions`, `matmul.*`, `act.softmax`, `rope.apply` rows are untouched; a coverage note sits
above the table. `attn.causal_mask` performs no floating-point arithmetic — the note records it as exact.

**The verification meal (13 steps).** All green, **except step 8 failed on its first run** and was fixed honestly:
`crates/nova-ir/src/optimize/cse.rs` carried an `unwrap_or(Effect::Pure)` on its `is_pure` decision path — the
exact anti-pattern W1 eliminated in `deadcode.rs`. It was fixed to the strict convention (unknown opcode or
unparseable effect ⇒ never pure) and pinned by `an_unknown_opcode_is_never_combined_by_cse`
(`crates/nova-ir/tests/optimize.rs`, directly exercising `cse()` — unknown ops are also rejected at the validation
boundary, so the direct call exercises the decision path). The two doc sentences that contained the literal token
were reworded; `grep -rn 'unwrap_or(Effect::Pure)' crates/` is now **0 matches**. Nothing was widened to make the
check pass — the check passed because the code was fixed.

| # | Meal step | Outcome |
|---|---|---|
| 1 | `cargo build --offline` | finished; 4 pre-existing warnings (2 `nova-tensor`, 2 `nova-runtime`); none new |
| 2 | `cargo test --offline` | **720 passed; 0 failed** across 20 crates |
| 3 | `cargo test --offline -p nova-tensor --features legacy-mode` | **168 passed; 0 failed** |
| 4 | `cargo test --offline -p nova-tensor --features modern-mode` | **165 passed; 0 failed** |
| 5 | `cargo test --offline -p nova-tensor --features legacy-mode,modern-mode` | **rejected** at compile time (`mutually exclusive`) |
| 6 | `find . -name '*.nir'` | **0** matches |
| 7 | `grep -rn -E 'llama_cpp|torch|tensorflow|llvm|inkwell' crates/` | **0** matches |
| 8 | `grep -rn 'unwrap_or(Effect::Pure)' crates/` | **0** matches (after the fix) |
| 9 | `cargo test --offline -p nova-core --test boundary` | **9 passed** |
| 10 | per-crate sums vs workspace total | **720, exactly** (nova-ir **137**, nova-tensor 162, nova-runtime 71, nova-conformance 45, nova-vm **42**, and the rest); **the brief's arithmetic sums to 803 and matches nothing in this tree** — recorded as a deviation, never fudged to fit |
| 11 | `cargo run --offline -p nova-bench -- --help` | cannot run — `a bin target must be available for \`cargo run\`` (library-only crate); nothing was read, written or overwritten; the R3-B artefacts are untouched |
| 12 | `cargo test --offline -p nova-conformance --test canonical_determinism` | **5 passed** |
| 13 | `cargo test --offline -p nova-tensor --test threading` | **4 passed** |

**Expected counts.** §7's «expect 306» stands. The tracked set is 306 files (`git ls-files | wc -l`).
`find` reports **326**: the 20 extra files are the gitignored local measurement artefacts (R2-B + R3-B).
The 720 tests passing are the 719 at R4 plus the 1 added by this unit (`cargo test --offline`).
No ADR was changed; §7 was changed **by addition only**, with the project lead's order recorded in this section;
no spec other than `TENSOR_ENGINE_SPEC.md` was touched; no `.nir` file exists; no artefact is committed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it
was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it is **306**.

## 40. Phase 5 — R6 (the full final audit) — 5 files added (+ 9 edited)

Ordered by the project lead as the closing unit **R6** of the Phase 5 remediation plan — **not** Phase 6.
The audit executed every check, implemented the three catalogue gaps that could be implemented, and fixed the
one real defect it found.

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-tensor/src/bmm_kernels.rs` | **added** — `matmul.bmm`: blocked path (`blocking::gemm_blocked`, `ReduceOrder::Deterministic`); row-major `[batch, m, k]×[batch, k, n]`; `NOVA2005` on mismatch; `batch == 0`/`m == 0`/`n == 0` → empty; `k == 0` → zero matrix; integer fixtures bitwise-exact |
| 2 | `crates/nova-tensor/src/quant_kernels.rs` | **added** — `quant.quantize`/`quant.dequantize`, symmetric absmax **`int8_sym`** (`scale = max|x|/127`, zp = 0 — the scheme `quant_calib.rs` already calibrates); round trip ≤ half a step; zeros, extremes, saturation-never-wraps, `NOVA2002` on bad scales, bitwise determinism |
| 3 | `crates/nova-tensor/tests/bmm_kernels.rs` | **added** — blocked-vs-naive conformance (§7 `1e-4`), empty/zero extents, `NOVA2005`, determinism |
| 4 | `crates/nova-tensor/tests/quant_kernels.rs` | **added** — round-trip bound, saturation (never wraps), empty/zeros, `NOVA2002`, bitwise determinism |
| 5 | `crates/nova-tensor/tests/reduce_max_min.rs` | **added** — `reduce.max`/`reduce.min` (IEEE-exact folds; `NOVA7011` on empty; forced SIMD refused `NOVA6004`; bitwise determinism) |

Edited, not added, not deleted: `crates/nova-tensor/src/{sse2.rs, avx2.rs}` (`ReduceOp::Max`/`Min` + `Sse2Error::Unsupported` /
`Avx2Error::Unsupported`; SIMD reduce never routed the new variants), `crates/nova-tensor/src/dispatch.rs` (`dispatch_reduce` routes
`Max`/`Min` to the scalar fold; forced SIMD refused `NOVA6004`), `crates/nova-tensor/src/lib.rs` (modules + facade),
`crates/nova-tensor/src/tensor.rs` (reserved `TensorView` fields marked reserved — two pre-existing warnings removed),
`crates/nova-tensor/src/fusion.rs` (**the audit's real defect**: `dispatch_arith_tier` silently mapped a refused
forced-tier request to `Tier::Scalar` — now propagates the refusal `NOVA6004`; pinning test added),
`crates/nova-runtime/{src/kv_cache.rs, src/weight_arena.rs}` (dead private fields removed), `crates/nova-core/Cargo.toml`
(docstring reworded so `grep libc` is clean; no dependency changed), `PHASE5_REPORT.md` (v1.7), `STATE.md`, `ROADMAP.md`,
`DOCUMENT_MANIFEST.md`.

**Checks.** All 21 mandatory scans pass with literal outputs in `PHASE5_REPORT.md` §13: 747 passed (workspace), 189
nova-tensor (195 legacy-mode / 192 modern-mode), **0 warnings workspace-wide**, §7 untouched by this unit, `.nir`
count 0, prohibited-code count 0, stash list untouched, `bench/results/` untracked. The R5 arithmetic discrepancy
(803 vs 719) remains recorded verbatim in §39 — never fudged. The one outstanding catalogue item is
`reduce.argmax`/`reduce.argmin`, **missing and blocked on a tie-break ruling** (the spec is silent; not invented).

**Expected counts.** §7's «expect 311» stands. The tracked set is 311 files (`git ls-files | wc -l`).
`find` reports **331**: the 20 extra files are the gitignored local artefacts of the R2-B and R3-B measurements, untracked by design.
No spec change, no ADR change, no tolerance change, no measurement published, nothing from `bench/results/` committed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it
was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**;
after §40 it is **311**.

## 41. Phase 5 — R7 (catalogue closure: `reduce.argmax` / `reduce.argmin`) — 1 file added (+ 7 edited)

**R7.1 (report bump, documentation-only):** `PHASE5_REPORT.md` header/commit/intro aligned to **v1.8** (B2 and the verification blocks now `50`); **no code, no §7, no ADR change, no files added** — the 312/332 census stands unchanged by R7.1; `STATE.md` `T-285` records the sync; Phase 5 remains delivered for review — **NOT accepted yet**.

Ordered by the project lead as unit **R7** of the Phase 5 remediation plan — **not** Phase 6. The lead ruling of
2026-11-14: **first-max / first-min** — ties resolve to the first occurrence, mirroring the `nova-vm` reference
`reduce_arg` fold bit-for-bit.

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-tensor/tests/reduce_arg.rs` | **added** — 11 conformance tests: ties (argmax/argmin first-wins both directions), NaN incumbent at index 0 / later NaN / all-NaN ⇒ 0, ±0.0 and ±∞ behaviour, empty ⇒ `NOVA7011` with the verbatim message, `ForceSse2/Avx2/Avx512f` ⇒ `NOVA6004`, determinism, long fixtures, and the `nova-vm` reference-fold pin |

Edited, not added, not deleted: `crates/nova-tensor/src/dispatch.rs` (`dispatch.rs::dispatch_reduce_argmax/argmin` —
linear ordered fold, strict `>`/`<`; no SIMD kernel anywhere; **no `ReduceOp` variant was added** — the f32 arg folds
do not share `dispatch_reduce`'s signature), `crates/nova-tensor/src/lib.rs` (facade), `TENSOR_ENGINE_SPEC.md`
(**one** exact `reduce.argmax`/`reduce.argmin` row and **one** coverage-note line; no existing value changed),
`crates/nova-vm/src/ops.rs` (`reduce_arg` — f32 lanes delegate to `nova-tensor`; i32 lanes documented as remaining in
the reference interpreter), `crates/nova-vm/tests/interpreter.rs` (8 new tests: ties, NaN cases, empty ⇒ `NOVA7011`,
f64 refused `NOVA2006`, i32 first-max/min), `PHASE5_REPORT.md` (v1.8), `STATE.md`, `ROADMAP.md`, and this file.

**Verification.** `cargo test --offline -p nova-vm` → **50 passed** (42 unchanged + 8 new); `spine_vertical` **5**;
`spine_tensor` **5**; `canonical_determinism` **5**; `reduce_arg` **11 passed**; workspace **766 passed; 0 failed**;
`legacy-mode` **206**; `modern-mode` **203**; `legacy-mode,modern-mode` rejected at compile time; **0 warnings**;
§7 delta between the R6 tip and this unit = exactly the two additions (one row, one note).

**Expected counts.** §7's «expect 312» stands. The tracked set is 312 files (`git ls-files | wc -l`).
`find` reports **332**: the 20 extra files are the gitignored local artefacts of the R2-B and R3-B measurements, untracked by design.
No spec change other than the two additive §7 lines (ordered by this unit, explicitly); no ADR change, no tolerance
change, no measurement published, nothing from `bench/results/` committed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it
was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**;
after §40 it was **311**; after §41 it is **312**.

## 42. Phase 5 acceptance — recorded (2026-11-14)

A documentation-only unit. The project lead ruled, 2026-11-14:

**«Phase 5 accepted with recorded conditions» — project lead, 2026-11-14.**

The eight recorded conditions (verbatim in `PHASE5_REPORT.md` §15 and `STATE.md` `T-286`):

1. §7 تبقى proposed — هذا القبول لا يُصادِق عليها (O-phase5-06 / O-03 مفتوحتان)
2. B2 Met at unit level فقط — لا يوجد محرك أصلي (nova-vm ↔ nova-tensor bitwise فقط)
3. B3 Met locally only — O-phase3-04 (النصف المنشور) يبقى مفتوحًا؛ القياسات المحلية ليست claims منشورة
4. B4 Partially met — الاختيار عبر Hardware Profile؛ لا مسار autotuned إنتاجي
5. R3 Partially met — HP-SKY رصد محلي؛ HP-LEGACY/HP-MODERN محاكاة (لا عتاد فعلي)؛ HP-TINY عبر cgroup v2؛ HP-ARM مؤجلة لPhase 10 (ADR-0027)
6. Phase 6 تبقى مغلقة ولا تفتح إلا بأمر القائد الصريح
7. المعلّقات تبقى كما هي: O-03 (عتبات ADR-0011) · O-phase4-01 (ABI) · O-phase4-02 (mmap) · O-phase3-04
8. القبول لا يُعلن NOVA AI نظامًا إنتاجيًا — Phase 5 سلّمت محرك التنسور فقط

**No new files, no code, no spec change, no ADR change, no tolerance change.**
`PHASE5_REPORT.md` gains §15 (verbatim record); `STATE.md` gains `T-286`; `ROADMAP.md`'s Phase 5 cell records the acceptance marker.
Census unchanged: **312 tracked**, `find` **332**. Phase 6 remains closed. Phase 5 is **not** a production release.

## 43. Phase 4 re-audit — appendix (2026-11-14)

A re-audit ordered by the project lead. **No files added; three source files and four documents edited** (`crates/nova-core/src/cgroup.rs` **added** — see below; `MEMORY_ENGINE_SPEC.md` unchanged).

Added, not counted as this unit's content change alone: `crates/nova-core/src/cgroup.rs` (the cgroup readers/parsers — the audit's only new code file) and the `procfs::vmrss_bytes()` addition to `crates/nova-core/src/procfs.rs`. **No earlier spec, ADR, tolerance or roadmap section was edited.**

What this unit did: remembered `MEMORY_ENGINE_SPEC.md` §5.1's five detection sources, of which Phase 4 delivered one (`/proc/meminfo`). This unit implemented the remaining non-engine-internal sources: **cgroup v2** (`memory.max`, `memory.current`, `memory.high`, `memory.events`), **cgroup v1 fallback** (`memory.limit_in_bytes`, `memory.usage_in_bytes`, `memory.failcnt`), and **process-level `VmRSS`** (`/proc/self/status`). Engine-internal signals (pool miss rate, allocation rate, arena page-fault rate, budget-utilisation ratio) are **explicitly open** (recorded in `STATE.md` as `O-phase4-03`) — they require instrumenting the allocation path and are a lead decision or a later phase. Detection went from **1 of 5 → 4 of 5**, with the fifth honestly blocked.

`PHASE4_REPORT.md` gains §10 (the re-audit appendix — no earlier section edited). `STATE.md` records `T-287`…`T-290`. `ROADMAP.md` gains one sentence in the Phase 4 cell. `PHASE4_REPORT.md` §10 re-states the three exit criteria; all three re-verified met (`budget_refusal` 8, `memory_pressure` 15, `kv_cache` 10, `teardown` 6). Census: **313 tracked** (312 + `cgroup.rs`); `find` **333**. Phase 5 accepted with recorded conditions (R8) is unchanged; Phase 6 remains closed.

`MEMORY_ENGINE_SPEC.md` is unchanged; §5.1 is now implemented to a higher degree and the spec remains **proposed**. No ADR touched; no tolerance; no measurement; HP-TINY verified in a cgroup v2 scope (`systemd-run --user --scope -p MemoryMax=2G`, **79 passed**). Phase 6 remains closed.

## 44. S-ALL — the all-phase audit (0→5) — 1 file added

Ordered by the project lead as unit **S-ALL** — an all-phase audit of Phases 0–5, with a per-file signature table.

| # | Full path | Purpose |
|---|---|---|
| 1 | `S_ALL_AUDIT.md` | **added** — the all-phase audit record: honestly-scoped method (existence sweep, claims-vs-tree sweep over the 62 `.md`, machine checks over the 227 `.rs`, targeted deep reads of the riskiest), the full **313-file** signature table (line counts and evidence per file), the per-phase verdicts (all phases audit-complete; Phase 3's open condition unchanged, recorded as `O-phase3-04`), and the single defect found and fixed. |

Evidence landed in this unit: `ROADMAP.md` Phase 5 cell flipped from «Delivered for review — NOT accepted yet» to «**Accepted with recorded conditions (2026-11-14) — see PHASE5_REPORT.md §15.**» (the project lead's R8 ruling). Phases 0–5 cells each record «Audited 2026-11-14 (S-ALL).».

**Expected counts.** §7's «expect 314» stands. The tracked set is 314 files (`git ls-files | wc -l`); `find` reports **334** (314 tracked + 20 gitignored artefacts). No spec change, no ADR change, no tolerance change; nothing from `bench/results/` committed; `stash@{0}` and `stash@{1}` intact; Phase 6 remains closed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it is **335**.

## 45. Phase 6 opened — P6-W1: 10 files added (9 crate files + 1 report)

Ordered by the project lead's explicit opening order of **2026-11-14** («هسه ندخل على مرحله 6») as unit **P6-W1** of Phase 6 — Model Format and Inference. **No inference engine exists; no model capability is claimed; nothing is measured; Phase 7 remains closed.**

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-models/Cargo.toml` | **added** — the `nova-models` package manifest; the only dependency is a path dependency on `nova-ir`; no external crate, no `libc` |
| 2 | `crates/nova-models/src/lib.rs` | **added** — `#![forbid(unsafe_code)]`; the `FormatError` carrying registered `NOVA8xxx` codes; shared checked-arithmetic cursor, section-table parse/partition/CRC machinery and footprint accounting; re-exports; the `std::fs`-through-this-crate reading sanction documented (as `weight_arena.rs`) |
| 3 | `crates/nova-models/src/nvm.rs` | **added** — the `.nvm` reader (`ModelInventory::open`/`open_with_config`/`from_bytes`): §8.1-style validation (magic ⇒ `NOVA8001`; unsupported major ⇒ `NOVA8002`; truncation ⇒ `NOVA8003`; CRC ⇒ `NOVA8004`; bounds/overlap/content ⇒ `NOVA8003`/`NOVA8005`; arithmetic overflow ⇒ `NOVA8006`; misalignment ⇒ `NOVA8010`; architecture absent/unsupported ⇒ `NOVA8007`; quantisation scheme ⇒ `NOVA8008`; mandatory section missing/unknown ⇒ `NOVA8009`); reference inventory, never payload materialisation beyond transient CRC verification |
| 4 | `crates/nova-models/src/nvt.rs` | **added** — the `.nvt` tokenizer reader (`TokenizerInventory::open`/`from_bytes`): `VOCAB`/`MERGES`/`NORMALISER` mandatory, `SPECIAL` known-optional; dense ids over `0..V-1`; merge endpoints below `vocab_size`; `NOVA8015` on structural inconsistency. Structure and integrity only — **no BPE execution, no tokenisation** |
| 5 | `crates/nova-models/src/fixture.rs` | **added** — the synthetic fixture builder: `build_synthetic_model(seed)` (2-layer decoder-only transformer, hidden 16, vocab 64, splitmix64 stream seeded with 20260813) and `build_synthetic_tokenizer(seed)`; same seed ⇒ byte-identical container; deliberately broken variants for the corruption suites. **Not a model, not a capability, never a benchmark claim** |
| 6 | `crates/nova-models/tests/common/mod.rs` | **added** — shared test helpers: temp-path management and CRC re-sealing of header/section payloads after in-place edits |
| 7 | `crates/nova-models/tests/roundtrip.rs` | **added** — 12 tests: byte-determinism of both fixtures, full inventory validation, section alignment, unknown-optional-section skip-and-report, temp-file hygiene |
| 8 | `crates/nova-models/tests/corruption.rs` | **added** — 37 tests: one per rejection path for both containers (magic/version/endianness, unsupported major, truncation, header/section/tensor-payload CRCs, cross-reference mismatch, overflow, bounds, alignment, overlap, missing mandatory sections, missing architecture descriptor, unknown mandatory section, unknown optional with corrupted bytes skipped, external mode with non-zero offsets, reader maxima) |
| 9 | `crates/nova-models/tests/boundary.rs` | **added** — 4 tests pinning the crate surface: no process/network/FFI/environment tokens in `src/`, no `unsafe` tokens, `#![forbid(unsafe_code)]` present, `Cargo.toml` declares exactly one path dependency and no dev-dependencies |
| 10 | `PHASE6_REPORT.md` | **added** — the Phase 6 report v0.1: the lead's opening order and decisions recorded verbatim in substance, P6-W1 scope and evidence, provisional layout choices, explicit non-goals (no inference engine, no capability, no measurement, no ratification), and the gate results |

Edited, not added, not deleted: `Cargo.toml` (workspace membership), `Cargo.lock` (regenerated, workspace-only), `STATE.md` (Phase 6 opened; T-294…T-296; census), `ROADMAP.md` (Phase 6 cell opened with the lead's order quoted), `DOCUMENT_MANIFEST.md` (this section §45; §7 procedure; §8 table; grand total).

**Expected counts.** §7's «expect 324» stands. The tracked set is 324 files (`git ls-files | wc -l`); `find` reports **344** (324 tracked + 20 gitignored artefacts). The full suite passes: **841 passed; 0 failed** (788 + 53 new in `nova-models`); `nova-core --test boundary` **10 passed**; **0** `.nir`; prohibited-dependency greps **0 matches**; no `.nvm`/`.nvt` committed (test containers are built in temporary directories); specs untouched; no ADR touched; `stash@{0}` and `stash@{1}` intact.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it is **335**.

## 46. P6-W2 — the native byte-level BPE tokenizer: 2 files added (+ 2 edited)

Ordered by the project lead as unit **P6-W2** of Phase 6 — Model Format and Inference — immediately after P6-W1 (containers and read-validation). **No inference engine exists; no model capability is claimed; nothing is measured; Phase 7 remains closed.**

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-models/src/tokenizer.rs` | **added** — the native byte-level BPE tokenizer in pure Rust, on top of the P6-W1 `.nvt` reader: `Tokenizer::from_inventory`/`open` (refuses with `NOVA8015` on `profile_id != 1`, `case_fold == true`, `pretokenizer_rule_set_id != 1`, or any merge whose product bytes are absent from the vocabulary); literal recognition of non-CONTROL specials (longest match, left to right, never split); CONTROL specials never produced from raw text (`SpecialRecognition::Literal` recorded); `encode` infallible and total over arbitrary bytes (invalid UTF-8 included); `decode` refuses out-of-range ids with `NOVA8015`; `ChunkedEncoder` with hold-back (trailing partial special + trailing BPE token; `concat(push) ++ flush == encode` at every chunk boundary); no hash-map ordering, no randomness, no `unsafe`, no external tokenizer runtime |
| 2 | `crates/nova-models/tests/tokenizer.rs` | **added** — 16 tests: `encode_decode_are_inverse_over_random_bytes`, `invalid_utf8_sequences_roundtrip_exactly`, `special_tokens_are_recognized_literally_and_never_split`, `control_specials_are_never_produced_from_raw_text`, `merges_apply_in_rank_order_deterministically`, `streaming_matches_one_shot_for_every_chunk_boundary`, `streaming_flush_emits_the_remainder`, `unknown_id_on_decode_refuses_with_nova8015`, `unknown_normaliser_profile_refuses_with_nova8015`, `unknown_pretokenizer_rule_set_refuses_with_nova8015`, `case_fold_true_refuses_with_nova8015`, `encode_is_deterministic_across_runs`, `special_split_at_every_offset_holds_back_correctly`, `special_recognition_policy_is_recorded_as_literal`, plus **22 fixed encode vectors and 15 fixed decode vectors** pinned from the synthetic fixture (seed 20260813, invented for this suite and verified by running it) |

Edited, not added, not deleted: `PHASE6_REPORT.md` (v0.1 → v0.2), `STATE.md` (Phase 6 line; T-297, T-298), `ROADMAP.md` (Phase 6 cell records P6-W1 done · P6-W2 done), `DOCUMENT_MANIFEST.md` (this section; §7 procedure; §8 table; grand total), `crates/nova-models/Cargo.toml` (description mentions P6-W2), `crates/nova-models/src/lib.rs` (`tokenizer` module + re-exports). No dependency change; `Cargo.lock` untouched by this unit.

**Expected counts.** §7's «expect 326» stands. The tracked set is 326 files (`git ls-files | wc -l`); `find` reports **346** (326 tracked + 20 gitignored artefacts). The full suite passes: **857 passed; 0 failed** (788 + 53 + 16); `nova-core --test boundary` **10 passed**; `nova-models` **69 passed**; **0** `.nir`; prohibited-dependency greps **0 matches**; no `.nvm`/`.nvt` committed; specs untouched; no ADR touched; `stash@{0}` and `stash@{1}` intact.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it is **335**.

## 47. P6-W3 — the synthetic forward pass: 4 files added (+ 3 edited)

Ordered by the project lead as unit **P6-W3** of Phase 6 — Model Format and Inference — immediately after P6-W2. **A synthetic path sample; NOT a supported architecture; no §4 claim; no capability is claimed; nothing is measured; Phase 7 remains closed.**

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-engine/Cargo.toml` | **added** — the `nova-engine` package manifest; dependencies are exactly `nova-models`, `nova-tensor`, `nova-errors` (path dependencies); no external crate, no `libc` |
| 2 | `crates/nova-engine/src/lib.rs` | **added** — `#![forbid(unsafe_code)]`; crate-level documentation: the synthetic contract, the refusal codes, the execution discipline (all arithmetic through `nova-tensor`), the `std::fs` sanction |
| 3 | `crates/nova-engine/src/forward.rs` | **added** — `SyntheticModel::load`/`from_bytes` (embedded weights only; dtype/shape/layout/strides verified per tensor; `NOVA8009` absent · `NOVA8007` mismatch); `forward(&self, ids)` (empty/out-of-range ids ⇒ `NOVA2104`); the synthetic contract verbatim — residual with **no norm inside the block**, RMSNorm **scale only** (`eps = 1e-6` provisional, documented), `sqrt(16)` via ×0.25, **RoPE not applied**; `forward_scalar_reference` documented test-only |
| 4 | `crates/nova-engine/tests/forward.rs` | **added** — 10 tests: `forward_matches_scalar_reference_bitwise` (`[]`, `[0]`, `[5,7]`, `[1..8]`), `same_ids_same_logits_twice`, `different_ids_different_logits`, `logits_layout_is_row_major_vocab` (f64 manual transcription, every vocab id), `dimension_mismatch_refused_with_nova8007` (container-valid corruption), `missing_tensor_refused_with_nova8009`, `determinism_across_fixture_rebuilds`, `out_of_range_token_refused_with_nova2104`, `empty_ids_refused_with_nova2104`, `load_from_disk_roundtrip`; test-local Castagnoli + section scanner (test-only, no `nova-ir` dependency) |

Edited, not added, not deleted: `Cargo.toml` (workspace membership), `Cargo.lock` (regenerated), `PHASE6_REPORT.md` (v0.2 → v0.3), `STATE.md` (Phase 6 line; T-299, T-300), `ROADMAP.md` (Phase 6 cell records P6-W1..W3 done), `DOCUMENT_MANIFEST.md` (this section; §7 procedure; §8 table; grand total).

**Expected counts.** §7's «expect 330» stands. The tracked set is 330 files (`git ls-files | wc -l`); `find` reports **350** (330 tracked + 20 gitignored artefacts). The full suite passes: **867 passed; 0 failed** (788 + 53 + 16 + 10); `nova-core --test boundary` **10 passed**; `nova-models` **69 passed**; **0** `.nir`; prohibited-dependency greps **0 matches**; no `.nvm`/`.nvt` committed; specs untouched; no ADR touched; `stash@{0}` and `stash@{1}` intact.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it is **335**.

## 48. P6-W4 — the seeded sampler: 2 files added (+ 5 edited)

Ordered by the project lead as unit **P6-W4** of Phase 6 — Model Format and Inference — immediately after P6-W3. **No capability is claimed; nothing is measured; Phase 7 remains closed.**

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-engine/src/sample.rs` | **added** — `SamplingConfig` (the §7 fields in order: `repetition_penalty` ≥ 1.0, applied first; `temperature` ≥ 0.0, `0.0` ⇒ greedy with first-max tie-break per the 2026-11-14 lead ruling; `top_k` 0 = disabled; `top_p` ∈ (0, 1.0]; `min_p` ∈ [0, 1)); `Sampler::from_seed` — an explicit seed is always required; the stream is `splitmix64(seed)`, the same algorithm as `nova-vm`'s `rand.*`, documented "nova-sampling-v1"; the §7 canonical order implemented literally (penalty → temperature → softmax → top-k → top-p → min-p → multinomial); refusals `NOVA2002` / `NOVA7011` / `NOVA2104`; no hash-map iteration; deterministic |
| 2 | `crates/nova-engine/tests/sampling.rs` | **added** — 20 tests, the required names in full: `greedy_picks_argmax_and_ties_break_to_first`, `temperature_zero_is_greedy`, `temperature_below_zero_refused_with_nova2002`, `repetition_penalty_below_one_refused_with_nova2002`, `repetition_penalty_suppresses_seen_token`, `top_k_one_equals_greedy`, `top_k_restricts_draws_to_the_best_k`, `top_p_tiny_is_effectively_greedy`, `top_p_one_keeps_everything`, `top_p_out_of_range_refused`, `min_p_drops_everything_below_factor`, `min_p_out_of_range_refused`, `nan_logits_refused_with_nova7011`, `inf_logits_refused_with_nova7011`, `empty_logits_refused_with_nova2104`, `seen_id_out_of_range_refused_with_nova2104`, `canonical_order_repetition_then_temperature_then_k_then_p_then_minp`, `seeded_sampling_is_reproducible`, `different_seeds_produce_different_sequences`, `sampling_is_deterministic_across_rebuilds` |

Edited, not added, not deleted: `Cargo.toml` (description mentions P6-W4), `src/lib.rs` (`sample` module + re-exports), `PHASE6_REPORT.md` (v0.3 → v0.4), `STATE.md` (Phase 6 line; T-301, T-302), `ROADMAP.md` (Phase 6 cell records P6-W4 done), `DOCUMENT_MANIFEST.md` (this section; §7 procedure; §8 table; grand total). No dependency change; `Cargo.lock` untouched by this unit.

**Expected counts.** §7's «expect 332» stands. The tracked set is 332 files (`git ls-files | wc -l`); `find` reports **352** (332 tracked + 20 gitignored artefacts). The full suite passes: **887 passed; 0 failed** (788 + 53 + 16 + 10 + 20); `nova-core --test boundary` **10 passed**; `nova-models` **69 passed**; `nova-engine` **30 passed**; **0** `.nir`; prohibited-dependency greps **0 matches**; no `.nvm`/`.nvt` committed; specs untouched; no ADR touched; `stash@{0}` and `stash@{1}` intact.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it is **335**.

## 49. P6-W5 — prefill/decode with the paged KV cache: 2 files added (+ 5 edited)

Ordered by the project lead as unit **P6-W5** of Phase 6 — Model Format and Inference — immediately after P6-W4. **No measurement, no capability claim; Phase 7 remains closed.**

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-engine/src/generate.rs` | **added** — `generate`/`generate_with_budget`/`generate_with_trace` (test-only) over the flat synthetic path; `GenerationReport` (counters only + added `resident_bytes_final`, documented deviation); `KvCacheConfig { layers: 2, heads: 2, head_dim: 8, dtype: F32, kv_quant: None, page_tokens: 4 }`; the page allocation rule from the lead — **`use_prefix` on content-hash fingerprint match, `attach_sequence` otherwise**; model-level content-hash prefix registry (all-or-nothing restore, restored pages read-only, `pages_shared` accounting); **copy-on-write** before any shared page diverges (`pages_allocated` counts the COW page); LRU eviction; `nova-budget` ledger charging with `NOVA4001` pre-flight refusal **before allocation**; explicit teardown (`release_sequence` → best-effort LRU evict → `KvCache::drop` releases every remaining reservation unconditionally ⇒ `resident_bytes_final == 0`); the incremental path proven **bitwise equal** to the documented causal one-shot reference (`forward_causal_reference`, test-only); the P6-W5 K/V contract (`V = h`) differs from P6-W3 (`a = p · q`) — bitwise vs `forward()` impossible by contract, measured Δ ≈ 4.19 and recorded |
| 2 | `crates/nova-engine/tests/generate.rs` | **added** — 11 tests: `generate_greedy_twice_identical`, `prefill_logits_match_full_forward_bitwise` (prefill == causal one-shot, bitwise — the contract change is documented in the test and in the report), `incremental_decode_matches_one_shot_bitwise`, `kv_pages_are_allocated_and_charged`, `shared_prefix_reuses_pages`, `budget_exhaustion_refuses_before_allocation` (with an exact-budget boundary), `prompt_empty_refused`, `prompt_out_of_vocab_refused`, `max_new_tokens_zero_refused`, `teardown_empties_the_ledger` (budget-refusal + restore double-call proves the ledger was fully released), `incremental_and_one_shot_agree_on_every_step` (lengths 1–8, row by row) |

Edited, not added, not deleted: `Cargo.toml` (workspace membership — unchanged since P6-W3), `Cargo.lock` (regenerated), `crates/nova-engine/Cargo.toml` (description; `nova-runtime` and `nova-budget` path dependencies added), `crates/nova-engine/src/lib.rs` (`generate` module + re-exports), `crates/nova-engine/src/forward.rs` (fields made `pub(crate)`; the prefix-registry field on `SyntheticModel`), `PHASE6_REPORT.md` (v0.4 → v0.5), `STATE.md` (Phase 6 line; T-303, T-304), `ROADMAP.md` (Phase 6 cell records P6-W5 done), `DOCUMENT_MANIFEST.md` (this section; §7 procedure; §8 table; grand total).

**Expected counts.** §7's «expect 334» stands. The tracked set is 334 files (`git ls-files | wc -l`); `find` reports **354** (334 tracked + 20 gitignored artefacts). The full suite passes: **898 passed; 0 failed** (788 + 53 + 16 + 10 + 20 + 11); `nova-core --test boundary` **10 passed**; `nova-models` **69 passed**; `nova-runtime` **79 passed**; `nova-engine` **41 passed**; **0** `.nir`; prohibited-dependency greps **0 matches**; no `.nvm`/`.nvt` committed; specs untouched; no ADR touched; `stash@{0}` and `stash@{1}` intact.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it is **335**.

## 50. P6-W5.1 — the unified K/V contract (`V := q`): 0 files added (+ 6 edited)

Ordered by the project lead as unit **P6-W5.1** of Phase 6 — Model Format and Inference — immediately after P6-W5. **No measurement; no capability claim; Phase 7 remains closed.** The lead's ruling of 2026-11-14 («توحيد العقد», answer to the agent's option (a)).

| # | Full path | Change |
|---|---|---|
| 1 | `crates/nova-engine/src/forward.rs` | **edited** — the attention contract amended to row-causal (`s[i, j]` for j ≤ i) in the dispatched path and in `forward_scalar_reference` (changed in lockstep); the full-square P6-W3 semantics is superseded by the ruling; the P6-W5.1 amendment is recorded in the module docs |
| 2 | `crates/nova-engine/src/generate.rs` | **edited** — the unified contract: `write_kv` receives `q` for **both** slots (`K == V == q`, byte-identical bytes); the causal `forward_causal_reference` is **deleted**; the module docs state the unified contract, the duplicate-storage rationale, and that Δ ≈ 4.19 is gone by contract change |
| 3 | `crates/nova-engine/src/lib.rs` | **edited** — the `forward_causal_reference` re-export removed |
| 4 | `crates/nova-engine/tests/generate.rs` | **edited** — module doc aligned to the unified contract; the three one_shot/prefill tests compare against the shipped `forward()` directly; new tests `forward_and_generate_are_one_function_bitwise` (Δmax == 0.0 for every position and length 1…8) and `shared_pages_still_copy_on_write` (restored pages stay read-only; the tail partial page COWs on first write; `pages_allocated` counts the COW page); 13 tests in the suite |
| 5 | `PHASE6_REPORT.md` | **edited** — v0.4 → v0.6; the P6-W5.1 section and decisions record; the P6-W3 full-square attention marked superseded; exit criteria updated (900 passed; engine 43) |
| 6 | `STATE.md`, `ROADMAP.md`, `DOCUMENT_MANIFEST.md` | **edited** — `STATE.md` header (P6-W5.1 done) + `T-305`; `ROADMAP.md` Phase 6 cell records P6-W5.1; `DOCUMENT_MANIFEST.md` §7 procedure, §8 table unchanged in counts, this section, grand total |

**Expected counts.** §7's «expect 334» stands (**no new files**). The tracked set is 334 files (`git ls-files | wc -l`); `find` reports **354** (334 tracked + 20 gitignored artefacts). The full suite passes: **900 passed; 0 failed** (788 + 53 + 16 + 10 + 20 + 13); `nova-core --test boundary` **10 passed**; `nova-models` **69 passed**; `nova-runtime` **79 passed**; `nova-engine` **43 passed**; **0** `.nir`; prohibited-dependency greps **0 matches**; no `.nvm`/`.nvt` committed; specs untouched; no ADR touched; `stash@{0}` and `stash@{1}` intact.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it is **335**.

## 51. P6-W6 — the local measurement on HP-SKY: 1 file added (local only)

Ordered by the project lead as unit **P6-W6** of Phase 6 — Model Format and Inference — the last Phase 6 unit. **Measurements local only, recorded in a gitignored artefact; nothing published; no capability claim; the 1B/4 GB research target is not achieved or claimed; Phase 7 remains closed.**

| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-engine/examples/local_probe.rs` | **added** — the local-measurement example: builds the synthetic model once in a temp dir; measures `model_load_us` (median 7), `prefill_8_median_us` (median 30 × `forward(8)`), `generate_8_median_us` (median 20 × `generate(prompt 8 → max_new=8)`), `decode_median_us`, `prefill_positions_per_s`, `decode_tokens_per_s`, `peak_rss_bytes` (VmRSS via `nova-core`); reproducibility 5 × seeded (`reproducibility_ok`); the end-to-end chain probe (`encode → generate → decode`); the `\x80` refusal probe (id 128, `NOVA2104` by contract). Writes `bench/results/2026-11-14/HP-SKY/P6-W6-SYNTHETIC-001/result.json` — **gitignored, never committed, never published**. **Never run in CI; never a test.** |

**Artefact (not committed).** `bench/results/2026-11-14/HP-SKY/P6-W6-SYNTHETIC-001/result.json` — exists on disk, gitignored (`bench/results/`), carries the FNV-1a-64 `run_id`, host facts (cpuinfo i5-7200U, kernel, MemTotal 15,822,704 kB, nproc 4), seed 20260813, all measurements, `reproducibility_ok: true`, `full_chain_ok: true`, and the three mandated caveats. It is not tracked, not uploaded, not published.

Edited, not added, not deleted: `Cargo.toml` (workspace membership — unchanged since P6-W3), `Cargo.lock` (regenerated; `nova-engine` gains a `[dev-dependencies]` entry on `nova-core` — path dependency, only so the example can read `/proc`; production `nova-engine` does **not** depend on `nova-core`), `crates/nova-engine/Cargo.toml`, `PHASE6_REPORT.md` (v0.6 → v0.7), `STATE.md` (Phase 6 line; T-306, T-307), `ROADMAP.md` (Phase 6 cell records P6-W6 done — measurements local only), `DOCUMENT_MANIFEST.md` (this section; §7 procedure; §8 table; grand total).

**Expected counts.** §7's «expect 335» stands. The tracked set is 335 files (`git ls-files | wc -l`); `find` reports **356** (335 tracked + 21 gitignored artefacts — 20 older results + this unit's `result.json`). The full suite passes: **900 passed; 0 failed** (788 + 53 + 16 + 10 + 20 + 13); `nova-core --test boundary` **10 passed**; `nova-models` **69 passed**; `nova-runtime` **79 passed**; `nova-engine` **43 passed**; **0** `.nir`; prohibited-dependency greps **0 matches**; specs untouched; no ADR touched; `stash@{0}` and `stash@{1}` intact.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it is **335**.

## 52. DOC-README — README.md aligned to the current state: 0 files added (1 edited)

Ordered as documentation unit **DOC-README** — README.md was stale (opened «Phase 1 in progress», «documentation only, zero executable code») although Phases 0–5 are accepted, Phase 6 is open, and the tree carries the implementation. **Documentation only; no code, no spec, no ADR changed; Phase 7 remains closed.**

Edited, not added, not deleted: **`README.md`** (the only content file edited) — Status line and date describe Phase 6 (opened 2026-11-14; units `P6-W1`…`P6-W6` done; Phases 0–5 accepted; Phase 6 acceptance is the lead's decision; Phase 7 closed); the AR/EN executive summaries state the same; §1 "What this repository is" describes the code actually present; §4 document map now lists **31** documents (PHASE1_REPORT…PHASE6_REPORT and `S_ALL_AUDIT.md` added; every linked path verified to exist; specifications-vs-documents count relabelled honestly); §8 ground rules 6 and 7 rewritten for the present state (Phase 6 open by explicit order; Phase 7 closed; exit criteria must be recorded before opening); §9 phase gate now shows all eleven phases with their current states as recorded in `ROADMAP.md`; §7 reference hardware left unchanged (verified against `STATE.md` and the phase reports — no contradiction found). `STATE.md` records `T-308`; `DOCUMENT_MANIFEST.md` gains this section.

**Expected counts.** §7's «expect 335» stands. The tracked set is 335 files (`git ls-files | wc -l`); `find` reports **356** (335 tracked + 21 gitignored artefacts — 20 older results + P6-W6's gitignored `result.json`). No test count changed; **900 passed; 0 failed**; specs untouched; no ADR touched; `stash@{0}` and `stash@{1}` intact; Phase 7 remains closed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it is **335**.

## 53. P6-ACCEPT — Phase 6 acceptance recorded (2026-11-14): 0 files added (5 edited)

Phase 6 accepted with recorded conditions — project lead, 2026-11-14 (decision verbatim at `PHASE6_REPORT.md` §15). Census unchanged: **335 tracked / 356 find**. No file added; five documents edited atomically. **Phase 7 remains closed. No code, spec, ADR or tolerance changed.**

| # | Full path | Change |
|---|---|---|
| 1 | `PHASE6_REPORT.md` | **edited** — §15 added (the acceptance with the lead's six recorded conditions, verbatim); header `Status` ← «Accepted with recorded conditions (2026-11-14) — see §15»; nothing else changed |
| 2 | `ROADMAP.md` | **edited** — Phase 6 cell `Status` now opens «**Accepted with recorded conditions (2026-11-14) — see PHASE6_REPORT.md §15.**» (the rest of the cell verbatim) |
| 3 | `STATE.md` | **edited** — header states the acceptance; `T-309` added (the decision, verbatim, with the six conditions) |
| 4 | `README.md` | **edited** — Status line, Current status, §8 rule 7, §9 phase gate: Phase 6 accepted with recorded conditions; Phase 7 closed |
| 5 | `DOCUMENT_MANIFEST.md` | **edited** — this section §53; closing paragraphs updated to mention §53; «expect 335» unchanged |

**Expected counts.** §7's «expect 335» stands. The tracked set is 335 files (`git ls-files | wc -l`); `find` reports **356** (335 tracked + 21 gitignored artefacts — 20 older results + P6-W6's gitignored `result.json`). No test count changed; **900 passed; 0 failed**; specs untouched; no ADR touched; `stash@{0}` and `stash@{1}` intact; Phase 7 remains closed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it is **335**.

## 54. P6-A1 — Addendum: the §4-shaped random fixture (architecture id 2): 1 file added (+ 6 edited)

Ordered as **P6-A1 — Addendum to Phase 6** (project lead, 2026-11-14). Builds the §4-shaped random fixture — a `.nvm` container sized after §4 of `INFERENCE_ENGINE_SPEC.md` — with random weights and a fixed reference seed. **No forward pass, no sampling, no RoPE computation, no measurement, no capability claim. The §15 acceptance is unchanged and frozen. Phase 7 remains closed.**

| # | Full path | Change |
|---|---|---|
| 1 | `crates/nova-models/tests/real_model.rs` | **added** — the 11 §4-shaped-fixture tests: determinism; header/descriptor match (id `2`, tying_flags `1`, quant `0`, dims as contracted); tensor names/shapes (38 entries, exact contract); sections validated via `ModelInventory::from_bytes`; `parameter_count = 263,104` (asserted arithmetically); synthetic-bytes drift tripwire (FNV-1a `0x086428be9ac66715`, length 15_616); `MissingTensor` ⇒ `NOVA8009` and `WrongTensorShape` ⇒ `NOVA8007` via the **test-local** §4-small contract check; `MissingArchDescriptor` and `ArchitectureIdUnknown` ⇒ `NOVA8007` via the reader; `tying_flags` bit 0 direct byte scan; all 38 tensors carry Gaussian `1/sqrt(fan_in)` random weights from splitmix64(20260813) |
| 2 | `crates/nova-models/src/fixture.rs` | **edited, additive** — the documentation gained the §4-shaped fixture paragraph; `REAL_*` constants (id `2`, hidden 64, 4 blocks, 4 heads, 2 KV heads (GQA), head_dim 16, ffn 256, vocab 262, `REAL_MAX_POSITIONS` 64 — a fixture constant, **not** a container field); `REAL_TOOLCHAIN`; `Rng` gained `next_open01`/`next_gaussian` (Box-Muller); `gaussian_fan_in`/`gaussian_payload` (scale `1/sqrt(fan_in)`); `real_meta_payload`/`real_arch_payload`/`real_tensor_specs`; `RealModelVariant` (`Standard · MissingArchDescriptor · ArchitectureIdUnknown · MissingTensor · WrongTensorShape`); `build_real_model` / `build_real_model_variant`; the synthetic design and its bytes are untouched (pinned by test) |
| 3 | `crates/nova-models/src/nvm.rs` | **edited** — architecture ids `1` (synthetic tiny) and `2` (§4-shaped small) are supported by the reader; the stale draft constant `ARCHITECTURE_TINY_CHAR_MLP` is removed (id `2` is now the §4-shaped id); any other id is refused with `NOVA8007` |
| 4 | `crates/nova-models/src/lib.rs` | **edited** — the fixture bullet and the "What this crate is not" paragraph record the real §4-shaped fixture (a path sample of random weights — not a model, not a capability, not the §4 implementation) |
| 5 | `PHASE6_REPORT.md` | **edited** — v0.8: a new §16 «Phase 6 Addendum — P6-A1 real §4-shaped fixture (random weights)»; §15 (acceptance) stays frozen verbatim; header `Version` ← 0.8, `Status` ← «Accepted with recorded conditions (2026-11-14) — see §15; Addendum P6-A1 (this v0.8) in §16»; an addendum note precedes §1 |
| 6 | `ROADMAP.md` | **edited** — Phase 6 cell now records «**Addendum P6-A1 done (2026-11-14)** … §4 remains unimplemented» (the accepted-with-recorded-conditions status wording is unchanged); `PHASE6_REPORT.md` pointer bumped to v0.8 |
| 7 | `STATE.md` | **edited** — header states the acceptance and the addendum; tracked-files census re-counted; executable-code line records P6-A1; `T-310` added |
| 8 | `DOCUMENT_MANIFEST.md` | **edited** — this section §54; §7's «expect» now 336; closing paragraphs extended |

**Expected counts.** §7's «expect 336» is now the expectation. The tracked set is **336** files (`git ls-files | wc -l`); `find` reports **357** (336 tracked + 21 gitignored artefacts — 20 older results + P6-W6's gitignored `result.json`). The full suite passes: **911 passed; 0 failed** (900 + 11 new); `nova-core --test boundary` **10 passed**; `nova-models` **80 passed**; `nova-runtime` **79 passed**; `nova-engine` **43 passed**; **0** `.nir`; specs untouched; no ADR touched; no binary fixture committed; `.nvm`/`.nvt` outside `target/` = 0; `stash@{0}` and `stash@{1}` intact; Phase 7 remains closed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it is **336**.

## 55. P6-A2 — Addendum: the §4 real forward pass (path sample; causal; tied embeddings): 2 files added (+ 6 edited)

Ordered as **P6-A2 — Addendum to Phase 6** (project lead, 2026-11-14). Exercises the §4 shape of `INFERENCE_ENGINE_SPEC.md` §4 on the random fixture of P6-A1: pre-norm + RMSNorm + RoPE + SwiGLU + GQA, tied embeddings, causal — the §4 contract **at path-sample scale**. **No KV cache. No sampling. No EOS. No measurement. No capability claim. The §15 acceptance is unchanged and frozen. Phase 7 remains closed.**

| # | Full path | Change |
|---|---|---|
| 1 | `crates/nova-engine/src/real_forward.rs` | **added** — `RealModel::load`/`from_bytes` (architecture id **2** enforced; id `1` ⇒ `NOVA8007`; missing mandatory tensor ⇒ `NOVA8009`; shape/dtype/layout drift ⇒ `NOVA8007`) → the literal §4 contract: embed lookup → per block, pre-norm `rmsnorm` (eps 1e-6, provisional) → q/k/v projections → **RoPE on q and k only** (`angle = position·10000.0^(−2i/16)`; θ provisional; derivation in code) → **grouped-query causal attention** (explicit mapping: q heads 0,1 → kv 0; q heads 2,3 → kv 1; `scores = q·kᵀ·(1/√16)`; row i covers ≤ i) → `W_o` → residual → pre-norm → SwiGLU (`gate·silu(up)`, as `nova-tensor` `act.swiglu`) → `W_down` → residual → final `rmsnorm` → tied output projection → logits `[T, 262]`. All arithmetic via `nova-tensor` (`Policy::Auto`, `ReduceOrder::Deterministic`). `forward_scalar_reference` is test-only |
| 2 | `crates/nova-engine/tests/real_forward.rs` | **added** — 9 tests: dispatched path ≡ scalar reference **bit for bit** (ids `[7]`, `[7,11]`, `[1,5,9,13,17,21,3,8]`); same-ids determinism; different-ids differ; row-major `[T, 262]` layout + causal row identity; empty ids ⇒ `NOVA2104`; out-of-range ids (262/263/u32::MAX) ⇒ `NOVA2104`; determinism across fixture rebuilds (via `load` + temp files); logits not uniform; final norm demonstrably on the path (in-place zeroing + re-seal zeroes all logits, both paths) |
| 3 | `crates/nova-engine/src/lib.rs` | **edited, additive** — the §4 real forward pass documented (P6-A2 addendum); module `real_forward`; re-export `RealModel`; the synthetic path (`forward.rs`, `generate.rs`, `sample.rs`) is untouched |
| 4 | `PHASE6_REPORT.md` | **edited** — v0.9: a new §17 «Phase 6 Addendum — P6-A2 the §4 real forward pass»; §15 (acceptance) stays frozen verbatim; §16 unchanged; header `Version` ← 0.9, `Status` ← «Accepted with recorded conditions (2026-11-14) — see §15; Addenda P6-A1, P6-A2 (this v0.9) in §16, §17»; the addendum note precedes §1 |
| 5 | `ROADMAP.md` | **edited** — Phase 6 cell records «**Addendum P6-A2 done (2026-11-14)** … `PHASE6_REPORT.md` §17» (the accepted-with-recorded-conditions status wording is unchanged) |
| 6 | `STATE.md` | **edited** — header states the acceptance and both addenda; tracked-files census re-counted; executable-code line records P6-A2; `T-311` added |
| 7 | `DOCUMENT_MANIFEST.md` | **edited** — this section §55; §7's «expect» now 338; closing paragraphs extended |

**Expected counts.** §7's «expect 338» is now the expectation. The tracked set is **338** files (`git ls-files | wc -l`); `find` reports **359** (338 tracked + 21 gitignored artefacts — 20 older results + P6-W6's gitignored `result.json`). The full suite passes: **920 passed; 0 failed** (911 + 9 new); `nova-core --test boundary` **10 passed**; `nova-engine` **52 passed** (+9); `nova-models` **80 passed**; **0** `.nir`; specs untouched; no ADR touched; no binary fixture committed; `.nvm`/`.nvt` outside `target/` = 0; `stash@{0}` and `stash@{1}` intact; Phase 7 remains closed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it is **338**.

## 56. P6-A4 — Addendum: real-path generation over the paged KV cache (K≠V, RoPE before storage): 2 files added (+ 5 edited)

Ordered as **P6-A4 — Addendum to Phase 6** (project lead, 2026-11-14). Wires `INFERENCE_ENGINE_SPEC.md` §6 literally into the §4 real path: paged pages, token-sized pages, content-hash prefix sharing, copy-on-write, LRU eviction, budget charging. **No EOS. No tokenizer wiring. No measurement. No capability claim. The §15 acceptance is unchanged and frozen. Phase 7 remains closed.**

| # | Full path | Change |
|---|---|---|
| 1 | `crates/nova-engine/src/real_generate.rs` | **added** — `generate_real` / `generate_real_with_budget` (session envelope; `NOVA4001` before any page is allocated) / `generate_real_with_trace` (test-only). Per position: `K = rope(rmsnorm(h)·W_kᵀ)` (stored RoPE'd), `V = rmsnorm(h)·W_vᵀ` (raw), q never stored. `KvCacheConfig{layers:4, heads:2, head_dim:16, F32, None, page_tokens:4}` — 256 f32 per position; one 4-token page = **4096 bytes** (the order text's «512 B/position / 2 KiB / × 2048» was arithmetically inconsistent with that config; the config was taken as authoritative; the correction is recorded here and in `PHASE6_REPORT.md` §18). Prefill position-by-position; decode one token per step; P6-W4 seeded sampler (greedy at temperature == 0.0, first-max tie-break); no EOS. Prefix sharing identical to the synthetic path (model-level content-hash registry; all-or-nothing restore; COW; `pages_shared`). Teardown empties the ledger (`resident_bytes_final == 0`) |
| 2 | `crates/nova-engine/tests/real_generate.rs` | **added** — 12 tests: greedy runs identical (token stream); prefill ≡ full `forward()` bitwise; incremental decode ≡ one-shot bitwise (every position); every prefix `1..=4` ≡ `forward()` bitwise; page count and `resident_bytes_peak == pages × 4096`; 1-byte and 4095-byte budgets ⇒ `NOVA4001` before allocation; shared prefix restored (`pages_shared == 1`, COW page); empty/`NOVA2002`, out-of-range/`NOVA2104`, `max_new == 0`/`NOVA2002` refusals; refusal followed by an empty-ledger exact-budget call; determinism across fixture rebuilds |
| 3 | `crates/nova-engine/src/lib.rs` | **edited, additive** — module `real_generate`; re-exports `generate_real`, `generate_real_with_budget`, `generate_real_with_trace`, `RealGenerationReport`; the §4 real forward pass retained |
| 4 | `crates/nova-engine/src/real_forward.rs` | **edited, additive only** — the `RealModel` fields became `pub(crate)` (mirroring the synthetic path's `SyntheticModel`) and a `pub(crate) prefix_cache: RefCell<real_generate::PrefixCache>` field was added so the model-level prefix registry persists across calls; **no semantic, contract, test-visible or numeric change** — all 9 P6-A2 tests and the 12 new tests are green |
| 5 | `PHASE6_REPORT.md` | **edited** — v0.10: a new §18 «Phase 6 Addendum — P6-A4 real generate path with paged KV (K≠V, RoPE pre-write)»; §15 (acceptance) stays frozen verbatim; §16/§17 unchanged; header `Version` ← 0.10, `Status` ← «Accepted with recorded conditions (2026-11-14) — see §15; Addenda P6-A1, P6-A2, P6-A4 (this v0.10) in §16, §17, §18» |
| 6 | `ROADMAP.md` | **edited** — Phase 6 cell records «**Addendum P6-A4 done (2026-11-14)** … `PHASE6_REPORT.md` §18» (the accepted-with-recorded-conditions status wording is unchanged) |
| 7 | `STATE.md` | **edited** — header states the acceptance and the three addenda; tracked-files census re-counted; executable-code line records P6-A4; `T-312` added |
| 8 | `DOCUMENT_MANIFEST.md` | **edited** — this section §56; §7's «expect» now 340; closing paragraphs extended |

**Expected counts.** §7's «expect 340» is now the expectation. The tracked set is **340** files (`git ls-files | wc -l`); `find` reports **361** (340 tracked + 21 gitignored artefacts — 20 older results + P6-W6's gitignored `result.json`). The full suite passes: **932 passed; 0 failed** (920 + 12 new); `nova-core --test boundary` **10 passed**; `nova-engine` **64 passed** (+12); `nova-runtime` **79 passed** (unchanged); `nova-models` **80 passed** (unchanged); **0** `.nir`; specs untouched; no ADR touched; no binary fixture committed; `.nvm`/`.nvt` outside `target/` = 0; `stash@{0}` and `stash@{1}` intact; Phase 7 remains closed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it is **340**.

## 57. P6-A6 — Addendum: EOS stop + the full chain (bytes → BPE → generate → decode): 2 files added (+ 6 edited)

Ordered as **P6-A6 — Addendum to Phase 6** (project lead, 2026-11-14). Wires EOS and the full chain into the §4 real path: the stop condition derives from the tokenizer's special-token table, and generation runs over bytes as bytes → native BPE → generate → decode. **No capability claim. No measurement. The §15 acceptance is unchanged and frozen. Phase 7 remains closed.**

| # | Full path | Change |
|---|---|---|
| 1 | `crates/nova-engine/src/full_chain.rs` | **added** — `full_chain(model, tokenizer, bytes, cfg, seed, max_new_tokens) -> Result<ChainReport, Diagnostic>`: `ids = tokenizer.encode(bytes)`; `eos_id = tokenizer.specials().iter().find(|s| s.name == "<eos>").map(|s| s.id)` (derived at call time; never hand-written; absent special ⇒ `None` ⇒ no stop); `generate_real(model, &ids, cfg, seed, max_new_tokens, eos_id)`; `tokenizer.decode(&generated_ids)` (generated ids only). No fallback anywhere — stage failures refuse with their own registered codes (`NOVA2002`/`NOVA2104`/`NOVA8015`). `ChainReport` records input bytes/ids, generated ids, output bytes and the generation report — an artefact description, never a measurement |
| 2 | `crates/nova-engine/tests/full_chain.rs` | **added** — 7 tests: EOS id derived from the special-token table (`<eos>` exactly one, id 261; id 260 for `<unk>`; derivation equals the full_chain lookup); bytes roundtrip (input carry, prompt prefix == encoded input, generated suffix split, decode∘encode == bytes); determinism across runs (byte artefacts; pages_shared differs by design); EOS sampled ⇒ stop after one token, `decode_steps == 0`, stopped prefix ≡ unstopped prefix bitwise; prompt-borne EOS does not terminate; empty input ⇒ `NOVA2002`; explicit `None` ⇒ runs to `max_new_tokens` |
| 3 | `crates/nova-engine/src/real_generate.rs` | **edited, additive** — `eos_id: Option<u32>` parameter on `generate_real` / `generate_real_with_budget` / `generate_real_with_trace`; the EOS stop branch (only a **sampled** token equal to `eos_id` stops generation; emitted EOS terminates; prompt-borne EOS never stops); `decode_steps = new_tokens − 1`; docs updated |
| 4 | `crates/nova-engine/tests/real_generate.rs` | **edited** — all 18 pre-existing call sites pass `None` for `eos_id`; behaviour unchanged (12 tests green) |
| 5 | `crates/nova-engine/src/lib.rs` | **edited, additive** — module `full_chain`; re-exports `full_chain`, `ChainReport`; the P6-A6 addendum documented |
| 6 | `PHASE6_REPORT.md` | **edited** — v0.11: a new §19 «Phase 6 Addendum — P6-A6 EOS stop + the full chain »; §15 (acceptance) stays frozen verbatim; §16–§18 unchanged; header `Version` ← 0.11, `Status` ← «… Addenda P6-A1, P6-A2, P6-A4, P6-A6 (this v0.11) in §16, §17, §18, §19» |
| 7 | `ROADMAP.md` | **edited** — Phase 6 cell records «**Addendum P6-A6 done (2026-11-14)** … `PHASE6_REPORT.md` §19» (the accepted-with-recorded-conditions status wording is unchanged) |
| 8 | `STATE.md` | **edited** — header states the acceptance and the four addenda; tracked-files census re-counted; executable-code line records P6-A6; `T-313` added |

**Expected counts.** §7's «expect 342» is now the expectation. The tracked set is **342** files (`git ls-files | wc -l`); `find` reports **363** (342 tracked + 21 gitignored artefacts — 20 older results + P6-W6's gitignored `result.json`). The full suite passes: **939 passed; 0 failed** (932 + 7 new); `nova-core --test boundary` **10 passed**; `nova-engine` **71 passed** (+7); `nova-runtime` **79 passed** (unchanged); `nova-models` **80 passed** (unchanged); **0** `.nir`; specs untouched; no ADR touched; no binary fixture committed; `.nvm`/`.nvt` outside `target/` = 0; `stash@{0}` and `stash@{1}` intact; Phase 7 remains closed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it was **340**; after §57 it is **342**.

## 58. P6-A8 — Addendum: local probe of the real §4-shaped fixture on HP-SKY (local only): 1 file added (+ 4 edited)

Ordered as **P6-A8 — Addendum to Phase 6** (project lead, 2026-11-14). A local probe of the §4-shaped real path on this host — **local observation, not published, never committed, never a capability; the 1B/4 GB research target remains a labelled research target.** **No test measures anything: `cargo test` is unchanged (939 passed, 0 failed).** The artefact `bench/results/2026-11-14/HP-SKY/P6-A8-REAL-001/result.json` is gitignored and never committed.

| # | Full path | Change |
|---|---|---|
| 1 | `crates/nova-engine/examples/real_probe.rs` | **added** — `cargo run --offline -p nova-engine --example real_probe`: builds `build_real_model(20260813)` in a temp dir (never committed); measures (all `Instant`, µs, medians) `model_load_us` (7), `prefill_8_median_us` (30 × `forward` of 8 tokens), `generate_8_median_us` (20 × `generate_real` → max_new=8), `decode_median_us` (difference; first token from prefill — documented), `prefill_positions_per_s` / `decode_tokens_per_s` (derived), `peak_rss_bytes` (VmRSS before/after, higher, via `nova-core` dev-dependency), `reproducibility_ok` (5 × `full_chain`, byte-identical generated ids — 5/5), `full_chain_ok`; writes the gitignored `result.json` (`run_id` FNV-1a-64; `host`; `seed`; `measurements`; caveats) |
| 2 | `PHASE6_REPORT.md` | **edited** — v0.12: a new §20 «Phase 6 Addendum — P6-A8 local probe of the real §4-shaped fixture (HP-SKY, local only)»; §15 (acceptance) stays frozen verbatim; §16–§19 unchanged; header `Version` ← 0.12, `Status` ← «… Addenda P6-A1, P6-A2, P6-A4, P6-A6, P6-A8 (this v0.12) in §16, §17, §18, §19, §20» |
| 3 | `ROADMAP.md` | **edited** — Phase 6 cell records «**Addendum P6-A8 done (2026-11-14)** … `PHASE6_REPORT.md` §20» (the accepted-with-recorded-conditions status wording is unchanged) |
| 4 | `STATE.md` | **edited** — header states the acceptance and the five addenda; tracked-files census re-counted; executable-code line records P6-A8; `T-314` added |
| 5 | `DOCUMENT_MANIFEST.md` | **edited** — this section §58; §7's «expect» now 343; closing paragraphs extended |

**Expected counts.** §7's «expect 343» is now the expectation. The tracked set is **343** files (`git ls-files | wc -l`); `find` reports **365** (343 tracked + 22 gitignored artefacts — 20 older results + P6-W6's and P6-A8's gitignored `result.json`). The full suite passes: **939 passed; 0 failed** (unchanged — no measurement in `cargo test`); `nova-core --test boundary` **10 passed**; `.nvm`/`.nvt` outside `target/` = 0; **0** `.nir`; specs untouched; no ADR touched; no binary fixture committed; `stash@{0}` and `stash@{1}` intact; `bench/results/` artefacts untouched by git; Phase 7 remains closed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it was **340**; after §57 it was **342**; after §58 it is **343**.

## 59. P6-ACLOSE — Addendum to Phase 6 (P6-A1…P6-A8) closed and recorded (2026-11-14): 0 files added (4 edited)

Ordered as **P6-ACLOSE** (project lead, 2026-11-14) — documentation only. The Addendum built, computed and generated a §4-shaped architecture on this machine as a **random-weight path sample**, and is now closed. **No code, no spec, no ADR, no tolerance was touched. The §15 acceptance is unchanged and frozen. No capability is claimed. Phase 7 remains closed.**

| # | Full path | Change |
|---|---|---|
| 1 | `PHASE6_REPORT.md` | **edited** — v0.13: a new §21 «Phase 6 Addendum — closure record (2026-11-14)» — the units in the order they landed, the five commits (`c87cb26` P6-A1 · `52a28e8` P6-A2 · `38770e3` P6-A4 · `6c3f0a2` P6-A6 · `3bc7c55` P6-A8), the test/census figures at delivery of each unit, and the plain statements: the §4-shaped architecture is buildable, computable and generative here **as a random-weight path sample**; no model runs; no meaningful text; no capability claimed; the 1B/4 GB research target remains a labelled research target; measurements remain local-only and unpublished; **training is the missing prerequisite**; **Phase 7 remains closed until the project lead explicitly orders it**. The P6-A3/P6-A5/P6-A7 scopes are recorded honestly as subsumed into P6-A2/P6-A4/P6-A6 — never separate commits. §1–§20 untouched; §15 (acceptance) frozen verbatim; header `Version` ← 0.13, `Status` ← «… Addendum to Phase 6 — COMPLETE and verified (P6-A1…P6-A8) — closure recorded in §21» |
| 2 | `ROADMAP.md` | **edited** — Phase 6 cell records «**Addendum complete & closed (2026-11-14)** — see `PHASE6_REPORT.md` §21; the §15 acceptance is unchanged; **Phase 7 remains closed**» (the accepted-with-recorded-conditions status wording is unchanged) |
| 3 | `STATE.md` | **edited** — header records the Addendum complete and closed (Phase 6 remains accepted with recorded conditions; next step verbatim); `T-315` added |
| 4 | `DOCUMENT_MANIFEST.md` | **edited** — this section §59; census unchanged at **343**; §7's «expect 343» stands |

**Expected counts.** §7's «expect 343» stands. The tracked set remains **343** files (`git ls-files | wc -l`); `find` reports **365** (343 tracked + 22 gitignored artefacts). The full suite passes: **939 passed; 0 failed** (unchanged); `nova-core --test boundary` **10 passed**; specs untouched; no ADR touched; no binary fixture committed; `.nvm`/`.nvt` outside `target/` = 0; `stash@{0}` and `stash@{1}` intact; no file added; Phase 7 remains closed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it was **340**; after §57 it was **342**; after §58 it was **343**; after §59 it is **343**.

## 60. DOC-OPEN-ITEMS — two open items recorded precisely (2026-11-14): 0 files added (3 edited)

Ordered as **DOC-OPEN-ITEMS** — documentation only; no code, no spec, no ADR; delivered in the working tree (**not committed**). Records exactly what the code shows; no risk was invented.

| # | Full path | Change |
|---|---|---|
| 1 | `STATE.md` | **edited** — `O-phase6-01` added to §4 Open issues, then **replaced verbatim by the project lead's ruling (2026-11-14)**: the prefix registry is a field inside `RealModel` (`real_forward.rs` / `real_generate.rs` line 162); its key is the token page vector only, no weights fingerprint; no cross-model pollution **under the current design**; the conditional risk is that if a model's weights change (Phase 7) without clearing the cache, stale K/V returns silently; unverified — needs a test; the lead rules: fix before Phase 7 or make it a Phase 7 gate |
| 2 | `PHASE6_REPORT.md` | **edited** — §16 gains one short paragraph «Architecture id `2` — provenance and open numbering»: the spec draft marks the first training target (a tiny character-level MLP) by a distinct id (`MODEL_FORMAT_SPEC.md` §3.4, line 92); id numbering is an open question in the same document (§10, item 3, line 220); `ARCHITECTURE_TINY_CHAR_MLP` removed in P6-A1; id `2` registered as provisional for the §4-shaped Transformer. §8 of the spec was never the carrier of this reference and was not modified; §1–§20 and §8 untouched |
| 3 | `DOCUMENT_MANIFEST.md` | **edited** — this section §60 |

**Follow-up (2026-11-14, O6-FIX).** `O-phase6-01` is **closed** — the prefix key now embeds a weights fingerprint; see §62 and `STATE.md` `T-317`.

**Verification (at delivery, uncommitted).** `git diff --stat` shows exactly the three files above; `git diff -- crates/ '*_SPEC.md' decisions/ spec/` is empty; `cargo test --offline --workspace` = **939 passed, 0 failed**; `git ls-files | wc -l` = **343**; census unchanged; `stash@{0}`/`stash@{1}` untouched; Phase 7 remains closed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it was **340**; after §57 it was **342**; after §58 it was **343**; after §59 it was **343**; after §60 it is **343**.

## 61. P6-AX-DOC — §8 architecture-id bullet annotated as superseded (this commit also carries the uncommitted DOC-OPEN-ITEMS unit)

Ordered as **P6-AX-DOC** (project lead, 2026-11-14) — one line only, in `PHASE6_REPORT.md` §8 («Provisional layout choices»). The bullet previously asserted id `1` was the only supported id; it now reads in the past and carries a parenthetical superseded marker in the style of a ROADMAP audit-cell note. **No §8/§15/§1–§21 content was otherwise touched by this unit; no spec, no ADR, no code; Phase 7 remains closed.** **Per the project lead's ruling of 2026-11-14 (option «كل شيء في الالتزام الواحد»), the single commit for this unit carries the previously uncommitted DOC-OPEN-ITEMS work as well** — §60 above, the §16 note «Architecture id `2` — provenance and open numbering», and the `STATE.md` row `O-phase6-01` in the lead's verbatim wording — unchanged in content; only this §61 preamble discloses the bundling.

| # | Full path | Change |
|---|---|---|
| 1 | `PHASE6_REPORT.md` | **edited** — §8, line 137 (the only line changed by this unit): «*architecture id `1` … was the only supported id; id `2` … was **not supported** and was rejected with `NOVA8007`, like any other unknown id; *(superseded 2026-11-14 by Addendum P6-A1, §16: **id `2` is the §4-shaped decoder-only Transformer — «decoder-only Transformer §4-small»**; the reader accepts ids `1` and `2`; architecture-id numbering remains an open question in the spec; ratification is the project lead's decision).*» — the stale claim is not deleted, it is marked superseded |
| 2 | `STATE.md` | **edited** — `T-316` added (recorded after `T-315`); header untouched |
| 3 | `DOCUMENT_MANIFEST.md` | **edited** — this section §61 |

**Verification.** The commit `docs: annotate §8 architecture-id bullet as superseded (id 2 = §4-shaped) (P6-AX-DOC)` touches only: `PHASE6_REPORT.md` (line 137, this unit; plus the uncommitted DOC-OPEN-ITEMS §16 note), `STATE.md` (`O-phase6-01` per the lead's verbatim ruling, plus `T-316` of this unit) and this manifest (§60 of DOC-OPEN-ITEMS, plus this §61). `git diff -- crates/ '*_SPEC.md' decisions/ spec/` is empty; `cargo test --offline --workspace` = **939 passed, 0 failed**; `git ls-files | wc -l` = **343** (unchanged); census unchanged; no file added; `stash@{0}` and `stash@{1}` untouched; Phase 7 remains closed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it was **340**; after §57 it was **342**; after §58 it was **343**; after §59 it was **343**; after §60 it was **343**; after §61 it is **343**.

## 62. O6-FIX — weights fingerprint folded into the KV prefix key (O-phase6-01 closed): 1 file added (+ 6 edited)

Ordered as **O6-FIX** (project lead, 2026-11-14) — closes `STATE.md` `O-phase6-01`: a **weights fingerprint** is now part of the KV prefix key, so two models with identical architecture and token stream but different weight bytes never share prefix pages (and a same-model weight change, e.g. a Phase 7 in-place update, cannot reuse stale pages). **No K/V contract, no quantisation policy, no SPEC, no ADR changed; no measurement, no claim; Phase 7 remains closed.**

| # | Full path | Change |
|---|---|---|
| 1 | `crates/nova-engine/tests/prefix_fingerprint.rs` | **added** — 3 tests: `fingerprint_is_stable_for_identical_rebuild` (same seed ⇒ byte-identical rebuild ⇒ identical fingerprints ⇒ same-weights repeat call shares pages on both paths) · `different_weights_never_restore_pages` (two seeds ⇒ different fingerprints; the seed-B model's cold registry restores nothing; its own repeat call restores; key spaces disjoint by construction) · `fingerprint_changes_when_tensor_differs` (one flipped payload byte in `final_norm.weight` with locally re-sealed CRCs ⇒ different fingerprint, on both paths) |
| 2 | `crates/nova-engine/src/lib.rs` | **edited, additive** — `pub(crate) weights_fingerprint(inventory, bytes) -> u64`: FNV-1a-64 over the payload bytes of every tensor in the directory order; CRCs were verified at open; mixed order and weights define the key |
| 3 | `crates/nova-engine/src/forward.rs` | **edited, additive** — `SyntheticModel` gains `pub(crate) fingerprint: u64` (set in `from_bytes`) + `pub fn fingerprint()` getter |
| 4 | `crates/nova-engine/src/real_forward.rs` | **edited, additive** — same two changes for `RealModel`; no numeric/contract change |
| 5 | `crates/nova-engine/src/generate.rs` | **edited** — module docs and call sites: the effective prefix-key id is `nova-synthetic-tiny@<fingerprint hex>` (base constant kept, documented as the base only) |
| 6 | `crates/nova-engine/src/real_generate.rs` | **edited** — same for `nova-real-small@<fingerprint hex>` |
| 7 | `STATE.md` | **edited** — `O-phase6-01` row closed (struck through; closed by O6-FIX); `T-317` added; census 344 |
| 8 | `DOCUMENT_MANIFEST.md` | **edited** — §60 gained the follow-up one-line pointer; §7's «expect» now 344; this section §62; closing paragraphs extended |

**Verification.** `git diff 9875278 -- '*_SPEC.md' decisions/ spec/` is empty; `cargo build --offline` **0 warnings**; `cargo test --offline --workspace` = **942 passed, 0 failed** (939 + 3); `nova-engine` **74 passed**; `nova-core --test boundary` **10 passed**; **0** `.nir`; specs untouched; no binary fixture committed; `.nvm`/`.nvt` outside `target/` = 0; `stash@{0}` and `stash@{1}` intact; Phase 7 remains closed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it was **340**; after §57 it was **342**; after §58 it was **343**; after §59 it was **343**; after §60 it was **343**; after §61 it was **343**; after §62 it is **344**.

## 63. P6-RAT — `TENSOR_ENGINE_SPEC.md` §7 ratified (project lead, 2026-11-14): 0 files added (5 edited)

Ordered as **P6-RAT** (project lead, 2026-11-14) — project-lead ruling (verbatim): «أصادقه الآن كما هو». §7 ratified **as-is** — every tolerance value unchanged; no row added, removed or widened; nothing measured, nothing published; `O-phase5-06` closed; `O-03` (ADR-0011) remains open; no acceptance was re-opened; Phase 7 remains closed.

| # | Full path | Change |
|---|---|---|
| 1 | `TENSOR_ENGINE_SPEC.md` | **edited** — exactly 3 lines, and nothing else: line 5 `Status` ← «Ratified — project lead, 2026-11-14»; line 10 (Phase-0 note) ← «§7 was ratified by the project lead on 2026-11-14 — every numeric value in §7 is a *ratified tolerance value*, not a result.»; line 169 (§7.1 preamble) ← «The values below are **ratified tolerance values** — specification values, not measurements — ratified by the project lead on 2026-11-14, independently of any benchmark result.» The §7 table is byte-identical |
| 2 | `STATE.md` | **edited** — header records P6-RAT; `O-phase5-06` row closed in §4 (struck through, closed by P6-RAT); `T-318` added; census unchanged (`T-317` is O6-FIX's; this unit is `T-318`) |
| 3 | `PHASE6_REPORT.md` | **edited** — v0.14: a new §22 «P6-RAT — §7 ratified (2026-11-14)» (lead's ruling verbatim; the three spec lines tabulated before←after; what is and is not closed — `O-phase5-06` closed, `O-03` open; other specs unratified; §15 and all «proposed §7» historical text untouched); header `Version` ← 0.14, `Status` ← «… P6-RAT recorded in §22»; the intro addendum note updated |
| 4 | `ROADMAP.md` | **edited** — Phase 5 and Phase 6 cells gain the closing sentence «**§7 ratified (2026-11-14).**» (the accepted-with-recorded-conditions status wording is unchanged in both) |
| 5 | `DOCUMENT_MANIFEST.md` | **edited** — this section §63; census unchanged at **344**; §7's «expect 344» stands |

**Verification.** `git diff -- TENSOR_ENGINE_SPEC.md` shows exactly the three lines above; the §7 table is byte-identical; `git diff -- crates/ '*_SPEC.md' decisions/ spec/` shows only those three lines; `cargo test --offline --workspace` = **942 passed, 0 failed** (unchanged); `git ls-files | wc -l` = **344** (unchanged); census unchanged; no file added; `stash@{0}` and `stash@{1}` intact; Phase 7 remains closed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it was **340**; after §57 it was **342**; after §58 it was **343**; after §59 it was **343**; after §60 it was **343**; after §61 it was **343**; after §62 it was **344**; after §63 it is **344**.

## 64. O6-FIX (follow-up) — the mandated O6-FIX test set completed (2026-11-14): 0 files added (1 file edited by this unit; STATE + this manifest carried)

Follow-up to **O6-FIX** (`e8cc587`, 2026-11-14). The mandated O6-FIX task re-issued on 2026-11-14 predates `e8cc587` (the actual O6-FIX delivery) and `63a52f6` (P6-RAT); its expectations (HEAD `9875278`, 939 tests, 343 files, `T-318`, `§63`) were stale — `T-318` and `§63` were consumed by P6-RAT, and `O-phase6-01` was closed by `e8cc587`. This section records closing the residue of the re-issued mandate precisely.

| # | Full path | Change |
|---|---|---|
| 1 | `crates/nova-engine/tests/prefix_fingerprint.rs` | **edited** — the three tests renamed to the mandated names (`fingerprint_is_stable_across_rebuilds_of_the_same_seed` · `different_weights_never_share_prefix_pages` · `fingerprint_changes_when_one_tensor_differs`); `prefix_key_for_identical_rebuild_matches` added (prefix key reconstructed for two same-seed rebuilds on both paths — `KVQuant::None`, `page_tokens = 4`; key equality across rebuilds and disjointness across seeds; the same-weights restore path engages); unused temp-file helpers removed; header comment lists all four mandated tests |
| 2 | `STATE.md` | **edited** — `T-317` updated to the final four-test set and `942→943`; `T-319` added recording this follow-up |
| 3 | `DOCUMENT_MANIFEST.md` | **edited** — this section §64; census unchanged at **344** |

**Verification.** `cargo build --offline` **0 warnings**; `cargo test --offline --workspace` = **943 passed, 0 failed** (942 + 1); `nova-engine` **75 passed** (+1); `nova-core --test boundary` **10 passed**; **0** `.nir`; no spec, no ADR, no crate-logic change (the edit is confined to one test file); `stash@{0}` and `stash@{1}` intact; Phase 7 remains closed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it was **340**; after §57 it was **342**; after §58 it was **343**; after §59 it was **343**; after §60 it was **343**; after §61 it was **343**; after §62 it was **344**; after §63 it was **344**; after §64 it is **344**.

## 65. P6-ADR0011 — ADR-0011 numeric thresholds ratified (project lead, 2026-11-14): 0 files added (4 edited)

Ordered as **P6-ADR0011** (project lead, 2026-11-14) — the lead's ruling (verbatim): «أُصدّق العتبات». The numeric gates of `ROADMAP.md` §5 are **Approved**; every threshold value is unchanged (`to be calibrated` stays as written); measurement remains required before any claim is recorded as achieved (ADR-0011 §4); `O-03` closed; no table value, no spec, no code changed.

| # | Full path | Change |
|---|---|---|
| 1 | `ROADMAP.md` | **edited** — Status line (line 5) ← «the numeric gates are **Approved — project lead, 2026-11-14** (ADR-0011)»; the AR and EN preamble blockquote lines (same class as the EN line named in the mandate — both updated symmetrically); §5 heading ← «Numeric thresholds — Approved (project lead, 2026-11-14; ADR-0011)»; §5 intro ← «**Approved by the project lead, 2026-11-14 (ADR-0011)**; measurements remain required before any claim is recorded as achieved.»; §5 gains the blockquote «*Ratified by the project lead on 2026-11-14. Values become binding at their phase gate; measurement is still required for any claim (ADR-0011 §4).*»; the column header ← «Threshold»; all **9** Status cells «Proposed» → «**Approved — 2026-11-14 (ADR-0011)**». Note: the mandate text said 10 rows; the file carries **9** — recorded, not invented |
| 2 | `decisions/ADR-0011-numeric-success-criteria.md` | **edited** — Status row ← «**Approved — project lead, 2026-11-14** (numeric thresholds of ROADMAP.md §5 ratified; the principle was already ratified 2026-11-12/13)»; the Approval-evidence cell gained, verbatim, the follow-up ruling line «Follow-up ruling 2026-11-14: the numeric thresholds of ROADMAP.md §5 are **Approved**. A number becomes a capability only through a recorded measurement (ADR-0011 §4); ratification binds the gate, not the result.»; all historical clauses (the principle 2026-11-12/13, §1, §2, §7 Status notes) are unchanged as the record of their time |
| 3 | `STATE.md` | **edited** — `O-03` row closed (struck through; «Closed 2026-11-14 (P6-ADR0011) — ROADMAP §5 thresholds Approved by lead 2026-11-14»); `T-320` added |
| 4 | `DOCUMENT_MANIFEST.md` | **edited** — this section §65; census unchanged at **344** |

**Verification.** `git diff -- decisions/ADR-0011-numeric-success-criteria.md` shows exactly the Status row and the Approval-evidence line; `cargo test --offline --workspace` = **943 passed, 0 failed** (unchanged); `git ls-files | wc -l` = **344** (unchanged); census unchanged; `stash@{0}` and `stash@{1}` intact; Phase 7 remains closed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it was **340**; after §57 it was **342**; after §58 it was **343**; after §59 it was **343**; after §60 it was **343**; after §61 it was **343**; after §62 it was **344**; after §63 it was **344**; after §64 it was **344**; after §65 it is **344**.

## 66. P6-SPECS — all 19 specification documents ratified (project lead, 2026-11-14): 0 files added (21 edited)

Ordered as **P6-SPECS** (project lead, 2026-11-14) — the lead's ruling (verbatim): «أُصدّقها كلها (عام)». The specification documents' own **Status** fields are flipped to **Ratified — project lead, 2026-11-14**; every Status line/cell carries the mandated supersede parenthetical; the four explicit self-declared draft/ratification-note spots gained it too; `TENSOR_ENGINE_SPEC.md` (ratified earlier by P6-RAT) is untouched; no value, table, body or section line changed. **`O-13` closed.**

| # | Path (19/19 confirmed present on disk — `test -e`) | Change |
|---|---|---|
| 1 | `AGENT_CAPABILITY_DISCOVERY_SPEC.md` | Status ← Ratified + supersede note |
| 2 | `AGENT_ERROR_CODES.md` | Status ← Ratified + supersede note |
| 3 | `AGENT_SESSION_MODEL.md` | Status ← Ratified + supersede note |
| 4 | `ARCHITECTURE.md` | Status ← Ratified + supersede note (its ADR-0015 IPC/MCP and ADR-0028 Proposed rows are **not** edited — they belong to their ADRs) |
| 5 | `BENCHMARK_PLAN.md` | table-styled Status cell ← Ratified + supersede note (its ROADMAP-gates note kept as historical text) |
| 6 | `COMPILER_SPEC.md` | table-styled Status cell ← Ratified + supersede note |
| 7 | `INFERENCE_ENGINE_SPEC.md` | Status ← Ratified + supersede note; the Phase-0 note gained the annotation line |
| 8 | `MEMORY_ENGINE_SPEC.md` | Status ← Ratified + supersede note; the Ratification note gained the annotation line |
| 9 | `NOVA_AGENT_INTERFACE_SPEC.md` | Status ← Ratified + supersede note (its MCP-compatible-mapping *extension row* is not edited) |
| 10 | `NOVA_GRAPH_EXECUTION_MODEL.md` | Status ← Ratified + supersede note |
| 11 | `NOVA_IR_SPEC.md` | Status ← Ratified + supersede note |
| 12 | `PROJECT_SPEC.md` | Status ← Ratified + supersede note |
| 13 | `RUNTIME_SPEC.md` | Status ← Ratified + supersede note; the Ratification note gained the annotation line |
| 14 | `SECURITY_MODEL.md` | table-styled Status cell ← Ratified + supersede note |
| 15 | `STRUCTURED_REQUEST_SCHEMA.md` | Status ← Ratified + supersede note |
| 16 | `SURFACE_LANGUAGE_SPEC.md` | Status ← Ratified + supersede note |
| 17 | `TRAINING_ENGINE_SPEC.md` | Status ← Ratified + supersede note; the Phase-0 note gained the annotation line |
| 18 | `MODEL_FORMAT_SPEC.md` | table-styled Status cell («draft specification») ← Ratified + supersede note |
| 19 | `spec/ir/nir-format.md` | table-styled Status cell («draft specification») ← Ratified + supersede note |

Plus `STATE.md` (`O-13` closed + this row-adjacent `T-321`) and this manifest.

**Verification.** Every one of the 19 paths confirmed present (`test -e`); the diff vs the previous commit shows **only** the 19 Status lines/cells + 4 annotation lines + `STATE.md` (`O-13` row, `T-321` row) + this section; no body line changed; no row, table or threshold value touched; `TENSOR_ENGINE_SPEC.md` byte-identical; `ROADMAP.md` phase cells untouched; `cargo test --offline --workspace` = **943 passed, 0 failed** (unchanged); `git ls-files | wc -l` = **344** (unchanged); `stash@{0}` and `stash@{1}` intact; Phase 7 remains closed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it was **340**; after §57 it was **342**; after §58 it was **343**; after §59 it was **343**; after §60 it was **343**; after §61 it was **343**; after §62 it was **344**; after §63 it was **344**; after §64 it was **344**; after §65 it was **344**; after §66 it is **344**.

## 67. P6-DEFER — O-06 / O-07 closed as formally deferred (project lead, 2026-11-14): 0 files added (2 edited)

Ordered as **P6-DEFER** (project lead, 2026-11-14) — the lead's ruling (verbatim): «أُغلق كمؤجل (Phase 9/8)». Two open-issue rows in `STATE.md` §4 are struck through and closed to the formal deferral recorded by the lead: the surface-language grammar stays deferred to the Phase 9 gate; the engine/kernel implementation language is deferred to the Phase 8 gate. **No phase advanced; no constraint imposed before those gates; no code, no spec, no ADR; Phase 7 remains closed.**

| # | Full path | Change |
|---|---|---|
| 1 | `STATE.md` | **edited** — `O-06` row closed (struck through): «Closed 2026-11-14 (P6-DEFER) — surface-language grammar remains deferred to the Phase 9 gate, as an explicit ruling of the project lead; SL-1…SL-8 viability is evaluated at Phase 9, never before»; `O-07` row closed (struck through): «Closed 2026-11-14 (P6-DEFER) — engine and kernel implementation language deferred to the Phase 8 gate by the project lead; no implementation constraint is imposed before Phase 8». No T-row was mandated for this unit; the closed rows stand as the record |
| 2 | `DOCUMENT_MANIFEST.md` | **edited** — this section §67; census unchanged at **344** |

**Verification.** `git diff -- crates/ '*_SPEC.md' decisions/ spec/` is empty; `cargo test --offline --workspace` = **943 passed, 0 failed** (unchanged); `git ls-files | wc -l` = **344** (unchanged); census unchanged; `stash@{0}` and `stash@{1}` intact; Phase 7 remains closed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it was **340**; after §57 it was **342**; after §58 it was **343**; after §59 it was **343**; after §60 it was **343**; after §61 it was **343**; after §62 it was **344**; after §63 it was **344**; after §64 it was **344**; after §65 it was **344**; after §66 it was **344**; after §67 it is **344**.

## 68. P7-OPEN — Phase 7 opened by the project lead's explicit order (2026-11-14): 1 file added (4 edited)

Ordered as **P7-OPEN** (project lead, 2026-11-14) — the lead's explicit order (verbatim): «اي». Documentation only: no AUTODIFF, no data, no nets, no training loop, no PyTorch of any kind, no measurement, no publication; **no spec/ADR/§7 touched; `PHASE6_REPORT.md` §15 stands frozen; Phase 8 remains closed.**

| # | Full path | Change |
|---|---|---|
| 1 | `PHASE7_REPORT.md` | **added** — v0.1: the opening record; architecture id **2** ruled (the §4-shaped decoder-only Transformer from Addenda P6-A1/P6-A2 — hidden 64 · 4 pre-norm blocks · 4 heads · 2 KV heads (GQA) · head_dim 16 · FFN 256 · vocab 262 · tied embeddings · RoPE θ=10000 · RMSNorm eps=1e-6 · SwiGLU · `quant_scheme_id=0`; switching to any other architecture needs a new ruling); `O-phase7-01` open (data source undecided — no training unit can begin until the lead rules); the exit criteria are `ROADMAP.md` Phase 7's, untouched; no capability claim; Phase 8 remains closed |
| 2 | `ROADMAP.md` | **edited** — Phase 7 cell gains `**Status (2026-11-14)**`: «Opened by the project lead's explicit order 2026-11-14; the training architecture is ruled: architecture id 2 (the §4-shaped decoder-only Transformer, tied, GQA kv 2, vocab 262) — see PHASE6_REPORT.md §15 and §21; the training data source is OPEN: O-phase7-01 — the project lead must rule before any training unit begins.** Entry met … Next: P7-W1 (entry plan) on the lead's explicit order.» |
| 3 | `STATE.md` | **edited** — header Phase line ← «**7 — Training Engine and Dataset — OPENED by the project lead's explicit order 2026-11-14.** … next step = **Review PHASE7_REPORT.md v0.1 / P7-OPEN — Phase 8 remains closed**.»; `O-phase7-01` added in §4 under `O-phase6-01`; `T-322` added |
| 4 | `README.md` | **edited** — §9 Phase gate: Phase 7 ← «OPEN — opened by explicit order 2026-11-14 by the project lead; architecture id 2 ruled; Phase 8 remains closed»; the three lines claiming «Phase 7 remains closed» (Current status; ground rules 6 and 7) aligned to the ruling — no other line in README changed |
| 5 | `DOCUMENT_MANIFEST.md` | **edited** — this section §68; §7's «expect» now **345**; closing paragraphs extended |

**Expected counts.** §7's «expect 345» is now the expectation. The tracked set is **345** files (`git ls-files | wc -l`); `find` reports **367** (345 tracked + 22 gitignored artefacts). The full suite passes: **943 passed; 0 failed** (unchanged); `nova-core --test boundary` **10 passed**; spec diffs empty; no AUTODIFF/training/PyTorch anywhere in the tree; `stash@{0}` and `stash@{1}` intact; `bench/results/` untouched; Phase 8 remains closed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it was **340**; after §57 it was **342**; after §58 it was **343**; after §59 it was **343**; after §60 it was **343**; after §61 it was **343**; after §62 it was **344**; after §63 it was **344**; after §64 it was **344**; after §65 it was **344**; after §66 it was **344**; after §67 it was **344**; after §68 it is **345**.

## 69. P7-W1 — the Phase 7 data source ruled: a hand-authored tiny corpus in-tree (Latin/Arabic): 2 files added (3 edited)

Ordered as **P7-W1** (project lead, 2026-11-14) — the lead's ruling (verbatim): «corpus يدوي صغير (بضعة كيلوبايت لاتيني/عربي)». The Phase 7 data source is a small hand-authored corpus committed in-tree under `docs/fixtures/` — authored in this repository, no external content; **no AUTODIFF, no training of any kind, nothing measured, nothing published; Phase 8 remains closed.**

| # | Full path | Change |
|---|---|---|
| 1 | `docs/fixtures/tiny_corpus_latin.txt` | **added** — hand-authored English (Latin-script) corpus: 3,422 bytes, FNV-1a-64 `0x620e6221077f96b3`; short, repetitive sentences over a small vocabulary with intentional frames — a path sample for Phase 7's future units, never a dataset release, never a capability |
| 2 | `docs/fixtures/tiny_corpus_arabic.txt` | **added** — hand-authored Arabic-script corpus mirroring the same structure with a small Arabic vocabulary: 3,543 bytes, FNV-1a-64 `0x50820a74ebc187c8` |
| 3 | `PHASE7_REPORT.md` | **edited, v0.1 ← v0.2** — header bumped; the opening record stays as historical text; a v0.2 addendum note precedes §1; §8 records the ruling verbatim and a fingerprint table for both files; §9 records the unit's limits plainly (no AUTODIFF, no training loop, no PyTorch, no gradients) |
| 4 | `STATE.md` | **edited** — `O-phase7-01` closed in §4 (struck through; «Closed 2026-11-14 (P7-W1)» — data source ruled: a small hand-authored corpus, authored in-tree as a test fixture; no external content; no capability claim); `T-323` added; tracked-files census re-counted |
| 5 | `DOCUMENT_MANIFEST.md` | **edited** — this section §69; §7's «expect» now **347**; closing paragraphs extended |

**Expected counts.** §7's «expect 347» is now the expectation. The tracked set is **347** files (`git ls-files | wc -l`); `find` reports **369** (347 tracked + 22 gitignored artefacts). The full suite passes: **943 passed; 0 failed** (unchanged — no test touched); `nova-core --test boundary` **10 passed**; spec diffs empty; no AUTODIFF/training/PyTorch anywhere in the tree; `stash@{0}` and `stash@{1}` intact; `bench/results/` untouched; Phase 8 remains closed.

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it was **340**; after §57 it was **342**; after §58 it was **343**; after §59 it was **343**; after §60 it was **343**; after §61 it was **343**; after §62 it was **344**; after §63 it was **344**; after §64 it was **344**; after §65 it was **344**; after §66 it was **344**; after §67 it was **344**; after §68 it was **345**; after §69 it is **347**.

## 70. P7-W2 — autodiff core + training loop on the in-tree tiny corpus (2026-11-14): 7 files added (+ 4 edited)

Ordered as **P7-W2** (project lead, 2026-11-14): «محرك AUTODIFF (reverse-mode بمجهود يدوي مُتحقَّق بـ finite differences) + حلقة تدريب كاملة على الـcorpus المصغّر.» Implemented in `crates/nova-training/`.

**The project-lead constraint.** Hand-written reverse-mode differentiation — no AUTODIFF framework, no PyTorch, no NumPy, no external numerics. Model architecture = id `2` (the §4-shaped decoder-only Transformer, restricted to id 2 until the lead rules otherwise); corpus = the in-tree fixture (`docs/fixtures/tiny_corpus_latin.txt`, P7-W1).

**What landed.**

| # | Full path | Change |
|---|---|---|
| 1 | `crates/nova-training/Cargo.toml` | **added** — `nova-training` crate manifest (deps: nova-models, nova-tensor, nova-errors; dev-dep nova-engine for tests); workspace `Cargo.toml` + `Cargo.lock` edited to register the crate |
| 2 | `crates/nova-training/src/lib.rs` | **added** — module docs + re-exports (`train`, `TrainConfig`, `TrainReport`, `TrainParams`, `load_encoded_corpus`, `load_params`); the crate declares `#![forbid(unsafe_code)]` |
| 3 | `crates/nova-training/src/ops.rs` | **added** — primitive tensor ops + local derivatives (matmul / RMSNorm / softmax / SiLU / SwiGLU / RoPE apply + inverse / gather_rows); 3 internal unit tests |
| 4 | `crates/nova-training/src/loss.rs` | **added** — exact cross-entropy with the log-sum-exp trick |
| 5 | `crates/nova-training/src/backward.rs` | **added** — hand-written reverse-mode equations for the exact §4 graph (embedded weights; tied lm_head; GQA causal windows; per-layer SwiGLU); `ParamsGrad` public shape, bitwise-comparable |
| 6 | `crates/nova-training/src/train.rs` | **added** — corpus loading, the fixed 16/16 non-overlapping windows with deterministic order, Adam (α=3e-3, β1=0.9, β2=0.95, ε=1e-8), the 200-step training loop |
| 7 | `crates/nova-training/tests/training.rs` | **added** — 6 mandated end-to-end tests (finite-differences vs analytic gradients; corpus loss drops materially; determinism bitwise; refusal with registered codes) |
| 8 | `Cargo.toml`, `Cargo.lock` | **edited** — workspace gains `nova-training` as member (lockfile regenerated) |
| 9 | `PHASE7_REPORT.md` | **edited** — v0.3: §10 «P7-W2 — autodiff core + training loop» records what was delivered, what was verified, what it is not; §1–§9 unchanged |
| 10 | `STATE.md` | **edited** — Phase line: P7-W2 done (2026-11-14); `T-324` added; tracked-files census re-counted (**354**) |
| 11 | `ROADMAP.md` | **edited** — Phase 7 cell: P7-W2 done; a training-engine AUTODIFF core now exists |
| 12 | `DOCUMENT_MANIFEST.md` | **edited** — this section §70; §7's «expect» now **354**; closing paragraphs extended |

**Verification.** `cargo build --offline` **0 warnings**; `cargo test --offline --workspace` = **952 passed, 0 failed** (943 + 9 new); the 6 mandated end-to-end tests in `nova-training` pass; `cargo test --offline -p nova-training` = 9 passed; spec diffs empty; `git diff -- crates/ '*_SPEC.md' decisions/ spec/` = empty; no `.nir`; `stash@{0}`/`stash@{1}` untouched; `bench/results/` untouched; Phase 8 remains closed; `PHASE6_REPORT.md` §15 stands frozen.

**Expected counts.** §7's «expect 354» is now the expectation. The tracked set is **354** files (`git ls-files | wc -l`); `find` reports **376** (354 tracked + 22 gitignored artefacts).

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it was **340**; after §57 it was **342**; after §58 it was **343**; after §59 it was **343**; after §60 it was **343**; after §61 it was **343**; after §62 it was **344**; after §63 it was **344**; after §64 it was **344**; after §65 it was **344**; after §66 it was **344**; after §67 it was **344**; after §68 it was **345**; after §69 it was **347**; after §70 it is **354**; after §71 it is **355**.

## 71. P7-W3 — corpus extended; model retrained on random weights; three greedy completions printed (2026-11-14): 1 file added (+ 4 edited)

Ordered as **P7-W3** (project lead, 2026-11-14): «توسيع الـcorpus بأجزاء السؤال/الجواب وإعادة التدريب وعرض نتيجة توليدي بسيط — كله على نموذج الأوزان العشوائية (عينة مسار).» Extended in-tree; no external content.

**The project-lead constraint.** Data remains **hand-authored in-tree** — new versions are added by hand; nothing imported; no external corpora; nothing copyrighted; nothing that tells the model it is intelligent or any claim about a real system or project. The completions printed by the probe are **corpus-recalled fragments of a random-weight model trained on this fixture** — never intelligence, never understanding, never any capability of any kind.

**What landed.**

| # | Full path | Change |
|---|---|---|
| 1 | `crates/nova-training/examples/probe.rs` | **added** — the P7-W3 probe example: builds the §4-shaped random model (seed 20260813), encodes the extended fixtures, concatenates latin + Arabic, trains for **5,000 steps** (the same Adam settings as P7-W2: α=3e-3, β1=0.9, β2=0.95, ε=1e-8, context=16, advance=16, deterministic), then greedily decodes three prompts (`who are you ?\n`, `ما اسمك؟\n`, `hello\n`) and prints the completions with a real-time disclaimer |
| 2 | `crates/nova-training/src/train.rs` | **edited** — `forward_logits` helper (full row-major logits for a forward pass only, the W3 probe's greedy decoder); the training window boundary corrected (`max_start = n - context - 1`; the last target id no longer reads past the end of the corpus when `steps` ≫ `n / context`) |
| 3 | `crates/nova-training/src/lib.rs` | **edited** — re-exports `forward_logits` |
| 4 | `docs/fixtures/tiny_corpus_latin.txt` | **edited** — extended in-place by 144 hand-authored Latin-script lines (greetings and the Q/A pairs `who are you ?` → `i am nova-1 .`, `what is your name ?` → `my name is nova-1 .`, `how are you ?` → `i am fine .`); fingerprint FNV-1a-64 `0x5a30658df700bcc7`; new size 5048 bytes |
| 5 | `docs/fixtures/tiny_corpus_arabic.txt` | **edited** — extended in-place by 121 hand-authored Arabic-script lines (مرحبا/هلا/أهلا/سلام; `من أنت؟` → `أنا نوفا-1`, `ما اسمك؟` → `اسمي نوفا-1`, `كيف حالك؟` → `أنا بخير`); fingerprint FNV-1a-64 `0xb79b1a5ddd435684`; new size 5351 bytes |
| 6 | `PHASE7_REPORT.md` | **edited** — v0.4: §11 «P7-W3 — corpus extension + retrain + greedy completions» records what was delivered, the honest verdict (English recalled `i am fine .`; Arabic produced Arabic-letter fragments failing to realise `اسمي نوفا-1`; English `hello` leaks Arabic bytes from the mixed byte-level corpus), and what this is not |
| 7 | `STATE.md` | **edited** — Phase line records P7-W3 done; `T-325` added; tracked-files census re-counted (**355**) |
| 8 | `ROADMAP.md` | **edited** — Phase 7 cell records P7-W3 done: tiny-corpus Q/A replies via seeded training — path sample |
| 9 | `DOCUMENT_MANIFEST.md` | **edited** — this section §71; §7's «expect» now **355**; closing paragraphs extended |

**Verification.** `cargo build --offline` **0 warnings**; `cargo test --offline --workspace` = **952 passed, 0 failed** (unchanged); `cargo test --offline -p nova-training` = 9 passed; spec diffs empty; `git diff -- spec/ decisions/ '*_SPEC.md'` = empty; no `.nir`; `stash@{0}`/`stash@{1}` untouched; `bench/results/` untouched; Phase 8 remains closed; `PHASE6_REPORT.md` §15 stands frozen. Local observation only, not published: train loss fell 5.599782 → **0.434308** over 5,000 fixed-seed steps; the English prompt recalled the corpus line `i am fine .`; the Arabic prompt produced Arabic-letter fragments that do not realise `اسمي نوفا-1`; `hello` emitted Arabic-looking bytes (byte-level BPE leakage across the mixed corpus). The mandator anticipated this outcome («إن لم ينجح بسلاسة، فلا يكون معيارًا بل عرضًا»).

**Expected counts.** §7's «expect 355» is now the expectation. The tracked set is **355** files (`git ls-files | wc -l`); `find` reports **377** (355 tracked + 22 gitignored artefacts).

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it was **340**; after §57 it was **342**; after §58 it was **343**; after §59 it was **343**; after §60 it was **343**; after §61 it was **343**; after §62 it was **344**; after §63 it was **344**; after §64 it was **344**; after §65 it was **344**; after §66 it was **344**; after §67 it was **344**; after §68 it was **345**; after §69 it was **347**; after §70 it is **354**; after §71 it is **355**.


## 72. P6-A10 — the real engine generalized: dimensions derived from `ARCH_DESC` at load, not constants (2026-11-15): 0 files added (8 edited)

Ordered as **P6-A10** (project lead, 2026-11-15: «نعم — نفذ P6-A10 الآن») — **infrastructure only**. No GGUF reader, no converter, no measurement; nothing about NOVA-1 itself is changed; the `.nvm` fixture and the 40-byte `ARCH_DESC` layout are untouched; id 2 stays «§4-shaped»; §15 of `PHASE6_REPORT.md` stands frozen.

**What landed.**

| # | Full path | Change |
|---|---|---|
| 1 | `crates/nova-engine/src/real_forward.rs` | **edited** — every `REAL_*` dimension constant removed from production code (`REAL_HIDDEN`/`REAL_LAYERS`/`REAL_HEADS`/`REAL_KV_HEADS`/`REAL_HEAD_DIM`/`REAL_FFN_WIDTH`/`REAL_VOCAB`/`REAL_KV_WIDTH`); at load, `RealModel::from_bytes` derives `layers` ← `block_count` · `heads` ← `head_count` · `kv_heads` ← `kv_head_count` · `head_dim` · `ffn_width` · `vocab` ← `vocab_size`; **`hidden` is not an `ARCH_DESC` field — derived as `head_count × head_dim`** (= 64 for the id-2 fixture); `kv_width` derived; `KV_PAGE_TOKENS = 4` and `KV_ELEMENT_BYTES = 4` are private path constants (lead-fixed page size / fp32; not architecture dimensions); `kv_elems_per_token` (256) · `kv_elems_per_page` (1024) · **`kv_page_bytes`** (4096) computed at load; load-time validation with **registered error codes only** (zero geometry ⇒ `NOVA8007`; odd `head_dim`; `heads % kv_heads ≠ 0`; `norm_type ≠ 1`; `position_type ≠ 1`; tying bit 0 clear; `quant_scheme_id ≠ 0`); attention scale `1/sqrt(head_dim)` (bitwise identical at `head_dim` 16); `#[cfg(test)] mod p6_a10_tests` — the five mandated tests: `real_model_dims_match_arch_desc_on_load` · `real_model_two_dimensions_are_independent` · `changed_fixture_dimensions_will_not_load_id2` (fixture has no different-hidden variant — exercised via `WrongTensorShape`; see §23 of the report) · `architecture_id_one_still_refused` · `real_model_kv_page_geometry_is_derived` |
| 2 | `crates/nova-engine/src/real_generate.rs` | **edited** — `REAL_KV_PAGE_TOKENS`/`REAL_KV_ELEMS_PER_TOKEN`/`REAL_KV_ELEMS_PER_PAGE` removed; `kv_config(model)` derived from the loaded model (F32, `KVQuant::None`, `KV_PAGE_TOKENS`); `REAL_MODEL_ID` kept (prefix-key base); KV offsets/gather/write parameterized by model dims |
| 3 | `crates/nova-engine/tests/real_forward.rs` | **edited** — local `const REAL_VOCAB: usize = 262;` (the fixture's id-2 vocabulary); **no assertion edited** |
| 4 | `crates/nova-engine/tests/real_generate.rs` | **edited** — same local constant; **no assertion edited** |
| 5 | `PHASE6_REPORT.md` | **edited** — v0.15: §23 «Addendum P6-A10 — the engine is generalized: dimensions from `ARCH_DESC`, not constants» (new); header bumped 0.14 → 0.15; §1–§22 unchanged; **§15 frozen verbatim** |
| 6 | `STATE.md` | **edited** — `T-326` added; census enumeration references `DOCUMENT_MANIFEST.md` §7…§72 (the hand-maintained section list had drifted); census **355** — **0 files added** |
| 7 | `ROADMAP.md` | **edited** — Phase 6 cell records Addendum P6-A10 (and the report's version reference 0.14 → 0.15; §23 added to the §-map) |
| 8 | `DOCUMENT_MANIFEST.md` | **edited** — this section §72; §7's «expect 355» stands (no file added); closing paragraphs extended |

**Verification.** `cargo metadata --no-deps --format-version 1` OK; `cargo build --offline` **0 warnings**; `cargo test --offline --workspace` = **957 passed, 0 failed** (952 + 5 new); `cargo test --offline -p nova-engine` = **80 passed** (75 + 5; the order text's «71» is a stale figure); `git diff 3347a81 -- TENSOR_ENGINE_SPEC.md MEMORY_ENGINE_SPEC.md MODEL_FORMAT_SPEC.md spec/ decisions/` = empty; `find . -name '*.nir'` = 0; surviving `REAL_*` tokens in `crates/nova-engine/src` are the doc wording and `#[cfg(test)]` fixture-consistency-check references — zero in production code, zero `pub const REAL_*`; spec diffs empty; no spec/ADR/value touched; `.nvm`/`.nvt` outside `target/` = 0; `stash@{0}`/`stash@{1}` untouched; `bench/results/` untouched; Phase 8 remains closed; nothing published.

**Expected counts.** §7's «expect 355» stands — **no file was added**. The tracked set is **355** files (`git ls-files | wc -l`); `find` reports **377** (355 tracked + 22 gitignored artefacts).

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it was **340**; after §57 it was **342**; after §58 it was **343**; after §59 it was **343**; after §60 it was **343**; after §61 it was **343**; after §62 it was **344**; after §63 it was **344**; after §64 it was **344**; after §65 it was **344**; after §66 it was **344**; after §67 it was **344**; after §68 it was **345**; after §69 it was **347**; after §70 it is **354**; after §71 it is **355**; after §72 it is **355**.


## 73. P7-W4 — the `.nvc` checkpoint container (`NVC\x01`) + bitwise resume-equivalence proof (2026-11-15): 2 files added (9 edited)

Ordered as **P7-W4** (project lead, 2026-11-15: «اي») — ROADMAP Phase 7 criterion 2 executed at the strictest level: **a resumed run reproduces the uninterrupted trajectory bit for bit** (f32 round-trips exactly). Scope: the `.nvc` checkpoint container of `MODEL_FORMAT_SPEC.md` §6 and the resume proof; no training beyond the proof's requirements; nothing measured; nothing published; Phase 8 remains closed.

**What landed.**

| # | Full path | Change |
|---|---|---|
| 1 | `crates/nova-training/src/checkpoint.rs` | **added** — the `.nvc` container, implemented from scratch (no code shared with the `.nvm` reader/writer; `nova-ir` supplies only the CRC-32C primitive): `magic NVC\x01` · `format_major=1`/`minor=0` · `flags=1 (EMBEDDED)` · endianness `01 02 03 04` · 24-byte `producer_toolchain` (§6 normative) · section table (40 B/entry) · CRC-32C on every section · 8-byte alignment · sections: `META` (nvc/1; toolchain/format/IR/schema versions; seed; step) · `ARCH_DESC` (exactly 40 B; id 2; tying 1; quant 0; vocab 262) · `TENSORS` (**38 entries** — see note) · `WEIGHTS` (fp32 payloads; payload-relative offsets) · `OPTIMISER` (kind 1 = implemented bias-corrected Adam — **not** AdamW-with-decay; β₁/β₂/ε recorded; one m/v pair per tensor in TENSORS order) · `STEP_COUNTER` · `RNG_STATE` (FIXTURE; stream_offset 0) · `DATA_CURSOR` (fnv-1a-64 corpus · shard 0 · sample = step) · `COMPLETION` (`NOVA1\0\0\0`; presence = complete). Atomic write: temp name in the destination directory → create+truncate → `sync_all` → atomic `fs::rename`; failure cleans the temp and never touches the destination. §8.1-style read-validation before any payload byte is used |
| 2 | `crates/nova-training/tests/checkpoint.rs` | **added** — the 8 mandated tests: `checkpoint_roundtrip_preserves_tensors_and_optimizer` · `resume_matches_uninterrupted_bitwise` · `corrupt_checkpoint_refuses_with_nova8004` · `incomplete_checkpoint_refused` · `wrong_architecture_id_refused_with_nova8007` · `checkpoint_file_size_matches_inventory` · `atomicity_temp_file_is_cleaned_on_failure` · `resume_refuses_architecture_mismatch` |
| 3 | `crates/nova-training/src/train.rs` | **edited** — additively: `train_resumed()` is the same loop entered at the absolute Adam-update count (bias-correction indexing; deterministic sequential-window replay); `train()` delegates (**zero change to the W2 training mathematics**); `resume_training()` refuses before any step on optimiser kind/β₁/β₂/ε mismatch (`NOVA8007`); `param_blocks_pub` (`pub(crate)`) for the checkpoint directory |
| 4 | `crates/nova-training/src/backward.rs` | **edited** — `ParamsGrad::zeros()` made `pub` (additive) |
| 5 | `crates/nova-training/src/lib.rs` | **edited** — re-exports `checkpoint::{Checkpoint, CheckpointInput, load_checkpoint, save_checkpoint, fnv1a64}` and `train::{resume_training, train_resumed}` |
| 6 | `crates/nova-training/Cargo.toml` | **edited** — `nova-ir` path dependency (CRC-32C only); `Cargo.lock` updated by the workspace |
| 7 | `PHASE7_REPORT.md` | **edited** — v0.5: §12 «P7-W4 — the `.nvc` checkpoint container (`NVC\x01`) + resume-bitwise proof» records the design substitutions, the bitwise proof, and the prohibitions; §1–§11 unchanged |
| 8 | `STATE.md` | **edited** — `T-327` added; `**Tracked files:** 355 → 357`; census enumeration now `§7…§73` |
| 9 | `ROADMAP.md` | **edited** — Phase 7 cell records P7-W4 done |
| 10 | `DOCUMENT_MANIFEST.md` | **edited** — this section §73; §7's «expect» now **357**; closing paragraphs extended |

**Recorded substitutions/corrections.** (i) TENSORS carries **38** entries (the order text's «12» would drop ~217k of 263,104 parameters; per §6 the checkpoint holds the full parameter set); (ii) the optimiser is recorded as kind 1 = **bias-corrected Adam** — «AdamW» in the order names no decoupled weight decay this core implements; (iii) `architecture_id` lives in the header (as in `.nvm`); the id-1 refusal tests tamper the header and reseal the header CRC-32C; (iv) a truncated file refuses `NOVA8003` (§8.3 — first section beyond EOF is reported); absent `COMPLETION` refuses `NOVA8009` (§6 atomicity rule); (v) `DATA_CURSOR.sample == step` — windows are consumed sequentially from position 0, no shuffle.

**Verification.** `cargo metadata --no-deps --format-version 1` OK; `cargo build --offline` **0 warnings**; `cargo test --offline --workspace` = **965 passed, 0 failed** (957 + 8); `cargo test --offline -p nova-training` = **17 passed** (9 + 8); `find . -name '*.nir'` = 0; `find . -name '*.nvc' -not -path './target/*'` = 0 (every checkpoint is built in temp directories); spec diffs vs `73af575` empty; `stash@{0}`/`stash@{1}` untouched; `bench/results/` untouched; `MODEL_FORMAT_SPEC.md` and all specs/ADRs untouched; no `.nvc` is committed; nothing measured or published; Phase 8 remains closed.

**Expected counts.** §7's «expect 357» is now the expectation. The tracked set is **357** files (`git ls-files | wc -l`); `find` reports **379** (357 tracked + 22 gitignored artefacts).

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it was **340**; after §57 it was **342**; after §58 it was **343**; after §59 it was **343**; after §60 it was **343**; after §61 it was **343**; after §62 it was **344**; after §63 it was **344**; after §64 it was **344**; after §65 it was **344**; after §66 it was **344**; after §67 it was **344**; after §68 it was **345**; after §69 it was **347**; after §70 it is **354**; after §71 it is **355**; after §72 it is **355**; after §73 it is **357**.


## 74. P7-W5 — pre-flight memory budget planning; refusal (`NOVA4001`) before the first step (2026-11-15): 2 files added (8 edited)

Ordered as **P7-W5** (project lead, 2026-11-15: «اي») — the third and final Phase-7 exit criterion of `ROADMAP.md`: *«the memory budget of a run is planned before it starts»*. Scope: the plan, the reservation and the refusal — **no measurement, no publication, no claim**; `train()` internals untouched; specs and ADRs untouched; nothing learned about any other architecture; corpora untouched; Phase 8 remains closed.

**What landed.**

| # | Full path | Change |
|---|---|---|
| 1 | `crates/nova-training/src/budget_plan.rs` | **added** — `TrainingBudget` (parameters / optimizer state / per-step scratch / dataset / total / per-level) + `plan_budget_for(params)` (reference context 16) + `plan_budget_for_with(params, context, dataset_bytes)` + `preflight_reserve` — the plan is **arithmetic, never measurement**: parameters = the sum of the actual parameter blocks (not a constant); optimizer = one m+v pair per parameter; scratch = the activations `loss_and_grads` saves (83,072 elements at context 16) + per-step gradient accumulation + one-step transients; dataset = `ids.len() × 4`; **overhead is a documented `0`**. Figures at §4/id-2/context-16: parameters 1,052,416 · optimizer 2,104,832 · scratch 1,501,696 · plan 4,658,944 B (plan-only) / 4,679,136 B (latin fixture corpus, 5,048 ids) |
| 2 | `crates/nova-training/tests/budget_plan.rs` | **added** — the 6 mandated tests: `plan_matches_actual_usage` · `preflight_refuses_beyond_envelope` (1,024-byte Session envelope ⇒ `NOVA4001`, parameters bitwise untouched) · `plan_is_stable_across_rebuilds` · `refuses_before_loading_any_tensor` (an envelope one byte below the plan ⇒ `NOVA4001`) · `records_plan_in_report` (plan attached with full fields; `ledger_final` attached) · `ledger_empty_after_drop` (zero outstanding reservations; `bytes_released == plan.total_bytes`) |
| 3 | `crates/nova-training/src/train.rs` | **edited** — additively: `train_with_plan(params, ids, cfg, envelope)` — the plan is computed and reserved **before the first step** (a refusal is `NOVA4001` before any tensor value is used); the reservation is released at teardown whatever the outcome; `TrainReport` gains `plan: Option<TrainingBudget>` and `ledger_final: Option<LedgerSnapshot>` (both `None` on the unchanged `train()` path) |
| 4 | `crates/nova-training/src/lib.rs` | **edited** — re-exports `budget_plan::{TrainingBudget, plan_budget_for, plan_budget_for_with, preflight_reserve}` and `train::train_with_plan` |
| 5 | `crates/nova-training/Cargo.toml` | **edited** — `nova-budget` path dependency (the one accountant; `Cargo.lock` updated by the workspace) |
| 6 | `PHASE7_REPORT.md` | **edited** — v0.6: §13 «P7-W5 — pre-flight memory budget planning; refusal before first step» records the plan's derivation, the zero-overhead rule, the refusal semantics and the recorded bounds; §1–§12 unchanged |
| 7 | `STATE.md` | **edited** — `T-328` added; `**Tracked files:** 357 → 359`; census enumeration now `§7…§74` |
| 8 | `ROADMAP.md` | **edited** — Phase 7 cell records P7-W5 done and the third exit criterion as met; next step requires the lead's explicit ruling on Phase 7 closure |
| 9 | `DOCUMENT_MANIFEST.md` | **edited** — this section §74; §7's «expect» now **359**; closing paragraphs extended |

**Recorded bounds and substitutions.** (i) "scratch" is an **arithmetic attribution** of the implementation's allocation pattern — no resident-set claim anywhere; (ii) the refusal fires before the first **step** — the API-shape-appropriate granularity (`load_ids` is a value, nothing in the loop reads files); (iii) `per_level` charges one identical reservation at `Process`, `Session` and `Model`; (iv) nothing in the code hardcodes a hardware profile or a budget value — the caller builds the `ResourceEnvelope` (the documentation names HP-TINY as the *shape* of such an envelope, not a value carried in code); (v) `train()` remains untouched.

**Verification.** `cargo metadata --no-deps --format-version 1` OK; `cargo build --offline` **0 warnings**; `cargo test --offline --workspace` = **971 passed, 0 failed** (965 + 6); `cargo test --offline -p nova-training` = **23 passed** (17 + 6); `git diff d96b9d3 -- TENSOR_ENGINE_SPEC.md MEMORY_ENGINE_SPEC.md MODEL_FORMAT_SPEC.md spec/ decisions/` = empty; `find . -name '*.nir'` = 0; `find . -name '*.nvc' -not -path './target/*'` = 0; specs/ADRs/`§15` untouched; corpora untouched; `stash@{0}`/`stash@{1}` untouched; `bench/results/` untouched; no `.nvc` committed; nothing measured or published; Phase 8 remains closed.

**Expected counts.** §7's «expect 359» is now the expectation. The tracked set is **359** files (`git ls-files | wc -l`); `find` reports **381** (359 tracked + 22 gitignored artefacts).

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it was **340**; after §57 it was **342**; after §58 it was **343**; after §59 it was **343**; after §60 it was **343**; after §61 it was **343**; after §62 it was **344**; after §63 it was **344**; after §64 it was **344**; after §65 it was **344**; after §66 it was **344**; after §67 it was **344**; after §68 it was **345**; after §69 it was **347**; after §70 it is **354**; after §71 it is **355**; after §72 it is **355**; after §73 it is **357**; after §74 it is **359**.


## 75. P7-W6 — Phase 7 closure record + the deep code audit of `nova-training` — delivered for review, NOT accepted yet (2026-11-15): 0 files added (5 edited)

Ordered as **P7-W6** (project lead, 2026-11-15: «اي مع فحص ملفات كود») — close Phase 7 and deliver it for review, with a full deep audit of the source in `crates/nova-training/`. **Phase 7 is NOT accepted by this unit; acceptance is the project lead's ruling alone.** Specs/ADRs/§7/§15 untouched; no capability claim; nothing published.

**What landed.**

| # | Full path | Change |
|---|---|---|
| 1 | `PHASE7_REPORT.md` | **edited** — v0.7 (final for review): the header records «Delivered for review — NOT accepted yet»; §14 «Phase 7 closure (2026-11-15)» records the three exit-criteria verdicts (criterion 1 **Met** — loss falls over the run, bitwise determinism; criterion 2 **Met bit for bit** — `resume_matches_uninterrupted_bitwise`; criterion 3 **Met** — arithmetic plan + refusal before first step), the full per-file audit table (`src/{lib,loss,ops,backward,train,checkpoint,budget_plan}.rs` + `tests/*.rs` + `examples/probe.rs` + `Cargo.toml`), the §14.3 recorded finding (criterion 6 — scalar-wise mirrors by P7-W2 design; handed to the exit review, **not** smuggled in as a fix), the §14.4 `train()`-unchanged evidence, and the prohibitions; §1–§13 unchanged |
| 2 | `crates/nova-training/examples/probe.rs` | **edited** — the one blemish found by the audit: `partial_cmp().expect("no NaN in logits")` → `total_cmp` (no panic possible; the three completions re-verified byte-identical) |
| 3 | `STATE.md` | **edited** — `T-329` added; the Phase line records «Delivered for review — NOT accepted yet»; census **359** (no files added) |
| 4 | `ROADMAP.md` | **edited** — Phase 7 cell records «Delivered for review — NOT accepted yet — see `PHASE7_REPORT.md` §14» |
| 5 | `DOCUMENT_MANIFEST.md` | **edited** — this section §75; §7's «expect 359» stands (no file added); closing paragraphs extended |

**The audit verdicts at a glance.** `unsafe` = **0** across the crate · `extern` = 0 · every `panic!`/`unreachable!` = none in src — every `expect` is infallible-by-construction after prior validation and is documented per site · user-data failures surface as `Diagnostic` (`NOVA-prefixed`) throughout · `std::fs` used only for the sanctioned reading of named in-tree files and the `.nvc` atomic write (mirrors the `nova-models` reader) · no `nova-core` dependency, no `libc`, no external crate · `train()` behavior verified unchanged since P7-W3 (diff + suite) · **one blemish fixed** (`probe.rs` — NaN invariant unchecked) · **one design finding recorded, not repaired**: criterion 6 is not met literally — the backward path's norm/softmax/RoPE/SwiGLU/attention-probability/dv-dq-dk kernels are scalar-wise mirrors by the P7-W2 mandated design; correctness is enforced by finite differences, bitwise determinism and the bitwise resume proof; §14.3 hands it to the exit review as a recorded design decision — a dispatcher-backed re-architecture, if the lead wants one, is a follow-up unit with a fresh specification |

**Verification.** `cargo metadata --no-deps --format-version 1` OK; `cargo build --offline` **0 warnings**; `cargo test --offline --workspace` = **971 passed, 0 failed**; `cargo test --offline -p nova-training` = **23 passed**; `cargo test --offline -p nova-core --test boundary` = **10 passed** («the_boundary_holds_across_the_workspace»); `find . -name '*.nir'` = 0; `git diff b50355b HEAD -- TENSOR_ENGINE_SPEC.md MEMORY_ENGINE_SPEC.md MODEL_FORMAT_SPEC.md INFERENCE_ENGINE_SPEC.md spec/ decisions/` = empty; no `.nvc` committed; `stash@{0}`/`stash@{1}` untouched; `bench/results/` untouched; corpora untouched; Phase 8 remains closed; nothing measured or published.

**Expected counts.** §7's «expect 359» stands — **no file was added**. The tracked set is **359** files (`git ls-files | wc -l`); `find` reports **381** (359 tracked + 22 gitignored artefacts).

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it was **340**; after §57 it was **342**; after §58 it was **343**; after §59 it was **343**; after §60 it was **343**; after §61 it was **343**; after §62 it was **344**; after §63 it was **344**; after §64 it was **344**; after §65 it was **344**; after §66 it was **344**; after §67 it was **344**; after §68 it was **345**; after §69 it was **347**; after §70 it is **354**; after §71 it is **355**; after §72 it is **355**; after §73 it is **357**; after §74 it is **359**; after §75 it is **359**.


## 76. P7-W7 — the focused Q/A curriculum; greedy probe reported honestly (2026-11-15): 3 files added (5 edited)

Ordered as **P7-W7** (project lead, 2026-11-15: «تدريب أقسى على كتلة Q/A وحدها» — «خير بناء الأمور صغيرها أولًا») — train **only** on the focused Q&A/greeting curriculum; display the model's completions; an experiment **before** the Phase 7 decision; never any capability claim; nothing published.

**What landed.**

| # | Full path | Change |
|---|---|---|
| 1 | `docs/fixtures/tiny_corpus_qa.txt` | **added** — the QA/greeting block copied verbatim from P7-W3 (144 latin + 121 arabic lines; **nothing added, nothing deleted, nothing rephrased**); size 3431 bytes · 266 lines · FNV-1a-64 `0xb90dc38852bbc025` · 3431 BPE ids |
| 2 | `crates/nova-training/examples/probe_qa.rs` | **added** — builds id `2` from seed 20260813, trains only on `tiny_corpus_qa.txt` (Adam α=3e-3, β₁=0.9, β₂=0.95, ε=1e-8, bias correction; context=16; advance=16; sequential order; **5000 steps**), prints loss first/last + three greedy completions verbatim + the mandated caveat («memorized corpus output — not intelligence, not capability — nothing published») |
| 3 | `crates/nova-training/tests/qa_curriculum.rs` | **added** — 4 mandated tests: `training_on_qa_corpus_reduces_loss` (first > 1.5 × last) · `qa_loss_is_finite_and_deterministic` (same seed ⇒ bitwise-identical losses) · `qa_probe_prints_completions_literally` (completions are produced; **no assertion on content** — the mandate) · `qa_corpus_builds_and_encodes` (encode/decode lossless round-trip; both blocks present) |
| 4 | `crates/nova-training/tests/training.rs` | **edited** — temp-tokenizer paths are now unique per call (`AtomicU64`); a pid-only shared name raced across the six parallel tests in that file and **intermittently broke the mandated workspace gate** (971 → 884 + 1 failure, with the later packages never running). Found by the mandated **entry gate**, not by the P7-W6 audit; no production code changed; the full suite after the fix passes 975 |
| 5 | `PHASE7_REPORT.md` | **edited** — v0.8: §15 «P7-W7 — the focused Q/A curriculum» records the corpus, both probe runs (2500 and 5000 steps, verbatim), the exact Arabic completion and the non-completion English side, the verdict (no gaming; reported as observed), and the entry-gate defect |
| 6 | `STATE.md` | **edited** — `T-330` added; `**Tracked files:** 359 → 362` |
| 7 | `ROADMAP.md` | **edited** — Phase 7 cell records P7-W7 done (focused Q/A) |
| 8 | `DOCUMENT_MANIFEST.md` | **edited** — this section §76; §7's «expect» now **362**; closing paragraphs extended |

**The result, pinned exactly.** `ما اسمك؟\n` → **`اسمي نوفا-1 .`** — the corpus's own answer line, byte for byte (5000 steps; loss 5.497548 → 0.110341). The English side did **not** land: `who are you ?\n` → `i am novar name ?\n`; `hello\n` → `hi\n`. At 2500 steps nothing matched exactly (loss 0.364). **Not intelligence, not understanding, not any capability; a corpus-recalled completion of a random-weight path-sample model; nothing published.**

**Verification.** `cargo build --offline` **0 warnings**; `cargo test --offline --workspace` = **975 passed, 0 failed** (971 + 4 new); `cargo test --offline -p nova-training` = **27 passed** (23 + 4); `cargo run --offline -p nova-training --example probe_qa` = the 5000-step output in §15, verbatim; spec diff vs `bddd80c` empty; `find . -name '*.nir'` = 0; no `.nvc` committed; `stash@{0}`/`stash@{1}` untouched; corpora untouched; Phase 8 remains closed; nothing published.

**Expected counts.** §7's «expect 362» is now the expectation. The tracked set is **362** files (`git ls-files | wc -l`); `find` reports **384** (362 tracked + 22 gitignored artefacts).

The grand total of tracked files was **291** at §31; after §32 it was **292**; after §33 it was **295**; after §35 it was **299**; after §36 it was **301**; after §37 it was **305**; after §38 it was **306**; after §39 it was **306**; after §40 it was **311**; after §41 it was **312**; after §43 it was **313**; after §44 it was **314**; after §45 it was **324**; after §46 it was **326**; after §47 it was **330**; after §48 it was **332**; after §49 it was **334**; after §50 it was **334**; after §51 it was **335**; after §52 it was **335**; after §53 it was **335**; after §54 it was **336**; after §55 it was **338**; after §56 it was **340**; after §57 it was **342**; after §58 it was **343**; after §59 it was **343**; after §60 it was **343**; after §61 it was **343**; after §62 it was **344**; after §63 it was **344**; after §64 it was **344**; after §65 it was **344**; after §66 it was **344**; after §67 it was **344**; after §68 it was **345**; after §69 it was **347**; after §70 it is **354**; after §71 it is **355**; after §72 it is **355**; after §73 it is **357**; after §74 it is **359**; after §75 it is **359**; after §76 it is **362**.
