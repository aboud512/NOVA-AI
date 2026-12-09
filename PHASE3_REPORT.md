# PHASE 3 REPORT — NOVA AI

**Document ID:** NOVA-P3R-001
**Version:** 1.0
**Status:** Accepted — project lead, 2026-11-13
**Date:** 2026-11-13
**Commit:** 31c46e6 (P3-W6 — the tip this report describes) plus the delivery commit on `feat/phase1-agent-interface`

This report records Phase 3 and its acceptance by the project lead (2026-11-13). It claims exactly
what the evidence shows: what Phase 3 established, what it did not establish, the exit criteria
with their evidence, the files delivered, and what remains open. **Phase 3 is accepted, and Phase 4
is not opened by this acceptance.**

No throughput, latency, RSS, capacity, benchmark or performance figure appears anywhere in this
document, and none is implied. The benchmark harness of Phase 3 records its own observations of
its own work on one machine; no measurement has been published, no artefact is committed, and
ADR-0011's thresholds remain unratified (`STATE.md` `O-03`).

---

## 1. Summary

Phase 3 connected the public contract to the internal representation and stood up the machinery
that will later be measured:

* **Six IR builders**, one per published intent — `build_graph`, `configure_inference`,
  `configure_training`, `describe_model`, `run_benchmark`, `inspect` — each lowering a **validated**
  request into a **validated** `Module` with **complete provenance** (one record per op, naming the
  request field that produced it).
* **The optimizer framework** with its first four passes — `OP-CONST`, `OP-DCE`, `OP-CSE` and
  `OP-SHAPE-SPEC` (registered, **disabled**) — each carrying a written correctness obligation, a
  catalogue benchmark entry and a test that fails if the obligation is broken.
* **The legalisation plan** and the **kernel-selection table** — both **descriptors**: no code is
  generated, no kernel is dispatched, and the Scalar reference remains the fallback of every
  specification.
* **The benchmark harness** (`nova-bench`) — the registry, the environment capture, the paired
  pass-off/pass-on runner and the `BENCHMARK_PLAN.md` §8 result writer.

The tracked set grew from **176** files at the Phase 1 acceptance to **230** files: 57 Phase 0
files (unchanged) + 119 Phase 1 additions + 26 Phase 2 additions + 28 Phase 3 additions (one of
them this report). The workspace builds offline against `std` alone, with zero external
dependencies; the full corpus is **449 tests** green, zero failed targets, zero compiler warnings.

**Phase 3 is accepted — by the project lead, explicitly, 2026-11-13, on the strength of the exit
criteria in §3. One of the three criteria is not met: no measurement has been recorded (§3,
criterion 2). The acceptance keeps that gap open as `STATE.md` `O-phase3-04`; it does not close it,
and it measures nothing.**

## 2. What Phase 3 established

* **The IR builders (P3-W1…P3-W4).** `crates/nova-ir/src/builder*.rs` lower a validated request
  into a validated module: `build_graph` produces a `tensor_graph` region with the request's graph
  in document order; `configure_inference` produces the `orchestration` stages of `NOVA_IR_SPEC.md`
  §5.3 with a `control_region` decode loop bounded by `sampling.max_tokens`;
  `configure_training` produces a `train_loop` region bounded by `training.steps`; `describe_model`
  produces the normalised descriptor; `run_benchmark` produces the dispatch *signature* of one
  benchmark; `inspect` produces the read-only stub. Every builder re-validates its module before
  returning it, and every builder refuses an intent it does not implement with `NOVA5010`.
* **Provenance.** One `OpProvenance` record per op, in `debug`, naming the request field that
  produced it (`payload.graph.nodes[i].op`, `payload.inference.*`, `payload.architecture.*`,
  `payload.training.*`, `payload.benchmark.id`, `payload.target`). The records ride the `.nir`
  round trip byte-for-byte and never enter a semantic path.
* **The optimizer framework (P3-W5).** `crates/nova-ir/src/optimize/` — a pass catalogue (id,
  name, applicability, obligation, benchmark id, enabled flag), a FIFO runner that re-validates
  after every pass, and four passes: constant folding, dead-code elimination, common-subexpression
  elimination and the registered-but-disabled shape specialisation. **No pass is enabled by
  default.**
* **Legalisation and kernel selection (P3-W6).** `crates/nova-ir/src/legalise.rs` describes the
  units a scheduler would place (kernel call group, bounded loop unit, training step unit, phase
  unit sequence, source descriptor, checkpoint marker) with the kernel specification of every op
  and a written rationale; `crates/nova-ir/src/kernel_select.rs` is the selection table — every
  catalogue operation has candidates, a shape-class eligibility list, the owning engine, and the
  Scalar reference as the fallback of last resort (ADR-0027 §1, §6).
* **The benchmark harness (P3-W6).** `crates/nova-bench` — the registry (the four active
  `BM-COMP-PASS-OP-*` benchmarks, the two published engine benchmarks left `planned`), the
  environment capture (hardware profile, CPU, features, RAM, OS — from the discovery surface), the
  paired runner (the same workload with the pass disabled and with it enabled, the raw samples of
  both arms, and a semantic check that the two arms agree under the reference interpreter), and
  the §8 result writer.
* **A defect the exit evidence found and fixed.** The `.nir` reader's resource-record decode
  advanced one byte past the end of a record when no hardware tier was declared, and it indexed
  the payload unchecked — a mismatch with the writer and a panic risk on a malformed payload
  (ADR-0025 pillar 1). The reader now mirrors the writer exactly and reads every byte safely; a
  regression test pins the round trip of resources with and without seeds and tiers.

## 3. Exit criteria with evidence (ROADMAP §2, Phase 3)

Each criterion is the text of `ROADMAP.md` Phase 3's exit gate, with the evidence path and the
test that carries it. Command outputs are reproduced in `STATE.md` (rows T-105…T-145); the full
suite is **449 green**, zero failed targets, zero compiler warnings.

| # | Criterion (ROADMAP Phase 3) | Evidence path | Proof | Verdict |
|---|---|---|---|---|
| 1 | A valid request produces an IR module with complete provenance | `crates/nova-conformance/tests/phase3_exit.rs::every_intent_produces_a_valid_module_with_complete_provenance` · `…every_intent_survives_the_nir_round_trip` · the six builders in `crates/nova-ir/src/builder*.rs` | All six published intents build a module that re-validates; every op has exactly one provenance record, with a non-empty request path, the right intent and a func id; every module survives the `.nir` round trip with its records intact | **pass**, with one documented exception (`O-phase3-01`): a request that references an external artefact whose record is incomplete per `.nir` §8 is **refused** with `NOVA5024` rather than fabricated — the §9.1 example verbatim therefore does not build, while the same request without artefacts does (`STATE.md` T-141…T-145) |
| 2 | Every optimiser pass has a correctness obligation and a measurement | `crates/nova-conformance/tests/phase3_exit.rs::every_optimiser_pass_carries_a_written_correctness_obligation` · `…every_optimiser_pass_has_a_measurement_entry_in_the_catalogue` · `…no_measurement_has_been_recorded_yet` · `crates/nova-ir/src/optimize/` | Every one of the four passes carries the obligation `COMPILER_SPEC.md` §5 publishes, has a catalogue entry (`BM-COMP-PASS-OP-*`) the harness can run, and a test that fails if the obligation is broken | **not met — the obligation half is proved, the measurement half is not**: **no measurement has been recorded**. No artefact is committed, no figure is published (ADR-0011's thresholds are unratified, `O-03`), and no engine benchmark exists. Recorded as `O-phase3-04` (`STATE.md` T-141…T-145) |
| 3 | The benchmark harness produces a result artefact with a run id | `crates/nova-conformance/tests/phase3_exit.rs::the_benchmark_harness_produces_a_result_artefact_with_a_run_id` · `…no_engine_benchmark_has_been_run` · `crates/nova-bench/src/results.rs` | The harness writes a §8 document with a run id, the `HP-SKY` profile, the seeds, the configuration, the raw samples of both arms and the captured environment; the two arms are checked to agree semantically; the artefact states that no performance claim is made | **pass for the harness's own capability**, with the explicit note that **no engine benchmark artefact exists and none was run** — the engine benchmarks stay `planned`, because no engine exists (`STATE.md` T-141…T-145) |

Nothing beyond these three criteria is claimed. The seven delivered units are listed in §2; the
tests above carry them. **One criterion is not met, and this report says so.**

## 4. Files delivered

* **Phase 0: 57 files as a set** — unchanged across Phase 3; verified against the baseline commit
  `b532df6` by the procedure of `DOCUMENT_MANIFEST.md` §8.
* **Phase 1: 119 files** — unchanged across Phase 3 (W1 through W8 plus ADR-0030 and
  `PHASE1_REPORT.md`).
* **Phase 2 additions: 26 files** — unchanged across Phase 3.
* **Phase 3 additions: 28 files** — by unit:
  | unit | files |
  |---|---|
  | P3-W1 | 2 (`crates/nova-ir/src/builder.rs`, `crates/nova-ir/tests/builder.rs`) |
  | P3-W2 | 2 (`crates/nova-ir/src/builder_inference.rs`, `crates/nova-ir/tests/builder_inference.rs`) |
  | P3-W3 | 2 (`crates/nova-ir/src/builder_training.rs`, `crates/nova-ir/tests/builder_training.rs`) — plus the two lead-added IR ops in `crates/nova-ir/src/ops.rs` (edited) |
  | P3-W4 | 4 (`crates/nova-ir/src/builder_describe.rs`, `builder_benchmark.rs`, `builder_inspect.rs`, `crates/nova-ir/tests/builder_other_intents.rs`) |
  | P3-W5 | 6 (`crates/nova-ir/src/optimize/{mod,const_fold,deadcode,cse,shape_spec}.rs` — five files — and `crates/nova-ir/tests/optimize.rs`) |
  | P3-W6 | 10 (`crates/nova-ir/src/legalise.rs`, `crates/nova-ir/src/kernel_select.rs`, `crates/nova-ir/tests/legalise.rs`, `crates/nova-bench/{Cargo.toml,src/lib.rs,src/registry.rs,src/runner.rs,src/results.rs,tests/harness.rs}`, `bench/README.md`) |
  | P3-W7 | 2 (`crates/nova-conformance/tests/phase3_exit.rs`, this file) |
  | **sum** | **28** |
* **Grand total tracked: 230.** `git ls-files | wc -l` = 230; the `find` enumeration equals it.
  Also edited, not added: `Cargo.toml` (workspace members), `Cargo.lock`,
  `crates/nova-ir/src/lib.rs`, `crates/nova-ir/src/ops.rs` (the two lead-added operations),
  `crates/nova-ir/src/nir_read.rs` (the resource-record defect of §2), `crates/nova-ir/src/optimize/const_fold.rs`
  (the fold now mirrors the interpreter's wiring and folds only where the rewrite cannot change a
  later read), `crates/nova-ir/tests/nir_container.rs` (the regression test),
  `crates/nova-conformance/Cargo.toml` (path dependency on `nova-bench`), `ROADMAP.md`,
  `DOCUMENT_MANIFEST.md` and `STATE.md`.
* The verification procedure of the manifest (§8) holds at this commit: 230 tracked files, no
  empty file, no `.nir` anywhere in the tree, no Phase 0 file removed.

## 5. What Phase 3 did NOT establish

* **No IR builder in the sense of the compiler.** The builders lower a request's declared shape
  into a module; they do not lower a request into *executable* code, and no legalisation
  produces machine code — the legalisation plan is a **description** (`O-phase3-02`).
* **No engine, no kernel, no runtime, no scheduler.** Nothing was executed on a real machine
  except the reference interpreter (`nova-vm`), and the reference is explicitly not an engine.
* **No benchmark was run and no measurement was recorded.** The harness exists and can produce a
  §8 artefact with a run id; no artefact is committed, no figure is published, and no engine
  benchmark exists (`O-phase3-04`, `O-03`).
* **No performance claim.** No number in this report or in any Phase 3 document states a
  performance or capability fact.
* **No optimisation pass is enabled by default**, and none has been measured.
* **No `.nir` file exists**, in the repository or anywhere on disk.
* **Phase 4 is not opened**, and Phase 3 is **accepted**.

## 6. Open issues

| # | Issue | Status |
|---|---|---|
| `O-phase3-01` | The request schema's artefact records carry no `size_bytes`, which `.nir` §8 requires; the builders therefore refuse artefact-bearing requests with `NOVA5024` rather than fabricate one | Open — the lead's decision (unchanged since P3-W2) |
| `O-phase3-02` | The legalisation plan generates no code: the native path is a later phase, and no op is yet eligible for synthesis | Open — by design; the plan states it |
| `O-phase3-03` | `BENCHMARK_PLAN.md` §8 prescribes the envelope id `nova.request.result/1` for the benchmark artefact; no benchmark-specific schema id is published, and none was invented | Open — the lead's decision |
| `O-phase3-04` | The optimiser passes carry their obligations and their catalogue entries, but **no measurement has been recorded** — and ADR-0011's thresholds are unratified, so no figure may be published | Open — the criterion is reported as not met (§3) |
| `O-phase2-04` | The `.nir` canonical comparison excludes DEBUG while the container checksum verifies every byte including DEBUG; there is no «semantic checksum» in the adopted specification | Open — carried from Phase 2, unchanged |
| `O-03` | ADR-0011's numeric thresholds are unratified | Open — the phase gates stay functional, not numeric |

No open issue blocks the **review** of this phase; none is closed by it.

## 7. Entry conditions for Phase 4 — none of which are present now

`ROADMAP.md` Phase 4 («Runtime and Memory Engine») opens on the project lead's order; its entry
is «Phase 3 exit criteria met». Phase 3 is **accepted**, and one of its three criteria is
**not met** (§3, criterion 2). Nothing in this report authorises Phase 4, and the state of the
phase today is:

* **Phase 4 is not ordered.** The project lead has not ordered it; this acceptance does not order
  it and does not pre-authorise any of its tasks.
* **The runtime, the NOVA ABI and the graph runner do not exist.** No work is scheduled, nothing
  is reserved, no cancellation is observed.
* **The memory engine does not exist.** No arena, no pool, no weight arena, no hierarchical
  budget, no memory-pressure ladder.
* **No measurement exists** to weigh any of it against (`O-phase3-04`, `O-03`).
* **The legalisation plan describes units that no scheduler places** (`O-phase3-02`), and the
  kernel table names flavours that no engine implements.

Phase 4 may be ordered by the project lead **if and when they choose to open it**; nothing in this
report decides that, pre-approves it, or starts it.

## 8. Explicit statement

**Phase 3 is accepted — by the project lead, explicitly, 2026-11-13, on the strength of the exit
criteria in §3, of which one is not met (no measurement has been recorded; the gap stays open as
`O-phase3-04`). Phase 4 has not begun and does not begin without an explicit order from the
project lead. This acceptance covers the IR builders, the provenance surface, the optimizer
framework with its first four passes, the legalisation plan, the kernel-selection table and the
benchmark harness — and nothing else: no engine, no kernel, no runtime, no measurement, no
published figure, no `.nir` file, and no capability beyond the tested evidence. The tests say what
they say; nothing else is true here.**
