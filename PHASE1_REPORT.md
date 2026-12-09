# PHASE 1 REPORT — NOVA AI

**Document ID:** NOVA-P1R-001
**Version:** 1.0
**Status:** Accepted — project lead, 2026-11-13
**Date:** 2026-11-13
**Commit:** 29eb2ed (W8 — the commit the exit-criteria evidence describes); this report itself is added by the Phase 1 acceptance commit on `feat/phase1-agent-interface`

This report records the acceptance of Phase 1 by the project lead, as decided in the session of
2026-11-13. It claims exactly what the evidence shows, in the form the project's ground rules
require: what Phase 1 established, what it did not establish, the six exit criteria with their
evidence, the files delivered, and what remains open. **Phase 2 is not opened by this report.**

No throughput, latency, RSS, capacity, benchmark or performance figure appears anywhere in this
document, and none is implied. The benchmark engine lands in Phase 3; until then the exit criteria
are functional, not numeric (ADR-0011, `STATE.md` §2.1).

---

## 1. Summary

Phase 1 established the end-to-end agent loop — **discover → compose → submit → validate → execute
via stub → observe → structured error** — as a real, tested component set, with the published
catalogue as the only authority an agent may rely on:

discover (`nova.capabilities/1`) → compose (`nova.request/1`) → submit and validate (the eight-stage
pipeline) → execute through the executor slot (the Phase 1 stub, nothing else runs) → observe
(events, `nova.events/1`) → structured error with a registered code (`nova.error/1`).

The tracked set grew from 162 files at the W7 tip to **176** files: 57 Phase 0 files (unchanged) +
119 Phase 1 additions, of which one is this acceptance report. Every unit from W1 through W8 is at
commit on `feat/phase1-agent-interface`; the whole workspace builds offline against `std` alone, with
zero external dependencies and zero `unsafe`; the full corpus of **260 tests** passes with zero
warnings.

All six Phase 1 exit criteria are met by test evidence, recorded verbatim in `STATE.md` (rows
T-59…T-71) and in §3 below. **Phase 2 is not opened by this acceptance.**

## 2. What Phase 1 established

Phase 1 delivered the Agent Interface phase, per `ROADMAP.md` Phase 1 — discovery, submission,
validation, sessions, events and the conformance of the whole interface — through eight units:

* **W1 — the project-lead ruling recorded; the Rust workspace established.** The 2026-11-13 ruling
  transcribed; thirteen crates, zero external dependencies; the fourteen open decisions settled
  (STATE.md §2.1).
* **W2 — crate layout normalised; `nova-types` and `nova-canonical`.** The shared Phase 1
  vocabulary (schema ids, effect set, tiers, error families, lattice names); the canonical JSON
  model of ADR-0024.
* **W3 — `nova-errors` (the diagnostic registry) and `nova-request` (the request contract).**
  All 105 published codes transcribed and mechanically verified in both directions against
  `AGENT_ERROR_CODES.md`; the `nova.request/1` deserialiser, envelope-shape validation and
  canonical writer.
* **W4 — `nova-budget` (the hierarchical budget accounting) and `nova-capabilities` (the
  `nova.capabilities/1` document).** The reserve/release ledger with the structured refusal; the
  detected hardware profile with a truthful `HP-SKY`-or-`UNKNOWN` rule; the published constraint
  catalogue is the single source for what the validator enforces.
* **W5 — `nova-session` (lifecycle, grants, envelope, isolation, cancellation, teardown) and
  `nova-events` (the `nova.events/1` stream).** Two defects found and fixed (missing effect in the
  refusal; the overflow warning breaking the per-session sequence). 34 session tests green.
* **W6 — `nova-validate`.** The eight-stage validation pipeline in the published order; a
  provenance-bearing, deterministic **plan** — not an IR module; every rejection carries a
  registered code; all 50 published operations validated; 3072-case capability matrix consistent.
* **W7 — `nova-agent-interface`.** The in-process public surface (`NOVA_AGENT_INTERFACE_SPEC.md`
  §2.1): discovery, sessions, submit, status, result, cancel, events, IR inspection of the plan,
  synchronous `Executor` slot; no engine; no execution.
* **W8 — `nova-ipc` (optional stdio JSON-RPC extension, §2.2 shape), `nova-stub-executor` (the
  production stub: deterministic, engine-free), `nova-conformance` (six suites, the exit criteria
  as tests).** IPC output is byte-identical to the in-process path; both defects found in review
  were fixed and recorded (P1-14, P1-15).

Corrections applied by the units (in `STATE.md` §1.4.1, P1-1…P1-15): the Phase 0 correction count
(16→17), the manifest census (57→107/120/134/152/162/175/176), the layout normalisation (O-12),
the truncated-document code mapping (`NOVA0101` vs `NOVA0102`), the `missing_effect` propagation
(W5), the event-buffer ordering (W5), the Kahn in-degree for the cycle check (W6), the
required/optional payload distinction (W6), the stale crate-census sentence (W8), and the
unbounded frame reader replaced by a size-bounded one (W8).

**Acceptance:** the project lead accepted Phase 1 on 2026-11-13. This report is that acceptance.

## 3. Six exit criteria — with evidence

Each criterion is the text of `ROADMAP.md` Phase 1's exit gate (criteria 4–6 per the delivery
brief), with the evidence path and the test that carries it, in the exact register of `STATE.md`
§5 (rows T-64…T-71). Command outputs for every row are reproduced in `STATE.md` and in the commit
message of `29eb2ed`; the full test suite is 260 green, zero warnings.

| # | Criterion (ROADMAP Phase 1; brief criteria 4–6) | Evidence path | Proof | Verdict |
|---|---|---|---|---|
| 1 | An agent completes discovery → compose → submit → observe → error using only the published catalogue | `crates/nova-conformance/tests/agent_flow.rs::an_agent_completes_the_loop_using_only_published_ids` · `an_error_at_the_end_of_the_loop_is_structured_and_registered` · `crates/nova-ipc/tests/ipc_conformance.rs::all_nine_methods_round_trip_over_the_duplex` · `ipc_parity.rs` | The loop ran end-to-end against the published document; every id it used was verified present in `nova.capabilities/1` before use; the error path returned `NOVA1001` inside the published `nova.error/1` shape. The IPC path is byte-identical to the in-process path | **pass** (`STATE.md` T-64…T-67) |
| 2 | The capability document publishes exactly the constraints the validator enforces | `crates/nova-conformance/tests/exit_gates.rs::criterion_2_the_document_publishes_exactly_the_enforced_constraints` | `max_control_bound`, `max_region_nesting`, `max_graph_nodes`, `max_request_bytes`, `max_events_buffered`, `data_source_max_prefetch`, `default_threads`, `min_tier` read back from the document equal the constants of `crates/nova-capabilities/src/constraints.rs`, the same module the validator enforces; `max_threads` is the effective `min(4, detected logical threads)` | **pass** (`STATE.md` T-66) |
| 3 | Every rejection carries a registered code | `crates/nova-validate/tests/error_code_coverage.rs` · `crates/nova-conformance/tests/exit_gates.rs::criterion_3_every_rejection_the_stack_can_emit_is_registered` | The 34 codes the validator names (and every code produced in the rejection battery) exist in `nova-errors`' registry, which is mechanically verified against `AGENT_ERROR_CODES.md` in both directions; scoped intents refuse with the precise codes (`NOVA3002`/`NOVA3003`/`NOVA3004`/`NOVA3005`) | **pass** (`STATE.md` T-54…T-55, T-66) |
| 4 | The canonical form is byte-stable across 100 runs | `crates/nova-conformance/tests/canonical_determinism.rs` · `exit_gates.rs::criterion_4_canonical_output_is_byte_stable_across_100_runs` | Same document ⇒ same canonical bytes, 100 iterations in a row; identical across two independently configured interface instances (result document and plan hash) | **pass** (`STATE.md` T-55, T-66) |
| 5 | Fuzzing produces no panic | `crates/nova-request/tests/fuzz_deserialise.rs` · `crates/nova-conformance/tests/fuzz_corpus.rs::fuzzing_produces_no_panic_and_only_registered_codes` · `exit_gates.rs::criterion_5_fuzzing_produces_no_panic` | Seeded corpora — byte flips, deletions, truncations of every published seed — plus 5 000 generated documents: zero panics, and every surfaced code is registered | **pass** (`STATE.md` T-35, T-55) |
| 6 | The gate or the roadmap records the outcome | `ROADMAP.md` (Phase 1 status) · `STATE.md` («Phase 1 exit criteria — evidence (W8)») · this report | This criterion is this file and those rows. The suite `exit_gates.rs::criterion_6_the_exit_gate_is_recorded` checks both documents contain their records | **pass** (`STATE.md` T-56, T-66, T-71) |

## 4. Files delivered

* **Phase 0: 57 files as a set** — the census held at 57 through this acceptance: no Phase 0 file was
  removed or renamed in Phase 1. The amendments to Phase 0 *documents* made by Phase 1 (the ruling session
  and the units) are recorded in `DOCUMENT_MANIFEST.md` §9.4 and `STATE.md` §1.4.1, and change no count,
  no status of any ADR and no Phase 0 ruling.
* **Phase 1 additions: 119 files** — 2 workspace manifests (`Cargo.toml`, `Cargo.lock`); 115 crate
  files, by unit:
  | unit | crates | files |
  |---|---|---|
  | W2 | `nova-types` (8), `nova-canonical` (6) | 14 |
  | W3 | `nova-errors` (7), `nova-request` (8) | 15 |
  | W4 | `nova-budget` (6), `nova-capabilities` (11) | 17 |
  | W5 | `nova-session` (11), `nova-events` (7) | 18 |
  | W6 | `nova-validate` (20) | 20 |
  | W7 | `nova-agent-interface` (12) | 12 |
  | W8 | `nova-ipc` (6), `nova-stub-executor` (5), `nova-conformance` (8) | 19 |
  | **sum** |  | **115** |

  plus the decision record **ADR-0030** (§9.3, counted once) and **this file** (`PHASE1_REPORT.md`).
* **Grand total tracked: 176.** `git ls-files | wc -l` = 176; `find . -type f -not -path './.git/*' -not -path './target/*'` = 176. Verified at the acceptance commit.
* Phase 1 additions also include the **amendments** to pre-existing files, listed completely in
  `DOCUMENT_MANIFEST.md` §9.4 (crate roots, dependency lists, and the root-level documents of the
  ruling session and of the units) and §9.4.1 (this file).
* The verification procedure of the manifest (§8) holds at this commit: `git ls-files | wc -l` = 176;
  no empty file; no Phase 0 file removed against `b532df6`; no broken internal link.

## 5. What Phase 1 did NOT establish

Statements this report does **not** make, and no document of this phase may be read to make:

* **No IR, no `.nir`, no lowering, no compilation.** The validated «plan» is the audit trail of a
  request, never an implementation; `.nir` is neither written nor generated anywhere.
* **No engine, kernel, interpreter or backend exists.** `nova-stub-executor` is the production
  stub for Phase 1: it executes no operation, measures nothing, and every metric it produces is
  `null`.
* **No benchmark exists, and no performance, latency, throughput, accuracy, capacity or
  peak-RSS figure is claimed anywhere in this phase** — for obvious reasons: Phase 1's exit criteria
  are functional (ADR-0011), and the benchmark engine lands in Phase 3.
* **No capability is claimed beyond what `nova.capabilities/1` publishes and the validator
  enforces.** Nothing here is a proof of speed, correctness of an engine or capacity of a machine.
* **No MCP-compatible mapping** is implemented (`ADR-0015` keeps it proposed); the stdio extension
  shipped is exactly the framing of `NOVA_AGENT_INTERFACE_SPEC.md` §2.2.
* **No Phase 2, no runtime, no persistent storage, no network, no process sandbox is opened or
  designed here.** Phase 1 is the agent-interface phase; nothing below it exists yet.
* **No production-release wording.** "Completed", "production-ready", "available for release",
  "released" — this report makes none of those claims; it records an acceptance of the phase's
  gates by the project lead, nothing more.
* **Not claimed: Phase 2 readiness.** Nothing in this report moves the Phase 2 gate.

## 6. Open items

The open issues recorded in `STATE.md` §4 (O-14…O-21) remain open; they are recorded here verbatim
by reference, exactly as they stand, and no item is resolved by this acceptance. The project lead
owns each of them.

| # | Item (verbatim from `STATE.md` §4) | Status |
|---|---|---|
| O-14 | `requires.effects`'s envelope table does not say whether the array may be empty, nor which stage owns the envelope checks of an `inspect` request | Open — decision of the project lead |
| O-15 | `min_reader_version` is accepted in the envelope but no minor-version compatibility rule is implemented | Open — project lead + agent |
| O-16 | The benchmark catalogue's identifier naming diverges from names used elsewhere | Open — project lead |
| O-17 | `constraints.max_threads` is published as a fixed 4, but it depends on the machine | Open — project lead |
| O-18 | The cancellation observation points (region boundaries, loop iterations, engine kernel boundaries, budget checkpoints) are not implemented | Open — runtime phases |
| O-19 | The set of `inspect` target kinds is not published as a closed enumeration anywhere | Open — project lead |
| O-20 | `nova-session`'s in-flight request ledger is keyed by `request_id` only | Open — project lead |
| O-21 | Frame-level IPC failures carry the marker `nova-ipc` as `request_id` | Open — project lead |

The corrections `STATE.md` §1.4.1 (P1-1…P1-15) are closed — each names its landing site and the
reason it is closed. Open issues are not defects; they are decisions with an owner, located in the
manifest and in the specs that deliberately do not settle them.

## 7. Entry conditions for Phase 2

«Phase 2 entry conditions as defined in ROADMAP.md Phase 1 exit review + STATE.md §6 remain in
force.»

«Phase 2 does not begin until the project lead issues it; no automatic continuation.»

In detail, and without prejudging the lead's decision:

* Phase 2 — the IR foundation and semantic reference interpreter — opens only by explicit instruction
  from the project lead, against the entry criteria for Phase 2 in `ROADMAP.md` ("Phase 1 exit
  criteria met", which this acceptance records as met — the **gate**, however, requires the lead's
  go, not this sentence).
* The phase ladder (`ROADMAP.md` §6): a phase may not be skipped; the change-control rule applies to
  this document too.
* Nothing in Phase 1 relaxes the Phase 2 boundary: no IR exists, no `.nir`, no engine, no tensor, no
  inference or training path, no benchmark, no numeric gate — until the lead opens it.
