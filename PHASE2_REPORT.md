# PHASE 2 REPORT — NOVA AI

**Document ID:** NOVA-P2R-001
**Version:** 1.0
**Status:** Accepted — project lead, 2026-11-13
**Date:** 2026-11-13
**Commit:** 846ad40 (P-W5) plus the acceptance commit on `feat/phase1-agent-interface` (this file rides in it)

This report records the **acceptance** of Phase 2 by the project lead, as decided in the session
of 2026-11-13. It claims exactly what the evidence shows, in the form the project's ground rules
require: what Phase 2 established, what it did not establish, the exit criteria with their
evidence, the files delivered, and what remains open. **Phase 2 is accepted; Phase 3 is not opened
by this acceptance.**

No throughput, latency, RSS, capacity, benchmark or performance figure appears anywhere in this
document, and none is implied. The benchmark harness lands in Phase 3; until then the exit criteria
are functional, not numeric (ADR-0011, `STATE.md` §5, `O`-rows). No capability claim is made beyond
the listed tests.

---

## 1. Summary

Phase 2 established the **central contract** — the NOVA IR end to end, as a tested component set:

* the **type lattice**, **value model**, **region registry** and **operation catalogue** at the
  metadata level (`nova-ir`, P-W1);
* the **module model** and its **static validator** — every rejection a registered code, checked
  in both directions against the registry (`nova-ir`, P-W2);
* the **`.nir` container** — CRC-32C from scratch, canonical section ordering, integrity checks,
  full round-trip (`nova-ir`, P-W3);
* the **`nova-vm` semantic reference interpreter** — bounded regions, deterministic reductions,
  seeded randomness, a two-level trace, the deterministic execution report (P-W4);
* the **provenance surface** — advisory provenance records in the module's `DEBUG` section,
  round-tripping byte-for-byte, attachable to the trace on demand, and provably absent from the
  canonical byte comparison and from every semantic path (P-W5, this delivery);
* the **Phase 2 exit-criteria evidence** — one end-to-end conformance test
  (`build → write .nir → read → validate → vm::execute → byte-stable report`) in
  `nova-conformance`, the same module executed twice with byte-identical results.

The tracked set grew from **192 files** at the P-W3 tip to **202 files**: 57 Phase 0 files
(unchanged) + 119 Phase 1 additions (unchanged) + 26 Phase 2 additions (one is this file). The
workspace builds offline against `std` alone, with zero external dependencies; `unsafe` is
forbidden crate-wide; the full corpus is **371 tests, all passing**, zero failed targets, zero
compiler warnings.

**Acceptance decisions of the project lead, 2026-11-13:**

1. **Phase 2 is accepted** — the four exit criteria of §3 are met with 371 tests, all passing.
2. **The adopted `.nir` readings are accepted** — the 32-byte section-table entries and the
   container `CHECKSUM` algorithm as implemented in P-W3 stand until the format specification is
   formally revised (spec/ir/nir-format.md), if ever; the code will follow the spec, not the
   reverse.
3. **`control_region` / `train_loop` bounds must be `Some(n)` with `n > 0`** — the bound is a
   mandatory static positive integer, and zero is rejected with `NOVA5012`, exactly as the
   original P-W2 rule. The P-W4 presence-only relaxation is **reverted** by this decision.
4. **`O-phase2-04` is not decided** — it is recorded and left open: the canonical comparison
   excludes DEBUG; the container `CHECKSUM` still verifies every preceding byte, DEBUG included;
   there is no term «semantic checksum» in the adopted specification; the decision is pending.

The IR is implemented and tested against the exit criteria, and the project lead accepted it as
such on 2026-11-13. **Phase 3 opens only on the project lead's explicit order; nothing in this
report authorises it or starts it.**

## 2. What Phase 2 established

Phase 2 delivered the IR Foundation and Semantic Reference phase, per `ROADMAP.md` Phase 2, in
five units:

* **P-W1 — the IR core crate.** The lattice of `NOVA_IR_SPEC.md` §4 (type system **1.0**;
  `Grad<T,D>` reserved for 1.1 and absent by design), the value model, the **six** published
  region kinds with their rights and constraints, the operation catalogue at metadata level
  (exact ids, families, effects, quant affinity; no semantics).
* **P-W2 — the module model and its validator.** META, SCHEMA_VERSIONS, TYPES, CONSTS, FUNCS,
  RESOURCES, EXTERNS, CAPABILITIES, DEBUG; the static validator of §10 with every rejection a
  registered `NOVA5xxx`/`NOVA2xxx`/`NOVA1xxx` code; deterministic diagnostics; one test per
  registered rejection.
* **P-W3 — the `.nir` container.** The normative layout of `spec/ir/nir-format.md` implemented
  from scratch: header (magic, major/minor, endianness marker, header CRC-32C), the section table
  (32-byte entries), canonical type-id ordering with `CHECKSUM` last, per-section and trailing
  container CRCs, dense ids, mandatory-section enforcement, overflow-safe arithmetic. Every
  container failure a registered `NOVA8xxx` code. No `.nir` file was ever written to disk.
* **P-W4 — the semantic reference interpreter** (`nova-vm`). The executable specification of the
  IR's semantics over small in-memory values: `tensor_graph`, bounded `control_region` and
  `train_loop` with per-operation budget charging, `orchestration` stage lists, inert
  `data_source`, `safepoint` markers; fixed binary-tree reductions; splitmix64 seeded from the
  module's first seed resource; a deterministic canonical report; no engines, no kernels, no
  SIMD, no clock, no threads.
* **P-W5 — the provenance surface and the exit evidence.** `OpProvenance` records live in the
  `DEBUG` section, round-trip byte-for-byte through `.nir`, are excluded from the canonical byte
  comparison (spec §9 rule 6) exactly as DEBUG is, are attachable to trace events on demand
  (`ExecutionOptions::trace_with_provenance`, or `NOVA_VM_TRACE_PROVENANCE=1` as a debugger
  convenience), and demonstrably never touch a semantic path: the module executes identically
  with and without them, and the error codes are identical. The Phase 2 exit-criteria evidence
  was collected as tests (§3 below), including the end-to-end round-trip of a full module
  through build → `.nir` → read → validate → execute.

## 3. Exit criteria with evidence (ROADMAP §2, Phase 2)

Each criterion is the text of `ROADMAP.md` Phase 2's exit gate, with the evidence path and the
test that carries it. Command outputs for every row are reproduced in `STATE.md` (rows
T-72…T-100); the full test suite is **371 green**, zero failed targets, zero compiler warnings.

| # | Criterion (ROADMAP Phase 2) | Evidence path | Proof | Verdict |
|---|---|---|---|---|
| 1 | A module can be analysed and validated standalone from its `.nir` alone | `crates/nova-ir/tests/nir_container.rs` · `crates/nova-conformance/tests/phase2_roundtrip.rs::build_write_read_validate_execute_is_byte_stable` | The container carries META, SCHEMA_VERSIONS (all six recorded versions, verified), TYPES (dense), FUNCS, RESOURCES, EXTERNS, CAPABILITIES and optional DEBUG; the reader verifies magic, major/minor, endianness, header CRC, table bounds and ordering, every section CRC and the trailing checksum (payload CRC, and the CHECKSUM digest over the preceding bytes), mandatory presence, dense ids and schema keys, then decodes and **re-validates** the decoded module. `.nir` bytes exist only as in-memory values; no file was created | **pass** (`STATE.md` T-81…T-86, T-100) |
| 2 | The reference interpreter executes it | `crates/nova-vm/tests/interpreter.rs` (25) · `crates/nova-vm/tests/trace.rs` (6) · `crates/nova-vm/tests/provenance.rs` (5) · `crates/nova-conformance/tests/phase2_roundtrip.rs` | The sample module (`const.tensor → arith.add → reduce.sum`, with full provenance) executes to the documented result (`20.0`); two executions produce byte-identical canonical reports; the decoded module executes identically to the in-memory one; dependency-ordered op trace; the 100-mutation fuzz round never panics | **pass** (`STATE.md` T-88, T-93, T-97, T-100) |
| 3 | The canonical writer is byte-stable | `crates/nova-ir/tests/nir_container.rs::the_written_bytes_are_stable_across_two_calls` · `debug_is_excluded_from_canonical_byte_comparison` · `crates/nova-conformance/tests/phase2_roundtrip.rs` (two runs, byte-identical reports; direct ≡ decoded) | Same module ⇒ same bytes, twice in a row; DEBUG (with provenance) never appears in the canonical bytes; the decoded module's report bytes are identical to the builder's; canonical ordering enforced (type ids ascending, CHECKSUM last, zero-filled padding) | **pass** (`STATE.md` T-75, T-82…T-84, T-100) |
| 4 | Every validation rule rejects with a registered code | `crates/nova-ir/src/validate.rs` (`VALIDATOR_CODES`) · `crates/nova-ir/tests/validator.rs` (24) · `crates/nova-ir/tests/nir_container.rs` (18) · `crates/nova-errors/tests/` registry verification | Every rejection the validator can produce names a code in `AGENT_ERROR_CODES.md` and in the registry; one test per registered rejection; the container rejects with `NOVA8001`…`NOVA8009`/`NOVA8002`/`NOVA8004`/`NOVA8005`/`NOVA8006` only; the registry itself is mechanically verified against the published list in both directions (Phase 1 evidence, carried forward) | **pass** (`STATE.md` T-73, T-77, T-78, T-82, T-83, T-90) |

Nothing beyond these four criteria is claimed. The five delivered units are listed in §2; the
tests above carry them.

## 4. Files delivered

* **Phase 0: 57 files as a set** — unchanged across Phase 2; verified against the baseline
  commit `b532df6` by the procedure of `DOCUMENT_MANIFEST.md` §8.
* **Phase 1: 119 files** — unchanged across Phase 2 (W1 through W8 plus ADR-0030 and
  `PHASE1_REPORT.md`).
* **Phase 2 additions: 26 files** — by unit:
  | unit | files |
  |---|---|
  | P-W1 | 7 |
  | P-W2 | 4 |
  | P-W3 | 5 |
  | P-W4 | 7 |
  | P-W5 | 3 (`crates/nova-vm/tests/provenance.rs`, `crates/nova-conformance/tests/phase2_roundtrip.rs`, this file) |
  | **sum** | **26** |
* **Grand total tracked: 202.** `git ls-files | wc -l` = 202; the `find` enumeration equals it.
  Also edited, not added: `Cargo.toml` (workspace member), `Cargo.lock`, `crates/nova-ir/src/validate.rs`
  (the P-W2 positivity threshold relaxed to presence-only in P-W4, then **reverted** by the acceptance
  decision of 2026-11-13 — the strict rule `Some(n)` with `n > 0` stands; `STATE.md` `O-phase2-03`),
  `crates/nova-ir/tests/validator.rs` (one test added), the DEBUG section of the `.nir` layout
  (extended with the provenance block; `STATE.md` `O-phase2-02`/`O-phase2-04` record the adopted
  readings), and the `nova-conformance` manifest (path dependencies on `nova-ir` and `nova-vm`).
* The verification procedure of the manifest (§8) holds at this commit: 202 tracked files, no
  empty file, no `.nir` anywhere in the tree, no Phase 0 file removed.

## 5. What Phase 2 did NOT establish

Statements this report does **not** make, and no document of this phase may be read to make:

* **No IR is built from a request.** Nothing lowers a validated Structured Request into an IR
  module. The module model exists; the IR builder does not (Phase 3).
* **No optimisation pass exists.** The catalogue is metadata; no pass runs.
* **No engine, kernel, SIMD path, scheduler or runtime exists.** `nova-vm` is an oracle over a
  few in-memory values — it is not the native path, and agreeing with it proves nothing about
  any future kernel (ADR-0025 is explicit about this).
* **No provenance is produced from a request.** The provenance records exist as a surface —
  format, round-trip, trace attach — but nothing in this phase creates them from a live request
  (that is Phase 3's IR builder's obligation).
* **No benchmark has been run.** No number appears here; ADR-0011's numeric thresholds remain
  unratified (`STATE.md` `O-03`); the Phase 2 criteria are functional.
* **No `.nir` file exists anywhere.** The container exists as in-memory bytes; the format has no
  on-disk user at this commit.
* **Phase 3 has not begun.** Phase 2 is accepted (2026-11-13); Phase 3 opens only on the project
  lead's explicit order, and no document of this phase authorises it.

## 6. Open issues

As recorded in `STATE.md` §4; the ones this phase carries:

| # | Issue | Effect on Phase 2 |
|---|---|---|
| `O-phase2-02` | Two internal tensions in `spec/ir/nir-format.md` (§5/§11.5 entry size; §6.10's self-referential digest) — resolved by the P-W3 readings | **Closed 2026-11-13** — the project lead accepts the adopted `.nir` readings (32-byte entries; the CHECKSUM algorithm as implemented); any future formal revision of the format specification belongs to the spec first, not the code |
| `O-phase2-03` | P-W2 rejected a static bound of zero (`NOVA5012`); P-W4 relaxed to presence-only; the lead ruled on 2026-11-13 that bounds must be `Some(n)` with `n > 0` | **Closed 2026-11-13** — the strict-positive rule is restored (`validate.rs` reverted, tests updated); zero is rejected with `NOVA5012` exactly as the original P-W2 rule |
| `O-phase2-04` | No term «semantic checksum» exists in the adopted specification; the canonical comparison excludes DEBUG; the container `CHECKSUM` verifies every preceding byte including DEBUG | **Open** — recorded 2026-11-13 and left pending: the lead has not decided; nothing in this report or in the code resolves it |
| `O-03` | ADR-0011 numeric thresholds unratified | Phase gates remain functional, not numeric |
| `O-13` | Spec documents' Status fields still read Proposed | No document was edited to claim a ratification not given |

`O-phase2-01` is closed (the crate stays `nova-ir`). `O-01`…`O-21` and `O-phase2-01` are carried
verbatim from `STATE.md` §4; only the rows above bear on this phase. No open issue blocks the
**review** of this phase; none is closed by it.

## 7. Entry conditions for Phase 3 — none of which are present now

`ROADMAP.md` Phase 3 («Request→IR Builder and Benchmark Harness») opens on the project lead's
order. Phase 2 is accepted, but **Phase 3 is not opened by this acceptance**; its tasks remain
unauthorised until the project lead orders them. The state of the phase today is:

* **Phase 3 is not ordered.** The project lead has not ordered it; this delivery does not order
  it and does not pre-authorise any of its tasks.
* **The benchmark harness does not exist.** No catalogue, no run id, no result artefact; ADR-0011
  thresholds are unratified (`O-03`).
* **The request→IR builder does not exist.** No request produces a module; no provenance flows
  from a request field to an op today.
* **No optimiser pass exists**, with no correctness obligation and no measurement entry
  (`COMPILER_SPEC.md` §5 rules 1–3).
* **No engine or kernel exists**, and the reference is explicitly not one.

Phase 3 may be ordered by the project lead **if and when they choose to accept Phase 2 and open
Phase 3**; nothing in this report decides that, pre-approves it, or starts it.

## 8. Explicit statement

**Phase 2 is accepted — by the project lead, explicitly, 2026-11-13, on the strength of the exit
criteria in §3. Phase 3 has not begun and does not begin without an explicit order from the project
lead. This acceptance covers the IR core (lattice, module model, validator, `.nir` container, the
`nova-vm` reference interpreter) and nothing else: no engine, no kernel, no runtime, no optimisation
pass, no benchmark, no request→IR path, no capability beyond the tested evidence, and no `.nir`
file anywhere. The tests say what they say; nothing else is true here.**
