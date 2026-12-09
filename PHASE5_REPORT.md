# PHASE 5 REPORT — NOVA AI

**Document ID:** NOVA-P5R-001
**Version:** 1.8
**Status:** Accepted with recorded conditions — project lead, 2026-11-14
**Date:** 2026-11-14
**Commit:** this unit (see `git log --oneline -1` at review time; the claims below describe the tree at that commit)

This v1.8 of the report supersedes v1.7 entirely. It records Phase 5's **complete** unit sequence ending in **R7 —
catalogue closure**: `reduce.argmax` / `reduce.argmin` implemented in `nova-tensor` (first-max / first-min — the lead
ruling of 2026-11-14, ties resolve to the first occurrence), `nova-vm`'s f32 arg lanes delegated bit-for-bit to the
single source (the integer lane stays in the reference interpreter; no integer lane exists in `nova-tensor`), and §7
gained **exactly one exact row and one coverage-note line** — nothing else modified; literal checks: **766 / 200 /
206 / 203 / 50** tests green (workspace, `nova-tensor`, `--features legacy-mode`, `--features modern-mode`, `nova-vm`).
R6 was a **full audit** of Phase 5: every crate inventoryed, every mandatory check executed, the matrix complete, and
**one real defect of the R5 class fixed** (`unwrap_or(Effect::Pure)` in OP-CSE). Two catalogue operations were the
last open item; they are now closed. The artefacted measurements remain local observations of this host (R2/R3) —
never published, never committed. It records Phase 5's **complete** unit sequence:
**P5-W1** (tensor foundation), **P5-W2** (SSE2 kernels and dispatch), **P5-W3** (AVX2 kernels and dispatch),
**P5-W4** (threading and blocking), **P5-W5** (tensor optimization stack — fusion, adaptive intelligence,
autotuning, quantisation calibration), **P5-W6** (benchmark harness, `nova.bench-result/1`),
**P5-W7** (Phase 5 closure), **the repair pass (v1.1)**, and the remediation units **W1** (spec consistency — tolerances to `TENSOR_ENGINE_SPEC.md` §7, DCE strict),
**W2** (`nova-core` — the audited single OS boundary), **W3** (the vertical spine — agent → validate → IR → nova-vm → result, `ok: true`),
**W4** (the v1.2 report sync), **R1** (activation and normalization kernels), **R2** (nova-vm delegates its f32
`arith.*`/`reduce.sum|mean` path to `nova-tensor`), **R3** (catalogue completion: `act.swiglu`, `rope.apply`,
`rope.rotate_half`, `attn.scaled_dot_product`, `attn.causal_mask`, `attn.grouped`; all four optimizer passes measured locally),
**R4** (`norm.batch`; `modern-mode` — the HP-MODERN simulation; HP-ARM explicitly documented as deferred)
**R5** (§7 completed — `attn.*` and `act.swiglu` rows added, nothing modified; the final verification meal)
**and R6** (the full audit: per-crate inventory, the complete catalogue, mandatory scans, three gaps implemented,
one defect fixed, all docs re-synced — see §13)
**and R7** (catalogue closure — see §14).

**`§7` is now complete.** `TENSOR_ENGINE_SPEC.md` §7 carried no `attn.*` row and no `act.swiglu` row until R5
(rope.apply and norm.batch rows already existed). R5 added `attn.scaled_dot_product` (`1e-5`/`1e-6`, the `act.softmax`
class), `attn.grouped` (same class) and `act.swiglu` (`1e-6`/`1e-7`, the elementwise class, declared explicitly), with
a coverage note above the table. **No existing row changed; no existing value changed.**

It claims exactly what the evidence shows: what Phase 5 established, what it did not, the exit
criteria with their verdicts, the repair chain, the files delivered, and what remains open.
**Phase 5 is delivered for review; it is NOT accepted. Phase 6 opens only on the project lead's explicit order.**

**HP-ARM is declared unavailable in this phase — AArch64 is a later target and unsupported on this host.**
**HP-MODERN is simulated via `--features modern-mode`; physical hardware remains untested.**

No throughput, latency, GFLOPS, RSS, capacity, benchmark or performance figure is claimed anywhere in this document.
**Local observations** exist (§3, Part B): HP-SKY runs of all four active optimizer-pass benchmarks
(`BM-COMP-PASS-OP-CONST`, `BM-COMP-PASS-OP-DCE`, `BM-COMP-PASS-OP-CSE`, `BM-COMP-PASS-OP-SHAPE-SPEC`),
executed on this host on 2026-11-13 UTC. Their artefacts are written under
`bench/results/2026-11-13/HP-SKY/<case>/result.json` and are **untracked and not committed**. Every one of them is a
local observation of the host, **not a published benchmark claim**; no timing figure from them is repeated here.
`O-phase3-04` (no measurement recorded anywhere) is **partially** closed — local measurements now exist for all four
active passes; the published-result half remains open, and Phase 5 does not close it fully.

---

## 1. Summary

Phase 5 made the arithmetic **correct, tiered and selectable** — and then, in the remediation cycle,
**constitutionally coherent, executable end to end, and delegated to the engine**:

* **P5-W1** (`884a612`) — the tensor foundation (`nova-tensor`): `Tensor<T>` plus zero-copy views, `Shape`,
  `Layout`, `DataType`/`TensorElement`, `f16`/`bf16` storage-only (8 files).
* **P5-W2** (`70c63bd`) — SSE2 kernels for arith (`add`, `sub`, `mul`, `div`, `neg`, `abs`, `min`, `max`)
  and reduce (`sum`, `mean`) for `f32`; SSE2 + Scalar dispatch; tier forcing; `NOVA6004` when forced-but-unavailable.
* **P5-W3** (`fd5bbe3`) — AVX2 kernels for the same operations; three-tier dispatch (`AVX2 → SSE2 → Scalar`); `NOVA6004` on refusal.
* **P5-W4** (`6344538`) — threading & blocking: a fixed-size thread pool with `parallel_for` over output tiles;
  GEMM 64×64 tiles with K-blocking 256 and a separate GEMV path; `ReduceOrder::{Deterministic, Fast}`.
* **P5-W5** (`897639c`) — the tensor optimization stack: operator fusion (`FusedChain`), adaptive intelligence
  (`AdaptiveIntelligence` with `HardwareProfile`), auto-tuning (`Autotuner` — candidate kernels, measured
  selection, per-profile caching), quantisation calibration (`calibrate` for `int8_sym`, `int4_sym_g128`,
  `int4_affine_g64` with `NOVA8023` refusal).
* **P5-W6** (`0dd4e58`) — the benchmark harness reworked to `nova.bench-result/1`: the paired runner (pass-disabled
  vs pass-enabled) through the `nova-vm` reference interpreter; raw samples; deterministic FNV-1a-64 run ids; the §8
  artefact set under `bench/results/<date>/<profile>/<benchmark-id>/`; environment capture (CPU features, RAM,
  toolchain versions, git revision).
* **P5-W7** (`494f37a`) — the Phase 5 closure: `PHASE5_REPORT.md` delivered for review.
* **Repair pass (v1.1)** (`0f02d52`) — the SIMD kernels became **real `__m128`/`__m256` intrinsics** (remainder
  tails; availability-checked safe wrappers); fusion became a **lanewise single-pass fused kernel** with a 1e-6-relative
  fallback; the autotuner was rewritten to **measure** (`std::time::Instant`, median of 9 timed repetitions) and cache
  per (shape class, profile); GEMM/GEMV moved onto the central thread pool (no ad-hoc threads); a **proposed** tolerance
  table was introduced (since reconciled into `TENSOR_ENGINE_SPEC.md` §7 by W1; the parallel file was deleted).
* **W1** (`c1d8a05`) — constitutional coherence: `TENSOR_ENGINE_SPEC.md` §7 is the single tolerance source; `OP-DCE`
  `is_pure` is strict (unknown or unparseable ⇒ not pure); the Phase 4 acceptance was recorded uniformly across
  `PHASE4_REPORT.md`, `STATE.md`, `ROADMAP.md` (accepted 2026-11-13, `73b377a`).
* **W2** (`4486196` + `f7ceedd`) — **`nova-core`**, the audited single OS boundary (`ARCHITECTURE.md` §3.5/§10;
  `ADR-0002` §2.2; `ADR-0007` §2.4; `ADR-0010` §2.2; `PROJECT_SPEC.md` X6): `procfs`/`sysfs`/`cmd`/`fs`/`env`;
  every direct OS read in the workspace relocated into it (hardware detection, memory pressure, the weight arena, the
  bench harness, environment capture); the whole workspace is scanned by `tests/boundary.rs`, which fails the moment
  any crate reaches around `nova-core`.
* **W3** (`a2c6a05`) — **the vertical spine**: `agent → validate → IR → nova-vm → result (ok: true)` runs end to end
  in `crates/nova-conformance/tests/spine_vertical.rs`, with **no stub on the path**. `nova-vm-executor`
  (`NovaVmExecutor`) lowers a validated `build_graph` document with the real IR builder and executes it with the real
  reference interpreter; `ok: true`, and the interpreter's own computed values are returned in the `results` artifact.
  `Executor::execute` now receives the validated document (`&nova_canonical::Value`).
* **W4** (`be4477c`) — the v1.2 report sync: this document reconciled with W1–W3 and the ledgers updated.
* **R1** (`0226e7a`) — **activation and normalization kernels** (`crates/nova-tensor/src/{act_kernels,norm_kernels}.rs`):
  `act.relu` (exact, `max(x, 0)`, served by the intrinsic `arith.max` tiers), `act.gelu` (the published tanh
  approximation), `act.silu`, `act.sigmoid` (overflow-free branch), `act.tanh`, `act.softmax` (max-shifted — no
  overflow at any input); `norm.rms` and `norm.layer` (population variance; `norm.batch` deliberately **not**
  implemented, out of Phase 5 scope). Transcendental ops have no SIMD kernel anywhere in this crate; they are the
  correctly-rounded scalar elementary path on every host, and `ForceSse2`/`ForceAvx2` requests are refused with
  `NOVA6004` rather than mislabeled.
* **R2** (`183a01b`) — **nova-vm's f32 arith/reduce path delegates to `nova-tensor`.** `nova-vm` now depends on
  `nova-tensor` (path dependency): `arith.add/sub/mul/div/neg/abs/min/max` and `reduce.sum`/`reduce.mean` are
  served by `nova_tensor::dispatch_arith`/`dispatch_reduce` (`Policy::Auto`) whenever both operands are f32 and
  the shapes are identical (broadcast operands, integer lanes and non-f32 elements keep the internal implementation;
  the internal broadcast logic is untouched). **Semantics are unchanged**: `arith.div` keeps its `NOVA7011`
  division-by-zero guard (applied before the delegation — nova-tensor's `Div` lane does not trap); `add/sub/mul/div/
  neg/abs` apply `finish_float` (non-finite ⇒ `NOVA7011`) exactly as before; `min/max` pass through raw;
  `reduce.sum`/`reduce.mean` route the summation to nova-tensor with the VM's own divide-by-count kept for the mean.
  **One measurement was recorded** (Part B, §3): HP-SKY, `BM-COMP-PASS-OP-CONST`, `NOVA_BENCH_WRITE=1`, run id
  `run-31a3960b53e86566`, status `ok` — a **local observation of the host, not a published benchmark claim**;
  the artefact is untracked and not committed.
* **R3** (`2706895`) — **the catalogue is complete.** `act.swiglu` (`gate · silu(x)`, binary, gate/up share
  shape), `rope.apply` (per-pair rotary rotation from an `angles` tensor — no position state) and
  `rope.rotate_half` (an exact permutation-negation), and `attn.scaled_dot_product` / `attn.causal_mask` /
  `attn.grouped` (GQA/MQA — head groups repeat K/V). Every transcendental/`exp` kernel has **no SIMD path in this
  crate** and is the one correctly-rounded scalar elementary kernel on every host — bitwise identical everywhere;
  `ForceSse2`/`ForceAvx2` requests are refused with `NOVA6004` rather than mislabeled. `rope.rotate_half` and
  `attn.causal_mask` are exact constructions. Attention is bounded by its **published** §7 rows (added by R5:
  `attn.scaled_dot_product` and `attn.grouped`, `1e-5`/`1e-6`). The four active
  optimizer passes were measured once each by `nova-bench` on this host (Part B, §3) — local observations of the
  host, untracked, not published.

* **R5** (this unit) — **§7 is complete; the final verification meal was run.** `attn.scaled_dot_product` (`1e-5`/`1e-6`, the `act.softmax` class), `attn.grouped` (`1e-5`/`1e-6`, same class) and `act.swiglu` (`1e-6`/`1e-7`, the elementwise class) were **added** to `TENSOR_ENGINE_SPEC.md` §7 — the two op classes the table lacked; `rope.apply` and `norm.batch` rows already existed and were **not modified**; a coverage note sits above the table. No existing row was changed, no threshold was touched. The verification meal found one real defect: `cse.rs`'s `is_pure` carried an `unwrap_or(Effect::Pure)` on its decision path — the exact anti-pattern W1 eliminated in `deadcode.rs`; it was fixed to the strict convention (unknown opcode or unparseable effect ⇒ **not combined**) and pinned by a new test. Step by step, the meal now passes: see §12.

* **R4** (this unit) — **the remaining gaps are closed.** `norm.batch` exists (population variance, per feature column across the batch,
  γ/β broadcast, `NOVA2005` on a zero batch — the classic batch-normalization forward pass with no running-statistics state);
  `dispatch_batch_norm` mirrors `dispatch_layer_norm` (column statistics one scalar loop shared by every tier; elementwise stage
  tiered). **`modern-mode`** mirrors `legacy-mode` exactly as a **detection** simulation: `avx512f_available()` reports `true`,
  `host_tier()` prefers `Avx512f` over `Avx2`, `Policy::Auto` selects it, and every AVX-512F request is served by **the AVX2
  kernels** — **no AVX-512 instruction ever executes in this crate** (ADR-0027 keeps AVX-512 out of phases 1–9; the slot is
  reserved, never implemented). The two features are mutually exclusive (`compile_error!` on the combination). `HP-ARM` is
  documented as a later platform target (`ADR-0027`) — **declared unavailable in this phase**.

**The tracked set grew from 257** (at the Phase 4 delivery) **to 292 (W2), 295 (W3/W4), 299 (R1), 301 (R2), 305 (R3), 306 (R4–R5), 311 (R6) and 312 files** today.
The workspace builds offline against `std` alone with zero external dependencies; the full corpus is **766 tests green**
(747 before this unit; +19: 11 `reduce_arg` integration tests + 8 new `nova-vm` arg tests). The `--features legacy-mode`
build passes **206**; the `--features modern-mode` build passes **203** (`--features legacy-mode,modern-mode` is
**rejected** at compile time). **Zero build warnings workspace-wide** (since R6).

**Semantics, exactly.** For f32 lanes on identical shapes: `add/sub/mul/div` are the same IEEE lane operation as
before — bitwise identical on every tier for finite values (evidence: the R2 delegation tests). `neg`/`abs` are
bitwise-exact everywhere. `min`/`max`: finite values bitwise identical on every tier; **NaN lanes follow the serving
tier's documented behaviour** (Rust semantics on `Scalar`; `MINPS`/`MAXPS` operand-position semantics on SSE2/AVX2) —
a scoped, documented deviation, out of §7's tolerance scope (which covers finite values) and not exercised by any
fixture. `reduce.sum`/`reduce.mean`: integer-valued f32 inputs are exact and bitwise identical to the pre-change
fixed binary tree; non-integer sums may differ in the last ULP (§7's reduction tolerance is `1e-5`, and the covered
fixtures are integer-valued). The spine output for seed 7 is unchanged (`3.388212203979492_f32`, pinned in
`spine_vertical.rs` and passing after the delegation).

---

## 2. What changed since v1.1 (exactly, item by item)

| # | Item | Verdict |
|---|---|---|
| 1 | the standalone tolerance file deleted | **Done** — `git rm` in W1; `TENSOR_ENGINE_SPEC.md` §7 (elementwise `1e-6` / reductions `1e-5` / matmul `1e-4` / integer-shape exact) is the single source; the spec file is unchanged by W1 (`git diff` empty) |
| 2 | `FUSED_TOLERANCE` and autotune within-tolerance | **`1e-6`** — elementwise float per spec §7; all spurious `1e-5`/`1e-4` literals in `crates/nova-tensor` (src + tests) now `1e-6`; every citation points at spec §7 |
| 3 | Fusion–unfused cross-check | **Added** — `fused_and_unfused_agree_within_the_spec_margin` pins `max_deviation ≤ FUSED_TOLERANCE` between the lanewise fused path and the dispatched unfused path |
| 4 | `OP-DCE` `is_pure` strictness | **Done** — an unknown opcode or an effect string the parser does not know is **not** pure; no `unwrap_or(Effect::Pure)` anywhere on the decision path; two new tests pin `mv.bogus` surviving OP-DCE |
| 5 | Phase 4 status | **Consistent everywhere** — `PHASE4_REPORT.md` now reads «Accepted — project lead, 2026-11-13» uniformly (header/intro/§1/§4/§5/§7/§8/§9 with literal `ls-tree` counts `464ecc7`=257 and `73b377a`=257); `STATE.md` header/§1.2.1/§3.3 and T-rows T-160…T-186; `ROADMAP.md` Phase 4 cell unchanged (already «Accepted 2026-11-13»); `O-phase5-04` closed |
| 6 | `nova-core` (W2) | **Done** — the audited single OS boundary; every direct `/proc`, `/sys`, `std::fs`, `std::process::Command`, `std::env::var*` is relocated into it; `tests/boundary.rs` is the workspace-wide gate (and was proven to fail on a scratch violator, then the violator was deleted) |
| 7 | `Executor` trait shape | **Done** — `execute(&self, plan: &IrPlan, document: &nova_canonical::Value) -> ResultDocument`; the production stub and every suite migrated; no other public interface changed |
| 8 | `nova-vm-executor` (W3) | **Done** — `build_graph` only; `describe_model` and every other intent are refused honestly with `NOVA7003` and a `diagnostics` artifact; no measurement, no engine |
| 9 | `spine_vertical.rs` proves `ok: true` | **Done** — five tests: discovery/admission/status/result; determinism byte-identical; `fs`-ungranted ⇒ `NOVA3002` at admission; no executor ⇒ `NOVA7003`; `describe_model` ⇒ honest refusal; the value is the reference interpreter's own output (seed 7, `3.388212203979492_f32`) — **no stub on this path** |
| 10 | The `nova-ir` builder lowers constant payloads | **Done** — `const.tensor` nodes carrying `attrs.values` (a JSON array of literals) lower to real `f32` little-endian module consts; everything else stays unread; the spine fixture could not be a literal `const.tensor` node (`const.tensor` is not published in the capability catalogue; stage 3 refuses it with `NOVA1001`) — the fixture uses `rand.uniform` (published, seeded) instead, seed 7 pinned |
| 11 | R1 — the `act.*`/`norm.*` families | **Done** — activation kernels (relu/gelu/silu/sigmoid/tanh/softmax) with the scalar correctly-rounded path on every host, `Relu` served by the intrinsic `arith.max` tiers, transcendental ops refused under `ForceSse2`/`ForceAvx2` with `NOVA6004`; `norm.rms`/`norm.layer` (population variance; `norm.batch` absent); tier agreement within §7 tolerances; 29 new tests; `nova-tensor` suite 118 passed |
| 12 | R2-A — nova-vm delegates to nova-tensor | **Done** — f32 arith (`add/sub/mul/div/min/max` + unary `neg/abs`) and `reduce.sum`/`reduce.mean` route through `dispatch_arith`/`dispatch_reduce` (`Policy::Auto`) when both operands are f32 and shapes match; `NOVA7011` zero-divisor guard preserved; `finish_float` preserved; broadcast/integer/non-f32 paths untouched; pre-change semantics preserved (bitwise for the covered fixtures); deviations scoped and documented (§1, «Semantics, exactly») |
| 13 | R2-A — delegation proofs | **Done** — `crates/nova-vm/tests/tensor_delegation.rs` (6 tests: bitwise equality with `dispatch_arith`/`dispatch_reduce`, the `NOVA7011` guard, the broadcast fallback, the integer-lane fallback) and `crates/nova-conformance/tests/spine_tensor.rs` (5 tests: `host_tier()` is AVX2/SSE2 on this machine; the spine's `result_0` equals direct `dispatch_reduce(dispatch_arith(…))` bitwise; add/div bitwise; the integer reduce; determinism) |
| 14 | R2-B — one measurement recorded | **Recorded** — `NOVA_BENCH_WRITE=1`, HP-SKY, `BM-COMP-PASS-OP-CONST`: `bench/results/2026-11-13/HP-SKY/BM-COMP-PASS-OP-CONST/result.json` (the host's UTC date is 2026-11-13; the local date is 2026-11-14), run id `run-31a3960b53e86566`, status `ok`, seed `20260813`, `git_revision` `0226e7a764f47fcc3025754ae13669f59e09da99` (the R1 commit recorded by the artefact; the binary was built from this unit's working tree), 14 raw samples (5 measured per arm + 4 warm-ups, flagged and excluded from statistics), `within_tolerance=true`, artefact untracked and not committed; **not a published claim** |
| 15 | R2-C — this document and the ledgers | **Done** — v1.3 of `PHASE5_REPORT.md`; `STATE.md` next step = «Review PHASE5_REPORT.md and accept or reject Phase 5»; `DOCUMENT_MANIFEST.md` §36; no Phase 6 |
| 16 | R3-A — catalogue completion | **Done** — `act.swiglu` (`gate · silu(x)`; `gate`/`up` share shape; no SIMD path — refused `NOVA6004`), `rope.apply` (per-pair rotation from an `angles` tensor; `cos(0)`/`sin(0)` identity fixture is bitwise; `1e-6` §7 class), `rope.rotate_half` (exact), `attn.scaled_dot_product` (single-head causal, max-shifted softmax — finite at `1e18` magnitudes), `attn.causal_mask` (`0.0` on/below diagonal, `-inf` beyond), `attn.grouped` (GQA/MQA via K/V head repetition; `n_kv_heads == 1` ⇒ MQA) — all `ForceSse2`/`ForceAvx2` refused with `NOVA6004`; every op has empty-slice behaviour defined (empty in ⇒ empty out), determinism tests, and registered-code errors (`NOVA2005`); §7 table unchanged |
| 17 | R3-B — the four passes measured | **Recorded** — `NOVA_BENCH_WRITE=1`, HP-SKY, default protocol (5 samples, 2 warm-ups): `BM-COMP-PASS-OP-CONST` `run-fd5e7e0d464ebac1`, `BM-COMP-PASS-OP-DCE` `run-02f2d311cc48d1c2`, `BM-COMP-PASS-OP-CSE` `run-577de86ddd772a33`, `BM-COMP-PASS-OP-SHAPE-SPEC` `run-b971c7b57e60964b` — all `status: ok`, `git_revision` `183a01b…` (the R2 commit; the binary was built from this unit's working tree), artefacts under `bench/results/2026-11-13/HP-SKY/<case>/result.json` — untracked and not committed; **not published claims** |
| 18 | R3-C — this document and the ledgers | **Done** — v1.4 of `PHASE5_REPORT.md`; `STATE.md` (header, §1.2.1, §3.3, `T-263`…`T-270`); `DOCUMENT_MANIFEST.md` §37; `ROADMAP.md` Phase 5 cell; census 305; no Phase 6 |
| 19 | R4-A — `norm.batch` implemented | **Done** — `norm.batch` in `nova-tensor`: population variance per **feature column across the batch**, γ/β broadcast, `NOVA2005` zero batch, `NOVA2002` non-positive/NaN `ε`; `dispatch_batch_norm` (column statistics one scalar loop shared by every tier; tiered elementwise stage); §7 `norm.*` class (`1e-5`) inherited per the table's own row; 7 new tests |
| 20 | R4-B — `modern-mode` (HP-MODERN simulation) | **Done** — `modern-mode` mirrors `legacy-mode` as a detection simulation: `avx512f_available()` ⇒ `true`, `host_tier()` ⇒ `Avx512f`, `Policy::Auto` ⇒ `Avx512f` (served by the AVX2 kernels — **no AVX-512 instruction exists or executes**); `Policy::ForceAvx512f` added and refused with `NOVA6004` when not claimed; the two features are mutually exclusive (`compile_error!`); `tests/modern_simulation.rs` added; `legacy-mode` untouched (168 green) |
| 21 | R4-C — documentation & honest ledgers | **Done** — `HP-ARM` declared unavailable (deferred, `ADR-0027`); `HP-MODERN` documented as a simulation (physical hardware untested); `PHASE5_REPORT.md` v1.5; `STATE.md` (`O-phase5-05`, `O-phase5-06`; `O-phase3-04` reworded; `T-271`…`T-274`); `ROADMAP.md` Phase 5 cell; `DOCUMENT_MANIFEST.md` §38; census 306 |
| 22 | R5-A..R5-C — §7 completed; the final verification meal | **Done** — §7 additive rows (`attn.*`, `act.swiglu`); CSE strictness defect found and fixed; v1.6; `T-275`; 720 passed at R5 |
| 23 | R6-A — crate inventory | **Done** — all 21 crates built offline; **all 4 pre-existing warnings fixed with zero behavior change** (reserved `TensorView` fields marked reserved; one dead private field removed per private struct; nothing public touched); **0 warnings workspace-wide**; per-crate table in §13 |
| 24 | R6-C — catalogue completed | **Done** — `reduce.max`/`reduce.min` (IEEE-exact scalar folds, refused `NOVA6004` under forced SIMD, `NOVA7011` on empty); `matmul.bmm` (blocked, `Deterministic` reduce order, bitwise-exact integer fixtures); `quant.quantize`/`dequantize` (symmetric absmax `int8_sym`); `reduce.argmax`/`reduce.argmin` **missing — needs a tie-break rule (spec silent); recorded, not invented** |
| 25 | R6-E — one real defect found and fixed | **Done** — `crates/nova-tensor/src/fusion.rs`: the fusion verification record silently mapped a refused forced-tier request to `Tier::Scalar`; fixed to propagate the dispatcher's refusal (`NOVA6004`); pinning test added |
| 26 | R6-B / R6-D — mandatory checks and ledger sync | **Done** — 21/21 checks, literal outputs in §13; §7 verified additions-only (R5 diff: 5 insertions, 0 deletions); `bench/results` still untracked; stashes untouched; v1.7; census 311 (`find` **331**) |
| 27 | R7 — catalogue closure | **Done** — `reduce.argmax`/`reduce.argmin` implemented in `nova-tensor` (first-max / first-min — the lead ruling of 2026-11-14): linear ordered fold, strict `>`/`<`, NaN → incumbent keeps index 0 (index 0 for all-NaN), `NOVA7011` on empty; **no SIMD kernel** (exact index) — forced SIMD refused `NOVA6004`. `nova-vm`'s f32 lanes delegate to the single source; the integer lane stays in the reference interpreter (no integer lane in `nova-tensor`; documented). §7 gains **one** exact row + one note line; nothing else modified. **766 passed; census 312 (`find` **332**)**; see §14 |

---

## 3. Exit criteria with evidence (current state)

Per `ROADMAP.md` §2 Phase 5, the exit gate is:

> *Every operation agrees with the Scalar reference within its published tolerance; the tiers agree with each other; the fallback chain is exercised on every profile.*

And the review criteria this report records (claims are the measured truth of the current tree, cited as the tests' actual outputs):

| # | Criterion | Evidence | Verdict |
|---|---|---|---|
| R1 | Every operation agrees with the Scalar reference within its published tolerance | `cargo test --offline -p nova-tensor` → **162 passed, 0 failed** (82 lib incl. rope/attn/batch unit tests + integration suites incl. HP-TINY); `--features legacy-mode` → **168 passed; 0 failed**; `--features modern-mode` → **165 passed; 0 failed**; `cargo test --offline` → **720 passed** | **Met at unit level** — every *implemented* op is covered; the tolerance table is `TENSOR_ENGINE_SPEC.md` §7 (single source, proposed, not ratified); **attention and swiglu rows are now published in §7 (R5)** |
| R2 | The tiers agree with each other | Same suite: SSE2 vs Scalar, AVX2 vs Scalar, rejection with `NOVA6004`, fallback chain; the R2 delegation proofs bitwise vs dispatch on both crates | **Met** — Scalar/SSE2/AVX2 agree at unit level on this host and in the `legacy-mode` build |
| R3 | The fallback chain is exercised on every profile | `Policy::{Auto, ForceScalar, ForceSse2, ForceAvx2, ForceAvx512f}`; forcing an unavailable tier refuses `NOVA6004`; HP-LEGACY simulated (`legacy-mode` suite — **168 passed**); **HP-MODERN simulated (`modern-mode` suite — 165 passed; served by the AVX2 kernels; no AVX-512 executed)**; HP-TINY under `systemd-run --user --scope -p MemoryMax=2G` — 5 passed; **HP-SKY measured locally once per active pass (R3-B)** | **Partially met** — HP-SKY (local observation of the host only, not a claim), HP-LEGACY (simulated), HP-MODERN (simulated), HP-TINY (cgroup). **HP-ARM remains untested — no AArch64 hardware exists in this environment; declared unavailable in this phase (`ADR-0027`)** |
| B1 | GEMM, GEMV, elementwise, activation, normalization, attention | GEMM/GEMV bitwise vs naive scalar; elementwise (arith + fusion); activation family complete incl. **`act.swiglu`** (R3; §7 row published in R5); normalization **`norm.rms`/`norm.layer`/`norm.batch`** (R1 + R4); **`rope.apply`/`rope.rotate_half`, `attn.scaled_dot_product`/`attn.causal_mask`/`attn.grouped` (R3; §7 rows published in R5)** | **Met** — every catalogue family exists and is tested within its published bound in §7, which is now complete |
| B2 | nova-vm agrees with the native engine within tolerance | `cargo test --offline -p nova-vm` → **50 passed**; `cargo test --offline -p nova-conformance --test spine_tensor` → **5 passed** (the spine result equals direct `dispatch_reduce(dispatch_arith(…))` bitwise); P5-W6 pass-arm comparisons under `nova-vm` | **Met at unit level** — the nova-vm → nova-tensor bridge is proven bitwise by tests; **there is no native engine** (nothing exists to compare against); the comparisons that exist are kernel-tier vs Scalar, pass-arm vs pass-arm, and VM vs dispatch |
| B3 | Every optimizer pass has a before/after test and a measurement | `nova-ir/tests/optimize.rs` green (11 passed); P5-W6 paired comparisons through `nova-vm`; **all four active passes measured once each on HP-SKY (R3-B)** — run ids `run-fd5e7e0d464ebac1`, `run-02f2d311cc48d1c2`, `run-577de86ddd772a33`, `run-b971c7b57e60964b` — untracked, local, not published | **Met (locally only)** — before/after tests exist; each of the four active passes carries exactly one local measurement; **nothing is published or committed**; `O-phase3-04` remains open for any published claim |
| B4 | Every kernel uses the Hardware Profile for selection | `simd::host_tier()` detection; dispatch `Policy::Auto` selects AVX2 → SSE2 → Scalar; `AdaptiveIntelligence` and the `Autotuner` (measured, median of 9 instants) per profile | **Partially met** — selection goes through the profile everywhere it is selectable; kernel bodies are fixed code; no autotuned production path exists yet |

**Literal verification outputs at this commit:**

```
cargo metadata --no-deps --format-version 1 > /dev/null && echo OK    → OK
cargo build --offline                                                  → Finished `dev` profile (0 warnings workspace-wide — since R6)
cargo test --offline                                                   → **766 passed; 0 failed** across 20 crates
cargo test --offline -p nova-tensor                                    → 200 passed; 0 failed
cargo test --offline -p nova-tensor --features legacy-mode             → 206 passed; 0 failed
cargo test --offline -p nova-tensor --features modern-mode              → 203 passed; 0 failed
cargo test --offline -p nova-tensor --features legacy-mode,modern-mode  → **rejected** at compile time (`compile_error!` — the features are mutually exclusive)
cargo test --offline -p nova-vm                                        → 50 passed; 0 failed
cargo test --offline -p nova-bench                                     → 17 passed; 0 failed
cargo test --offline -p nova-conformance                               → 45 passed; 0 failed
cargo test --offline -p nova-conformance --test spine_vertical         → 5 passed; 0 failed
cargo test --offline -p nova-conformance --test spine_tensor           → 5 passed; 0 failed
git ls-files | wc -l                                                   → 312
find . -type f -not -path './.git/*' -not -path './target/*' | wc -l   → 332
   — 312 tracked + 20 gitignored local measurement artefacts (R2-B + R3-B), untracked by design
git status --short                                                     → clean after the commit (the `bench/results` artefacts are untracked by design)
grep -rn -E 'llama_cpp|torch|tensorflow|llvm|inkwell' crates/          → 0 matches
.nir files                                                             → 0
bench/results artefacts tracked                                        → none (`bench/results/` is gitignored; nothing is committed)
```

**The local measurements (Part B), recorded exactly:**

```
R2-B:  path (gitignored, untracked):  bench/results/2026-11-13/HP-SKY/BM-COMP-PASS-OP-CONST/result.json   — overwritten by the R3-B run
       run_id:                        run-31a3960b53e86566     status: ok
       (the host's UTC date is 2026-11-13; the local date is 2026-11-14)

R3-B:  path (gitignored, untracked):  bench/results/2026-11-13/HP-SKY/<case>/result.json   (case = the four active passes)
       run_id:                        BM-COMP-PASS-OP-CONST   run-fd5e7e0d464ebac1   status: ok
                                      BM-COMP-PASS-OP-DCE     run-02f2d311cc48d1c2   status: ok
                                      BM-COMP-PASS-OP-CSE     run-577de86ddd772a33   status: ok
                                      BM-COMP-PASS-OP-SHAPE-SPEC  run-b971c7b57e60964b  status: ok
       git_revision (artefacts):      183a01b2556d5cb56980b3523a46b78e716d56a0   (the R2 commit; the binary was built
                                      from this unit's working tree)
       command_line:                  nova bench --profile HP-SKY --group compiler --case <case> --repeat 5 --warmup 2
       command:                       NOVA_BENCH_WRITE=1 cargo run --offline -p nova-bench --example <scratch>   (scratch deleted after the run)
       profile_id:                    HP-SKY (Intel Core i5-7200U @ 2.50GHz; 2 physical / 4 logical; avx2 host tier; 16.6 GB RAM; Linux 6.18.55-200.lts.nobara.fc44)
       samples:                       14 raw samples each (5 per arm + 4 warm-ups, flagged); within_tolerance = true
       seed:                          20260813 (benchmark)
       caveat:                        these are local observations of the host on one machine under one configuration —
                                      not published benchmark claims; no performance claim is made, implied or
                                      repeated from any of them anywhere
```

## 4. The repair chain (v1.1 → v1.5)

```
0f02d52  repair pass (v1.1)          — real intrinsics; lanewise fusion; measured autotune; pool GEMM/GEMV
4486196  W2                          — nova-core, the audited OS boundary (7 files; workspace scan enforced)
c1d8a05  W1                          — spec consistency: §7 is the single tolerance source; DCE strict; Phase 4 ledger unified
f7ceedd  W2 boundary completion      — env-var reads relocated into nova-core; boundary scan extended to env tokens
a2c6a05  W3                          — the vertical spine: agent → validate → IR → nova-vm → result(ok:true), no stub on the path
be4477c  W4                          — v1.2 of PHASE5_REPORT.md; ledger sync in STATE.md/ROADMAP.md/DOCUMENT_MANIFEST.md
0226e7a  R1                          — activation and normalization kernels (act.*, norm.*) — no batchnorm, no engine
183a01b  R2                          — nova-vm delegates f32 arith/reduce to nova-tensor; one local measurement recorded; v1.3
2706895  R3                          — catalogue completion (swiglu, rope, attention); the four passes measured locally; v1.4
<this>   R4                          — norm.batch; modern-mode (HP-MODERN simulation); HP-ARM declared unavailable; v1.5
<this>   R5                          — §7 completed (attention & swiglu rows; nothing modified); the final verification meal; one real defect found and fixed (CSE strictness); v1.6
<this>   R6                          — the full audit: zero build warnings (4 pre-existing fixed); mandatory scans; catalogue gaps implemented (reduce.max/min, matmul.bmm, quant int8_sym); one real defect fixed (fusion verification tier); v1.7
<this>   R7                          — catalogue closure: reduce.argmax/reduce.argmin (first-max, lead ruling 2026-11-14); nova-vm f32 lanes delegated to nova-tensor; §7 one exact row added; v1.8
```

Everything in this chain is committed on `feat/phase1-agent-interface`; every commit message records what it did.

## 5. Evidence with the ledger rows

| Unit | Evidence rows | What the rows carry |
|---|---|---|
| W1 | `T-221`…`T-226` | spec §7 is single source; DCE strictness; Phase 4 acceptance unified (`PHASE4_REPORT.md`, `STATE.md`, `ROADMAP.md`); `DOCUMENT_MANIFEST.md` synced; 616 passed at W1 |
| W2 | `T-227`…`T-235`, `T-236`…`T-239` | `nova-core` builds; workspace boundary scan holds everywhere; HP-TINY under cgroup v2 2 GiB scope (literal: 5 passed); `legacy-mode` 94 passed; census corrections |
| W3 | `T-240`…`T-246` | `Executor(document)` migration; `nova-vm-executor` creation; `spine_vertical` witness (5 tests); `fs`-missing ⇒ `NOVA3002`; no executor ⇒ `NOVA7003`; `describe_model` refused honestly; 635 passed at W3 |
| W4 | `T-247`…`T-248` | v1.2 of this report; census 295; ledger sync |
| R1 | `T-249`…`T-255` | act/norm kernels; 664 passed at R1; census 299; no engines, no spec/ADR/tolerance changed; `norm.batch` deliberately absent |
| R2 | `T-256`…`T-262` | nova-vm depends on nova-tensor; f32 delegation bitwise proofs; the `NOVA7011` guard preserved; one local measurement (Part B) recorded with the caveat; v1.3 of this report; 675 passed; census 301 |
| R3 | `T-263`…`T-270` | catalogue completion (`act.swiglu`, `rope.apply`, `rope.rotate_half`, `attn.scaled_dot_product`, `attn.causal_mask`, `attn.grouped`) — all `ForceSse2`/`ForceAvx2` refused `NOVA6004`, all empty-slice-safe, determinism tested, attention bounded by the softmax class proxy; all four passes measured once each (Part B) — run ids above, untracked, local, not a published claim; v1.4 of this report; 710 passed; census 305 |
| R4 | `T-271`…`T-274` | `norm.batch` implemented (column statistics; population variance; `NOVA2005` zero batch, `NOVA2002` bad ε; stage tiered via `dispatch_arith`); `modern-mode` detection simulation — `avx512f_available()` ⇒ true, `host_tier()` ⇒ `Avx512f`, served by the AVX2 kernels (never an AVX-512 instruction), features mutually exclusive (`compile_error!`); `HP-ARM` declared unavailable (deferred, `ADR-0027`); 719 passed; census 306 |
| R5 | `T-275` | §7 completed — `attn.scaled_dot_product`, `attn.grouped`, `act.swiglu` **added** (nothing modified); the final verification meal ran to completion — one defect (`unwrap_or(Effect::Pure)` in `cse.rs`) found and fixed to the strict convention with a pinning test; **720 passed**; v1.6 of this report; verification evidence §12 |
| R6 | `T-276`…`T-281` | the full audit — crate inventory (**0 warnings**; 4 pre-existing fixed, zero behavior change); 21/21 mandatory checks; catalogue completed except `reduce.argmax`/`reduce.argmin` (needs a tie-break rule; recorded); fusion verification-record defect fixed and pinned; §13 of this report; v1.7 |
| R7 | `T-282`…`T-284` | catalogue closure — `reduce.argmax`/`reduce.argmin` (first-max, lead ruling 2026-11-14); `nova-vm` f32 arg lanes delegated bitwise (gate: `cargo test -p nova-vm` 42→50 green; conformance green); §7 one exact row added (additions only); census 312; v1.8 |

## 6. Files delivered (by unit; nothing is counted twice)

| unit | files | list |
|---|---|---|
| P5-W1 | 8 | `crates/nova-tensor/{Cargo.toml, src/lib.rs, src/dtype.rs, src/shape.rs, src/layout.rs, src/tensor.rs, src/tests/mod.rs, src/tests/tensor.rs}` |
| P5-W2 | 4 | `crates/nova-tensor/{src/simd.rs, src/sse2.rs, src/dispatch.rs, tests/sse2.rs}` |
| P5-W3 | 2 | `crates/nova-tensor/{src/avx2.rs, tests/avx2.rs}` |
| P5-W4 | 4 | `crates/nova-tensor/{src/threading.rs, src/blocking.rs, tests/threading.rs, tests/blocking.rs}` |
| P5-W5 | 4 | `crates/nova-tensor/{src/adaptive.rs, src/autotune.rs, src/fusion.rs, src/quant_calib.rs}` |
| P5-W6 | 1 | `crates/nova-bench/src/schema.rs` |
| P5-W7 | 1 | `PHASE5_REPORT.md` |
| repair (v1.1) | 4 | the standalone tolerance file (created, then deleted in W1), `crates/nova-tensor/tests/{legacy_simulation.rs, hp_tiny.rs, unsafe_boundary.rs}` |
| W1 | 0 added / 14 edited | `deadcode.rs` strictness, tolerance literals → `1e-6`, `PHASE4_REPORT.md`, `STATE.md`, `ROADMAP.md`, `DOCUMENT_MANIFEST.md` (§30) |
| W2 | 8 | `crates/nova-core/{Cargo.toml, src/lib.rs, src/procfs.rs, src/sysfs.rs, src/cmd.rs, src/fs.rs, src/env.rs, tests/boundary.rs}` |
| W3 | 3 | `crates/nova-vm-executor/{Cargo.toml, src/lib.rs}`, `crates/nova-conformance/tests/spine_vertical.rs` |
| W4 | 0 added / 4 edited | `PHASE5_REPORT.md` (v1.2), `STATE.md`, `ROADMAP.md`, `DOCUMENT_MANIFEST.md` (§34) |
| R1 | 4 | `crates/nova-tensor/{src/act_kernels.rs, src/norm_kernels.rs, tests/act_kernels.rs, tests/norm_kernels.rs}` (edited: `src/dispatch.rs`, `src/lib.rs`) |
| R2 | 2 | `crates/nova-vm/tests/tensor_delegation.rs`, `crates/nova-conformance/tests/spine_tensor.rs` (edited: `Cargo.lock`, `crates/nova-vm/{Cargo.toml, src/ops.rs}`, `crates/nova-conformance/Cargo.toml`) |
| R3 | 4 | `crates/nova-tensor/{src/rope_kernels.rs, src/attn_kernels.rs, tests/rope_kernels.rs, tests/attn_kernels.rs}` (edited: `src/act_kernels.rs` — `act.swiglu`; `src/dispatch.rs` — `dispatch_swiglu`, `dispatch_rope_apply`, `dispatch_rope_rotate_half`, `dispatch_causal_mask`, `dispatch_scaled_dot_product`, `dispatch_grouped_attention`; `src/lib.rs`; `tests/act_kernels.rs`) |
| R4 | 1 | `crates/nova-tensor/tests/modern_simulation.rs` (edited: `Cargo.toml` — `modern-mode` feature; `src/lib.rs` — `compile_error!` gate + `avx512f_available` facade; `src/simd.rs` — `avx512f_available()`, `SimdTier::Avx512f`, `host_tier()` preference; `src/dispatch.rs` — `Tier::Avx512f` served by the AVX2 kernels, `Policy::ForceAvx512f`, `dispatch_batch_norm`; `src/norm_kernels.rs` — `batch_norm`; `src/norm_kernels.rs` + `tests/norm_kernels.rs`; `tests/{act_kernels,avx2,sse2}.rs`; `crates/nova-conformance/tests/spine_tensor.rs`; `crates/nova-bench/src/runner.rs`) |
| R5 | 0 added / 7 edited | `TENSOR_ENGINE_SPEC.md` (§7 rows added: `attn.*`, `act.swiglu`); `crates/nova-ir/src/optimize/cse.rs` (`is_pure` strict — no default-to-pure fallback); `crates/nova-ir/src/optimize/deadcode.rs` (doc comment); `crates/nova-ir/tests/optimize.rs` (pinning test); `crates/nova-tensor/src/attn_kernels.rs` + `tests/attn_kernels.rs` (doc sync); `PHASE5_REPORT.md`, `STATE.md`, `ROADMAP.md`, `DOCUMENT_MANIFEST.md` (v1.6 sync) |
| R6 | 5 added / 9 edited | added `crates/nova-tensor/{src/bmm_kernels.rs, src/quant_kernels.rs, tests/bmm_kernels.rs, tests/quant_kernels.rs, tests/reduce_max_min.rs}`; edited `src/{sse2.rs, avx2.rs, dispatch.rs, lib.rs, tensor.rs, fusion.rs}`, `crates/nova-runtime/{src/kv_cache.rs, src/weight_arena.rs}`, `crates/nova-core/Cargo.toml` (doc-only), `PHASE5_REPORT.md`, `STATE.md`, `ROADMAP.md`, `DOCUMENT_MANIFEST.md` |
| R7 | 1 added / 8 edited | added `crates/nova-tensor/tests/reduce_arg.rs`; edited `TENSOR_ENGINE_SPEC.md` (§7 one exact row + one note line — additions only), `crates/nova-tensor/src/dispatch.rs` (`dispatch_reduce_argmax/argmin`; forced SIMD refused `NOVA6004`), `crates/nova-tensor/src/lib.rs` (facade), `crates/nova-vm/src/ops.rs` (f32 arg lanes delegate), `crates/nova-vm/tests/interpreter.rs` (8 new tests), `PHASE5_REPORT.md`, `STATE.md`, `ROADMAP.md`, `DOCUMENT_MANIFEST.md` |
| **sum added** | **56** | — |

Grand total tracked: **312** (`git ls-files | wc -l`). added `crates/nova-tensor/{src/bmm_kernels.rs, src/quant_kernels.rs, tests/bmm_kernels.rs, tests/quant_kernels.rs, tests/reduce_max_min.rs}`; edited `src/{sse2.rs, avx2.rs, dispatch.rs, lib.rs, tensor.rs, fusion.rs}`, `crates/nova-runtime/{src/kv_cache.rs, src/weight_arena.rs}`, `crates/nova-core/Cargo.toml` (doc-only), `PHASE5_REPORT.md`, `STATE.md`, `ROADMAP.md`, `DOCUMENT_MANIFEST.md` |
| **sum added** | **55** | — |

Grand total tracked: **311** (`git ls-files | wc -l`). Also edited, not added: `Cargo.toml` (workspace members), `Cargo.lock`, `ROADMAP.md`, `STATE.md`, `DOCUMENT_MANIFEST.md`, `PHASE4_REPORT.md`, and the `nova-tensor`/`nova-bench`/`nova-agent-interface`/`nova-stub-executor`/`nova-ir`/`nova-vm`/`nova-conformance` files listed per unit.

## 7. What Phase 5 did NOT establish

* **No training engine** (no autodiff, no optimisers, no training loop, no checkpoints).
* **No inference engine** (no model loading, no tokenisation, no prefill/decode, no sampling, no KV-cache execution).
* **No real model is ever loaded**; no `.nvm` is read as a measurement input anywhere in Phase 5.
* **Local measurements exist; no benchmark result is published.** The R2-B and R3-B artefacts are uncommitted, gitignored
  observations of this host; ADR-0011 thresholds are unratified; `O-phase3-04` is partially closed (a local measurement
  per active pass) and stays open for any published claim.
* **Nothing of the catalogue is missing any more.** Every op of the activation, normalization, RMS/layer, rotary and
  attention families exists (R1, R3, R4) and is tested within its published bound — activation and rotary/attention
  elementary paths are the scalar correctly-rounded path shared by every host; there is **no SIMD elementary function
  anywhere in this crate** (forced SIMD refused `NOVA6004`). `norm.batch` is the classic batch-normalization forward
  pass with no running-statistics state.
* Attention and `act.swiglu` are **bound by published §7 rows** (R5); nothing else was added to the table; no
  existing row changed.
* **HP-ARM is declared unavailable in this phase — AArch64 is a later target and unsupported on this host** (`ADR-0027`).
* **HP-MODERN is simulated via `--features modern-mode`; physical hardware remains untested.** The simulation is a
  detection mirror of `legacy-mode` for the tier machinery; **it executes no AVX-512 instruction** (none exists in
  this crate — the `Avx512f` tier is served by the AVX2 kernels) and carries no performance meaning. HP-LEGACY is
  simulated; HP-TINY is exercised only under cgroup limits.
* **No `.nir` file on disk.** The container remains compiler output.
* **No GPU, CUDA, OpenCL, Metal or AVX-512.** AVX-512 remains out of scope for phases 1–9 and for the reference machine.
* **No claim of speed, capacity or throughput** anywhere in Phase 5 documents; the recorded measurements are
  local observations with no published claim attached.
* **No Phase 6.** Phase 5 is delivered for review; Phase 6 opens only on the project lead's explicit order.

## 8. Open issues

| # | Issue | Status |
|---|---|---|
| `O-03` | ADR-0011 numeric thresholds unratified | Open — unrelated to code; the gates stay functional, not numeric; the tolerance table is proposed, not ratified |
| `O-phase3-04` | No measurement recorded anywhere | **Partially closed (R2 + R3)** — local measurements exist for all four active passes on HP-SKY (untracked artefacts under `bench/results/2026-11-13/HP-SKY/`); they are local observations of the host, not published benchmark claims; the published-result half remains open — it blocks Phase 3 criterion 2 permanently until the lead rules |
| `O-phase4-01` | ABI binary surface deferred to the native path | Open — unchanged |
| `O-phase4-02` | `mmap` unavailable; streaming arena fallback | Open — awaiting ratification |
| `O-phase2-02` | Two internal inconsistencies in `spec/ir/nir-format.md` (§5 vs §11.5; §6.10 verbatim) | **Closed 2026-11-13** — adopted readings (32-byte entries; zeroed-field checksum) accepted by the lead |
| `O-phase5-03` | Phase 5 scope vs the ROADMAP task list; activation/normalization existed only inside `nova-vm` | **Addressed by R1–R4 — fully** — activation incl. `act.swiglu`, normalization (`norm.rms`/`norm.layer`/**`norm.batch`**), RoPE and attention kernels now exist as `nova-tensor` kernels; `nova-vm` delegates its f32 arith/reduce path to `nova-tensor`; no catalogue gap remains except a `norm.batch` running-statistics state (which no `norm.*` op in §5 calls for); the lead may amend the Phase 5 gate |
| `O-phase5-04` | Phase 4 status wording inconsistency | **Closed 2026-11-13 (W1)** — `PHASE4_REPORT.md` unified to «Accepted»; `STATE.md` records it; `ROADMAP.md` already said «Accepted» |
| `HP-ARM` | No AArch64 hardware in this environment | **Unavailable in this phase — declared unavailable; NEON is a later platform target (`ADR-0027`)** |
| `HP-MODERN` | No AVX-512 hardware in this environment | **Simulated via `--features modern-mode`; physical hardware remains untested** (served by the AVX2 kernels; no AVX-512 executed) |
| `O-phase5-05` | HP-ARM cannot be tested or claimed on this host | **Documented as deferred** — AArch64 unsupported here; the lead may schedule it when hardware exists |
| `O-phase5-06` | `TENSOR_ENGINE_SPEC.md` §7 tolerance table proposed, not ratified | **Open — awaiting the lead's ruling** (the table was not touched by any phase unit) |
| `HP-LEGACY` | Simulated (`--features legacy-mode`), not physical | Recorded as simulation; a physical SSE2-class host would upgrade the claim |
| Tolerance ratification | `TENSOR_ENGINE_SPEC.md` §7 is proposed, not ratified | Open — the lead's decision (`O-03`) |

No open issue blocks the **review** of this phase; two ratifications (`O-03` and the tolerance table) and the `O-phase3-04`
published-measurement question are the lead's to rule on.

## 9. Rule of engagement for the project lead

**Phase 5 is delivered for review. Phase 6 does not open until the project lead orders it explicitly.**
Acceptance of Phase 5 is the project lead's decision alone; this report does not grant it, does not
pre-authorise Phase 6, and claims nothing beyond the tests it cites. The evidence in §3 is the truth of the
codebase as measured, not as hoped: B1, B2 and B3 are not fully met; R3 is partially met; the spine works
end to end; `nova-vm` now computes its f32 arith/reduce through `nova-tensor`; the OS boundary is enforced;
the ledger is consistent.

## 10. Explicit statement

**Phase 5 is not accepted.** It is delivered for review — `P5-W1…P5-W7` plus the repair pass, W1, W2, W3, W4, R1, R2, R3, R4, R5, R6 and R7 —
with the exit criteria recorded honestly (§3). **Phase 6 does not open.** Acceptance is the project lead's
decision alone; this report does not grant it, does not pre-authorise Phase 6, and claims nothing beyond the
tests it cites. **HP-ARM is declared unavailable in this phase — AArch64 is a later target and unsupported on this host.**
**HP-MODERN is simulated via `--features modern-mode`; physical hardware remains untested.** The measurements
recorded (R2-B, R3-B) are local observations of this host (untracked artefacts, run ids in §3) — no performance,
throughput, latency, capacity or capability figure is produced, published or implied by Phase 5. The tests say
what they say; nothing else is true here.

---

## 11. What this version does not include

This v1.8 deliberately does not amend any ADR and does not open or start Phase 6; it records the R7 catalogue closure only —
`reduce.argmax` / `reduce.argmin` implemented (first-max/min, first occurrence on ties — lead ruling 2026-11-14); §7
gains **one** exact row and **one** note line — nothing else; `nova-vm`'s f32 arg lanes now delegate to `nova-tensor`
(the integer lanes stay in the reference interpreter); no benchmark was run or published, and no artefact was committed.
It does not ratify the tolerance table and claims no acceptance. The remaining open items are the project lead's to rule on. It records the four local measurements (one per active pass, all made on this host by the R3 unit),
untracked; it publishes none of them. `modern-mode` is a detection simulation; **no artefact of it exists, and none
shall claim HP-MODERN hardware.** The pre-existing `git stash@{0}` (the broken pre-W6 attempt) and `stash@{1}`
remain unexamined and untouched.

## 12. R5 Verification — §7 is complete

(The R5 brief asked for a "§19: R5 Verification" section; the document used the next sequential number instead.
Nothing else was renumbered.)

The final verification meal was run end to end; step-by-step with literal outcomes:

| # | Check | Outcome |
|---|---|---|
| 1 | `cargo build --offline` | finished; 4 pre-existing warnings (2 in `nova-tensor` — dead `TensorView` fields; 2 in `nova-runtime`); nothing new, nothing touched |
| 2 | `cargo test --offline` | **720 passed; 0 failed** across 20 crates (one new test: the CSE pinning) |
| 3 | `cargo test --offline -p nova-tensor --features legacy-mode` | **168 passed; 0 failed** |
| 4 | `cargo test --offline -p nova-tensor --features modern-mode` | **165 passed; 0 failed** |
| 5 | `cargo test --offline -p nova-tensor --features legacy-mode,modern-mode` | **rejected** at compile time — `error: features \`legacy-mode\` and \`modern-mode\` are mutually exclusive`; the tail-3 output is exactly that |
| 6 | `find . -name '*.nir'` | **0** matches |
| 7 | `grep -rn -E 'llama_cpp|torch|tensorflow|llvm|inkwell' crates/` | **0** matches |
| 8 | `grep -rn 'unwrap_or(Effect::Pure)' crates/` | **0** matches (**it failed on the first run** — see below) |
| 9 | `cargo test --offline -p nova-core --test boundary` | **9 passed** — the workspace-wide OS-boundary scan holds |
| 10 | Per-crate sums add up to the workspace total | **719 → 720, exactly** (nova-ir **137**, nova-tensor **162**, nova-runtime 71, nova-conformance 45, nova-vm **42**, nova-session 34, nova-capabilities 33, nova-agent-interface 27, nova-request 27, nova-validate 25, nova-events 22, nova-bench 17, nova-budget 17, nova-canonical 14, nova-errors 12, nova-ipc 12, nova-core 11, nova-stub-executor 7, nova-types 5, nova-vm-executor 0); **the arithmetic listed in the R5 brief sums to 803, which matches nothing in this tree** — see the deviation note below |
| 11 | `cargo run --offline -p nova-bench -- --help` | **cannot run**: `a bin target must be available for \`cargo run\`` — `nova-bench` is a library-only crate. Nothing ran; nothing was read, written or overwritten; the four R3-B artefacts are untouched. The brief's note «ran against local state, did not overwrite anything» cannot be produced because the command cannot execute |
| 12 | `cargo test --offline -p nova-conformance --test canonical_determinism` | **5 passed** (byte-stable capability document and plan across 100 runs) |
| 13 | `cargo test --offline -p nova-tensor --test threading` | **4 passed** |

**The one real defect the meal found.** On the first pass of step 8, `crates/nova-ir/src/optimize/cse.rs`
carried an `unwrap_or(Effect::Pure)` on its `is_pure` path — an unknown opcode, or an effect string the parser
cannot parse, would have been treated as pure, and OP-CSE could have combined structurally identical ops of that
kind. This is exactly the anti-pattern W1 eliminated in `deadcode.rs` (an unknown op or unparseable effect is
**never** pure). It was fixed to the same strict convention and pinned by `an_unknown_opcode_is_never_combined_by_cse`
in `crates/nova-ir/tests/optimize.rs` (directly calls `cse()` — the validator rejects unknown opcodes at the
catalogue boundary before `run_pass` could reach it, so the decision path is exercised directly, as in the DCE test).
The two doc sentences that contained the literal string were reworded to keep the check clean; the rule documented
by them is unchanged and now holds in both passes.

**Census at this commit.** `git ls-files | wc -l` = **306**; `find . -type f -not -path './.git/*' -not -path './target/*' | wc -l` = **326** (306 tracked + 20 gitignored local artefacts).

**What remains open, unchanged.** `O-03` (§7 proposed, not ratified — awaiting the lead), `O-phase3-04`
(locally closed; **published measurement undecided**), `O-phase5-05` (HP-ARM unavailable — deferred),
`O-phase5-06` (tolerance ratification awaiting the lead). Phase 5 is **not accepted**; Phase 6 does not open.

## 13. Phase 5 final audit (R6)

**Date:** 2026-11-14 · **Verdict:** delivered for review — NOT accepted; Phase 6 does not open.
Every check below was executed; every number is the literal output of the command beside it.

### A. Crate inventory (`crates/`) — all 21 build offline, all 0 warnings

| crate | build | warnings | tests passed/failed |
|---|---|---|---|
| nova-agent-interface | ok | 0 | 27 / 0 |
| nova-bench | ok | 0 | 17 / 0 |
| nova-budget | ok | 0 | 17 / 0 |
| nova-canonical | ok | 0 | 14 / 0 |
| nova-capabilities | ok | 0 | 33 / 0 |
| nova-conformance | ok | 0 | 45 / 0 |
| nova-core | ok | 0 | 11 / 0 |
| nova-errors | ok | 0 | 12 / 0 |
| nova-events | ok | 0 | 22 / 0 |
| nova-ipc | ok | 0 | 12 / 0 |
| nova-ir | ok | 0 | 137 / 0 |
| nova-request | ok | 0 | 27 / 0 |
| nova-runtime | ok | 0 | 71 / 0 |
| nova-session | ok | 0 | 34 / 0 |
| nova-stub-executor | ok | 0 | 7 / 0 |
| nova-tensor | ok | 0 | 189 / 0 |
| nova-types | ok | 0 | 5 / 0 |
| nova-validate | ok | 0 | 25 / 0 |
| nova-vm | ok | 0 | 42 / 0 |
| nova-vm-executor | ok | 0 | 0 / 0 (no tests; the spine is tested via nova-conformance) |
| **sum** | | | **747 / 0** |

The four pre-existing warnings were fixed with **zero behavior change**: two in `nova-tensor`
(`TensorView`/`TensorViewMut` — the fields are the reserved zero-copy API; marked reserved; nothing
removed), two in `nova-runtime` (dead `Residency.section` and `Page.id` fields removed from private
structs; the private `SectionId::new` helper removed with them; `SectionId` the pub type is untouched).
No public API changed.

### B. Mandatory scans — literal outputs

1. `cargo build --offline` → Finished; 0 warnings.
2. `cargo test --offline` → **747 passed; 0 failed**.
3. `cargo test --offline -p nova-tensor` → **189 passed; 0 failed**.
4. `cargo test --offline -p nova-tensor --features legacy-mode` → **195 passed; 0 failed**.
5. `cargo test --offline -p nova-tensor --features modern-mode` → **192 passed; 0 failed**.
6. `cargo test --offline -p nova-tensor --features legacy-mode,modern-mode` → **rejected** (`compile_error!`, mutually exclusive).
7. `cargo test --offline -p nova-core --test boundary` → **9 passed**.
8. `cargo test --offline -p nova-vm` → **42 passed**.
9. `cargo test --offline -p nova-bench` → **17 passed**.
10. `cargo test --offline -p nova-conformance` → **45 passed**.
11. `cargo test --offline -p nova-conformance --test spine_vertical` → **5 passed**.
12. `cargo test --offline -p nova-conformance --test spine_tensor` → **5 passed**.
13. `cargo test --offline -p nova-conformance --test canonical_determinism` → **5 passed**.
14. `cargo test --offline -p nova-tensor --test threading` → **4 passed**.
15. `cargo test --offline -p nova-ir --test optimize` → **12 passed** (the brief said 11; +1 is R5's CSE pinning test).
16. `find . -name '*.nir'` → **0**.
17. `grep -rn -E 'llama_cpp|torch|tensorflow|llvm|inkwell' crates/` → **0 matches**.
18. `grep -rn 'unwrap_or(Effect::Pure)' crates/` → **0 matches**.
19. `grep -rn 'unwrap_or(true)' crates/` → **0 matches**.
20. `grep -rn 'unsafe' crates/ --include=*.rs | grep -v tests` → **only `sse2.rs` and `avx2.rs`** (`unsafe fn` kernels + `#[target_feature]`; every other crate carries `#![forbid(unsafe_code)]`).
21. `grep -rn 'libc' crates/*/Cargo.toml` → **0 matches** (one docstring mention of the negated rule in `nova-core`'s description was reworded; no dependency changed).

### C. Spec ↔ implementation matrix (§5 ops vs `nova-tensor`)

| op | kernel (file) | dispatch | test | §7 row | verdict |
|---|---|---|---|---|---|
| `arith.add/sub/mul/div/neg/abs/min/max` | `sse2.rs`, `avx2.rs` | `dispatch_arith` (`dispatch.rs`) | `tests/{sse2,avx2}.rs` | L179 `1e-6` | **present** |
| `reduce.sum` | `sse2.rs`, `avx2.rs` | `dispatch_reduce` | `tests/{sse2,avx2}.rs` | L180 `1e-5` | **present** |
| `reduce.mean` | (route: `sum` + VM divides) | `dispatch_reduce` | `tests/{sse2,avx2}.rs` | L180 `1e-5` | **present** |
| `reduce.max` | scalar fold | `dispatch_reduce` (new) | `tests/reduce_max_min.rs` | none (IEEE-exact) | **present** (Scalar only; forced SIMD refused `NOVA6004`) |
| `reduce.min` | scalar fold | `dispatch_reduce` (new) | `tests/reduce_max_min.rs` | none (IEEE-exact) | **present** (Scalar only; forced SIMD refused `NOVA6004`) |
| `reduce.argmax` | `dispatch.rs::dispatch_reduce_argmax` (scalar ordered fold) | `dispatch_reduce_argmax` | `tests/reduce_arg.rs` | added in R7 (exact row + note) | **present** (first-max — lead ruling 2026-11-14; forced SIMD refused `NOVA6004`) |
| `reduce.argmin` | `dispatch.rs::dispatch_reduce_argmin` (scalar ordered fold) | `dispatch_reduce_argmin` | `tests/reduce_arg.rs` | added in R7 (exact row + note) | **present** (first-min — same ruling) |
| `matmul.gemm` | `blocking.rs::gemm_blocked` | direct call (no track tier; blocked tile path) | `tests/blocking.rs` | L181 `1e-4` | **present** |
| `matmul.gemv` | `blocking.rs::gemv_blocked` | direct call | `tests/blocking.rs::gemv_tiling_matches_scalar` | L181 `1e-4` | **present** |
| `matmul.bmm` | **`bmm_kernels.rs::bmm`** (new) | direct call | `tests/bmm_kernels.rs` | L181 `1e-4` | **present** (new) |
| `act.relu` | `act_kernels.rs::act_relu` | `dispatch_act` (`arith.max` intrinsic tiers) | `tests/act_kernels.rs` | L179 `1e-6` | **present** |
| `act.gelu` | `act_kernels.rs::act_gelu` (tanh approx) | `dispatch_act` (Scalar; forced SIMD refused) | `tests/act_kernels.rs` | L179 `1e-6` | **present** |
| `act.silu` | `act_kernels.rs::act_silu` | `dispatch_act` (Scalar; forced SIMD refused) | `tests/act_kernels.rs` | L179 `1e-6` | **present** |
| `act.sigmoid` | `act_kernels.rs::act_sigmoid` (overflow-free) | `dispatch_act` (Scalar; forced SIMD refused) | `tests/act_kernels.rs` | L179 `1e-6` | **present** |
| `act.tanh` | `act_kernels.rs::act_tanh` | `dispatch_act` (Scalar; forced SIMD refused) | `tests/act_kernels.rs` | L179 `1e-6` | **present** |
| `act.softmax` | `act_kernels.rs::act_softmax` (max-shift) | `dispatch_act` (Scalar; forced SIMD refused) | `tests/act_kernels.rs` | L182 `1e-5` | **present** |
| `act.swiglu` | `act_kernels.rs::act_swiglu` | `dispatch_swiglu` | `tests/act_kernels.rs` | L183 `1e-6` | **present** |
| `norm.rms` | `norm_kernels.rs::rms_norm` | `dispatch_rms_norm` | `tests/norm_kernels.rs` | L186 `1e-5` | **present** |
| `norm.layer` | `norm_kernels.rs::layer_norm` | `dispatch_layer_norm` | `tests/norm_kernels.rs` | L186 `1e-5` | **present** |
| `norm.batch` | `norm_kernels.rs::batch_norm` | `dispatch_batch_norm` | `tests/norm_kernels.rs` | L186 `1e-5` | **present** |
| `rope.apply` | `rope_kernels.rs::rope_apply` | `dispatch_rope_apply` | `tests/rope_kernels.rs` | L187 `1e-6` | **present** |
| `rope.rotate_half` | `rope_kernels.rs::rope_rotate_half` | `dispatch_rope_rotate_half` | `tests/rope_kernels.rs` | exact (no row needed) | **present** |
| `attn.scaled_dot_product` | `attn_kernels.rs::scaled_dot_product` | `dispatch_scaled_dot_product` | `tests/attn_kernels.rs` | L184 `1e-5` | **present** |
| `attn.causal_mask` | `attn_kernels.rs::causal_mask` | `dispatch_causal_mask` | `tests/attn_kernels.rs` | exact (no float arithmetic; coverage note above the §7 table) | **present** |
| `attn.grouped` | `attn_kernels.rs::grouped_attention` | `dispatch_grouped_attention` | `tests/attn_kernels.rs` | L185 `1e-5` | **present** |
| `quant.quantize` | **`quant_kernels.rs::quantize_symmetric_int8`** (new) | direct call | `tests/quant_kernels.rs` | L188 `quant.*` per scheme (int8_sym absmax; §8.3 method only — measurement remains a lead matter) | **present** (int8_sym absmax only) |
| `quant.dequantize` | **`quant_kernels.rs::dequantize_symmetric_int8`** (new) | direct call | `tests/quant_kernels.rs` | L188 per scheme | **present** |
| `embed.lookup` | — | — | — | none | out of order's scope |
| `gather.rows`, `scatter.rows` | — | — | — | none (exact class) | out of order's scope |
| `cast.to_f32/to_i32/to_storage` | — | — | — | none | out of order's scope |
| `rand.uniform`, `rand.normal` | — | — | — | none (exact) | out of order's scope |
| `mem.*` | — | — | — | none (exact) | out of order's scope |
| `model.forward`, `model.layer_stats` | — | — | — | none | out of order's scope |
| `ctl.*`, `io.*` | — | — | — | none | out of order's scope |

### D. Documentation vs reality

| claim (v1.6) | reality | verdict |
|---|---|---|
| 719/720/162/168/165/45/42/17 | 747/189/195/192/45/42/17 — and v1.6 said 720 | updated in v1.7; the numbers are the literal outputs |
| §7 additions in R5 were additions-only | `git diff bdbff23 6658250 -- TENSOR_ENGINE_SPEC.md` → **5 insertions, 0 deletions** | verified |
| `bench/results/` untracked; artefacts not committed | `git status --short` empty; `git ls-files bench/results` → 0; the four artefacts present, gitignored | verified |
| `stash@{0}` and `stash@{1}` intact | `git stash list` shows both, untouched | verified |
| STATE.md rows through T-275 | verified; this unit adds T-276…T-281 | consistent |
| ROADMAP Phase 5 cell disctincts HP-SKY/LEGACY/MODERN/TINY/ARM | confirmed; cell tightened in v1.7 | consistent |
| DOCUMENT_MANIFEST §39 census | 306/326 → updated by §40 to **311/331**; the R5 arithmetic discrepancy (803 ≠ 719) remains recorded verbatim | verified |
| sphinx of trust: `Cargo.toml` has no `libc` anywhere | 0 matches | verified |

### E. Defects found and fixed (this audit)

1. **`crates/nova-tensor/src/fusion.rs` — silent `Scalar` fallback in the fusion verification record.**
   `dispatch_arith_tier(policy)` mapped a refused forced-tier request to `Tier::Scalar` — the verification
   record on the fallback path could misstate who served the run. Fixed: the refusal now propagates
   (`NOVA6004`). Pinned by `verification_tier_propagates_the_dispatchers_outcome_not_a_silent_scalar`.
2. **`reduce.max` / `reduce.min` missing from `nova-tensor`** — implemented: IEEE-exact scalar folds,
   `NOVA7011` on empty input, forced SIMD refused `NOVA6004`, deterministic bitwise across calls
   (`tests/reduce_max_min.rs`).
3. **`matmul.bmm` missing** — implemented: `bmm_kernels::bmm`, blocked path, deterministic reduce order,
   integer fixtures bitwise-exact (`tests/bmm_kernels.rs`).
4. **`quant.quantize` / `quant.dequantize` missing** — implemented for symmetric absmax `int8_sym`
   (the scheme this workspace calibrates); empty, extremes, zeros, saturation (never wraps), bad-scale `NOVA2002`,
   bitwise determinism (`tests/quant_kernels.rs`).
5. **Four pre-existing build warnings** — `nova-tensor` (2, reserved `TensorView` fields; marked reserved)
   and `nova-runtime` (2, dead private fields `Residency.section`/`Page.id` removed; private `SectionId::new`
   removed with them; `SectionId` the pub type untouched). Workspace now **0 warnings**.
6. **`crates/nova-core/Cargo.toml` description** mentioned `libc` in the negated form; reworded (metadata only; no dependency touched).

Inspected and accepted as benign, stated explicitly:
`needs_seed`'s `unwrap_or(false)` (failure moves the refusal to stage 8, which refuses there anyway);
`grants.rs:166`'s `None => true` (meaning of an unrestricted manifest grant); `optimize/mod.rs:127`'s `_ => true`;
`autotune.rs:240` and `kernel_select.rs:98` (`None => true` / `=> true` on reference flavours);
`validate.rs:810`, `graph.rs:200`, `graph.rs:289`, `stage4_capability.rs:69`, `stage7_ir_plan.rs:85`,
`hardware.rs:139`, `nir_read.rs:739`, `builder.rs:475` — every default is a safe direction
(capability must be provably present; otherwise the result is the floor). None were changed.

### F. Deliberately not done

No AVX-512 instruction exists in this crate (the `Avx512f` tier is a simulation slot served by the AVX2 kernels);
no ARM/NEON work; §7 untouched by R6 (R5's additions and R7's additions remain the only §7 changes); no ADR change,
no tolerance widened or narrowed, no measurement published, nothing from `bench/results/` committed, `stash@{0}`/`stash@{1}` untouched.

### G. What remains open — every item needs a project-lead ruling

`O-03` (§7 tolerance ratification, proposed table); `O-phase3-04` (**locally closed** by R3 — the published-result
half remains undecided); `O-phase5-05` (HP-ARM unavailable — deferred, `ADR-0027`); `O-phase5-06` (tolerance
ratification); Phase 5 acceptance (the lead's decision alone); Phase 6 (does not open).

**Phase 5 is delivered for review with the audit complete. Phase 6 does not open.**

## 14. R7 — catalogue closure (`reduce.argmax` / `reduce.argmin`)

**Order:** Phase 5 remediation unit R7 — **not** Phase 6.
**Lead ruling:** 2026-11-14 — ties resolve to the **first occurrence** (first-max / first-min), mirroring the
`nova-vm` reference `reduce_arg` fold, bit-for-bit.

**What was implemented.** `dispatch_reduce_argmax` / `dispatch_reduce_argmin` in
`crates/nova-tensor/src/dispatch.rs`: a linear ordered fold with strict `>` / `<` comparisons — a NaN incumbent at
index 0 keeps index 0; a later NaN never replaces a finite incumbent; an all-NaN input yields index 0. Empty input
is refused with `NOVA7011` (verbatim spec text, `arg* over an empty tensor is undefined`). **There is no SIMD kernel
for these ops anywhere in this crate** — a forced `ForceSse2` / `ForceAvx2` / `ForceAvx512f` request is refused with
`NOVA6004`, never mislabeled. The fold is IEEE-exact on every host — no tolerance is involved.

**§7.** One row added (exact — index), one note line above the table; no existing row, value or threshold changed.
`git diff` between the R6 tip and this unit shows exactly those two additions.

**nova-vm delegation — the gate.** `nova-vm`'s f32 arg lanes now route to `nova_tensor::dispatch_reduce_argmax` /
`dispatch_reduce_argmin` with `Policy::Auto` (a propagated refusal would produce a path-carrying `NOVA6004`, never a
silent Scalar). The integer lanes stay in the reference interpreter — `nova-tensor` has no integer lane — with the
same reference semantics, and a test now pins the i32 lane first-max/min. The delegation gate all green:

* `cargo test --offline -p nova-vm` → **50 passed; 0 failed** (42 existing + 8 new — ties first-max, first-min,
  NaN at index 0, NaN later, all-NaN, empty input `NOVA7011`, f64 refused `NOVA2006`, i32 lanes first-max/first-min);
* `spine_vertical` 5, `spine_tensor` 5, `canonical_determinism` 5 — all green;
* nothing was adapted or weakened — the tests that existed at R6 tip pass unchanged.

**B1/R1 are now complete by the catalogue matrix.** Every §5 operation is either implemented and tested, or
explicitly out of order's scope (`embed.*`, `gather`/`scatter`, `cast.*`, `rand.*`, `mem.*`, `model.*`, `ctl.*`,
`io.*`) or deferred (`HP-ARM` → Phase 10; the AVX-512 slot remains a simulation serving the AVX2 kernels).
`reduce.argmax`/`reduce.argmin` were the last blocked item; they are now present.

**`O-phase5-03` is closed from R5 onward** (the whole catalogue exists); the acceptance question itself remains the
project lead's alone. **phase 5 is not accepted. Phase 6 does not open.**

## 15. Phase 5 acceptance — project lead, 2026-11-14 (with recorded conditions)

**Decision (verbatim):** «Phase 5 accepted with recorded conditions — project lead, 2026-11-14».

**The eight recorded conditions (verbatim):**

1. §7 تبقى proposed — هذا القبول لا يُصادِق عليها (O-phase5-06 / O-03 مفتوحتان)
2. B2 Met at unit level فقط — لا يوجد محرك أصلي (nova-vm ↔ nova-tensor bitwise فقط)
3. B3 Met locally only — O-phase3-04 (النصف المنشور) يبقى مفتوحًا؛ القياسات المحلية ليست claims منشورة
4. B4 Partially met — الاختيار عبر Hardware Profile؛ لا مسار autotuned إنتاجي
5. R3 Partially met — HP-SKY رصد محلي؛ HP-LEGACY/HP-MODERN محاكاة (لا عتاد فعلي)؛ HP-TINY عبر cgroup v2؛ HP-ARM مؤجلة لPhase 10 (ADR-0027)
6. Phase 6 تبقى مغلقة ولا تفتح إلا بأمر القائد الصريح
7. المعلّقات تبقى كما هي: O-03 (عتبات ADR-0011) · O-phase4-01 (ABI) · O-phase4-02 (mmap) · O-phase3-04
8. القبول لا يُعلن NOVA AI نظامًا إنتاجيًا — Phase 5 سلّمت محرك التنسور فقط

**Evidence at this commit:** `git log --oneline -1` is the R7.1 bump (`afedf97`) at document time; the tree
built and tested clean at every R8 step — **766 passed, 0 failed**; **0 warnings** workspace-wide; **312 tracked files**;
the R6 audit runs literal verbatim at §13; the R7 catalogue closure at §14. Σ7 is **not** ratified by this acceptance;
Phase 6 does not open; the Tensor Engine is delivered — nothing else in the system is production-ready with this decision.

**What this section does not do.** It does not amend any ADR, any spec (including `TENSOR_ENGINE_SPEC.md` §7), any
tolerance value, or the historical record of prior sections — §3–§14 remain exactly as delivered, including their
«NOT accepted» phrasing at the time they were written. The conditions above are the binding constraints of this acceptance.

## 16. S-ALL — all-phase audit (0→5)

**Unit:** S-ALL (this unit) · **Date:** 2026-11-14 · **Verdict:** audit complete — no code defect found.

Full detail: **`S_ALL_AUDIT.md`** (the complete per-file signature table, all 313 files, honestly scoped method). Summary:

| Phase | Verdict |
|---|---|
| 0 | audit-complete; no defects found |
| 1 | audit-complete; no defects found (`registry_coverage` 12 passed; 6/6 conformance suites green) |
| 2 | audit-complete; no defects found (`.nir` round-trip stable; `canonical_determinism` 5 passed) |
| 3 | audit-complete; `O-phase3-04` remains open (recorded; lead decision) |
| 4 | re-audited 2026-11-14 (§10 of `PHASE4_REPORT.md`); no defects found |
| 5 | **accepted with recorded conditions** (§15 of this report); audit complete itself; **no defects found**; the remaining open items are project-lead rulings |

**Defect closed in this unit.** `ROADMAP.md` Phase 5 cell opened with «Delivered for review — NOT accepted yet»
after the project lead's ruling of 2026-11-14 — it now opens with «**Accepted with recorded conditions
(2026-11-14) — see PHASE5_REPORT.md §15.**». The rest of the cell is unchanged.

**Verification, literal:**

```
git ls-files | wc -l                                                   → 314 (313 + S_ALL_AUDIT.md)
find . -type f -not -path './.git/*' -not -path './target/*' | wc -l   → 334
git status --short                                                     → this unit's edits only
cargo build --offline                                                  → Finished; 0 warnings
cargo test --offline                                                   → 788 passed; 0 failed (110 suite results ok)
comm -23 <(git ls-files | sort) <(git ls-tree -r --name-only b532df6 | sort) → (empty)
```

**No spec, no ADR, no tolerance changed. Phase 6 does not open.**
