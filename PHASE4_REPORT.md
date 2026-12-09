# PHASE 4 REPORT — NOVA AI

**Document ID:** NOVA-P4R-001
**Version:** 1.0
**Status:** Accepted — project lead, 2026-11-13
**Date:** 2026-11-13
**Commit:** `464ecc7` (P4-W5 — this report, added) + `73b377a` (the acceptance record); the code units are P4-W1…P4-W4 (`d54c6a1`…`cd14ea7`)

This report records Phase 4 — Runtime and Memory Engine — its exit evidence, and its
**acceptance by the project lead (2026-11-13)**. It claims exactly what the evidence
shows: what Phase 4 established, what it did not establish, the exit criteria with
their evidence, the files delivered, and what remains open. **Phase 4 is accepted;
Phase 5 was opened afterwards by the project lead's explicit order (2026-11-13).**

No throughput, latency, RSS, capacity, benchmark or performance figure appears
anywhere in this document, and none is implied. Phase 4 takes **no measurement**:
no `Instant`, `SystemTime` or `elapsed`; `wall_clock_ms` stays `0`; no
performance claim is made anywhere. `O-phase3-04` (no measurement recorded in
Phase 3) remains open, and Phase 4 does not close it.

---

## 1. Summary

Phase 4 made execution **safe, budgeted and observable** (`ROADMAP.md` §2 Phase
4 Purpose). It added the runtime's **bytes half** of the memory budget on top of
`nova-budget`'s existing **accounting half** — one accountant, one ledger, no
second accounting path.

* **P4-W1** — the runtime core and the memory-engine foundation (`nova-runtime`):
  the NOVA ABI v0 **semantic contract** (version line, handle encoding,
  descriptor invariants, the `NOVA6005` refusal); the allocator facade over the
  one accountant; five allocator paths (bump arena, slab/pool, aligned, scratch,
  metered fallback); the counters; and the runtime core that loads a validated
  module. The binary ABI surface is deferred (`STATE.md` `O-phase4-01`); `mmap`
  is unavailable (`STATE.md` `O-phase4-02`); no engine, no threads, no
  scheduler, no measurement.
* **P4-W2** — the graph runner (`src/runner.rs`, `src/safepoint.rs`,
  `src/cancel.rs`, `src/teardown.rs`, `src/resources.rs`, `src/trace.rs`; 16 +
  6 tests): the execution zones per region kind, the readiness rule, the
  pre-flight reservation, the cooperative cancellation (`NOVA7009`), the
  resource registry (`NOVA5024`, `NOVA4024`), the event trace, and the teardown
  accounting reusing `nova-session::AccountingReport` with `wall_clock_ms = 0`.
* **P4-W3** — the streaming weight arena and the paged KV cache
  (`src/weight_arena.rs`, `src/kv_cache.rs`; 10 + 10 tests): CRC-checked chunks
  streamed on demand via `std::fs`/`std::io` — **no `mmap`**; residency (not
  file size) charged to the budget; refusal `NOVA8003`/`NOVA8004`/`NOVA8012`
  for corrupt or missing artefacts and `NOVA4001`/`NOVA4021` for budget
  overruns; token-sized KV pages with prefix sharing by content hash,
  copy-on-write, LRU eviction, shared pages accounted once.
* **P4-W4** — memory-pressure management and the degradation ladder
  (`src/memory_pressure.rs`; 7 tests): pressure detected from `/proc/meminfo`
  (`MemAvailable`/`MemTotal`) plus the ledger's session headroom; the ladder
  D1 drop prefetch → D2 shrink batch → D3 reduce context → D4 switch
  quantisation → D5 refuse; every step a `nova.events/1` `budget_warning`
  event carrying `NOVA4014`; refusal `NOVA4001`/`NOVA4021` before any
  allocation when the ladder is exhausted.

The tracked set grew from **254** files at the P4-W3 delivery to **256** files
(the two P4-W4 files) and to **257** when this report landed (`464ecc7`;
`git ls-tree -r --name-only` of the commit), all resolved against `std` alone
with zero external dependencies. The workspace was **520 tests** green at the
P4-W4 delivery (as recorded then); the tree now carries more (see `STATE.md`).
Zero failed targets, zero compiler warnings at the time.

---

## 2. What Phase 4 established

**P4-W1** (committed `69d3e6c`+`d54c6a1`): `crates/nova-runtime/{Cargo.toml,src/lib.rs,src/abi.rs,src/allocator.rs,src/arena.rs,src/pool.rs,src/aligned.rs,src/scratch.rs,src/fallback.rs,src/metrics.rs,tests/budget_refusal.rs,tests/allocator.rs}` — T-150…T-153. The binary ABI surface is deferred (`O-phase4-01`), `mmap` is unavailable (`O-phase4-02`); no engine, no threads, no scheduler, no measurement.

**P4-W2** (committed `69d3e6c`): `crates/nova-runtime/src/{runner,safepoint,cancel,teardown,resources,trace}.rs`, `tests/{runner,teardown}.rs` — T-154…T-159. No engine, no threads, no scheduler execution.

**P4-W3** (committed `bbbec37`): `crates/nova-runtime/src/{weight_arena,kv_cache}.rs`, `tests/{weight_arena,kv_cache}.rs` — T-160 (P4-W3 done). No `mmap`, no engines, no degradation ladder beyond the later P4-W4 one.

**P4-W4** (committed `cd14ea7`): `crates/nova-runtime/src/memory_pressure.rs`, `tests/memory_pressure.rs`, `Cargo.toml` (the `nova-events` path dependency), `Cargo.lock` — T-161+. No engine, no kernel, no measurement.

**Documentation:** `DOCUMENT_MANIFEST.md` (§19, §20, §21; grand total 256 at P4-W4, 257 at P4-W5), `STATE.md` (Phase 4 **accepted** 2026-11-13; header, §3 and the T-rows), `ROADMAP.md` (Phase 4 status: accepted 2026-11-13).

---

## 3. Exit criteria with evidence

Per `ROADMAP.md` §2 Phase 4, the exit criteria are:

### Criterion 1 — A workload that cannot fit its budget is refused with a structured `OutOfBudget` error rather than an out-of-memory kill.

**Met.** Every reservation is taken pre-flight from `nova-budget::Ledger` before any byte is handed out; a refusal names the narrowest failing level (`NOVA4001` for session/model/layer, `NOVA4021` for operation), the requested/available/reserved bytes, and the full path — and leaves the allocator untouched.

**Evidence:** `crates/nova-runtime/tests/budget_refusal.rs` (8 tests: session overrun `NOVA4001`, operation overrun `NOVA4021`, refusal allocates nothing, narrowest level named, `NOVA4003` grant authority, release reconciles); `crates/nova-runtime/tests/memory_pressure.rs` ("degradation ladder exhausted → `NOVA4001` before allocation"); `crates/nova-runtime/tests/weight_arena.rs` ("session overrun → `NOVA4001`", "operation overrun → `NOVA4021`", both with `reserved_at == 0` after refusal); `crates/nova-runtime/tests/kv_cache.rs` ("oversized request refused before allocation", `resident_bytes == 0` after refusal). Referenced in `STATE.md` §5 T-150…T-153, T-154…T-159, T-160, T-161+.

### Criterion 2 — A degraded run reports exactly what was degraded.

**Met.** Every degradation step is a `nova.events/1` `budget_warning` event carrying `NOVA4014` (`memory_pressure`), with structured detail naming the step, the action and the changed knobs. Silent degradation is not possible: an event is emitted per step, and a fresh monitor emits nothing.

**Evidence:** `crates/nova-runtime/tests/memory_pressure.rs` (7 tests: ladder applied in order prefetch → batch → context → quant → refuse; every step emits a `budget_warning`/`NOVA4014`; deterministic repetition; no events from a fresh monitor). Referenced in `STATE.md` §5 T-161+; `MEMORY_ENGINE_SPEC.md` §5.4 ("Degradation is always reported, never silent").

### Criterion 3 — Session teardown releases everything.

**Met.** Teardown reuses `nova-session::AccountingReport` plus `allocation_count`/residuals; every outstanding reservation is released; a reservation teardown cannot release is reported as a residual; the ledger is empty after teardown; `wall_clock_ms = 0`.

**Evidence:** `crates/nova-runtime/tests/teardown.rs` (6 tests: teardown leaves ledger empty; report carries accounting; releases every reservation; residual reported; cancelled/refused run tears down cleanly); `crates/nova-runtime/tests/weight_arena.rs` ("release on close makes ledger empty"); `crates/nova-runtime/tests/kv_cache.rs` ("page table build and destroy releases all bytes"). Referenced in `STATE.md` §5 T-154…T-159.

---

## 4. Files delivered

**Runtime crate (`nova-runtime`):**
| # | Full path | Purpose |
|---|---|---|
| 1 | `crates/nova-runtime/Cargo.toml` | Crate manifest; `nova-events` added as a workspace path dependency in P4-W4 |
| 2 | `crates/nova-runtime/src/lib.rs` | Crate facade, `Runtime`, module list; edited in P4-W1, P4-W2, P4-W3, P4-W4 |
| 3 | `crates/nova-runtime/src/abi.rs` | NOVA ABI v0 semantic contract (P4-W1) |
| 4 | `crates/nova-runtime/src/allocator.rs` | Allocator facade over the one accountant; `ledger_mut()` (P4-W1, P4-W2) |
| 5 | `crates/nova-runtime/src/arena.rs` | Bump arena (P4-W1) |
| 6 | `crates/nova-runtime/src/pool.rs` | Slab/pool (P4-W1) |
| 7 | `crates/nova-runtime/src/aligned.rs` | Aligned path (P4-W1) |
| 8 | `crates/nova-runtime/src/scratch.rs` | Per-region scratch allocator (P4-W1) |
| 9 | `crates/nova-runtime/src/fallback.rs` | Metered fallback path (P4-W1) |
| 10 | `crates/nova-runtime/src/metrics.rs` | Allocator counters (P4-W1) |
| 11 | `crates/nova-runtime/src/runner.rs` | Graph runner, execution zones (P4-W2) |
| 12 | `crates/nova-runtime/src/safepoint.rs` | Safepoints (P4-W2) |
| 13 | `crates/nova-runtime/src/cancel.rs` | Cancellation view (P4-W2) |
| 14 | `crates/nova-runtime/src/teardown.rs` | Teardown + `AccountingReport` reuse (P4-W2) |
| 15 | `crates/nova-runtime/src/resources.rs` | Resource registry (`NOVA5024`, `NOVA4024`) (P4-W2) |
| 16 | `crates/nova-runtime/src/trace.rs` | Event trace (P4-W2) |
| 17 | `crates/nova-runtime/src/weight_arena.rs` | Streaming weight arena, no `mmap` (P4-W3) |
| 18 | `crates/nova-runtime/src/kv_cache.rs` | Paged KV cache with prefix sharing (P4-W3) |
| 19 | `crates/nova-runtime/src/memory_pressure.rs` | Pressure monitor + degradation ladder (P4-W4) |
| 20 | `crates/nova-runtime/tests/allocator.rs` | Allocator + ABI suite (P4-W1) |
| 21 | `crates/nova-runtime/tests/budget_refusal.rs` | Refusal discipline (P4-W1) |
| 22 | `crates/nova-runtime/tests/runner.rs` | Runner suite (P4-W2) |
| 23 | `crates/nova-runtime/tests/teardown.rs` | Teardown suite (P4-W2) |
| 24 | `crates/nova-runtime/tests/weight_arena.rs` | Weight-arena suite (P4-W3) |
| 25 | `crates/nova-runtime/tests/kv_cache.rs` | KV-cache suite (P4-W3) |
| 26 | `crates/nova-runtime/tests/memory_pressure.rs` | Pressure suite (P4-W4) |

**Documentation (no crate code):**
| # | Full path | Purpose |
|---|---|---|
| 27 | `DOCUMENT_MANIFEST.md` | Census updated to 256; §20 (P4-W3), §21 (P4-W4) |
| 28 | `STATE.md` | Phase 4 accepted (2026-11-13); the gate table carries the acceptance record |
| 29 | `ROADMAP.md` | Phase 4 status: accepted 2026-11-13 |
| 30 | `PHASE4_REPORT.md` | This report |

No file of another crate was changed. `nova-budget`, `nova-events`, `nova-errors`, `nova-ir`, `nova-session`, `nova-types` are **used**, never rebuilt.

---

## 5. What Phase 4 did NOT establish

* **No engine, no kernel.** The runner dispatches *structurally*: operations are accounted, budgeted and traced, but no value is computed and no job is scheduled. `nova-ir`'s kernel-selection table remains descriptors only.
* **No benchmark run and no performance claim.** Phase 4 takes no measurement; `wall_clock_ms = 0`; no throughput, latency, RSS or capacity figure appears anywhere. `O-phase3-04` (no measurement) stays open.
* **No `.nir` file on disk.** The runtime consumes a validated module in memory; the `.nir` container is compiler output, never authored by agents (`ADR-0013`).
* **No Phase 5 work.** No Phase 5 code was written before the project lead's explicit order (issued 2026-11-13 after this report's acceptance); Phase 5's own record lives in `PHASE5_REPORT.md`.
* **No change to `MEMORY_ENGINE_SPEC.md` beyond documentation.** The spec remains `Proposed — awaiting ratification`; Phase 4 implements against it without claiming ratification.
* **No `mmap`.** `O-phase4-02` is implemented as a streaming arena and remains open awaiting ratification.
* **No binary ABI surface.** `O-phase4-01` is the semantic contract only; the binary surface belongs to the native path (`ADR-0016`).

---

## 6. Open issues

* **`O-phase4-01`** — NOVA ABI v0 binary surface (`extern "C"`, System V register classes, pointer descriptors): cannot exist under no-libc/no-`unsafe`; deferred to the native path, awaiting ratification (`STATE.md` §4).
* **`O-phase4-02`** — `mmap` unavailable: the streaming arena is the implemented fallback; a reversal to `mmap` requires an ADR under `ADR-0010 §2.2`, awaiting ratification (`STATE.md` §4).
* **`O-phase3-04`** — no measurement recorded in Phase 3: unchanged; Phase 4 also takes no measurement.
* **Measurement in Phase 4** is deliberately absent (`STATE.md` §2 "Phase 4 takes no measurement"); `O-phase3-04` is not closed by Phase 4.

---

## 7. Entry conditions for Phase 5 — held, and Phase 5 was opened explicitly

Per the established phase-gate discipline (`STATE.md` §3, `ROADMAP.md` §2), a phase opens only on the project lead's explicit order. That order came after this report was accepted: **Phase 4 is accepted (2026-11-13), and Phase 5 was opened by the project lead's explicit order on the same day** (P5-W1 `884a612`). No Phase 5 code existed before that order; everything in Phase 5 is after it. This report was the review evidence; acceptance was the project lead's decision alone, recorded in `73b377a` and `ROADMAP.md` (Phase 4 status: accepted 2026-11-13). **Phase 5 is not accepted** and Phase 6 does not open without the lead's explicit order.

---

## 8. Explicit statement

**Phase 4 is accepted — by the project lead, 2026-11-13 (`73b377a`, `ROADMAP.md` Phase 4 status), on the strength of the exit-criteria evidence in §3.** P4-W1…P4-W5 are done; all three exit criteria evidenced; no performance claim is made anywhere. The acceptance keeps the two open decisions open (`O-phase4-01` deferred; `O-phase4-02` awaiting ratification), keeps `O-phase3-04` open (no measurement recorded), and does not accept Phase 5. **Phase 5 is not accepted**, and Phase 6 does not open without an explicit order from the project lead.

---

## 9. Verification

| Gate | Result |
|---|---|
| `cargo metadata --no-deps --format-version 1` | OK |
| `cargo build --offline` | passes (as recorded at delivery) |
| `cargo test --offline -p nova-runtime` | 71 passed, 0 failed |
| `cargo test --offline` | 520 passed, 0 failed |
| `git ls-tree -r --name-only` at the delivery commit (`464ecc7`, this report added) | **257 tracked** |
| `git ls-tree -r --name-only` at the acceptance commit (`73b377a`) | **257 tracked** |
| `git status --short` | clean |
| `grep -rn -E 'llama_cpp\|torch\|tensorflow\|llvm\|inkwell' crates/` | no matches |

The tracked set is **256 files at P4-W4 (`cd14ea7`)** — 57 Phase 0 + 119 Phase 1 + 26 Phase 2 + 28 Phase 3 + 12 P4-W1 + 8 P4-W2 + 4 P4-W3 + 2 P4-W4 = 256 — and **257 when this report (`PHASE4_REPORT.md`) landed in `464ecc7`**, unchanged by the acceptance commit `73b377a`. `DOCUMENT_MANIFEST.md` §18–§21 carries the per-unit file lists.

## 10. Phase 4 re-audit — 2026-11-14

A re-audit appended by the project lead's R8/P4 order — no earlier section is edited, no historical figure is rewritten.
Three literal facts were verified again and are recorded here; nothing else about the phase changed.

### 10.1 What was implemented here (§5.1 — one of five detection sources was done before this unit)

The spec's §5.1 table lists five detection sources. At Phase 4 delivery only the first (`/proc/meminfo`) was
implemented. This unit implemented the rest, with the engine-internal row explicitly **left open**:

| §5.1 row | Status at delivery | Status after this unit | Where |
|---|---|---|---|
| `/proc/meminfo` — `MemAvailable`, `MemTotal` | implemented (R2/Phase 4) | unchanged | `nova-core::procfs` |
| cgroup v2 — `memory.max`, `memory.current`, `memory.high`, `memory.events` | **missing** | **implemented** (`vmrss` was already absent too: `/proc/self/status`) | `nova-core::cgroup` + `nova-runtime/src/memory_pressure.rs` |
| cgroup v1 (fallback) — `memory.limit_in_bytes`, `memory.usage_in_bytes`, `memory.failcnt` | **missing** | **implemented** | same |
| process-level `VmRSS` (`/proc/self/status`) | **missing** | **implemented** | `nova-core::procfs::vmrss_bytes()` |
| engine-internal — budget utilisation ratio, pool miss rate, allocation rate, weight-arena page-fault rate | missing | **still open — by design** (requires instrumenting the allocation path; a lead decision or a later phase) | — |

**Behaviour preservation contract held.** `MemoryPressure::probe` (meminfo only) is byte-for-byte its prior
behaviour; the cgroup figures are optional inputs and never conflated with the meminfo figure — the two are
reported side by side (`pressure` via meminfo threshold, `cgroup` via its own headroom threshold of 20%, kept
separate per `MEMORY_ENGINE_SPEC.md` §5.1). The degradation ladder, the registered error codes and the event
stream were not touched. The `"max"` literal (an unlimited cgroup) is an absent source, never a zero, never a
fabricated limit. A host publishing no cgroup layout keeps exactly the pre-existing behaviour; the tests pin that.

### 10.2 HP-TINY on `nova-runtime` under a cgroup v2 scope (2 GiB)

```console
$ systemd-run --user --scope -p MemoryMax=2G cargo test --offline -p nova-runtime
Running as unit: run-p2620514-i2620515.scope; invocation ID: 615d504f00914fe2acc3c5bddc546f10
… (every test suite in the crate ran inside the 2 GiB scope) …
test result: ok. 79 passed; 0 failed; …
```

**79 passed; 0 failed** inside `MemoryMax=2G` — including the new detection-related suites.

### 10.3 The re-verification table (all entries literals of this unit's runs)

| Gate | Result |
|---|---|
| `cargo build --offline` | Finished; **0 warnings** |
| `cargo test --offline` | **788 passed; 0 failed** |
| `cargo test --offline -p nova-runtime` | **79 passed; 0 failed** |
| `cargo test --offline -p nova-tensor` | **200 passed; 0 failed** |
| `cargo test --offline -p nova-tensor --features legacy-mode` | **206 passed; 0 failed** |
| `cargo test --offline -p nova-tensor --features modern-mode` | **203 passed; 0 failed** |
| `cargo test --offline -p nova-core --test boundary` | **10 passed; 0 failed** (incl. the cgroup/vmrss containment test) |
| `cargo test --offline -p nova-conformance --test spine_vertical` | **5 passed; 0 failed** |
| `cargo test --offline -p nova-conformance --test spine_tensor` | **5 passed; 0 failed** |
| `cargo test --offline -p nova-conformance --test canonical_determinism` | **5 passed; 0 failed** |
| `cargo test --offline -p nova-tensor --test avx2` | **9 passed; 0 failed** |
| Phase 4 criterion 1 (structured refusal) | `budget_refusal.rs` **8 passed** |
| Phase 4 criterion 2 (degradation reporting, `NOVA4014`) | `kv_cache.rs` **10 passed** (`nova4014_is_registered` included); `memory_pressure.rs` **15 passed** |
| Phase 4 criterion 3 (teardown) | `teardown.rs` **6 passed** |
| `find . -name '*.nir'` | **0** |
| `grep -rn -E 'llama_cpp|torch|tensorflow|llvm|inkwell' crates/` | **0 matches** |
| `grep -rn 'unwrap_or(Effect::Pure)' crates/` | **0 matches** |
| `grep -rn -E 'unsafe fn|unsafe {' crates/ --include=*.rs | grep -v tests | grep -v 'sse2.rs|avx2.rs'` | **0 matches** |
| Census of this unit's edits vs §7 | `git diff 6658250 HEAD -- TENSOR_ENGINE_SPEC.md` shows exactly the R5/R7 additions from before this unit — **this unit did not touch §7** |
| `stash@{0}`, `stash@{1}` | present, untouched |
| `bench/results/*` | untracked, uncommitted |

### 10.4 The three exit criteria, restated honestly at re-audit

* **Criterion 1 — refusal before OOM.** Re-verified (`budget_refusal.rs`, **8 passed**). Unchanged, still **Met**.
* **Criterion 2 — degraded runs report what was degraded.** Re-verified (`memory_pressure.rs`, **15 passed**;
  `kv_cache.rs`, **10 passed**). Unchanged, still **Met**.
* **Criterion 3 — session teardown releases everything.** Re-verified (`teardown.rs`, **6 passed**). Unchanged, still **Met**.

**§5.1 was 1 of 5; now implemented: meminfo + cgroup v2 + VmRSS (+ v1 fallback); engine-internal signals are still open**
(they require instrumenting the allocation path — a lead decision or a later phase, recorded in `STATE.md` as `O-phase4-03`).
`MEMORY_ENGINE_SPEC.md` §5.1 is now satisfied to a higher degree; the spec itself remains **proposed** and was not touched.
No measurement was taken; nothing is claimed about performance. `O-phase4-01` (ABI) and `O-phase4-02` (mmap) remain
neither done nor unblocked — as before. Phase 5 is accepted with recorded conditions (2026-11-14); Phase 4's acceptance
is unchanged (2026-11-13); **Phase 6 remains closed**.
