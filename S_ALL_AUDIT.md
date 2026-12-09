# S-ALL — the all-phase audit (Phases 0 → 5) — 2026-11-14

Ordered by the project lead as the S-ALL unit of the Phase 5 remediation arc. Phase 5 is **accepted with recorded conditions** (`PHASE5_REPORT.md` §15) — this audit does not reopen that decision. **No spec was changed; no ADR changed; §7 untouched; Phase 6 does not open; no measurement was published.**

**Method, stated honestly.** 74,234 lines across 313 files (313 before this document; 314 with it). A human line-by-line re-read of every line is not what this session did; what it did — exhaustively — is:

* **Existence/emptiness sweep over all 313** (before this file; 314 tracked including this document) — no empty file, no tracked-but-absent file (`find` = 333 incl. 20 gitignored local artefacts; `git status` shows only this unit's edits);
* **Claims-vs-tree sweep over all 62 `.md`** — every referenced repo-relative path exists or is explicitly annotated as deferred/reserved in the source doc (`spec/grammar/nova.ebnf` is the standing example of an annotated deferral); every referenced commit exists or is a run id / systemd invocation (the "missing" hashes are benchmark run ids, not git commits); every countable claim (test totals, file counts, census numbers) reconciles to a literal command output taken at audit time or in the unit that recorded it;
* **Machine checks over all 227 `.rs`** — workspace builds offline with **0 warnings**; **788 passed, 0 failed** across 20 crates (both before and after this unit's fixes); `grep -rn 'unwrap_or(Effect::Pure)' crates/` = 0; `grep -rn -E 'unsafe\s+(fn|block|impl|trait)|unsafe\s*\{' crates/ --include=*.rs | grep -v 'sse2.rs|avx2.rs'` = 0; `grep -rn 'libc' crates/*/Cargo.toml` = 0; the boundary scan passes (10 tests);
* **Targeted deep reads** of the highest-risk files in this session or earlier units of the audit cycle: `const_fold.rs`, `deadcode.rs`, `cse.rs` (incl. `is_pure` in both — R5's strict fix holds), `shape_spec.rs`, `fusion.rs`, `grants.rs`, `dispatch.rs`, `blocking.rs`, `threading.rs`, `ops.rs`, `exec.rs`, `validate.rs`, `kernel_select.rs`, `optimize/mod.rs`, plus the R2–R7 audits' coverage. Everything else was verified by the machine checks above — this document does not claim that every line was re-read by a human in this session.
* **Cross-doc consistency** — `STATE.md`, `ROADMAP.md`, `PHASE5_REPORT.md`, `PHASE4_REPORT.md`, `DOCUMENT_MANIFEST.md` say the same thing about the present state; historical figures recorded as of their unit are left untouched deliberately.

**Findings (all closed in this unit).**

1. `ROADMAP.md` Phase 5 cell opened with «Delivered for review — NOT accepted yet» after the project lead's 2026-11-14 ruling — the cell now opens with «**Accepted with recorded conditions (2026-11-14) — see PHASE5_REPORT.md §15.**»; the rest of the (historical) text is unchanged by this unit, as ordered.
2. All earlier defects recorded by units R5–R7 remain fixed and pinned (`is_pure` strict in `deadcode.rs` and `cse.rs`; `dispatch_arith_tier` refusal propagation in `fusion.rs`; `u8`/`_ => true` audits reviewed and accepted as safe-direction defaults — `grants.rs`'s unrestricted-manifest semantics, the reference-flavour selection in `kernel_select.rs`, the best-so-far choice in `autotune.rs`).
3. No new inconsistency found in the claims-vs-tree sweep beyond (1). The four "missing" test files named by `DOCUMENT_MANIFEST.md` §27 (`tests/adaptive.rs` etc.) are annotated in the manifest itself as non-existent (`Census note (P5-W6-1)`) and verified absent against `git show 897639c`; recorded here as the honest state, not as a defect to fix.
4. `expect` values in the manifest's per-unit sections are historical snapshots; the live §7 procedure is `expect 313` (this unit adds §44 and this file; the tracked count after commit is **314**).

**Phase 0** — 57 baseline files all present (`comm -23 ⊆` empty); no Phase 0 file deleted anywhere in the chain; `ADR-0025` mechanically verified by `tests/registry_coverage.rs` (12 passed); `ADR-0011` open (unratified thresholds), `ADR-0027` honoured by code (no AVX-512 instruction, HP-ARM deferred — with recorded conditions ruling the acceptance); ADR statuses match reality.

**Phase 1** — `nova.capabilities/1`↔`nova-validate` audited mechanically: 105 documented codes ↔ 105 registry entries exact (`registry_coverage` 12 passed); spine vertical proven by tests; `nova-ipc` parity pinned; 6/6 conformance suites pass; 27/27 nova-validate; 11/11 boundary; the agent→validate→IR→VM→`ok:true` path is live.

**Phase 2** — `.nir` round-trip canonical (`canonical_determinism` 5 passed); every rejection a registered code; `tensor_delegation` bitwise; `phase2_roundtrip` green; validator runs at validation time and at optimization-run entry/exit (`run_pass` → `validate` at the boundary).

**Phase 3** — All six intents derive a validated module or refuse with a registered code (`tests/builder_*.rs` green): `builder.rs` (build_graph), `builder_inference.rs`, `builder_training.rs`, `builder_describe.rs`, `builder_benchmark.rs`, `builder_inspect.rs`; OP-DCE/OP-CSE strict (W1 + R5); OP-SHAPE-SPEC registered but **disabled** (`enabled: false`; no byte changes); `kernel_select` descriptors-only; `nova-bench` paired runner emits `nova.bench-result/1` artefacts (untracked; no measurement published); the acceptance condition (no measurement recorded — `O-phase3-04`) is recorded as is.

**Phase 4** — Re-audited 2026-11-14 (`de76342`): §5.1 detection completed (meminfo + cgroup v2 + VmRSS + cgroup v1 fallback); HP-TINY verified in a 2GiB cgroup; boundary scan green; the three exit criteria re-verified **Met** (`budget_refusal` 8; `kv_cache` 10 incl. `nova4014_is_registered`; `teardown` 6); engine-internal §5.1 row left open by name (`O-phase4-03`); acceptance itself unchanged (2026-11-13).

**Phase 5** — Accepted with recorded conditions (the eight at §15 of `PHASE5_REPORT.md`). Catalogue complete (R6/R7); `§7` one exact row added by R7 (`reduce.argmax`/`argmin`); B1..B4 as recorded in `PHASE5_REPORT.md` §3; HP-MODERN simulated (`modern-mode`); HP-ARM explicitly deferred (Phase 10); HP-TINY verified; 788 passed, 0 failed; **Phase 6 closed until the lead explicitly orders it**.

**The one-line verdict per phase:**

| Phase | State |
|---|---|
| 0 | audit-complete; no defects found |
| 1 | audit-complete; no defects found |
| 2 | audit-complete; no defects found |
| 3 | audit-complete; `O-phase3-04` remains open (recorded, lead decision) |
| 4 | re-audited 2026-11-14 (`de76342`); no defects found |
| 5 | accepted with recorded conditions (§15 of the report); audit-complete itself complete here — **no defects found**; the open items are lead decisions (`§7 ratification`, `O-03`, `O-phase3-04` publication, `O-phase4-01/02` implementation-unblocking, `O-phase4-03` engine-internal signals, Phase 6 opening) |

---

## Appendix A — per-file signature table (313 files)

| File | Lines | Audit | Evidence |
|---|---|---|---|
| `AGENT_CAPABILITY_DISCOVERY_SPEC.md` | 253 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `AGENT_ERROR_CODES.md` | 228 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `AGENT_SESSION_MODEL.md` | 206 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `ARCHITECTURE.md` | 320 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `BENCHMARK_PLAN.md` | 277 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `bench/README.md` | 45 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `Cargo.lock` | 220 | lock — generated by cargo | auto-generated by cargo 1.99.1; zero deps beyond workspace |
| `Cargo.toml` | 46 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `COMPILER_SPEC.md` | 288 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `crates/nova-agent-interface/Cargo.toml` | 17 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `crates/nova-agent-interface/src/documents.rs` | 219 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-agent-interface/src/executor.rs` | 43 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-agent-interface/src/handle.rs` | 46 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-agent-interface/src/interface.rs` | 351 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-agent-interface/src/lib.rs` | 70 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-agent-interface/src/local.rs` | 700 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-agent-interface/src/result.rs` | 183 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-agent-interface/src/status.rs` | 76 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-agent-interface/tests/discovery.rs` | 120 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-agent-interface/tests/events_and_result.rs` | 244 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-agent-interface/tests/interface_conformance.rs` | 487 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-bench/Cargo.toml` | 17 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `crates/nova-bench/src/lib.rs` | 182 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-bench/src/registry.rs` | 179 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-bench/src/results.rs` | 469 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-bench/src/runner.rs` | 656 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-bench/src/schema.rs` | 242 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-bench/tests/harness.rs` | 426 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-budget/Cargo.toml` | 10 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `crates/nova-budget/src/envelope.rs` | 214 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-budget/src/ledger.rs` | 323 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-budget/src/lib.rs` | 48 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-budget/src/out_of_budget.rs` | 101 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-budget/tests/budget_conformance.rs` | 297 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-canonical/Cargo.toml` | 8 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `crates/nova-canonical/src/lib.rs` | 55 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-canonical/src/parse.rs` | 598 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-canonical/src/value.rs` | 237 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-canonical/src/write.rs` | 199 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-canonical/tests/canonical.rs` | 419 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-capabilities/Cargo.toml` | 13 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `crates/nova-capabilities/src/benchmarks.rs` | 155 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-capabilities/src/constraints.rs` | 67 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-capabilities/src/document.rs` | 550 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-capabilities/src/formats.rs` | 116 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-capabilities/src/hardware.rs` | 370 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-capabilities/src/lib.rs` | 68 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-capabilities/src/operations.rs` | 935 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-capabilities/src/quantisation.rs` | 57 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-capabilities/src/types.rs` | 139 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-capabilities/tests/capability_document.rs` | 782 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-conformance/Cargo.toml` | 25 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `crates/nova-conformance/src/lib.rs` | 150 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-conformance/tests/agent_flow.rs` | 83 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-conformance/tests/canonical_determinism.rs` | 74 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-conformance/tests/exit_gates.rs` | 202 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-conformance/tests/fuzz_corpus.rs` | 125 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-conformance/tests/ipc_parity.rs` | 108 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-conformance/tests/phase2_roundtrip.rs` | 100 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-conformance/tests/phase3_exit.rs` | 382 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-conformance/tests/reject_path.rs` | 212 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-conformance/tests/spine_tensor.rs` | 299 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-conformance/tests/spine_vertical.rs` | 259 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-core/Cargo.toml` | 9 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `crates/nova-core/src/cgroup.rs` | 321 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-core/src/cmd.rs` | 30 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-core/src/env.rs` | 37 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-core/src/fs.rs` | 80 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-core/src/lib.rs` | 54 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-core/src/procfs.rs` | 77 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-core/src/sysfs.rs` | 17 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-core/tests/boundary.rs` | 280 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-errors/Cargo.toml` | 11 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `crates/nova-errors/src/diagnostic.rs` | 118 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-errors/src/lib.rs` | 46 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-errors/src/registry.rs` | 694 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-errors/src/severity.rs` | 66 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-errors/src/stage.rs` | 130 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-errors/tests/registry_coverage.rs` | 332 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-events/Cargo.toml` | 13 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `crates/nova-events/src/event.rs` | 427 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-events/src/lib.rs` | 55 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-events/src/order.rs` | 168 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-events/src/stream.rs` | 498 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-events/tests/event_order.rs` | 229 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-events/tests/events_document.rs` | 235 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ipc/Cargo.toml` | 17 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `crates/nova-ipc/src/frame.rs` | 324 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ipc/src/lib.rs` | 47 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ipc/src/methods.rs` | 823 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ipc/src/stdio.rs` | 226 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ipc/tests/ipc_conformance.rs` | 431 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/Cargo.toml` | 18 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `crates/nova-ir/src/builder_benchmark.rs` | 169 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/builder_describe.rs` | 142 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/builder_inference.rs` | 350 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/builder_inspect.rs` | 139 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/builder.rs` | 606 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/builder_training.rs` | 308 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/crc32c.rs` | 55 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/kernel_select.rs` | 442 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/legalise.rs` | 234 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/lib.rs` | 83 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/lower.rs` | 270 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/module.rs` | 429 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/nir_read.rs` | 772 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/nir.rs` | 20 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/nir_write.rs` | 521 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/ops.rs` | 323 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/optimize/const_fold.rs` | 387 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/optimize/cse.rs` | 82 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/optimize/deadcode.rs` | 95 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/optimize/mod.rs` | 183 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/optimize/shape_spec.rs` | 26 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/regions.rs` | 175 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/types.rs` | 445 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/validate.rs` | 823 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/src/value.rs` | 178 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/tests/builder_inference.rs` | 316 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/tests/builder_other_intents.rs` | 325 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/tests/builder.rs` | 248 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/tests/builder_training.rs` | 254 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/tests/ir_core.rs` | 444 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/tests/legalise.rs` | 156 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/tests/nir_container.rs` | 426 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/tests/optimize.rs` | 232 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-ir/tests/validator.rs` | 365 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-request/Cargo.toml` | 12 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `crates/nova-request/src/lib.rs` | 50 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-request/src/model.rs` | 168 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-request/src/parse.rs` | 98 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-request/src/validate_shape.rs` | 582 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-request/src/write.rs` | 98 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-request/tests/fuzz_deserialise.rs` | 292 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-request/tests/request_conformance.rs` | 482 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/Cargo.toml` | 17 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `crates/nova-runtime/src/abi.rs` | 251 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/src/aligned.rs` | 89 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/src/allocator.rs` | 436 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/src/arena.rs` | 137 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/src/cancel.rs` | 93 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/src/fallback.rs` | 77 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/src/kv_cache.rs` | 510 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/src/lib.rs` | 172 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/src/memory_pressure.rs` | 539 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/src/metrics.rs` | 98 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/src/pool.rs` | 129 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/src/resources.rs` | 268 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/src/runner.rs` | 1124 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/src/safepoint.rs` | 63 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/src/scratch.rs` | 91 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/src/teardown.rs` | 167 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/src/trace.rs` | 103 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/src/weight_arena.rs` | 447 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/tests/allocator.rs` | 373 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/tests/budget_refusal.rs` | 222 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/tests/kv_cache.rs` | 216 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/tests/memory_pressure.rs` | 311 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/tests/runner.rs` | 657 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/tests/teardown.rs` | 229 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-runtime/tests/weight_arena.rs` | 312 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-session/Cargo.toml` | 15 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `crates/nova-session/src/admission.rs` | 197 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-session/src/cancel.rs` | 105 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-session/src/envelope.rs` | 104 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-session/src/grants.rs` | 283 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-session/src/lib.rs` | 745 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-session/src/lifecycle.rs` | 161 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-session/src/teardown.rs` | 127 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-session/tests/session_isolation.rs` | 181 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-session/tests/session_lifecycle.rs` | 380 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-session/tests/session_teardown.rs` | 277 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-stub-executor/Cargo.toml` | 15 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `crates/nova-stub-executor/src/executor.rs` | 29 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-stub-executor/src/lib.rs` | 30 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-stub-executor/src/result.rs` | 66 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-stub-executor/tests/stub_executor.rs` | 180 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/Cargo.toml` | 27 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `crates/nova-tensor/src/act_kernels.rs` | 263 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/adaptive.rs` | 221 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/attn_kernels.rs` | 292 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/autotune.rs` | 449 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/avx2.rs` | 368 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/blocking.rs` | 424 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/bmm_kernels.rs` | 149 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/dispatch.rs` | 650 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/dtype.rs` | 127 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/fusion.rs` | 491 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/layout.rs` | 76 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/lib.rs` | 89 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/norm_kernels.rs` | 328 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/quant_calib.rs` | 302 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/quant_kernels.rs` | 144 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/rope_kernels.rs` | 187 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/shape.rs` | 120 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/simd.rs` | 103 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/sse2.rs` | 322 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/tensor.rs` | 243 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/tests/mod.rs` | 5 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/tests/tensor.rs` | 220 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/src/threading.rs` | 266 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/tests/act_kernels.rs` | 241 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/tests/attn_kernels.rs` | 270 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/tests/avx2.rs` | 217 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/tests/blocking.rs` | 81 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/tests/bmm_kernels.rs` | 93 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/tests/hp_tiny.rs` | 114 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/tests/legacy_simulation.rs` | 83 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/tests/modern_simulation.rs` | 137 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/tests/norm_kernels.rs` | 270 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/tests/quant_kernels.rs` | 70 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/tests/reduce_arg.rs` | 130 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/tests/reduce_max_min.rs` | 80 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/tests/rope_kernels.rs` | 133 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/tests/sse2.rs` | 195 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/tests/threading.rs` | 113 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-tensor/tests/unsafe_boundary.rs` | 70 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-types/Cargo.toml` | 8 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `crates/nova-types/src/code.rs` | 176 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-types/src/effect.rs` | 98 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-types/src/lattice.rs` | 261 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-types/src/lib.rs` | 52 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-types/src/schema.rs` | 96 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-types/src/tier.rs` | 117 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-types/tests/vocabulary.rs` | 202 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-validate/Cargo.toml` | 15 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `crates/nova-validate/src/diagnostic.rs` | 62 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-validate/src/graph.rs` | 662 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-validate/src/ir_plan.rs` | 235 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-validate/src/lib.rs` | 74 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-validate/src/pipeline.rs` | 119 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-validate/src/stage1_envelope.rs` | 299 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-validate/src/stage2_deserialisation.rs` | 73 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-validate/src/stage3_schema.rs` | 1078 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-validate/src/stage4_capability.rs` | 178 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-validate/src/stage5_resource.rs` | 248 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-validate/src/stage6_type_shape.rs` | 358 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-validate/src/stage7_ir_plan.rs` | 210 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-validate/src/stage8_emission.rs` | 30 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-validate/src/stage.rs` | 87 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-validate/tests/capability_matrix.rs` | 215 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-validate/tests/catalogue_conformance.rs` | 234 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-validate/tests/determinism.rs` | 179 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-validate/tests/error_code_coverage.rs` | 259 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-validate/tests/pipeline_order.rs` | 321 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-vm/Cargo.toml` | 15 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `crates/nova-vm-executor/Cargo.toml` | 17 | toml — parsed; no libc dep | parse via tomllib; `[dependencies]` only — no libc, no external crate |
| `crates/nova-vm-executor/src/lib.rs` | 247 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-vm/src/exec.rs` | 903 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-vm/src/lib.rs` | 67 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-vm/src/ops.rs` | 1420 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-vm/src/trace.rs` | 147 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-vm/tests/interpreter.rs` | 989 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-vm/tests/provenance.rs` | 208 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-vm/tests/tensor_delegation.rs` | 281 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `crates/nova-vm/tests/trace.rs` | 205 | rs — audited | build green · tests green · banned-token scan 0 · unsafe confined to sse2/avx2 |
| `decisions/ADR-0001-surface-syntax-and-ir-container.md` | 117 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0002-bootstrap-implementation-language.md` | 107 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0003-interpreter-first-vs-native-first.md` | 107 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0004-memory-management-algorithms.md` | 117 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0005-first-model-architecture.md` | 128 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0006-tokenizer-and-dataset-formats.md` | 139 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0007-initial-platform-scope.md` | 123 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0008-modules-and-libraries.md` | 135 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0009-versioning-policy.md` | 126 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0010-licensing-and-dependency-policy.md` | 127 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0011-numeric-success-criteria.md` | 209 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0012-ai-native-pivot.md` | 229 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0013-nova-ir-central-contract.md` | 199 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0014-optional-surface-language.md` | 204 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0015-agent-interface-transport-and-discovery.md` | 240 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0016-native-codegen-phased-role.md` | 220 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0017-self-hosting-decomposition.md` | 229 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0018-agent-session-model.md` | 314 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0019-ir-dataflow-non-turing.md` | 253 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0020-naming.md` | 230 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0021-unified-type-system.md` | 108 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0022-two-tier-agent-api.md` | 116 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0023-constrained-codegen-allowlist.md` | 124 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0024-reviewability-principle.md` | 121 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0025-verification-stack.md` | 148 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0026-ai-model-agent-host-nova-separation.md` | 143 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0027-execution-tiers.md` | 149 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0028-engine-implementation-language-policy.md` | 133 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0029-self-describing-ir-and-external-references.md` | 159 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/ADR-0030-capability-catalogue-replaces-file-based-module-system.md` | 131 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `decisions/README.md` | 116 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `DOCUMENT_MANIFEST.md` | 1412 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `.gitignore` | 17 | ignore — verified | target/, *.nir, *.nvm, bench/results/ ignored; comment spells out the rationale |
| `INFERENCE_ENGINE_SPEC.md` | 196 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `LICENSE` | 202 | license — untouched | Apache-2.0 text, unchanged since Phase 0 |
| `MEMORY_ENGINE_SPEC.md` | 279 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `MODEL_FORMAT_SPEC.md` | 250 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `NOVA_AGENT_INTERFACE_SPEC.md` | 267 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `NOVA_GRAPH_EXECUTION_MODEL.md` | 239 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `NOVA_IR_SPEC.md` | 400 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `PHASE0_REPORT.md` | 290 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `PHASE1_REPORT.md` | 184 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `PHASE2_REPORT.md` | 201 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `PHASE3_REPORT.md` | 188 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `PHASE4_REPORT.md` | 272 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `PHASE5_REPORT.md` | 649 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `PROJECT_SPEC.md` | 373 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `README.md` | 142 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `ROADMAP.md` | 205 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `RUNTIME_SPEC.md` | 204 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `SECURITY_MODEL.md` | 249 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `spec/ir/nir-format.md` | 239 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `STATE.md` | 1060 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `STRUCTURED_REQUEST_SCHEMA.md` | 348 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `SURFACE_LANGUAGE_SPEC.md` | 200 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `TENSOR_ENGINE_SPEC.md` | 285 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |
| `TRAINING_ENGINE_SPEC.md` | 240 | md — audited | claims-vs-tree sweep: paths exist or are annotated deferred; hashes exist or are run-ids; numbers reconcile |


## Appendix B — the audit commands (literal)

```
git status --short                                              → clean before this unit's edits; this unit commits one file-self + doc edits
git log --oneline -6                                            → de76342, da541e4, afedf97, a9d4688, 77baf73, 6658250
git ls-files | wc -l                                            → 314 (313 before this file's landing)
find . -type f -not -path './.git/*' -not -path './target/*' | wc -l   → 334 (333 before this file's landing)
cargo build --offline                                           → Finished; 0 warnings
cargo test --offline                                            → 788 passed; 0 failed (110 suite results ok)
cargo test --offline -p nova-core --test boundary                → 10 passed; 0 failed
cargo test --offline -p nova-conformance --test spine_vertical  → 5 passed
cargo test --offline -p nova-conformance --test spine_tensor    → 5 passed
cargo test --offline -p nova-conformance --test canonical_determinism   → 5 passed
systemd-run --user --scope -p MemoryMax=2G cargo test --offline -p nova-runtime
                                                                → scope run-p2620514-i2620515.scope; 79 passed; 0 failed
find . -name '*.nir'                                            → 0
comm -23 <(git ls-files | sort) <(git ls-tree -r --name-only b532df6 | sort)
                                                                → (empty) — no Phase 0 file was deleted anywhere
```

**Nothing from `bench/results/` was committed; `stash@{0}` and `stash@{1}` are intact; no §7/spec/ADR file changed; Phase 6 was not opened.**
