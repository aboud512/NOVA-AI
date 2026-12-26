# NOVA Pending Decisions Register — السجل الموحّد للقرارات المعلّقة

**Document id:** `NOVA-PENDING-REGISTER-001`
**Date:** 2026-12-26
**Purpose:** one durable, indexed place for every open question, unratified
proposal, and NOT-VERIFIED limitation carried across the DART campaign reports,
phase reports, and ADRs. Today these items are scattered through ~90 report
files; this register is the single checklist to close before any release gate.

**Maintenance rule:** append-only rows; a row moves to *Closed* (with evidence
link) rather than being deleted. Every report that raises an open item must add
a row here in the same change.

---

## Open items

| # | Item | Source | Type | Blocking? | Proposed owner / next step |
|---|------|--------|------|-----------|----------------------------|
| P-01 | Tie-aware Top-5 acceptance criterion: ratify or reject on a near-tie-rich validation set | `DART_C25_FINAL_REPORT.md` §G/§J | Numerical decision (ADR-0011 amendment candidate) | Yes — gates any change to strict Top-5 REJECTED status | Draft validation set per `docs/DART_RESUME_PROTOCOL.md` R4; new ADR either way |
| P-02 | ≥100 runs per Prompt/Mode cell for high-confidence P95 (currently 45; rank intervals wide, e.g. Short FMA [106,189] s) | `DART_C25_FINAL_REPORT.md` §I | Statistical gap | Yes — blocks any published P95 claim | Resume campaign under `docs/DART_RESUME_PROTOCOL.md` (R4) |
| P-03 | Multi-CPU verification of FMA subnormal behaviour (only i5-7200U tested) | `DART_C25_FINAL_REPORT.md` §E/§I | Hardware coverage gap | Yes — blocks "portable" claims for FMA path | Second physical CPU or QEMU x86-cpu-model matrix (`-cpu haswell` vs `-cpu skylake-client`) as build/run smoke only, clearly labelled simulated |
| P-04 | Physical no-AVX2 execution test of `legacy-mode` fallback (build-only verified) | `DART_C25_FINAL_REPORT.md` §F | Hardware coverage gap | No — fallback correctness argued but unproven | QEMU `-cpu core2duo`/`qemu64` run of the real model, or borrowed hardware; label result VERIFIED-BY-SIMULATION until physical |
| P-05 | Non-x86 (ARM64/NEON) coverage of DART paths | `DART_C25_FINAL_REPORT.md` §I; ADR-0007/0027 | Platform scope | No — deferred by ADR-0007, but roadmap should state when | Add ARM64 CI job (done in `.github/workflows/ci.yml` for build/test); engine benchmark deferred |
| P-06 | 256-token independent numerical validation | `DART_C25_FINAL_REPORT.md` §I | Validation gap | Yes — part of publication readiness | Schedule in DART-C26 manifest |
| P-07 | Base GEMV decision documentation (why scalar base kernel retained while FMA variant is experimental default-off) | `NOVA_PERFORMANCE_INVESTIGATION.md`; C-series reports | Engineering documentation | No | Record as ADR-0033 once lead confirms rationale |
| P-08 | FMA tag semantics finalisation across engines (mode-dependent FTZ/DAZ, MXCSR restore contract) | `DART_C25_FINAL_REPORT.md` §E | Contract clarity | Yes — mislabelled tags break reviewability (ADR-0024) | Amend `INFERENCE_ENGINE_SPEC.md` with the MXCSR save/restore invariant + regression test |
| P-09 | Evidence durability: campaign artefacts previously lived under `/tmp` (C22 wipe) | `STATUS.md` line ~287; `docs/DART_RESUME_PROTOCOL.md` | Process gap | Closed-in-progress | Reference tooling complete & self-tested (`capture_device.sh`, `validate_manifest.py`, `dart_resume_plan.py`, `archive_campaign.py`); adopt in DART-C26 |
| P-10 | Unified flag analyser: several reports hand-parse feature flags (avx2/fma/gfni…); no single tested implementation | `S_ALL_AUDIT.md`; C-series | Code quality | No | Consolidate into `nova-core` (or `nova-capabilities`) with unit tests incl. synthetic cpuinfo fixtures |
| P-11 | STATE.md size (~365 KB) and DOCUMENT_MANIFEST.md (~271 KB) hurt diff/review ergonomics | repo root | Hygiene | No | Archive historical sections to `docs/archive/`; keep current-state slice only |
| P-12 | Rejected experiments ledger (scheduler revival, unified kernel) exists only inside report prose | `DART_C25_FINAL_REPORT.md` §J ("do not revive") | Governance | No | Create `decisions/REJECTED.md` index referencing source reports; link from `decisions/README.md` |
| P-13 | ADR-0028 (engine/kernel language policy) still **Proposed**; Phase 8 study pending | `decisions/README.md` index | Decision open | Blocks tier-2 optimisation commitments | Keep on Phase 8 schedule; no implementation may claim conformance meanwhile |
| P-14 | ADR-0031 open items ("Open items are documented in the ADR and remain open") | `decisions/ADR-0031...md` | Decision partially open | Per-item | Enumerate each into this register when work touches it |
| P-15 | Confirmed root causes for all 4 failing CI checks (PR #6–#10): (a) `device fingerprint tooling` exit 126 (`scripts/capture_device.sh: Permission denied`); (b) `build-and-test` x86+ARM exit 1 (`cargo fmt --all --check` failed before build/test); (c) `bench harness self-test` exit 101 (3 tests in `crates/nova-bench/tests/harness.rs` lines 114, 371 & `a_document_written_to_a_directory_is_the_readable_truth` assert hardcoded `"HP-SKY"` instead of runner `"UNKNOWN"`) | GitHub Actions logs (2026-12-26) | CI / test portability | Yes — blocks green CI on PR #6–#10 | Apply `docs/RELEASE/CI_WORKFLOW_PATCH.md` to `.github/workflows/ci.yml`, run `cargo fmt --all` once, and remove `"HP-SKY"` hardcoding in `crates/nova-bench/tests/harness.rs` |
| P-16 | Remaining batch 3–6 hardening items after PR #5 (`feat/dart-mem-safety-batch-2`) | Open PR stack #1–#5 | Code quality / perf | No | Remove last 14 production `.unwrap()`, add `OnceLock` caches in `experimental_format.rs` & `real_forward.rs`, zero-alloc `fnv_hash_u16` in `tile.rs` |
| P-17 | CI zero-external-dependency gate (ADR-0010) missing from `.github/workflows/ci.yml` | `.github/workflows/ci.yml`; ADR-0010 | Governance / CI | No | Included in `docs/RELEASE/CI_WORKFLOW_PATCH.md` (`grep -q '^source = ' Cargo.lock`) |

## Closed items

| # | Item | Closed | Evidence | Residual caveats |
|---|------|--------|----------|------------------|
| C-01 | Remove accidental local-only scratch file `tmp_bench/bench_gemv.rs` (unused imports `gemm_blocked`, `ReduceOrder`) | 2026-12-26 | `feat/pr6-ci-fix-and-cleanup` | None; benchmark remains out of git per doc header |

---

## Notes

* "Blocking?" means blocking the next **release/publication gate**, not ordinary
  development.
* This register deliberately duplicates nothing: each row points at the source
  document for full context.
* Related tooling: `scripts/capture_device.sh` (device fingerprint),
  `scripts/validate_manifest.py` (manifest checks),
  `scripts/dart_resume_plan.py` (resume scheduler),
  `scripts/archive_campaign.py` (anti-wipe checksum/archive),
  `docs/DART_RESUME_PROTOCOL.md` (evidence & resume rules),
  `.github/workflows/ci.yml` (continuous build/test).
