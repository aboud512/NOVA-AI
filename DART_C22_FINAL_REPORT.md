# DART-C22 — Final Report

- **Date:** 2026-11-30
- **HEAD before/after:** `44dde0eaa737ec1d07c4c00fa26289285b31d2ba`
- **Branch:** `feat/phase1-agent-interface`
- **Git status:** 72 → 74 entries (new scheduler test + final report); no commit/push/reset/clean
- **C1–C21:** all changes and stashes preserved; C21 evidence verified (32/32)

## A. Executive summary

C22 is a qualification phase. Three workstreams were executed: (1) expanded
statistical benchmark with 250 independent runs and run-level P95 for the
short prompt, (2) a documented FP contract approved as experimental, and
(3) an isolated test-only Base+Residual scheduling experiment, which was
**REJECTED** because pre-staging was bit-identical but ~4 % slower.

No kernel, dispatcher, cache, quantisation or default was changed. BF16
remains DEFAULT; FMA remains `VALIDATED — EXPERIMENTAL`.

## B. Git state

HEAD unchanged; branch unchanged; two stashes intact. Only new source file:
`crates/nova-dart/tests/c22_scheduler_experiment.rs` (test-only, `#[ignore]`).
No commit, no push, no destructive operation.

## C. Statistical qualification

| Prompt | Runs/mode | Run-level P95 |
|---|---:|---|
| Short | 30 | `VERIFIED` |
| Medium | 10 | `NOT VERIFIED` |
| Long | 10 | `NOT VERIFIED` |

Short wall P95: BF16 182.8 s, Legacy 184.5 s, AVX2 159.1 s, FMA 155.3 s,
Bounded 157.7 s. Short decode tok/s: BF16 0.597, Legacy 0.590, AVX2 0.862,
FMA 0.856, Bounded 0.875 (P95 0.727 / 0.725 / 1.030 / 1.047 / 1.047).
All fused modes beat BF16 on all prompts. Full tables in
`statistics/STATISTICAL_ANALYSIS.md`, raw runs in `raw/statistical_runs.json`.

## D. Forced generation investigation

`steps = (prompt_len − 1) + max_tokens = 25 + 32/64/128 = 57/89/153`.
`VERIFIED` from C19 plan + raw JSON; no error, no data modified.

## E. Memory measurement

C21 raw memory fields were in kB (KiB) from `/proc/<pid>/status`; conversion
÷1024 → MiB, ÷1,048,576 → GiB; PSS read separately. `VERIFIED`.
C22 250-run campaign peak-RSS values could not be recovered because `/tmp`
stderr files were wiped by a server restart; those values are `NOT VERIFIED`
as peaks and were not altered. A separate corrected 20-run campaign
(`reports/MEMORY_REPORT.md`) measured peak VmHWM 3,777,134 KiB (FMA, short)
vs 5,071,694 KiB (legacy, short): saving **1,294,560 KiB ≈ 1.23 GiB (25.5 %)**
= 95.8 % of the C18 historical saving; PSS shows the same gap. `VERIFIED`.

## F. FP contract

`fp_contract/FP_NUMERICAL_CONTRACT.md`: `APPROVED — EXPERIMENTAL CONTRACT`.
Only `"1"` enables FMA (`fma_requested` + unit test). AVX2/FMA detection
separate; scalar fallback retained; FP32 accumulation order documented;
thresholds (cosine ≥0.99999, argmax/Top-5 100 %, KL ≤1e-6) are PROPOSED
values adopted experimentally, not a production spec. Signed-zero and
FTZ/DAZ remain `NOT VERIFIED`. FMA is not production-approved.

## G. Base+Residual scheduler

`scheduler/BASE_RESIDUAL_SCHEDULER_EXPERIMENT.md`: isolated test-only prototype
compares interleaved staging vs bounded pre-staging on 576 real tiles,
30 reps each. Results: 307.72 ms vs 320.61 ms (+4.2 % slower), max_abs = 0.0.
Decision: **REJECTED**; no production integration, no kernel change.

## H. Regression and validation

Default suite 1357 passed / 0 failed / 11 ignored; fused-feature suite
1372 passed / 0 failed / 17 ignored (new ignored scheduler test, explicitly
run and passed); zero warnings; C21 evidence intact.

## I. Evidence integrity

`$NOVA_EVIDENCE_DIR/C22/` with `audit/`, `statistics/`,
`raw/`, `fp_contract/`, `scheduler/`, `tests/`, `reports/`, `manifests/`.
Final manifest: `manifests/FILE_MANIFEST.txt` (34 files). `SHA256SUMS` (34 files) and `SHA256SUMS_FINAL` (35 files) verified with `sha256sum -c` — all OK.

## J. Unresolved limitations

Medium/Long run-level P95 (10 runs); peak RSS from the 250-run campaign
(unrecoverable after `/tmp` wipe — replaced by a separate 20-run campaign);
signed-zero/FTZ-DAZ; non-AVX2 hardware runtime; no 256-token accuracy;
scheduler tested only on one tensor; one seed; warm cache only.

## K. Final status

`PASS WITH LIMITATIONS` — all three workstreams completed with evidence, but
statistical coverage and some memory/FP edge cases remain limited. No new
default, no production approval, no commit/push.

## L. Recommendation for DART-C23

Extend to 30 runs/prompt for Medium/Long to verify P95; preserve run-level
raw data with corrected peak-RSS parsing; characterize signed-zero/FTZ-DAZ;
do not revive the rejected scheduler or unified kernel without new evidence.
