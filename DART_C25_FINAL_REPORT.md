# DART-C25 — Final Report 

- **Date:** 2026-12-03
- **HEAD before/after:** `44dde0eaa737ec1d07c4c00fa26289285b31d2ba`
- **Branch:** `feat/phase1-agent-interface`
- **Git:** no commit/push/reset/clean; stashes intact; BF16 DEFAULT unchanged

## A. Executive summary

C25 is an extended qualification phase. Audit, tie-aware Top-5, FMA subnormal
matrix, scalar fallback and CPU inventory are complete. A 900-run statistical
extension is running with durable per-run records; it will be reported with
actual counts and may not reach the 100-run-per-combination target.

## B. Git state

HEAD/branch unchanged; no destructive operations; only test-only files,
analysis scripts and evidence added. C21–C24 evidence verified untouched.

## C. Audit / reconciliation

C24 had 600 valid unique runs, 40 per combination; 900 additional runs are
needed for the 100/combination target. Historical duplicates and manifest
hashes verified. `DART_C25_INITIAL_AUDIT.md`.

## D. Tie-aware Top-5

Exact C24 margins: 0.000583648681640625 / 0.0006351470947265625 raw logits.
Frozen metric with τ=0.001 evaluated on 3 new prompts: strict 100 %, tie-aware
100 %, zero boundary swaps encountered. Strict Top-5 remains `REJECTED`;
tie-aware `RETAINED — PROPOSED`. `tie_aware_top5/DART_C25_TIE_AWARE_TOP5_REPORT.md`.

## E. FMA subnormals / CPUs

36 executions (9 bit cases × 4 MXCSR modes) with real FMA counter proof;
default mode preserved signed subnormals; FTZ/DAZ mode-dependent; MXCSR
restored. Only one physical CPU (i5-7200U) available → multi-CPU `NOT VERIFIED`.

## F. Scalar fallback / CPU compatibility

`legacy-mode` build executed the real model with correct output and no
illegal instruction (`BUILD-ONLY VERIFIED`); physical no-AVX2 CPU unavailable
→ `NOT VERIFIED`; non-x86 not tested.

## G. Statistics

675 unique runs, 45 per Prompt/Mode. Short/Medium/Long FMA decode tok/s
0.838 / 0.849 / 0.785 vs BF16 0.581 / 0.564 / 0.563. Empirical P95 from
45 runs with wide rank intervals (e.g. Short FMA [106, 189] s):
`VERIFIED — EMPIRICAL P95, LIMITED TAIL CONFIDENCE`. See
`statistics/DART_C25_EXTENDED_STATISTICAL_REPORT.md` and
`statistics/DART_C25_P95_CONFIDENCE_REPORT.md`.

## H. Memory / regression

75 new runs with 0 missing VmHWM/PSS; FMA saved ~1.26–1.27 GiB vs legacy.
Regression 1362/1377 pass, 0 warnings. See `memory/` and `tests/`.

## I. Final decision

`PASS WITH LIMITATIONS`. Established: evidence integrity, numerical
qualification (strict Top-5 remains REJECTED, tie-aware proposed), FMA
subnormal mode-dependent behavior on one CPU, scalar fallback in build-simulated
runtime, memory savings, and empirical performance advantage across 45
runs/combination. NOT VERIFIED: 100-run target, high-confidence P95,
physical no-AVX2 CPU, multi-CPU hardware, non-x86, 256-token independent
validation. BF16 DEFAULT; all experimental paths unchanged; no production
approval; no commit/push.

## J. Recommendation for DART-C26

Ratify or reject the tie-aware Top-5 proposal with a new near-tie-rich
validation set; obtain ≥100 runs/combination if tail confidence is required;
test FMA subnormals on additional physical CPUs; do not revive the rejected
scheduler or unified kernel.
