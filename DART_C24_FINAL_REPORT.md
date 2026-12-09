# DART-C24 — Final Report 

- **Date:** 2026-12-02
- **HEAD before/after:** `44dde0eaa737ec1d07c4c00fa26289285b31d2ba`
- **Branch:** `feat/phase1-agent-interface`
- **Git status:** 76 → 78 entries; no commit/push/reset/clean; two stashes intact
- **C1–C23:** all changes and evidence preserved and SHA256-verified

## A. Executive summary

C24 is an independent qualification phase. Completed so far: run-count
forensics (450 valid unique runs; 290 is an arithmetic error), independent
numerical validation on 3 NEW prompts (18 runs), FMA+subnormal qualification
(4 MXCSR modes with bit-level evidence), scalar-fallback and CPU-compatibility
qualification (AVX2 host + `legacy-mode` simulation), and regression suites.
An extended 150-run statistical campaign completed with durable per-run
memory logs; the 1,050-run full target was NOT met (40 runs/combination). No kernel/dispatcher/cache/default was changed.

## B. Git state

HEAD unchanged; no commit/push/destructive operations; two stashes intact.
Only test-only files (`c24_fma_subnormal.rs`, `c24_scalar_fallback.rs`),
analysis scripts and evidence were added. BF16 DEFAULT; all experimental
paths unchanged.

## C. Run-count forensics

Claim `3×5×30=290` corrected to **450**: C22 250 + C23 200 unique new runs.
92 duplicate C23-medium records preserved but excluded from statistics;
0 failed/incomplete/config-mismatch; all 15 combinations have 30 valid runs.
See `run_forensics/C24_RUN_COUNT_FORENSICS.md`.

## D. Independent numerical validation

New prompts, new run IDs, thresholds fixed before testing. Cosine worst
0.999998486, KL worst 3.07e-7, argmax 100 % on 648 steps. Top-5 strict 100 %
FAILED at one near-tie (rank-5 gap ~0.000584) in two forced tests (0.8 overlap
at step 63). Full table in `numerical_validation/DART_C24_INDEPENDENT_NUMERICAL_VALIDATION.md`.

## E. Threshold decisions

Cosine / KL / Argmax: `APPROVED — EXPERIMENTAL`. Strict Top-5 100 %:
`REJECTED` (near-tie failure; no threshold raised to force a pass). See
`numerical_validation/DART_C24_THRESHOLD_DECISION_REPORT.md`.

## F. FMA + subnormals

Real FMA kernel verified by counter (1 FMA op per case). Default MXCSR
`0x1f80` preserves signed subnormals (`0x00000001` / `0x80000001`); FTZ and/or
DAZ flush to +0 in all tested combinations; MXCSR restored via guard.
`VERIFIED — MODE-DEPENDENT BEHAVIOR`. `fma_subnormal/DART_C24_FMA_SUBNORMAL_REPORT.md`.

## G. Scalar fallback / CPU compatibility

Default host AVX2+FMA → AVX2 path; `legacy-mode` build forces both false and
scalar fallback executed with bit-identical output; explicit FMA refuses when
FMA absent. Physical non-AVX2 CPU not available → `NOT VERIFIED` for real
no-AVX2 hardware; static disassembly contains VEX kernels but runtime gates
prevent execution. `scalar_fallback/` and `cpu_compatibility/` reports.

## H. Extended statistics

600 unique runs total (40 per Prompt/Mode). Short/Middle/Long FMA decode
tok/s 0.841 / 0.846 / 0.787 vs BF16 0.579 / 0.559 / 0.563. Empirical P95
 VERIFIED from 40 runs, but rank intervals are wide (e.g. Short FMA
[106.3, 156.4] s). 100-run target NOT met. Details:
`statistics/DART_C24_EXTENDED_STATISTICAL_REPORT.md`.

## I. Memory

150 new runs with 0 missing VmHWM/PSS; FMA saved 1.26 GiB vs INT8 legacy
in every prompt (≥90 % of C18). `memory/DART_C24_MEMORY_INTEGRITY_REPORT.md`.

## J. Regression

1361 (default) / 1376 (features) pass, 0 warnings; see `REGRESSION_REPORT.md`.

## K. Limitations

Full 1,500-run target likely not reached; one CPU generation; near-tie Top-5
failure; no physical no-AVX2 hardware; no non-x86; no 256-token independent
validation; warm cache only.

## L. Final decision

`PASS WITH LIMITATIONS`. Independent numerical validation approved cosine,
KL and argmax experimentally but REJECTED strict Top-5 (near-tie). FMA
subnormals and scalar fallback qualified within tested scope. Statistics
reached 40 runs/combination, not the 100 target; P95 intervals are wide.
No physical no-AVX2 CPU test. BF16 remains DEFAULT; FMA remains
`VALIDATED — EXPERIMENTAL`; no production approval, no commit/push.
