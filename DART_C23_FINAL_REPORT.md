# DART-C23 — Final Report

- **Date:** 2026-12-02
- **HEAD before/after:** `44dde0eaa737ec1d07c4c00fa26289285b31d2ba`
- **Branch:** `feat/phase1-agent-interface`
- **Git status:** 75 entries, no commit/push/reset/clean; two stashes intact
- **C1–C22:** all modifications and evidence preserved and SHA256-verified

## A. Executive summary

`PASS` — All four C23 workstreams completed. Medium and Long now have 30
independent runs per mode with run-level P95 `VERIFIED`. Memory measurement
is durable (per-run flushed JSONL in permanent evidence). Signed-zero and
FTZ/DAZ are characterized with bit-level evidence. Numerical tolerances
were reviewed without raising thresholds. C21/C22 reproducibility classified
per item. No kernel, dispatcher, cache or default was changed.

## B. Git state

HEAD unchanged; branch unchanged; no commit/push; no destructive operation.
Only test-only FP characterization file and evidence/docs added. BF16 remains
DEFAULT; INT8/AVX2/FMA/Bounded remain EXPERIMENTAL.

## C. Statistical qualification

| Prompt | Runs/mode | Run-level P95 |
|---|---:|---|
| Short | 30 (C22) | `VERIFIED` |
| Medium | 30 (10 C22 + 20 C23) | `VERIFIED` |
| Long | 30 (10 C22 + 20 C23) | `VERIFIED` |

Medium P95 wall: BF16 190.6 s, Legacy 197.3 s, AVX2 163.2 s, FMA 155.0 s,
Bounded 196.4 s. Long P95 wall: BF16 260.8 s, Legacy 257.6 s, AVX2 313.1 s
(slow runs retained), FMA 198.8 s, Bounded 208.0 s. Decode tok/s means:
Medium FMA 0.863 vs BF16 0.580; Long FMA 0.776 vs BF16 0.561. All fused
modes beat BF16 decode on all prompts. 30 samples do not prove high-confidence
tail stability. Full tables: `statistics/DART_C23_STATISTICAL_QUALIFICATION.md`,
`statistics/medium_stats.json`, `statistics/long_stats.json`.

A plan-generation bug produced all 200 first-batch runs as Medium with
duplicate run_ids; raw data preserved, statistics deduplicated by run_id, a
corrected Long plan completed the 100 missing runs. Disclosed in the
statistical report. No run was deleted.

## D. Memory integrity

Durable per-run memory logs (`memory/<run_id>.jsonl`) written and flushed
during execution; 179 logs persisted across interruptions. Source:
`/proc/<pid>/status` VmHWM/VmRSS in kB (KiB) and `/proc/<pid>/smaps_rollup`
PSS, sampled every 50 ms; PSS_max_sampled is distinct from kernel VmHWM.
No missing values in C23 runs. FMA saving: Medium 1,314,017 KiB (1.25 GiB),
Long 1,319,963 KiB (1.26 GiB) vs INT8 legacy in the same campaign — 97.2 %
and 97.7 % of C18's historical saving (90 % target met). Details:
`memory/DART_C23_MEMORY_INTEGRITY_REPORT.md`.

## E. Signed zero

IEEE 754 round-to-nearest cases (+0/−0 multiplication, addition, subtraction
and FMA combinations) verified by bit inspection; all expected signs
matched. Expected signs derived from IEEE rules, not fitted to output.
MXCSR guard restored original state. `signed_zero/DART_C23_SIGNED_ZERO_REPORT.md`.

## F. FTZ / DAZ

Default MXCSR `0x00001f80`: FTZ=false, DAZ=false; subnormals preserved by
scalar and AVX2. FTZ flushes subnormal results to signed zero; DAZ treats
subnormal inputs as zero — both exercised with inline-asm MXCSR changes in a
test-only guard that restores state. FMA+subnormal interaction `NOT VERIFIED`.
`ftz_daz/DART_C23_FTZ_DAZ_REPORT.md`.

## G. Numerical tolerance review

Cosine ≥0.99999 and KL ≤1e-6: `RETAINED — PROPOSED` (derived from the same
population; margins 8.8e-6 and 4.1×). Argmax/Top-5 100 %:
`APPROVED — EXPERIMENTAL` (exact discrete agreement, no tunable margin).
Max abs diagnostic ≤0.05: `RETAINED — PROPOSED`. No threshold raised.
`fp_contract/DART_C23_NUMERICAL_TOLERANCE_REVIEW.md`.

## H. Reproducibility audit

C21/C22 evidence `EVIDENCE VERIFIED` against expected SHA256; forced-step
arithmetic `NUMERICALLY REPRODUCIBLE`; logits metrics recomputed
`NUMERICALLY REPRODUCIBLE`; fused>BF16 ordering `QUALITATIVELY REPRODUCIBLE`;
absolute tok/s across campaigns and C21 campaign peak RSS `NOT REPRODUCED`;
scheduler end-to-end effect `NOT VERIFIABLE` (never integrated by design).
`reproducibility/DART_C23_REPRODUCIBILITY_AUDIT.md`.

## I. Regression tests

Default 1359 passed / 0 failed / 11 ignored; fused features 1374 passed /
0 failed / 17 ignored; FP characterization 2 passed; zero warnings.
C22 baseline 1357/1372; +2 are the new FP tests.
`tests/DART_C23_TEST_REPORT.md`.

## J. Evidence integrity

`$NOVA_EVIDENCE_DIR/C23/` with audit/, statistics/, raw/,
memory/, signed_zero/, ftz_daz/, fp_contract/, reproducibility/, tests/,
reports/, manifests/. Final `SHA256SUMS` and `SHA256SUMS_FINAL` regenerated
and verified (`sha256sum -c`); no historical evidence modified.

## K. Limitations

30 runs are usable but not high-confidence P95; one seed; 4-token
performance generations; warm cache; FMA+subnormals and non-x86 hardware
not verified; no 256-token accuracy; scheduler rejected and not re-opened;
cross-campaign absolute tok/s not numerically reproducible.

## L. Final status

`PASS` with the limitations above. FMA remains `VALIDATED — EXPERIMENTAL`;
no production default change, no commit/push.

## M. Recommendation for DART-C24

Ratify or reject the proposed cosine/KL thresholds using independent
prompts/seeds; characterize FMA with subnormals and non-x86/SIMD-less
paths; increase to ≥100 runs per distribution if high-confidence P95 is
required; do not revive the rejected scheduler or unified kernel.
