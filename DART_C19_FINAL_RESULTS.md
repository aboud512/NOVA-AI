# DART-C19 — Final Results

- **Date:** 2026-11-29
- **HEAD:** `44dde0eaa737ec1d07c4c00fa26289285b31d2ba` — no commit, no push
- **Classification:** **PASS WITH LIMITATIONS**
- **Confidence:** `VERIFIED` for audits, FMA contract, accuracy and memory;
  `REPORTED` for comparisons; P95 `NOT VERIFIED`

## 1. Gates

| Gate | Status |
|---|---|
| A — Base GEMV | `VERIFIED` analysis, no modification (scale already broadcast) |
| B — Generalized scale broadcast | `VERIFIED` audit; only residual path qualifies; already done in C18 |
| C — FMA numerical contract | `VERIFIED — EXPERIMENTAL` (3 prompts, up to 153 steps) |
| D — Memory | `VERIFIED` 100 % retention of C18 saving |
| E — Benchmark reliability | partial: C18 5 runs/mode; C19 1 run/prompt × 3 prompts |
| F — Reliability | `VERIFIED` 1357 / 1371 tests pass, 0 warnings |

## 2. Decisions

1. **Base GEMV not modified** — it already broadcasts its per-row scale with
   `_mm256_set1_ps`; remaining gains require changing FP order or fusing with
   residual (abandoned in C18). `NOT MODIFIED` with evidence.
2. **No new scale-broadcast code** — audit found no further qualifying path;
   generic gather fallback preserved and tested.
3. **FMA contract formalised** as `VALIDATED — EXPERIMENTAL` with unchanged
   C18 thresholds: cosine ≥0.99999, argmax/Top-5 100 %, KL ≤1e-6.
4. **C18 performance preserved**, not exceeded: 0.610 tok/s FMA, 0.594 AVX2,
   132–136 % of BF16; no new kernel introduced.

## 3. FMA contract results (all pass)

Three prompts, six comparisons, 454 compared logits steps (longest 153),
worst cosine 0.99999879, worst max abs 0.02119, worst KL 2.45e-7, zero
argmax mismatches, zero NaN/Inf. See `FMA_NUMERICAL_ACCURACY_CONTRACT.md`.

## 4. Memory

C18 campaign (unchanged code): INT8 legacy 5,096,778 KiB; FMA 3,745,310 KiB;
saving **1,351,468 KiB (1.29 GiB)** = 100 % of C18 baseline. No new
allocation; no BF16 reconstruction buffer.

## 5. Direct answers

1. Base GEMV measurable benefit? **No change** — already AVX2 with broadcast scale.
2. Existing Base implementation efficient? **Yes**, no safe bit-identical gain found.
3. Additional paths supporting broadcast? **None**; residual only (C18 already done).
4. Time saved by broadcast? C18: aligned 1.065 vs gather 3.900 ms (~3.7×) on 64×64.
5. Generic gather still correct? **Yes** (non-aligned tests + C16 boundary tests).
6. FMA contract validated across prompts/longer generation? **Yes** — 3 prompts, 153 steps.
7. Throughput beyond C18? **No new gain**; C18 value maintained (0.610 FMA).
8. Runtime memory saved? **1.29 GiB** vs INT8 legacy.
9. ≥90 % of C18 advantage preserved? **Yes, 100 %**.
10. Dominant remaining bottleneck? **Base GEMV** (~51 % of GEMM after C18), already AVX2.
11. Continue into C20: formal ratification of FMA contract; ≥10 runs × 3 prompts for P95;
    investigate base-GEMV co-scheduling only with an FP-order contract.
12. Abandon: unified kernel/batched reordering (C18), further scale broadcast in Base
    (not applicable), Base rewrite without a bit-identical improvement.

## 6. Limitations / risks

One seed; C19 single runs per prompt; no 10-run × 3-prompt campaign; free-running
128-token tests truncated by EOS (forced 153 steps used instead); warm cache only;
FMA contract marked experimental, not production-approved; cross-campaign BF16
variance (0.29–0.46 tok/s) — comparisons use matched campaigns only.

## 7. Policy / C20

BF16 DEFAULT; INT8, Fused, AVX2, FMA, scale broadcast and all base optimisations
remain EXPERIMENTAL. No default change. No commit/push.

## 8. Evidence

`$NOVA_EVIDENCE_DIR/C19/` — 16 required reports plus raw JSON/log
dumps, scripts and `SHA256SUMS_FINAL` (verified with `sha256sum -c`).
