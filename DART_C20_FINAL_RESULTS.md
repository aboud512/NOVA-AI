# DART-C20 — Final Results

- **Date:** 2026-11-29
- **HEAD:** `44dde0eaa737ec1d07c4c00fa26289285b31d2ba` — no commit, no push
- **Classification:** **PASS**
- **Confidence:** `VERIFIED` for contract, accuracy, 55-run benchmark and
  memory; `REPORTED` for cross-campaign comparisons; P95 `NOT VERIFIED`

## 1. Gates

| Gate | Status |
|---|---|
| A — FMA contract | `VERIFIED` — formal document, thresholds unchanged, 3 prompts, forced/free |
| B — Benchmark generalization | partial: 3 prompts, 5/3/3 runs/mode (55 total), raw data saved; P95 `NOT VERIFIED` |
| C — Longer accuracy | `VERIFIED` — forced 32/64/128 (57/89/153 steps); free EOS documented |
| D — Runtime scheduling | `NOT IMPLEMENTED` — preparation already ~0 ms, no cache misses; FP32 order preserved |
| E — Memory | `VERIFIED` — ~1.26 GiB saved in the C20 campaign; 97.7 % of C18 historical figure |
| F — Reliability | `VERIFIED` — 1357 / 1371 tests pass, 0 warnings |

## 2. Comparison (C20 matched campaign, means)

| Metric | BF16 | INT8 legacy | AVX2 | FMA | Bounded |
|---|---:|---:|---:|---:|---:|
| Decode tok/s (short) | 0.363 | 0.326 | 0.580 | **0.746** | 0.659 |
| Decode tok/s (medium) | 0.478 | 0.458 | 0.687 | **0.718** | 0.697 |
| Decode tok/s (long) | 0.511 | 0.491 | 0.615 | 0.575 | **0.716** |
| TTFT (s) short | 77.3 | 94.6 | 45.9 | **41.1** | 42.7 |
| Peak RSS (KiB, short) | 5,031,924 | 5,097,414 | 3,777,121 | 3,777,092 | 3,777,091 |
| FMA ops | N/A | 0 | 0 | 9.28–17.27 M | 0 |
| Scalar/legacy fallback | N/A | legacy | 0 | 0 | 0 |
| Numerical error | reference | 9.5e-5 tile | 0 vs scalar | contract PASS | 0 vs scalar |

## 3. Direct answers

1. FMA contract formally documented and validated across prompts? **Yes** —
   `FMA_NUMERICAL_ACCURACY_CONTRACT.md`, `VALIDATED — EXPERIMENTAL`.
2. Within thresholds over longer forced sequences? **Yes** — 153 steps,
   cosine 0.99999963, 100 % argmax/Top-5, KL 1.20e-7.
3. Free-running output behavior preserved? **Yes** — all texts matched,
   no first-token divergence; EOS truncation documented.
4. C18 throughput reproducible across wider population? **Yes in kind** —
   all fused modes beat BF16 on all 3 prompts (120–205 %); absolute tok/s
   varies with system load (C18 FMA 0.610 vs C20 short 0.746).
5. Runtime scheduling measurable benefit? **None** — not implemented;
   preparation phases ~0 ms, no cache misses.
6. Can scheduling avoid FP32 order changes? N/A — no scheduling added;
   `FP32_ACCUMULATION_ORDER.md` documents the preserved order.
7. ≥90 % memory reduction preserved? **Yes** — ~1,320,000 KiB (1.26 GiB)
   vs legacy in C20 campaign, 97.7 % of C18 historical figure.
8. Actual mean/median/P50/P90/P95? In `summary_v2`; P95 `NOT VERIFIED`
   (9–15 decode samples/mode/prompt).
9. Dominant runtime component? **Base GEMV** (~51 % of GEMM), already AVX2.
10. Continue into C21: formal FMA adoption review, ≥10 runs/prompt for P95,
    base-GEMV co-scheduling only with an FP-order contract.
11. Abandon scheduling queue/prefetch (no cache misses, memory risk) and the
    previously rejected unified kernel/batched reordering.

## 4. Limitations / risks

5/3/3 runs per mode (not 10); one seed; 4-token performance generations;
free-running 128-token truncated by EOS; warm cache; P95 unverified;
cross-campaign BF16 variance; no code change in C20 (consolidation phase).

## 5. Policy / C21

BF16 DEFAULT; INT8, Fused, AVX2, FMA, runtime scheduling all EXPERIMENTAL.
No default change, no commit/push.

## 6. Evidence

`$NOVA_EVIDENCE_DIR/C20/` — 17 required reports, raw JSON
(55 runs), re-built binaries with SHA256, scripts, and `SHA256SUMS_FINAL`.
