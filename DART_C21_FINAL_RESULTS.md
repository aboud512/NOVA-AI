# DART-C21 — Final Results

- **Date:** 2026-11-29
- **HEAD:** `44dde0eaa737ec1d07c4c00fa26289285b31d2ba` — no commit, no push
- **Classification:** **PASS**
- **Confidence:** `VERIFIED` for contract, accuracy, 120-run campaign and
  memory; run-level P95 `NOT VERIFIED`

## 1. Gates

| Gate | Status |
|---|---|
| A — FMA contract / flags | `VERIFIED` — VALIDATED — EXPERIMENTAL; `"0"` bug regression-tested |
| B — Benchmark generalization | `VERIFIED` — 3 prompts, 8 runs/mode (120 total) |
| C — P95 | run-level `NOT VERIFIED` (8 runs); per-token descriptors `REPORTED` |
| D — Long generation | `VERIFIED` — forced 32/64/128 (57/89/153); free EOS documented |
| E — Memory | `VERIFIED` — 1.21–1.27 GiB saved; ≥94 % of C18 figure |
| F — Runtime qualification | `VERIFIED` — AVX2/FMA detection, scalar fallback, no silent fallback |
| G — Evidence | `VERIFIED` — all reports + raw JSON + SHA256 |

## 2. Direct answers

1. Contract formally documented and revalidated? **Yes** — unchanged thresholds.
2. FMA preserves accuracy across tested prompts? **Yes** — 6 comparisons,
   cosine ≥0.99999879, 100 % argmax/Top-5, KL ≤2.45e-7.
3. Teacher-forced within contract through 128 tokens? **Yes** — 153 steps,
   cosine 0.99999963, KL 1.20e-7.
4. Free-running? All texts matched BF16; EOS truncated at 8/57/63 tokens —
   not a 128-token free-running test (documented).
5. C20 results reproducible? **Qualitatively yes** — all fused modes beat
   BF16 on all prompts; absolute tok/s varies with system load.
6. Mean/median/P50/P90/P95? In `STATISTICAL_ANALYSIS.md`; run-level P95
   `NOT VERIFIED` (8 runs), per-token P95 reported as descriptors.
7. P95 population sufficient? **No** — 8 independent runs (<30).
8. 1.26 GiB memory reduction preserved? **Yes** — 1.21–1.27 GiB in C21.
9. Memory stable across repeated inference? Across 8 separate processes per
   mode: yes (tight peaks, no growth); within-process long-run stress not tested.
10. Base GEMV still dominant? **Yes** — 20,321 ms / 38,951 ms GEMM (52 %),
    already AVX2 with scale broadcast.
11. New code justified? **Minimal** — one flag parser + regression test.
    No kernel/cache/dispatcher change.
12. Continue into C22: ratify FMA experimental contract, ≥30 independent
    runs for run-level P95, base/residual co-scheduling only with FP-order
    contract. Abandon unified kernel, batched reordering, prefetch queues.

## 3. Final table (means of 8 runs/mode/prompt)

| Metric | BF16 | INT8 legacy | AVX2 | FMA | Bounded |
|---|---:|---:|---:|---:|---:|
| Decode tok/s (short) | 0.398 | 0.474 | 0.677 | **0.715** | 0.711 |
| Decode tok/s (medium) | 0.415 | 0.450 | 0.626 | 0.635 | **0.636** |
| Decode tok/s (long) | 0.398 | 0.464 | 0.624 | **0.642** | 0.621 |
| TTFT short (s) | 74.5 | 67.3 | 43.6 | **42.0** | 42.3 |
| Peak RSS (KiB, short) | 4,942,138 | 5,068,620 | 3,777,124 | 3,777,095 | 3,777,106 |
| FMA ops | N/A | 0 | 0 | 9.28–17.27 M | 0 |
| Fallback ops | N/A | legacy | 0 | 0 | 0 |
| Numerical error | reference | 9.5e-5 tile | 0 vs scalar | contract PASS | 0 vs scalar |

## 4. Limitations / risks

8 runs/mode (not 10; run-level P95 unverified); one seed; 4-token
performance generations; free-running EOS truncation; warm cache; no
GEMM fusion; one CPU generation; FMA not production-approved.

## 5. Policy / C22

BF16 DEFAULT; INT8, Fused AVX2, FMA and Bounded Residency remain EXPERIMENTAL
(`FMA = VALIDATED — EXPERIMENTAL`). No default change, no commit/push.

## 6. Evidence

`$NOVA_EVIDENCE_DIR/C21/` — 16 required reports, 120-run raw
JSON, re-analysed logits JSON, rebuilt binaries + SHA256, scripts, and
`SHA256SUMS_FINAL`.
