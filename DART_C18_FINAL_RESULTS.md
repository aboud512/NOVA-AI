# DART-C18 — Final Results

- **Date:** 2026-11-28
- **HEAD:** `44dde0eaa737ec1d07c4c00fa26289285b31d2ba` — no commit, no push
- **Classification:** **PASS**
- **Confidence:** `VERIFIED` for kernel, full-tile, multi-prompt accuracy,
  performance and memory; `REPORTED` for comparisons; P95 `NOT VERIFIED`

## 1. Gates

| Gate | Status | Evidence |
|---|---|---|
| A — Residual kernel | `VERIFIED` | 80 % residual reduction, bit-identical on 376,848 tiles |
| B — Unified Base+Residual | `NOT IMPLEMENTED` — evidence-based | post-fix bottleneck no longer justifies complexity |
| C — Batched traversal | `NOT IMPLEMENTED` — evidence-based | no cache misses; reordering would change FP order |
| D — FMA | `VERIFIED` | multi-prompt accuracy contract, 100 % argmax/Top-5 |
| E — Full runtime | `VERIFIED` | 5 runs/mode, 2 prompts, TTFT/decode separated |
| F — Memory | `VERIFIED` | 1.28 GiB saved; 102 % of C17 retention |
| G — Reliability | `VERIFIED` | 1357 / 1371 tests pass, 0 warnings |

## 2. Final comparison (mean of 5 runs, same campaign)

| Metric | BF16 | INT8 legacy | C16/C17 Fused | C18 AVX2 | C18 FMA | C18 bounded |
|---|---:|---:|---:|---:|---:|---:|
| Decode tok/s | 0.450 | 0.414 | 0.260 / 0.311 | **0.594** | **0.610** | 0.563 |
| % of BF16 | 100 % | 92 % | 58 % / 69 % | **132 %** | **136 %** | 125 % |
| TTFT (s) | 66.0 | 69.3 | 107 / 90.8 | **49.5** | **48.5** | 52.1 |
| Wall (s) | 147.0 | 154.2 | 202 / 176 | **132.2** | **129.4** | 136.6 |
| Peak RSS (KiB) | 5,014,454 | 5,096,778 | 3,775,952 | 3,758,801 | **3,745,310** | 3,767,578 |
| PSS | captured | captured | captured | captured | captured | captured |
| Temporary bytes | — | 765,824 B (C14) | 0 | 0 | 0 | 0 |
| Residual GEMV (ms) | n/a | n/a | 67,333 | **13,378** | n/a | n/a |
| Base GEMV (ms) | n/a | n/a | 22,154 | 23,056 | n/a | n/a |
| Selector (ms) | n/a | n/a | 291 | 302 | n/a | n/a |
| Numerical error | reference | 9.5e-5 tile | 0 vs scalar | 0 vs scalar | 0 vs scalar | 0 vs scalar |
| Fused / AVX2 / FMA ops | N/A | 0 | 9.28M AVX2 | 9.28M AVX2 | 9.28M FMA | 9.28M AVX2 |
| Fallback ops | N/A | legacy | 0 | 0 | 0 | 0 |

## 3. Main result

The dominant 67.8 % residual cost was cut by **80 %** (67.3 s → 13.4 s) by
broadcasting one scale per row when the tile layout is block-aligned
(64-wide tiles, block 256), replacing 8 scale gathers and a f32-emulated
integer divide per vector. Output stayed **bit-identical** on all 376,848
tiles. No new buffers; no memory regression.

Consequently fused execution now exceeds BF16 throughput (132 % AVX2,
136 % FMA) while retaining a **1,337,977 KiB ≈ 1.28 GiB** Peak RSS reduction
versus INT8 legacy (102 % of C17's saving). Memory target met.

## 4. Direct answers

1. Residual optimisation cut the dominant cost: **yes, −80 %**.
2. Unified Base+Residual benefit: **not implemented** — profiling after the
   residual fix removed its justification; documented, not claimed.
3. Batched traversal: **not implemented** — zero cache misses, FP ordering risk.
4. FMA within contract: **yes** — cosine ≥0.9999987, 100 % argmax/Top-5, KL <2.5e-7.
5. Final decode relative to BF16: **132 % AVX2 / 136 % FMA**.
6. Actual Peak RSS saved: **1.28 GiB** vs INT8 legacy in the same campaign.
7. ≥90 % C17 memory retention: **yes, 102 %**.
8. Remaining dominant component: **Base GEMV** (~51 % of GEMM, already AVX2),
   then traversal bookkeeping (~16 %).
9. Continue into C19: base-GEMV/residual co-scheduling with a numerical
   contract; more prompts and ≥10 runs for P95.
10. Abandon: unified single-kernel fusion and batched reordering (no measured
    benefit after the scale fix).

## 5. Limitations / risks

One seed; two prompts; 32/57/58-step comparisons (no 64/128-token test);
P95 from ~15 decode samples (`NOT VERIFIED`); warm cache only; FMA accuracy
thresholds are PROPOSED, not ratified; cross-campaign BF16 baselines differ
(0.29–0.46 tok/s), so comparisons use the C18 campaign only.

## 6. Policy / C19 recommendation

BF16 DEFAULT; INT8/Fused/AVX2/FMA/Unified/Batched all EXPERIMENTAL. Next:
(1) apply the same scale-hoisting insight to other quantized paths;
(2) investigate base+residual co-scheduling only with a written FP-order
contract; (3) ≥10 runs × ≥3 prompts; (4) ratify the FMA accuracy contract.
No default changes.

## 7. Evidence

`$NOVA_EVIDENCE_DIR/C18/` — 17 required reports plus raw
JSON/log files, benchmark scripts and `SHA256SUMS_FINAL` (verified).
