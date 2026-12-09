# DART-C17 — Final Results

- **Date:** 2026-11-28
- **HEAD:** `44dde0eaa737ec1d07c4c00fa26289285b31d2ba` — no commit, no push
- **Classification:** **PASS WITH LIMITATIONS**
- **Confidence:** `VERIFIED` for profiling, selector/FMA measurements and memory;
  `REPORTED` for comparisons; `NOT VERIFIED` for 30-sample P95 and cold cache

## 1. Gates

| Gate | Status |
|---|---|
| A — Runtime profiling | `VERIFIED` — base/residual/selector/traversal phases attributed |
| B — Base GEMV | `VERIFIED` analysis; optimisation `NOT IMPLEMENTED` (already AVX2, 22 %) |
| C — Selector/traversal | `VERIFIED` selector fast path; traversal `NOT IMPLEMENTED` (8.5 %, no misses) |
| D — FMA | `VERIFIED` full model + logits; opt-in |
| E — Performance | `VERIFIED` 5 runs/mode; 1 prompt/seed |
| F — Memory | `VERIFIED` 99.2 % of C16 saving retained |
| G — Reliability | `VERIFIED` 1357 / 1371 tests pass, 0 warnings |

## 2. Bottleneck attribution (measured)

| Component | Share of GEMM |
|---|---:|
| Residual fused AVX2 apply | 67.8 % |
| Base GEMV (already AVX2) | 22.3 % |
| Traversal loop overhead | 8.5 % |
| Selector (after fast path) | 0.3 % (was 20–38 s per run) |

## 3. Final comparison (mean of 5 runs)

| Metric | BF16 | INT8 legacy | C16 AVX2 | C17 AVX2 opt | C17 AVX2 bounded | C17 FMA |
|---|---:|---:|---:|---:|---:|---:|
| Decode tok/s | **0.460** | 0.421 | 0.250 | 0.260 | 0.275 | 0.311 |
| TTFT (s) | **61.1** | 70.4 | 106.4 | 107.0 | 101.6 | 90.8 |
| Wall (s) | 135.6 | 158.7 | 193.0 | 202.1 | 192.9 | 176.5 |
| Peak RSS (KiB) | 5,031,360 | 5,087,490 | 3,893,490 | 3,775,952 | 3,777,074 | 3,761,693 |
| PSS | captured per run | captured | captured | captured | captured | captured |
| Base GEMV (ms) | n/a | n/a | n/a | 22,154 (profile) | n/a | n/a |
| Residual GEMV (ms) | n/a | n/a | n/a | 67,333 (profile) | n/a | n/a |
| Selector (ms) | n/a | n/a | ~20,000–38,000 | **291** | 291 | 291 |
| FMA ops | N/A | 0 | 0 | 0 | 0 | 9,276,288 |
| AVX2 ops | N/A | 0 | 9,276,288 | 9,276,288 | 9,276,288 | 0 |
| Fallback ops | N/A | legacy | 0 | 0 | 0 | 0 |
| Numerical error | reference | 9.5e-5 tile | 0 vs scalar | 0 vs scalar | 0 vs scalar | ~1e-5 logits vs AVX2 |

## 4. Direct answers

1. **Base GEMV optimisation benefit?** None — not implemented; already AVX2 and only 22 %.
2. **Selector optimisation?** Yes — phase time 20–38 s → 0.29 s; no selection change.
3. **Traversal optimisation?** None — not implemented; 8.5 % share, no cache misses.
4. **FMA full-model benefit?** Yes — 0.311 vs 0.260 tok/s (+19.8 %), TTFT −15 %, accuracy unchanged in tested workload.
5. **90 % memory retention?** Yes — 1,310,416 KiB saved vs INT8 legacy (99.2 % of C16).
6. **90 % BF16 decode (0.414)?** No — best 0.311 (67.7 %). Gap remains.
7. **Dominant remaining bottleneck?** The fused residual apply (68 %), with base GEMV second.

## 5. Harness/disclosure

First 25-run batch accidentally enabled FMA in all fused modes (`"0"` checked by
presence); fixed to `"1"`, AVX2-only modes re-run with 5 valid runs. Both raw
files retained. No overlapping benchmarks during the corrected runs.

## 6. Limitations / risks

One prompt/seed; P95 from ~15 decode samples (`NOT VERIFIED`); no 128-token
test; FMA changes FP rounding; system-state variance across batches (~0.29–0.46
BF16 tok/s) means cross-batch comparisons are `REPORTED`. GEMM fusion still
unsupported.

## 7. Policy / C18 recommendation

BF16 DEFAULT; INT8/Fused/AVX2/FMA/optimizations remain EXPERIMENTAL. Next:
(1) fuse the base GEMV with residual application in a single AVX2 pass;
(2) reduce 9.28 M per-tile dispatches (blocked traversal with fixed accumulation
order); (3) ≥10 runs across ≥3 prompts; (4) FMA logits with official bounds.
No default changes.

## 8. Evidence

`$NOVA_EVIDENCE_DIR/C17/` — 18 required reports, raw JSON/log
files and scripts; `SHA256SUMS_FINAL` verified with `sha256sum -c`.
