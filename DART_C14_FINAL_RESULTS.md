# DART-C14 — Final Results

- **Date:** 2026-11-28
- **HEAD:** `44dde0eaa737ec1d07c4c00fa26289285b31d2ba` — no commit, no push
- **Classification:** **PASS WITH LIMITATIONS**
- **Confidence:** `VERIFIED` for forensics, cache behaviour and the isolated
  prototype; `INFERRED`/`ESTIMATED` for production-level projections;
  `NOT VERIFIED` for engine-level RAM/throughput gains

## 1. Gates

| Gate | Status | Evidence |
|---|---|---|
| A — Memory forensics | `VERIFIED` | lifecycle map, RSS decomposition, controllable portion identified |
| B — Bounded residency | `VERIFIED` (existing cache) | byte ceiling, LRU, pins, `c13_cache_bounded` pass; no second cache added |
| C — Native INT8 feasibility | `VERIFIED` (prototype) | equation documented, 0-byte-allocation fused kernel, 31 real tiles |
| D — Combined runtime | `PARTIALLY VERIFIED` | prototype isolated; production integration not attempted |
| E — Reliability | `VERIFIED` | 1355 / 1366 tests pass, 0 warnings, prior evidence intact |

## 2. Memory forensics

- Peak RSS: BF16 5.07–5.13 GB, INT8 5.17–5.21 GB (measured, `VERIFIED`).
- Dominant controllable-free cost: INT8 base **1,546,212,864 B** resident in
  both paths; cannot be removed by residual work.
- Residual temporaries measured at ~24.7 KB/tile with the counting allocator;
  the fused prototype reduces this to **0 B**.
- No memory budget target was invented; baseline and controllable portion are
  documented in `MEMORY_FORENSICS.md`.

## 3. Bounded residency

Existing `WeightTileCache` + `ResidualCacheAdapter` already implement byte
ceilings, LRU, pinning, hit/miss counters and safe eviction. A second cache or
a shared global counter was **rejected** (see `BOUNDED_RESIDENCY_DESIGN.md`)
to avoid duplicate mechanisms and silent budget overruns. Real counters:
8 MiB ceiling → 319,872 misses / ~8.1M evictions; 64 MiB → 636 misses / 0
evictions with 4 MiB readahead. **Cache reduction did not lower Peak RSS** in
C13 (measured negative result).

## 4. Native INT8

Equation preserved: `y[c] += x[r]·(i8(code)·scale)`, FP32 accumulation, base
contribution untouched. `read_tile_raw()` verifies CRC before exposing
codes/scales. Fused kernel allocates nothing and does not create a BF16
reconstruction buffer.

| Path | Time (620 tile applications) | Peak temp alloc | Max error vs BF16 |
|---|---:|---:|---:|
| BF16 kernel | 625.16 ms | 0 | reference |
| INT8 decode → BF16 → kernel | 1,035.04 ms | 765,824 B | 6.173e-7 |
| **Fused INT8** | **605.27 ms** | **0 B** | 5.970e-7 |

Fused is 41.5 % faster than the current INT8 path and allocation-free in the
microbenchmark. This is **microkernel-only** — not tokens/s.

## 5. Storage re-audit

With `.nvm` on both sides: BF16 = 7,746,852,360 B; C12 INT8 = 9,338,658,376 B
(+20.6 %); combined container design ≈6,225,517,056 B. The earlier "33 %"
saving is **vs C12's two-file layout** (33.3 %); vs BF16 it is 19.6 %. Both
scopes are now explicit. No migration performed.

## 6. Direct answer (task §20)

**Partially — proven in prototype only.** The engine can be driven, in an
isolated prototype, with `INT8 codes+scales → fused compute` and zero BF16
reconstruction allocation. Bounded residency already exists and is correct.
However the **running engine still performs**
`INT8 storage → decode → BF16 reconstruction → existing kernel`, and no
production RAM saving was measured. Memory actually saved by the prototype:
**765,824 B peak temporary allocation per 31-tile batch (≈24.7 KB/tile) → 0 B**,
about 0.00075 GB per batch — not a model-level RAM reduction. Expected
full-model Peak RSS effect is <2 % (`ESTIMATED`), because the 1.55 GB base
dominates.

## 7. Policy

BF16 remains default; INT8 experimental; fused kernel has **no production
caller** and no new default. No commit/push; C1–C13 work and stashes intact.

## 8. Limitations and risks

- 31/376,848 tiles sampled for fused accuracy; one activation vector.
- No SIMD/parallel fused implementation; scalar FP32 only.
- No end-to-end inference or logits comparison for the fused path.
- Cache payload format remains bf16 bytes; changing it is the prerequisite
  for production fusion and carries regression risk.
- Base residency is unchanged; model-size > RAM goal not achieved.

## 9. Recommendation

Next phase: (1) introduce a feature-gated dual cache payload variant storing
INT8 codes+scales with a fused residual-apply arm in `file_backed_gemv/gemm`;
(2) run full 376,848-tile fused accuracy and logits comparison; (3) measure
Peak RSS and tokens/s over ≥5 runs; (4) only then consider a combined storage
container migration. Do not make any new path default without that evidence.

## 10. Evidence index

`BASELINE.md`, `MEMORY_FORENSICS.md`, `MEMORY_LIFECYCLE.md`,
`BOUNDED_RESIDENCY_DESIGN.md`, `BOUNDED_RESIDENCY_REPORT.md`,
`CACHE_POLICY_ANALYSIS.md`, `NATIVE_INT8_MATH.md`,
`NATIVE_INT8_FEASIBILITY.md`, `NATIVE_INT8_ACCURACY.md`,
`NATIVE_INT8_BENCHMARK.md`, `RUNTIME_COMBINED_RESULTS.md`,
`STORAGE_ACCOUNTING.md`, `REGRESSION_TESTS.md`, `SHA256SUMS_FINAL`,
plus `native_int8_prototype.log` and `git_status_before.txt`.
