# DART-C13 — Final Results

- **Date:** 2026-11-28
- **HEAD:** `44dde0eaa737ec1d07c4c00fa26289285b31d2ba` — no commit, no push
- **Classification:** **PASS WITH LIMITATIONS**
- **Confidence:** `VERIFIED` for integration, tile accuracy, logits accuracy,
  tile-access explanation and all raw measurements; `REPORTED` for comparative
  performance (few runs, warm cache, high variance); `NOT VERIFIED` for cold
  cache, 128/256-token drift, parallel-load stress and full-size migration.

## 1. Gate status

| Gate | Status | Basis |
|---|---|---|
| A — Benchmark integrity | `VERIFIED` definitions + `REPORTED` statistics | contradiction resolved, pooled percentiles, raw JSON; only 2 runs/case in sweep |
| B — Numerical accuracy | `VERIFIED` | logits dump, teacher-forced, free-running, cumulative up to 64 tokens |
| C — Runtime memory | `VERIFIED` findings, no improvement | tile difference explained; readahead tested; RSS not reduced |
| D — Storage architecture | `VERIFIED` analysis, `INFERRED` migration | real section sizes, safe synthetic prototype |
| E — Reliability | `VERIFIED` | 1355 + 1366 tests pass, 0 warnings, stashes/evidence intact |

## 2. Benchmark integrity — C12 contradiction resolved

`4 tokens / 115 s = 0.04 tok/s` (end-to-end, prefill included) and
`3 tokens / 13 s = 0.23 tok/s` (decode-only) were both correct; prefill
consumes ~88 % of generation time. No arithmetic error. C13 measures TTFT as
cumulative prefill and pools raw per-token samples for P50/P90/P95.

## 3. BF16 vs INT8 (medium prompt, 2 runs each)

| Metric | BF16 | INT8 (default RA=0) | Δ |
|---|---:|---:|---:|
| Wall (s) | 205.1 | 181.1 | −11.7 % |
| Load (s) | 86.7 | 85.0 | −2.0 % |
| CLI generation (s) | 117.8 | 95.5 | −18.9 % |
| Decode P50 (8 pooled samples) | 3,666 ms | 2,975 ms | −18.8 % |
| Decode tok/s | 0.248 | 0.357 | +44 % |
| Peak VmHWM (KiB) | 5,066,762 | 5,213,934 | **+2.9 % worse** |
| rchar | 10.93 GB | 9.35 GB | −14.5 % |
| read_bytes (warm) | 7.58 GB | 6.54 GB | −13.7 % |
| minor faults | 12.24 M | 1.19 M | −90 % |
| major faults | 35,746 | 50 | — |
| output | identical | identical | 100 % token agreement |

## 4. Logits / cumulative accuracy — `VERIFIED`

| Test | Steps | Max abs | MAE | Cosine | Argmax | Top-5 | KL | Growth ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Forced 32 | 57 | 0.01336 | 0.00187 | 0.99999948 | 100 % | 100 % | 2.59e-7 | 0.158 |
| Free 32 | 33 | 0.01745 | 0.00251 | 0.99999915 | 100 % | 100 % | 1.99e-7 | 0.400 |
| Forced 64 | 89 | 0.01147 | 0.00155 | 0.99999964 | 100 % | 100 % | 1.98e-7 | 0.153 |

No argmax mismatch at any step; no error growth through 64 tokens. C12's
`NOT VERIFIED` logits gap is closed.

## 5. Tile access — `VERIFIED`

56,976 = tile count of tensor 0 (embedding, 151936×1536), indexed but excluded
by `is_dart_matrix`; 319,872 requested = decoded = cached; 0 failures. Expected
lazy loading, not a bug.

## 6. Readahead — `VERIFIED` mechanism, `REPORTED` performance

Hit rate 93.3 % → 99.9 % as window grows 64 KiB → 4 MiB; full 376,848-tile
accuracy unchanged at 256 KiB. No reliable wall/RSS improvement; keep default 0.

## 7. Storage architecture

Measured: base 1,546,212,864 B; BF16 residual 3,087,138,816 B; INT8 residual
1,567,687,680 B + 24,118,272 B index. Combined container ≈ 3.14 GB vs 6.25 GB
for today's two files (−33 % total with `.nvm`). Synthetic prototype test
passes; full 3.1 GB migration not performed (`INFERRED`).

## 8. Direct answer to the core question

**NOVA-AI still reconstructs BF16 in memory.** INT8 reduces bytes read, cache
traffic and minor faults, but does not reduce resident memory: peak RSS was
*higher* in every C12/C13 comparison. No runtime architecture in C13 changed
that: decoder still emits bf16-style values into the same bounded cache and
the existing kernel. A combined storage container can reduce *disk* footprint,
not RAM. Making model size independent of RAM requires a kernel that consumes
INT8 codes directly or a streaming residual path that never materialises the
full tensor — neither was implemented in C13.

## 9. Policy

BF16 stays default; INT8 stays experimental. No commit/push; all C1–C12
changes and both stashes intact.

## 10. Limitations

2 runs/case (not ≥5); P95 from ≤8 pooled decode samples; warm cache only;
one prompt set for logits; no 128/256-token test; no full-size storage
prototype; no parallel-load stress; no new kernel optimisation.

## 11. Evidence index

`BASELINE.md`, `BENCHMARK_METHODOLOGY.md`, `BENCHMARK_RESULTS.md`,
`LOGITS_ACCURACY_REPORT.md`, `CUMULATIVE_ERROR_REPORT.md`,
`MEMORY_FORENSICS.md`, `READAHEAD_EXPERIMENTS.md`, `TILE_ACCESS_ANALYSIS.md`,
`STORAGE_ARCHITECTURE.md`, `STORAGE_ACCOUNTING.md`, `INT8_DECODE_ANALYSIS.md`,
`REGRESSION_TESTS.md`, raw JSON/CSV/bin dumps, scripts, `SHA256SUMS_FINAL`.
