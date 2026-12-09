# NOVA AI — R-2 PERFORMANCE COMPARISON
**Document ID:** NOVA-R2-CMP · **Date:** 2026-11-17 · **Host:** i5-7200U (2C/4T, AVX2/FMA, no AVX-512), 16 GB DDR4, Nobara 44, NVMe. **Single host; nothing published; nothing comparable to another machine.**

## Table 1 — Microbenchmarks (dispatched path, which is AVX2 on this host)

Scalar column = naive triple-loop reference (measured, same host, same data).

| Operation | Scalar | AVX2 | Speedup |
|---|---|---|---|
| Q/K/V/O projection (m=1, 1536×1536) | 11.6 ms · 0.41 GFLOP/s | 1.68 ms · 2.80 GFLOP/s | **6.9×** |
| Q/K/V/O projection (m=4, 1536×1536) | not run (m=4 scalar too slow to loop) | 8.60 ms · 2.19 GFLOP/s | — |
| Gate/Up projection (m=1, 1536×8960) | 30.0 ms · 0.92 GFLOP/s | 8.53 ms · 3.23 GFLOP/s | **3.5×** |
| Down projection (m=1, 8960×1536) | 94.0 ms · 0.29 GFLOP/s | 17.2 ms · 1.60 GFLOP/s | **5.5×** |
| Embed head (m=1, 1536×4096 tile, ×37) | not measured | 8.38 ms · 1.50 GFLOP/s | — |
| Prefill q-proj (m=26, 1536×1536) | not measured (too slow) | 53.2 ms · 2.31 GFLOP/s | — |

## Table 2 — Model benchmarks (this host, repeated runs)

| Model benchmark | Before R-2 (R-1) | After R-2 | Improvement |
|---|---|---|---|
| Weights fingerprint | `0xa1cac064b557c604` | `0xa1cac064b557c604` | unchanged |
| Model load | 36.4–42.7 s | 36.4–42.7 s | unchanged (CRC-dominated; not this unit's target) |
| Forward T=1 (dispatched) | 3.3 / 4.2 / 4.3 s | **1.4 / 1.9 / 1.4 s** | **~2.3×** |
| Forward T=1 (scalar reference) | 7.0–9.2 s | 7.4–8.4 s | unchanged (reference untouched) |
| Forward T=4 | 10.8 / 11.4 / 12.9 s | **7.6 / 8.9 / 10.4 s** | ~1.3× |
| EN end-to-end (chat probe) | 134.0 s · ~0.060 tok/s | **51.9 s · ~0.154 tok/s** | **2.6×** |
| AR end-to-end (chat probe) | 150.7 s · ~0.086 tok/s | **61.1 s · ~0.213 tok/s** | **2.5×** |
| max abs diff (dispatched vs scalar reference, T=1) | 1.33e-3 | **0.000000e0** | dispatcher ≡ reference bitwise |
| EN token ids | `[785, 6722, 315, 9625, 374, 12095, 13, 151645]` | identical | unchanged |
| AR token ids | identical | identical | unchanged |
| Peak RSS after load | 6.68–6.97 GB | 6.77–7.18 GB | ~unchanged |
| Suite | 1017/0 | **1020/0** | +3 R-2 bitwise kernel tests |

## Notes

* The EN/AR `decode` runs use the same engine as the probe — the ids are byte-identical because the arithmetic is.
* Load time is intentionally untouched: it is dominated by the `crc32c` passes (measured ≈ 17 s of ≈ 32–42 s) — a separate, documented policy question (`NOVA_PERFORMANCE_INVESTIGATION.md`), not this unit's scope.
* No claim is made about any other host, any other precision, or any comparison against Ollama/llama.cpp — out of scope for this unit by design.
* All numbers are single-host observations from this machine; variance across runs (±15 %) is visible in the ranges reported; nothing here is a published benchmark.
