# DART-C16 — Final Results

- **Date:** 2026-11-28
- **HEAD:** `44dde0eaa737ec1d07c4c00fa26289285b31d2ba` — no commit, no push
- **Classification:** **PASS WITH LIMITATIONS**
- **Confidence:** `VERIFIED` for kernel, full-tile, model-level and measured
  performance/memory; `REPORTED` for comparisons (2 runs/mode)

## 1. Gates

| Gate | Status | Evidence |
|---|---|---|
| A — SIMD correctness | `VERIFIED` | scalar preserved; 376,848 tiles bit-identical; boundary tests pass |
| B — Runtime dispatch | `VERIFIED` | avx2=9,276,288, scalar=0, fma=0; scalar fallback path tested |
| C — Performance | `VERIFIED` measured, target partly met | 3.15× kernel, 2.27× model vs scalar; 85.5 % of BF16 (<90 % goal) |
| D — Memory | `VERIFIED` | 1.26 GiB saved vs INT8 legacy (110 % of C15 retention) |
| E — Accuracy | `VERIFIED` | logits identical to C15; 100 % argmax/Top-5 |
| F — Reliability | `VERIFIED` | 1357 / 1371 tests pass, 0 warnings, prior evidence intact |

## 2. Direct answer to the fundamental question

**Partly — AVX2 made Fused INT8 substantially faster (~2.27× model-level)
and fully preserved the ~1.14 GiB memory reduction, but did not reach full
BF16 parity (85.5 % of BF16 decode throughput).**

| Quantity | Measured |
|---|---|
| Decode tok/s | Fused AVX2 **0.250** vs scalar 0.110, BF16 0.292, INT8 legacy 0.357 |
| Kernel latency (64×64) | scalar 11.36 ms / AVX2 3.61 ms / FMA 3.21 ms (500 reps) — 3.15× |
| Peak RSS | AVX2 **3,893,490 KiB** vs INT8 legacy 5,213,928 KiB = **−1,320,438 KiB ≈ −1.26 GiB (−25.3 %)** |
| PSS | captured per run in raw JSON |
| Numerical error | AVX2 vs scalar **0** (all 376,848 tiles); logits cosine 0.99999925 / 0.99999879 |
| Fused operations | 9,276,288 AVX2, 0 scalar fallback, 0 legacy fallback, 0 FMA |
| Fallback operations | 0 |

Remaining bottleneck: the DART base GEMV, tile selection and full-residual
traversal are shared by every mode and dominate TTFT; INT8 legacy is faster
because it avoids the fused path entirely while still reading fewer bytes.
No memory benefit was traded away for speed.

## 3. Comparison table (2 runs/mode)

| Metric | BF16 | INT8 Legacy | Fused Scalar (C15) | Fused AVX2 (C16) | AVX2 + bounded |
|---|---:|---:|---:|---:|---:|
| Kernel time (64×64, 500 reps) | n/a | n/a | 11.36 ms | **3.61 ms** | n/a |
| Decode tok/s | 0.292 | **0.357** | 0.110 | 0.250 | 0.262 |
| TTFT (s) | 94.7 | **77.4** | 251.8 | 106.4 | 112.0 |
| Wall (s) | 178.6 | **162.0** | 355.9 | 193.0 | 197.2 |
| Peak RSS (KiB) | 5,147,520 | 5,213,928 | 3,890,880 | **3,893,490** | 3,893,426 |
| PSS | captured | captured | captured | captured | captured |
| Temporary bytes | — | 765,824 B (C14) | 0 | **0** | 0 |
| Numerical error | reference | 9.51e-5 tile | 2.25e-6 GEMV | **0 vs scalar** | 0 vs scalar |
| Fused ops | N/A | 0 | 9,276,288 | 9,276,288 | 9,276,288 |
| Scalar fallback | N/A | legacy | 0 | **0** | 0 |

## 4. Key implementation facts

- New `nova-tensor/src/int8_fused_avx2.rs`; scalar reference untouched.
- Runtime detection for AVX2 and FMA; FMA measured but not enabled in engine.
- One out-of-bounds bug found and fixed during validation (32-byte load → 8-byte).
- Unsafe allowlist extended from 4 to 5 kernel modules; conformance passes.

## 5. Limitations

2 runs/mode; 30-sample P95 not established; one prompt/seed; no 128-token
test; GEMM not fused; FMA not validated at model level; 90 % parity target
missed by 4.5 points; legacy-mode portability tested by build guard, not on
non-AVX2 hardware.

## 6. Policy / recommendation

BF16 DEFAULT; INT8, Fused and AVX2 remain EXPERIMENTAL. For C17: enable an
AVX2 fused path for the base GEMV as well, investigate the selector/full-tile
traversal cost (dominant shared overhead), run ≥5 repetitions per mode, and
evaluate FMA at model level with its own accuracy bound. No default change.

## 7. Evidence

`$NOVA_EVIDENCE_DIR/C16/` — all 17 required reports plus
raw JSON/log files; `SHA256SUMS_FINAL` verified with `sha256sum -c`.
