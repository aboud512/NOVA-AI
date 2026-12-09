# DART-C15 — Final Results

- **Date:** 2026-11-28
- **HEAD:** `44dde0eaa737ec1d07c4c00fa26289285b31d2ba` — no commit, no push
- **Classification:** **PASS WITH LIMITATIONS**
- **Confidence:** `VERIFIED` for integration, full-tile and logits accuracy,
  and all raw measurements; `REPORTED` for comparative performance (2 runs/mode)

## 1. Gates

| Gate | Status | Evidence |
|---|---|---|
| A — Cache payload | `VERIFIED` | BF16 contract unchanged; typed INT8 payload 4,160 B; 3 tests pass |
| B — Fused integration | `VERIFIED` | 9,276,288 fused ops, 0 fallback in mode C; feature flag + CLI proof |
| C — Numerical accuracy | `VERIFIED` | 376,848/376,848 tiles; logits cosine >0.9999987 |
| D — Runtime memory | `VERIFIED` | peak RSS −1.14 GiB vs INT8 legacy in fused mode |
| E — Performance | `VERIFIED` measurement, negative result | fused is ~2× slower (scalar kernel) |
| F — Reliability | `VERIFIED` | full suites pass, CRC/corruption tests inherited |

## 2. What was integrated

- `Int8TilePayload` typed cache (separate from BF16), code+scales+block,
  byte ceiling, LRU, pinning, counters — feature `dart-int8-fused-experimental`,
  default OFF, runtime switch `--dart-int8-fused`.
- `read_tile_raw()` stages CRC-verified codes/scales into the typed cache once
  per tile (`has_int8` guard).
- `file_backed_gemv.rs` invokes `apply_int8_residual_gemv_f32` for every
  selected GEMV tile with a typed payload; documented, counted fallback
  otherwise. GEMM untouched.
- BF16 default, legacy INT8 path, dispatcher, SIMD kernels and C12/C13/C14
  baselines unchanged.

## 3. Direct answers

**Q1 — Can the engine execute INT8 contributions directly without BF16
reconstruction?** **Yes, for GEMV — `VERIFIED` at kernel, tile, tensor and
model level.** Mode C: 9,276,288 fused operations, 0 fallback, 319,872 raw
tiles staged once, zero BF16 payloads created on that path. GEMM is
`NOT VERIFIED` (not implemented).

**Q2 — Did it reduce Peak RSS/PSS?** **Yes — `VERIFIED` measured.**
Peak VmHWM 3,890,880 KiB (fused) vs 5,088,480 KiB (INT8 legacy) = −1,197,600 KiB
≈ −1.14 GiB (−23.5 %). The benefit is runtime memory, not only kernel working
memory: the BF16 residual cache is never populated. PSS was captured per run.

**But:** fused is slower — decode 0.110 tok/s vs 0.330 tok/s legacy (≈3×),
because the production BF16 apply uses AVX2 while the fused kernel is scalar.
This is an honest measured trade-off, not a regression claim to hide.

## 4. Four-mode table (2 runs each, medium prompt)

| Metric | BF16 default | INT8 legacy | INT8 fused | Fused + bounded |
|---|---:|---:|---:|---:|
| Accuracy (max abs vs BF16) | reference | 9.51e-5 (tile) | 2.25e-6 (GEMV) | same fused path |
| Kernel time (ms / 620 apps, scalar reference) | 625 | 1,035 | 605 | — |
| Decode tok/s | 0.263 | **0.330** | 0.110 | 0.117 |
| TTFT (s) | 104.0 | **86.9** | 251.8 | 231.5 |
| Wall (s) | 199.4 | **178.5** | 355.9 | 330.2 |
| Peak RSS (KiB) | 5,146,898 | 5,088,480 | **3,890,880** | 4,326,224 |
| PSS | captured per run | captured | captured | captured |
| Temporary bytes | n/a | 765,824 B (C14) | **0 B** (C14 prototype) | 0 B on fused ops |
| Cache peak bytes (INT8 typed) | 0 | 0 | ≤16 MiB | ≤8 MiB |
| Fused ops | — | 0 | 9,276,288 | 6,002,304 |
| Fallback ops | — | all | **0** | 3,273,984 |

## 5. Numerical results

- Full tile sweep: 376,848/376,848 supported, max abs 2.254295e-6,
  MAE 8.06e-8, RMSE 1.11e-7, 0 NaN/Inf, 0 over 1e-3.
- Logits: forced 57 steps max abs 0.01645, cosine 0.99999925; free 33 steps
  max abs 0.02118, cosine 0.99999879; 100 % argmax/Top-5, KL <2.5e-7.
- Bounds not relaxed; logits reported as measured (no official bound exists).

## 6. Limitations / risks

- GEMM not fused; no SIMD fused kernel; ~3× slower end-to-end;
  2 runs/mode (P95 not established); one prompt/seed; no 128/256-token test;
  unratified architecture id 3; 8 MiB INT8 budget causes 35 % fallback.
- Production adoption would need an AVX2 fused kernel with its own accuracy
  and benchmark before any default change.

## 7. Policy / recommendation

BF16 stays DEFAULT; INT8 and Fused stay EXPERIMENTAL. Next: implement an
AVX2 fused residual arm with a scalar reference, re-run ≥5 modes with the
same harness, and only then consider making fused the preferred INT8 path.
No storage migration or engine-wide kernel rewrite in C15.

## 8. Evidence index

All 15 required reports plus raw JSON/log files in
`$NOVA_EVIDENCE_DIR/C15/`; `SHA256SUMS_FINAL` verified.
