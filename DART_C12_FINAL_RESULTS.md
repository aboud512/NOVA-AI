# DART-C12 — Experimental INT8 Engine Integration & Full Validation

**Final classification:** `PASS WITH LIMITATIONS`
**HEAD:** `44dde0eaa737ec1d07c4c00fa26289285b31d2ba` — no commit, no push
**Evidence:** `$NOVA_EVIDENCE_DIR/C12/` (see `SHA256SUMS_FINAL`)

## 1. What was implemented

`RealModel::load_dart_int8(model.nvm, model.dart, model_int8exp.bin)` was added
behind `dart-int8-experimental`. It reuses the C11 `ExperimentalResidualIndex`:
each per-tensor `ResidualFileStore` gets an `Arc<Mutex<ExperimentalResidualIndex>>`
attached, and `read_tile()` decodes CRC-verified INT8 block-scaled residuals to
the bf16-style bit patterns the **existing** DART kernel already consumes. The
kernel, tile selector, cache and apply path are unchanged. BF16 `load_dart`
remains the default; `--dart-int8` is opt-in.

Proof the path actually runs:
- `[DART-STAGE] int8_experimental=376848` during load.
- `[DART-PERF] int8_tiles_decoded=319872` during inference (BF16 runs report 0).
- Integration test: a BF16 residual of 0.01 is replaced by an INT8 residual of 0.50.

## 2. Accuracy (`VERIFIED`)

- Full coverage: **376,848 / 376,848** tiles, 1,543,569,408 elements.
- max abs error **9.509735e-05**; MAE 1.51e-6; RMSE 1.98e-6.
- 0 elements > 1e-4; 0 NaN/Inf; 197 tensors; error bound 1e-3 (not relaxed).
- Model output under identical settings: token ids `[785, 6722, 315, 9625]`
  identical for BF16 and INT8; text `"The capital of France"` identical.
- Logits difference / cosine similarity: `NOT VERIFIED` (see evidence).

## 3. Measured comparison (3 sequential runs each, warm cache)

| Metric | BF16 | INT8 |
|---|---|---|
| Peak RSS (VmHWM mean) | 5,107,455 KiB | 5,213,987 KiB (**+2.1 %**) |
| `rchar` (mean) | 10.93 GB | 9.35 GB |
| `read_bytes` (mean, warm) | 6.34 GB | 4.18 GB |
| Total wall (mean) | 206.32 s | 164.21 s |
| Generation (mean) | 126.78 s | 91.32 s |
| Decode P50 (mean) | 3,837 ms | 3,015 ms |
| Residual file | 3.09 GB (bf16 payload) | 1.59 GB (INT8 file) |

INT8 is faster and reads less at the OS counter level in this workload, but
**does not reduce RSS** and **does not reduce total on-disk storage** (the
original `.dart` is still needed). No default change is recommended.

## 4. Safety

CRC at header, index and per tile; unsupported version, truncation, payload
corruption and geometry mismatch are all rejected with explicit errors — no
silent BF16 fallback. Default workspace tests: 1354 passed / 0 failed; feature
tests: 1364 passed / 0 failed; boundary test passes; 0 compiler warnings.

## 5. Why `PASS WITH LIMITATIONS`

Integration, data integrity and real measurements are verified. Limitations:
no RSS benefit; additive storage; one prompt/seed/4-token workload; warm-cache
I/O only; P95 from 3 samples; no logits-level comparison; no concurrent-load
stress test. Full detail in `FINAL_RESULTS.md` under the evidence directory.
