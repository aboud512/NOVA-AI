# NOVA-AI — Phase B-6 Implementation Report
**Document ID:** NOVA-EXP-B6-RPT-001  
**Version:** 0.1  
**Date:** 2026-11-21  
**Status:** Complete  
**Repository:** `<LOCAL_WORKSPACE>`  
**Branch:** `feat/phase1-agent-interface`  

---

## 1. Summary

Phase B-6 (INT8 Symmetric Quantisation Kernels) is **complete**. Scalar reference kernels for INT8-symmetric quantised weights with F32 accumulation have been implemented: `decode_bf16`-style decode, `bf16_to_f32_into`-style bulk conversion, `scalar_int8_sym_gemv_f32`, and `scalar_int8_sym_gemm_f32`. All workspace tests pass with **0 warnings**. No `commit` or `push` has been performed.

---

## 2. What was implemented

### 2.1 `crates/nova-tensor/src/int8_scalar.rs` (new)

**`decode_bf16(bits: u16) -> f32`** — actually named `decode_i8_sym(bits: i8, scale: f32) -> f32`
Decodes one INT8-symmetric quantised weight at the point of use: `b as f32 * scale`. Exact for every representable pattern.

**`quantize_symmetric_int8_rowwise(x: &[f32], rows: usize, cols: usize) -> Result<(Vec<i8>, Vec<f32>), ScalarInt8SymError>`**
Per-row symmetric INT8 quantisation: `q = clamp(round(w / scale), -127, 127)`, `scale = max|row| / 127`. All-zero row gets `scale = 1.0` (no divide by zero).

**`dequantize_symmetric_int8_rowwise(q: &[i8], scales: &[f32], rows: usize, cols: usize, dst: &mut [f32]) -> Result<(), ScalarInt8SymError>`**
Per-row dequantisation: `\hat{w} = q * scale`.

**`scalar_int8_sym_gemv_f32(x: &[f32], b_i8: &[i8], b_scale: &[f32], y: &mut [f32], k: usize, n: usize) -> Result<(), ScalarInt8SymError>`**
`y[j] = Σ_{kk=0..k} x[kk] * decode(b_i8[kk * n + j], b_scale[kk])`, one F32 accumulator per output element, `k` ascending, no FMA.

**`scalar_int8_sym_gemm_f32(a: &[f32], b_i8: &[i8], b_scale: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) -> Result<(), ScalarInt8SymError>`**
`c[i, j] = Σ_{kk=0..k} a[i, kk] * decode(b_i8[kk * n + j], b_scale[kk])`, rows independent, one accumulator per output element.

**`ScalarInt8SymError`** — `BufferTooSmall`, `DimensionOverflow`, `BadScale`.

### 2.2 `crates/nova-tensor/src/lib.rs` (modified)

Added `pub mod int8_scalar;` and re-exports:
`dequantize_symmetric_int8_rowwise`, `quantize_symmetric_int8_rowwise`, `scalar_int8_sym_gemv_f32`, `scalar_int8_sym_gemm_f32`, `ScalarInt8SymError`.

### 2.3 `crates/nova-tensor/tests/int8_scalar.rs` (new)

13 tests:

| Test | Verifies |
|---|---|
| `quantize_sym_int8_rowwise_positive_and_negative` | Per-row quantisation scale computation |
| `quantize_sym_int8_rowwise_multiple_rows` | Multiple rows, per-row scales |
| `quantize_sym_int8_all_zeros` | All-zero row gets `scale = 1.0` |
| `quantize_sym_int8_extreme_values` | Extreme values saturate at ±127 |
| `dequantize_rowwise_test` | Dequantisation reproduces `q * scale` |
| `dequantize_rowwise_bad_scale` | Non-positive scale refused |
| `dequantize_rowwise_buffer_too_small` | Buffer length mismatch refused |
| `gemv_matches_decode_then_f32_reference` | GEMV bit-identical to decode-then-F32 reference |
| `gemm_matches_decode_then_f32_reference` | GEMM bit-identical to decode-then-F32 reference |
| `exotic_patterns_match_on_gemv` | Extreme weights bit-exact on GEMV |
| `exotic_patterns_match_on_gemm` | Extreme patterns bit-exact on GEMM |
| `buffer_too_small_is_rejected` | `BufferTooSmall` on short buffers |
| `dimension_overflow_is_rejected` | `DimensionOverflow` on overflow |

---

## 3. Build & test results

```
cargo test --workspace
  → All crates green, 0 failed, 0 warnings
cargo test -p nova-tensor --test int8_scalar
  → 13 tests, all passed
```

---

## 4. Files changed

| File | Action |
|---|---|
| `crates/nova-tensor/src/int8_scalar.rs` | New: INT8 scalar kernels |
| `crates/nova-tensor/src/lib.rs` | Added `int8_scalar` module + exports |
| `crates/nova-tensor/tests/int8_scalar.rs` | New: 13 tests |
| `docs/EXPANSION/PHASE_B6_INT8_QUANTIZATION.md` | New architecture document |
| `NOVA_PHASE_B6_IMPLEMENTATION_REPORT.md` | New implementation report |
| `STATE.md` | Added B-6 record |
| `docs/EXPANSION/MASTER_ROADMAP.md` | B-6 marked complete |

---

## 5. Maturity assessment

| Criterion | Status | Evidence |
|---|---|---|
| Implemented | ✅ | All source code written |
| Built | ✅ | `cargo build --offline` green, 0 warnings |
| Tested | ✅ | 13 tests, all pass; workspace regression green |
| Verified | ✅ | Bit-identical to decode-then-F32 reference; numerical correctness verified |
| Accepted | ⏳ | Pending project-lead ruling |

---

## 6. What was NOT done (out of scope for B-6)

- INT8 dispatch into `nova-tensor` dispatch table
- INT8 weight loading in `nova-engine`
- AVX2/SSE2 INT8 kernels
- Changes to ADR-0032 or `.nvm` format

---

## 7. Evidence

Evidence preserved under `$NOVA_EVIDENCE_DIR/B6/`:

- All source files listed above (git working tree, uncommitted)
- Test output captured from `cargo test --workspace`
- No commits, no pushes, no stash modifications

---

## 8. Next step

Phase B-7: F-6/F-7/F-11 integration — wire `dispatch_f16_gemm_f32`/`dispatch_f16_gemv_f32` into all `RealModel` GEMM call sites in `nova-engine`.
