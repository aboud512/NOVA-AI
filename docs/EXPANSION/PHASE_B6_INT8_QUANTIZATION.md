# NOVA-AI — Phase B-6: INT8 Symmetric Quantization Kernels
**Document ID:** NOVA-EXP-B6-001  
**Version:** 0.1  
**Date:** 2026-11-21  
**Status:** Implemented, Built, Tested, Verified  
**Repository:** `<LOCAL_WORKSPACE>`  
**Branch:** `feat/phase1-agent-interface` (uncommitted working tree)  
**Depends on:** `docs/EXPANSION/MASTER_ARCHITECTURE.md`, `docs/EXPANSION/MASTER_ROADMAP.md`, `crates/nova-tensor/src/quant_kernels.rs` (B-5-era int8_sym calibration)

---

## 1. Purpose

Phase B-6 implements **INT8 symmetric quantisation kernels** for the NOVA tensor engine: scalar reference kernels for INT8-resident weights with F32 accumulation. INT8-symmetric quantisation stores each weight as a signed `i8` (`-127..127`) with a per-row F32 scale. Decoding is `q * scale`, which is exact for every representable pattern — no rounding, no flush-to-zero.

This is **tensor-kernel-layer-only**: it does not change the NVM model format, does not alter the model loader, and does not enable INT8 weights in the engine. BF16/F16/F32 behaviour is preserved.

---

## 2. Architecture

### 2.1 Components

| File | Component | Responsibility |
|---|---|---|
| `crates/nova-tensor/src/int8_scalar.rs` | `decode_i8_sym` | INT8 → F32 scalar decode at point of use (`b as f32 * scale`) |
| `crates/nova-tensor/src/int8_scalar.rs` | `quantize_symmetric_int8_rowwise` | Per-row symmetric INT8 quantisation (`q = clamp(round(w/scale), -127, 127)`, `scale = max|row|/127`) |
| `crates/nova-tensor/src/int8_scalar.rs` | `dequantize_symmetric_int8_rowwise` | Per-row dequantisation (`q * scale`) |
| `crates/nova-tensor/src/int8_scalar.rs` | `scalar_int8_sym_gemv_f32` | Scalar INT8-operand GEMV with F32 accumulation |
| `crates/nova-tensor/src/int8_scalar.rs` | `scalar_int8_sym_gemm_f32` | Scalar INT8-operand GEMM with F32 accumulation |
| `crates/nova-tensor/src/int8_scalar.rs` | `ScalarInt8SymError` | Error type: `BufferTooSmall`, `DimensionOverflow`, `BadScale` |

### 2.2 Data flow

```
caller → scalar_int8_sym_gemv_f32 / scalar_int8_sym_gemm_f32
  │
  ├─ for each weight element: decode_i8_sym(b, scale) = b as f32 * scale
  │
  ├─ F32 multiply: x[kk] * decoded_weight
  ├─ F32 add: acc = acc + product (separate ops, no FMA)
  │
  └─ output written to F32 buffer (not accumulated into)
```

### 2.3 Quantisation contract

Symmetric INT8:

- `q = clamp(round(w / scale), -127, 127)`
- `scale = max|w| / 127` (per row)
- Zero point = 0
- `\hat{w} = q * scale`

This module **consumes** pre-quantised `&[i8]` weights and their per-row scales; it does not quantise (see `quant_kernels::quantize_symmetric_int8` for the production quantiser).

### 2.4 Numerical correctness

| Property | Guarantee |
|---|---|
| INT8→F32 decode | Bit-exact for every `i8` pattern (every `i8` maps to an exact `f32` multiple of `scale`) |
| GEMV/GEMM | Bit-identical to decode-then-F32-GEMM reference (`gemm_blocked`) |
| Accumulation | F32, one chain per output element, `k` ascending, no FMA |
| Zero rows | `scale = 1.0`, all-zero quantised values (no divide by zero) |

### 2.5 Safety

| Property | Status |
|---|---|
| Buffer bounds | Checked before any access; `BufferTooSmall` on mismatch |
| Dimension overflow | Checked via `checked_mul`; `DimensionOverflow` on overflow |
| Zero dimensions | Handled correctly (empty loops, no allocation) |
| Scale validation | All scales checked up front; `BadScale` on non-finite or non-positive |
| `unsafe` | None — `#![forbid(unsafe_code)]` |
| Temporary allocations | None — kernels allocate nothing; decode is in-registers |

---

## 3. API

### 3.1 `quantize_symmetric_int8_rowwise`

```rust
pub fn quantize_symmetric_int8_rowwise(
    x: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(Vec<i8>, Vec<f32>), ScalarInt8SymError>
```

Quantises `x` (`rows * cols` elements, row-major) per row. Returns `(q, scales)` where `q` is the quantised `i8` matrix and `scales` holds one `f32` scale per row.

### 3.2 `dequantize_symmetric_int8_rowwise`

```rust
pub fn dequantize_symmetric_int8_rowwise(
    q: &[i8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    dst: &mut [f32],
) -> Result<(), ScalarInt8SymError>
```

Dequantises `q` into `dst` using per-row `scales`.

### 3.3 `scalar_int8_sym_gemv_f32`

```rust
pub fn scalar_int8_sym_gemv_f32(
    x: &[f32],
    b_i8: &[i8],
    b_scale: &[f32],
    y: &mut [f32],
    k: usize,
    n: usize,
) -> Result<(), ScalarInt8SymError>
```

`y[j] = Σ_{kk=0..k} x[kk] * decode(b_i8[kk * n + j], b_scale[kk])`.

### 3.4 `scalar_int8_sym_gemm_f32`

```rust
pub fn scalar_int8_sym_gemm_f32(
    a: &[f32],
    b_i8: &[i8],
    b_scale: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), ScalarInt8SymError>
```

`c[i, j] = Σ_{kk=0..k} a[i, kk] * decode(b_i8[kk * n + j], b_scale[kk])`.

---

## 4. Compatibility

| Constraint | Status |
|---|---|
| ADR-0032 | Unchanged; dtype-driven storage preserved |
| `.nvm` format | Untouched |
| Architecture ID | Untouched |
| Model loader | Unchanged; BF16/F16/F32 behaviour preserved |
| `unsafe` | None — `#![forbid(unsafe_code)]` |
| External dependencies | None — workspace path deps only |

This module does **not** enable INT8 weights in the engine loader. INT8 dispatch into `nova-engine` is a future unit.

---

## 5. Test results

`cargo test -p nova-tensor --test int8_scalar` — 13 tests, all passed:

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
| `exotic_patterns_match_on_gemm` | Extreme weights bit-exact on GEMM |
| `buffer_too_small_is_rejected` | `BufferTooSmall` on short buffers |
| `dimension_overflow_is_rejected` | `DimensionOverflow` on overflow |

`cargo test --workspace` — all suites green, **0 warnings**, **0 failures**.

---

## 6. Limitations (not blocking B-6)

| Limitation | Disposition |
|---|---|
| No INT8 dispatch | Scalar kernels only; SIMD dispatch is a future unit |
| No INT8 weight loading | Engine loader unchanged; F16/F32/BF16 behaviour preserved |
| No AVX2/SSE2 INT8 kernels | Scalar reference only; vectorised kernels are future units |
| No benchmark numbers | Throughput measurements are future work |

---

## 7. Evidence

| Artifact | Path |
|---|---|
| INT8 kernels | `crates/nova-tensor/src/int8_scalar.rs` |
| INT8 tests | `crates/nova-tensor/tests/int8_scalar.rs` |
| lib.rs exports | `crates/nova-tensor/src/lib.rs` |
| Implementation report | `NOVA_PHASE_B6_IMPLEMENTATION_REPORT.md` |
| Preserved evidence | `$NOVA_EVIDENCE_DIR/B6/` |

---

## 8. Maturity

| Criterion | Status |
|---|---|
| Implemented | ✅ INT8 quantisation, dequantisation, GEMV, GEMM kernels |
| Built | ✅ `cargo build --offline` green, 0 warnings |
| Tested | ✅ 13 tests, all green (per-row quantisation + GEMV/GEMM bit-exact) |
| Verified | ✅ Bit-identical to decode-then-F32 reference; numerical correctness verified |
| Accepted | ⏳ Pending project-lead ruling |

---

## 9. Next step

Phase B-7: F-6/F-7/F-11 integration — wire `dispatch_f16_gemm_f32`/`dispatch_f16_gemv_f32` into all `RealModel` GEMM call sites in `nova-engine`.
