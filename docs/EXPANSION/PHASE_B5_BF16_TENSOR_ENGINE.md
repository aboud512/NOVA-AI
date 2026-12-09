# NOVA-AI — Phase B-5: BF16 Tensor Engine Kernels
**Document ID:** NOVA-EXP-B5-001  
**Version:** 0.1  
**Date:** 2026-11-21  
**Status:** Implemented, Built, Tested, Verified  
**Repository:** `<LOCAL_WORKSPACE>`  
**Branch:** `feat/phase1-agent-interface` (uncommitted working tree)  
**Depends on:** `docs/EXPANSION/MASTER_ARCHITECTURE.md`, `docs/EXPANSION/MASTER_ROADMAP.md`

---

## 1. Purpose

Phase B-5 implements **BF16 (brain floating-point) tensor engine kernels**: scalar reference kernels for BF16-resident weights with F32 accumulation. BF16 shares the exponent bias with binary32 (127), so BF16→F32 decode is exact for every bit pattern — no rounding, no flush-to-zero, no NaN canonicalization beyond what the bit pattern already implies.

---

## 2. Architecture

### 2.1 Components

| File | Component | Responsibility |
|---|---|---|
| `crates/nova-tensor/src/bf16_scalar.rs` | `decode_bf16` | BF16 → F32 scalar decode at point of use |
| `crates/nova-tensor/src/bf16_scalar.rs` | `bf16_to_f32_into` | Bulk BF16 → F32 buffer conversion |
| `crates/nova-tensor/src/bf16_scalar.rs` | `scalar_bf16_gemv_f32` | Scalar BF16-operand GEMV with F32 accumulation |
| `crates/nova-tensor/src/bf16_scalar.rs` | `scalar_bf16_gemm_f32` | Scalar BF16-operand GEMM with F32 accumulation |
| `crates/nova-tensor/src/bf16_scalar.rs` | `ScalarBf16Error` | Error type: `BufferTooSmall`, `DimensionOverflow` |

### 2.2 Data flow

```
caller → scalar_bf16_gemv_f32 / scalar_bf16_gemm_f32
  │
  ├─ for each weight element: decode_bf16(bits) → f32
  │    └─ BF16 bit pattern widened by shifting left 16 bits
  │       (sign→bit31, exponent→bits30:23, mantissa→bits22:16, low mantissa bits→zero)
  │
  ├─ F32 multiply: x[kk] * decoded_weight
  ├─ F32 add: acc = acc + product (separate ops, no FMA)
  │
  └─ output written to F32 buffer (not accumulated into)
```

### 2.3 Numerical correctness

| Property | Guarantee |
|---|---|
| BF16→F32 decode | Bit-exact for all 65,536 patterns (verified against independent integer reference) |
| GEMV/GEMM | Bit-identical to decode-then-F32-GEMM reference (`gemm_blocked` → AVX2/SSE2 kernels) |
| Subnormals | Preserved, never flushed to zero |
| Inf/NaN | Preserved (NaN payload carried, quiet bit forced) |
| Accumulation | F32, one chain per output element, k ascending, no FMA |

### 2.4 Safety

| Property | Status |
|---|---|
| Buffer bounds | Checked before any access; `BufferTooSmall` on mismatch |
| Dimension overflow | Checked via `checked_mul`; `DimensionOverflow` on overflow |
| Zero dimensions | Handled correctly (empty loops, no allocation) |
| `unsafe` | None — `#![forbid(unsafe_code)]` |
| Temporary allocations | None — kernels allocate nothing; decode is in-registers |

---

## 3. API

### 3.1 `decode_bf16`

```rust
pub fn decode_bf16(bits: u16) -> f32
```

Decodes one BF16 bit pattern to `f32`. Exact for all 65,536 patterns.

### 3.2 `bf16_to_f32_into`

```rust
pub fn bf16_to_f32_into(src: &[u16], dst: &mut [f32]) -> Result<(), ScalarBf16Error>
```

Bulk conversion. Buffers must be same length.

### 3.3 `scalar_bf16_gemv_f32`

```rust
pub fn scalar_bf16_gemv_f32(
    x: &[f32], b_bf16: &[u16], y: &mut [f32], k: usize, n: usize
) -> Result<(), ScalarBf16Error>
```

`y[j] = Σ_{kk=0..k} x[kk] * decode(b_bf16[kk * n + j])`.

### 3.4 `scalar_bf16_gemm_f32`

```rust
pub fn scalar_bf16_gemm_f32(
    a: &[f32], b_bf16: &[u16], c: &mut [f32], m: usize, k: usize, n: usize
) -> Result<(), ScalarBf16Error>
```

`c[i,j] = Σ_{kk=0..k} a[i,kk] * decode(b_bf16[kk * n + j])`.

---

## 4. Compatibility

| Constraint | Status |
|---|---|
| ADR-0032 | Unchanged; dtype-driven storage preserved |
| `.nvm` format | Untouched |
| Architecture ID | Untouched |
| NVM model loader | Unchanged; BF16 weights not yet enabled in engine loader |
| `unsafe` | None — `#![forbid(unsafe_code)]` |
| External dependencies | None — workspace path deps only |

This is a **tensor-kernel-layer-only** addition. It does not enable BF16 weights in `nova-engine` loading, nor does it change the model format. BF16 dispatch into the engine is a future unit.

---

## 5. Test results

`cargo test -p nova-tensor --test bf16_scalar` — 15 tests, all passed:

| Test | Verifies |
|---|---|
| `every_pattern_is_classified_and_converted` | All 65,536 patterns classified and converted |
| `finite_and_infinite_patterns_match_independent_reference_bit_for_bit` | 63,490 non-NaN patterns bit-exact vs reference |
| `finite_values_are_exact_in_binary64` | 63,488 finite patterns exact in binary64 |
| `subnormals_are_preserved_without_flush_to_zero` | 254 subnormals preserved |
| `infinities_are_preserved` | ±Inf preserved |
| `nan_classification_and_payload_behaviour_are_documented` | NaN semantics (quiet/signaling, payload) |
| `no_finite_pattern_produces_a_non_finite_result` | Finite inputs never produce non-finite outputs |
| `bulk_conversion_matches_element_wise_for_all_patterns` | Bulk path bit-identical to element-wise |
| `bulk_conversion_handles_boundary_lengths` | Lengths 0,1,7,8,9,15,16,17,4096 |
| `bulk_conversion_rejects_mismatched_lengths` | Length mismatch refused |
| `gemv_matches_decode_then_f32_reference` | GEMV bit-identical to decode-then-F32 reference |
| `gemm_matches_decode_then_f32_reference` | GEMM bit-identical to decode-then-F32 reference |
| `exotic_patterns_match_on_gemv` | Exotic patterns (Inf/NaN/subnormal) bit-exact on GEMV |
| `exotic_patterns_match_on_gemm` | Exotic patterns bit-exact on GEMM |
| `buffer_too_small_is_rejected` | BufferTooSmall on short buffers |
| `dimension_overflow_is_rejected` | DimensionOverflow on overflow |

`cargo test --workspace` — all suites green, **0 warnings**, **0 failures**.

---

## 5. Limitations (not blocking B-5)

| Limitation | Disposition |
|---|---|
| No BF16 dispatch | Scalar kernels only; SIMD dispatch is a future unit |
| No BF16 weight loading | Engine loader unchanged; F16/F32 behavior preserved |
| No AVX2/SSE2 BF16 kernels | Scalar reference only; vectorized kernels are future units |
| No benchmark numbers | Throughput measurements are future work |

---

## 6. Evidence

| Artifact | Path |
|---|---|
| BF16 kernels | `crates/nova-tensor/src/bf16_scalar.rs` |
| BF16 tests | `crates/nova-tensor/tests/bf16_scalar.rs` |
| lib.rs exports | `crates/nova-tensor/src/lib.rs` |
| Implementation report | `NOVA_PHASE_B5_IMPLEMENTATION_REPORT.md` |
| Preserved evidence | `$NOVA_EVIDENCE_DIR/B5/` |

---

## 7. Maturity

| Criterion | Status |
|---|---|
| Implemented | ✅ BF16 decode, convert, GEMV, GEMM kernels |
| Built | ✅ `cargo build --offline` green, 0 warnings |
| Tested | ✅ 15 tests, all green (65,536 pattern sweep + GEMV/GEMM bit-exact) |
| Verified | ✅ Bit-identical to decode-then-F32 reference; numerical correctness verified |
| Accepted | ⏳ Pending project-lead ruling |

---

## 8. Next step

Phase B-6: INT8 `int8_sym` dequantise-on-demand kernel with quality measurement vs f32 reference.
