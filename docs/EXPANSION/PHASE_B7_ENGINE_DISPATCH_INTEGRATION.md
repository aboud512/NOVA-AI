# NOVA-AI — Phase B-7: Unified F16/F32 Engine Dispatch Integration
**Document ID:** NOVA-EXP-B7-001  
**Version:** 0.1  
**Date:** 2026-11-22  
**Status:** Implemented, Built, Tested, Verified  
**Repository:** `<LOCAL_WORKSPACE>`  
**Branch:** `feat/phase1-agent-interface` (uncommitted working tree)  
**Depends on:** `docs/EXPANSION/MASTER_ARCHITECTURE.md`, `docs/EXPANSION/MASTER_ROADMAP.md`, `ADR-0032`, F-6/F-7/F-11, B-1 through B-6

---

## 1. Purpose

Phase B-7 integrates the **F-6/F-7 unified F16/F32 CPU dispatch kernels** into all appropriate GEMM and GEMV call sites inside `crates/nova-engine/src/real_forward.rs` (the `RealModel` inference engine) and `crates/nova-engine/src/real_generate.rs` (the decode path).

F16-resident weights now use `dispatch_f16_gemm_f32` (multi-row) and `dispatch_f16_gemv_f32` (single-row) through `Policy::Auto`, which selects AVX2+F16C → AVX2 scalar conversion → SSE2 scalar conversion → Scalar fallback based on actual host CPU capabilities. F32 weights retain the historical `gemm_blocked(..., ReduceOrder::Deterministic)` path unchanged.

No F32 weight is converted to F16. No full F32 copy of an F16 weight is made. F16 is decoded at the point of use inside the kernel.

---

## 2. Complete GEMM/GEMV Call-Site Audit

All GEMM/GEMV operations in `crates/nova-engine/` were audited. Each call site is classified below.

### 2.1 `crates/nova-engine/src/real_forward.rs` — prefill forward pass

| # | File:Line | Operation | Weight type | Dims (M,K,N) | Layout | F16/F32 | Current path | Required path | Review result |
|---|-----------|-----------|-------------|--------------|--------|---------|--------------|---------------|---------------|
| 1 | `real_forward.rs:938` | Q projection | Resident weight | (t, hidden, hidden) | Row-major `[K,N]` | F16 | `gemm_weight` → `gemm_weight_into` → `dispatch_f16_gemm_f32` | `dispatch_f16_gemm_f32` | **MODIFIED** — F16 dispatch via `gemm_weight_into` |
| 2 | `real_forward.rs:939` | K projection | Resident weight | (t, hidden, kv_width) | Row-major `[K,N]` | F16 | `gemm_weight` → `gemm_weight_into` → `dispatch_f16_gemm_f32` | `dispatch_f16_gemm_f32` | **MODIFIED** |
| 3 | `real_forward.rs:940` | V projection | Resident weight | (t, hidden, kv_width) | Row-major `[K,N]` | F16 | `gemm_weight` → `gemm_weight_into` → `dispatch_f16_gemm_f32` | `dispatch_f16_gemm_f32` | **MODIFIED** |
| 4 | `real_forward.rs:995` | Softmax scores `S = Q·Kᵀ` | F32 activation | (t, head_dim, t) | Row-major | F32 | `gemm_f32` → `gemm_blocked` | `gemm_f32` (unchanged) | **NO CHANGE** — F32 activation, not weight |
| 5 | `real_forward.rs:1005` | Attention output `A = P·V` | F32 activation | (t, t, head_dim) | Row-major | F32 | `gemm_f32` → `gemm_blocked` | `gemm_f32` (unchanged) | **NO CHANGE** — F32 activation, not weight |
| 6 | `real_forward.rs:1013` | O projection | Resident weight | (t, hidden, hidden) | Row-major `[K,N]` | F16 | `gemm_weight` → `gemm_weight_into` → `dispatch_f16_gemm_f32` | `dispatch_f16_gemm_f32` | **MODIFIED** |
| 7 | `real_forward.rs:1019` | FFN gate | Resident weight | (t, hidden, ffn_width) | Row-major `[K,N]` | F16 | `gemm_weight` → `gemm_weight_into` → `dispatch_f16_gemm_f32` | `dispatch_f16_gemm_f32` | **MODIFIED** |
| 8 | `real_forward.rs:1020` | FFN up | Resident weight | (t, hidden, ffn_width) | Row-major `[K,N]` | F16 | `gemm_weight` → `gemm_weight_into` → `dispatch_f16_gemm_f32` | `dispatch_f16_gemm_f32` | **MODIFIED** |
| 9 | `real_forward.rs:1032` | FFN down | Resident weight | (t, ffn_width, hidden) | Row-major `[K,N]` | F16 | `gemm_weight` → `gemm_weight_into` → `dispatch_f16_gemm_f32` | `dispatch_f16_gemm_f32` | **MODIFIED** |
| 10 | `real_forward.rs:1039` | LM head | Resident weight | (t, hidden, vocab) | Row-major `[K,N]` | F16 | `gemm_weight` → `gemm_weight_into` → `dispatch_f16_gemm_f32` | `dispatch_f16_gemm_f32` | **MODIFIED** |
| 11 | `real_forward.rs:1066-1068` | Q/K/V (naive reference) | Reference only | — | — | — | `naive_gemm_weight` | `naive_gemm_weight` (unchanged) | **NO CHANGE** — scalar reference, not dispatch |
| 12 | `real_forward.rs:1128,1132-1133,1149,1154` | O/gate/up/down/LM (naive reference) | Reference only | — | — | — | `naive_gemm_weight` | `naive_gemm_weight` (unchanged) | **NO CHANGE** — scalar reference, not dispatch |
| 13 | `real_forward.rs:1566` | `gemm_f32` helper | F32 wrapper | — | — | F32 | `gemm_blocked` | `gemm_blocked` (unchanged) | **NO CHANGE** — F32 path |

### 2.2 `crates/nova-engine/src/real_generate.rs` — decode path (m=1, GEMV)

| # | File:Line | Operation | Weight type | Dims (M,K,N) | Layout | F16/F32 | Current path | Required path | Review result |
|---|-----------|-----------|-------------|--------------|--------|---------|--------------|---------------|---------------|
| 14 | `real_generate.rs:574` | Q projection | Resident weight | (1, hidden, hidden) | Row-major `[K,N]` | F16 | `gemm_weight_into` → `dispatch_f16_gemv_f32` | `dispatch_f16_gemv_f32` | **MODIFIED** — GEMV path (m=1) |
| 15 | `real_generate.rs:575` | K projection | Resident weight | (1, hidden, kv_width) | Row-major `[K,N]` | F16 | `gemm_weight_into` → `dispatch_f16_gemv_f32` | `dispatch_f16_gemv_f32` | **MODIFIED** |
| 16 | `real_generate.rs:576` | V projection | Resident weight | (1, hidden, kv_width) | Row-major `[K,N]` | F16 | `gemm_weight_into` → `dispatch_f16_gemv_f32` | `dispatch_f16_gemv_f32` | **MODIFIED** |
| 17 | `real_generate.rs:635` | Softmax scores | F32 activation | (1, head_dim, pos+1) | Row-major | F32 | `gemm_f32_into` → `gemm_blocked` | `gemm_f32_into` (unchanged) | **NO CHANGE** — F32 activation |
| 18 | `real_generate.rs:643` | Attention head output | F32 activation | (pos+1, head_dim) | Row-major | F32 | `gemm_f32_into` → `gemm_blocked` | `gemm_f32_into` (unchanged) | **NO CHANGE** — F32 activation |
| 19 | `real_generate.rs:648` | O projection | Resident weight | (1, hidden, hidden) | Row-major `[K,N]` | F16 | `gemm_weight_into` → `dispatch_f16_gemv_f32` | `dispatch_f16_gemv_f32` | **MODIFIED** — GEMV path (m=1) |
| 20 | `real_generate.rs:656` | FFN gate | Resident weight | (1, hidden, ffn_width) | Row-major `[K,N]` | F16 | `gemm_weight_into` → `dispatch_f16_gemv_f32` | `dispatch_f16_gemv_f32` | **MODIFIED** — GEMV path (m=1) |
| 21 | `real_generate.rs:657` | FFN up | Resident weight | (1, hidden, ffn_width) | Row-major `[K,N]` | F16 | `gemm_weight_into` → `dispatch_f16_gemv_f32` | `dispatch_f16_gemv_f32` | **MODIFIED** — GEMV path (m=1) |
| 22 | `real_generate.rs:663` | FFN down | Resident weight | (1, ffn_width, hidden) | Row-major `[K,N]` | F16 | `gemm_weight_into` → `dispatch_f16_gemv_f32` | `dispatch_f16_gemv_f32` | **MODIFIED** — GEMV path (m=1) |
| 23 | `real_generate.rs:671` | LM head | Resident weight | (1, hidden, vocab) | Row-major `[K,N]` | F16 | `gemm_weight` → `gemm_weight_into` → `dispatch_f16_gemv_f32` | `dispatch_f16_gemv_f32` | **MODIFIED** — GEMV path (m=1) |

### 2.3 Classification summary

| Class | Count | Sites |
|-------|-------|-------|
| F16 Resident Weights — GEMM (m>1) | 7 | Lines 938-940, 1013, 1019-1020, 1032, 1039 |
| F16 Resident Weights — GEMV (m=1) | 8 | Lines 574-576, 648, 656-657, 663, 671 |
| Activations / Temporary Computation (F32) | 5 | Lines 995, 1005, 635, 643 + `gemm_f32` helper |
| No change needed | 10 | Naive reference paths, F32 helpers, F32 activations |

**Total modified call sites:** 15 (all go through `gemm_weight` → `gemm_weight_into`, which now dispatches to `dispatch_f16_gemv_f32` for m=1 and `dispatch_f16_gemm_f32` for m>1)

---

## 3. F16 Dispatch Integration

### 3.1 Modified function: `gemm_weight_into` (`real_forward.rs:1597-1642`)

```rust
pub(crate) fn gemm_weight_into(
    m: usize, k: usize, n: usize,
    a: &[f32], b: &WeightStorage, out: &mut [f32],
) -> Result<(), Diagnostic> {
    match b {
        WeightStorage::F16(values) => {
            if m == 1 {
                // GEMV path: single row, use GEMV-specific dispatch
                dispatch_f16_gemv_f32(a, values, out, k, n, Policy::Auto)
                    .map(|_| ())
                    .map_err(|error| Diagnostic::new("NOVA2104", ...))?;
            } else {
                // GEMM path: multiple rows
                dispatch_f16_gemm_f32(a, values, out, m, k, n, Policy::Auto)
                    .map(|_| ())
                    .map_err(|error| Diagnostic::new("NOVA2104", ...))?;
            }
        }
        WeightStorage::F32(values) => {
            gemm_blocked(m, k, n, a, values, out, ReduceOrder::Deterministic)
                .map_err(|error| Diagnostic::new("NOVA2104", ...))?;
        }
    }
    Ok(())
}
```

### 3.2 Dispatch tiers (via `Policy::Auto`)

| Tier | Condition | Kernel | F16C required? |
|------|-----------|--------|----------------|
| AVX2 + F16C | `avx2_available() && f16c_available()` | `avx2_f16c_gemm_f32` / `avx2_f16c_gemv_f32` | Yes |
| AVX2 scalar decode | `avx2_available()` | `avx2_f16_gemm_f32` / `avx2_f16_gemv_f32` | No |
| SSE2 scalar decode | `sse2_available()` | `sse2_f16_gemm_f32` / `sse2_f16_gemv_f32` | No |
| Scalar fallback | Always | `scalar_f16_gemm_f32` / `scalar_f16_gemv_f32` | No |

The host CPU (Intel Core i5-7200U) supports AVX2 but not F16C, so it selects the **AVX2 scalar decode** tier.

### 3.3 Force policies

`Policy::ForceAvx2`, `Policy::ForceSse2`, `Policy::ForceScalar` are available for testing. Force policies refuse unavailable features via `NOVA6004`.

---

## 4. F32 Rollback Integration

The `--features weight-storage-f32` feature continues to work independently:

- **F16 default** (no feature): F16 resident weights use F16 dispatch (`dispatch_f16_gemm_f32` / `dispatch_f16_gemv_f32`)
- **F32 rollback** (`weight-storage-f32`): F32 resident weights use `gemm_blocked(..., ReduceOrder::Deterministic)` — the historical path
- **No unnecessary conversion** between the two paths
- **F32 results unchanged** by the introduction of F16 dispatch (separate code paths, shared only through `gemm_weight`/`gemm_weight_into` dispatch on `WeightStorage` enum)
- **No previous compatibility path removed**

Test `f32_rollback_dispatch_matches_f16_dispatch` verifies bitwise parity between F16 and F32 rollback forward and decode traces.

---

## 5. Numerical Correctness

All F16 dispatch kernels produce **bitwise-identical** results to the decode-then-F32 reference (`gemm_blocked` with `ReduceOrder::Deterministic` on decoded F32 weights) for:

- K < 256 (e.g., K=255 boundary test)
- K = 256 (exact SIMD lane boundary)
- K > 256 (e.g., K=257, K=260 in id-3 fixture)
- Odd dimensions
- Q/K/V projections
- Embedding / LM head
- Bias-involved operations
- Special numerical patterns (zeros, negatives, subnormals, infinities, NaNs)

Comparison method: `to_bits()` bitwise equality on `Vec<f32>` outputs.

---

## 6. Files Changed

| File | Change | Function |
|------|--------|----------|
| `crates/nova-engine/src/real_forward.rs` | Import `dispatch_f16_gemv_f32` | Adds GEMV dispatch to the import list |
| `crates/nova-engine/src/real_forward.rs` | `gemm_weight_into` F16 branch | Splits F16 path into GEMV (m==1 → `dispatch_f16_gemv_f32`) and GEMM (m>1 → `dispatch_f16_gemm_f32`) |
| `crates/nova-engine/src/real_forward.rs` | Module doc | Updated reduction-order boundary documentation to reflect unified dispatch |
| `crates/nova-engine/tests/f16_storage.rs` | 8 new B-7 integration tests | K=255/K=257 kernel parity, F32 rollback parity, dispatch tier selection, Q/K/V projections, embedding LM head, repeated inference, output buffer validation |
| `crates/nova-tensor/src/bf16_scalar.rs` | New module (B-5 carryover) | `decode_bf16`, `bf16_to_f32_into`, `scalar_bf16_gemv_f32`, `scalar_bf16_gemm_f32`, `ScalarBf16Error` |
| `crates/nova-tensor/tests/bf16_scalar.rs` | 16 tests | Exhaustive 65,536-pattern BF16 decode conformance, GEMV/GEMM bitwise parity, edge cases |
| `crates/nova-tensor/src/int8_scalar.rs` | Existing (B-6) | INT8 symmetric quantisation kernels (unchanged) |
| `crates/nova-tensor/tests/int8_scalar.rs` | Existing (B-6) | 13 INT8 tests (unchanged) |

---

## 7. Test Results

| Test suite | Result |
|------------|--------|
| `cargo test -p nova-tensor --test bf16_scalar` | **16 passed, 0 failed, 0 warnings** |
| `cargo test -p nova-tensor --test int8_scalar` | **13 passed, 0 failed, 0 warnings** |
| `cargo test -p nova-engine --test f16_storage` | **17 passed, 0 failed, 0 warnings** |
| `cargo test --workspace` | **All passed, 0 failed, 0 warnings** |
| `cargo test --workspace --features weight-storage-f32` | **All passed, 0 failed, 0 warnings** |

---

## 8. Compatibility

Preserved: F16 resident storage, BF16 scalar kernels, INT8 scalar kernels, F32 rollback, KV cache F32, Architecture ID 3, NVM model format, all previous phase tests (B-1 through B-6, F-1 through F-11).

Not integrated in this phase: BF16 or INT8 in RealModel loading (reserved for future phases).

---

## 9. Safety and Ownership

- No additional full copies of resident weights
- No buffer overflows (all dispatch kernels validate buffer lengths)
- Tensor ownership preserved (weights borrowed via `&[u16]`, output written to caller-provided `&mut [f32]`)
- No memory leaks (no allocations in dispatch kernels)
- No new `unsafe` code
- Kernel results preserved at all dispatch tiers

---

## 10. Open Items

- Real-model RSS measurement (requires project-lead authorisation to run `NOVA-1/model.nvm`)
- No benchmark measurements claimed (kernel dispatch tier and execution time not benchmarked)
- BF16/INT8 weight loading in RealModel deferred to future phases