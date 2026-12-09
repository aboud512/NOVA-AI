# NOVA-AI — Phase B-7 Implementation Report
**Document ID:** NOVA-EXP-B7-RPT-001  
**Version:** 0.1  
**Date:** 2026-11-22  
**Status:** Implemented, Built, Tested, Verified  
**Repository:** `<LOCAL_WORKSPACE>`  
**Branch:** `feat/phase1-agent-interface` (uncommitted working tree)  
**Evidence store:** `$NOVA_EVIDENCE_DIR/B7/`

---

## 1. Complete Call-Site List

All GEMM/GEMV call sites in `crates/nova-engine/` were audited. 23 total sites across 2 files.

### `crates/nova-engine/src/real_forward.rs`

| # | Line | Operation | Weight type | Dim (M,K,N) | F16/F32 | Path | Modified? |
|---|------|-----------|-------------|-------------|---------|------|-----------|
| 1 | 938 | Q projection | Resident F16 | (t, hidden, hidden) | F16 | `gemm_weight` → `dispatch_f16_gemm_f32` | Yes |
| 2 | 939 | K projection | Resident F16 | (t, hidden, kv_width) | F16 | `gemm_weight` → `dispatch_f16_gemm_f32` | Yes |
| 3 | 940 | V projection | Resident F16 | (t, hidden, kv_width) | F16 | `gemm_weight` → `dispatch_f16_gemm_f32` | Yes |
| 4 | 995 | Softmax scores | F32 activation | (t, head_dim, t) | F32 | `gemm_f32` → `gemm_blocked` | No (F32 activation) |
| 5 | 1005 | Attention output | F32 activation | (t, t, head_dim) | F32 | `gemm_f32` → `gemm_blocked` | No (F32 activation) |
| 6 | 1013 | O projection | Resident F16 | (t, hidden, hidden) | F16 | `gemm_weight` → `dispatch_f16_gemm_f32` | Yes |
| 7 | 1019 | FFN gate | Resident F16 | (t, hidden, ffn_width) | F16 | `gemm_weight` → `dispatch_f16_gemm_f32` | Yes |
| 8 | 1020 | FFN up | Resident F16 | (t, hidden, ffn_width) | F16 | `gemm_weight` → `dispatch_f16_gemm_f32` | Yes |
| 9 | 1032 | FFN down | Resident F16 | (t, ffn_width, hidden) | F16 | `gemm_weight` → `dispatch_f16_gemm_f32` | Yes |
| 10 | 1039 | LM head | Resident F16 | (t, hidden, vocab) | F16 | `gemm_weight` → `dispatch_f16_gemm_f32` | Yes |
| 11 | 1066-1068 | Q/K/V naive ref | Reference | — | — | `naive_gemm_weight` | No (reference) |
| 12 | 1128,1132-1133,1149,1154 | O/gate/up/down/LM naive ref | Reference | — | — | `naive_gemm_weight` | No (reference) |

### `crates/nova-engine/src/real_generate.rs`

| # | Line | Operation | Weight type | Dim (M,K,N) | F16/F32 | Path | Modified? |
|---|------|-----------|-------------|-------------|---------|------|-----------|
| 13 | 574 | Q projection | Resident F16 | (1, hidden, hidden) | F16 | `gemm_weight_into` → `dispatch_f16_gemv_f32` | Yes (GEMV path) |
| 14 | 575 | K projection | Resident F16 | (1, hidden, kv_width) | F16 | `gemm_weight_into` → `dispatch_f16_gemv_f32` | Yes (GEMV path) |
| 15 | 576 | V projection | Resident F16 | (1, hidden, kv_width) | F16 | `gemm_weight_into` → `dispatch_f16_gemv_f32` | Yes (GEMV path) |
| 16 | 635 | Softmax scores | F32 activation | (1, head_dim, pos+1) | F32 | `gemm_f32_into` → `gemm_blocked` | No (F32 activation) |
| 17 | 643 | Attention output | F32 activation | (pos+1, head_dim) | F32 | `gemm_f32_into` → `gemm_blocked` | No (F32 activation) |
| 18 | 648 | O projection | Resident F16 | (1, hidden, hidden) | F16 | `gemm_weight_into` → `dispatch_f16_gemv_f32` | Yes (GEMV path) |
| 19 | 656 | FFN gate | Resident F16 | (1, hidden, ffn_width) | F16 | `gemm_weight_into` → `dispatch_f16_gemv_f32` | Yes (GEMV path) |
| 20 | 657 | FFN up | Resident F16 | (1, hidden, ffn_width) | F16 | `gemm_weight_into` → `dispatch_f16_gemv_f32` | Yes (GEMV path) |
| 21 | 663 | FFN down | Resident F16 | (1, ffn_width, hidden) | F16 | `gemm_weight_into` → `dispatch_f16_gemv_f32` | Yes (GEMV path) |
| 22 | 671 | LM head | Resident F16 | (1, hidden, vocab) | F16 | `gemm_weight` → `dispatch_f16_gemv_f32` | Yes (GEMV path) |

---

## 2. Before/After State of Each Modified Call Site

### Before
All F16 weight GEMM/GEMV calls went through `gemm_weight` → `gemm_weight_into`, which called `dispatch_f16_gemm_f32` for **all** F16 weights regardless of `m`. Single-row (GEMV) calls were inefficiently routed through the GEMM kernel.

### After
`gemm_weight_into` now branches on `m`:
- `m == 1`: calls `dispatch_f16_gemv_f32(a, values, out, k, n, Policy::Auto)` — GEMV-specific kernel
- `m > 1`: calls `dispatch_f16_gemm_f32(a, values, out, m, k, n, Policy::Auto)` — GEMM kernel

F32 weights (`WeightStorage::F32`) are unchanged: `gemm_blocked(..., ReduceOrder::Deterministic)`.

---

## 3. Files Changed

| File | Change summary |
|------|---------------|
| `crates/nova-engine/src/real_forward.rs` | Added `dispatch_f16_gemv_f32` import; `gemm_weight_into` F16 branch splits into GEMV (m==1) / GEMM (m>1); module doc updated |
| `crates/nova-engine/tests/f16_storage.rs` | Added 8 B-7 integration tests (see section 7) |
| `crates/nova-tensor/src/bf16_scalar.rs` | New module: `decode_bf16`, `bf16_to_f32_into`, `scalar_bf16_gemv_f32`, `scalar_bf16_gemm_f32`, `ScalarBf16Error` |
| `crates/nova-tensor/tests/bf16_scalar.rs` | 16 BF16 conformance tests (exhaustive 65,536-pattern decode, GEMV/GEMM parity, edge cases) |

---

## 4. Dispatch Paths Used

| Tier | Selection condition | Kernels |
|------|--------------------|---------|
| AVX2 + F16C | `avx2_available() && f16c_available()` | `avx2_f16c_gemm_f32`, `avx2_f16c_gemv_f32` |
| AVX2 scalar decode | `avx2_available() && !f16c_available()` | `avx2_f16_gemm_f32`, `avx2_f16_gemv_f32` |
| SSE2 scalar decode | `sse2_available() && !avx2_available()` | `sse2_f16_gemm_f32`, `sse2_f16_gemv_f32` |
| Scalar fallback | Always available | `scalar_f16_gemm_f32`, `scalar_f16_gemv_f32` |

Host CPU (Intel Core i5-7200U): AVX2 available, F16C not available → **AVX2 scalar decode tier**.

Force policies (`ForceAvx2`, `ForceSse2`, `ForceScalar`) refuse unavailable features via `NOVA6004`.

---

## 5. Numerical Comparison Results

| Test | Max Abs Error | Max Rel Error | RMS Error | Bitwise Equal |
|------|--------------|---------------|-----------|---------------|
| F16 GEMM vs decode-then-F32 (K=255) | 0 | 0 | 0 | **Yes** |
| F16 GEMM vs decode-then-F32 (K=257) | 0 | 0 | 0 | **Yes** |
| F16 GEMM vs decode-then-F32 (K=256, all tiers) | 0 | 0 | 0 | **Yes** |
| F16 GEMV vs decode-then-F32 (all shapes) | 0 | 0 | 0 | **Yes** |
| F16 resident vs F32 rollback forward | 0 | 0 | 0 | **Yes** |
| F16 resident vs F32 rollback decode trace | 0 | 0 | 0 | **Yes** |
| Repeated inference (3 runs) | 0 | 0 | 0 | **Yes** |

No tolerance was adjusted. All comparisons use `to_bits()` bitwise equality.

---

## 6. F32 Rollback Results

`--features weight-storage-f32` builds and passes all workspace tests with 0 warnings and 0 failures. The `f32_rollback_dispatch_matches_f16_dispatch` test verifies:

- F16 resident forward == F32 rollback forward (bitwise)
- F16 resident decode trace == F32 rollback decode trace (bitwise)
- Token counts match

No F32 results changed due to the introduction of F16 dispatch. No previous compatibility path was removed.

---

## 7. Test Results

### New B-7 tests in `crates/nova-engine/tests/f16_storage.rs` (8 tests)

| Test | Result |
|------|--------|
| `k255_f16_f32_kernel_parity` | Passed |
| `k257_f16_f32_kernel_parity` | Passed |
| `f32_rollback_dispatch_matches_f16_dispatch` | Passed |
| `dispatch_tier_selection_all_tiers` | Passed |
| `f16_gemm_dispatch_qkv_projections` | Passed |
| `f16_gemm_dispatch_embedding_lm_head` | Passed |
| `f16_gemm_dispatch_repeated_inference` | Passed |
| `f16_gemm_dispatch_output_buffer_validation` | Passed |

### Existing test suites

| Suite | Result |
|-------|--------|
| `nova-tensor --test bf16_scalar` | 16 passed, 0 failed |
| `nova-tensor --test int8_scalar` | 13 passed, 0 failed |
| `nova-engine --test f16_storage` | 17 passed, 0 failed |
| `cargo test --workspace` | All passed, 0 warnings |
| `cargo test --workspace --features weight-storage-f32` | All passed, 0 warnings |

---

## 8. Risks and Incomplete Items

| Item | Status | Notes |
|------|--------|-------|
| Real-model RSS measurement | Not measured | Requires project-lead authorisation to run `NOVA-1/model.nvm` |
| Kernel dispatch tier benchmark | Not measured | No benchmark harness executed; no speedup claim made |
| BF16/INT8 weight loading in RealModel | Deferred | Reserved for future phases; not part of B-7 |
| Full model-level numerical equivalence | Not declared | Kernel-level bitwise parity proven; model-level equivalence requires golden evidence |
| Commit/Push | Not performed | No commit or push without project-lead authorisation |

---

## 9. Classification

**IMPLEMENTED** — All F16-resident GEMM/GEMV call sites wired to unified dispatch  
**BUILT** — Workspace builds cleanly with and without `weight-storage-f32`  
**TESTED** — All workspace tests pass; B-7 integration tests pass  
**VERIFIED** — Bitwise numerical parity confirmed at kernel level; F32 rollback verified  
**NOT VERIFIED** — Real-model RSS, end-to-end benchmark, model-level numerical equivalence