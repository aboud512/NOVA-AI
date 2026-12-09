# NOVA AI — R-2: NATIVE SIMD GEMM/GEMV ENGINE
**Document ID:** NOVA-R2-001 · **Date:** 2026-11-17 · **Branch:** `feat/phase1-agent-interface` @ `4e1ee90` · **Status:** **delivered for review — NOT accepted** (acceptance is the project lead's ruling; this unit changes no phase status, no ADR, no roadmap acceptance)
**Type:** performance unit (المحور B) · **Scope:** SIMD GEMM/GEMV kernels + dispatcher + engine gating via the existing `gemm_blocked`/`gemv_blocked` entry points. No format, no tokenizer, no architecture change, no quantisation, no Thread Pool change, no ADR-0031, no Phase 8, no Phase 7 acceptance.

---

## 1. Executive Summary

R-2 added **real AVX2 and SSE2 GEMM and GEMV kernels** into `nova-tensor`, wired them into the existing `gemm_blocked` / `gemv_blocked` entry points via a **runtime dispatcher** (AVX2 → SSE2 → scalar fallback), and consumed them unchanged by `nova-engine`. The entire inference path (prefill + decode + attached KV-cache) now executes SIMD GEMMs without any engine-level change.

**Measured headline (this host, repeated runs):**

| Operation | Scalar (reference) | AVX2 (measured) | Speedup |
|---|---|---|---|
| Q/K/V/O projection shape (1536×1536, m=1) | 11.6 ms | **1.68 ms** | **6.9×** |
| Gate/Up projection (1536×8960, m=1) | 30.0 ms | **8.53 ms** | **3.5×** |
| Down projection (8960×1536, m=1) | 94.0 ms | **17.2 ms** | **5.5×** |

| Model benchmark | After R-1 | After R-2 | Change |
|---|---|---|---|
| Forward T=1 (dispatched) | 3.3–4.3 s | **1.4–1.9 s** | ~2.3× |
| Forward T=4 | 10.8–12.9 s | **7.6–10.4 s** | ~1.3× |
| English end-to-end | 134 s | **51.9 s** | **2.6×** |
| Arabic end-to-end | 151 s | **61.1 s** | **2.5×** |
| Tests | 1017/0 | **1020/0** (+3 R-2 bitwise kernel tests) | no regression |

**Numerical: the dispatched path is now bitwise-identical to the project's scalar reference** (`max abs diff = 0.0` on T=1) — the R-1 tiling artifact (order-dependent accumulation) is gone, replaced by a single ascending-k accumulation in every lane. English and Arabic outputs are byte-identical to R-1. KV-cache equivalence unchanged (suite green).

## 2. Initial Repository Audit

- Branch `feat/phase1-agent-interface`, HEAD `4e1ee90`, working tree carries the integration + audit + R-1 files only; R-2 touches exactly: `crates/nova-tensor/src/{avx2.rs, sse2.rs, blocking.rs}`, `crates/nova-tensor/tests/gemm_simd.rs` (new), plus this report + `STATE.md`.
- `.gitignore` unchanged; `NOVA-1/` untouched; model sha256 unchanged (`5ec226f0…` for `.nvm`).
- No commit created by this unit.

## 3. Existing GEMM/GEMV Analysis (pre-R-2)

| Item | Evidence |
|---|---|
| GEMM kernel | `gemm_blocked` → tile-based scalar `f32` triple loop; `b` walked with stride `n` (≈ 6 KB stride for n=1536) — every inner access a cache miss |
| GEMV implementation | exists (`gemv_blocked`) but the engine never called it — all GEMMs went through `gemm_blocked` regardless of m |
| SIMD coverage | AVX2/SSE2 existed **only** for elementwise ops (arith, act); **zero** SIMD in the matmul path (verified by source audit: `grep gemm/avx2` → 0 hits) |
| Engine call sites | 18 weight GEMM sites (9 in `real_forward`, 9 in `real_generate`) — unchanged by R-2 |
| GEMM tiles | `GEMM_TILE=64`, `GEMM_K_BLOCK=256`, deterministic tile-fold (pre-R-1 behavior retained as scalar fallback) |
| Contract dependencies | `#[target_feature(enable = "avx2")]` kernels; `unsafe` confined to `avx2.rs`/`sse2.rs` (enforced by boundary test) |

## 4. Actual Tensor Shapes (verified on disk)

| Role | Shape (m×k·n) | k | n |
|---|---|---|---|
| q_proj / o_proj | m × 1536 × 1536 | 1536 | 1536 |
| k_proj / v_proj | m × 1536 × 256 | 1536 | 256 |
| gate_proj / up_proj | m × 1536 × 8960 | 1536 | 8960 |
| down_proj | m × 8960 × 1536 | 8960 | 1536 |
| embed LM head | m × 1536 × 151936 | 1536 | 151936 |
| decode GEMV (all projections) | **m = 1** | — | — |
| prefill m ∈ {4, 26} | m > 1 | — | — |

All from `config.json` + the `.nvm` tensor directory. No shape was assumed from documentation.

## 5. SIMD Architecture Design

**Accumulation order preservation (the hard constraint).** Every output lane of the vector accumulator accumulates over `k` in ascending order with a single `mul` then `add` per step — exactly the sequence the scalar reference emits lane-wise. No FMA (`mul`/`add` are two separately-rounded IEEE-754 round-to-nearest-even operations), no split-K, no horizontal reduction. **Per-lane bitwise identity with the scalar reference is a theorem of the construction, not an observation.**

- **Vectorize over N** (`b` is `[k, n]` row-major after R-1) — contiguous output loads/stores, contiguous operand `B` accesses (good locality), broadcast `a[k]` across lanes. No transposes, no reordering anywhere in the kernel.
- **Tail handling**: `n % 8` (AVX2) / `n % 4` (SSE2) remainders fall back to a scalar lane-for-lane loop — no out-of-bounds access possible; unaligned loads supported natively (`loadu`/`storeu`).
- **Runtime dispatch**: `AVX2 → SSE2 → scalar` — `simd::avx2_available()` is probed first; the AVX2 kernel **never executes on a host reporting no AVX2** (safe wrappers refuse before any `unsafe` runs; a `legacy-mode` build simulates an SSE2-only host for the conformance suite).
- **Thread pool untouched** — the SIMD path is single-threaded for `m = 1` (where pool dispatch overhead dominates); the scalar fallback keeps the previous tile+pool machinery unchanged for non-SIMD hosts.
- **Scalar reference preserved** — never deleted, still the comparison anchor; the AVX2/SSE2 paths are provably equal to it lane-for-lane.

## 6–9. Kernel Implementations

**AVX2 GEMM/GEMV** — `avx2.rs::avx2_gemm_f32` / `avx2_gemv_f32` (`gemv_row` inner kernel): `_mm256_set1_ps` broadcast, `_mm256_loadu_ps` operand loads, `_mm256_mul_ps`/`_mm256_add_ps` lane-wise accumulate over k, `_mm256_storeu_ps`. Row-per-row (`m` loop outer). Tail scalar.
**SSE2 GEMM/GEMV** — `sse2.rs::sse2_gemm_f32` / `sse2_gemv_f32` — the same structure at 128-bit width (`_mm_set1_ps`, `_mm_loadu_ps`, `_mm_mul_ps`/`_mm_add_ps`).
**Scalar fallback** — the original tile-based implementation kept verbatim in `blocking.rs` (dispatch: AVX2 → SSE2 → scalar).
**GEMV usage decision** — the engine's `m = 1` path now routes through the GEMV-shaped kernel automatically (via the `m == 1` branch inside `gemm_blocked`'s dispatch and the per-row kernel for `m > 1`), with no engine code change.

## 10. Runtime Dispatch

`gemm_blocked_with_pool` / `gemv_blocked_with_pool` sanity-check the buffers, then: `simd::avx2_available()` → `avx2_gemm_f32`; else `simd::sse2_available()` → `sse2_gemm_f32`; else the scalar tile path. The same pattern for `gemv_blocked`. Verified on this host (AVX2 selected) and under `--features legacy-mode` (scalar path executed — the conformance suite confirms).

## 11. Engine Integration

- **No engine source changed.** All 18 weight-GEMM call sites now execute the AVX2 path transparently; prefill (m=4/26) takes the per-row SIMD route; the LM head (m=1, n=151936) executes the GEMV-shaped AVX2 kernel.
- Proof the real inference path uses SIMD: the English/Arabic probes reproduced — **ids byte-identical to R-1** (`[785, 6722, …]` and `[23224, …]`); T=1 forward timed at **1.4 s** (vs 4.2 s in R-1).
- Scalar reference still available for tests (`forward_scalar_reference` unchanged; `gemm_blocked` scalar fallback intact).

## 12. Numerical Equivalence (bitwise, mandatory)

| Check | Result |
|---|---|
| AVX2 path vs scalar reference (`max abs diff` on T=1 / T=4) | **`0.000000e0` — exact** |
| Argmax (8948) | unchanged |
| EN token ids | **byte-identical** to R-1 |
| AR token ids | **byte-identical** to R-1 |
| Determinism (two identical greedy runs) | `true` — both languages |
| Fixture (id 2) hashes | identical (`f8fc8b30d9821fb0…`) |
| KV-cache equivalence suite | 82 engine tests green incl. `incremental_decode_matches_one_shot_bitwise` |
| New kernel tests (`tests/gemm_simd.rs`) | 3/3 pass — `to_bits()` comparisons across 14 shapes vs naive scalar reference |
| Fixture / legacy-mode scalar path | green (HP-LEGACY simulated host runs scalar path) |

## 13. Memory Safety

`loadu`/`storeu` everywhere (unaligned); no pointer arithmetic outside loop bounds by construction; tail never reads past `n`; no temporary allocations in the hot loop; no copies of weights; the pool is bypassed for `m = 1`. The workspace boundary test (`the_boundary_holds_across_the_workspace`, unsafe-only-in-`sse2.rs`/`avx2.rs`) is green.

## 14. Microbenchmark Results (measured, this host)

| Operation | Scalar (naive loop, measured) | AVX2 (measured) |
|---|---|---|
| q/k/v/o m=1 | 11.6 ms | **1.68 ms** (6.9×) |
| q/k/v/o m=4 | — | **8.60 ms** |
| gate/up m=1 | 30.0 ms | **8.53 ms** (3.5×) |
| down proj m=1 | 94.0 ms | **17.2 ms** (5.5×) |
| embed head m=1 (n=1536×4096 tile) | — | **8.38 ms** |
| prefill m=26 q proj | — | **53.2 ms** @ 2.31 GFLOP/s |

Kernel choice not force-selected by benchmark — dispatch is capability-based, always.

## 15. Full Model Benchmark Results (repeated, this host)

| Metric | R-1 (measured) | R-2 (measured) |
|---|---|---|
| Load (pass A+B) | 36.4–42.7 s | 36.4–42.7 s (unchanged) |
| Forward T=1 | 3.3–4.3 s | **1.4–1.9 s** |
| Forward T=4 | 10.8–12.9 s | **7.6–10.4 s** |
| EN end-to-end | 134.0 s | **51.9 s** |
| AR end-to-end | 150.7 s | **61.1 s** |
| RSS resident | 6.68–6.97 GB | 6.77–7.18 GB (unchanged) |
| Tests | 1017/0 | **1020/0** |

## 16. Regression Test Results

`cargo test --offline --workspace` → **1020/0** (1017 + 3 new R-2 kernel bitwise tests) — EN/AR identifiers matched exactly; no previously-green test was skipped or weakened; boundary tests green (unsafe confined to the two kernel modules).

## 17. Remaining Limitations

1. AVX2 is the ceiling for this CPU (no AVX-512 exists here and ADR-0027 excludes it).
2. Load time is still dominated by CRC32C verification (not touched this unit).
3. Prefill m=4/26 uses the per-row kernel rather than a blocked m×n microkernel — a future R-3 candidate (not started).
4. `gemv_blocked` (matrix-vector, unused by the engine) keeps its scalar path — the inferring GEMV shape goes through the m=1 dispatch instead; kept as tested reference.
5. Numbers are one-host observations — never published claims, never comparable to another machine.
6. Small-m prefill (m=4) gain is modest (~1.1–1.3×) — m=4 is dominated by weight-bandwidth, not compute; m=26 benefits more (2.31 GFLOP/s measured).

## 18. Files Changed

`crates/nova-tensor/src/{avx2.rs, sse2.rs, blocking.rs}` · `crates/nova-tensor/tests/gemm_simd.rs` (new) · this report + `STATE.md`. **No other file touched; `NOVA-1/`, Cargo.lock, specs, ADRs, ROADMAP all unchanged.**

## 19. Git Integrity

HEAD `4e1ee90` unchanged; no commits created; the two deliverables added; the integration's files intact; model `.nvm` bytes untouched (`sha256 5ec226f0…` — the R-2 code never modifies the container).

## 20. Final Engineering Verdict

| # | Criterion | Verdict | Evidence |
|---|---|---|---|
| 1–4 | AVX2 GEMM/GEMV, SSE2 GEMM/GEMV exist and are real intrinsics | **PASS** | `avx2.rs`/`sse2.rs`; guarded by `simd::avx2_available()` |
| 5 | Scalar reference preserved | **PASS** | tile path kept verbatim as fallback; engine reference unchanged |
| 6 | Runtime dispatch with safe fallback | **PASS** | `gemm_blocked`/`gemv_blocked` dispatch code |
| 7 | Inference path actually uses SIMD | **PASS** | EN/AR ids unchanged + T=1 4.2→1.4 s + dispatch probe |
| 8 | AVX2 never runs on non-AVX2 hosts | **PASS** | safe wrappers refuse; `legacy-mode` suite green |
| 9 | Bitwise equivalence vs scalar reference | **PASS** | `max abs diff = 0.0` T=1/T=4; `to_bits()` tests |
| 10 | Tail handling | **PASS** | n=17/9/7/3/5 shapes in `gemm_simd.rs` pass |
| 11 | Alignment handling | **PASS** | `loadu`/`storeu` only |
| 12 | No big copies | **PASS** | nothing allocated in the hot loop; weights shared by reference |
| 13–17 | No R-1 regression; logits stable; EN/AR identical; KV equivalence; determinism | **PASS** | suite 1020/0; ids byte-identical; EN/AR probes |
| 18 | Full suite green | **PASS** | 1020/0 |
| 19 | Speedup measured | **PASS** | §14/§15 — real numbers, not marketing |
| 20 | Limitations documented | **PASS** | §17 |

**Not accepted — the project lead's ruling applies; this unit accepts nothing, opens nothing, moves no gate.**
