# NOVA AI — R-3-A: DECODE SCRATCH WORKSPACE
**Document ID:** NOVA-R3A-001 · **Date:** 2026-11-18 · **Branch:** `feat/phase1-agent-interface` @ `4e1ee90` · **Status:** **delivered for review — NOT accepted** (acceptance is the project lead's ruling; this unit changes no phase status, no ADR, no roadmap)
**Type:** memory/data-movement unit (المحور B, وحدة R-3-A) · **Scope:** per-session reusable decode workspace + buffer-reusing RMSNorm entry point. **No kernel, no equation, no KV-cache, no loader, no format, no thread-pool, no ADR-0031, no Phase 7/8 change.**

---

## 1. Executive Summary

R-3-A added a **per-session `DecodeScratch` workspace** to NOVA's autoregressive decode path and routed every hot buffer in `step_position` through it. The decode path no longer creates its per-token vector population from the heap; a warmed-up session reuses one fixed set of buffers, zero growth, no cross-session sharing, no global state.

**Headline (this host, this session):**

| Check | Result |
|---|---|
| Suite after the change | **1023/0** (1020 baseline + 3 new `DecodeScratch` unit tests) |
| `max abs diff` dispatched vs scalar reference (T=1) | **0.000000e0** |
| English token ids | **`[785, 6722, 315, 9625, 374, 12095, 13, 151645]` — byte-identical to R-2** |
| Arabic token ids | **identical to R-2** |
| KV-cache bitwise equivalence suite | green (unchanged) |
| argmax agreement (dispatched vs reference) | `true` |
| Peak RSS during generation | 7.02 GB (this run; R-2: 6.84 GB — within run-to-run variance; **no change claimed**) |
| T=1 forward | 1.8–1.9 s (R-2: 1.4–1.9 s — same range; **no speedup claimed**) |

**What this unit is:** an ownership/allocation-hygiene improvement. The remaining per-token allocation population (~480, static estimate) is dominated by deliberate keep-for-safety choices (per-head softmax outputs, SwiGLU outputs, sampler logits) and is documented.

**What this unit is not:** not a performance fix. At decode speed the GEMM weight stream (~6.2 GB per token on this model) dominates wall time by orders of magnitude; the removed ~7,000 small allocations per token return microseconds each on this allocator. **No wall-clock or RSS improvement is claimed or measured.** The value is: deterministic residency, no allocation-rate dependence on sequence contents, a clean ownership boundary for what comes next, and the removal of an entire class of bugs (use-after-free of stale buffers is impossible by construction — every buffer is fully overwritten before read).

## 2. Initial Repository State

| Check | Result |
|---|---|
| Branch / HEAD | `feat/phase1-agent-interface` / `4e1ee90e15b4b950b00dc8dd2832c8717d5c1d92` |
| Working tree at start | 46 paths (integration + audit + R-1 + R-2 + R-3 reports) — all pre-existing, none modified by this unit except the ones listed in §15 |
| Baseline suite | 1020/0 (R-2 baseline, verified again pre-change: `total passed: 1020`) |
| Baseline probes (this session, pre-change build) | T=1 dispatched 1.5 s · T=4 8.4 s · RSS after load 6.85 GB · `max abs diff` 0.0 · EN/AR ids identical to R-2 |
| RAM / swap | 15 GiB total, ~11 GiB available at start; zram active; no OOM risk |
| Disk | not modified |

## 3. Allocation Hotspots (before → after)

Static call-site enumeration of `step_position` (t=1, 28 layers, id-3 path). Counts are **static estimates, not instrumented** (see §8).

| Buffer/operation | Before (allocs/token) | After |
|---|---|---|
| embedding row `.to_vec()` | 1 | 0 (scratch `h_a`, `copy_from_slice`) |
| RMSNorm per call: `denom_broadcast` + `scale_broadcast` | 2 × 56 = 112 | **0** (reused via `RmsNormScratch`) |
| RMSNorm `scaled` + result `out` | 2 × 56 = 112 | 2 × 56 = 112 (kept; result `out` is moved, not copied) |
| Q/K/V GEMM outputs | 3 × 28 = 84 | **0** (`gemm_f32_into` into scratch) |
| bias expansion (`broadcast_rows`) + add (`dispatch_arith`) ×3 | 2 × 3 × 28 = 168 | **0** (in-place element-wise add) |
| `rope_angles` per layer | 1 × 28 = 28 | **1 per position** (hoisted; same pure function, same values) |
| rotate-half RoPE per head-call: cos + sin + 6 arith outs + out | 9 × 14 × 28 ≈ **3,528** | **0** (cos/sin cached per position; `rope_rotate_half_into`, element-wise, no temporaries) |
| `q_rope` / `k_rope` | 2 × 28 = 56 | **0** (scratch) |
| `attn_out` | 1 × 28 = 28 | **0** (scratch) |
| gather `qh`/`kh`/`vh` per head | 3 × 12 × 28 = **1,008** | **0** (scratch, `gather_current_head_into`) |
| `kh_t` transpose | 1 × 12 × 28 = 336 | **0** (scratch, `transpose_f32_into`) |
| attention scores `s_raw` | 1 × 12 × 28 = 336 | **0** (GEMM into scratch) |
| `scale_vec` | 1 × 12 × 28 = 336 | **0** (folded into one in-place multiply by the scalar `1/√head_dim` — same single IEEE rounding per element) |
| scaled scores `s` (`dispatch_arith`) | 1 × 12 × 28 = 336 | **0** (scratch `s_scaled`, same scalar multiply) |
| probabilities `p` (`dispatch_act` softmax) | 1 × 12 × 28 = 336 | **336 — kept** (tiered kernel untouched; fresh output consumed immediately) |
| attention output `a` | 1 × 12 × 28 = 336 | **0** (GEMM into scratch `a_head`) |
| O projection | 1 × 28 = 28 | **0** (scratch) |
| residual outputs `h1`/`h2` | 2 × 28 = 56 | **0** (in-place `h_a[i] += o[i]`, single pass) |
| FFN gate/up GEMM outputs | 2 × 28 = 56 | **0** (scratch) |
| SwiGLU output `z` | 1 × 28 = 28 | **28 — kept** (tiered kernel untouched) |
| down projection | 1 × 28 = 28 | **0** (scratch) |
| final norm + logits | 5 | 5 |
| **Estimated total per decode token** | **≈ 7,450** | **≈ 480** (**≈ −94%, static estimate**) |

## 4. DecodeScratch Architecture

`crates/nova-engine/src/scratch.rs` — one workspace per generation session:

* created once in `generate_real`/`run` via `DecodeScratch::for_geometry(DecodeGeometry { hidden, kv_width, head_dim, ffn_width, heads, kv_heads })`;
* fixed-size buffers are reserved up front (`reserve`), so after warm-up they never call the allocator;
* context-dependent buffers (`kh`, `vh`, `kh_t`, `s_raw`, `s_scaled`) grow monotonically with the position and keep their capacity;
* dropped at session end; no global, no `static`, no `unsafe`, no thread synchronization;
* two concurrent sessions own two independent workspaces and can interleave freely (the decode path itself is single-threaded — unchanged).

New in `nova-tensor`: **`RmsNormScratch`** + **`dispatch_rms_norm_into`** (in `dispatch.rs`, re-exported from `nova-tensor`). The existing `dispatch_rms_norm` is untouched and still serves all prefill/one-shot callers; the decode path uses the `_into` variant, whose arithmetic sequence (scalar row-statistics loop → `Mul` by scale broadcast → `Div` by denominator broadcast, same order, same kernels, same tier selection) is identical — only the two broadcast vectors are reused instead of freshly allocated, and the final result is moved (not copied) into the caller's buffer.

## 5. Buffer Mapping (target → file → lifetime)

| Buffer | File | Lifetime | Reuse rule |
|---|---|---|---|
| `h_a` (residual chain, in-place) | real_generate.rs | token-scope, 28 layers | fully rewritten each layer boundary; in-place Add |
| `hn`, `hn2`, `h_f` | real_generate.rs ← dispatch_rms_norm_into | layer-scope | zeroed + fully written per use |
| `q`, `k`, `v` | real_generate.rs ← gemm_f32_into | layer-scope | zeroed + fully written by GEMM |
| `q_rope`, `k_rope` | real_generate.rs | layer-scope | zeroed + copy per head |
| `rope_angles`, `rope_cos`, `rope_sin` | scratch.rs, filled once per position | position-scope | recomputed per position (pure function — same values as before) |
| `rotate_half` | real_forward.rs `rope_rotate_half_into` | head-scope | zeroed + fully written per head |
| `attn_out` | real_generate.rs | layer-scope | zeroed + fully written per head assembly |
| `qh`, `kh`, `vh` | real_generate.rs `gather_current_head_into` | head-scope | zeroed + element-wise rebuilt |
| `kh_t` | real_generate.rs `transpose_f32_into` | head-scope | zeroed + blocked transpose |
| `s_raw`, `s_scaled`, `a_head` | real_generate.rs | head-scope | zeroed + fully written |
| `gate`, `up`, `down` | real_generate.rs ← gemm_f32_into | FFN-scope | zeroed + fully written |
| `o` | real_generate.rs ← gemm_f32_into | layer-scope | zeroed + fully written |
| RMSNorm broadcasts | nova-tensor `RmsNormScratch` | norm-call-scope | refilled element-wise per call |

Rejected for reuse (kept fresh, deliberately): `p` (softmax kernel output), `z` (SwiGLU kernel output), logits (returned to caller). Routing these through scratch would require editing the softmax/SwiGLU kernels or their call signatures for ~365 tiny allocations of size ≤ `position+1` and 35 KB — cost not justified in this unit; documented as a candidate follow-up (`R-3-B`, not opened).

## 6. Ownership and Lifetime Analysis

Every reused buffer has a **layer-scoped or head-scoped lifetime strictly inside one position**, and every reuse starts with a full overwrite (zeroed `resize` + GEMM output write, or element-wise rebuild). No buffer outlives the position it was written in except the two monotonic context buffers (`kh`/`vh`/`kh_t` grow with `position`, are re-zeroed and re-filled each head each layer, and are dropped at session end). No buffer is aliased across sessions; ownership is a single tree rooted at `generate_real`'s stack frame.

Data-flow proof for the residual chain: `h_a` is read at the norm (immutably borrowed), then mutated by exactly one in-place Add per sub-block (`o`, then `down`). Each Add reads element `i` once and writes element `i` once; no other element is touched; the previous value is never needed again. This is bitwise identical to the previous `h1 = dispatch_arith(h, o, Add)` followed by binding the result — same per-element IEEE `Add`, same operands, same rounding.

## 7. Implementation Details

**New files:** `crates/nova-engine/src/scratch.rs` (`DecodeGeometry`, `DecodeScratch`, `zero_to_len`, `capacity_elements`/`capacity_bytes`, 3 unit tests).

**Changed (R-3-A):** `crates/nova-engine/src/lib.rs` (`pub mod scratch;`) · `crates/nova-engine/src/real_generate.rs` (scratch threading; `step_position` rewritten; `gather_current_head` → `gather_current_head_into`; `transpose_f32` → `transpose_f32_into`; new `gemm_f32_into`; bias adds in-place; RoPE angles hoisted per position; per-head scratch attention; unused imports dropped) · `crates/nova-engine/src/real_forward.rs` (new `rope_rotate_half_into`; removed unused `broadcast_add_bias_row`) · `crates/nova-tensor/src/dispatch.rs` (new `RmsNormScratch` + `dispatch_rms_norm_into`) · `crates/nova-tensor/src/lib.rs` (re-export).

**Unchanged by design:** all GEMM/GEMV kernels, SIMD dispatch, KV cache/paging/COW/LRU, `forward` (prefill path — t>1, untouched), `forward_scalar_reference` (the bitwise anchor), RMSNorm arithmetic, SwiGLU, RoPE formula, sampler, `.nvm` format, tokenizer, CRC/FNV loader, `NOVA-1/` weights, ADRs, specs, `Cargo.toml`/`Cargo.lock`, `STATE.md` (until §15 record), Phase gates.

**Deleted by this unit:** `broadcast_add_bias_row` — no call sites remained (prefill used an inline variant; decode used it). Its behavior is preserved inline in the decode path and was already duplicated inline in prefill; the test-reference counterpart `add_bias_rows_scalar` is untouched.

## 8. Allocation Results

| Claim | Status |
|---|---|
| ≈7,450 → ≈480 allocations per decode token | **STATIC ESTIMATE — NOT VERIFIED** (no allocator instrumentation was added; adding one would change the system under measurement) |
| Steady-state buffer capacity is monotonic and plateaued | **VERIFIED** by unit tests (`zero_to_len_overwrites_and_keeps_capacity`; `for_geometry_reserves_and_capacity_bytes_is_monotonic`) |
| Workspace memory cost | **VERIFIED by construction** (capacities reserved at creation; see §9 arithmetic) |
| Remaining fresh allocations per token | ≈ 480 (softmax outputs 336 + SwiGLU outputs 28 + RMSNorm internals 114 + logits 1 + small moves) — **estimate** |

## 9. Memory Usage Results

Workspace fixed footprint for Qwen2.5-1.5B geometry (hidden 1536, kv 256, ffn 8960, head_dim 128): ≈ **145 KB** reserved at creation, plus context growth for `kh`/`vh`/`kh_t` (≈ 1.5 KB per position, monotonic, released at session end — e.g. ≈ 50 MB at a 32k-token horizon, which this host never approaches). That is **~0.002% of the model's 6.5 GB residency** — effectively free; it replaces thousands of transient allocations per token.

Measured RSS (this session, full EN+AR probe incl. tokenizer & model load):

| Phase | R-2 build (this session) | R-3-A build (this session) |
|---|---|---|
| Before load | 2.80–2.99 MB | 2.80 MB |
| After load | 6.85 GB | **6.50–6.52 GB** (run-to-run variance; **not attributed**) |
| Peak during generation (probe) | 6.84–7.18 GB | **7.02 GB** |
| Steady after probe | ≈ 6.4–6.8 GB | ≈ 6.5–7.0 GB |

No memory growth across repeated runs was observed before or after; the workspace is dropped at session end and the cache ledger is emptied by the existing teardown (`resident_bytes_final == 0`). **No RSS reduction is claimed for this unit.**

## 10. Performance Before/After (same host, repeated runs)

| Metric | R-2 (this session, pre-change build) | R-3-A (this session, post-change build) | Note |
|---|---|---|---|
| T=1 forward (dispatched) | 1.5 s (single probe; prior runs 1.4–1.9 s) | 1.8 / 1.9 / 1.9 s | same range — **no claim** |
| T=4 forward | 8.4 s (pre-change) | 7.7 s · 9.9 s · 10.7 s (post-change) | overlapping with R-2's 7.6–10.4 s band — **no claim** |
| T=1 scalar reference | 8.8 s | 9.5 / 9.8 / 10.4 s | reference untouched |
| Model load | 38.5 s | 39.4–45.2 s | unchanged (CRC-dominated) |
| EN token ids | `[785, 6722, 315, 9625, 374, 12095, 13, 151645]` | **identical** | bitwise |
| AR token ids | `[23224, 124291, … 13, 151645]` | **identical** | bitwise |
| top-5 next-token logits (T=4 probe) | [(2701, 14.75656), (4226, 14.170146), (3974, 14.090573), (1196, 14.0020485), (198, 13.837432)] | **identical** | bitwise |
| Wall (full EN+AR probe incl. tokenizer+load) | 5:02 (R-2 era) | 5:31 | both ≈ ±10–15% host noise — **no claim** |
| Suite | 1020/0 | **1023/0** | +3 scratch tests |

**Host noise:** this machine runs with the `powersave` governor (frequency pinned at 3.1 GHz, no turbo headroom); run-to-run variance of ±10–15% is documented in `NOVA_PERFORMANCE_BASELINE.md`. No paired A/B on an idle machine was possible within this session; where numbers overlap, they are reported as noise.

## 11. Numerical Equivalence (this build)

| Check | Result |
|---|---|
| Dispatched vs scalar reference, T=1 | **max abs diff = 0.000000e0** (both runs) |
| Argmax dispatched / reference | 8948 / 8948 — **agreement: true** |
| top-5 next-token ids (T=4) | identical to R-2 (`2701, 4226, 3974, 1196, 198`) |
| EN token ids | byte-identical to R-2 |
| AR token ids | byte-identical to R-2 |
| EN/AR text | `The capital of France is Paris.<|im_end|>` / `عاصمة فرنسا هي باريس.<|im_end|>` |
| KV-cache equivalence suite | green (`incremental_decode_matches_one_shot_bitwise` etc.) |
| Determinism (repeat runs) | ids identical across repeated EN/AR probes this build |
| Bitwise kernel suite | 1023/0 |
| Fixture hashes (id 2) | unchanged (suite green) |

The RoPE rotate-half and in-place residual paths evaluate the same per-element IEEE-754 operations in the same order as the dispatched code they replace; results match to the bit, not merely within tolerance.

## 12. Concurrency and Session Safety

| Requirement | Evidence |
|---|---|
| Independent workspaces per session | `DecodeScratch` is an ordinary owned value created inside `run()`; two `generate_real` calls own two independent workspaces — never shared, never aliased |
| No global mutable workspace | no `static`/`thread_local` introduced anywhere (`grep` clean) |
| No central mutex | none added; the decode path remains single-threaded as R-2 left it |
| Lifecycle: create → prefill → decode → drop → recreate | exercised by every `generate_real` call in the suite (prefix-fingerprint tests, full-chain tests, EN/AR probes) — all green |
| No cross-session leakage | every buffer is zeroed/resized and fully overwritten per position; the probe's identical ids across runs (this build vs R-2 build) confirm no stale-state influence |
| No allocator growth across runs | repeated probes show stable peak RSS (±5%), zero drift |
| Thread-pool interplay | none — scratch is per-session and never touches the pool |

## 13. Full Test Suite

`cargo test --offline --workspace` → **1023 passed, 0 failed** (1020 baseline + 3 new unit tests in `crates/nova-engine/src/scratch.rs`: geometry reserve/capacity monotonicity, `zero_to_len` capacity retention and full overwrite, fresh-workspace zero-capacity). No previously green test was skipped, weakened or reordered. The boundary test (`unsafe` confined to `sse2.rs`/`avx2.rs`) is green; `nova-core` 10/10; `nova-engine` suite green including KV-cache bitwise equivalence and greedy determinism.

## 14. Known Limitations

1. **Allocation counts are static estimates, not instrumented** (§8) — deliberately; no counting allocator was added in this unit. The exact residual number may differ; sign of the effect does not.
2. **Kept fresh by design:** per-head softmax outputs (~336/token), SwiGLU outputs (28/token), RMSNorm internals (2 × 56/token), logits (1/token, returned). Removing them requires kernel/dispatch signature work beyond this unit's risk budget (tracked as future `R-3-B` candidate, not opened).
3. **No wall-clock or RSS improvement is claimed.** GEMM weight streaming dominates decode time; the allocation reduction is hygiene, not speed. Anyone reading this report must not quote it as a performance gain.
4. **Prefill (`RealModel::forward`, t>1) is untouched** — it still allocates its transient tensors per call. Same reuse pattern would apply (`t×head_dim` buffers) but doubles the test surface; deferred explicitly.
5. **`kh`/`vh`/`kh_t` grow monotonically with context length** (≈1.5 KB/position) — released at session end; a 32k-token session would hold ≈50 MB of scratch — bounded and documented, acceptable on this host.
6. **The remaining variance in load RSS and T=4 time across runs is host noise** (powersave governor), not attributable to this unit.
7. Session sharing across threads remains unsupported by the engine design; if/when multi-session parallel decode lands, workspaces remain per-session and safe, but the engine's single-threaded dispatch would need a separate design review.

## 15. Git Integrity

HEAD `4e1ee90` unchanged; no commits; no branches; no history changes. Working tree carries the pre-existing integration/audit/R-1/R-2/R-3 artifacts plus **this unit's** additions/changes only:

`crates/nova-engine/src/scratch.rs` (new) · `crates/nova-engine/src/lib.rs` · `crates/nova-engine/src/real_generate.rs` · `crates/nova-engine/src/real_forward.rs` · `crates/nova-tensor/src/dispatch.rs` · `crates/nova-tensor/src/lib.rs` · this report · `NOVA_MODEL_SCALING_STRATEGY.md` · `STATE.md` (append-only record §1.2.6).

`NOVA-1/` untouched (model bytes unchanged, `.gitignore` unchanged); `Cargo.toml`/`Cargo.lock` untouched; no specs, ADRs, phase gates or roadmap files modified. `STATE.md` gains the R-3-A record below in the same change.

## 16. Final Engineering Verdict

**R-3-A is a correct, complete, honest allocation-hygiene unit.** It delivers a reusable per-session decode workspace, removes the dominant per-token allocation population by construction, preserves bit-exact numerics (EN/AR ids identical, `max abs diff = 0.0`, suite 1023/0, KV equivalence intact), and costs ≈145 KB plus context growth. It claims no speedup and no RSS win.

**R-3-A is delivered for review and is NOT accepted.** Acceptance, the phase gates (Phase 7 unaccepted, Phase 8 closed), ADR-0031, and the architecture-id-3 ratification all remain the project lead's calls. R-3-B and every scaling phase in `NOVA_MODEL_SCALING_STRATEGY.md` remain **not started, not authorized**.
