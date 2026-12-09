# NOVA AI — R-3-B-FIX-001: RMSNORM IN-PLACE BUFFER REUSE
**Document ID:** NOVA-R3BFX001-001 · **Date:** 2026-11-18 · **Branch:** `feat/phase1-agent-interface` @ `4e1ee90` · **Status:** **delivered for review — NOT accepted** (acceptance is the project lead's ruling; R-3-A/R-3-B acceptance unchanged)
**Type:** targeted fix (المحور B) · **Scope:** `dispatch_rms_norm_into` only — write the norm result directly into the caller's `out` buffer; no arithmetic, kernel, tier-selection, kernel-dispatch, or equation changes anywhere.

---

## 1. Executive Summary

DEF-R3B-001 (`*out = out_vec` in `dispatch_rms_norm_into`) is fixed. The function now:

1. keeps the `x * scale` intermediate in `RmsNormScratch` (reused every call),
2. writes the final division **directly into the caller's `out` buffer** via a new tier-dispatched `dispatch_arith_into`,
3. creates **zero temporary `Vec`s** on the hot path (previously: `scaled` + `out_vec`, 2 fresh allocations per norm call),
4. retains `out`'s capacity and pointer across calls; growth happens only when the shape grows.

The arithmetic is untouched by construction: the same kernels (`avx2_*`/`sse2_*`/scalar), the same tier selection, the same error mapping, the same per-element IEEE operations in the same order. The whole-workspace bitwise anchor (`dispatch_rms_norm`, unchanged) still agrees: **dispatched ≡ reference, `max abs diff = 0.0`**, EN/AR ids byte-identical. Suite: **1039/0** (1033 + 6 new stability tests). Microbenchmark (this host, 20k iterations, hidden=1536): 5514 → 3289 ns/call (~1.7×) for the norm itself; **model-level speedup is below noise and is not claimed**.

## 2. Initial Repository Audit

| Check | Result |
|---|---|
| Branch / HEAD | `feat/phase1-agent-interface` / `4e1ee90e15b4b950b00dc8dd2832c8717d5c1d92` |
| Working tree at start | 56 paths (pre-existing integration + audit + R-1/R-2/R-3-A/R-3-B artifacts) — all recorded pre-fix in `$TMPDIR/opencode/fix001_fingerprint_before.txt` |
| `NOVA-1/` / Cargo.toml / Cargo.lock | untouched |
| Files modified by this unit | `crates/nova-tensor/src/{avx2.rs, sse2.rs, dispatch.rs, lib.rs}` · `crates/nova-tensor/tests/rms_norm_into.rs` · this report · `STATE.md` |
| Microbench harness | `$TMPDIR/opencode/fix001_bench` (outside the repository) |
| Production source outside this scope | none changed |

## 3. DEF-R3B-001 Reproduction

Pre-fix source (verbatim, `dispatch_rms_norm_into`):

```rust
let (scaled, mul_tier) = dispatch_arith(x, Some(&scratch.scale_broadcast), ArithOp::Mul, policy)?;
let (out_vec, div_tier) = dispatch_arith(&scaled, Some(&scratch.denom_broadcast), ArithOp::Div, policy)?;
debug_assert_eq!(mul_tier, div_tier);
// Zero-copy move into the caller's buffer.
*out = out_vec;
```

Effects, proven by code reading and by the red→green tests in §7:
- caller's `out` Vec is **dropped** and replaced by a fresh `vec![0.0; n]` allocation from the Div kernel on **every** call;
- `hn`/`hn2`/`h_f` capacities were never retained; caller-side `reserve(hidden)` was discarded each call;
- 2 fresh heap allocations per norm call (112+ per token for 57 calls/token).

## 4. Existing RMSNorm Behaviour (pre-fix)

| Component | Detail |
|---|---|
| Shape | `x: [rows × cols]`, `scale: [cols]`, `eps` = 1e-6 (id 2/3 contract), rows-independent norm |
| Reduction | per-row scalar sum of squares → `(mean + eps).sqrt()` — scalar loop, shared by all tiers (unchanged) |
| Elementwise | `x * scale_broadcast` then `/ denom_broadcast`, served by tier dispatch |
| Tiers | AVX2/SSE2/Scalar; per-element IEEE mul/div (`_mm*_div_ps` / scalar `/`) — no reciprocal approximation anywhere |
| Error handling | `validate_rows` (rows/cols==0 → `DimMismatch`; eps ≤ 0 or NaN → `BadEps`); length mismatch → NOVA6004 |

## 5. In-Place Buffer Design

```
dispatch_rms_norm_into(x, rows, cols, scale, eps, policy, scratch, out)
  1. validate_rows (unchanged)                        — same errors, same codes
  2. fill scratch.denom_broadcast (resize, full pass) — unchanged
  3. fill scratch.scale_broadcast (resize, full pass) — unchanged
  4. scratch.scaled.clear(); scratch.scaled.resize(n)
     dispatch_arith_into(x, scale_broadcast, Mul, policy, &mut scratch.scaled)   — no Vec created
  5. out.clear(); out.resize(n, 0.0)   — keeps existing capacity; full overwrite by Div kernel
     dispatch_arith_into(&scratch.scaled, denom_broadcast, Div, policy, out)     — writes into out
```

`dispatch_arith_into(a, b, op, policy, out)` mirrors `dispatch_arith` exactly:
same `select_tier`, same kernels (now with an out-parameter), same error mapping
(`NOVA6004`), same tier report. `dispatch_arith` itself was refactored to a
thin wrapper over the same inner helper — so the reference path and the new
path cannot diverge.

Kernel-side `_into` variants (`avx2_arith_f32_into`, `sse2_arith_f32_into`)
are the **identical bodies moved, not re-implemented**: the existing functions
now wrap them (`vec![0.0; n]` + call into). The `unsafe` blocks, lane widths,
unaligned `loadu/storeu`, and tail handling are byte-identical to R-2's
verified kernels. The workspace boundary test (`unsafe` confined to
`sse2.rs`/`avx2.rs`) is green. Scalar tier writes through
`scalar_arith_into` with the same elementwise loop.

## 6. Files Changed

| File | Change |
|---|---|
| `crates/nova-tensor/src/avx2.rs` | `avx2_arith_f32_into(a, b, op, out)` added; `avx2_arith_f32` is now a 3-line wrapper over it (body moved, not copied) |
| `crates/nova-tensor/src/sse2.rs` | Same refactor (`sse2_arith_f32_into` + wrapper) |
| `crates/nova-tensor/src/dispatch.rs` | new `arith_into_inner`, `dispatch_arith_into`, `scalar_arith_into`; `dispatch_arith` delegates to the same inner; `RmsNormScratch` gains a `scaled` buffer; `dispatch_rms_norm_into` writes results directly into `out` (no `*out = out_vec`); mismatched `out.len()` returns NOVA6004 uniformly (never panics) |
| `crates/nova-tensor/src/lib.rs` | re-exports `dispatch_arith_into` |
| `crates/nova-tensor/tests/rms_norm_into.rs` | extended: bitwise sweeps (Auto/Scalar/wide values/large-small-shrink shapes), out-capacity & address stability, growth semantics, dirty-buffer, boundary errors vs reference |

## 7. Buffer Capacity Tests (10/10 green)

| Test | Requirement | Result |
|---|---|---|
| `into_variant_is_bitwise_identical_to_reference` | same shape set as reference | **PASS** (to_bits equality, 5 shapes) |
| `into_variant_is_bitwise_identical_over_wide_value_sweep` | ±, near-zero, large, reciprocal ranges | **PASS** |
| `into_variant_is_bitwise_identical_to_reference_forced_scalar` | scalar tier path | **PASS** |
| `broadcast_workspace_keeps_capacity_across_calls` | broadcast capacity constant over 10 calls | **PASS** |
| `out_buffer_capacity_and_address_are_stable_across_calls` (Test A) | capacity & pointer stable over 4 calls, pre-reserved headroom kept | **PASS** (pre-fix: **FAIL** — capacity dropped to exactly `n`) |
| `out_buffer_grows_when_required_and_then_stabilises` (Test B) | growth on demand, then constant | **PASS** |
| `out_buffer_shrinks_in_length_but_keeps_capacity` (Test C) | length shrinks, capacity retained, no stale tail leaking | **PASS** |
| `dirty_out_buffer_is_fully_overwritten` (Test D) | sentinel 1234.5678 everywhere → finite results ≡ reference | **PASS** |
| `invalid_shapes_error_exactly_like_the_reference` (Test E) | rows==0 / eps==0 refused with the same codes as reference | **PASS** |
| `out_buffer_receives_full_result_every_call` | garbage pre-fill fully replaced, repeatable | **PASS** |

Note: the suite previously had 4 RMSNorm tests; it now carries 10. The R-3-B red-flag (buffer swap) is covered by Test A's capacity assertion, which is the direct regression guard for DEF-R3B-001.

## 8. Temporary Allocation Removal Evidence

| Temporary (pre-fix) | Post-fix status |
|---|---|
| `scaled` Vec per call (`dispatch_arith` Mul) | **removed** — lives in `RmsNormScratch`, capacity retained (verified: `scratch.capacity() == 4608` = 3×1536 at hidden=1536) |
| `out_vec` Vec per call (`dispatch_arith` Div) | **removed** — division writes directly into caller's `out` |
| caller's `hn`/`hn2`/`h_f` buffers dropped & re-created per call | **removed** — `out` ownership never leaves the caller; capacity and pointer stable (Test A) |
| capacity drop when caller reserved headroom | **removed** (Test A: pre-reserved 2048 stays 2048) |
| Remaining allocations in RMSNorm per call | **zero** — after first-call warm-up, no heap traffic in this path (proven by §7 tests + the moved-body construction; **not** instrumented — no allocator counters used) |

**Honesty note:** the absolute per-token allocation total remains a static estimate (softmax `p`, SwiGLU `z`, logits are untouched by design); only the RMSNorm path's temporary elimination is claimed, and it is claimed because §5/§7 prove it structurally — not by an allocation counter.

## 9. Numerical Equivalence Results

| Check | Result |
|---|---|
| `_into` vs `dispatch_rms_norm` reference, Auto tier, 5 shapes | bitwise identical (to_bits) |
| `_into` vs reference, ForceScalar tier | bitwise identical |
| `_into` vs reference, wide-value sweep (±, near-zero, large, reciprocals) | bitwise identical |
| Kernel dispatch refactored to into-variants; `dispatch_arith` delegates to the same inner | single code path — cannot diverge |
| AVX2/SSE2 kernels modified? | **not re-implemented** — bodies moved to `_into` twins; originals remain as 3-line wrappers; boundary test green |
| Dispatched vs scalar reference (T=1) | **max abs diff = 0.000000e0** |
| Argmax dispatched / reference | 8948 / 8948 — agreement `true` |
| top-5 next-token ids/logits (T=4) | identical (`2701, 4226, 3974, 1196, 198`) |
| English ids | `[785, 6722, 315, 9625, 374, 12095, 13, 151645]` — **byte-identical** |
| Arabic ids | `[23224, 124291, 124325, 45577, 11071, 124829, 5703, 128420, 27846, 35038, 124392, 13, 151645]` — **byte-identical** |
| KV-cache bitwise equivalence | green (suite) |
| Fixture equivalence | green (suite) |
| Determinism (repeated runs) | identical ids every run |
| Tolerances | unchanged · Scalar reference unchanged · kernels' order unchanged |

## 10. DecodeScratch Integration

Unchanged — by design, no engine edit was needed: `step_position` already passes `&mut scratch.hn`, `&mut scratch.hn2`, `&mut scratch.h_f`, and `&mut scratch.rms`; the only behaviour difference is that the three buffers' capacities now persist across layers/positions/sessions instead of being swapped per call. `DecodeScratch`, `RmsNormScratch`'s public surface, and the engine integration were not modified. Session isolation, sequential-generation equivalence and prefix-fingerprint behaviour are re-verified green in §12.

## 11. Performance Before/After

**Microbenchmark** (this host, 1×1536 hidden, 20,000 iterations, warm):

| Path | ns/call |
|---|---|
| `dispatch_rms_norm` (reference, fresh vectors) | 5514 |
| `dispatch_rms_norm_into` (this fix, reuse) | **3289 (~1.7×)** |

(One host; ±10–15 % run-to-run variance; includes warm-up; no other workload measured. Kernel-level effect only.)

**Model benchmarks** (this host, release build, repeated):

| Metric | Before (R-3-A/R-3-B builds) | After (this fix) | Note |
|---|---|---|---|
| T=1 forward (dispatched) | 1.3–1.9 s | **1.4 s** | no claim — within noise |
| T=4 forward | 6.8–10.7 s | **7.4 s** | no claim — within noise |
| scalar reference T=1 | 8.3–10.4 s | **8.3 s** | reference untouched |
| Model load | 38.5–45 s | **38.8–40.5 s** | CRC-dominated; untouched |
| Wall EN+AR probe | 5:02–5:31 | **4:53** | within ±10 % host noise — **no claim** |
| Peak RSS | 6.84–7.02 GB | **7.02 GB** | **unchanged — no claim** |
| RMSNorm path heap traffic | 2 temporary Vecs per call | **0** (structural) | §8 |
| Model-level time effect | — | **below measurement noise — none claimed** | norm is < 0.01 % of decode time |

## 12. Full Test Suite (fresh run)

`cargo test --offline --workspace` → **1039 passed, 0 failed, 0 ignored** (1033 + 6 new RMSNorm stability tests; the previous 4 RMSNorm tests were extended in place to the stronger contract). Boundary (`unsafe` confined to `sse2.rs`/`avx2.rs`) green. `nova-engine` suite green incl. KV-cache bitwise equivalence, greedy determinism, prefix fingerprinting, session lifecycle; `nova-core` boundary green. No previously green test was skipped, weakened, or removed; no new warnings in the files this unit touched (the `scalar_arith` dead wrapper was removed; `dispatch_arith` unchanged in behaviour).

## 13. Memory Impact

The fix removes two heap round-trips (one fresh `scaled`, one fresh `out_vec`) plus one buffer drop/re-alloc per RMSNorm call (57 calls per token). Expected transient-heap reduction ≈ 2 allocations × 57 ≈ **114 allocations per decode token** on the norm path, and retention of `hn`/`hn2`/`h_f` capacities (3 buffers, stable after first layer). RSS at process scale: **no measurable change (7.02 GB, unchanged)**; allocator same-size-class caching was already hiding part of this; the win is allocator pressure and ownership hygiene, not residency.

## 14. Remaining Limitations

1. Softmax `p`, SwiGLU `z`, sampler logits still return fresh vectors (untouched — explicitly out of scope).
2. `forward` (prefill, t>1) still uses allocating `dispatch_rms_norm` — intentionally unchanged; the reuse pattern exists but its verification burden is separate.
3. No allocator instrumentation anywhere in the project — all allocation counts remain structural/static evidence, not counters.
4. Model-level timing effect is unproven (≈ 0 on this host); only the kernel-level microbench (§11) is measured.
5. AVX-512 remains out (ADR-0027); SSE2 hosts execute the identical `_into` path (same body moved).
6. `dispatch_arith_into` is now public API — documented contract: `out.len() == a.len()`, fully overwritten, tier reported honestly.

## 15. Git Integrity

HEAD `4e1ee90` unchanged; no commits; no branches; no history changes. New/modified files: the four `nova-tensor` source files, the extended test file, this report, `STATE.md`. `NOVA-1/`, `Cargo.toml`, `Cargo.lock`, specs, ADRs, roadmap, `STATE.md` acceptance status, R-3-A/R-3-B reports (all untouched) all intact; all other pre-existing working-tree paths byte-identical (verified by sha256 diff against the pre-fix fingerprint; only the 5 files above differ).

## 16. Final Engineering Verdict

| Task | State | Evidence | Result |
|---|---|---|---|
| DEF-R3B-001 reproduced | PASS | §3 pre-fix source; Test A red→green | confirmed |
| No temporary Output Vec created in hot path | PASS | §5/§8 — body moved to `_into` twins; zero `vec!` calls in the norm path | done |
| Result written directly into caller's `out` | PASS | §5; `dispatch_arith_into`; kernels write into caller slice | done |
| Capacity reused on same-shape calls | PASS | §7 Test A (pointer+capacity stable) | done |
| Growth/shrink semantics correct | PASS | §7 Tests B/C | done |
| No stale data in outputs | PASS | §7 Tests C/D; all elements overwritten (resize+kernel) | done |
| Equations/kernels/order/eps unchanged | PASS | §9; kernel bodies moved verbatim; `dispatch_arith` delegates to same inner | done |
| Bit-exact equivalence | PASS | §9 (to_bits, Auto+Scalar) + model probes (0.0) | done |
| DecodeScratch integration intact | PASS | §10; no engine change required; suite green | done |
| KV-cache & determinism intact | PASS | §9/§12 | done |
| EN/AR token ids identical | PASS | §9 | done |
| Workspace boundary (`unsafe` confinement) | PASS | `unsafe_boundary.rs` green | done |
| Model-level performance claim | NOT VERIFIED (by design) | §11 — effect below noise; none claimed | honest |
| Final suite | PASS | **1039/0**, zero failures | done |
| Allocation counts instrumented | BLOCKED (by constraint) | no allocator counters exist | stated |

**R-3-B-FIX-001 is complete: the RMSNorm path of DecodeScratch no longer creates temporary vectors and writes its result in place, with bit-exact numerics and zero regressions. Delivered for review; not accepted; Phase gates, ADRs and all acceptance decisions remain the project lead's.**
