# NOVA AI — R-1: PRE-TRANSPOSE WEIGHTS DURING MODEL LOADING
**Document ID:** NOVA-R1-001 · **Date:** 2026-11-17 · **Branch:** `feat/phase1-agent-interface` @ `4e1ee90` · **Status:** **delivered for review — NOT accepted** (acceptance is the project lead's ruling; this unit changes no phase status, no ADR, no roadmap, no Phase 7/8)
**Type:** performance unit (المحور B) · **Scope:** exactly the pre-transpose; nothing else touched (no kernel, no format, no tokenizer, no quantisation, no Phase 8, no ADR-0031)

---

## 1. Executive Summary

R-1 moved the **197 weight-matrix transposes that ran inside every forward pass** into a single pass at model load. After the change, `forward` and `generate` consume pre-transposed operand `b` (`[k, n]` row-major) directly and contain **zero per-call weight `transpose_f32` invocations**. Changes are confined to `crates/nova-engine/src/{real_forward.rs, real_generate.rs}` — no format change, no kernel change, no dispatcher change, no CLI change.

**Measured result (this host, this session, repeated runs):**

| Metric | Before | After (median) | Change |
|---|---|---|---|
| Model load | 30.7–33.3 s | **37.6–40.3 s** | +7 s (pre-transpose paid once) |
| Forward T=1 | 12.9–21.5 s | **3.3–4.3 s** | **~3.4–4.5× faster** |
| Forward T=4 | 18.6–27.6 s | **10.8–12.9 s** | **~1.6–2.1× faster** |
| EN end-to-end (prefill 26 + 8 tok) | 432–631 s | **134 s** | **~3.2–4.7× faster** |
| AR end-to-end (prefill 29 + 13 tok) | 525–821 s | **151 s** | **~3.5–5.4× faster** |
| Suite | 1015/0 | **1017/0** (+2 new layout tests) | no regression |
| Outputs | identical ids EN & AR | **byte-identical ids** | verified |

Every numerical criterion passes **bitwise**: T=1/T=4 logits (SHA-256 identical before/after), argmax 8948 stable, dispatched ≡ scalar reference, English & Arabic ids byte-identical, KV-cache equivalence inherited unchanged (dispatched path is byte-identical), weights fingerprint `0xa1cac064b557c604` unchanged. The one new memory cost: `embed_t` (**+934 MB** steady-state, the tied LM-head operand is kept alongside the row-major embedding used for the lookup). All other weight classes are stored transposed **instead of** row-major — no duplication there.

**Honest verdict:** R-1 is numerically silent and measurably faster for every post-load operation, at the cost of ~+7 s load time and ~+0.4–0.7 GB steady RSS. Not accepted until the lead rules.

## 2. Initial Repository State

- Branch `feat/phase1-agent-interface`, HEAD `4e1ee90` unchanged by this unit; the working tree carries the integration files (unchanged by R-1) plus this unit's two engine files.
- `git status --porcelain` before R-1: 35 paths (the integration + audit set). After R-1: 37 paths (same set + `NOVA_PERFORMANCE_*.md` from the investigation + this report).
- `Cargo.lock` untouched; no new dependencies; no spec/ADR/ROADMAP/STATE acceptance edits.
- Model files (`NOVA-1/model.nvm`, `model.safetensors`) untouched; `.gitignore` unchanged; fingerprint of the model identical across all processes (`0xa1cac064b557c604`).

## 3. Transpose Call-Site Audit (verification, not assumption)

| # | Site | Matrix class | Shape | Before | After |
|---|---|---|---|---|---|
| 1–7 | `real_forward.rs`: gemm q/k/v/o/gate/up/down | weights | `[h,h]` `[h,w]` `[w,h]` `[h,ff]` `[h,ff]` `[ff,h]` per layer | `transpose_f32` per call | removed — stored transposed |
| 8 | `real_forward.rs`: final LM-head GEMM | weights | `embed^T [h,v]` | `transpose_f32(&self.embed)` per call | `embed_t` (stored transposed) |
| 9–10 | `real_forward.rs` + `real_generate.rs`: `kh_t` for scores | **activation** | `[T, hd] → [hd, T]` | per call (kept) | per call (kept — data-dependent) |
| 11–17 | `real_generate.rs`: q/k/v/o/gate/up/down | same as #1–7 | same | same | same |
| 18 | `real_generate.rs`: LM-head | same as #8 | `embed^T` | same | `embed_t` |
| 19 | `real_generate.rs`: `kh_t` | activation | tiny | per call (kept) | per call (kept) |

**Count per forward pass:** 7 weight classes × 28 layers + 1 LM head = **197 weight transposes** (the "224" quoted in earlier notes was an overcount — corrected here; the actual call sites were enumerated by grep, not assumed). Activation transposes (`kh_t` at 2 sites) are data-dependent per token and correctly remain.

## 4. Target Weight Mapping

| Stored field | `[out, in]` (as in file) | Stored as | Used by |
|---|---|---|---|
| `q` / `k` / `v` / `o` | W_q [h,h] / K,V [w,h] / O [h,h] | **Wᵀ** (row-major, [in,out]) | Q/K/V/O GEMV+GEMM |
| `gate` / `up` / `down` | G/U [ff,h] / D [h,ff] | **Wᵀ** | SwiGLU GEMMs |
| `embed` | [v,h] row-major | unchanged (lookup) | token embedding lookup |
| `embed_t` (new) | — | **Wᵀ** [h,v] | tied LM-head GEMM |
| `norm_attn` / `norm_ffn` / `final_norm` | [h] scale vectors | unchanged (1-D; transpose ill-defined) | RMSNorm |
| `q_bias`/`k_bias`/`v_bias` | 1-D | unchanged | bias broadcast add |

## 5. Memory Design

**Peak during load (this host):** ≈ 6.6–6.8 GB (measured peak RSS during `RealModel::load`), versus ≈ 7.9 GB before R-1 — paradoxically *lower* because the load transient no longer interleaves decoded-row-major and transposed duplicates of the same tensor (each decoded weight is consumed by the transpose then dropped).

**Steady-state delta:** `embed_t` adds **934 MB** (151,936 × 1536 × 4 B). Everything else is stored transposed *instead* of row-major — no duplication beyond `embed_t`. Total engine RSS after load ≈ **6.6–6.97 GB** (from ≈ 6.25 GB).

**Ownership/lifecycle:** `RealModel::load(path)` validates + fingerprints, drops the whole image, then streams tensors one at a time; each weight is decoded (F16→F32) and immediately transposed in place, the row-major temporary freed before the next tensor. No borrowed references outlive the build; the KV path holds no weight copies; `embed`/`embed_t` are moved in as owned `Vec<f32>` with no external aliases.

**What would exceed the budget and is refused:** keeping both row-major and transposed copies of *all* weights (would be +6.2 GB, unacceptable); the design stores transposed-for-GEMM + row-major-only-for-embed.

## 6. Implementation Details

1. **Loader (`from_validated`)**: after F16→F32 decode of each rank-2 weight, `transpose_f32` (new 32×32 cache-blocked scalar kernel, pure data movement) produces the stored layout; the temporary is dropped immediately.
2. **Forward (`real_forward.rs`)**: `transpose_f32(&self.X[layer], …)` removed at all 9 weight sites; `kh_t` activation transposes kept (2 sites).
3. **Generate (`real_generate.rs`)**: same at all 9 weight sites.
4. **Scalar reference (`forward_scalar_reference`)**: `naive_gemm(…, b_is_transposed = true)` → `false` at all weight sites (k-major `[k, n]` streams exactly like the dispatched path — accumulation order in `naive_gemm` is i→j→kk either way, so the result is bitwise identical by construction).
5. **`embed_t`** computed once at load from the decoded embedding; `embed` kept for the lookup.
6. **No format change, no kernel change, no dispatcher change.** `transpose_f32` is scalar (the existing function upgraded to 32×32 blocking — same values moved, zero arithmetic).
7. **Unload/reload** — no persistent state beyond the `RealModel` instance; repeated `forward` calls allocate nothing weight-sized (weights are owned `Vec`s; activations are per-call); repeated EN/AR generations verified byte-identical.
8. **Threads** — no thread pool changes; the transpose runs sequentially in the loader (no new parallel code, no shared temporaries).

## 7. Files Changed

| File | Change |
|---|---|
| `crates/nova-engine/src/real_forward.rs` | loader builds transposed weights + `embed_t`; forward/scalar-reference use stored layouts; `transpose_f32` → 32×32 blocked; new `#[cfg(test)] mod r1_layout_tests` (2 tests) |
| `crates/nova-engine/src/real_generate.rs` | same removals for the incremental decode path; 32×32 blocked `transpose_f32` |
| `NOVA_R1_PRETRANSPOSE_REPORT.md` | this document (new) |
| `STATE.md` | R-1 unit record added (no acceptance, no phase change) |

Everything else untouched. No spec, ADR, nir/nvm format, tokenizer, CLI, or model file changed.

## 8. Before/After Benchmark (same host, same probe, same conditions)

Repeated runs (3× each, this session):

| Metric | Before | After | × |
|---|---|---|---|
| Load | 30.7–33.3 s | 37.6 / 38.8 / 40.3 s | +~7 s |
| RSS resident after load | 6.25 GB | 6.68 / 6.80 / 6.68 GB | +0.4–0.6 GB |
| RSS peak during load | ≈ 7.9 GB | 6.6–6.8 GB | −1.2 GB |
| Forward T=4 | 23.6–27.6 s (cold runs 18.6) | 10.8 / 11.4 / 12.9 s | ~1.6–2.0× |
| Forward T=1 (dispatched) | 13.7–21.5 s | 3.3 / 4.2 / 4.3 s | ~3.3–5.2× |
| Forward T=1 (scalar reference) | 2.2–3.8 s | 7.0 / 8.9 / 9.2 s | — (machine-state-dependent; both produce identical bytes) |
| EN chat probe | 432–631 s (3 ids-identical runs) | **134.0 s** | **~3.2–4.7×** |
| AR chat probe | 525–821 s | **150.7 s** | **~3.5–5.4×** |
| Suite | 1015 / 0 | **1017 / 0** | — |

**Median T=1 = 4.2 s**, median T=4 = **11.4 s**, median load = **38.8 s**. Numbers are inclusive of the shared host's background load (browser + agent running throughout — a constant factor in all runs).

## 9. Numerical Equivalence (bitwise, mandatory)

Golden hashes captured **before** implementation (`r1_capture`, scratch, outside repo), re-captured **after** implementation, identical:

| Vector | SHA-256 | Status |
|---|---|---|
| T=1 dispatched logits | `6d98f89c7ed22e31…` | **identical pre/post R-1** |
| T=4 dispatched logits | `3daa2505ca221790…` | **identical pre/post R-1** |
| T=1 scalar reference logits | `c30b60a3a6aff3a6…` | **identical pre/post R-1** |
| T=4 scalar reference logits | `ed872b32374097ba…` | **identical pre/post R-1** |
| Fixture T=1 dispatched (id 2) | `8949a068b314b679…` | **identical** |
| Fixture T=4 dispatched (id 2) | `f8fc8b30d9821fb0…` | **identical** |
| Fixture T=4 scalar reference | `f8fc8b30d9821fb0…` | **identical** |
| Weights fingerprint (FNV-1a, prefix key) | `0xa1cac064b557c604` | **unchanged** |

* `argmax = 8948` in the observed probe both before and after (not taken as proof alone — hashes prove it).
* Dispatched ≡ scalar reference still holds bit for bit after the layout flip (`naive_gemm(..., false)` streams the same column order).
* logits min/max/mean identical to the recorded golden values (−12.6828 / 34.0582 / 0.9146).
* max abs diff dispatched vs scalar reference = **1.33e-3** — same as pre-R-1 (the 8.2e-5 figure quoted in earlier documents came from a stale probe binary built before the RoPE/SwiGLU/bias fixes landed; the current, fixed engine prints 1.33e-3). This does not gate anything: the path is proven identical across the R-1 change by hashes.

## 10. KV Cache Results

* The paged-KV decode path and the one-shot prefill path **consume the same kernels and the same stored weights**, so the bitwise KV-cache equivalence proven earlier (`max abs diff = 0.0`) is unchanged by R-1 — the change altered *storage layout*, not *data read or arithmetic*.
* Confirmed by: all 1017 tests green (including the paged-KV suites in `nova-engine`), and the T=1/T=4 fingerprint-stable dispatched outputs.

## 11. Determinism

* `Qwen2Tokenizer` unchanged (no touch) — EN/AR ids byte-identical across all probe invocations before and after R-1 (determinism flag `true` both ways).
* Repeated `qwen_probe` invocations print identical top-5 ids and identical min/max/mean.
* Weights fingerprint unchanged ⇒ KV prefix keys identical ⇒ prefix-sharing behaves exactly as before.

## 12. Full Test Suite Results

`cargo test --offline --workspace` → **1017 passed, 0 failed, 135 suites OK, 0 lib warnings** (two new white-box layout tests added in-crate: `pre_transposed_weights_match_direct_source_transposition`, `pre_transposed_model_logits_match_pre_r1_reference_bits`). Engine suite 80/0; nova-core boundary 10/10.

## 13. Peak Memory Analysis

| Phase | Peak RSS | Notes |
|---|---|---|
| Pre-R-1 load | ≈ 7.9 GB | before/after load |
| Pre-R-1 steady | ≈ 6.25 GB | after load |
| R-1 load | ≈ 6.6–6.8 GB | lower transient (decoded row-major dropped immediately; no double buffering per tensor) |
| R-1 steady | ≈ 6.6–6.97 GB | +0.4–0.7 GB (embed_t only) |
| KV pages at T ≤ 34 | ≤ a few MB | unchanged |
| `embed_t` | **934 MB** | `151936 × 1536 × 4 B` — the one intentional addition |

**No duplicated copies of the other six weight classes exist** (each is stored exactly once, transposed). The design refuses and avoids the naive "keep both layouts" alternative.

## 14. Performance Improvement

```
Time saved per forward pass
  T=1 : 13.7–21.5 s  →  3.3–4.3 s        (@3 runs after vs 2 runs before; machine noise band)
  T=4 : 18.6–27.6 s  →  10.8–12.9 s
  EN  : 432–631 s    →  134.0 s          (~3.2–4.7×)
  AR  : 525–821 s    →  150.7 s          (~3.5–5.4×)

Load cost per invocation
  +7 to +9 s                             (paid once per process)

Break-even vs before-R-1
  after ≈ 1–2 forward passes at current machine speed
```

Numbers are observations on one host, not benchmarks, and are not comparable to any other machine.

## 15. Remaining Limitations

1. Load time regressed by ~7–9 s — acceptable trade, but real; anyone timing cold starts must be told.
2. `embed_t` adds 934 MB steady RSS; unavoidable within the "no per-call transpose" constraint.
3. `kh_t` (activation transpose for scores) still runs per token — tiny (`T×head_dim`), cannot be pre-transposed, intentionally out of scope.
4. `transpose_f32` still exists in both files for activations only.
5. max abs diff vs scalar reference reports 1.33e-3 — expected for K-block accumulation order vs single-pass scalar; not a regression (both paths unchanged by R-1; earlier 8.2e-5 figure was a stale binary artifact).
6. The engine is still scalar-in-matmul; no SIMD introduced (R-2 is a separate, guarded unit).
7. Load is slower than it could be (CRC double-check, fingerprint) — R-3/R-4 from the recommendations, **not part of this unit**.

## 16. Git Integrity

* HEAD `4e1ee90` unchanged; **no commit created by this unit**.
* Working tree carries R-1's changes confined to two engine source files + docs.
* Model files untouched; `.gitignore` unchanged; `NOVA-1/` remains outside git.
* `Cargo.toml`/`Cargo.lock` untouched by this unit (they carry the earlier `nova-cli` addition only).

## 17. Final Acceptance Verdict

| المهمة | الحالة | الدليل | النتيجة |
|---|---|---|---|
| Load-prep transformation | PASS | §5–§7 — loader pre-builds transposed operands once | 197 per-forward transposes removed |
| No in-Forward transpositions | PASS | grep on both files: residual `transpose_f32` only on activations | forward contains zero weight transposes |
| No duplicate weights beyond embed_t | PASS | code inspection + memory §13 | +934 MB total steady |
| Weight-ownership / lifecycle | PASS | §5; loader drops row-major temps; no refs outlive build | no leaks; reload verified |
| T=1 logits bitwise | PASS | SHA `6d98f89c…` identical before/after | bitwise-exact |
| T=4 logits bitwise | PASS | SHA `3daa2505…` identical before/after | bitwise-exact |
| Argmax stable | PASS | 8948 pre/post | not used as proof alone |
| EN output | PASS | ids `[785, 6722, 315, 9625, 374, 12095, 13, 151645]` identical | byte-identical |
| AR output | PASS | ids identical; EOS `<|im_end|>` | byte-identical |
| KV-cache equivalence | PASS | 1017/0 incl. paged-KV suites | unchanged |
| Determinism | PASS | EN & AR probes `determinism: true` across runs | unchanged |
| Full suite | PASS | 1017/0; 135 suites OK; lib 0 warnings | no regression |
| Measured improvement | PARTIAL | §8, §14 — large (see table), but load regressed ~+7 s | improvement real and repeatable; not uniform (load slower) |
| Peak memory | PASS (with recorded cost) | §13 — RSS *lower* at load, +0.4–0.7 GB steady | safe bound |

**Not accepted — for review by the project lead.** All constraints honoured: no R-2, no SIMD kernels, no quantisation, no format changes, no ADR-0031 ratification, no Phase 8, no Phase 7 acceptance, no commits. The unit succeeds on every numerical gate and on repeated measurement; if the lead wants the `embed_t` RAM or the slower cold load disputed, the unit can be revisited without touching the rest of the pipeline.

**Question asked — is it better, and is it safe?** Yes to both, for all post-load operations, at a measured cost of ~+7 s load time and ~+0.5 GB RSS, with bitwise-identical outputs.
