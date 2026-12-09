# NOVA AI — R-3-B: SESSION LIFECYCLE & MEMORY REUSE VERIFICATION
**Document ID:** NOVA-R3B-001 · **Date:** 2026-11-18 · **Branch:** `feat/phase1-agent-interface` @ `4e1ee90` · **Status:** **delivered for review — NOT accepted** (R-3-A acceptance and everything else remains the project lead's ruling)
**Type:** verification / stability unit (المحور B, وحدة R-3-B) · **Mode:** audit + tests in test files only. **Zero production-source changes.** Anything found here that is wrong is documented, not silently fixed.

---

## 1. Executive Summary

R-3-B audited `DecodeScratch` (R-3-A) from construction to drop, verified every buffer it reuses, added **10 black-box verification tests** (6 in `crates/nova-engine/tests/scratch_lifecycle.rs`, 4 in `crates/nova-tensor/tests/rms_norm_into.rs`) and measured memory stability across repeated sequential sessions on the real model. Its verdict:

* **The reuse design is sound:** every reused buffer is fully rewritten before read; capacities are monotonic and never shrink; fresh workspaces start empty; independent workspaces never alias; sequential sessions never contaminate each other; a budget-refused session leaves no residue.
* **Numerics are untouched:** EN/AR ids byte-identical to R-2/R-3-A on the release build; `max abs diff = 0.000000e0`; argmax agreement `true`; KV-cache equivalence green; suite **1033/0** (1023 + 10 new).
* **Concurrency is NOT supported today by the engine** — `RealModel` is `!Sync` (`RefCell<PrefixCache>`), so two threads cannot *share* a loaded model; loading the model twice to prove per-session isolation by force would exceed this host's safe memory budget and was not attempted. Per-session ownership itself is verified at the unit level. Classification: **PARTIALLY VERIFIED / NOT VERIFIED (end-to-end)** — see §8.
* **One defect found in R-3-A's new API** (`dispatch_rms_norm_into` moves a freshly allocated vector into `out`, dropping the caller's buffer — the `hn`/`hn2`/`h_f` capacities are **not** retained): an efficiency/hygiene defect with **zero numerical impact** (bitwise identical, suite green). Not fixed here (read-only unit); recorded as DEF-R3B-001 with a proposed remedy for a future authorized unit.
* **Allocation counts remain static estimates, NOT instrumented measurements** — no allocator instrumentation exists in production or was added; §11 records what is and is not verified.

## 2. Repository Integrity

| Check | Result |
|---|---|
| Branch / HEAD | `feat/phase1-agent-interface` / `4e1ee90e15b4b950b00dc8dd2832c8717d5c1d92` |
| Working tree at start | 52 paths |
| Fingerprints before/after | **every pre-existing file byte-identical** re-hashed; the only new paths added by this unit: the two test files (and, at the end, this report + `NOVA_R3B_SCALING_READINESS.md` + `STATE.md` append) |
| Production source changed by R-3-B | **NONE** — verified by sha256 diff of all 52 pre-existing paths |
| Test files added | `crates/nova-engine/tests/scratch_lifecycle.rs` (6 tests) · `crates/nova-tensor/tests/rms_norm_into.rs` (4 tests) |
| `NOVA-1/` / Cargo / ADRs / specs | untouched |
| Commits | none (nothing committed by this unit) |

## 3. DecodeScratch Ownership

Traced end-to-end from `generate_real` → `run` → loop → `step_position(&mut scratch)` → drop:

| Question | Evidence (read from the source) |
|---|---|
| When is the workspace created? | Once per `run()` — line 382 `DecodeScratch::for_geometry(...)` — i.e., **once per generation session**, before the position loop |
| Can it be created more than once per session? | No — exactly one construction site; `for_geometry` is not called anywhere else |
| Are all buffers ready before use? | Yes — all fixed-size buffers are reserved at construction; context buffers (`kh`/`vh`/`kh_t`/`s_raw`/`s_scaled`) grow on first use with zero-filled growth |
| Who owns it? | The caller of `run`'s scope (`generate_real` path): an ordinary owned value, borrowed `&mut` down the stack; dropped when `run` returns (normal end or error via `?`) |
| Lifetimes that escape the session | None — no `&`/`&mut` to any buffer outlives `step_position`; no `Rc`, no `'static`, no `thread_local`, no `unsafe` in any R-3-A file (grep clean) |
| Early-error path | `step_position` propagates `Err`; `run` returns `Err`; `scratch` is dropped with the frame; the KV ledger is balanced by `KvCache::drop` (releases all resident reservations — verified in `nova-runtime/src/kv_cache.rs`), though the explicit `release_sequence`/eviction loop is bypassed on error (pre-existing semantics, documented, not changed) |
| Drop semantics | Frees the buffers' heap; does not (and need not) lower RSS instantly — the allocator retains freed blocks; no workspace may outlive its session (no global registry exists anywhere) |

## 4. Buffer Lifecycle — complete inventory (t=1 decode; every buffer in `DecodeScratch` + `RmsNormScratch`)

| Buffer | Shape (elements) | Fill method | Fully overwritten before read? | Read point | Reuse freq. | Capacity retained? |
|---|---|---|---|---|---|---|
| `h_a` | hidden (1536) | `copy_from_slice(embed row)` then elementwise `+= o` / `+= down` | ✓ token start (full row); each residual is full-pass | every norm + GEMM input | every layer | **yes** |
| `hn` | hidden | `dispatch_rms_norm_into` → `*out = out_vec` (fresh vec, moved in) | values exact; **capacity NOT retained** (DEF-R3B-001) | Q/K/V GEMM | every layer | **no (defect)** |
| `hn2` | hidden | same | same | gate/up GEMM | every layer | **no (defect)** |
| `h_f` | hidden | same | same | LM head | 1/token | **no (defect)** |
| `q` | hidden | `gemm_f32_into` (zero + GEMM) | ✓ | RoPE loop | layer | **yes** |
| `k`, `v` | kv_width (256) | same | ✓ | RoPE / `write_kv` | layer | **yes** |
| `q_rope`, `k_rope` | hidden / kv_width | `zero_to_len` + per-head `copy_from_slice` | ✓ all elements (every head writes its slice; heads×head_dim == width) | attention gather | layer | **yes** |
| `rope_angles` | head_dim/2 | inline fill once per position | ✓ all pairs | cos/sin build; id-2 path direct | position | **yes** |
| `rope_cos`, `rope_sin` | head_dim/2 | inline fill once per position (id-3 only) | ✓ all entries | rotate-half | position | **yes** |
| `rotate_half` | head_dim | `rope_rotate_half_into` (clear+resize; out[i], out[half+i] both written) | ✓ | q_rope/k_rope assembly | head | **yes** |
| `attn_out` | hidden | `zero_to_len` + per-head writes (heads×head_dim == hidden) | ✓ | O projection | layer | **yes** |
| `qh` | head_dim | `gather_current_head_into` (clear+resize; full slice copy) | ✓ | attention GEMM | head | **yes** |
| `kh`, `vh` | (pos+1)×head_dim | same (element-wise over `0..=position`) | ✓ every element in `0..len` | GEMM / `kh_t` | head | **yes** |
| `kh_t` | head_dim×(pos+1) | `transpose_f32_into` (clear+resize; 32×32 blocked write covers all cells) | ✓ | scores GEMM | head | **yes** |
| `s_raw` | pos+1 | `gemm_f32_into` (zero + GEMM m=1) | ✓ | scale+softmax | head | **yes** |
| `s_scaled` | pos+1 | `zero_to_len` + scalar multiply (full pass) | ✓ | softmax | head | **yes** |
| `a_head` | head_dim | `gemm_f32_into` (zero + GEMM) | ✓ | `attn_out` write | head | **yes** |
| `o` | hidden | `gemm_f32_into` | ✓ | residual add | layer | **yes** |
| `gate`, `up` | ffn_width (8960) | `gemm_f32_into` | ✓ | SwiGLU | layer | **yes** |
| `down` | hidden | `gemm_f32_into` | ✓ | residual add | layer | **yes** |
| `rms.denom_broadcast` | rows×cols | `resize` + full element-wise refill (index cursor) | ✓ (`debug_assert_eq!(cursor, x.len())`) | Div kernel | norm call | **yes** |
| `rms.scale_broadcast` | rows×cols | `resize` + `copy_from_slice` per row | ✓ | Mul kernel | norm call | **yes** |

Kept fresh **by design** (out of scope of reuse): `p` (softmax output per head), `z` (SwiGLU output), logits (returned), and (internally) `scaled`/`out_vec` of the RMSNorm path (DEF-R3B-001).

## 5. Dirty Buffer Verification

Explicitly tested:

* `zero_to_len` is followed by a full overwrite at **every** call site (audited one by one against §4). It does `clear()`+`resize(len, 0.0)`, so a shrunk buffer keeps capacity and stale bytes are erased; a grown buffer re-zeros the entire range before the writer fills it.
* The correctness test `context_growth_is_linear_and_bounded` (scratch_lifecycle.rs) originally asserted a stale value surviving shrink/grow — it **failed**, exposing the wrong assertion in the **test**, not in production code; fixed to assert full overwrite. The failure itself is positive evidence that reuse cannot leak previous values through `zero_to_len`.
* `workspaces_are_fully_independent` writes sentinel patterns (`1.0` / `7.0` / `-2.25`) across reuse cycles and after dropping the sibling workspace — A's contents survive untouched.
* `fresh_workspace_starts_empty_and_budget_refusal_changes_nothing` — refused budget → `generate_real` returns `Err`; the following session on the same model produces tokens identical to the control.
* End-to-end dirty-data proof on the real model: **EN and AR outputs after this audit are byte-identical to R-2 and R-3-A** (ids and top-5 logits), despite every buffer being reused — stale reuse would break determinism.
* RMSNorm `_into`: bitwise equality of `_into` vs reference on 1×1536 / 2×256 / 1×8960 / 1×64 shapes, Auto and ForceScalar tiers (`crates/nova-tensor/tests/rms_norm_into.rs`, all green).

**No stale-value path was found anywhere in the reused set.**

## 6. Repeated Generation Results (real Qwen2.5-1.5B, this host, this session)

| Run | Build | Result |
|---|---|---|
| `qwen_models probe` #1 | R-3-A (pre-existing) | T=1 1.5 s · T=4 7.7 s · max diff 0.0 · EN/AR ids identical · argmax agree |
| `qwen_probe` (post-R-3-A build) | R-3-B session | T=1 1.3–1.5 s · T=4 6.8–7.7 s · RSS after load 6.5–6.93 GB · peak 7.01 GB · max diff 0.0 · ids identical |
| `qwen_generate` EN (7 steps) then AR (12 steps), one process | R-3-B session | EN ids `[785, 6722, 315, 9625, 374, 12095, 13, 151645]` ✓ · AR ids identical ✓ · peak RSS 7.02 GB · wall 5:28 · exit 0 |

Deterministic reproduction across ≥ 4 probe/generation cycles across R-3-A and R-3-B sessions — the workspace path cannot perturb greedy decoding.

## 7. Sequential Session Isolation

| Level | Evidence | Result |
|---|---|---|
| Fixture (id 2) — repeated same-config sessions | `sequential_sessions_do_not_leak_into_each_other` + `alternating_short_and_long_sequences_reproduce_exactly` (causality prefix property asserted: short run == prefix of long run) | **VERIFIED** |
| Fixture — budget-refused then normal session | `fresh_workspace_starts_empty_and_budget_refusal_changes_nothing` | **VERIFIED** |
| Fixture — alternating short(2)/long(6) ×2 rounds | identical token ids each | **VERIFIED** |
| Real model — EN session then AR session in one process | ids identical to prior standalone runs (R-2/R-3-A) | **VERIFIED** |
| Real model — repeated identical prompt after another session ran | covered by fixture suite + prefix-fingerprint suite (`prefix_fingerprint.rs` green) | **VERIFIED (fixture)** |

## 8. Concurrent Session Verification

**NOT VERIFIED — and not supported by the current engine.** Precise statement:

* `RealModel` contains `prefix_cache: RefCell<PrefixCache>` (real_forward.rs:253). Therefore `RealModel` is **`!Sync`** — nothing can share one loaded model across threads for concurrent generation; this is a compile-time fact, not a runtime observation.
* True concurrent sessions would require either (a) ≥ 2 independently loaded models — ≈ 2 × 6.5 GB = **≈ 13 GB RSS, unsafe on this 15 GB host with ≈ 9–10 GB available** — not attempted, or (b) an engine-level multi-session design that does not exist (no `Session`/`Worker`/`Pool` abstraction over `generate_real`; per-session KV caches are fine but `&RealModel` sharing is not).
* The **ownership substrate** for future concurrency is verified: independent `DecodeScratch` values never alias (`workspaces_are_fully_independent`), drop of one does not affect the other, and the decode path holds no global/shared mutable state anywhere (`grep` clean for `static`/`thread_local`/`unsafe` in the R-3-A files).
* Classification: **PARTIALLY VERIFIED** (per-session ownership proven in isolation) / **NOT VERIFIED end-to-end** (no concurrent run performed; blocked by type system on shared weights and by memory budget on dual weights).

**No changes were made to enable concurrency** — explicitly out of scope.

## 9. Memory Stability (real model, this session)

| Phase (probe + generate runs) | RSS |
|---|---|
| Before load | 2.76 MB |
| After load (probe) | 6.50–6.93 GB (run-to-run variance) |
| Peak during full EN+AR probe (incl. one generation each) | **7.02 GB** |
| Time-measured peak (`/usr/bin/time -v`) | 7.01 GB |
| After EN session ends, AR session starts (one process) | peak unchanged (7.02 GB) — **no accumulation across sessions** |
| Free + available after runs | ≥ 8.8 GB free / ≥ 10 GB available — no unbounded growth observed |

Memory growth during decode is bounded by `kh`/`vh`/`kh_t`/scores at ≈ **1.55 KB per position** (3 buffers × 128 head_dim × 4 B + 2 score buffers × 4 B). For this probe (≤ 13 positions) ≈ 20 KB. A hypothetical 32k-position session adds ≈ 49 MB — monotonic, linear, released at session end, and never exceeding the reservation; growth is a function of context length only, not of layer count (28 layers share each buffer) or head count.

**ZRAM/swap:** this session performed no swap activity (swap accounted separately by `free -h` — stable across runs, no exhaustion; zram unchanged; disk 96 % full but untouched — no large files written).

## 10. Workspace Capacity Analysis

Arithmetic (f32 ×4 B), verified against code:

| Part | Elements | Bytes |
|---|---|---|
| Fixture geometry (hidden 64 · layers 4 · head_dim 16 · ffn 256) | ≈ 1,256 | ≈ **4.9 KB** |
| Qwen geometry reserved at construction (hidden 1536 · kv 256 · ffn 8960 · head_dim 128) | ≈ 37,160 | ≈ **145 KB** |
| Context growth (kh+vh+kh_t+s_raw+s_scaled) | ≈ 386/position | ≈ **1.55 KB/position** |
| 32k-context theoretical ceiling (not run on this host) | ≈ 12.6 MB | ≤ ≈ **50 MB** |

Unit tests verify: monotonic capacity under shrink/grow cycles; capacity retention after shrink (`zero_to_len_overwrites_and_keeps_capacity`); growth bounds for the context buffers (`context_growth_is_linear_and_bounded`); independence of instances (`workspaces_are_fully_independent`); zero-capacity fresh workspace; geometry-hint reservation. **Measured via `capacity_elements()`/`capacity_bytes()` assertions — no direct RSS attribution to the workspace is claimed** (it is 0.002 % of model RSS — below measurement noise).

## 11. Allocation Reuse Evidence (and its limits)

| Claim | Status |
|---|---|
| Capacity of scratch buffers is reused across tokens/layers/heads | **VERIFIED** (unit tests; code audit — every `_into` path does `clear()`+`resize()` retaining capacity, or moves a buffer without deallocating) |
| `rms.denom_broadcast` / `rms.scale_broadcast` reused across norm calls | **VERIFIED** (`broadcast_workspace_keeps_capacity_across_calls` — capacity identical across 10 consecutive identical calls) |
| `hn` / `hn2` / `h_f` capacities reused | **REFUTED** — `dispatch_rms_norm_into` does `*out = out_vec`: the caller's buffer is dropped and replaced by a freshly allocated one each call (DEF-R3B-001). Reuse exists only in the broadcast pair |
| "≈480 allocations per token" | **NOT VERIFIED** — static estimate from R-3-A; no allocator instrumentation exists in production (per project constraint) and none was added; the count may be higher (DEF-R3B-001 adds ~2 per norm call — already inside the estimate) or lower (allocator same-size-class caching is invisible to source analysis) |
| Zero allocations per token on scratch buffers | **PARTIALLY VERIFIED** — true for the `gemm_f32_into` / gather / transpose / RoPE / in-place residual paths (buffers retained by construction); **not** true for the RMSNorm `_into` result buffers (DEF-R3B-001) nor for the kept-fresh outputs (`p`, `z`, logits) |
| Lifecycle tests pass on the reused set | **VERIFIED** (10/10 new tests green) |

## 12. Numerical Equivalence (release build, this session)

| Check | Result |
|---|---|
| Dispatched T=1 vs scalar reference | **max abs diff = 0.000000e0** (both probe runs) |
| Argmax dispatched / reference | 8948 / 8948 — agreement `true` |
| English token ids | **byte-identical to R-2 / R-3-A** |
| Arabic token ids | **byte-identical to R-2 / R-3-A** |
| top-5 next-token ids/logits (T=4) | identical (`2701, 4226, 3974, 1196, 198`) |
| EOS handling (fixture suite) | green (`full_chain.rs`, `generate.rs`) |
| Greedy determinism (repeated runs) | identical ids every run |
| Fixture equivalence (id 2) | green (`real_forward.rs`, `forward.rs`, `real_generate.rs`) |
| KV-cache incremental-vs-one-shot bitwise | green (suite) |
| RMSNorm `_into` vs reference | bitwise identical, Auto and ForceScalar tiers (`rms_norm_into`) |
| Scalar reference modified? | **No** |
| Tolerances changed? | **No** |

## 13. KV Cache Results

Unchanged by R-3-A/R-3-B — audited as required: paged 4-token pages, COW-before-first-write on shared pages, LRU eviction, restore-on-prefix-fingerprint (content hash), teardown via `release_sequence` + `evict_lru` + `drop` (ledger zeroed). Suite green (`kv_cache.rs`, `teardown.rs`, `memory_pressure.rs`, `real_generate.rs`, `prefix_fingerprint.rs`). The workspace interacts with pages only through ordinary reads/writes inside `gather_current_head_into`; no page is copied, no page lifetime is altered by scratch; prefix-restore correctness is covered by the prefix-fingerprint suite, green.

## 14. Full Test Suite (fresh run, this session)

`cargo test --offline --workspace` → **1033 passed, 0 failed, 0 ignored** across 141 result lines (1023 before this unit + 6 `scratch_lifecycle` + 4 `rms_norm_into`). `unsafe` boundary test green (`unsafe_boundary.rs`; `unsafe` confined to `sse2.rs`/`avx2.rs`). Boundary modules green (`nova-core/tests/boundary.rs`). No previously green test was skipped, weakened, or edited. Warnings are pre-existing and unchanged (unused imports/variables in older test files — none in the new test files).

## 15. Known Limitations

1. Concurrency end-to-end is NOT VERIFIED (§8); single-host memory budget blocks the dual-model experiment.
2. Allocation counts are estimates, not measurements (§11).
3. `hn`/`hn2`/`h_f` capacities are not retained (DEF-R3B-001); the R-3-A headline wording overstated capacity reuse for those three buffers.
4. Long-context (> ~13 positions) end-to-end on the real model was not exercised (device-scale memory and time; the growth law is verified analytically and on the fixture-scale buffer).
5. The probe's `rss final` (> peak by `/usr/bin/time`) reflects the probe's own accounting point after teardown begins — both figures ≈ 7 GB; no leak; not a regression (same band in every run since R-2).
6. R-3-B adds no capability; it found and documented, it did not fix.

## 16. Unverified Claims (carried forward honestly)

* "≈480 allocations per token" — **NOT VERIFIED** (estimate).
* "Zero heap allocations per token on scratch buffers" — **PARTIALLY VERIFIED** (per §11).
* "No RSS/wall-clock benefit" — **VERIFIED (no benefit measured; attributable cause: GEMM weight streaming dominates decode time)**.
* "≈145 KB workspace + ≈1.55 KB/position" — **VERIFIED by arithmetic + unit tests**; RSS-level attribution **NOT VERIFIED** (below noise floor).
* "Concurrent sessions safe" — **NOT VERIFIED**.
* "No unbounded memory growth" — **VERIFIED within tested envelopes** (repeated probes and fixture suites); beyond-envelope behavior untested.

## 17. Defects Found

| ID | Severity | Location | Description | Numerical impact | Disposition |
|---|---|---|---|---|---|
| DEF-R3B-001 | Minor (efficiency/hygiene) | `nova-tensor/src/dispatch.rs` `dispatch_rms_norm_into` (`*out = out_vec`) | `hn`/`hn2`/`h_f` capacities not retained; caller buffer dropped & swapped per call; broadcast pair **is** reused | **None** (bitwise identical; suite green; probes identical) | Documented. Proposed future remedy: `out.clear(); out.extend_from_slice(&out_vec)` (one 6 KB memcpy per norm call) or a true `dispatch_arith_into`; **not implemented — read-only unit** |
| DEF-R3B-002 | Hygiene (by design) | `scratch.rs::zero_to_len` | `clear()`+`resize(0.0)` re-zeros the *whole* buffer, not just grown tail; stale data eliminated by construction at the cost of redundant memsets (≈ 6 KB per call — negligible) | None | Documented as intended behavior |
| DEF-R3B-003 | Documentation vs implementation | `scratch.rs` module doc ("zero heap allocations per token on these buffers") | Overstated for the RMSNorm `_into` result buffers (per DEF-R3B-001); true for pure GEMM/gather/RoPE/residual paths | None | Corrected in wording of THIS report; the module doc itself remains as R-3-A shipped it — source is frozen in R-3-B |
| DEF-R3B-004 | Test bug (fixed) | `scratch_lifecycle.rs` `context_growth_is_linear_and_bounded` | Initial assertion contradicted `clear()` semantics; fixed before delivery | None | Fixed; kept as evidence of the zeroing contract |
| DEF-R3B-005 | Info | older test files (nova-ir/nova-tensor/…) | pre-existing unused-import/variable warnings | None | Ignored — out of scope |
| DEF-R3B-006 | Warranty gap | coverage of `dispatch_rms_norm_into` | no direct unit coverage existed pre-R-3-B (its contract was only exercised end-to-end) | None (path is bitwise-proven end-to-end anyway) | Closed by new `crates/nova-tensor/tests/rms_norm_into.rs` (4 tests) |

**No correctness defect, no numerical regression, no memory unsafety found.** No production file was modified to make any test pass; the two new test files are additive only.

## 18. Final Engineering Verdict

**DecodeScratch is fit for its current single-session sequential use: correct (bitwise-stable), memory-disciplined (monotonic bounded buffers, no leaks, capacity reuse where designed), and safe (no stale data; no cross-session contamination; no global state). It is NOT yet verified — and not yet designed — for concurrent sessions on one loaded model.**

R-3-A's headline claims survive with three corrections (DEF-R3B-001, DEF-R3B-003, and the allocation-estimate disclaimer). The recommended follow-ups (lead's call, in order): (1) fix `*out = out_vec` → capacity-retaining write (one-line remedy, full suite + probes re-run); (2) then, and only then, consider routing `p`/`z`/logits (the remaining ≈ 365 allocations/token) behind scratch buffers, if the RMSNorm path is proven capacity-retained and RSS shows measurable residency benefit; (3) if multi-session serving is ever in scope: a dedicated concurrency design review (model sharing story, per-session KV, thread-safety proofs) before any code.

**R-3-B verification complete. R-3-A remains delivered-not-accepted. All phase gates and ADRs stand unchanged. No commit was made.**
