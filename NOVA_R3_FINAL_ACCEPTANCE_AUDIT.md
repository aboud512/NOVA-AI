# NOVA AI — R-3 FINAL ACCEPTANCE AUDIT
**Document ID:** NOVA-R3-FIN-001 · **Date:** 2026-11-18 · **Branch:** `feat/phase1-agent-interface` @ `4e1ee90` · **Reviewer:** independent final review (this session) · **Status:** review completed — **R-3 is NOT accepted by this document; acceptance is the project lead's ruling**
**Scope:** R-3-A (DecodeScratch) · R-3-B (Session Lifecycle) · R-3-B-FIX-001 (RMSNorm in-place) · integration · integrity · numerical correctness · suite · repo.

---

## 1. R-3-A Verification (DecodeScratch)

Verified against source this session, not against reports:

| Check | Evidence | Result |
|---|---|---|
| Created once per session | exactly one site: `real_generate.rs:382` — after cache attach, before the position loop; no other `for_geometry`/`new` call in engine code (unit tests aside) | **VERIFIED** |
| Passed `&mut` through decode loop | `step_position(... scratch: &mut DecodeScratch)`; no global/`thread_local`/`static` (grep clean) | **VERIFIED** |
| Buffers reused across tokens | 51 scratch-field uses in the hot path; `zero_to_len` contract (clear+resize+full overwrite) audited element-by-element — every buffer fully rewritten before read | **VERIFIED** |
| Ownership & drop | ordinary owned value; dropped with `run()` frame on normal or error end; `KvCache::drop` balances the ledger on error | **VERIFIED** |
| No stale-data path | every read is bounded by `len`; every `len` region fully written after each `resize`; sentinel tests (R-3-B) green | **VERIFIED** |
| No unbounded memory growth | buffers monotonic with context only (≈1.55 KB/position), released at session end; probes show stable peak RSS; fixture tests assert growth bounds | **VERIFIED** |
| No `unsafe`/`static mut`/`RefCell` inside scratch | `nova-engine` is `#![forbid(unsafe_code)]`; boundary test green | **VERIFIED** |
| Numerics | EN/AR ids byte-identical; argmax agrees; `max abs diff = 0.0`; shipped `forward_scalar_reference` untouched | **VERIFIED** |

## 2. R-3-B Verification (Session Lifecycle)

| Check | Evidence | Result |
|---|---|---|
| Sequential session isolation | fixture tests (`scratch_lifecycle.rs`: alternating short/long with causality-prefix assertion; `sequential_sessions_do_not_leak_into_each_other`; budget-refusal recovery); real-model EN→AR in one process, ids identical to standalone runs | **VERIFIED** |
| Dirty buffer / sentinel tests | sentinel overwrite tests green (`dirty_out_buffer_is_fully_overwritten`, capacity retention, independence of instances) | **VERIFIED** |
| Session drop | release probes: process peak RSS identical before/after independent session completion; no cross-session accumulation | **VERIFIED (at probe resolution)** |
| Memory stability | peak RSS 6.56–7.02 GB band across all sessions this session; no drift | **VERIFIED (in-band)** |
| Concurrency | `RealModel: !Sync` (`RefCell<PrefixCache>`, real_forward.rs:253) — shared-model concurrent generation is compile-time impossible; dual-model experiment (≈13 GB) exceeds safe host budget and was not run; no concurrent-session feature exists in the engine | **NOT VERIFIED — documented, not claimed** |

## 3. R-3-B-FIX-001 Verification (RMSNorm In-Place Reuse)

| Check | Evidence | Result |
|---|---|---|
| `*out = out_vec` / any temporary Output Vec **removed** | `grep` clean; `dispatch_rms_norm_into` now: broadcasts reused; `scaled` lives in `RmsNormScratch` (capacity 4608 = 3×1536 stable); division written directly into caller's `out` via `dispatch_arith_into` | **VERIFIED** |
| Replacement allocation hidden? (e.g. `clear`+`extend`) | none — capacity **and pointer** stable across repeated calls (Test A); out buffer ownership never leaves the caller | **VERIFIED** |
| `dispatch_arith` ≡ `dispatch_arith_into` | both go through one inner function (`arith_into_inner`): same `select_tier`, same kernels, same error mapping; `dispatch_arith` is a 3-line wrapper over it | **VERIFIED (by construction)** |
| Tier preservation | Auto/ForceScalar bitwise equivalence vs reference (tests); kernels' `_into` twins are the moved bodies, originals remain as wrappers | **VERIFIED** |
| No new `unsafe` | kernels' `unsafe` unchanged and confined to `sse2.rs`/`avx2.rs`; `unsafe_boundary` green | **VERIFIED** |
| RMSNorm mathematics unchanged | eps, scalar row-statistics loop, Mul-then-Div order, refusal codes; bitwise equal to reference across Auto/ForceScalar/wide-value sweep | **VERIFIED** |
| Capacity retained | same-shape stable; growth on demand; shrink keeps capacity; sentinel fully overwritten (Tests B/C/D) | **VERIFIED** |

## 4. Cross-Module Integration

| Item | Verification | Result |
|---|---|---|
| DecodeScratch → RMSNorm buffers | engine passes `&mut scratch.hn/hn2/h_f` + `&mut scratch.rms`; post-fix capacity retained (Test A passes through the same public call) | **PASS** |
| Scratch ↔ GEMM/GEMV | `gemm_f32_into` into scratch; kernels untouched; bitwise suite green | **PASS** |
| R-1 pre-transpose ↔ R-2 SIMD | pre-transposed operands consumed by AVX2 path; max abs diff 0.0; both intact | **PASS** |
| Forward/Decode unchanged in output | EN/AR ids identical to R-2/R-3-A/R-3-B; top-5 identical; determinism across 5+ generation runs | **PASS** |
| Buffers ↔ KV cache | scratch touches pages only via normal reads in `gather_current_head_into`; page COW discipline untouched; KV equivalence suite green | **PASS** |
| Shared unsafe / ownership conflicts | none — scratch is owned by the session; no shared reference escapes | **PASS** |
| Sequential results after full R-3 stack | identical ids and texts (`The capital of France is Paris.<|im_end|>` / Arabic) | **PASS** |

## 5. Numerical Correctness

| Check | Result |
|---|---|
| Dispatched vs scalar reference (T=1), fresh probe | **max abs diff = 0.000000e0** |
| Argmax dispatched / reference | 8948 / 8948 — **agreement true** |
| English token ids | `[785, 6722, 315, 9625, 374, 12095, 13, 151645]` — **byte-identical** to R-2/R-3-A/R-3-B |
| Arabic token ids | `[23224, 124291, …, 13, 151645]` — **byte-identical** |
| top-5 next-token (T=4) | identical (`2701, 4226, 3974, 1196, 198`) |
| KV-cache bitwise equivalence | green (suite) |
| Determinism across repeated generations | identical EN/AR ids every run |
| RMSNorm Auto/Scalar bitwise vs reference | green (`rms_norm_into.rs`, 10 tests) |
| Scalar reference / tolerances / accumulation order / RoPE / SwiGLU / KV semantics | **unchanged** |

## 6. Memory Stability

Fresh probe + generate runs this session: before-load RSS 2.8 MB → after-load 6.37–7.18 GB (run variance) → peak during generation 6.56–7.02 GB → after runs back to baseline (process exit). No monotonic growth across repeated sessions; `kh/vh/kh_t` growth linear and bounded (≈1.55 KB/position); RMSNorm buffers stable (3×1536 elements). **No leak observed in the tested envelope.** RSS attribution of the scratch itself remains below measurement noise (≈145 KB + context growth) — NOT directly measurable, documented.

## 7. Known Limitations

1. Concurrency end-to-end NOT VERIFIED (design-level `!Sync`; no multi-session surface) — R-3 does not provide multi-session inference.
2. Per-token allocation count (≈480, est.) remains a **static estimate**; occupancy verification of reuse is by tests/capacity assertions, never by counters.
3. Prefill path (`forward`, t>1) uses the allocating RMSNorm variant (untouched by design) — R-3 optimised the decode path.
4. Model-level performance effect of FIX-001 is below host noise; unproven and not claimed.
5. R-3-A's deliverable claims were corrected in R-3-B/R-3-B-FIX-001 (buffer-retention wording) — the record now matches the code.
6. `p` (softmax), `z` (SwiGLU), logits remain fresh allocations (documented; not a defect by current design).

## 8. Remaining Defects

| ID | Severity | Status |
|---|---|---|
| DEF-R3B-001 | minor | **CLOSED by R-3-B-FIX-001** (verified in §3 this session) |
| DEF-R3B-002 | hygiene | open by design (full-buffer zeroing); harmless |
| DEF-R3B-003 | documentation | closed (report correction); source doc frozen by R-3-B constraint |
| DEF-R3B-005 | info | pre-existing warnings in older test files; out of scope |
| DEF-R3B-006 | warranty | closed (rms_norm_into tests added) |
| DEF-R3B-004 | test bug | closed (fixed by author) |

**No open defect blocks R-3.**

## 9. Test Suite Results (fresh run, this session)

`cargo test --offline --workspace` → **1039 passed, 0 failed, 0 ignored, 0 not executed.** Matches the last published baseline (1039/0) exactly. No previously green test was skipped or weakened. Boundary tests green; SIMD bitwise suite green; KV-cache equivalence green; lifecycle/session tests green; `rms_norm_into` 10/10.

## 10. Git Integrity

HEAD `4e1ee90` unchanged across all R-3 units; no commits created; no branches changed; history untouched. Every path in the working tree is accounted for: pre-existing integration/audit/R-1/R-2/R-3 artifacts + this unit's additions (reports + two test files + FIX-001 sources) — verified by sha256 fingerprint comparison before and after this review (only `STATE.md` changed in this task — the R-3-FINAL record append). `NOVA-1/`, `Cargo.toml`, `Cargo.lock`, specs, ADRs, roadmap — untouched. `STATE.md` acceptance status unchanged; R-3-A/R-3-B/FIX-001 all remain **delivered, not accepted**.

## 11. Acceptance Recommendation

**Verdict: READY WITH DOCUMENTED LIMITATIONS.**

Rationale: every headline claim of R-3 was re-verified against code and fresh execution; numerics are bit-exact; suite is green; integration is clean; the one defect found (DEF-R3B-001) was fixed and separately verified. The limitations that keep this short of unconditional acceptance are **inherent and documented** (concurrency unsupported by design; allocation counts are estimates; model-level speedup unproven; prefill untouched), not defects of the delivered units.

This document does **not** accept R-3, does not accept R-3-A/R-3-B/R-3-B-FIX-001, and advances no phase gate. Only the project lead can ratify acceptance.
