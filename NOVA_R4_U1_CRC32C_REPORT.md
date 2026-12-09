# NOVA AI — R-4-U1: SINGLE-PASS CRC32C VERIFICATION
**Document ID:** NOVA-R4U1-001 · **Date:** 2026-11-18 · **Branch:** `feat/phase1-agent-interface` @ `4e1ee90` · **Status:** **delivered for review — NOT accepted** (R-4 acceptance is the project lead's ruling)
**Type:** verification-path optimization · **Scope:** NVM reader CRC verification only — no format, no hash semantics, no tolerance, no kernel, no loader policy change. **No check removed; no check weakened; no file accepted that was refused before; no file refused that was accepted before.**

---

## 1. Executive Summary

R-4-U1 replaces the two independent byte-walks of the embedded-weights payload (mandatory section CRC + per-tensor CRCs) with **one walk**: a single pass feeds every embedded-tensor hasher, the tensor CRCs are combined with exact GF(2) algebra (`l(B)^⌈len2⌉` combine, `crc32c_combine`) to derive each mandatory section CRC, and all declared checksums are compared exactly as before. Strategy C is mathematically proven — on the real `NOVA-1/model.nvm`, combining the 338 per-tensor CRCs reproduces the WEIGHTS section CRC **bit-exactly** (`0x67b7c215`), and two-segment and exhaustive-boundary tests confirm the identity generally.

**Measured (this host, repeated runs, warm page cache, background load ≈ 3–4):**

| Metric | Before (R-4 investigation) | After | Note |
|---|---|---|---|
| Section CRC pass | 8.53 s | **0 — eliminated** (derived by combination) | checks preserved |
| Per-tensor CRCs | 8.49 s | **≈ 9.06 s** (one walk, one hasher update per byte) | unchanged count |
| Combine cost | — | **43 ms** (measured on the real 338-segment fold) | negligible |
| Model load (median, 5 runs 29.1–34.5) | **38.2 s** | **≈ 31.1 s** | ≈ 7 s observed; up to ≈ 9 s in clean runs |
| Peak RSS | 6.37–7.18 GB band | **6.41–7.01 GB** | unchanged band |
| EN / AR token ids | byte-identical | **byte-identical** | EN `[785, …, 151645]` · AR identical |
| KV-cache equivalence | green | **green** | suite |
| Suite | 1039/0 | **1051/0** (+4 combine tests, +8 fused-verify tests) | no regression |

All acceptance criteria in §21 PASS. Environment was background-noisy (load average ≈ 3–4 during all measurements — desktop activity); numbers reported are medians with full spread, never a single run.

## 2. Repository Integrity

| Check | Result |
|---|---|
| Branch / HEAD | `feat/phase1-agent-interface` / `4e1ee90e15b4b950b00dc8dd2832c8717d5c1d92` |
| Fingerprints before/after | only the intended files changed: `crates/nova-ir/src/{crc32c.rs, lib.rs}` · `crates/nova-models/src/{lib.rs, nvm.rs, fused_crc.rs}` + reports/STATE |
| `NOVA-1/model.nvm` | **untouched** — sha256 `5ec226f0043305f2f840a43b18924ff66da0fedd7963c863b89a55141b8a8dae` (re-verified this session), mtime Nov 16 |
| Cargo.toml / Cargo.lock | untouched |
| Commits | none |

## 3. NVM CRC Scope Mapping (from the real `model.nvm`)

Dumped with a scratch inspector (`$TMPDIR/opencode/r4u1_inspect`, path-dep on `nova-models`; 17.8 s for its own full verified run — matches the baseline):

| Element | Offset | Size | End | CRC | Coverage |
|---|---:|---:|---:|---:|---|
| META | 256 | 23,218 | 23,474 | 0x548560cc | gap-only section |
| ARCH_DESC | 23,480 | 40 | 23,520 | 0x0b7fac7d | gap-only |
| TENSORS | 23,520 | 34,924 | 58,444 | 0x408f1745 | gap-only |
| **WEIGHTS** | 58,448 | 3,087,428,608 | 3,087,487,056 | **0x67b7c215** | all 338 tensors |

Tensor ranges: 338 tensors, F16, directory order == offset order, **zero gaps, zero overlaps**, union == WEIGHTS exactly (3,087,428,608 B). First payload byte = 58,448 = WEIGHTS start; last tensor end == WEIGHTS end == file EOF.

## 4. WEIGHTS Range Analysis

- WEIGHTS = one contiguous region of `f16` payload bytes; covered exhaustively by the 338 tensors.
- No padding, no gaps, no alignment bytes inside WEIGHTS (flag bit 1 `PAYLOAD_INLINE` set).
- Section CRC is defined over `[58,448, 3,087,487,056)` — exactly the tensor union.

## 5. Tensor Range Analysis

- All 338 payloads: disjoint, sorted, cover WEIGHTS fully (verified by `ranges_are_walkable` at load time on every run).
- Verified directly: computing crc32c over every payload reproduces **338/338 declared checksums** (9.06 s).
- Directory order == offset order in this file; the code does not rely on that (plans sort by offset; CRC comparison order stays directory order).

## 6. Existing CRC Pipeline (baseline, Strategy A — preserved)

`fs::read` → `from_bytes`: header CRC (KBs) → section table → `verify_section_checksums` (CRC over **all mandatory sections**, incl. WEIGHTS 3.08 GB, ~8.53 s) → META/ARCH_DESC parse → `parse_tensor_directory` (per tensor: shape/stride/volume checks + `slice_at` + `crc32c(payload)` ~8.49 s) → overlap check (after CRC) → counts check. FNV-1a separately (load(), out of scope).

## 7. Strategy A — Current Independent Verification (baseline)

Measured on this host (`$TMPDIR/opencode/r4_bench`, exact crate functions): section pass 8.533 s · 8.494 s (two runs, consistent); tensor pass 8.49 s. Total ≈ 17 s, two full byte walks. **Kept verbatim as the fallback path and as the test reference** — unchanged.

## 8. Strategy B — Single Traversal, Multiple CRC States

One walk feeding both the section hasher(s) and each active tensor hasher(s). Analysis (and the brief's own warning): per payload byte the machine performs **two** CRC table updates (one per active state), so total CRC arithmetic ≈ the two-pass total. The memory walk is trimmed but CRC is table/CPU-bound (~360 MB/s), not bandwidth-bound → **no measurable win expected, possibly slightly worse**. Rejected.

## 9. Strategy C — CRC32C Combination (implemented)

Identity (for the reflected Castagnoli CRC, polynomial `0x82F63B78`, init `0xFFFF_FFFF`, final XOR `0xFFFF_FFFF`):

```
crc32c(A || B) == L^|B|( crc32c(A) ) ^ crc32c(B)
```
where `L(s) = (s >> 8) ^ TABLE[(s & 0xff)]` is the GF(2)-linear zero-byte state map; `L^n` is applied by binary exponentiation of a 32×32 GF(2) bit matrix (column convention; 32 unit-vector transforms build `L`, `gf2_mul`/`gf2_pow` are plain integer ops). No `unsafe`, no SIMD, no external code.

**Verification of the identity before any use:**

- Synthetic buffers: 8 size combinations → all match direct CRC; 4096-byte exhaustive split test (every split point) → all match.
- Zero-length sides: `crc32c(A||∅) == crc32c(A)` and `crc32c(∅||B) == crc32c(B)` ✓.
- Sequential fold of 64 random segments vs direct → match.
- **Real container:** combined fold of the 338 segment CRCs reproduces the declared WEIGHTS CRC `0x67b7c215` exactly (43 ms for the fold); per-tensor CRCs match 338/338 declared values.

Strategy C wins: one walk (≈ 9 s) + 43 ms combine; the section pass disappears entirely.

**Decision: Strategy C, with Strategy A preserved verbatim as fallback + test reference.**

## 10. Selected Design

```
from_bytes(file)
  ├─ header/VERIFY/resident sections unchanged
  ├─ known = partition_sections(...)                       (unchanged)
  ├─ TENSORS bounds scan (bounds-only, no semantics)
  │     ranges walkable? (disjoint, each fully inside one mandatory section, all in file)
  │     ├─ YES → fused_verify_embedded: ONE walk of the mandatory sections
  │     │        Phase 1: per tensor (offset order) — crc32c(payload)         [walk 1]
  │     │        Phase 2: per mandatory section (table order) —
  │     │                 fold gap CRC (one-shot) + tensor CRCs with crc32c_combine
  │     │                 compare with declared → NOVA8004 (section message, table order)
  │     │        → per-tensor CRCs returned in DIRECTORY order
  │     └─ NO  → verify_section_checksums (legacy two-pass, verbatim)
  ├─ META / ARCH_DESC parse (unchanged, after section verification)
  └─ parse_tensor_directory(..., precomputed_crcs)
        per tensor in directory order (same position as before):
          shape/strides/volume checks unchanged (error codes unchanged)
          computed = precomputed[i]  (or slice_at + crc32c when None)
          computed != declared → NOVA8004 (tensor message, same position)
```

Gap bytes are hashed one-shot in Phase 2 (never re-walked); tensor bytes walked exactly once; empty mandatory section hashes to `0x0000_0000` exactly like `crc32c(b"")`; unknown optional sections never read; errors reported in the same order with the same codes and messages.

## 11. Implementation Details

**New:** `crates/nova-models/src/fused_crc.rs` — `scan_embedded_ranges` (bounds-only directory scan), `ranges_are_walkable`, `fused_verify_embedded`, plan-based segment assembly (gap-lead / tensors / gap-trail), unit tests (synthetic container with gaps, 8 tests).

**New:** `nova_ir::crc32c::crc32c_combine` (+ `zero_byte_map`/`gf2_apply`/`gf2_mul`/`gf2_pow`, all safe integer code) — public, documented, unit-tested (4 tests, including exhaustive 4096-byte boundary splits and associativity fold).

**Changed:** `crates/nova-models/src/nvm.rs` — `from_bytes` dispatches fused vs legacy; `parse_tensor_directory` gains `precomputed_crcs: Option<&[u32]>` (the `None` path is byte-for-byte the old code); messages and order unchanged.
**Changed:** `crates/nova-models/src/lib.rs` — `mod fused_crc;` + `pub(crate) use`.
**Changed:** `crates/nova-ir/src/lib.rs` — re-export `crc32c_combine`.

No `unsafe` added anywhere; kernel boundary untouched; `Cargo.toml`/`Cargo.lock` untouched; format, FNV-1a, F16 path, loader memory discipline (pass-A drop) — all untouched.

## 12. CRC Mathematical Verification

| Item | Value / result |
|---|---|
| Direct WEIGHTS CRC (computed this session) | `0x67b7c215` == declared `0x67b7c215` |
| Fold of 338 tensor CRCs → WEIGHTS CRC | **bit-identical** |
| Per-tensor CRCs vs declared | **338 / 338 match** |
| Two-segment fold sanity | match |
| 4096-byte exhaustive boundary splits | match (test) |
| 64 random segment associativity fold | match (test) |
| Empty input | `crc32c(b"") == 0x0000_0000` (unchanged); combine with `len2==0` → `crc1` |
| Final inversion | folded into the combine identity (no double-inversion — verified empirically on the real container) |

## 13. Corruption Tests

| Case | Result |
|---|---|
| Corrupt byte inside tensor payload (fixture) | refused — `NOVA8004` **section** message first, identical to the reference verifier (corruption suite green; `corrupt_tensor_byte_refuses_with_section_message_first`) |
| Corrupt byte inside WEIGHTS gap (synthetic container with gaps) | refused — `NOVA8004`, section message; test green |
| Corrupt META / ARCH_DESC / TENSORS bytes | refused — `NOVA8004` section message (suite: corruption.rs, all green) |
| Tensor CRC fails but section CRC passes (crafted) | refused — `NOVA8004` tensor message at the same directory position (parse-time compare unchanged) |
| Truncated directory / rank 0 / out-of-file range | bounds scan returns `None` → **legacy path verbatim** (same errors as before) — unit-tested |
| Overlapping tensor ranges | `ranges_are_walkable` false → legacy path (same `NOVA8005` overlap code as before; decision gate unit-tested) |
| Foreign payload (tensor outside every mandatory section) | legacy path (unchanged behavior) |
| Existing corruption fixtures (37) | green — they exercise the fused path (fixtures are walkable) and pass |

**Error-code matrix is identical to the pre-change reader.** The one behavioral difference is invisible to any fixture that exists: which *internal* stage computes the CRC first — never which error is emitted or its code or its message.

## 14. Error Code and Priority Verification

Priority is: mandatory sections in table order (fused compare, table order → first mismatch, `NOVA8004` with `section {name:?} checksum mismatch (declared …, computed …)`) → META size cross-reference (`NOVA8005`) → ARCH parse (`NOVA8007`/`NOVA8005`) → tensor CRCs in directory order (`NOVA8004` with `tensor {name:?} payload checksum mismatch …` at the same loop position where the old code compared inline) → overlap check (`NOVA8005`) → counts (`NOVA8006`/`NOVA8005`). **No reordering.** The fallback path inherits the old order trivially.

## 15. Before/After Performance (this host, 5 runs post-change, 3 pre-change)

| Run | Load median | Note |
|---|---|---|
| Pre-change (R-4 investigation, n=3) | 39.0 / 37.0 / 38.2 → **38.2 s** | warm cache |
| Post-change (n=5) | 34.5 / 33.9 / 29.1 / 31.1 / 30.1 → **31.1 s** | warm cache; background load ≈ 3–4 |

CRC-phase isolation (unchanged function, direct calls): two passes 17.0 s → one pass ≈ 9.06 s + combine ≈ 0.04 s. Expected whole-load delta ≈ 8 s; observed ≈ 7.1 s median with ≈ 5 s best-case margin — the residual is allocator/conversion/transpose work (~25 s) and host noise. Both before/after consumed the same page-cache state; nothing else changed in the build between measurements except this unit.

**No publication claim; single host; medians with ranges above.**

## 16. Peak Memory

Unchanged by construction — the fused walk adds 338 small hashers (≈ 338 × 24 B) and no payload buffers; Phase-A/B split still drops the pass-A image before F32 allocation (R-4 investigation §7 discipline kept). Measured RSS after load: 6.41 / 6.56 / 6.70 / 6.79 / 7.01 GB — same band as before (6.37–7.18). Peak during load (`/usr/bin/time -v`): 6.71–7.01 GB — unchanged.

## 17. Full Regression Results (fresh, this session)

`cargo test --offline --workspace` → **1051 passed, 0 failed, 0 ignored** (1039 before this unit + 4 combine tests + 8 fused-verify tests). `nova-models` suite green incl. 37 corruption tests and the roundtrip suite; `nova-ir` green incl. new combine tests; `nova-tensor` (SIMD bitwise) green; `nova-engine` suite green incl. session lifecycle and KV bitwise equivalence; `nova-core` boundary green; `unsafe` confinement tests green. Model load verified: sha256 `5ec226f0…dae` intact, forward T=1 `max abs diff = 0.000000e0`, argmax 8948/8948 agree, top-5 identical, **EN/AR ids byte-identical**, wall EN+AR 5:38 (same band), peak RSS 6.63 GB this run.

## 18. Known Limitations

1. **Fallback path has no end-to-end fixture** (overlapping/straddling tensor fixtures don't exist in the corruption suite); its decision gate is unit-tested, and the fallback itself is the verbatim legacy code — partially verified by inspection, not by fixture; documented honestly.
2. **Error-precedence is identical for all current fixtures** (payload corruption → section-first `NOVA8004`, unchanged); the two internally-different orderings (compute layer of the CRC) are invisible to the tests and to users.
3. **Combine requires the segment lens to match** — enforced by construction (segment lens come from the same directory the walk read); zero-length segments never arise from this reader (tensors carry ≥ 1 byte).
4. **Wall-time improvement is measured but noisy** (background load on this host); medians reported; no other host implied.
5. FNV-1a still walks the payload separately (**R-4-U2, not in this unit**); F16 conversion untouched; hardware CRC32 untouched (R-4-U3, not authorized).
6. The combine math costs ≈ 43 ms and grows O(segments · log len) — irrelevant at 338 segments; at 10⁵ tensors it would still be < 1 s.

## 19. Files Changed

`crates/nova-ir/src/crc32c.rs` (combine + tests) · `crates/nova-ir/src/lib.rs` (re-export) · `crates/nova-models/src/lib.rs` (module) · `crates/nova-models/src/nvm.rs` (dispatch + `precomputed_crcs`) · `crates/nova-models/src/fused_crc.rs` (new) · this report · `NOVA_R4_U1_PERFORMANCE_COMPARISON.md` · `STATE.md`.

## 20. Git Integrity

HEAD `4e1ee90` unchanged; no commits; `NOVA-1/` untouched (sha256 verified after the change); `Cargo.toml`/`Cargo.lock` untouched; `.nvm` format untouched; no ADR, spec, phase-gate or roadmap files modified; documentation policy: R-4 investigation/recommendation reports **not replaced** (this unit adds new reports only).

## 21. Final Engineering Verdict

| # | Requirement | State | Evidence |
|---|---|---|---|
| 1 | CRC scope fully understood & mapped | PASS | §3–5 |
| 2 | Section ↔ tensor CRC relation proven | PASS | §9, §12 — 338/338, bit-exact fold of 0x67b7c215 |
| 3 | Strategy comparison A/B/C documented | PASS | §7–10 |
| 4 | Chosen method mathematically correct | PASS | §12 |
| 5 | Every CRC check preserved | PASS | §10–14 — two passes fused, none removed |
| 6 | Section CRC matches reference on model | PASS | `0x67b7c215` |
| 7 | Tensor CRCs all match reference | PASS | 338/338 |
| 8 | `NOVA8004` preserved | PASS | §13–14; suite green |
| 9 | Refusal order preserved | PASS | §14 |
| 10 | Corruption tests pass | PASS | §13 |
| 11 | Real model loads correctly | PASS | §17 — EN/AR ids identical |
| 12 | Full suite green | PASS | **1051/0** |
| 13 | Performance measured honestly | PASS | §15 with ranges; no single-run claim |
| 14 | RAM within limits | PASS | §16 |
| 15 | Docs complete | PASS | this report + comparison + STATE |

**R-4-U1 delivers the elimination of one full 3.08 GB verification traversal (~8.5 s, ≈ 22 % of load time) with zero numerical, format, policy or integrity-guarantee changes. Delivered for review; NOT accepted. R-4-U2/R-4-U3 remain unopened; ADR-0031 unratified; Phase 7 unaccepted; Phase 8 closed; acceptance belongs to the project lead.**
