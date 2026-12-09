# NOVA AI — R-4-U2: FNV-1a FOLDED INTO THE CRC32C ZIP-PASS (implementation)
**Document ID:** NOVA-R4U2-IMPL · **Date:** 2026-11-19 · **Branch:** `feat/phase1-agent-interface` @ `4e1ee90` · **Status:** **delivered for review — NOT accepted** (acceptance is the project lead's ruling)
**Scope:** FNV-1a fingerprint computed inside the existing single-pass CRC verification walk. No format, no hash algorithm, no CRC change, no KV-cache change, no Model ID change, no thread pool, no SIMD, no `unsafe`, no commit.

---

## 1. Executive Summary

R-4-U2 folds the FNV-1a-64 weights fingerprint into the single R-4-U1 verification walk: the same per-byte pass that feeds each tensor's CRC-32C hasher now also feeds **one continuous FNV state**. The separate post-verification FNV walk (≈ 4.1–4.7 s) is gone from the load path.

**Verified on the real `NOVA-1/model.nvm` this session:**

| Check | Result |
|---|---|
| Fingerprint through the production load path | **`0xa1cac064b557c604` — bit-identical** to the reference |
| Tensor CRCs | **338/338 match** (probe load OK) |
| Section CRC (WEIGHTS) | `0x67b7c215` — unchanged (R-4-U1 kernel untouched) |
| Suite | **1074/0** (1067 baseline + 7 new tests) |
| EN/AR token ids | **byte-identical** to R-1/R-2/R-3-series |
| KV-cache equivalence | green (suite); determinism green |
| Peak RSS | 6.97 GB (this run) — unchanged band |
| T=1 forward | 1.5–2.2 s (host noise; see §10) |
| Load warm cache (this session) | 30.3 / 30.6 s (background load ≈ 6.7) vs 28.1–31.1 s earlier records — within noise; saving is structural (pass removed), not a validated speed claim at model level |

**Completion verdict: R-4-U2 is complete (functionality + correctness), with performance reported honestly** — the FNV walk is structurally eliminated; the end-to-end load number on this noisy host shows no statistically significant change beyond the removed pass.

## 2. Files changed — and why

| File | Change | Why |
|---|---|---|
| `crates/nova-ir/src/crc32c.rs` | added `RAW_CRC_INIT` (pub), `crc32c_step(state, byte) -> u32` (pub, `#[inline]`), `crc32c_finish(state) -> u32` (pub, `#[inline]`); `crc32c_with` now expressed via `crc32c_step` (byte-identical recurrence, single implementation) | the fused walk needs the raw per-byte CRC step without per-byte function-call overhead; one implementation shared by one-shot, hasher, and the fused walker |
| `crates/nova-ir/src/lib.rs` | re-export `RAW_CRC_INIT`, `crc32c_step`, `crc32c_finish` (next to `crc32c_combine`) | the fused walker lives in `nova-models` |
| `crates/nova-models/src/fused_crc.rs` | Phase 1 rewritten to a single offset-order walk feeding both CRC and a continuous FNV state (`FNV_OFFSET_BASIS`, `FNV_PRIME`); `fused_verify_embedded` now returns `(Vec<u32>, u64)` and carries `debug_assert!(ranges_are_offset_monotone(ranges))`; `ranges_are_offset_monotone` added and re-exported; 4 unit tests added (FNV == reference when monotone, gap exclusion, state continuity, gate) | this is the fold; the CRC machinery is byte-identical |
| `crates/nova-models/src/lib.rs` | module re-exports extended (`ranges_are_offset_monotone`) | visibility |
| `crates/nova-models/src/nvm.rs` | `ModelInventory` gains `weights_fnv: Option<u64>`; `from_bytes` gates the fold on `ranges_are_offset_monotone` (unsorted directory → legacy path, acceptance unchanged); returns the tuple; stores `weights_fnv` into the inventory (`None` on legacy) | fold decision lives with the walk; value travels with the inventory, zero copies |
| `crates/nova-engine/src/real_forward.rs` | both fingerprint call sites: `inventory.weights_fnv.unwrap_or_else(|| crate::weights_fingerprint(&inventory, &bytes))` | fallback to the standalone pass is preserved verbatim (required for unsorted-directory containers); engine otherwise untouched |

Total: 6 source files; **no other file changed**; `Cargo.toml`/`Cargo.lock`/`.nvm`/specs/ADRs/`NOVA-1/` untouched; `STATE.md` gains the §1.2.13 record.

## 3. The folded path — how it works

```
from_bytes(file)
  → partition_sections                     (as before)
  → scan_embedded_ranges                   (bounds-only directory scan, as before)
  → ranges_are_walkable                    (as before — disjoint, covered)
  → ranges_are_offset_monotone  ◄── NEW precondition (directory order == file-offset order)
  → fused_verify_embedded:      ONE walk over all tensor payload bytes, in file-offset order:
       for each byte:
           crc  = crc32c_step(crc, byte)        (per-tensor state, raw)
           fnv  = fnv ^ byte; fnv *= FNV_PRIME  (ONE continuous state)
       per-tensor CRC = !crc                    (directory order results)
       section CRCs = fold of segment CRCs via crc32c_combine (unchanged)
  → inventory.weights_fnv = Some(fnv)
  ... load(): fingerprint = inventory.weights_fnv            ◄── NO separate pass
               or on any gate failure: fingerprint = weights_fingerprint() (standalone, unchanged)
```

**One pass, 338 CRCs, 1 FNV.** No payload copies, no new buffers (16 bytes of FNV state + the pre-existing hasher state). Gap bytes are never fed to either state. Order of verification stages unchanged (sections compared in table order, then tensor CRCs in directory order, same messages, same `NOVA8004`).

## 4. The directory-order precondition

FNV-1a is sequential. Its value depends on the exact byte order fed. The standalone fingerprint hashes tensor payloads in **directory order**; the fused walk produces **file-offset order**. These are equal iff the directory is offset-monotone — verified programmatically on `model.nvm` (both orders produce `0xa1cac064b557c604`) but **not guaranteed by the format**, so it is a hard gate:

- `ranges_are_offset_monotone`: every consecutive pair of directory entries satisfies `prev.end ≤ next.offset`.
- On failure → `precomputed = None` → `verify_section_checksums` (legacy, verbatim) → `inventory.weights_fnv = None` → engine runs the **standalone fingerprint exactly as before**. The model is **not** rejected — fold failure is a fallback, never a refusal.
- `debug_assert!` inside `fused_verify_embedded` guards the contract for in-crate tests.

## 5. Fallback FNV path

Unchanged byte-for-byte: `weights_fingerprint` still exists, still called when `weights_fnv` is `None`. The unsorted-directory fixture exercises it end-to-end (§6): the model loads, the fingerprint equals the standalone computation exactly, and the two orders do hash differently (the test proves non-vacuity).

## 6. Tensor order / shuffled-directory test results

`u2_fnv_tests::shuffled_directory_order_falls_back_and_keeps_standalone_fingerprint` — a resealed container whose TENSORS directory lists entries reversed:

- `ModelInventory::from_bytes` → accepted (order is not a refusal reason) ✓
- `inventory.weights_fnv.is_none()` — fold correctly refused ✓
- loaded model fingerprint **== standalone fingerprint over the same bytes** ✓
- the two orders do **not** produce the same hash (assertion included — the test cannot pass vacuously) ✓

Also: `folded_fingerprint_matches_standalone_on_fixture` (folded == standalone on the §4 fixture), `fnv_matches_reference_when_directory_order_is_monotone`, `fnv_state_is_continuous_across_tensors`, `gap_bytes_are_not_fed_to_fnv` (gaps excluded, `assert_ne!` vs whole-section hash), `offset_monotone_gate_matches_directory_order`, `corrupted_payload_byte_still_refuses_after_the_fold`.

## 7. CRC and FNV on the real model

| Item | Value |
|---|---|
| sha256 `model.nvm` | `5ec226f0043305f2f840a43b18924ff66da0fedd7963c863b89a55141b8a8dae` — untouched |
| WEIGHTS section CRC | `0x67b7c215` (declared == derived) ✓ |
| Tensor CRCs | 338/338 ✓ (probe loads successfully) |
| Fingerprint (real load path) | **`0xa1cac064b557c604`** ✓ (`u2_fp` scratch probe prints it via `RealModel::fingerprint()`) |
| Model ID (`nova-real-small@{:016x}`) | unchanged by construction ✓ |
| KV-cache / prefix-cache behavior | unchanged (fingerprint bitwise identical ⇒ prefix identity identical) ✓ suite green |
| max abs diff (T=1) | **0.000000e0** ✓ |
| argmax agreement | `true` (8948) ✓ |
| top-5 next-token | identical ✓ |
| EN ids | `[785, 6722, 315, 9625, 374, 12095, 13, 151645]` ✓ byte-identical |
| AR ids | identical ✓ byte-identical |

## 8. Integration and KV-cache results

Suite: **1074/0** (1067 baseline + 7 new: 3 engine `u2_fnv_tests`, 4 `fused_crc` tests). Includes: KV-cache bitwise equivalence suite, greedy determinism, prefix-fingerprint suite (fingerprint stability across rebuilds — still valid since the fold output == standalone output), gate suite, RMSNorm-in-place tests, all R-1/R-2/R-3/R-4 suites — no regressions, no weakened tests.

## 9. Performance before/after (this host; background load ≈ 5–7 during runs)

| Measurement | R-4-U1 era | R-4-U2 (this session) |
|---|---|---|
| FNV walk | 4.1–4.7 s (separate) | **0 s — eliminated** (fused) |
| Fused verification walk (CRC+FNV) | ≈ 9.1 s (CRC only) | ≈ 9.3 s (CRC + FNV, one pass) |
| Integrity total | ≈ 13.2–13.8 s | **≈ 9.3 s** |
| Model load (warm, n=2 + earlier n≥5) | 28.1–31.1 s typical | 30.3 / 30.6 s this session (load avg 6.7) |
| T=1 forward | 1.3–1.5 s | 1.5–2.2 s |
| Peak RSS | 6.4–7.2 GB | **6.97 GB** — unchanged band |
| Wall EN+AR probe | 5:02–5:38 | 5:08 — unchanged band |

**Honest statement:** the standalone FNV pass is structurally removed; end-to-end load shows no separately measurable win on this heavily loaded host (run-to-run noise ±10–20 %). The expected saving is ≈ 3.5–4.5 s per load — derived from measured components (unchanged this session), **not** from a controlled A/B on an idle machine. No model-level speed claim is made.

Environment note: load average 5–7 (KDE desktop + user) during all post-change runs; page cache warm; cold load unmeasurable without root (refused by policy). All numbers are single-host, never published.

## 10. Memory

+16 bytes of FNV state inside the existing walk; zero allocations added; no payload copies; the pass-A image drop discipline unchanged; peak RSS 6.97 GB this probe (identical band to R-3/R-4). No growth across repeated probes.

## 11. Remaining limitations / open issues

1. **Order precondition gates the fold** — future containers whose tensor directory is not offset-monotone will always take the standalone path; they remain fully supported (all current models satisfy the precondition).
2. **`load()` timing claims not measurable here** (host noise); components measured instead — say so plainly.
3. **Model-level speed unproven** — the saving exists structurally (one removed pass); not observed as a distinct benchmark on this host.
4. **Legacy-fallback fixture for FNV** exercised at fixture level (`u2_fnv_tests`) — the *real model fallback* is untested (no real-model fallback fixture exists); the fallback's fingerprint path is the untouched standalone function.
5. FNV fold happens before CRC failures are reported (computed then discarded on refusal) — no behavioral effect; documented.
6. R-4-U3 (hardware CRC32C) remains unauthorized (unsafe policy decision needed). Phase 7 unaccepted; Phase 8 closed; ADR-0031 unratified; acceptance = project lead.

## 12. Final verdict

**R-4-U2 is complete** (fold implemented and verified), with the honest performance note above: the FNV traversal is eliminated from the load path by construction — measured −4.1–4.7 s of walk work — and no end-to-end load improvement beyond noise is claimed on this host. **Delivered for review; not accepted.**
