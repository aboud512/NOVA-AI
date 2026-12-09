# NOVA AI — R-4-U1-FIX-001: CRC32C FALLBACK PATH — END-TO-END VERIFICATION
**Document ID:** NOVA-R4U1-FIX001 · **Date:** 2026-11-18 · **Branch:** `feat/phase1-agent-interface` @ `4e1ee90` · **Status:** **delivered for review — NOT accepted** (R-4 acceptance is the project lead's ruling)
**Type:** verification unit · **Scope:** prove the CRC32C **fallback** (legacy two-pass) path works end-to-end on tiny, reproducible NVM containers — **zero production changes**; tests + reports only. No CRC algorithm, no loader logic, no format, no error text was touched.

---

## 1. Executive Summary

The fallback path is now proven end-to-end, not by inspection but by execution: **16 purpose-built fixtures** through the production reader (`ModelInventory::from_bytes`) cover every geometry class the fused/combine path cannot serve (overlapping ranges, payloads outside mandatory sections, straddling ranges, out-of-file ranges, malformed metadata) and every contract the old path must preserve (accept/refuse decisions, error codes, message shapes, section-first priority). All 16 pass; the full suite is **1067/0**; the real model loads and generates **byte-identical** output; `model.nvm` is bit-untouched (`5ec226f0…dae`).

Headline: **the fused path accepts what it can prove; everything else is delegated verbatim to the legacy two-pass verifier — and that fallback now has executable proof, not documentation, that it still enforces the pre-optimization integrity contract.**

Two honest observations recorded (§13): (1) with *overlapping declared ranges*, a payload CRC mismatch (`NOVA8004`) correctly fires **before** the overlap check — the old reader behaves identically, and the fixture proves the new reader does too; (2) hand-flip of metadata without resealing correctly yields `NOVA8004` before any semantic check — again identical to the old contract. Strategy selection itself is not externally observable per fixture (by design, outcomes are identical); it is evidenced by the geometry gate unit tests plus the forced-fallback fixtures, honestly marked PARTIALLY VERIFIED for path attribution.

## 2. Initial Repository State

| Check | Result |
|---|---|
| Branch / HEAD | `feat/phase1-agent-interface` / `4e1ee90e15b4b950b00dc8dd2832c8717d5c1d92` |
| Working tree at start | 64 paths (all pre-existing work) |
| R-4-U1 state | implemented (fused CRC), delivered unaccepted; suite at start **1051/0** |
| This unit changes | **no production source** — adds `crates/nova-models/tests/fallback_verification.rs` (16 tests) + this report + `STATE.md` append |
| `NOVA-1/model.nvm` | untouched — sha256 `5ec226f0043305f2f840a43b18924ff66da0fedd7963c863b89a55141b8a8dae` (verified this session) |
| Free memory / disk | 11 GB RAM available · 12 GB disk free · swap 5.9 GB free · load avg ≈ 4.7 (background) during real-model runs |

## 3. Fallback Decision Logic (from the source, not from reports)

`from_bytes` (`nvm.rs`) decides as follows, in order:

```
if !embedded_weights          → precomputed = None        (external-reference containers carry no payload CRCs)
else:
    TENSORS section found?     → else None (legacy)
    slice_at(TENSORS) ok?      → else None (legacy)       (out-of-bounds directory → legacy re-encounters & reports)
    scan_embedded_ranges ok?   → else None (legacy)       (bounds-only scan: rank∈[1,8], every range ≤ file_len)
    ranges_are_walkable ok?    → else None (legacy)       (disjoint; each range fully inside ONE mandatory section)
    fused_verify_embedded ok   → Some(precomputed)        (fussed pass executed)
    else                       → None (legacy)
if precomputed.is_none()       → verify_section_checksums(file, &known)?   (legacy, verbatim)
```

**Fixtures that force fallback by construction** (their geometry fails a gate above):

| Geometry class | Failing gate | Reader outcome |
|---|---|---|
| Overlapping tensor ranges | `ranges_are_walkable` (overlap) | legacy → parse overlap check → **NOVA8005** |
| Payload fully inside an OPTIONAL section (skipped, unverified) | `ranges_are_walkable` (no mandatory coverage) | legacy → CRCs pass → **accepted** |
| Payload straddling two mandatory sections | `ranges_are_walkable` (not in one section) | legacy → CRCs pass → **accepted** |
| Payload range beyond EOF (directory parses, slice bounds fail) | `scan_embedded_ranges` (offset+size > file_len) | legacy → `slice_at` bounds error → **NOVA8003** |
| offset + size overflow (u64) | `scan_embedded_ranges` (checked_add fails) | legacy → `slice_at` checked_add error → **NOVA8006** |
| rank = 0 / rank = 9 (metadata malformed, CRCs resealed) | `scan_embedded_ranges` (rank gate) | legacy → rank check → **NOVA8005** |

**Fixtures that take the fused path** (walkable): A, B, C-entry, G3 (count mismatch), H, I, J, K — their outcomes equal what the legacy path would produce (equivalence is the design; it is executed, not assumed, on these fixtures).

**Selection observability:** the reader performs no probe; outcomes are identical between paths by design. Attribution evidence: the gate unit tests in `fused_crc.rs` (`walkable = false` cases) + forced-fallback fixtures behaving exactly as the legacy reader (acceptance parity for D/D2, refusal parity elsewhere) — recorded as PARTIALLY VERIFIED for path-by-path attribution, which is unreachable without a production observability hook the task forbids adding.

## 4. NVM Fixture Design

Tiny, self-contained containers built by `build_tiny_container` in the new test file — exact `.nvm` wire format: header (magic/major/minor/flags/endianness/toolchain/`ARCH_DESC`/META cross-refs/section_count/header CRC32C) → 40-byte section table → 8-aligned section payloads; every CRC sealed at build time; payload bytes deterministic; ~350-byte files.

Fixture tensors are three F32 tensors (`t.a` [8], `t.b` [2×8], `t.c` [4×4]) — shape/stride/volume/size/CRC/name rules from the format spec are honored (row-major strides, `size = volume × 4`, printable unique names, `layout 0`). `ARCH_DESC` is spec-shaped with zeroed padding; `META` content is unconstrained by the reader.

## 5. Contiguous Range Results (Fixture A)

`contiguous_tensors_accept` — accepted; `inventory.tensors.len() == 3`; **every declared checksum equals direct `crc32c` of the file-sliced payload** (asserted per tensor). Strategy: fused (walkable by construction). Status: **PASS**.

## 6. Permitted Gap Results (Fixture B)

`gap_in_weights_accept` — WEIGHTS = `[t.a][24 gap bytes of 0xA5][t.b][t.c]`; tensors disjoint, union ≠ section, gaps covered only by section CRC — still walkable (gaps are permitted segments). Accepted; CRCs match direct computation. `corrupt_gap_byte_refuses_with_section_code` — one gap byte flipped after sealing → section CRC derived from gap+tensor combine no longer matches declared → **NOVA8004** (section-first message), identical to the reference verifier's behavior. Status: **PASS** ×2.

## 7. Overlap Results (Fixture C)

`overlapping_tensors_fall_back_and_refuse` — `t.b`'s declared range starts inside `t.a` (offset +8); the fixture **declares t.b's CRC over exactly the bytes the reader will slice** (layout-derived, deterministic): all CRCs pass, the embedded-overlap check fires → **NOVA8005** with message containing "overlap". Route forced to legacy by the geometry gate. Note recorded honestly in §13: with overlapping ranges and an *unpatched* CRC, `NOVA8004` fires first — exactly as the old reader behaves, which is the compatibility point. Status: **PASS**.

## 8. Out-of-Section Results (Fixtures D, D2)

- `tensor_in_optional_section_accepts` — `t.c` lives fully inside `EXTRA` (optional, `OPTIONAL` flag) — unknown optional sections are never read or CRC'd, and the payload is unreachable by the mandatory-section combine, forcing legacy; **accepted** (acceptance parity with the pre-optimization reader). All three declared CRCs equal direct computation.
- `tensor_straddles_mandatory_sections_accepts` — `t.c`'s declared range = the 48 bytes spanning the last 8 bytes of META and all 40 bytes of ARCH_DESC (the fixture's payload *is those bytes* — no circularity); not contained in one section → legacy → **accepted**; CRC equals direct computation. Status: **PASS** ×2.

## 9. Out-of-File Results (Fixture E)

`out_of_file_payload_refuses_safely` — directory declares `t.b` at `file_end + 64` with size 64; bounds scan fails → legacy → mandatory section CRCs still pass (WEIGHTS itself is well-formed), then the directory parse slices the payload and the bounds check fires: **NOVA8003** (`declared range … falls outside the file`). No panic; memory-safe refusal; identical code to the old path. Status: **PASS**.

## 10. Missing Evidence Results (Fixtures D, F, G)

| Fixture | Geometry | Reader decision | Status |
|---|---|---|---|
| D / D2 | no combination evidence (payload outside mandatory coverage) | legacy → accepted (parity) | **PASS** |
| F `offset_size_overflow_refuses` | offset = u64::MAX−7 (aligned), size 64 → checked_add fails | legacy → NOVA8006 | **PASS** |
| G1 `rank_zero_refuses` | rank = 0, TENSORS resealed (honest metadata parse) | legacy → NOVA8005 | **PASS** |
| G2 `rank_nine_refuses` | rank = 9, TENSORS resealed | legacy → NOVA8005 | **PASS** |
| G3 `tensor_count_mismatch_refuses` | header declares one tensor too many, CRCs valid | fused → parse count check → NOVA8005 | **PASS** |
| G4 `truncated_file_refuses` | file ends mid-section | section bounds → NOVA8003 | **PASS** |

## 11. End-to-End Reader Verification

All fixtures executed **through the production reader entry** (`ModelInventory::from_bytes`), never via internal helpers alone. The `#[cfg(test)]` observability constraint was honored by *not adding any probe to production*: path attribution relies on geometry construction + gate unit tests (condition (1)–(3) in §3), and every outcome was recorded from actual reader runs. Fixture count: **16/16 PASS**. The real `.nvm` is untouched by this unit.

## 12. CRC Reference Comparison

| Fixture | Property verified | Result |
|---|---|---|
| A / D / D2 / J | tensor CRCs == direct `crc32c(file[start..end])` | PASS |
| A / B / D / D2 / J | section CRCs == direct `crc32c(file[start..end])` | PASS |
| A / B / H / I / K | full 32-bit compare via `to_bits` semantics of `assert_eq!` | PASS |
| all accepted | `0x67b7c215` WEIGHTS derivation (R-4-U1) untouched by this unit | unchanged |
| combine fold | `combine_is_exact_across_boundary_splits` (4096 exhaustive) + associativity test (64 segments) — nova-ir, green | PASS |

## 13. NOVA8004 Error Compatibility

| Case | Expected contract | Observed | Status |
|---|---|---|---|
| Corrupt WEIGHTS payload byte | section-first `NOVA8004` ("section …") | same, on fused path (H) | PASS |
| Corrupt gap byte (non-tensor) | `NOVA8004` | same (B′) | PASS |
| Corrupt META byte | `NOVA8004` (META first) | same (I) | PASS |
| Overlapping ranges + CRC valid | NOVA8005 overlap (CRC passes first) | same (C) | PASS |
| Overlapping ranges + CRC invalid | `NOVA8004` section-first (old behavior identical) | observed during fixture construction (documented, not an error) | PASS (matches old reader) |
| Metadata flipped, no reseal | `NOVA8004` before semantic checks | observed (RANK fixture first draft) | PASS (matches old reader) |
| Metadata valid, count mismatch | `NOVA8005` | same (G3) | PASS |
| Rank 0 / rank 9 (resealed) | `NOVA8005` | same (G1/G2) | PASS |
| Truncation / out-of-file / overflow | `NOVA8003` / `NOVA8003` / `NOVA8006` | same (G4/E/F) | PASS |
| `NOVA8004` message shape | `section {name:?} checksum mismatch (declared …, computed …)` / `tensor {name:?} payload checksum mismatch …` | unchanged strings; order: section table order, then directory order | PASS |

**Priority preserved everywhere a fixture reaches comparison.** The fused path reports the section error before the tensor compare in all payload-corruption fixtures (H, B′) — byte-identical to the reference two-pass verifier. No tensor error eclipsing a section error was observed. The only ordering-sensitive fixtures that diverge from older fixture drafts are the ones that proved the fixtures themselves wrong (they had to be built honestly).

## 14. Fallback Safety

| Property | Evidence | Status |
|---|---|---|
| No out-of-bounds read in fallback | scanner/fallback only slice after `checked_add` and file-len checks (`slice_at`); E, F, G4 refuse safely; no panic in any fixture | PASS |
| No integer overflow | offset+size overflow fixture (F) refuses `NOVA8006`; scanner uses `checked_add` | PASS |
| No huge temporary allocation | fixtures are ~350 bytes; no full-file copy created by tests or path | PASS |
| No acceptance of invalid data | C, E, F, G1–G4, H, I all refuse with the contract codes | PASS |
| No rejection of valid data | A, B, D, D2 all accept, including previously-accepted legacy cases | PASS |
| No global/shared state introduced | no production change | PASS |

**No bug found in the fallback logic; nothing was fixed or changed in production.** (The two test bugs encountered during fixture construction — unaligned offsets and undeclared CRC placement — were fixture authoring errors, corrected in the tests only; both corrected fixtures then behaved exactly as the contract demands, which itself re-validated the error pipeline.)

## 15. Full Regression Results (fresh, this session)

`cargo test --offline --workspace` → **1067 passed, 0 failed, 0 ignored** (1039 baseline at R-4-U1 delivery + 4 combine tests + 8 fused tests + 16 fallback fixtures). `nova-models` suite green incl. 37 corruption fixtures and the roundtrip suite; `nova-ir` green incl. combine tests; `nova-tensor` bitwise SIMD suite green; `nova-engine` (KV-cache equivalence, lifecycle, RMSNorm-in-place) green; `nova-core` boundary green; fixture determinism tests green. No previously green test was skipped, weakened or edited.

## 16. Real Model Verification (this session)

| Check | Result |
|---|---|
| sha256 `model.nvm` | `5ec226f0043305f2f840a43b18924ff66da0fedd7963c863b89a55141b8a8dae` — intact |
| Load (this run, background load ≈ 4–5) | **28.1 s** |
| Forward T=1 | 1.3 s · **max abs diff = 0.000000e0** · argmax agreement `true` (8948) |
| Top-5 next-token ids/logits (T=4) | identical (`2701, 4226, 3974, 1196, 198`) |
| English ids | `[785, 6722, 315, 9625, 374, 12095, 13, 151645]` — **byte-identical** |
| Arabic ids | `[23224, 124291, …, 13, 151645]` — **byte-identical** |
| Peak RSS | 7.02 GB (this run); avail memory after: 9.4 GB free, no leak signature |
| WEIGHTS CRC `0x67b7c215` | unchanged (verified in R-4-U1; sections untouched by this unit) |

## 17. Remaining Limitations

1. **Path attribution is PARTIALLY VERIFIED** — which strategy ran per fixture is not externally observable on this reader (no production probe — forbidden); attribution rests on the geometry gate unit tests + forced-fallback fixtures + outcome equivalence. Not a production risk; noted as requested.
2. **No end-to-end fixture covers the exact real-world fallback triggers** on a *valid* Qwen container — none exist: the real model is walkable (fused). The fallback is exercised only by tiny synthetic fixtures — which is the correct scope of this unit.
3. **Rank-0/9 refusal requires resealed TENSORS CRC** to reach the semantic check; without resealing, `NOVA8004` fires (both behaviors match the old reader; both are documented).
4. **Overlapping-range fixture demonstrates CRC-before-overlap priority** — i.e., it is impossible to craft an overlapping fixture that reaches NOVA8005 with a mismatching payload CRC; this is the pre-existing reader contract, not a regression, and the fixture encodes it on purpose.
5. Background noise (load avg 4–5) affected wall-clock runs; no timing claim is made for this unit beyond the observed 28.1 s load (fastest yet, cold/warm mixed).
6. FNV-1a still walks the payload (R-4-U2, not started); hardware CRC32 unchanged (R-4-U3, not authorized); Phase 7 unaccepted; Phase 8 closed; ADR-0031 unratified; **nothing in this unit or R-4-U1 is accepted — that is the lead's ruling.**

## 18. Files Changed

**Added:** `crates/nova-models/tests/fallback_verification.rs` (16 tests, test-only) · this report.
**Appended:** `STATE.md` §1.2.11 (verification record).
**Production source changed by this unit: none.**

## 19. Git Integrity

HEAD `4e1ee90` unchanged; no commits; 64 pre-existing untracked/modified paths byte-identical (sha256 fingerprint diff — only the new test file + this report + `STATE.md` append are new). `NOVA-1/` untouched; `Cargo.toml`/`Cargo.lock` untouched; no specs/ADRs/gates touched; no R-4-U2/U3/R-5 work started.

## 20. Final Engineering Verdict

| Fixture | Strategy | Expected | Actual | Code | Status |
|---|---|---|---|---|---|
| A `contiguous_tensors_accept` | fused | accept | accepted, CRCs ≡ direct | — | **PASS** |
| B `gap_in_weights_accept` / `corrupt_gap_byte_refuses_with_section_code` | fused | accept / NOVA8004 | accepted / NOVA8004 (section-first) | 8004 | **PASS** ×2 |
| C `overlapping_tensors_fall_back_and_refuse` | legacy | NOVA8005 | NOVA8005 ("overlap") | 8005 | **PASS** |
| D `tensor_in_optional_section_accepts` | legacy | accept | accepted | — | **PASS** |
| D2 `tensor_straddles_mandatory_sections_accepts` | legacy | accept | accepted | — | **PASS** |
| E `out_of_file_payload_refuses_safely` | legacy | NOVA8003 | NOVA8003, no panic | 8003 | **PASS** |
| F `offset_size_overflow_refuses` | legacy | NOVA8006 | NOVA8006 | 8006 | **PASS** |
| G1 `rank_zero_refuses` / G2 `rank_nine_refuses` | legacy | NOVA8005 | NOVA8005 | 8005 | **PASS** ×2 |
| G3 `tensor_count_mismatch_refuses` | fused→parse | NOVA8005 | NOVA8005 | 8005 | **PASS** |
| G4 `truncated_file_refuses` | section bounds | NOVA8003 | NOVA8003 | 8003 | **PASS** |
| H `corrupt_tensor_byte_is_section_first_everywhere` | fused | NOVA8004 section-first | NOVA8004 ("section …") | 8004 | **PASS** |
| I `corrupt_meta_byte_refuses` | fused | NOVA8004 META | NOVA8004 ("META") | 8004 | **PASS** |
| J `reference_crcs_match_direct_computation` | all-accept fixtures | CRCs ≡ direct crc32c | equal, all 32 bits | — | **PASS** |
| K `determinism` | both | identical outcomes | identical (incl. corrupt case) | — | **PASS** |

**Verdict: the CRC32C fallback path is verified end-to-end.** Every geometry class that cannot take the fused route now executes the legacy verifier's guarantees with executable proof — same accept/refuse decisions, same codes, same messages, same section-first priority — on tiny reproducible fixtures. R-4-U1's contract holds: checks removed: **zero**; behavior changed vs pre-optimization: **zero**; unverified residual: path attribution (PARTIALLY VERIFIED, unreachable by constraint).

**R-4-U1 remains delivered-not-accepted; acceptance, U2/U3 start orders, Phase 7/8 and ADR-0031 remain the project lead's.**
