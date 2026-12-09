# NOVA AI — R-4: MODEL LOADING OPTIMIZATION RECOMMENDATIONS
**Document ID:** NOVA-R4-REC · **Date:** 2026-11-18 · **Mode:** recommendations only — **nothing implemented; every unit requires the project lead's order**. Evidence: `NOVA_R4_MODEL_LOADING_INVESTIGATION.md` (this date, this host). Nothing here is a published benchmark; all numbers are single-host observations.

Execution principles for any accepted unit: one unit at a time; gates in order; full suite before/after; EN/AR ids byte-identical mandatory; corruptions must refuse with unchanged codes (`NOVA8004` family); peak RSS must not regress; no check removed, weakened or made probabilistic; `NOVA-1/` bytes untouched; the `.nvm` format untouched.

Acceptance conditions for **every** unit below: (i) all `NOVA8004`/`NOVA8001…8010` refusal paths still fire on the corrupt fixtures that fire today; (ii) `cargo test --offline --workspace` green or explicitly compared to the 1039/0 baseline with any delta itemized; (iii) EN/AR token ids byte-identical and `max abs diff = 0.0` re-measured; (iv) median load time re-measured with ≥ 3 runs and reported with min/max, never alone; (v) `STATE.md` record appended, nothing else changed; (vi) no commit without the lead's explicit order.

---

## R-4-U1 (recommended first unit) — Single-pass payload verification (fuse section CRC + tensor CRCs)

**What:** one walk of the payload maintaining the section CRC state and every per-tensor CRC state simultaneously, instead of two sequential walks. Checks, polynomial, comparison values, refusal codes and ordering of mandatory stages are preserved; only the number of byte traversals changes.

**Why first:** ≈ **8.5 s** of the ≈ 38 s median load (≈ 22 %) with **zero numerical change** and the lowest risk among the candidates. All overhead it removes is pure traversal duplication — not verification quality.

**Acceptance criteria:** corruption suite green (every current corrupt fixture still refuses with the same code); roundtrip suite green; suite = 1039/0 or better; fingerprint unchanged (`embed_t` flow unchanged); EN/AR ids identical; load median re-measured (expect ≈ 29–30 s if FNV fold-in is excluded; report the actual); peak RSS unchanged; boundary tests green.

**Tests to write (in the unit, not this investigation):** single-byte payload corruption with section CRC valid and tensor CRC invalid (must refuse, code `NOVA8004`); the reverse; a payload whose directory matches but whose bytes are corrupt in the last tensor (boundary case); repeated load determinism (ids identical).

**Risks:** error-precedence coupling (mitigated — corruption tests check codes only; verify by grep before start); scope creep into changing checks (forbidden; reviewer must reject).

## R-4-U2 — Fold FNV-1a into the single pass (same bytes, same order)

**What:** compute the FNV-1a hasher in the same loop (directory order, exact same byte set and order) instead of a second walk.

**Why:** ≈ **4.2 s** additional saving; the hash value is bitwise identical by construction (same seed, same prime, same input order).

**Acceptance criteria:** fingerprint-stability test on the §4 fixture (recorded independently of any magic constant from this investigation); KV prefix-cache behaviour unchanged (prefix-fingerprint suite green); probes identical; suite green.

**Risks:** silent prefix-cache partition if byte order drifts — anchored by the stability test; must not start before U1 lands (same loop infrastructure).

## R-4-U3 — Hardware CRC32C (SSE4.2 `_mm_crc32_u64/32`) under a new boundary policy

**What:** replace the byte-at-a-time CRC core with the CPU's CRC32 instruction (8 bytes per instruction vs 1).

**Status:** **NOT authorized** — requires a lead ruling on introducing `unsafe` (or an audited SIMD/table kernel) into `nova-ir`, which is currently `#![forbid(unsafe_code)]`, plus boundary-test policy revision. Do not start under any circumstance before that ruling.

**Potential benefit:** ≈ **14–16 s** (CRC passes 17 s → ≈ 1–2 s). The single largest remaining lever after U1+U2.

**Acceptance criteria (if authorized):** CRC known-vectors against the software implementation over the full `model.nvm` byte range (mismatch must be impossible); all corruption tests; boundary suite green under the new policy; suite green; EN/AR ids identical.

## R-4-U4 — SIMD F16→F32 unpack (optional, after U1–U3)

**What:** vectorise the F16→F32 bit decode (normals via exponent rebias + mantissa shift; subnormals/Inf/NaN via masks/fallbacks) — exact decode, never approximate.

**Why later:** ≈ **4–6 s**; contained but carries the usual new-kernel verification burden; deliberately sequenced after the traversal wins.

**Acceptance criteria:** exhaustive 65,536-pattern sweep vs the current decoder (bit equality mandatory, including subnormals/NaN payloads); dtype suite; suite green; EN/AR ids identical.

## R-4-U5 — Parallel verification on 2 physical cores (speculative; separate review)

**What:** split the payload range for tensor CRCs across the two physical cores; join in a fixed order; error attribution per half.

**Why last:** smallest marginal gain per unit risk on 2 cores; changes execution structure; depends on U1 landing first (single fused pass to parallelise).

**Acceptance criteria:** new half-range corruption tests; deterministic acceptance of first-failing error (order must be fixed); timing measured on the idle machine; suite green. **NOT recommended now.**

---

## Summary table

| Unit | Saves (est., unmeasured) | Risk | Pre-req | Lead decision required |
|---|---|---|---|---|
| U1 single-pass verification | ≈ 8.5 s of ≈ 38 s (~22 %) | LOW–MED | none (after lead order) | yes — start order |
| U2 FNV fold-in | ≈ 4.2 s | LOW | U1 | yes |
| U3 hardware CRC32 | ≈ 14–16 s | LOW (but policy) | boundary-policy ruling | **yes — blocking** |
| U4 SIMD F16 unpack | ≈ 4–6 s | MEDIUM (new kernel) | U1–U2 preferred | yes |
| U5 parallel verify | ≈ ≤ 4–8 s | MEDIUM | U1 + machine policy | yes |

**Never approved by this document:** removing any CRC, weakening any check, replacing FNV-1a, F16-resident compute, mmap/`WeightArena` in the decode path, quantization, layer streaming, out-of-core execution. All are separate future units with their own gates; none is R-4.

**Explicitly out of scope here and rejected:** writing the fixes, starting U1 without the lead's order, touching `NOVA-1/`, touching Cargo files, commits, phase acceptance (Phase 7 unaccepted, Phase 8 closed, ADR-0031 unratified).

## Verification anchors to reuse at every future R-4 unit

- Suite baseline: **1039/0** (this session, re-measured).
- Numerical anchor: dispatched ≡ scalar reference, T=1 max abs diff 0.0; argmax 8948; EN/AR ids byte-identical; KV-cache equivalence green.
- Integrity anchor: `model.nvm` sha256 `5ec226f0…dae` — re-verified this session.
- Load-time baseline: median ≈ **38.2 s** (39.0 / 37.0 / 38.2) — re-measure after each unit; never present a single run.
- RSS envelope: 6.37–7.18 GB — must not regress.
