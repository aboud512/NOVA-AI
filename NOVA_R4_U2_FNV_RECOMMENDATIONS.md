# NOVA AI — R-4-U2: FNV-1a INTEGRATION RECOMMENDATIONS
**Document ID:** NOVA-R4U2-REC · **Date:** 2026-11-19 · **Mode:** recommendations only — **nothing implemented; every unit requires the project lead's order.** Evidence: `NOVA_R4_U2_FNV_INVESTIGATION.md` (this date, this host) + `NOVA_R4_U1_*`. All numbers are single-host observations; nothing is published.

Recommended scope discipline for whatever the lead approves: **exactly one unit — R-4-U2-I (investigation already delivered) → iff approved, R-4-U2-IMPL (the fold) — never both in one change; never combined with R-4-U3.**

---

## U2-IMPL (recommended implementation unit, NOT started) — Fold FNV into the fused verification walk

**Goal:** compute `weights_fingerprint` during the existing R-4-U1 fused verification pass instead of as a separate post-verification walk, saving ≈ 3.5–4.5 s of model load.

### Design (constraint-carrying)

1. In `from_bytes` (or the fused verifier's caller), before the fused walk: verify the **directory-order precondition** — the embedded tensor ranges in directory order must be offset-monotone (`prev.offset + prev.size ≤ next.offset` per consecutive pair; they are disjoint by the existing walkable gate, so this reduces to a monotone-offsets check). If it fails, fall back entirely to today's path (`verify_section_checksums`/legacy + `weights_fingerprint` as-is). If it holds:
2. In the fused walk loop (`fused_verify_embedded` in `fused_crc.rs`), keep a single `u64` FNV state (`hash = CBF29CE4...`), fed byte-for-byte as each tensor payload is fed to its CRC hasher — in offset order == directory order (guaranteed by the gate). **No reseeding, no per-tensor combination, no skipping.**
3. Return the FNV value alongside the per-tensor CRC results (extend the return struct / parameter); `from_bytes` hands it to `from_validated` instead of calling `weights_fingerprint` — but `weights_fingerprint` **remains** for the fallback path and as executable reference.
4. Preserve every constraint: no unsafe, no new dependency, no format touch, no CRC changes, no `NOVA8004` change, FNV algorithm untouched (basis/prime/width/order/wrapping), no reorder of verification stages (CRCs before consumers, as today).
5. The legacy fallback (`precomputed = None`) keeps computing `weights_fingerprint` exactly as today — zero behavior change there, by requirement.

### Tests the unit must carry

- `fold_matches_standalone_on_all_fixtures` — for the synthetic containers (R-4-U1-FIX-001 fixtures + fixture-builder inputs): folded FNV == `weights_fingerprint` value; corruption of any byte → CRCs refuse as before.
- `directory_unsorted_falls_back` — a fixture with deliberately unsorted directory order must take the fallback and still fingerprint identically (standalone equality).
- `gap_carrying_fixture_still_hashes_only_payload_bytes` — synthetic container with padding/gaps: fold produces the same value as standalone (gaps excluded in both).
- `fold_preserves_prefix_identity` — the `prefix_fingerprint` suite green unchanged.
- Determinism + EN/AR probes byte-identical; suite ≥ 1067/0; RSS band unchanged.

### Acceptance criteria

1. Suite green (or equal to the delivered baseline 1067/0 + the new unit's tests).
2. Real-model EN/AR ids byte-identical; `max abs diff = 0.0`; prefix-fingerprint suite green; `weights_fingerprint()` value on the real model **equals** `0xa1cac064b557c604` in the folded build (assertable in a test using the real model only when run with it — otherwise fixture-level equality).
3. Model load re-measured honestly (≥ 3 runs; medians; no single-run claims) — expect ≈ 3.5–4.5 s, reported as measured, never asserted as marketing.
4. `STATE.md` updated by the unit; nothing else changed; acceptance untouched.

### Risks

§18 of the investigation — two that actually matter: (a) directory-order gate must be right (silent prefix-cache partition otherwise); (b) FNV state must never reseed mid-walk (erase the value). Both are mitigated by the tests above and by keeping the standalone implementation as fallback + reference.

### Explicit NOTs

No change to FNV itself; no per-tensor FNV + combine (**algebraically impossible** — FNV is xor-rotate-multiply, not linear; any "fold hash of parts" is a different hash and is rejected); no `weights_fingerprint` removal until a separate lead decision; no R-4-U3; no publication of any timing; no claim of model-level speedup until measured.

---

## Decision matrix for the lead (one word, one decision each)

| Question | Options | Default if absent |
|---|---|---|
| Start R-4-U2-IMPL? | yes / no | **no — not started** |
| Keep `weights_fingerprint` as fallback+reference? | keep / remove | **keep** |
| Accept after delivery? | lead's ruling | unaccepted until ruled |
| Start R-4-U3 (hardware CRC32)? | yes / no | **no — unauthorized; needs unsafe-policy ruling** |

Nothing in R-4-U1/R-4-U1-FIX-001 or this document is accepted by default. Phase 7 remains unaccepted; Phase 8 remains closed; ADR-0031 remains unratified; no commit exists or is implied.
