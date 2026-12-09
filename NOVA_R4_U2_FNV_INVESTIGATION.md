# NOVA AI — R-4-U2: FNV-1a SINGLE-PASS INTEGRATION INVESTIGATION
**Document ID:** NOVA-R4U2-001 · **Date:** 2026-11-19 · **Branch:** `feat/phase1-agent-interface` @ `4e1ee90` · **Mode:** independent read-only investigation — **no production source modified, no optimization executed**
**File under test:** `NOVA-1/model.nvm` — 3,087,487,056 B · sha256 `5ec226f0043305f2f840a43b18924ff66da0fedd7963c863b89a55141b8a8dae` (intact, re-verified)

---

## 1. Executive Summary

FNV-1a **can** be folded into the R-4-U1 single verification walk — under one explicit, checkable precondition (**directory order == file-offset order**, true for `model.nvm`, verified this session on the real bytes) — and **only** as one continuous sequential hash fed inside the same per-tensor loop. It **cannot** be "combined" per tensor algebraically (FNV is not linear over GF(2) or anywhere), and no such design was or is proposed.

**Measured on the real model (this host, repeated):**

| Quantity | Result |
|---|---|
| FNV-1a replication, exact scope (tensor payloads, directory order) | **`0xa1cac064b557c604` — bit-identical to the production fingerprint** |
| FNV walk time (directory order) | **4.68 s** (4.50 s in offset order) — consistent with the 4.16 s reference |
| Combined CRC+FNV single pass (scratch prototype) | **9.28 s** vs 8.68 s CRC / 4.08 s FNV — **all 338 CRCs match declared; FNV identical** |
| Expected saving if folded into R-4-U1's fused walk | **≈ 3.5–4.5 s** of the ~30 s load (unproven at model level; measured components) |
| Current load (post R-4-U1) | 28–31 s typical |

**Verdict: SAFE TO IMPLEMENT WITH CONSTRAINTS** — fold FNV into the R-4-U1 fused walk behind the same `directory == offset` precondition gate, with automatic fallback to the current separate pass (bit-exact behavior in both paths). Appendix-level details and the exact design live in `NOVA_R4_U2_FNV_RECOMMENDATIONS.md`.

**Nothing in this document authorizes R-4-U2 implementation, R-4-U3, Phase 7 acceptance, or any phase gate.**

## 2. Repository Integrity

| Check | Result |
|---|---|
| Branch / HEAD | `feat/phase1-agent-interface` / `4e1ee90e15b4b950b00dc8dd2832c8717d5c1d92` |
| Fingerprints before/after | **every pre-existing file byte-identical** (sha256 diff — nothing changed; this unit adds only the two reports) |
| Suite (fresh run) | **1067/0** — unchanged from R-4-U1-FIX-001 delivery |
| `NOVA-1/` / Cargo / ADRs / specs | untouched |
| Commits | none |

## 3. Existing FNV Implementation

`crates/nova-engine/src/lib.rs:98` — `pub(crate) fn weights_fingerprint(inventory, bytes) -> u64`:

```rust
let mut hash: u64 = 0xcbf2_9ce4_8422_2325;            // FNV-1a-64 offset basis
for tensor in &inventory.tensors {                     // DIRECTORY order
    let start = tensor.offset as usize;
    let end   = start.checked_add(tensor.size as usize).expect(...);
    for &byte in &bytes[start..end] {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3); // FNV prime
    }
}
hash
```

| Element | Value |
|---|---|
| Width | **64-bit** |
| Algorithm | **FNV-1a** (XOR of the byte, then multiply) |
| Offset basis | `0xcbf2_9ce4_8422_2325` |
| Prime | `0x0000_0100_0000_01b3` |
| Arithmetic | `wrapping_mul` (mod 2⁶⁴), XOR with `u64::from(byte)` zero-extended |
| Input | **raw payload bytes exactly** (F16 bits as stored — no decode) |
| Ordering | **directory order** (`inventory.tensors` order) — *not* offset order by contract |
| Call sites | `real_forward::load` (line 286) and `from_bytes_with_reader_config` (line 330) — exactly once per full load |
| Purpose | KV prefix-cache identity (`model_id = "nova-real-small"@<fingerprint>`) — an **identity**, not an integrity check |
| Tests pinning the value | **none** — suite verifies rebuild-equality, corruption sensitivity, prefix sharing; never the literal |

## 4. Exact FNV Scope (measured, not assumed)

`weights_fingerprint` hashes, in directory order:

| # | Range | Source |
|---|---|---|
| 0..337 | each of 338 tensor payloads `[offset, offset+size)` | `inventory.tensors` (directory order) |

Verified on the real file: the scope is exactly the union of tensor payloads (3,087,428,608 B of 3,087,487,056 B — tensor bytes only; META/ARCH_DESC/TENSORS directory bytes and the header are **not** hashed). Replicating that scope reproduces **`0xa1cac064b557c604`** exactly (this session, twice: directory order 4.68 s; offset order 4.50 s — identical value, proving the two orders coincide for this file).

Coverage vs CRC domains:

| Bytes | Section CRC (WEIGHTS) | Tensor CRCs | FNV |
|---|---|---|---|
| Tensor payloads | ✓ | ✓ | ✓ |
| Gaps inside WEIGHTS | ✓ | ✗ | ✗ |
| META / ARCH_DESC / TENSORS bytes | ✓ (their own section CRCs) | ✗ | ✗ |
| Header | ✓ (header CRC) | ✗ | ✗ |

**FNV scope ⊆ section-CRC scope; FNV scope == tensor-CRC scope.**

## 5. Byte Ordering Analysis

| Question | Answer (this file) |
|---|---|
| Directory order == offset order? | **Yes** — verified programmatically (both orders hash to `0xa1cac064b557c604`) |
| Gaps between tensors? | **None** (WEIGHTS = 338 contiguous tensors; verified in R-4 audit) |
| Padding inside payloads? | None |
| Ranges sorted? | Yes — walkable (already required by R-4-U1) |
| Metadata interleaved? | No — directory is elsewhere in the file |
| Can FNV bytes be fed during the CRC walk? | Only if fed **in directory order** per tensor; equal to offset order here |

## 6. FNV Algorithm Verification

- Reference implementation read in full (3 lines per byte): XOR with the byte's u64 zero-extended, then `wrapping_mul` by the FNV prime, seeded at the FNV-1a-64 offset basis. **No finalization/xor-out step.** No per-tensor reseeding — a single continuous state across all tensors.
- Replication (scratch, this session) matches **bit-for-bit** on the real payload sequence, confirming basis, prime, ordering, width, and overflow semantics.
- Per-byte XOR then multiply: confirmed; no addition of the byte without prior XOR.
- The reference function is unchanged by this investigation.

## 7. CRC/FNV Traversal Compatibility

| Condition | Status |
|---|---|
| Same byte ranges | ✓ (union of tensor payloads, identical in this file) |
| Same traversal order (offset == directory) | ✓ verified programmatically — must be gated at run time for other files |
| Single continuous FNV state across the whole walk | ✓ compatible with the fused pass structure (feed one state across segment loop) |
| Per-tensor reset of FNV | ✗ **forbidden** — would change the value; must never happen |
| Gaps handling | ✓ gaps are skipped by both CRC tensor hashing (by design) and by FNV (by definition of scope) |
| Non-aligned/offset-sorted tensors | ✓ already required and checked by `ranges_are_walkable` |
| Tensor order differs from file order | ✗ → fold must refuse and fall back to separate pass (new precondition, additive to walkability) |
| FNV output used before CRCs pass | unreachable — fingerprint consumed only after `from_bytes` returns Ok |

## 8. Strategy A — Current Separate FNV Pass (baseline)

FNV walks all 338 payloads in directory order after CRC verification completes. Cost **4.08–4.68 s** (measured twice). Correct, simple, pays one extra full pass; cannot be cheaper without removing the walk.

## 9. Strategy B — FNV Folding into the Existing Verification Walk (recommended)

One continuous FNV state is fed inside the R-4-U1 fused pass, for every byte fed to a tensor hasher (or its fallback equivalent). For the real model:

- **Measured prototype (scratch):** combined walk = **9.28 s**, 338/338 CRCs match, FNV = `0xa1cac064b557c604` ✓.
- **Saving vs today's post-U1 state:** removes the standalone FNV walk (4.08–4.68 s); adds ≈ 0.2 s of FNV arithmetic inside the combined pass → **net ≈ 3.5–4.5 s** (~13 % of current load).
- **Fallback:** unchanged behavior (separate pass after verification) when the precondition gate (`directory order == offset order`) fails.

Risk notes: the fold must live strictly inside the fused path; the legacy two-pass fallback keeps today's separate FNV; and the fold must never reseed mid-walk (checked by the same precondition + the invariant test comparing folded vs standalone hash).

## 10. Strategy C — FNV During `fs::read` (rejected)

Folding into the file read would also avoid the dedicated pass and has the same O(bytes) cost — **but**: (a) the loader reads with `fs::read` (single buffered kernel copy), so the hook point is either a second chunked copy (worse) or custom streaming (changes the loader's shape, allocation profile, and error attribution to the read stage); (b) verification is deliberately ordered (metadata CRC → tensor CRCs → fingerprint) — moving hash computation earlier mixes failure semantics; (c) it helps neither the check nor the audit story. **Rejected — no benefit over B, larger blast radius.**

## 11. Gap and Padding Analysis

| Case | Handling in a folded design | Status |
|---|---|---|
| Gap inside WEIGHTS | Not fed to tensor hashers; not fed to FNV; section CRC still covers it | ✓ unchanged |
| Padding bytes | Same (no padding exists in this file; handling is generic) | ✓ |
| Non-contiguous tensor placement | Offsets still sorted, disjoint — walk works | ✓ |
| Directory unsorted vs file order | Fold precondition fails → fallback path (standalone FNV) | ✓ (new gate) |
| Tensor outside mandatory sections | Fold precondition fails (walkable gate) → legacy → standalone FNV | ✓ |
| Overlapping tensors | `ranges_are_walkable` false → legacy → standalone FNV | ✓ |

## 12. Determinism Analysis

The fingerprint feeds the KV prefix-cache identity. After a correct fold:

- `model_id` for the same weights is **bitwise identical** → prefix-cache sharing behavior is unchanged for every model whose directory order == offset order (all current models).
- Any model violating the order precondition uses the standalone path → same hash as today (identical code path) → sharing unchanged there too.
- No test pins the literal value, but the property "rebuild ⇒ identical fingerprint" (prefix_fingerprint suite) remains guaranteed in both paths.
- Determinism of the hash itself is unaffected (sequential fold, one state).

## 13. Error Semantics

| Case | Behavior under folding | Status |
|---|---|---|
| Valid model | CRCs pass, load proceeds, fingerprint computed (folded) — identical value | PASS |
| WEIGHTS payload corrupt | CRC fails → `NOVA8004`; load aborts; folded FNV value is computed-but-unused — no user-visible effect | PASS (same outcome, hidden work) |
| Tensor CRC invalid | Section corruption detected first or tensor check first — both identical to today | PASS |
| Section CRC invalid | `NOVA8004` — identical | PASS |
| Metadata invalid | Refused before any payload walk — unchanged | PASS |
| Truncated file | Refused at section bounds — unchanged | PASS |
| Non-walkable geometry | Fold precondition false → legacy path → **standalone FNV exactly as today** | PASS |
| Hash computed but file rejected | Unused; discarded with the error — identical practical outcome | PASS |

No error code, priority, message or acceptance decision changes in either path.

## 14. Performance Measurements (this host, repeated)

| Measurement | Value | Method |
|---|---|---|
| FNV-1a standalone, directory order | **4.68 s** | scratch replica, exact scope (338 payloads) |
| FNV-1a standalone, offset order | 4.50 s | same harness |
| CRC32C separate passes (reference) | 8.68 s (338 one-shots, declared-match 338/338) | scratch |
| CRC+FNV single combined walk (scratch prototype) | **9.28 s** (338/338 CRCs match; FNV `0xa1cac064b557c604`) | scratch, local CRC table vs RFC 3720 vector verified |
| Combined saving vs today (post-U1) | **≈ 3.5–4.5 s** (standalone FNV disappears) | arithmetic on measured components |
| Load, current (post-U1, this session) | **28–31 s** | probes, warm cache, background load ≈ 2–4 |
| Suite | **1067/0** | fresh run |
| Peak RSS (reference) | 6.4–7.0 GB | unchanged by a fold (no allocations added) |
| Cold vs warm load | **NOT VERIFIED** (drop_caches needs root — refused) | — |

**No single claim of improvement; medians and component measurements only; nothing published.**

## 15. Memory Impact

A folded FNV adds **zero allocations** and **16 bytes** of state (one u64) shared across the whole walk. RSS stays in the current band (6.4–7.0 GB). The separate pass (today) also allocates nothing — the fold only removes CPU work.

## 16. Integration Feasibility Decision

**Decision: SAFE TO IMPLEMENT WITH CONSTRAINTS** (not unconditional).

Constraints (all measurable, all testable):

1. Fold only inside the R-4-U1 fused verification path; legacy fallback runs the standalone FNV exactly as today.
2. Precondition gate: `ranges` in directory order must be offset-monotone (one pass over the range list); else fallback.
3. FNV state is single, continuous, never reseeded mid-walk; folded value must equal standalone value — enforced by test on every fixture and by the fixture with deliberately unsorted directory (already-covered fallback trigger).
4. No change to FNV algorithm, width, basis, prime, or arithmetic (wrapping).
5. Gaps/padding not fed to FNV (unchanged); offsets/ordering proven per file.
6. `weights_fingerprint` remains exported behaviorally identical (or is removed only when both paths fold — recommendation: keep it for the fallback).

## 17. Recommended Design

See `NOVA_R4_U2_FNV_RECOMMENDATIONS.md`. In one line: **extend `fused_verify_embedded` (or its caller in `from_bytes`) to feed one `u64` FNV state over the same tensor segments — the CRC walk and the hash share the byte stream — and keep today's separate `weights_fingerprint` as the fallback for any file that fails the new directory-order precondition.**

## 18. Risks

| # | Risk | Severity | Mitigation |
|---|---|---|---|
| 1 | Directory order ≠ offset order on some future model (fold would corrupt the prefix-cache keyspace silently) | high if unguarded | precondition gate + fixture with unsorted directory test — fallback required |
| 2 | FNV state reseeded per tensor by mistake | high | invariant test: folded == standalone on all fixtures; review checklist |
| 3 | Gap bytes accidentally fed to FNV (would change the hash for containers with padding) | medium | gap coverage unit test with a gap-carrying fixture (R-4-U1-FIX-001 synthetic containers already exist) |
| 4 | Hash consumed before CRC verified | low | order preserved: fingerprint used only after verification by construction; keep ordering |
| 5 | Fold moves FNV before CRC detection; a corrupted file's rejection now does the hashing work too | negligible | no user-visible effect; document |
| 6 | Test for literal fingerprint absent | low | add non-literal regression tests (rebuild-equality, fold-vs-standalone equality) in the U2 unit |
| 7 | Error-path timing attribution changes (CRC errors now detected only after FNV fold) | negligible | documented; no code/behavior change |

## 19. Unresolved Questions

| # | Question | Status |
|---|---|---|
| U-1 | Directory == offset order is required for the fold — must be verified **per file at load time** (one comparison per tensor) | decided: gate it (not U-1 anymore) |
| U-2 | Should the legacy fallback also compute FNV inside its inline CRC loop (one-pass there too)? | NOT VERIFIED; recommendation: leave standalone (simplest, safe) |
| U-3 | Should `weights_fingerprint` be removed/replaced after folding? | NOT VERIFIED; keep for fallback and as reference — deletion is an API call the lead must rule on |
| U-4 | Cold-load gain | BLOCKED (no drop_caches without root) |
| U-5 | Whether R-4-U1's fused walk should instead be extended in `load()` (after `from_bytes`, reusing its per-tensor CRC state) vs inside `from_bytes` | **design question for the implementing unit** — both are valid; the implementing ADR/order must pick (integration point changes error/failure attribution slightly) |

## 20. Final Engineering Verdict

| # | Criterion | Verdict |
|---|---|---|
| 1 | Exact FNV scope known | **PASS** — tensor payloads, directory order, measured bit-exact |
| 2 | Algorithm verified | **PASS** — replicated `0xa1cac064b557c604` |
| 3 | CRC/FNV traversal compatibility analyzed | **PASS** — same bytes, same order (in this file), one state |
| 4 | Gaps analyzed | **PASS** — irrelevant to FNV scope; CRC unaffected |
| 5 | Strategy comparison complete | **PASS** — A baseline, B recommended, C rejected |
| 6 | Feasibility decision | **SAFE TO IMPLEMENT WITH CONSTRAINTS** (§16) |
| 7 | Performance measured honestly | **PASS** — components measured; total effect projected, not claimed |
| 8 | Memory impact | **zero allocations** (16-byte state) |
| 9 | Error semantics | **unchanged** in both paths |
| 10 | Determinism / prefix-cache identity | **bitwise preserved** in both paths |
| 11 | Implementation authorized? | **NO** — not started; requires the lead's order and a separate unit |
| 12 | R-4-U3 / publication / any acceptance | **not authorized / none** |

**R-4-U2 remains an investigation only. No production code was modified, no improvement was implemented, and nothing in this document changes any phase gate, any acceptance, or any decision reserved to the project lead.**
