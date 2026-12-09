# NOVA AI — R-4: MODEL LOADING INVESTIGATION
**Document ID:** NOVA-R4-001 · **Date:** 2026-11-18 · **Branch:** `feat/phase1-agent-interface` @ `4e1ee90` · **Mode:** independent investigation — **no code changed, no optimization executed**
**File under test:** `NOVA-1/model.nvm` — 3,087,487,056 bytes (2.88 GiB) · **sha256 `5ec226f0043305f2f840a43b18924ff66da0fedd7963c863b89a55141b8a8dae`** (intact)

---

## 1. Executive Summary

Model loading costs **≈ 38.2 s median** (three runs: 39.0 / 37.0 / 38.2 s, this host). The cost is dominated by **software, byte-at-a-time integrity passes**, not by the disk and not by the F16 math:

| Component | Measured | Notes |
|---|---|---|
| `fs::read` (whole file → user memory) | **2.47 s** | kernel read; warm page cache (0 major faults); NVMe floor unmeasurable cold (BLOCKED — drop_caches needs root; refused) |
| CRC32C — section pass (`verify_section_checksums`) | **8.53 s** | software table-driven, byte-at-a-time, ~360 MB/s |
| CRC32C — tensor pass (`parse_tensor_directory`) | **8.49 s** | same walk, same bytes, different layer |
| FNV-1a weights fingerprint (`weights_fingerprint`) | **4.16 s** | scalar byte loop, one multiply per byte |
| F16 → F32 decode (full payload, extrapolated) | **≈ 7.7 s** | measured 1.92 s per quarter-file (0.77 GB), linear scaling |
| R-1 transposes (~5.24 GB f32) | **≈ 4.3 s** | extrapolated from 44.4 ms per gate-sized tensor (8960×1536) |
| Per-tensor pass-B re-read (376 seeks + reads; warm cache) | ≈ 1–2 s | **not separately instrumented** — stated as envelope, not a measured figure |
| Metadata/headers/ARCH_DESC/parsing/allocations | < 0.5 s | headers and directory are ~KBs |

**Integrity work alone (2 CRC passes + FNV) ≈ 21 s ≈ 55% of the load.** The bytes are walked ~5 times by the CPU (fs::read copy → section CRC → tensor CRC → FNV → pass-B re-read) plus the F16 decode and transpose writes — ≈ 35–40 GB of user-space memory traffic per load.

**No integrity check is redundant in purpose.** Section CRCs validate the container layout; tensor CRCs validate each payload independently; FNV-1a is a *identity* hash (feeds the KV prefix-cache key — not an integrity check). The duplicate is **traversal**, not verification: the same 3.08 GB payload is walked by CRC twice and by FNV once for three different purposes. The optimization opportunity is **single-pass fusion** of those walks while computing every check unchanged — or, cheaper and safe, eliminating one of the two CRC walks by design (still leaving all checks computed). See §11/§12 and `NOVA_R4_MODEL_LOADING_RECOMMENDATIONS.md`.

**Nothing in this report relaxes, bypasses or weakens a single check.** `NOVA8004` guarantees are bit-exact preservation targets for any future change.

## 2. Model Loading Pipeline (actual order, from the code)

```
fs::read(model.nvm)                       # real_forward.rs:274 — 3.09 GB into user memory
  → ModelInventory::from_bytes(&bytes)    # nova-models/nvm.rs:324
      → header parse + header CRC32C      # file[..checksum_offset]  (~KBs)
      → section table parse               # offsets/sizes/declared bounds only
      → verify_section_checksums(...)     # CRC32C over every KNOWN MANDATORY
                                          #   section payload (WEIGHTS ≈ 3.08 GB)
      → META/ARCH_DESC parse
      → parse_tensor_directory(...)       # per embedded tensor:
                                          #   bounds checks
                                          #   CRC32C(payload) AGAIN   (3.08 GB walk)
                                          #   stride/shape/volume validation
      → Ok(ModelInventory)
  → weights_fingerprint(&inventory, &bytes)   # FNV-1a-64 over every tensor payload
                                              #   (another 3.08 GB byte walk)
  → drop(bytes)                             # free the 3.09 GB image
  → fs::File::open + per-tensor seek+read_exact   # pass B: 3.08 GB re-read
  → from_validated(...)                     # geometry derivation
      → extract_tensor per weight           # F16 → f32 decode (chunks_exact(2) map)
      → R-1 pre-transposes (197 weights)    # 32×32 blocked transpose, f32
      → embed_t build (+934 MB)             # second copy of embedding (tied head)
```

Table:

| Stage | File / function | Kind | Volume | Times executed |
|---|---|---|---|---|
| File read | `real_forward.rs::load` / `fs::read` | kernel read | 3.09 GB | 1 |
| Header CRC | `nvm.rs::from_bytes` / `crc32c` | integrity | ~26 B + header (KBs) | 1 |
| Section CRCs | `lib.rs::verify_section_checksums` / `crc32c` | integrity | 3.09 GB | 1 (per section, whole WEIGHTS) |
| Tensor CRCs | `nvm.rs::parse_tensor_directory` / `crc32c` | integrity | 3.08 GB | 1 per tensor (376) |
| FNV-1a | `lib.rs::weights_fingerprint` | identity hash | 3.08 GB | 1 (byte loop) |
| Image release | `drop(bytes)` | memory | 3.09 GB | 1 |
| Pass B reads | `load` closure / `Seek+read_exact` | kernel read | 3.08 GB | 1 per tensor |
| F16→F32 | `extract_tensor` / `nova_tensor::F16::to_f32` | conversion | 3.08 GB read → 6.17 GB write | every F16 tensor |
| Transposes | `from_validated` / `transpose_f32` | data movement | ≈ 5.24 GB read + 5.24 GB write | 197 weight operands |
| embed_t | same | data movement | 0.93+0.93 GB | 1 |
| Geometry derivation/validation | numerous `checked_mul`s | metadata | KBs | once |

## 3. CRC32C Analysis

**Implementation** (`crates/nova-ir/src/crc32c.rs`): reflected Castagnoli polynomial `0x82F63B78`, compile-time 256-entry table, **byte-at-a-time software loop** (`crc = (crc >> 8) ^ TABLE[(crc ^ b) & 0xff]`), no SIMD, no hardware `CRC32` instruction, no table slicing, no parallel chunks. Measured **≈ 360 MB/s** on this host (8.5 s per full pass; two identical runs agree: 8.533/8.494 s; outputs deterministic and equal).

**Duplication verdict:**

| Check | Covers | Purpose | Verdict |
|---|---|---|---|
| Header CRC | header bytes | container header integrity | required; negligible |
| Section CRC (WEIGHTS) | full payload | container section integrity | required |
| Tensor CRCs | same payload, per tensor | per-tensor integrity + directory cross-check | required; same bytes |
| FNV-1a | same payload | KV prefix-cache **identity** (NOT an integrity check) | needed for sharing; not a check |

**The WEIGHTS payload is walked by CRC exactly twice** — section-level and tensor-level. Both are mandatory by the current code, and both are independently meaningful (a tensor directory with a correct tensor CRC inside a corrupt section layout would still catch layout breakage; a corrupt payload inside a valid section catches per-tensor corruption). Removing either is a **forbidden** simplification — the mandate is only to avoid walking the bytes twice, e.g., compute both CRCs in one streaming pass.

**Hardware path deliberately unused.** SSE4.2 `CRC32` (`_mm_crc32_u64`) exists on this CPU but nova-ir forbids `unsafe` crate-wide (boundary discipline: unsafe only in `nova-tensor`'s two kernel files). Using it would be a policy change requiring the lead.

**Not verified:** whether table slicing-4/8 or a SIMD CRC matches the reference byte-for-byte under all widths (they are bit-compatible algorithms — but "would produce identical values" is an *analysis*, not a measurement; any such change must pass the corruption suite and the roundtrip suite before acceptance).

## 4. FNV-1a Analysis

`weights_fingerprint` (`crates/nova-engine/src/lib.rs:98`): FNV-1a-64 (`0xcbf29ce484222325`, prime `0x00000100000001b3`), **byte-at-a-time**, in directory order, over payload bytes only (not header/META). Used **only** for the KV prefix-cache identity key (`model_id = "nova-real-small"@<fingerprint>`). It is **not** an integrity check and **must not** be treated as one; it produces a different output from any CRC; two implementations must walk identical bytes in identical order to produce the same key (the prefix registry depends on exact bit equality of past hashes — any change breaks cache sharing silently, not correctness).

**Cost measured: 4.16 s** (replicated loop in `$TMPDIR/opencode/r4_bench`; my replica hashed the whole file and therefore cannot reproduce the production value `0xa1cac064…` — the *byte selection* differs, only the *loop cost* transfers).

**Reduction potential without changing semantics:** fold the same byte walk into the same pass that computes the tensor CRCs (same order, same payload set) — saves one full traversal (~4 s) with **zero change** to the hash value. This is a pure win, but it requires restructuring where each consumer lives (see Recommendations). Any hash that "skips bytes it already read" must still hash exactly the bytes the original hashed — no subset, no window, no compression of the walk.

**Cannot be:** removed, replaced (e.g., by a CRC), made approximate/cached, or weakened — it is load-bearing for the prefix-cache trust model.

## 5. F16 → F32 Conversion Analysis

Location: `extract_tensor` (`real_forward.rs:866`) — per tensor, once per load. `F16::to_f32()` is a pure bit-manipulation decode (exact; no rounding): subnormal/normal/Inf/NaN handled branchily. `chunks_exact(2).map(...).collect::<Vec<f32>>()` — a fresh `Vec<f32>` per tensor; peak transient ≈ 2× the largest tensor's f32 size (up to 1.87 GB for embed) on top of the F16 buffer for that tensor.

**Measured:** 1.92 s to decode ~0.77 GB of payload (exact function, optimiser defeated with `black_box`) → **≈ 7.7 s for the full 3.08 GB**, plus ~6.2 GB of writes to freshly-allocated vectors. Total conversion memory churn ≈ 9.3 GB of traffic on top of the reads.

**Not justified today:** F16-resident compute (weights kept F16, kernels read F16) — that is a quantization-class kernel rewrite with its own verification burden, explicitly out of scope (ADR would be required). Same for F16 SIMD unpack — a possible future unit, not proposed here.

**Observation:** the decode itself (branchy scalar u16→f32) is ~160 MB/s effective — memory-bandwidth-adjacent but not optimal; a SIMD unpack could approach memory bandwidth. However, the *right* first fix for load time is fusing the **verification walks** (bigger, safer), not the conversion.

## 6. NVM Parsing Analysis

`ModelInventory::from_bytes` is single-pass and already does most metadata work without extra buffers. Notable costs:
- `parse_section_table` + `partition_sections` + `declared_footprint`: O(sections × 40 B) — trivial.
- Tensor directory: 377 entries × ~130 B — trivial parsing cost; the expensive part is **the per-tensor CRC walk**, not the parse.
- `parse_tensor_directory` also performs the **stride/volume/overlap checks** — pure metadata (no payload walk).
- META/ARCH_DESC — trivial.
- No redundant parsing found; no quadratic behaviour; no format flaws surfaced. The parser itself is **not** a bottleneck.

**The one structural observation:** section CRC and tensor CRC live in different layers of the reader (`lib.rs` vs `nvm.rs`), so the current code cannot share a traversal without restructuring — this is the design gap R-4 must exploit deliberately.

## 7. Weight Arena Analysis

The `nova-runtime` weight arena (`weight_arena.rs`) is **not used by the inference path at all** — weights reach `RealModel` as plain owned `Vec<f32>` via `fs::read` + per-tensor reads + F16 decode. The arena serves the *budget-ledger streaming* discipline (`read_chunk`, charges to ledger) used by other runtime components. Relevant implications:

- Load bypasses the arena entirely — no chunk CRC sharing, no incremental charges; the loader is a monolith.
- There is **no duplicate weight copy inside the arena path** (it isn't exercised); the observed copies are: F16 buffer → F32 Vec (per tensor, mandatory), F32 Vec → transposed Vec (R-1, mandatory-by-design with row-major originals dropped), embedding kept twice (`embed` + `embed_t`, deliberate, documented).
- `fs::read` + re-open for pass B: **two open/read sequences of the same file** (≈ 2.5 s + ≈ 1–2 s). Both unavoidable *given the current memory discipline* (image dropped before F32 allocation to keep peak RSS bounded). Re-using the pass-A buffer would save the pass-B read but raise peak RSS by ~3 GB — rejected as the default; possible future opt-in (`verified_bytes_reuse` reader option) if the host ever outgrows 16 GB RAM.

## 8. Memory and Disk Analysis

| Question | Evidence | Answer |
|---|---|---|
| Is the file read from NVMe every time? | page cache serves repeat loads (0 major faults) | warm loads hit cache; cold-load time unmeasurable here (BLOCKED: `drop_caches` needs root) |
| Does load duplicate weights in memory? | pass A (image, 3.09 GB) dropped before F32 allocation; pass B per tensor allocates f32 Vec then optional transpose Vec | peak extra copy ≈ one tensor (934 MB worst) |
| Peak RSS | 6.37–7.18 GB across runs (matches load≈working set) | bounded; no growth |
| Temporary conversion memory | F16 buffer + f32 Vec co-live per tensor (~2× largest tensor ≈ 1.87 GB transient for embed) | real but transient |
| Disk vs RAM attribution of cost | 2.5 s read + ~17 s CRC + 4.2 s FNV vs ~7.7 s F16 + ~4.3 s transpose | **CPU/verification-bound**, not disk-bound, not conversion-bound |
| Page cache behaviour | after ≥ 3 loads the file is essentially cached | repeat loads are benefited |
| Cold vs warm load | cannot drop cache without root | **cold: NOT VERIFIED**; warm ≈ 37–39 s; historical cold numbers (pre-R-4) ≈ 40 s — treat as same |
| ZRAM/swap | no swap activity observed in probes | fine |

**Classification: verification-CPU-bound.** The disk delivered 2.88 GiB in 2.47 s (≈ 1.17 GB/s warm, consistent with page-cache bandwidth; true NVMe read throughput unknown without cold-cache control — NOT VERIFIED).

## 9. Benchmark Results (this session)

Harness `$TMPDIR/opencode/r4_bench` (path-dep on workspace crates; scratch outside repo). Commands run once each (CRC, read, FNV, F16, transpose); model probes repeated 3×:

| Phase | Time | Method |
|---|---|---|
| `fs::read` whole file | 2.468 s | harness, warm cache |
| CRC32C pass | 8.533 s / 8.494 s (two runs) | exact crate function over file bytes (whole-file envelope; WEIGHTS ≈ 99.9 % of file) |
| CRC32C passes total (as executed) | ≈ 17.0 s | two passes (section + tensor) |
| FNV-1a pass (whole-file envelope) | 4.156 s | replicated loop; byte-selection differs (hash not comparable; cost transfers) |
| F16→F32 decode (quarter of file) | 1.920 s → **≈ 7.7 s full** | exact `nova_tensor::F16::to_f32` via crate |
| Transpose of one 8960×1536 f32 tensor | 44.4 ms → **≈ 4.3 s all 197 operands** (incl. embed_t ≈ 0.8 s) | in-harness 32×32 blocked transpose |
| Total model load (probe, real path) | **39.0 / 37.0 / 38.2 s — median 38.2 s** | `qwen_probe` ×3; sha256 integrity 5ec226f0… confirmed |
| EN/AR generation after load | unchanged (ids identical; wall 4:53) | full agreement with R-2/R-3 series |

**Sum of isolated phases ≈ 33–36 s vs total 37–39 s** — coherent; the residual is allocator/metadata/syscall overhead.

## 10. Bottleneck Classification

| # | Bottleneck | Evidence | Class | Confidence |
|---|---|---|---|---|
| 1 | Software byte-CRC32C × 2 (section + tensor) over the same payload | §3, §9 | **VERIFICATION-CPU** | CONFIRMED |
| 2 | FNV-1a scalar byte loop over the same payload | §4, §9 | **VERIFICATION-IDENTITY CPU** | CONFIRMED |
| 3 | F16→F32 branchy scalar decode + double buffering | §5, §9 | **CONVERSION CPU + ALLOC** | CONFIRMED |
| 4 | R-1 transposes at load | §9 | **DATA MOVEMENT** | CONFIRMED (~4.3 s, already-delivered trade) |
| 5 | Pass-A fs::read + drop + pass-B re-read (bounded-RSS design) | §2/§7 | **DOUBLE I/O (by design)** | CONFIRMED |
| 6 | Page-cache cold-load variance | §8/§9 | DISK | POSSIBLE (unmeasured) |
| 7 | Metadata parsing | §6 | — | NOT A BOTTLENECK |
| 8 | Threads idle (load is single-threaded on 2 cores) | code | PARALLELISM AVAILABLE | LIKELY (unmeasured for this path) |

## 11. Top Five Optimization Opportunities (evaluated, NOT executed)

| # | Opportunity | Current behaviour | Evidence | Expected benefit | Memory cost | Numerical risk | Integrity risk | Complexity | Tests required |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **Fuse the two CRC passes into one streaming walk** computing section-CRC state and tensor-CRC states in the same loop over the payload | two sequential full walks | §3 (two 8.5 s passes) | **≈ 8.5 s** of 38.2 | none (both CRC states ≈ 16 B) | **zero** (no weights arithmetic; same bytes, same CRCs) | low — but error-precedence changes when both fail simultaneously (corruption tests assert only code NOVA8004 — safe) | medium — restructure `from_bytes` so payload CRCs interleave with section walk; or accept buffering per known WEIGHTS section only | corruption suite; roundtrip suite; new fuse tests (single-byte corruption in payload must still refuse exactly); suite 1039/0; EN/AR ids identical |
| 2 | **Fold FNV-1a into the same pass** (same bytes, same order) | separate 4.2 s walk | §4 | **≈ 4.2 s** | negligible | zero (order preserved; same prime/seed; value bitwise identical by construction) | low — consumer ordering (fingerprint must still be computed for every embedded tensor in directory order) | small–medium (requires the fused pass of #1 or its own loop) | fingerprint-stability test (0xa1cac064… reused as anchor is fragile — better: pin via roundtrip fixture fingerprint, recorded independently); suite green; probes identical |
| 3 | **Hardware CRC32C via SSE4.2** (`_mm_crc32_u64`) | byte-at-a-time software | §3 | **≈ 14–16 s** (CRC 17 s → ~1–2 s) | none | zero (identical CRC value) | low — same checks, same codes | medium–high — **requires `unsafe` in nova-ir (currently `#![forbid(unsafe_code)]` unverified — must check) or a new kernel module policy**; boundary-test implications; needs lead's policy decision | CRC known-vectors suite; corruption suite; boundary green or new boundary policy; suite green |
| 4 | **SIMD F16→F32 unpack** (bit-manipulation vectorised) | scalar branchy decode ≈ 160 MB/s | §5, §9 | **≈ 4–6 s** | none | zero (exact bit decode — representable exactly) | none | medium — new kernel + verification burden | dtype suite + exhaustive F16 sweep vs reference; suite green |
| 5 | **Two-threaded verification** using the in-tree `ThreadPool` (split payload into halves; CRC is byte-order-dependent so parallelism requires segmented CRC with known seeding or two independent halves for per-tensor CRCs) | single-threaded walk | §10 row 8 | up to **half the verification time** on 2 cores | none | zero (each CRC is over fixed byte ranges) | medium — split boundaries, join order, error attribution (which half failed) | medium–high; threading decisions from R-2 (single-threaded dispatch) must be re-opened deliberately | new parallel-verification tests incl. corrupted-half cases; suite green; benchmark on idle machine |

Also evaluated and **rejected for now**: reuse pass-A buffer in pass B (+3 GB peak RSS on a 16 GB host — violates the load-time memory discipline); mmap without new deps (impossible); removing tensor CRCs (forbidden); removing FNV-1a (forbidden); "fast path if fingerprint cached" (rejected — caching hashes across runs is out of bounds by default and adds a trust surface).

**Ranking rationale:** #1 and #2 are pure traversal eliminations with identical checks (least risk per second saved); #3 is the largest single win but carries a crate-policy cost (unsafe) that must be a lead decision; #4 is contained but medium complexity; #5 changes the execution model and must wait for its own review.

## 12. Risks

1. **Error-precedence change** when both CRC layers could fail on the same payload: corruption tests assert only code `NOVA8004`, so a fused pass stays green — but if any hidden test pins message *text*, it would break; must be swept first (`grep 'payload checksum mismatch\|section .* checksum mismatch'`).
2. **Fingerprint drift** if the fused walk changes *which bytes* feed FNV (it must not change order, offset logic, or the per-tensor directory iteration) — a drift silently partitions the prefix-cache keyspace; must be anchored by an in-tree fixture fingerprint test before acceptance.
3. **Policy breach creep** if R-4 grows from "fuse walks" into "change checks" — explicitly out of bounds; every check must still fire, on the same payload, with the same codes.
4. **Peak RSS regression** if any design decision increases co-residency (e.g., reusing the image buffer) — the 16 GB host is the constraint; keep the pass-A drop.
5. **False economy** if R-4 saves 12–17 s but halves nothing else — acceptable; the win is bounded and should be stated honestly (≈ 25–45 % of load time, never published).
6. **Concurrency overclaim** for #5 — this host has 2 physical cores; parallelism gains are capped; measure before any claim.

## 13. Recommended First R-4 Unit

**R-4 Unit 1 (recommended, not started): "Single-pass payload verification for the embedded-weights load"**

Scope: in `from_bytes`, when the container declares embedded weights, walk the payload **once** maintaining (a) the section CRC32C state for the WEIGHTS section, (b) every tensor's CRC32C state (start/stop at tensor offsets from the directory — computed in the same loop over the section bytes, with the directory already parsed), and (c) optionally the FNV-1a hasher for the fingerprint (only if the lead approves scope expansion; otherwise keep the separate FNV walk as Unit 2). Compare all declared checksums exactly as today; refuse with the same codes on any mismatch; parser/structural checks unchanged.

Verification: corruption suite green; roundtrip suite green (fingerprint anchor on fixture); full suite (expect 1039/0 preserved); EN/AR probe ids byte-identical; load time re-measured honestly (expect ≈ 38 s → ≈ 29–30 s with both fusions; state the measured figure, never an estimate); peak RSS unchanged; report delivered.

Risk class: **LOW numerical risk (none), LOW–MEDIUM integrity risk (error precedence + ordering must be pinned by tests), MEDIUM implementation risk (reader surgery).** If growing past this scope is proposed, the lead must decide; anything touching CRC polynomial, hash semantics, the format or the F16 path is out of bounds for this unit.

**Preconditions:** lead's order to start; baseline suite re-run; corruption-sweep of error text first. No code before that order — this investigation is read-only by charter.

## 14. Unresolved Questions

| # | Question | Status |
|---|---|---|
| U-1 | Exact pass-B re-read time (376 reads over warm cache) | NOT VERIFIED (no instrumentation) — envelope ≈ 1–2 s |
| U-2 | Cold-load (true NVMe) time — page cache cannot be dropped without root | BLOCKED (no root by policy) |
| U-3 | Whether `verify_section_checksums` should skip the WEIGHTS section when per-tensor CRCs already cover it (option for the lead, not a decision) | NOT DECIDED — forbidden to do unilaterally; both checks remain mandatory today |
| U-4 | Whether SSE4.2 CRC32 is permitted in `nova-ir` under a new boundary policy | BLOCKED — needs lead ruling |
| U-5 | Exact current `.nvm` WEIGHTS section boundaries vs tensor offsets (for Unit 1 design) | obtainable from code/inventory at design time; NOT required for this investigation |
| U-6 | F16 SIMD unpack viability for this exact dtype mix | NOT VERIFIED (design work required) |
| U-7 | Fingerprint value from the last delivered EN/AR probe build vs current build | consistent across this session (argmax/ids identical); fingerprint bytes not re-derived here (would need a new call — not permitted to change code) |

**All questions above are marked for the project lead's ruling or for the future R-4 unit — none is resolved by silent assumption.**
