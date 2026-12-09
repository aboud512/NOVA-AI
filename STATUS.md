# STATUS — NOVA AI (Single Source of Truth)

**Last verified:** 2026-11-23 (historical verification; not re-run during publication preparation) · **Publication snapshot:** 2026-12-08 · **Branch:** `feat/phase1-agent-interface` · **HEAD at snapshot:** `44dde0eaa737ec1d07c4c00fa26289285b31d2ba`

> All test counts and timings below are figures recorded by earlier runs and kept as evidence. **Re-validated 2026-12-09 by NOVA-STABILIZATION-006 = PASS:** default `cargo test --workspace` 1430 passed / 0 failed / 11 ignored, `dart-backend` 1435/0/15, `dart-int8-experimental` 1442/0/18, 0 boundary violations, 0 default build warnings, 27 member packages. Model assets are **not distributed** with the source (licence BLOCKED). Quickstart: `docs/RELEASE/QUICKSTART.md`; provable state: `docs/RELEASE/PUBLICATION_SNAPSHOT.md`.

This file is the authoritative, compact statement of what is true *right now*. Where an older report disagrees with this file, **this file governs**. It makes no performance, quality or capability claim; every figure below is either a local verification on one host or a count recorded in the repository.

---

## 1. What actually works (verified)

| Item | Fact |
|---|---|
| Workspace | 27 member crates (27 packages under `crates/`; the root manifest is virtual and is not a package), zero external dependencies, no `unsafe` outside the SSE2/AVX2 kernel files |
| Test suite | `cargo test --workspace --offline` → **1341 passed / 0 failed / 3 ignored**, **0 warnings** (default build); `cargo test --workspace --features dart-backend` → **1344 passed / 0 failed / 3 ignored**, **0 warnings** (2026-11-24, after Shared Index + FFN implementation) |
| Real model | `NOVA-1/model.nvm` exists (3,087,487,056 B, sha256 `5ec226f0…dade`), 338/338 tensors byte-exact vs source, all CRC32C verified |
| Architecture | id 3 (Qwen2.5-1.5B) loads through `RealModel::load`; **ratified for NOVA-1** by ADR-0031 REV1 (owner decision D-06, 2026-12-06). Broader Qwen2.5 compatibility remains unverified; ADR-0032 scope unchanged. |
| Tokenizer | Native Qwen2 BPE in `nova-models::qwen2_tokenizer`, driven by `NOVA-1/tokenizer.json` (NFC, hand-written pretokenizer matcher, 151,387 merges, 22 added tokens) |
| Generation | Full local chain: chat prompt → `Qwen2Tokenizer::encode` → `generate_real` (paged KV, greedy, seeded, `<|im_end|>` EOS) → `decode`. Previously observed: `The capital of France is Paris.` / `عاصمة فرنسا هي باريس.` |
| CLI bridge | `nova run --model <file.nvm> --tokenizer <tokenizer.json> --prompt <text> [--max-tokens N] [--seed N]` is wired to **nova-engine** (`generate_real`), not to the synthetic tokenizer path |
| Memory budget | `RealModel::from_validated` reserves every directory tensor against `process → session → model` via `ResidencyLedger` **before** reading it; an over-budget container is refused with `NOVA4001` |
| `nova run` smoke test | Executed 2026-11-23 on this host with the command below (`--max-tokens 6`): output **`The capital of France is Paris`**; `arch=3`; fingerprint `0xa1cac064b557c604`; 6 new tokens in **649.359 s** end-to-end (prefill included, ≈0.01 tok/s). **Local observation only — not a benchmark, not a capability claim.** EOS was not reached (the 6-token cap stopped it first) |
| `nova chat` | Local multi-turn REPL: model + tokenizer loaded **once**, full ChatML `Vec<u32>` history passed to `generate_real` each turn; `exit`/`quit`/EOF leave. Same greedy/seeded/EOS path; no change to engine/tokenizer. No context truncation — very long sessions may exceed the model's context window |
| D-1 investigation (2026-11-23) | Verified already in place: `dispatch_f16_gemv_f32(..., Policy::Auto)` for `m==1`; one `DecodeScratch` reused across all tokens; fingerprint computed once at load. **Changed** in `real_generate.rs`: contiguous-prefix KV restore (the old all-or-nothing test rejected chat's growing history), skip the full layer stack for restored non-final prompt positions, and cache fully generated pages for the next turn. Mixed prompt/generated pages are deliberately NOT cached — an experiment that cached them reproduced a **bitwise token-stream regression** and was reverted (temporary diagnostic test deleted). Verified: **1333 passed / 0 failed / 0 warnings**, fingerprint unchanged. Release measurements: `nova run --max-tokens 8` **27.066 s before → 30.824 s after** (no gain: each process has a cold prefix registry); two-turn chat **30.540 s → 29.038 s** (~5 %). The requested <10 s target was **NOT reached** — D-1 is dominated by per-token compute, not by prefix recomputation |
| Attention gather (D-1, continued) | `gather_current_head_into` now computes `kv_offset` **once per position** and copies each K/V row with `copy_from_slice` instead of per-element scalar indexing — pure data movement, same bytes in the same order. Bitwise lock: `crates/nova-engine/tests/attention_gather_bitwise.rs` pins the token stream `[7,11,3,1,4,1,5,9,2,8,148×6]` and the FNV-1a hash of all trace logits `0x468015bcffed7570`, both captured before the change; the test passes after it. Release: `--max-tokens 8` **30.824 s → 27.423 s** (~11 %); `--max-tokens 20` **27.448 s** — still >10 s and still only 8 tokens, because the fine-tune emits `<|im_end|>` at token 8. Softmax/Q*K fusion deliberately NOT attempted: the max-shifted reduction order of `dispatch_act` would be at risk |
| DART Shared Index + FFN (2026-11-24, **implemented**) | `DART_SHARED_INDEX_IMPLEMENTATION.md`. `SharedResidualIndex` parses `.dart` once; `ResidualFileStore::store_for(tensor_id)` hands out small per-tensor views over one `Arc` index with a `Mutex`-protected file cursor — no duplicated BTreeMap. Name filter corrected `.mlp.` → `.ffn.`; converter now mirrors the engine's pre-transpose so dimensions match. Replacements **112 → 196**. RSS after load **8617 → 2251/2249/2271 MiB (mean 2257)** — **below 4096 MiB, measured**. Correctness: shared-index test, name-matching test and fixture forward parity (`max_abs≈0.0499`, empirical fixture guard) pass; 1341/1344 suites green. Real-model full generation with 196 DART matrices exceeded 300 s/token (disk residual reads) — open performance concern. |
| DART Memory Forensics (2026-11-24) | Full diagnosis in `DART_MEMORY_FORENSICS.md`. Measured F16 RSS **3437 MiB** vs DART **8617 MiB** (mean of 3 runs each). `validate_streaming` adds **0 MiB** — the old `fs::read` hypothesis is refuted. Root causes: (1) 112 full tile indexes of 376,848 entries each (~5.3 GiB, measured stage-by-stage); (2) name filter `.mlp.` vs real `.ffn.` ⇒ only **112/196** matrices converted, 2.31 GB FFN + 467 MB embed left on F16; (3) INT8 bases only 147 MiB. Anonymous RSS ≈99.96%, PSS≈RSS, VmHWM≈RSS ⇒ allocator retention / file-backed / sharing are NOT the cause. No optimisation applied; <4 GiB not achieved. Next: shared residual index, then name fix. |
| Streaming validation (2026-11-23) | Added `ModelInventory::validate_streaming(path, config)` in `nvm.rs` — an **independent** reader that streams header, section table, section payloads and tensor payloads in 64 KiB chunks, computes CRC-32C and FNV-1a-64 without materialising the 3 GB image. `from_bytes`/`open_with_config` are untouched. `streaming_validation.rs` proves acceptance parity with the in-memory reader (all inventory fields + `weights_fnv` equal) and the same `NOVA8004` refusal on corruption. `load_dart` now uses it. **Result: the RSS goal is still NOT met** — measured RSS before load 3 MiB, after load **3437 MiB F16 vs 8762 MiB DART** (unchanged/higher). The full-image read was removed but RSS stayed high; the 2026-11-24 forensics row above identifies the real causes (duplicated full tile indexes + incomplete name matching), not allocator retention |
| DART Phase B (**implemented, goal NOT achieved — honest record**) | `dart-backend` cargo feature (default **off**) adds `RealModel::load_dart(model_path, dart_path)` — two paths are required because `.dart` carries no ARCH_DESC. `WeightStorage::Dart(Rc<RefCell<DartResident>>)` holds INT8 base + tile metadata + `ResidualFileStore` + cache/prefetch/budget; `gemm_weight_into` routes `m==1` to `nova_dart_file_gemv_f32` and `m>1` to `...gemm_f32`. Residual stays on disk. CLI `nova run/chat --dart <file.dart>` works only when built with the feature. Numeric test `dart_equivalence.rs` passes: `max_abs_error=3.04e-5 < 1e-3`. **However**, the real-model measurement FAILED the RAM goal: RSS after load **3419 MiB (F16) vs 8442 MiB (DART)** — higher, not lower — — later forensics (row above) shows the primary causes are duplicated tile indexes and a name-pattern mismatch; the original `fs::read`/allocator explanation was a hypothesis, not a result. Greedy token output also diverged (`The` vs `cloak`) even though the representation error is tiny — a one-token greedy argmax is chaotically sensitive to small per-layer differences. No RAM reduction or output-equivalence claim is made. Both test modes remain green (1340 default / 1341 with feature) |
| DART integration — Phase A | Added `nova_dart::writer::DartWriter` — a streaming, self-contained DART **v2** container (INT8 base + F32 scales + F16 residual tiles + CRC-32C tile index + base index + `DARTBASE` footer). v1 layout is preserved byte-for-byte; `ResidualFileStore::open` accepts versions 1 and 2 and gained `read_base()`. Added `nova convert --model <file.nvm> --out <file.dart>` (F16→F32→INT8 base + F16 residual, 64×64 tiles). Real model conversion succeeded: **197 tensors, 141 skipped (non-2D/non-F16), 376,848 tiles, 1.55 GB base + 3.09 GB residual, 4.66 GB total**. Verified with the real file: all 376,848 tiles indexed, tile CRC-32C reads and base reads succeed. Per-tensor tile ids are remapped to globally unique ids in the converter (without this the file index collapsed 376,848 → 56,976 entries). Test `writer_roundtrip.rs` pins bit-exact tiles, base values and `max_abs_error=5.89e-5` vs original F32. Phase B was subsequently implemented behind the `dart-backend` feature — see the row above and §3 |

### Command

```bash
cargo run -p nova-cli -- run \
  --model NOVA-1/model.nvm \
  --tokenizer NOVA-1/tokenizer.json \
  --prompt "عاصمة فرنسا هي" \
  --max-tokens 8

cargo run -p nova-cli -- chat \
  --model NOVA-1/model.nvm \
  --tokenizer NOVA-1/tokenizer.json \
  --max-tokens 8
```

Notes: the tokenizer argument is `tokenizer.json` — **there is no `tokenizer.nvt` for this model**. `full_chain` (`nova-engine::full_chain`) accepts the synthetic `.nvt`-backed `Tokenizer` only; it is deliberately not used on the real-model path. Mixing them would produce wrong token ids. All timings printed by `nova run` / `nova chat` are local observations (prefill included); they are not benchmarks and are never published. On this host a single reply is slow (D-1), so pass a small `--max-tokens` when trying the chat interactively. Cross-turn KV reuse is automatic via `RealModel::prefix_cache` — the CLI and the public `generate_real` signature are unchanged. A `--max-tokens 20` invocation still emits only 8 tokens — the fine-tune hits `<|im_end|>` first — so its timing is an 8-token measurement, not a 20-token one.

---

## 2. Document correction

`NOVA_PHASE_C3_AUDIT_REPORT.md` (dated 2026-11-22) is **not reliable** on the following points and is superseded by this file:

| Audit claim | Reality |
|---|---|
| "Real model cannot be loaded" | False — `RealModel::load` loads `NOVA-1/model.nvm` and the reported EN/AR generations were produced from it |
| "No real weights exist / only synthetic fixtures" | False — 338 real F16 tensors, byte-compared against `model.safetensors` |
| "No tokenizer exists" | False — native `Qwen2Tokenizer` is implemented and exercised |
| "27 crates" | 27 workspace members (27 `Cargo.toml` files under `crates/`; root is a virtual manifest) |
| "Working tree uncommitted" | The tree is committed at `d3a8f75` (plus the local integration commits); two pre-existing stashes are preserved, untouched |

The audit's *real* findings — DART is not integrated with `nova-engine`, there is no `.dart` writer, no `nova chat`/`nova serve`, no streaming output, and the residency ledger was not wired — were valid at the time. The last of these is now addressed as described in §1; the others remain open (§3).

---

## 3. Still open (unchanged by this work)

- Phase 7 remains **delivered for review, not accepted**; Phase 8 remains closed.
- ADR-0031 REV1 was **ratified for NOVA-1** by owner decision D-06 on 2026-12-06; the historical "Proposed" wording elsewhere in this file is a dated record. Broader Qwen2.5 compatibility remains unverified, and the external S010/D-06 evidence is not in this repository.
- R5–R8 (REST/SSE, orchestration, structured output/tools, …) not started; each opens only on explicit lead order.
- NOVA-DART is now wired behind the opt-in `dart-backend` feature (Phase B implemented), but the **RAM-reduction goal is NOT achieved** — measured RSS after load is higher on the DART path (8442 MiB vs 3419 MiB). The full 3 GB `.nvm` validation image must be streamed instead of `fs::read` before DART can win; that needs a separate loader unit. Greedy token output is not equivalent to F16 at one token, though the representation error is `3.04e-5 < 1e-3`.
- `nova chat` now exists (local REPL); `nova server`, model download and incremental token output still do not exist.
- Concurrent sessions are not verified (`RealModel` is `!Sync`).
- Open lead decisions: O-14…O-21, O-phase2-04, O-phase3-01/02/04, O-phase4-01/02/03, O-phase5-05.
- F-8 logits binaries and F-10 RSS evidence remain missing; no official acceptance of the F-16 track (F-1…F-5 are `PARTIALLY VERIFIED`).
- `D-1` remains open. It is partly diagnosed: GEMV dispatch, scratch reuse and one-shot fingerprint are already optimal; a safe KV-prefix improvement gives only ~5 % on the second chat turn and nothing to a fresh `nova run`. The dominant cost is per-token compute (28 layers of GEMV + growing-context attention on the i5-7200U). The <10 s target was **not** reached; a kernel-level optimisation unit would need a separate lead order. `D-3` (cross-engine numerical agreement) remains unproven.
- Nothing is published. No capability, quality or performance claim is made anywhere.

---

## 4. DART-C12 status (2026-11-28)

**`PASS WITH LIMITATIONS`** — INT8 experimental path is now wired into the engine
via `load_dart_int8`, behind the opt-in `dart-int8-experimental` feature. BF16
remains the default; no commit/push; C11 work and both stashes preserved.

- Verified: full 376,848-tile accuracy sweep (max_abs 9.51e-5 < 1e-3, no NaN/Inf),
  identical 4-token output for BF16 and INT8, CRC/corruption/version/truncation
  rejection, feature-flag path diagnostics (`int8_tiles_decoded=319872` ON, 0 OFF).
- Measured (3 paired runs, warm cache): INT8 wall 164.21 s vs BF16 206.32 s,
  generation 91.32 s vs 126.78 s, decode P50 3,015 ms vs 3,837 ms, rchar
  9.35 GB vs 10.93 GB, read_bytes 4.18 GB vs 6.34 GB.
- Measured negative result: **no RSS benefit** — peak VmHWM 5,213,987 KiB (INT8)
  vs 5,107,455 KiB (BF16); and total on-disk storage grows by 1.59 GB because the
  `.dart` base is still required.
- Not verified: logits/cosine similarity, cold-cache I/O isolation, concurrent
  `load_dart_int8` stress, long-generation cumulative error.
- Evidence: `$NOVA_EVIDENCE_DIR/C12/` + `DART_C12_FINAL_RESULTS.md`.
- Decision: do not make INT8 default without an explicit review addressing RSS,
  stand-alone storage, and broader accuracy coverage.

---

## 5. DART-C13 status (2026-11-28)

**`PASS WITH LIMITATIONS`** — head `44dde0e`, no commit/push; C1–C12 work and
stashes intact; BF16 still default.

- Closed C12's benchmark contradiction (definition, not arithmetic) and
  C12's logits gap: cosine >0.999999, 100 % argmax/Top-5 agreement over
  33–89 steps, KL <3e-7, no cumulative growth through 64 tokens.
- Explained the 56,976-tile gap exactly as the embedding tensor (lazy load).
- Added opt-in bounded readahead: mechanically effective (99.9 % hit at 4 MiB)
  and numerically identical over all 376,848 tiles, but **no reliable RSS or
  wall-time benefit** measured.
- Measured negative result unchanged from C12: INT8 peak RSS +2.9 %; the engine
  still decodes INT8 into bf16 in memory. Runtime RAM is not reduced.
- Storage: a combined container could save ~33 % vs C12's two-file layout, but
  only a synthetic fixture prototype was built; full migration not done.
- Evidence: `$NOVA_EVIDENCE_DIR/C13/`;
  report `DART_C13_FINAL_RESULTS.md`.

---

## 6. DART-C14 status (2026-11-28)

**`PASS WITH LIMITATIONS`** — head `44dde0e`, no commit/push; C1–C13 and stashes
intact; BF16 default unchanged.

- Confirmed runtime RAM is still dominated by the 1.546 GB INT8 base; INT8
  residual reconstruction temporaries (~24.7 KB/tile) are the only controllable
  residual-memory component.
- Existing bounded cache (byte ceiling + LRU + pins) already satisfies bounded
  residency; no second cache added. Cache size changes do not lower Peak RSS.
- Fused INT8 prototype consumes CRC-verified codes/scales directly, allocates
  **0 B** vs 765,824 B for the current path, is 41.5 % faster in the
  microbenchmark and matches BF16 within 5.97e-7 on 31 real tiles.
- Prototype is isolated: no kernel/dispatcher change, no default change, no
  end-to-end RAM/throughput claim. Production integration remains a later unit.
- Storage re-audit clarified the "33 %" claim scope (vs C12 layout; 19.6 % vs
  BF16). No migration performed.
- Evidence: `$NOVA_EVIDENCE_DIR/C14/`;
  report `DART_C14_FINAL_RESULTS.md`.

---

## 7. DART-C15 status (2026-11-28)

**`PASS WITH LIMITATIONS`** — head `44dde0e`, no commit/push; C1–C14 and stashes
intact; BF16 default unchanged.

- Fused INT8 is now wired into the engine for GEMV residual application:
  9,276,288 fused operations with **zero fallback** in the default fused mode.
- Verified on all 376,848 real tiles (max error 2.25e-6) and at model level
  (logits cosine >0.9999987, 100% argmax/Top-5 agreement).
- Measured memory benefit: peak RSS 3.89 GB fused vs 5.09 GB INT8 legacy
  (−1.14 GiB); the BF16 reconstruction cache is never populated.
- Measured trade-off: fused is ~3× slower (scalar kernel vs AVX2 BF16 kernel).
  No SIMD added; no default changed.
- GEMM, ≥5 runs/mode and long-generation tests remain `NOT VERIFIED`.
- Evidence: `$NOVA_EVIDENCE_DIR/C15/`;
  report `DART_C15_FINAL_RESULTS.md`.

---

## 8. DART-C16 status (2026-11-28)

**`PASS WITH LIMITATIONS`** — head `44dde0e`, no commit/push; C1–C15 and stashes
intact; BF16 default unchanged.

- Added a runtime-detected AVX2 fused INT8 GEMV kernel; scalar reference kept
  as portable fallback. 376,848 tiles bit-identical to scalar.
- Kernel 2.3–3.25× faster; model decode 0.250 tok/s (2.27× C15 scalar,
  85.5% of BF16 — 90% goal not reached).
- Memory benefit preserved: peak RSS 3.89 GB vs 5.21 GB INT8 legacy (−1.26 GiB).
- 9,276,288 AVX2 ops with zero fallback in engine runs; FMA measured but not enabled.
- Remaining bottleneck is shared base/selection/full-residual traversal.
- Evidence: `$NOVA_EVIDENCE_DIR/C16/`;
  report `DART_C16_FINAL_RESULTS.md`.

---

## 9. DART-C17 status (2026-11-28)

**`PASS WITH LIMITATIONS`** — head `44dde0e`, no commit/push; C1–C16 and stashes
intact; BF16 default unchanged.

- Profiling attributed 68% of GEMM to fused residual apply, 22% to already-AVX2
  base GEMV, 8.5% traversal and 0.3% selector after optimisation.
- Full-residual selector fast path cut that phase from 20–38 s to 0.29 s with
  identical tile selection.
- FMA validated on the full model: 0.311 tok/s (+19.8% over AVX2-only), no
  measurable accuracy change; still opt-in.
- Memory benefit preserved at 99.2% of C16 (1.31 GiB saved). BF16 parity not
  reached (67.7% best). P95 and cold cache remain NOT VERIFIED.
- Evidence: `$NOVA_EVIDENCE_DIR/C17/`;
  report `DART_C17_FINAL_RESULTS.md`.

---

## 10. DART-C18 status (2026-11-28)

**`PASS`** — head `44dde0e`, no commit/push; C1–C17 and stashes intact;
BF16 default unchanged.

- Residual cost cut 80% (67.3→13.4 s) via row-constant scale broadcast,
  bit-identical on all 376,848 tiles.
- Fused throughput now exceeds BF16: 0.594 tok/s AVX2 (132%), 0.610 FMA
  (136%); TTFT 49.5/48.5 s vs BF16 66.0 s.
- Memory advantage preserved: 1.28 GiB saved vs INT8 legacy (102% of C17).
- Unified compute and batched traversal intentionally not implemented —
  profiling after the residual fix removed their justification.
- FMA accuracy contract proposed with measured thresholds; P95 and
  64/128-token tests remain NOT VERIFIED.
- Evidence: `$NOVA_EVIDENCE_DIR/C18/`;
  report `DART_C18_FINAL_RESULTS.md`.

---

## 11. DART-C19 status (2026-11-29)

**`PASS WITH LIMITATIONS`** — head `44dde0e`, no commit/push; C1–C18 and stashes
intact; BF16 default unchanged.

- Base GEMV left unchanged: audit proved its scale is already broadcast per row
  and no safe bit-identical optimisation was identified.
- Scale-broadcast audit found no additional eligible path; generic gather
  fallback remains correct for non-aligned layouts.
- FMA numerical contract validated (experimental) across 3 prompts and 454
  logits steps (longest 153): cosine ≥0.99999879, 100% argmax/Top-5, KL ≤2.45e-7.
- Performance/memory preserved from C18: 0.610 tok/s FMA (136% BF16), 1.29 GiB
  Peak RSS reduction. No new allocation.
- 10 runs × 3 prompts and P95 remain NOT VERIFIED.
- Evidence: `$NOVA_EVIDENCE_DIR/C19/`;
  report `DART_C19_FINAL_RESULTS.md`.

---

## 12. DART-C20 status (2026-11-29)

**`PASS`** — head `44dde0e`, no commit/push; C1–C19 and stashes intact;
BF16 default unchanged.

- FMA numerical contract formally documented as VALIDATED — EXPERIMENTAL
  with unchanged thresholds; validated on 3 prompts and up to 153 forced steps.
- 55-run matched campaign (3 prompts × 5 modes): all fused modes exceeded
  BF16 decode throughput; P95 remains NOT VERIFIED (9–15 samples/mode/prompt).
- Memory advantage preserved: ~1.26 GiB saved vs INT8 legacy in the same
  campaign (97.7% of C18 historical figure).
- Runtime scheduling not implemented: preparation already ~0 ms with zero
  cache misses; FP32 accumulation order documented and untouched.
- Evidence: `$NOVA_EVIDENCE_DIR/C20/`;
  report `DART_C20_FINAL_RESULTS.md`.

---

## 13. DART-C21 status (2026-11-29)

**`PASS`** — head `44dde0e`, no commit/push; C1–C20 and stashes intact;
BF16 default unchanged.

- FMA qualified as VALIDATED — EXPERIMENTAL; feature-flag `"0"` bug fixed
  with an exact parser and a unit test.
- Accuracy revalidated on 3 prompts and up to 153 teacher-forced steps;
  all contract thresholds pass unchanged.
- 120-run campaign (3 prompts × 5 modes × 8 runs): all fused modes exceed
  BF16 decode throughput; run-level P95 remains NOT VERIFIED.
- Memory saving 1.21–1.27 GiB preserved; stable across 8 processes per mode.
- Base GEMV remains dominant (~52% of GEMM) but already AVX2; no rewrite.
- Evidence: `$NOVA_EVIDENCE_DIR/C21/`;
  report `DART_C21_FINAL_RESULTS.md`.

---

## 14. DART-C22 status (2026-11-30)

**`PASS WITH LIMITATIONS`** — head `44dde0e`, no commit/push; C1–C21 and
stashes intact; BF16 default unchanged.

- 250-run campaign gives run-level P95 VERIFIED for short prompt only;
  Medium/Long P95 NOT VERIFIED (10 runs).
- FP contract approved as EXPERIMENTAL; FMA still opt-in; flag parser tested.
- Forced 57/89/153 explained exactly; memory units audited.
- Base+Residual scheduling prototype rejected (bit-identical, +4.2% slower).
- C22 main-campaign peak RSS NOT VERIFIED due to /tmp wipe; corrected mini-campaign added.
- Evidence: `$NOVA_EVIDENCE_DIR/C22/`;
  report `DART_C22_FINAL_REPORT.md`.

---

## 15. DART-C23 status (paused 2026-12-01)

**PASS**. HEAD `44dde0e`; no commit/push;
C1–C22 and stashes intact; BF16 default unchanged.

- Medium and Long complete: 30 runs/mode, run-level P95 VERIFIED; memory durable.
  Reports in C23 evidence.
- FP tests, tolerance review, reproducibility audit and regression complete.
- FP signed-zero/FTZ-DAZ characterized; tolerances reviewed; reproducibility classified.
  BF16 DEFAULT; FMA VALIDATED — EXPERIMENTAL.


---

## 16. DART-C24 status (paused 2026-12-03)

**IN PROGRESS — PAUSED** by user request. HEAD `44dde0e`; no commit/push; BF16 default unchanged.

- Forensics, independent numerical validation, FMA+subnormal and scalar-fallback complete; Top-5 strict threshold REJECTED.
- Extended statistical campaign 119/150 runs saved (resumable via `C24/RESUME.md`).
- Final decision deferred until campaign completes.


---

## 17. DART-C24 status (2026-12-03)

**`PASS WITH LIMITATIONS`** — HEAD `44dde0e`, no commit/push; BF16 default unchanged.

- Independent numerical validation approved cosine/KL/argmax experimentally; strict Top-5 REJECTED (near-tie).
- FMA+subnormal and scalar fallback qualified in tested scope; no physical no-AVX2 CPU.
- 600 unique runs cumulative (40/combination); P95 wide intervals; 100-run target unmet.
- Evidence: `$NOVA_EVIDENCE_DIR/C24/` (220 files, SHA256 verified).


---

## 18. DART-C25 status (2026-12-04)

**`PASS WITH LIMITATIONS`** — HEAD `44dde0e`, no commit/push; BF16 default unchanged.

- 675 cumulative runs (45/combination); P95 empirical with wide intervals; 100-run target NOT MET.
- Strict Top-5 REJECTED unchanged; tie-aware metric RETAINED PROPOSED.
- FMA subnormal matrix verified on one physical CPU; multi-CPU and physical no-AVX2 NOT VERIFIED.
- Memory savings preserved; regression 1362/1377, 0 warnings.
- Evidence: `$NOVA_EVIDENCE_DIR/C25/` (131 files, SHA256 OK).
