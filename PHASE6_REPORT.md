# PHASE 6 REPORT — NOVA AI

**Document ID:** NOVA-P6R-001
**Version:** 0.15
**Status:** Accepted with recorded conditions (2026-11-14) — see §15; Addenda P6-A1, P6-A2, P6-A4, P6-A6, P6-A8 in §16, §17, §18, §19, §20; **Addendum to Phase 6 — COMPLETE and verified (P6-A1…P6-A8)** — closure recorded in §21; **P6-RAT recorded in §22 — §7 ratified; O-phase5-06 closed**; **P6-A10 (this v0.15) recorded in §23 — engine generalized: dims derived from `ARCH_DESC`, not constants**
**Date:** 2026-11-15
**Commit:** this unit (see `git log --oneline -1` at review time)

Phase 6 — Model Format and Inference — is **open**, ordered explicitly by the project lead on 2026-11-14 («هسه ندخل على مرحله 6»). This v0.7 records the opening, the decisions the lead recorded with it, and the work executed so far: **P6-W1** — the `.nvm` model and `.nvt` tokenizer containers and their readers, with a synthetic random-seed fixture to exercise the path; **P6-W2** — the **native byte-level BPE tokenizer** in pure Rust, on top of the P6-W1 `.nvt` reader, with a streaming encoder and hold-back; **P6-W3** — the **synthetic forward pass** over the fixture (`ids` in, `logits` out, all arithmetic through `nova-tensor`; **causal attention as unified by P6-W5.1**); **P6-W4** — the **seeded sampler** implementing `INFERENCE_ENGINE_SPEC.md` §7 (Sampling) literally; **P6-W5** — **prefill/decode generation** over the synthetic path with the **paged KV cache** (`INFERENCE_ENGINE_SPEC.md` §6 wired in the synthetic limits; `use_prefix` on content-hash fingerprint match / `attach_sequence` otherwise; model-level content-hash prefix restore; copy-on-write; LRU; `nova-budget` ledger charging; explicit teardown); **P6-W5.1** — the **unified K/V contract**: **`V := q`** (the lead's ruling of 2026-11-14): one projection serves both roles, `forward()` is the incremental path **bit for bit**; and **P6-W6** — the **local measurement on HP-SKY**: `examples/local_probe.rs`, `bench/results/2026-11-14/HP-SKY/P6-W6-SYNTHETIC-001/result.json` (**gitignored — never committed, never published**): model load, prefill positions/s, decode tokens/s, peak RSS, seed-reproducibility, the end-to-end chain probe — every number a **local observation on one host**, not a published claim. **No inference capability exists. No architecture is claimed — not even the decoder-only Transformer of §4. The four Phase-6 exit criteria are marked Met LOCALLY only — the project lead rules on Phase 6 acceptance. Nothing is published. Phase 7 remains closed.**

> **Addendum (this v0.15, 2026-11-15).** After the acceptance recorded in §15, the project lead ordered addendum units to Phase 6: the §4-shaped random fixture (§16, P6-A1), the §4 real forward pass over it (§17, P6-A2), real-path generation with the paged KV cache (§18, P6-A4), EOS stop + the full chain (§19, P6-A6), the local probe (§20, P6-A8), **P6-RAT — §7 of `TENSOR_ENGINE_SPEC.md` ratified as the lead ruled (§22)** — and, this v0.15, **P6-A10 — the engine generalized: `hidden`/`layers`/`heads`/`kv_heads`/`head_dim`/`ffn_width`/`vocab`/tying-flags/position-type/norm-type are read from `ARCH_DESC` at load and derived (`hidden` = `head_count × head_dim`), KV page geometry (`kv_elems_per_token`/`kv_elems_per_page`/`kv_page_bytes`) computed at load; error codes unchanged; no public API change; id 2 stays «§4-shaped» (§23)**. These units are additive — §1–§22 are unchanged and §15 stays frozen verbatim. **Phase 7 remains closed.**

---

## 1. Decisions recorded by the project lead (2026-11-14, verbatim in substance)

1. **Specs execute as they are.** `MODEL_FORMAT_SPEC.md` remains a **draft, documented** specification; `INFERENCE_ENGINE_SPEC.md` remains a **proposed, documented** specification. Ratifying either is the project lead's decision alone. Neither was modified by this unit — nor is either ratified by this unit.
2. **The model is a synthetic random tensor set with a fixed seed.** It is a **path sample**, an artefact for exercising the container and read path — never a model, never a capability, never a release, never a benchmark claim.
3. **Measurements are local-only and are never published.** No measurement appears in this unit at all (P6-W1 has no measurement surface); any future measurement in this phase is a local observation of this host and is never a published claim.
4. **P6-W1 = containers and read-validation only.** No forward pass, no sampling, no prefill/decode, no measurement, no KV-cache wiring (that landed in Phase 4), no `model.*` IR op execution.
6. **P6-W2 = the native byte-level BPE tokenizer over the `.nvt` reader.** Pure Rust, table-driven, total and lossless over arbitrary bytes (including invalid UTF-8); special tokens recognised literally before BPE segmentation; CONTROL specials never produced from raw text; a streaming encoder with documented hold-back. No prefill/decode, no sampling, no measurement, no §7 ratification.
7. **P6-W3 = the synthetic forward pass (path sample).** `ids` in, `logits` out, fixed synthetic semantics: `embed[ids]` → 2 synthetic blocks (residual, **no norm inside the block**) → RMSNorm (scale only, `eps = 1e-6` provisional) → `lm_head`. **Not a decoder-only Transformer; not any §4 architecture; RoPE is recorded in `ARCH_DESC` and is not applied; every arithmetic step goes through `nova-tensor` (`Policy::Auto`, `ReduceOrder::Deterministic`); no measurement.** The target remains the synthetic fixture (seed 20260813).
8. **P6-W4 = the seeded sampler over the logits path.** `SamplingConfig` (repetition_penalty ≥ 1.0 · temperature ≥ 0.0, `0.0` = greedy · top_k 0 = disabled · top_p ∈ (0, 1.0], 1.0 = disabled · min_p ∈ [0, 1), 0.0 = disabled); `Sampler::from_seed` — **a seed is always required**; the stream is `splitmix64(seed)`, the same algorithm as `nova-vm`'s `rand.*` (documented "nova-sampling-v1"); the §7 canonical order implemented literally; no measurement. **Integration note (recorded, not resolved): the synthetic model's vocabulary is 64 while the tokenizer's alphabet is 262 — a full text→ids→model path is constrained to ids < 64 and will be recorded at P6-W6.**
9. **P6-W5 = prefill/decode over the synthetic path with the paged KV cache.** §6 of `INFERENCE_ENGINE_SPEC.md` implemented **literally** in the synthetic limits: paged pages (token-sized, `page_tokens = 4`), ordered page table, **content-hash prefix sharing** (the model-level registry restores prompt K/V bytes instead of recomputing them — charged as `pages_shared`; all-or-nothing), **copy-on-write** before any shared page diverges, **LRU eviction**, **hierarchical budget charging** through `nova-budget` with pre-flight refusal (`NOVA4001`) **before allocation**. Prefill is the same computation route as P6-W3, run position by position, attention over `0..=t` in the cache; decode is one token per step; **no EOS, no semantic stop, no tokenizer, no measurement, no 64→262 vocab coupling**. **The K/V contract changed by the lead for this unit**: `V = h` (the cache's value rows are the layer inputs) — where P6-W3 used `a = p · q`. Bitwise equality between the two paths is therefore mathematically impossible (measured max |Δ| ≈ 4.19 on this fixture); what is proven **bitwise** instead is incremental == the causal one-shot reference (every position, every step — tests in §5's table). The prefill-vs-`forward()` bitwise comparison required by the unit's name is documented with that same explanation.
11. **P6-W6 = the local measurement on HP-SKY.** The lead ordered the local measurement executed on the synthetic path sample and recorded locally only: the probe lives at `crates/nova-engine/examples/local_probe.rs` (an **example**, never a test; **no timing or measurement in `cargo test`**), writes `bench/results/2026-11-14/HP-SKY/P6-W6-SYNTHETIC-001/result.json` (**gitignored, never committed, never published**), records: model load, prefill positions/s, decode tokens/s, peak RSS, seed-reproducibility (5/5 identical sequences), the end-to-end chain probe (`encode(b"01234567")` → ids → generate → decode), the `` refusal probe (encoded id 128 ≥ 64 ⇒ `NOVA2104` by contract). **No number in this report is a benchmark or a performance claim; nothing is published.** The four Phase-6 exit criteria are marked **Met LOCALLY** on the synthetic path sample with explicit caveats — the project lead rules on Phase 6 acceptance. **The 1B/4 GB research target is not achieved or claimed.**
   * (Item 5 is the 1B/4 GB research-target decision; unchanged.)
10. **P6-W5.1 = unified K/V contract (V := q).** By the lead's explicit ruling of 2026-11-14 (answer to the agent's option (a)): `K == V == q` — one projection serves both roles. `forward()` and the P6-W5 generate path are the same function **bit for bit**; the attention is row-causal (`s[i, j]` defined only for j ≤ i) in **both** paths in lockstep (`forward_scalar_reference` changed in the same way). `forward_causal_reference` is deleted (nothing left to diverge). The duplicate K/V storage is kept deliberately so the page layout stays fixed — a storage optimisation is a separate contract decision, not this unit. **The Δ ≈ 4.19 of the P6-W5 contract is gone — the reason is the contract change, not a numerical fix.**
5. **The 1B/4 GB target is a research target, not a commitment.** It stays labelled as one in `ROADMAP.md` and here; it is never reported as achieved, and it is not a gate for anything in this unit.

Further standing decisions unchanged: `MEMORY_ENGINE_SPEC.md` stays proposed; §7 of `TENSOR_ENGINE_SPEC.md` stays proposed (O-phase5-06 / O-03 unchanged); no ADR is aliased or amended; no stage of any other phase is touched; the two stashes are intact.

## 2. What P6-W1 delivered

**New crate `crates/nova-models`** (9 files): `Cargo.toml`, `src/lib.rs`, `src/nvm.rs`, `src/nvt.rs`, `src/fixture.rs`, `tests/common/mod.rs`, `tests/roundtrip.rs`, `tests/corruption.rs`, `tests/boundary.rs`.

* `src/lib.rs` — `#![forbid(unsafe_code)]`; the single `FormatError` type carrying registered `NOVA8xxx` codes; shared checked-arithmetic cursor and section-table machinery (`parse_section_table`, `partition_sections`, `verify_section_checksums`, `declared_footprint`); re-exports. **No dependencies beyond `nova-ir`** (used solely for `nova_ir::crc32c::crc32c`).
* `src/nvm.rs` — the `.nvm` reader (`ModelInventory::open` / `open_with_config` / `from_bytes`): §8.1-style validation — magic and version byte ⇒ `NOVA8001`; unsupported `format_major` ⇒ `NOVA8002`; truncated file ⇒ `NOVA8003`; CRC32C mismatch (header or section) ⇒ `NOVA8004`; offsets/sizes outside the file with overflow-safe arithmetic ⇒ `NOVA8003`/`NOVA8006`; misaligned payload offset ⇒ `NOVA8010`; overlapping sections, sections before the end of the table, reserved flag bits, inconsistent declarations (shape volume × element width ≠ declared size, duplicate names, tensor-count/parameter-count cross-references, non-row-major strides, META length mismatch) ⇒ `NOVA8005`; quantisation scheme id unsupported ⇒ `NOVA8008`; architecture descriptor absent ⇒ `NOVA8007`; mandatory section absent or unknown mandatory section present ⇒ `NOVA8009`. Unknown **optional** sections are skipped without being read or CRC-checked and are reported by name in `skipped_optional_sections`. Unknown **mandatory** sections are rejected.
* `src/nvt.rs` — the `.nvt` reader, same discipline, applied to the tokenizer: `VOCAB`/`MERGES`/`NORMALISER` mandatory; `SPECIAL` known-optional; ids dense over `0..V-1`; merge endpoints below `vocab_size`; `case_fold ∈ {0,1}`; structural inconsistencies ⇒ `NOVA8015`. **Structure and integrity only — no BPE execution, no tokenisation, no text.**
* `src/fixture.rs` — deterministic synthetic fixtures: `build_synthetic_model(seed)` (2 layers, hidden 16, vocab 64, tensors drawn from a splitmix64 stream seeded with **20260813**, architecture id 1 = decoder-only transformer, `quant_scheme_id` 0 = none) and `build_synthetic_tokenizer(seed)` (256 byte ids + 4 seed-derived merge tokens + `<unk>` id 260 + `<eos>` id 261). **Same seed ⇒ byte-identical file** (proven by tests). Deliberately broken variants (`SyntheticModelVariant`, `SyntheticTokenizerVariant`) are built for the corruption suites. **No binary fixture is committed — everything is built in temporary directories.**
* `tests/roundtrip.rs` (12 tests) — byte-determinism (same seed ⇒ identical bytes; different seed ⇒ different), full inventory validation of both containers, section alignment, unknown-optional-section skip-and-report, temp-file hygiene.
* `tests/corruption.rs` (37 tests) — one test per rejection path: bad magic/version byte/endianness/unsupported major, truncation, header and section CRC failures, tensor-payload CRC failure (with the WEIGHTS section re-sealed), tensor-count/parameter-count mismatch, shape-volume overflow, bounds/alignment/overlap, missing mandatory sections, missing architecture descriptor, unknown mandatory section, unknown optional section with a corrupted payload (must be skipped, never read), external-reference mode with non-zero offsets, reader-maximum violations, and the tokenizer analogues.
* `tests/boundary.rs` (4 tests) — pins the crate's surface: no `unsafe` tokens anywhere in `src/`; `#![forbid(unsafe_code)]` present in `lib.rs`; no process/network/FFI/environment tokens in `src/`; `Cargo.toml` declares exactly one path dependency (`nova-ir`) and no dev-dependencies.

**Reading through `std::fs` is the sanctioned exception**, documented in `src/lib.rs` exactly as for `crates/nova-runtime/src/weight_arena.rs`: the readers open exactly the one container file the caller names and touch nothing else — no process, no network, no writes. The boundary suite pins that surface mechanically.

**Payloads are never exposed or materialised beyond verification.** Section CRCs are verified by reading payload bytes (transiently); tensor-payload CRCs likewise. No payload byte escapes an inventory — callers get names, shapes, dtypes, layouts, quantisation parameters and declared locations, never weight data.

## 3. What P6-W2 delivered (native byte-level BPE tokenizer)

**New module `crates/nova-models/src/tokenizer.rs`** and **`tests/tokenizer.rs`** (2 files). The tokenizer implements the `INFERENCE_ENGINE_SPEC.md` §3 contract — a native byte-level BPE implemented inside NOVA's own code, no external tokenizer runtime anywhere in the path — on top of the P6-W1 [`TokenizerInventory`]: it does **not** re-read or re-validate the container; it consumes the inventory and enforces the preconditions of the encoding path.

* [`Tokenizer::from_inventory(inventory) -> Result<Tokenizer, FormatError>`] validates, refusing with `NOVA8015` on any deviation: `normaliser.profile_id == 1` (byte-level BPE); `normaliser.case_fold == false`; `normaliser.pretokenizer_rule_set_id == 1` (identity); and **every merge `(a, b)` resolves to a vocabulary entry whose bytes are exactly `vocab[a] ++ vocab[b]`** (a merge whose product is missing makes the merge list unexecutable). [`Tokenizer::open(path)`] does reader + construction in one step.
* **Encoding is deterministic and total.** `encode(bytes: &[u8]) -> Vec<u32>` is infallible: special tokens (non-CONTROL — flag bit 2 clear) are recognised as their exact byte names with longest-match, left to right, before BPE; each recognised special is emitted as its own id and is never split nor merged. CONTROL specials are **never recognised from raw text** — they are engine-reserved; this is recorded as [`SpecialRecognition::Literal`] (`special_recognition`, the declared default and the only policy today). Remaining bytes start as their byte-id sequence; each round applies the globally lowest-rank merge (lowest position in the merge list — the first merge wins by construction) to all its non-overlapping occurrences, left to right; rounds repeat until no adjacent pair is a merge. No hash-map iteration anywhere (merges are kept sorted and binary-searched), no randomness, no ambient state — output is a pure function of the bytes and the container. **Every byte value is representable, so no input can fail to encode** — losslessness over arbitrary bytes, including invalid UTF-8, is tested exhaustively.
* **Decode** is the inverse: `id < vocab_size` ⇒ concatenated bytes; any out-of-range id ⇒ `NOVA8015`. Special ids decode as their names (the added-token convention), exactly the byte strings already stored in the vocabulary.
* **Streaming encode — [`ChunkedEncoder`].** `push(chunk)` appends to an internal buffer and emits the ids that are final; `flush()` emits the remainder. Two things are held back: (a) trailing bytes that can still form a partial special-token match (longest proper prefix of any non-CONTROL special), and (b) the trailing token of the current BPE fixpoint — the only token whose value can still change when bytes arrive, because every new merge pair involves only the current final token and its successors. Everything before a completed special is frozen (specials are barriers). The guarantee, exercised at **every chunk boundary for ten selected inputs across both tokenizers**, is: `concat(push_outputs) ++ flush == encode(full_input)`. `held_back_bytes()` exposes the current hold-back for callers reasoning about latency. Feeding after flush returns an empty vector and is a documented no-op (the encoder is sealed).
* **Control, deliberately.** The fixture's own specials are both CONTROL (`<unk>` 0x5 = ADDED|CONTROL, `<eos>` 0x4 = CONTROL); literal recognition is therefore exercised through a fixture image whose CONTROL bits are cleared in-memory (flags 0x5→0x1, 0x4→0x0, `SPECIAL` section re-sealed) — zero fixture changes on disk, both paths tested.
* **Fixed reference vectors** — 22 encode and 15 decode vectors, invented for this suite from the synthetic fixture (seed 20260813) and verified by running the implementation; they pin the exact ids (including rank-order interactions: `[58, 154, 223] → [58, 256]`, not `[259, 223]`; `[58, 154, 154, 223] → [259, 256]`) so any future drift fails loudly.
* **No `unsafe`, no external tokenizer runtime, no process, no network** — the crate boundary suite (`tests/boundary.rs`) still passes unchanged.

## 4. What P6-W3 delivered (the synthetic forward pass — path sample)

**New crate `crates/nova-engine`** (4 files): `Cargo.toml`, `src/lib.rs`, `src/forward.rs`, `tests/forward.rs`. Dependencies: `nova-models` (path) · `nova-tensor` (path) · `nova-errors` (path) — nothing else. `#![forbid(unsafe_code)]`; no unsafe anywhere in the crate.

* **`SyntheticModel::load(path) -> Result<SyntheticModel, FormatError>`** — reads exactly the one container the caller names (`std::fs`, the sanctioned exception documented as for `nova-models`), validates it through the P6-W1 `ModelInventory` (all CRCs before any payload byte is used), requires **embedded weights** (an external-reference container is refused with `NOVA8009`), and splits the payload into the seven synthetic tensors — `embed.weight` [64,16] · `lm_head.weight` [64,16] · `final_norm.weight` [16] · `layers.{0,1}.attn.weight` [16,16] · `layers.{0,1}.ffn.weight` [32,16] — verifying dtype (`f32`), shape, layout (`0`) and strides per tensor. **Anything absent ⇒ `NOVA8009`; anything declared differently from the synthetic dictionary ⇒ `NOVA8007`** (the architecture is not the one this loader supports). No assumption is ever made about a tensor's declared shape.
* **`forward(&self, ids: &[u32]) -> Result<Vec<f32>, Diagnostic>`** — `ids` empty ⇒ `NOVA2104`; any id ≥ 64 ⇒ `NOVA2104`; the path is exactly the synthetic contract of this unit: `h = embed[ids]`; per block: `q = h·attn^T` → `s = (q·q^T)/sqrt(16)` (× 0.25 — `sqrt(16) == 4` exactly) → row-wise softmax → `a = p·q` → `h = h + a` (residual, **no norm inside the block**) → `z = gelu(h·ffn^T)` → `h = h + z·ffn` (same matrix up and down); then `h = rmsnorm(h, final_norm.weight)` (**scale only, no mean subtraction**; `eps = 1e-6`, provisional and documented); `logits = h·lm_head^T` — `[T, 64]`, row-major.
* **Every arithmetic step goes through `nova-tensor`** with `Policy::Auto` and `ReduceOrder::Deterministic`: GEMMs via `gemm_blocked` (the deterministic tile-index fold; a single tile covers the whole fixture, so the accumulation order is sequential); softmax via `dispatch_act` (`act_softmax`, max-shifted); gelu via `dispatch_act` (`act_gelu`, tanh approximation); RMSNorm via `dispatch_rms_norm`; residuals via `dispatch_arith`. **No arithmetic in direct loops in the production path** (the `transpose_f32` helper moves bytes and performs no arithmetic; row slicing is indexing).
* **`forward_scalar_reference`** — documented **test-only**: a plain-Rust transcription of the same semantics in the same operation order, used to check the dispatched path **bitwise**; never called by the production path.
* **Ten tests** with the required names — see §6's table for the ids exercised. Notable: `forward_matches_scalar_reference_bitwise` over `[]` (a `NOVA2104` refusal), `[0]`, `[5,7]`, `[1..8]`; `same_ids_same_logits_twice`; `determinism_across_fixture_rebuilds` (two fixture builds, byte-identical inputs ⇒ bitwise identical logits, in memory and on disk); `logits_layout_is_row_major_vocab` (one token's logits against an independently written **f64** transcription of the same contract, every vocab id compared with `|Δ| < 1e-3`); corruption tests re-seal section CRCs locally (test-only Castagnoli) with a shape-swap that keeps every container-level check valid (`[1, 256]` with strides `[256, 1]`) ⇒ loader refuses with `NOVA8007`; a renamed mandatory tensor ⇒ `NOVA8009`.
* **RoPE is not applied** (no tensors exist for it; recorded in `ARCH_DESC`; documented at every level). **No sampling. No KV cache. No tokenizer wiring — ids pass straight through. No measurement of any kind.**

> **Amended 2026-11-14 by the lead's P6-W5.1 ruling («توحيد العقد»):** the full-square attention described above is **superseded** — `forward()` and the generate-path share the row-causal span (row `i` attends only to `j ≤ i`) and the unified `K == V == q` projection (single projection serving both roles). The rest of this section's record stands as written, with this amendment read everywhere it refers to the attention span or value semantics.

## 5. What P6-W4 delivered (the seeded sampler — §7 literally)

**New module `crates/nova-engine/src/sample.rs`** and **`tests/sampling.rs`** (2 files). Implements `INFERENCE_ENGINE_SPEC.md` §7 (Sampling) literally.

* **`SamplingConfig`** — the §7 fields in the spec's order: `repetition_penalty` (≥ 1.0, applied **first** to observed logits: logit ≥ 0 ⇒ `logit /= penalty`, else `logit *= penalty`; non-finite or `< 1.0` ⇒ `NOVA2002`) · `temperature` (≥ 0.0; `== 0.0` ⇒ greedy; non-finite ⇒ `NOVA2002`; default `1.0`) · `top_k` (after temperature; `0` disables) · `top_p` (`(0, 1.0]`; `1.0` disables) · `min_p` (`[0, 1)`; `0.0` disables). `Default` matches the spec's neutral values (1.0 / 1.0 / 0 / 1.0 / 0.0).
* **`Sampler::from_seed(seed)`** — an explicit seed is **always required**; no seedless path, nothing read from the OS, the clock or ambient randomness. The stream is `splitmix64(seed)` — the same algorithm as `nova-vm`'s `rand.*` ops (`crates/nova-vm/src/ops.rs`), documented as **nova-sampling-v1** and part of the reproducibility contract. Uniform draws take the high 53 bits (`[0, 1)`), like nova-vm.
* **The canonical order, literally:** ① repetition_penalty on observed logits → ② temperature (`== 0.0` ⇒ argmax, **first-max tie-break — the lead ruling of 2026-11-14, mirroring `reduce.argmax`**) → ③ softmax (shift-by-max) → ④ top-k → ⑤ top-p (smallest prefix whose cumulative probability reaches `p`) → ⑥ min-p (drop everything below `min_p × p_max`) → ⑦ multinomial over the surviving weights via the seeded RNG.
* **Refusals:** empty logits ⇒ `NOVA2104`; any `NaN`/`Inf` in the logits ⇒ `NOVA7011` `numeric_trap` (checked explicitly, before any max-shift); `seen_ids` id ≥ `logits.len()` ⇒ `NOVA2104`; non-finite or out-of-range configuration values ⇒ `NOVA2002` `value_out_of_range`.
* **Determinism:** no hash-map iteration anywhere (survivor sets are sorted by `(probability desc, index asc)`); the output is a pure function of the seed, the logits, the `seen_ids` and the configuration. **No rename of the §7 order happened by order of convenience.**
* **Twenty tests** with the required names (§6's table). On observability, recorded honestly: penalty↔temperature and the three cut filters all commute in this semantics (no renormalisation between steps; the global maximum survives every prefix cut, making `min-p`'s floor invariant), so the *relative* sub-order of the chain is unobservable from outside — the suite pins what is observable: penalty-then-greedy, each filter's survivor set, temperature, and seeded reproducibility — while the order itself is implemented verbatim, as a binding for conforming implementations that renormalise between steps.
* **Integration note:** the synthetic model's vocabulary is 64 vs the tokenizer's 262 — a full text→ids→model path is constrained to ids < 64; recorded here, to be repeated at P6-W6. **No tokenizer appears on this path; ids come straight from the caller.**

## 6. What P6-W5 delivered (prefill/decode with the paged KV cache)

**New module `crates/nova-engine/src/generate.rs`** and **`tests/generate.rs`** (2 files; `Cargo.toml` gains `nova-runtime` and `nova-budget` — path dependencies; no external crate). The KV-cache semantics are §6 of `INFERENCE_ENGINE_SPEC.md` implemented literally in the synthetic limits:

* **`KvCacheConfig`** — `layers: 2, heads: 2, head_dim: 8, dtype: F32, kv_quant: None, page_tokens: 4`. Per token: 2 layers × 2 heads × 2 (K+V) × 8 dims × 4 B = **256 bytes**; one 4-token page = **1024 bytes** exactly. F32 and unquantised, so cached bytes are bitwise-faithful for the equality proofs. **P6-W5.1: `K == V == q` — the two slots carry byte-identical values; the duplicate storage keeps the page layout fixed.**
* **The payload store** — a per-call `Vec<Option<Vec<f32>>>` indexed by `PageId` (dense). The `KvCache` (from `nova-runtime`) carries only allocation, sharing, eviction and ledger accounting — page allocation (`attach_sequence` on no-fingerprint-match, **`use_prefix` on a content-hash fingerprint match** — `KvCache::prefix_key("nova-synthetic-tiny", tokens, KVQuant::None, 4)`), refcounts, LRU, COW.
* **`GenerationReport`** — `tokens`, `prefill_positions`, `decode_steps`, `pages_allocated`, `pages_shared`, `evictions`, `resident_bytes_peak` — **counters only**, plus **`resident_bytes_final`** (added; see below). No `elapsed`, no RSS, no throughput — performance is P6-W6.
* **Prefill** — positions in order; per position: `embed` → 2 blocks (attention over `0..=t` from the pages; **K/V written per position**; residual, no norm inside the block) → RMSNorm (scale only, `eps = 1e-6`) → `lm_head` — the last position's logits yield the first generated token.
* **Decode** — one token per step; per block: `q = h·attn^T`, `s = q·[K cached 0..t]^T / 4` (`sqrt(16) == 4` exactly, × 0.25), softmax, `a = p · [V cached]`, `h += a`, `z = gelu(h·ffn^T)`, `h += z·ffn`; K/V for `t` written per layer; RMSNorm → `lm_head`. **No EOS** — generation stops at `max_new_tokens`, always.
* **The model-level content-hash prefix registry** — persists K/V pages across generations of the same model instance (LRU, 128 pages). The second generation of a fully-cached prompt **restores** its prompt pages instead of recomputing them (charged as `pages_shared`); restoration is all-or-nothing, and restored pages are never written by prefill (they are shared, refcount ≥ 2) — the decode phase extends the **tail partial page** via copy-on-write before its first write (`pages_allocated` counts the COW page).
* **Copy-on-write everywhere it can matter** — every page in a `use_prefix` allocation is refcount ≥ 2 (sequence + prefix binding), so the first write to any such page copies it; restored prompt pages are never written by prefill; decode pages are copied once each. In an `attach_sequence` (no fingerprint match) call all pages are private — no COW ever, minimal accounting.
* **Teardown, explicit** — after the last step the sequence's pages are released (`release_sequence`); whatever remains evictable is evicted (LRU); then the cache is dropped, which **unconditionally** releases every remaining page reservation — the ledger is empty by construction when `generate()` returns (`resident_bytes_final == 0`, proven in tests with a budget refusal + successful restore double-call).
* **Refusals** — empty prompt ⇒ `NOVA2002`; id ≥ 64 ⇒ `NOVA2104`; `max_new_tokens == 0` ⇒ `NOVA2002`; budget too small ⇒ `NOVA4001` (refused **before** any allocation — the pre-flight check runs first). `nova-tensor`/sampling refusals propagate.
* **The report struct gained `resident_bytes_final`** (a deliberate, documented deviation from the ordered field list, required so `resident_bytes == 0` after generation is observable through the report — the teardown guarantee must be provable, not assumed). Every other field is as ordered.

**P6-W5.1 — the unified contract (2026-11-14).** The lead ruled (explicitly) that the KV lane is unified: **`V := q`** — one projection serves both the key and the value roles. The duplicate K/V storage is kept so the page layout stays fixed (token × 64 f32; a storage optimisation is a separate contract decision, not this unit); `write_kv` receives `q` for both slots; the two carry byte-identical bytes. **`forward()` and the incremental path are the same function bit for bit**: the attention is row-causal in *both* paths (row `i` covers `j ≤ i`); `forward_scalar_reference` was changed in lockstep; and the P6-W5 causal reference `forward_causal_reference` is **deleted** — nothing left to diverge. The P6-W3 full-square attention semantics is **superseded by the same ruling**. **Δmax is exactly 0.0** for every position and every length 1…8 (`forward_and_generate_are_one_function_bitwise`). **The ≈ 4.19 delta of the P6-W5 contract is gone — the reason is the contract change, not a numerical fix.**

## 7. What P6-W6 delivered (the local measurement — HP-SKY, local only)

**New example `crates/nova-engine/examples/local_probe.rs`** (run with
`cargo run --offline -p nova-engine --example local_probe`; **never run in CI, never a test, never a benchmark**).
The workspace `nova-engine` gains **no** new dependency for the measurement — the example reads host facts
through `nova-core::procfs` via a **dev-dependency** (examples build with dev-dependencies; production
`nova-engine` does not depend on `nova-core`).

What the probe built and measured (all `std::time::Instant`; all medians; microsecond units; every number
a **local observation on this host**):

1. **host capture** — `Intel(R) Core(TM) i5-7200U CPU @ 2.50GHz` · kernel `Linux 6.18.55-200.lts.nobara.fc44.x86_64` · `MemTotal` = 15,822,704 kB · `nproc` = 4 · seed `20260813`.
2. **`model_load_us`** — median of 7 × `SyntheticModel::load` (local observation).
3. **`prefill_8_median_us`** — median of 30 × `forward(8 tokens)` (local observation).
4. **`generate_8_median_us`** — median of 20 × `generate(prompt 8 → max_new=8)`; **`decode_median_us`** = `generate_8_median_us − prefill_8_median_us`; **`prefill_positions_per_s`** and **`decode_tokens_per_s`** derived and recorded as given (the first token comes from prefill's last position; 7 decode steps follow — documented in the example).
5. **`peak_rss_bytes`** — `VmRSS` before vs after, the higher, via `nova_core::procfs::vmrss_bytes()`.
6. **Reproducibility** — 5 × `generate` with the same seed: **5/5 token sequences byte-identical** (`reproducibility_ok = true`); asserted in the example output, never silenced.
7. **Full chain probe** — `encode(b"01234567")` → ids (all < 64) → `generate` → `decode` → byte round-trip: **works end to end on this host** (`full_chain_ok = true`).
8. **The ≥ 64 refusal probe** — `encode(b"\x80")` gives `[128]`; `forward`/`generate` refuse with `NOVA2104` by contract (documented, not a defect).

**Artefact:** `bench/results/2026-11-14/HP-SKY/P6-W6-SYNTHETIC-001/result.json` — **gitignored, never committed, never
published.** Contents: `run_id` (FNV-1a-64 over the seed + measurements), `host` (cpuinfo model, kernel, `MemTotal`,
`nproc`), `seed`, `measurements`, `reproducibility_ok: true`, `full_chain_ok: true`, and the caveats — *synthetic
random-weight path sample; never a model in any capability sense; local observation on one host; not a published
claim; no absolute determinism across toolchains is claimed*.

**No number in this section is a benchmark, a performance claim, or a published measurement; none is referenced
anywhere as one. Nothing from `bench/results/` was committed. The 1B/4 GB research target is not achieved or
claimed.**

## 8. Provisional layout choices (spec is a draft; each is marked `provisional` in code)

`MODEL_FORMAT_SPEC.md` fixes the `.nvm` header field list and the §3.2/§3.3 sub-layouts, and the `.nvt` section set, but leaves concrete choices open. This unit fixes, and records:

* dtype ids `1..=7` ↔ `f32, f16, bf16, i8, u8, i32, f64`; quantisation scheme ids `0` none · `1` int8_sym · `2` int4_sym_g128 · `3` int4_affine_g64;
* architecture id `1` (decoder-only transformer) was the only supported id; id `2` (tiny character-level MLP, documented draft value) was **not supported** and was rejected with `NOVA8007`, like any other unknown id; *(superseded 2026-11-14 by Addendum P6-A1, §16: **id `2` is the §4-shaped decoder-only Transformer — «decoder-only Transformer §4-small»**; the reader accepts ids `1` and `2`; architecture-id numbering remains an open question in the spec; ratification is the project lead's decision).*
* `ARCH_DESC` is exactly 40 bytes (9 fields + 6 zero padding); an absent `ARCH_DESC` is reported with `NOVA8007` (the architecture cannot be known, let alone supported); any other absent mandatory section is reported with `NOVA8009`;
* `WEIGHTS` is a known **optional** section (absent in external-reference mode); `META`, `ARCH_DESC`, `TENSORS` are mandatory;
* an unknown **mandatory** section is rejected with `NOVA8009` (the nearest registered mandatory-section family; sub-codes provisional per the spec's §8.3);
* EOF-bounds failures (any declared range running past end-of-file) are reported with `NOVA8003`; `NOVA8005` is reserved for overlap/order/content inconsistency; unchecked-arithmetic failures are `NOVA8006`;
* `.nvt` header layout (magic → major/minor → flags → endianness → producer_toolchain → `vocab_size` u32 → `merge_count` u32 → `section_table_offset` u64 → `section_count` u32 → `header_checksum`) is provisional; the spec fixes only the section set and the integrity rules;
* `.nvt` structural inconsistencies are `NOVA8015` (`tokenizer_invalid`); `NORMALISER` is exactly 6 bytes (`profile_id` u16, `case_fold` u8 ∈ {0,1}, `pretokenizer_rule_set_id` u16, `byte_to_unicode_version` u8);
* section-table order: the spec references a canonical section-name order that §7 does not enumerate; the fixture emits sections in file order, the reader does not depend on table order;
* reader maxima (file size, section size, section count, tensor count, vocab size, merge count, toolchain length) are **configuration**, not format constants — defaults are this reader's safety caps, overridable via `ReaderConfig` (spec §10 item 6);
* header CRCs are verified **before** any other check that reads more than the checksum stream; tensor-payload CRCs are verified in embedded mode only (external mode: offsets must be 0, payload CRCs are declared but unverifiable and are stored, never checked).

## 9. Exit criteria for P6-W1 … P6-W6 — with evidence (Phase 6 exit criteria: Met LOCALLY only)

| # | Criterion | Evidence | Result |
|---|---|---|---|
| 1 | `cargo metadata --no-deps --format-version 1` | literal run | **OK** |
| 2 | `cargo build --offline` | literal run | **0 warnings** |
| 3 | `cargo test --offline` | literal run | **900 passed; 0 failed** (788 + 53 P6-W1 + 16 P6-W2 + 10 P6-W3 + 20 P6-W4 + 13 P6-W5/W5.1; 121 suite results ok) |
| 4 | `cargo test --offline -p nova-models` / `cargo test --offline -p nova-engine` / `cargo test --offline -p nova-runtime` | literal run | **69 / 43 / 79 passed; 0 failed** (engine: forward 10 + sampling 20 + generate 13) |
| 5 | `cargo run --offline -p nova-engine --example local_probe` | literal run | the probe runs to completion on this host; **all readings are local observations** (host i5-7200U; load · prefill/s · decode/s · peak RSS · reproducibility 5/5 · full chain ok); the artefact is written to `bench/results/2026-11-14/HP-SKY/P6-W6-SYNTHETIC-001/result.json` (**gitignored**) |
| 5 | `cargo test --offline -p nova-core --test boundary` | literal run | **10 passed; 0 failed** |
| 6 | `find . -name '*.nir'` | literal run | **0** |
| 7 | prohibited-dependency greps (`llama_cpp\|torch\|tensorflow\|llvm\|inkwell`) | literal run | **0 matches** |
| 8 | specs untouched | `git diff 71603de HEAD -- TENSOR_ENGINE_SPEC.md MEMORY_ENGINE_SPEC.md MODEL_FORMAT_SPEC.md INFERENCE_ENGINE_SPEC.md spec/ decisions/` | **empty** |
| 9 | no binary fixtures committed | `find . -name '*.nvm' -o -name '*.nvt'` (excluding target) | **0** |

**Phase 6 exit criteria — project-lead review pending; all four marked Met LOCALLY only:**

| # | Criterion (from `ROADMAP.md` Phase 6 cell) | Verdict | Evidence |
|---|---|---|---|
| 1 | A model runs end to end | **Met LOCALLY — synthetic path sample, local host only** | the probe's chain run: `encode(b"01234567")` → ids → generate → decode — end to end, on this host; a path sample of random weights, never a capability; not a published result |
| 2 | Prefill and decode throughput are measured separately | **Met LOCALLY — not a benchmark** | `prefill_8_median_us` vs `generate_8_median_us` measured separately; `decode_median_us` = the difference; both rates recorded in the artefact as local observations; no absolute claim |
| 3 | Peak RSS and load time are recorded | **Met LOCALLY — not a published claim** | `peak_rss_bytes` (VmRSS before/after, the higher) and `model_load_us` (median of 7) recorded in the artefact; local observation of this host |
| 4 | The output is reproducible for a fixed seed | **Met LOCALLY — seed reproducibility, not cross-toolchain determinism** | 5/5 `generate` calls with seed 20260813 produced byte-identical token sequences (`reproducibility_ok = true`); no claim across toolchains or hardware is made |

**All four are local observations of one host on a synthetic random-weight path sample. They are not benchmarks,
not performance claims, not capability evidence, and not the 1B/4 GB research target; none of them is published.
Acceptance of Phase 6 itself is the project lead's decision, and it is not assumed.**

## 10. What P6-W1 … P6-W6 did NOT establish — explicitly

* **No inference engine.** No production inference engine exists. The forward pass, the sampler, the generation path and the paged KV cache are **live, tested code paths over the synthetic fixture** — none of them is an engine serving a model; none is evidence of any capability.
* **No inference capability.** P6-W2 tokenises, P6-W3 runs a forward pass and P6-W4 draws seeded tokens — all are **live, tested code paths over the synthetic fixture**; none is evidence of any model capability.
* **No decoding strategy.** `greedy`/`temperature`/`top_*`/`min_p` are wired (P6-W4), but there is no nucleus-aware search, no speculative decoding, no beam, no logits processor beyond the §7 chain.
* **No stop semantics, no termination policy.** There is no EOS, no `<eos>` production, no max-length policy — generation stops at `max_new_tokens`, always, by construction.
* **No acceptance claimed.** Local measurement is not evidence of Phase 6 exit; acceptance is the lead's ruling and is not assumed. The 1B/4 GB research target is not achieved or claimed, in any form, by any document in this unit.
* **No efficiency claim.** The incremental attention reads K/V from the pages with a direct O(T²·16) reassembly; `attach_sequence` allocates all pages up front; the restore path pays one extra copy-on-write page per shared prefix. **Nothing measured in P6-W6 leaves the local host; counters are counters.**
* **No cross-sequence physical sharing** — pages are not physically shared across calls; only the K/V *bytes* are reused through the registry. True physical page sharing (refcount ≥ 2 across sequences) happens only within a call via `use_prefix`. Neither executes a real model, neither is evidence of any capability, and a passing gate is not a capability claim.
* **No architecture.** P6-W3 instantiates no `INFERENCE_ENGINE_SPEC.md` §4 architecture — it is the synthetic contract fixed by the lead, byte-for-byte: no RoPE, no KV cache, no GQA, no pre-norm, no SwiGLU. `INFERENCE_ENGINE_SPEC.md` §4 stays proposed and untouched.
* **No BPE training and no merge construction.** The merge list is validated as data — never produced, never learned, never extended by this crate.
* **No chat template, no instruction format, no prompt handling.** Special tokens are matched or never matched by the declared policy; nothing here renders a prompt.
* **No capability.** The synthetic model is a path sample. No claim that NOVA AI can load, run, or serve any model is made — including any real model, this synthetic one in a "capability" sense, or the 1B/4 GB research target, which **is not achieved and is not claimed**.
* **No measurement published.** P6-W6 measures **locally on this host** and records the numbers **only** in a gitignored artefact; nothing from the measurement appears as a claim, a benchmark, or a target anywhere in the committed tree — no throughput figure, no RSS figure, no load-time figure leaves the local host. The measurements in §7 are local observations and are labelled as such, always — **no number in this report is a benchmark, a throughput figure, a latency, or a capacity**.
* **No spec ratification.** `MODEL_FORMAT_SPEC.md` stays draft-documented; `INFERENCE_ENGINE_SPEC.md` stays proposed-documented; `§7` stays proposed; `MEMORY_ENGINE_SPEC.md` stays proposed; every ADR stays as ruled.
* **No other phase.** Phase 7 remains closed. No stage of any other phase is touched. The acceptance of Phase 5 with recorded conditions (`PHASE5_REPORT.md` §15) is unchanged and governs anything Phase 6 does next.

## 11. Open items — unchanged, all tagged

| Item | Kind |
|---|---|
| O-03 — ADR-0011 numeric thresholds unratified; §7 proposed | project-lead decision |
| O-phase5-06 — §7 ratification | project-lead decision |
| O-phase3-04 — measurement publication | project-lead decision |
| O-phase4-01 — ABI binary surface | project-lead decision |
| O-phase4-02 — `mmap` | project-lead decision |
| O-phase4-03 — engine-internal §5.1 signals | project-lead decision or later phase |
| Phase 6 ratifications (model/inference formats) | project-lead decision |
| HP-ARM / NEON | Phase 10 (hardware not available here) |
| HP-MODERN actual hardware | not available (detection simulation only) |
| The 1B/4 GB research target | labelled research target; not a commitment; not claimed achieved |

## 12. Files delivered (this unit)

* `crates/nova-models/{Cargo.toml, src/lib.rs, src/nvm.rs, src/nvt.rs, src/fixture.rs}` — the crate (P6-W1)
* `crates/nova-models/src/tokenizer.rs` — the native byte-level BPE tokenizer and the streaming encoder (P6-W2)
* `crates/nova-models/tests/{common/mod.rs, roundtrip.rs, corruption.rs, boundary.rs, tokenizer.rs}` — the suites
* `crates/nova-engine/{Cargo.toml, src/lib.rs, src/forward.rs, tests/forward.rs}` — the synthetic forward pass (P6-W3)
* `crates/nova-engine/src/sample.rs` — the seeded sampler (P6-W4)
* `crates/nova-engine/tests/sampling.rs` — the P6-W4 suite (20 tests)
* `crates/nova-engine/src/generate.rs` — prefill/decode with the paged KV cache (P6-W5); unified `K == V == q` (P6-W5.1)
* `crates/nova-engine/src/forward.rs` — the synthetic forward pass (amended to row-causal attention by P6-W5.1)
* `crates/nova-engine/tests/generate.rs` — the P6-W5/W5.1 suite (13 tests)
* `crates/nova-engine/examples/local_probe.rs` — the P6-W6 local-measurement example (never run in CI)
* `Cargo.toml`, `Cargo.lock` — workspace membership (P6-W1; unchanged for P6-W2 — no dependency changes; `nova-engine` added for P6-W3)
* `PHASE6_REPORT.md` — this report (v0.7)
* `STATE.md`, `ROADMAP.md`, `DOCUMENT_MANIFEST.md` — ledger sync (Phase 6 opened; §45–§51)

## 13. Rule of engagement for the project lead

Review this v0.7 and the P6-W6 gate evidence. The project lead rules on Phase 6 acceptance — this unit does not open it. The 1B/4 GB research target is not achieved or claimed. Phase 7 remains closed regardless.

## 14. Explicit statement

**Phase 6 opened by explicit project-lead order, 2026-11-14. P6-W1 (containers and read-validation, synthetic fixture), P6-W2 (the native byte-level BPE tokenizer), P6-W3 (the synthetic forward pass — attention row-causal as unified by P6-W5.1), P6-W4 (the seeded sampler), P6-W5 (prefill/decode with the paged KV cache), P6-W5.1 (the unified `K == V == q` contract — `forward()` ≡ generate, bit for bit, Δmax = 0.0) and P6-W6 (the local measurement on HP-SKY — **local only**, artefact gitignored, nothing published) executed. No inference capability is implemented or claimed — not for this path, not for any §4 architecture. **The 1B/4 GB research target is not achieved or claimed. Phase 6 acceptance is the project lead's decision and is not assumed. Phase 7 remains closed.**

## 15. Phase 6 acceptance — project lead, 2026-11-14 (with recorded conditions)

**Decision (verbatim):** «قرار قائد المشروع — Phase 6: مقبولة بشروط مسجلة (2026-11-14).
قُبلت Phase 6 (Model Format and Inference) بناءً على فحص مستقل (P6-VERIFY): بناء نظيف 0 warnings،
900 اختبار ناجح و0 فاشل، 335 ملف متتبع، لا artefact قياس ملتزم، لا تعديل على أي spec أو ADR.
الشروط:
1. النموذج synthetic path sample فقط. لا inference capability، ولا قدرة على تحميل أو تشغيل أي نموذج حقيقي.
2. بنود §4 من INFERENCE_ENGINE_SPEC (pre-norm، RoPE، SwiGLU، GQA، EOS، أوزان حقيقية) غير منفّذة أو جزئية.
   قرار الهيكل الذي سيُدرَّب في Phase 7 يُحسم بقرار صريح قبل فتح Phase 7.
3. هدف 1B/4GB يبقى research target ولا يُدّعى تحقيقه.
4. MODEL_FORMAT_SPEC وINFERENCE_ENGINE_SPEC وTENSOR_ENGINE_SPEC §7 تبقى غير مصدّقة، والبنود المفتوحة
   (O-03، O-phase3-04، O-phase4-01/02/03، O-phase5-06) بلا تغيير.
5. كل القياسات ملاحظات محلية غير منشورة وليست claims.
6. Phase 7 تبقى مغلقة حتى أمر صريح من قائد المشروع.»

**Evidence at this commit:** 900 passed, 0 failed; 0 warnings; 335 tracked files; the independent audit
(P6-VERIFY) verified the gates recorded in §9; no measurement artefact is committed; no spec or ADR was modified.
**What this section does not do.** It does not amend any ADR, any spec (MODEL_FORMAT_SPEC.md and
INFERENCE_ENGINE_SPEC.md stay a draft and a proposed respectively), or the historical record of §1–§14 —
those remain exactly as delivered, including their honest «open / Met LOCALLY only» phrasing.
The conditions above are the binding constraints of this acceptance.

## 16. Phase 6 Addendum — P6-A1 real §4-shaped fixture (random weights)

**Addendum, 2026-11-14 — after the acceptance recorded in §15. This section does not amend, reopen or supersede §15. The acceptance stands exactly as recorded there, including its six conditions. Phase 7 remains closed until the project lead explicitly opens it.**

**What the project lead ordered.** «Addendum to Phase 6»: build the §4-shaped random fixture — a `.nvm` container sized after §4 of `INFERENCE_ENGINE_SPEC.md` — with a fixed seed and random weights; a path sample only; no forward pass, no sampling, no RoPE computation, no measurements; no capability claim.

**What this unit delivered.** Architecture id `2` («decoder-only Transformer §4-small»; **provisional** — id `1` remains the synthetic tiny). Hidden 64 · 4 blocks · 4 attention heads · 2 key/value heads (grouped-query attention) · head dimension 16 · FFN width 256 · vocabulary 262 (unified with the byte-level BPE tokenizer) · tied embeddings (`tying_flags` bit 0 = 1 — there is no `lm_head.weight`) · `quant_scheme_id = 0` · fixed 40-byte `ARCH_DESC` layout unchanged (`block_count=4, head_count=4, head_dim=16, kv_head_count=2, ffn_width=256` as u32 ×5, `norm_type=1` RMSNorm and `position_type=1` RoPE as provisional u16 ×2, `vocab_size=262` u32, `tying_flags=1` u32, `quant_scheme_id=0` u16, zero padding). Weights: **random** (Gaussian, scale `1/sqrt(fan_in)` where `fan_in` is the last axis of each tensor's shape — no zebrane, no zero-init), drawn from splitmix64(seed); the reference seed is 20260813. `parameter_count = 263,104`, asserted by test. Sections `META → ARCH_DESC → TENSORS → WEIGHTS`, 8-byte aligned, CRC32C per section and per tensor payload, as on the synthetic path. `max_positions = 64` is a fixture constant only — not a container field (the 40-byte `ARCH_DESC` layout is unchanged). `architecture_id = 2` is provisional and any ratification is the project lead's decision; nothing here ratifies anything.

**Files.** `crates/nova-models/src/fixture.rs` (additive: `REAL_*` constants, `REAL_TOOLCHAIN`, `RealModelVariant`, `build_real_model`, `build_real_model_variant`; the synthetic design and its bytes are untouched — pinned by test with an FNV-1a tripwire), `crates/nova-models/src/nvm.rs` (architecture ids `1` and `2` are supported by the reader; the stale draft constant `ARCHITECTURE_TINY_CHAR_MLP` is removed — id `2` is now the §4-shaped id; any other id is rejected with `NOVA8007`), `crates/nova-models/src/lib.rs` (documentation), `crates/nova-models/tests/real_model.rs` (11 new tests, including the deliberately broken variants: `MissingArchDescriptor` and `ArchitectureIdUnknown` refused by the reader with `NOVA8007`; `MissingTensor` refused with `NOVA8009` and `WrongTensorShape` refused with `NOVA8007` by the **test-local** §4-small contract check, which the reader cannot perform; the same-volume shape swap passes the reader and is pinned as such).

**What this unit did NOT do.** No forward pass, no sampling, no RoPE computation, no attention arithmetic, no tensor arithmetic of any kind, no measurement of any kind. No binary fixture is committed. No spec or ADR is modified (`MODEL_FORMAT_SPEC.md` remains a draft, `INFERENCE_ENGINE_SPEC.md` a proposed, `TENSOR_ENGINE_SPEC.md` §7 unratified). No quantisation. No training. No inference capability is implemented or claimed — §4 remains **unimplemented**: pre-norm structure, RMSNorm wiring, RoPE, SwiGLU, GQA, EOS and the vocab-262 chain are P6-A2…P6-A8 work. The 1B/4 GB research target is not achieved or claimed.

**Verification at this commit.** 0 warnings (workspace build); **911 passed, 0 failed** (900 before this unit + 11 new); `nova-models` green (80 tests across its suites); `nova-core --test boundary` 10 passed; `.nvm`/`.nvt` outside `target/` = 0; no `.nir` anywhere; spec diffs empty; no measurement artefact committed; `stash@{0}` and `stash@{1}` untouched; no capability claim.

**Reading order note.** §15 (acceptance) is frozen verbatim. This §16 is the only text this unit adds. The two must not be read as one decision: §15 accepted Phase 6 under its conditions; §16 records a subsequent addendum unit that implements nothing of §4 and claims nothing beyond its own bytes.

**Architecture id `2` — provenance and open numbering (recorded 2026-11-14 by DOC-OPEN-ITEMS).** The specification draft distinguishes the first training target — «a tiny character-level MLP … marked by a distinct architecture id» — from the first supported architecture (`MODEL_FORMAT_SPEC.md` §3.4, line 92); the numbering of architecture ids, and whether an id is assigned centrally or by the producing toolchain, is an **open question** in the same document (`MODEL_FORMAT_SPEC.md` §10, item 3, line 220). The reader carried the draft constant `ARCHITECTURE_TINY_CHAR_MLP = 2` before this unit; **P6-A1 removed it** (see *Files* above) and id `2` was registered as **provisional** for the §4-shaped decoder-only Transformer («decoder-only Transformer §4-small»), id `1` remaining the synthetic tiny architecture. §8 of `MODEL_FORMAT_SPEC.md` was not modified by this note — and, as recorded here for precision, it never carried the MLP reference; the two passages above are the exact ones. Architecture-id numbering remains an open question in the specification; any ratification is the project lead's decision.

## 17. Phase 6 Addendum — P6-A2 the §4 real forward pass (path sample; causal; tied embeddings)

**Addendum, 2026-11-14 — after the acceptance recorded in §15 and after P6-A1 (§16). This section does not amend, reopen or supersede §15, and it does not build on §16 beyond using its fixture. The acceptance stands exactly as recorded in §15, including its six conditions. Phase 7 remains closed until the project lead explicitly opens it.**

**What the project lead ordered.** «P6-A2 فقط من Addendum to Phase 6 — المسار الأمامي الحقيقي (§4) على النموذج العشوائي §4-shaped — `forward_real` فقط. لا KV cache. لا sampling. لا EOS. لا قياسات.» A real forward pass on the §4-shaped random fixture; no KV cache; no sampling; no EOS; no measurements; no tokenizer wiring.

**What this unit delivered.** `crates/nova-engine/src/real_forward.rs` — `RealModel::load`/`from_bytes` (through `nova_models::nvm::ModelInventory`; architecture id **2** enforced — id `1` is refused with `NOVA8007`), `forward()` and `forward_scalar_reference()` (test-only). The computation is the literal §4 contract of `INFERENCE_ENGINE_SPEC.md` §4: embed lookup `h = embed[ids]` → per block, **pre-norm** `rmsnorm(h, norm[L].attn.weight, eps = 1e-6)` → Q/K/V projections (`q = hn·W_qᵀ` [T,64], `k/v = hn·W_k/vᵀ` [T,32]) → **RoPE on q and k only** (per dimension pair `(2i, 2i+1)`, `angle = position · 10000.0^(−2i/16)`, i ∈ 0..7 — the derivation lives in code; the spec carries no numeric parameter table, so `theta` and `eps` are provisional) → **grouped-query causal attention** (explicit mapping: q heads 0,1 → kv head 0, q heads 2,3 → kv head 1; `scores = q·kᵀ · (1/√16)`, row i covers only j ≤ i — the causal mask is applied as a row window, no leak) → `o = concat(heads)·W_oᵀ` → residual (no norm inside the block) → **pre-norm** FFN: `gate = hn2·W_gateᵀ`, `up = hn2·W_upᵀ`, `z = swiglu(gate, up)` (`= gate · silu(up)`, exactly as `nova-tensor` `act.swiglu`) → `down = z·W_downᵀ` → residual → final `rmsnorm` → tied output projection `logits = h·embedᵀ` — `[T, 262]`. Every arithmetic step goes through `nova-tensor` (`Policy::Auto`, `ReduceOrder::Deterministic`): GEMMs via `gemm_blocked`, softmax via `dispatch_act`, RMSNorm via `dispatch_rms_norm`, RoPE via `dispatch_rope_apply`, residuals via `dispatch_arith`. The attention block composes the primitives with an explicit causal window per row (the same idiom as the synthetic path); `attn.grouped` exists in `nova-tensor` and is tested there, and is deliberately not used here. **No KV cache. No sampling. No EOS. No tokenizer wiring. No measurement of any kind.**

**Verification at this commit.** The dispatched path and the scalar reference agree **bit for bit** (`real_forward_matches_scalar_reference_bitwise`, ids `[7]`, `[7,11]`, `[1,5,9,13,17,21,3,8]`); the causal row identity holds (row 0 of a multi-token forward equals the single-token forward's row); the final norm is demonstrably on the path (in-place zeroing of `final_norm.weight` with re-sealed CRCs zeroes all logits — both paths); same ids ⇒ same logits; determinism across fixture rebuilds; every `nova-tensor` refusal propagates. Tests: 0 warnings (workspace build); **920 passed, 0 failed** (911 + 9); `nova-engine` **52 passed**; `nova-models` **80**; `nova-core --test boundary` **10**; `.nvm`/`.nvt` outside `target/` = 0; no `.nir`; spec diffs empty; no measurement artefact committed; `stash@{0}` and `stash@{1}` untouched.

**Files.** `crates/nova-engine/src/real_forward.rs` (new — the §4 path), `crates/nova-engine/src/lib.rs` (module + `RealModel` re-export; the synthetic path in `forward.rs`/`generate.rs`/`sample.rs` is untouched), `crates/nova-engine/tests/real_forward.rs` (new — 9 tests).

**What this unit did NOT do.** No KV cache (prefill/decode remain synthetic), no sampling, no EOS, no tokenizer wiring, no measurement, no capability claim; the §4 architecture is exercised on **random weights** — this is not a trained model and no model quality, scale or 1B/4 GB target is implied. No spec or ADR is modified (`MODEL_FORMAT_SPEC.md` stays draft, `INFERENCE_ENGINE_SPEC.md` proposed, `TENSOR_ENGINE_SPEC.md` §7 unratified). `REAL_RMSNORM_EPS` and `REAL_ROPE_THETA` are provisional. §4 is implemented for the first time on a path sample — "implemented", not "validated"; nothing is claimed about any §4 production system.

**Reading order note.** §15 (acceptance) is frozen verbatim. §16 and this §17 are additive addenda. None of the three is one decision: §15 accepted Phase 6 under its six conditions; §16 recorded the P6-A1 fixture; §17 records the P6-A2 forward pass. **Phase 7 remains closed.**

## 18. Phase 6 Addendum — P6-A4 real generate path with paged KV (K≠V, RoPE pre-write)

**Addendum, 2026-11-14 — after the acceptance recorded in §15, after P6-A1 (§16) and P6-A2 (§17). This section does not amend, reopen or supersede §15, and it builds on §16 and §17. The acceptance stands exactly as recorded in §15, including its six conditions. Phase 7 remains closed until the project lead explicitly opens it.**

**What the project lead ordered.** «P6-A4 فقط من Addendum to Phase 6 — التوليد على النموذج الحقيقي بمسكّنات KV حقيقية (K≠V)، مع paged KV cache» — the paged KV cache of `INFERENCE_ENGINE_SPEC.md` §6 wired literally (paged pages · token-sized pages · content-hash prefix sharing · copy-on-write · LRU eviction · budget charging), RoPE **before** storage, K ≠ V. No EOS, no tokenizer wiring, no measurement, no capability claim.

**What this unit delivered.** `crates/nova-engine/src/real_generate.rs` — `generate_real`, `generate_real_with_budget` (session envelope; refused with `NOVA4001` before any page is allocated) and `generate_real_with_trace` (test-only), reusing the P6-A2 numeric path exactly (same kernels, same scales, same `ReduceOrder::Deterministic` single-K-block order). Per position: `K = rope(rmsnorm(h)·W_kᵀ)` (stored RoPE'd), `V = rmsnorm(h)·W_vᵀ` (stored raw); the cache is `KvCacheConfig { layers: 4, heads: 2 (kv_heads), head_dim: 16, dtype: F32, kv_quant: None, page_tokens: 4 }` — 256 f32 per position, one 4-token page = **4096 bytes**. Prefix sharing is the synthetic path's mechanism verbatim (model-level content-hash registry, all-or-nothing restore, COW of restored pages before their first write; `pages_shared` counts restored pages). Teardown is explicit; the ledger is empty on success (`resident_bytes_final == 0`). Sampling is the P6-W4 seeded sampler (`splitmix64`); `temperature == 0.0` selects greedily with the first-max tie-break ruling of 2026-11-14. **No EOS and no semantic stop** — generation stops at `max_new_tokens`, always.

**Page-size correction (recorded honestly).** The order text carried the figure «512 bytes per position / 2 KiB per page / × 2048», which is arithmetically inconsistent with the very `KvCacheConfig` the same order mandates (`page_bytes()` computes `2 × 4 × 2 × 16 × 4 B × 4 tokens = 4096`). The mandated **config** is authoritative; the derived numbers were corrected to **1024 bytes per position / 4096 bytes per page**. The test asserts `pages × 4096`. No other figure was changed.

**Files.** `crates/nova-engine/src/real_generate.rs` (new), `crates/nova-engine/tests/real_generate.rs` (new — 12 tests), `crates/nova-engine/src/lib.rs` (module + re-exports), `crates/nova-engine/src/real_forward.rs` (**only**: the `RealModel` fields became `pub(crate)`, mirroring the synthetic path's `SyntheticModel`, and a `pub(crate) prefix_cache: RefCell<real_generate::PrefixCache>` field was added so the model-level prefix registry can persist across calls — no semantic, contract, test-visible or numeric change; `real_forward.rs`'s computation is untouched).

**Verification at this commit.** 0 warnings (workspace build); **932 passed, 0 failed** (920 + 12); `nova-engine` **64 passed**; `nova-runtime` **79 passed** (unchanged); `nova-models` **80 passed** (unchanged); `nova-core --test boundary` **10 passed**; `.nvm`/`.nvt` outside `target/` = 0; no `.nir`; spec diffs empty; no measurement artefact committed; `stash@{0}` and `stash@{1}` untouched.

**Numerical equivalence — measured, not bounded.** The incremental (cached) path and the one-shot `forward()` agree **bit for bit**: prefill positions match the full forward's rows exactly; every decode step matches the corresponding prefix row exactly; every prefix `1..=4` matches `forward()` exactly. These are the suite's `prefill_logits_match_full_forward_bitwise`, `incremental_decode_matches_one_shot_bitwise` and `incremental_and_forward_agree_on_every_step`.

**What this unit did NOT do.** No KV-cache quantisation (F32 only, ever), no EOS, no tokenizer wiring, no measurement of any kind, no capability claim; the §4 path runs on **random weights**. No spec or ADR is modified (`MODEL_FORMAT_SPEC.md` stays draft, `INFERENCE_ENGINE_SPEC.md` proposed, `TENSOR_ENGINE_SPEC.md` §7 unratified). §6's paged layout / prefix sharing / COW / LRU are exercised in the limits of this path only — sliding-window and quantised KV are out of scope. The 1B/4 GB research target is not achieved or claimed.

**Reading order note.** §15 (acceptance) is frozen verbatim. §16, §17 and this §18 are additive addenda. None of the four is one decision: §15 accepted Phase 6 under its six conditions; §16 recorded P6-A1; §17 recorded P6-A2; §18 records P6-A4. **Phase 7 remains closed.**

## 19. Phase 6 Addendum — P6-A6 EOS stop + the full chain (bytes → BPE → generate → decode)

**Addendum, 2026-11-14 — after the acceptance recorded in §15, after P6-A1 (§16), P6-A2 (§17) and P6-A4 (§18). This section does not amend, reopen or supersede §15, and it builds on §16–§18. The acceptance stands exactly as recorded in §15, including its six conditions. Phase 7 remains closed until the project lead explicitly opens it.**

**What the project lead ordered.** «P6-A6 فقط من Addendum to Phase 6 — EOS وشروط التوقف + السلسلة الكاملة (bytes → BPE → generate → decode) على المسار الحقيقي» — EOS and stop conditions wired to the tokenizer's special-token table, and the full chain over the real path. No capability claim, no publication, no measurement, no Phase 7.

**What this unit delivered.** `crates/nova-engine/src/real_generate.rs` gained `eos_id: Option<u32>` on `generate_real`, `generate_real_with_budget` and `generate_real_with_trace` (all pre-existing call sites pass `None`; behaviour unchanged). The EOS semantics are exact: the sequence stops only when a token **sampled by the decoder** equals `eos_id` — the emitted EOS token terminates generation and no further token is produced; `decode_steps = new_tokens − 1` (fewer when EOS stops it early). A prompt that **contains** `eos_id` does not stop generation; the stop applies only to sampled tokens. `eos_id = None` means no stop before `max_new_tokens`. There is no other stop condition. `crates/nova-engine/src/full_chain.rs` (new) implements the chain verbatim: `ids = tokenizer.encode(bytes)` → `eos_id = tokenizer.specials().iter().find(|s| s.name == "<eos>").map(|s| s.id)` — **derived from the tokenizer's special-token table at call time; never a hand-written id** (unlike a tokenizer without a `<eos>` special, which yields `None`: no stop) → `generate_real(model, &ids, cfg, seed, max_new_tokens, eos_id)` → `tokenizer.decode(&generated_ids)` — the generated ids only, never the input. No fallback exists anywhere; a stage that fails refuses with its own registered code (`NOVA2002` / `NOVA2104` / `NOVA8015`).

**Verification at this commit.** 0 warnings (workspace build); **939 passed, 0 failed** (932 + 7); `nova-engine` **71 passed** (64 + 7); `nova-models` **80 passed** (unchanged); `nova-core --test boundary` **10 passed**; `.nvm`/`.nvt` outside `target/` = 0; no `.nir`; spec diffs empty; no measurement artefact committed; `stash@{0}` and `stash@{1}` untouched.

**Files.** `crates/nova-engine/src/full_chain.rs` (new), `crates/nova-engine/tests/full_chain.rs` (new — 7 tests), `crates/nova-engine/src/real_generate.rs` (additive: `eos_id` parameter + EOS stop branch + `decode_steps` semantics + docs), `crates/nova-engine/tests/real_generate.rs` (call sites pass `None`), `crates/nova-engine/src/lib.rs` (module + re-exports). `crates/nova-models` untouched — the tokenizer was used exactly as delivered by P6-W2.

**Honest execution notes.** (a) The first draft of the determinism test asserted equality of `pages_allocated` across two chain runs — it failed (7 vs 8) because the second run restores the prefix and copy-on-writes the shared tail page by design; the assertion now covers the byte artefacts (input bytes, ids, output bytes, tokens) and pages_shared instead. (b) The EOS case is proven with a synthetic seed: probe the greedy token, then pass it as `eos_id` — generation stops immediately after that token, and the stopped prefix equals the unstopped prefix bitwise. (c) `decode_steps == 0` for the single-token EOS stop, because the first token comes from prefill's logits.

**What this unit did NOT do.** No capability is claimed; the output bytes are a random-weight walk, not text anyone should read; no publication, no measurement of any kind; no quantised KV; no sliding window; no tokenizer change; no spec or ADR is modified (`MODEL_FORMAT_SPEC.md` stays draft, `INFERENCE_ENGINE_SPEC.md` proposed, `TENSOR_ENGINE_SPEC.md` §7 unratified). `eos_id` comes from the tokenizer's table — it is not a hand-written constant anywhere in this unit, including the tests.

**Reading order note.** §15 (acceptance) is frozen verbatim. §16, §17, §18 and this §19 are additive addenda. **Phase 7 remains closed.**

## 20. Phase 6 Addendum — P6-A8 local probe of the real §4-shaped fixture (HP-SKY, local only)

**Addendum, 2026-11-14 — after the acceptance recorded in §15, after P6-A1 (§16), P6-A2 (§17), P6-A4 (§18) and P6-A6 (§19). This section does not amend, reopen or supersede §15, and it builds on §16–§19. The acceptance stands exactly as recorded in §15, including its six conditions. Phase 7 remains closed until the project lead explicitly opens it.**

**What the project lead ordered.** «P6-A8 فقط من Addendum to Phase 6 — العينة المحلية للنموذج الحقيقي (§4-shaped) على HP-SKY — قياس محلي، غير منشور» — a local probe of the §4-shaped fixture on this host; never published; never committed; the artefact stays gitignored.

**What this unit delivered.** `crates/nova-engine/examples/real_probe.rs` (run with `cargo run --offline -p nova-engine --example real_probe`; **never run in CI, never a test**). The workspace `nova-engine` gains no new dependency — the example reads host facts through `nova-core::procfs` via a **dev-dependency** (examples build with dev-dependencies; production `nova-engine` does not depend on `nova-core`). The fixture is built in a temp dir (`build_real_model(20260813)`); no binary fixture is committed. What it probed (all `Instant`; all medians; every number a **local observation on this host**):

1. **host capture** — `Intel(R) Core(TM) i5-7200U CPU @ 2.50GHz` · `Linux 6.18.55-200.lts.nobara.fc44.x86_64` · `MemTotal` = 16,224,704 kB · `nproc` = 4 · seed `20260813`.
2. **`model_load_us`** — median of 7 × `RealModel::load` (local observation).
3. **`prefill_8_median_us`** — median of 30 × `forward(8 tokens)` (local observation).
4. **`generate_8_median_us`** — median of 20 × `generate_real(prompt 8 → max_new=8)`; **`decode_median_us`** = `generate_8_median_us − prefill_8_median_us`; **`prefill_positions_per_s`** and **`decode_tokens_per_s`** derived and recorded as given (the first token comes from prefill's last position; 7 decode steps follow — documented in the example).
5. **`peak_rss_bytes`** — `VmRSS` before vs after, the higher, via `nova_core::procfs::vmrss_bytes()`.
6. **Reproducibility** — 5 × `full_chain` with the same seed (`full_chain(b"01234567", …)`): **5/5 generated token sequences byte-identical** (`reproducibility_ok = true`).
7. **Full chain probe** — the same chain end to end: **works on this host** (`full_chain_ok = true`).

**No measured value is printed in this section.** Every number lives only in `bench/results/2026-11-14/HP-SKY/P6-A8-REAL-001/result.json` — **gitignored, never committed, never published.** Contents: `run_id` (FNV-1a-64 over the seed + measurements), `host`, `seed`, `measurements`, `reproducibility_ok: true`, `full_chain_ok: true`, and the caveats — *synthetic random-weight path sample; never a model in any capability sense; local observation on one host; not a published claim; no absolute determinism across toolchains is claimed*. `cargo test` was not modified: **939 passed, 0 failed**, of which **not one** measures anything.

**Files.** `crates/nova-engine/examples/real_probe.rs` (new). No production file was modified; the synthetic path (`forward`/`generate`/`sample`, `local_probe.rs`) is untouched; `nova-models`, `nova-tensor`, `nova-runtime` untouched.

**What this unit did NOT do.** No capability is claimed — the weights are random, the tokens are noise, and the 1B/4 GB research target remains a **research target, unproven and unclaimed**. No number from `bench/results/` was committed or published; nothing is referenced anywhere as a measurement of this path; no spec or ADR is modified (`MODEL_FORMAT_SPEC.md` stays draft, `INFERENCE_ENGINE_SPEC.md` proposed, `TENSOR_ENGINE_SPEC.md` §7 unratified); Phase 7 remains closed.

**Reading order note.** §15 (acceptance) is frozen verbatim. §16–§20 are additive addenda. None of the five is one decision with §15. **Phase 7 remains closed.**

## 21. Phase 6 Addendum — closure record (2026-11-14)

**Closure record, 2026-11-14 — after the acceptance recorded in §15 and after §16–§20. This section does not amend, reopen or supersede §15, P6-ACCEPT, or any part of §1–§20. The acceptance stands exactly as recorded in §15, including its six conditions. Phase 7 remains closed until the project lead explicitly opens it.**

### 21.1 The units, in the order they landed

| Unit | Scope | Commit | Tests at delivery | Tracked files at delivery |
|---|---|---|---|---|
| P6-A1 | §4-shaped random fixture (`.nvm` id **2**, GQA shapes, tied embeddings, `parameter_count` 263,104, splitmix64(20260813), Gaussian 1/√fan_in) | `c87cb26` | **911 passed** (900 + 11) | **336** |
| P6-A2 | the §4 real forward pass (pre-norm + RMSNorm + RoPE + GQA + SwiGLU, tied embeddings, causal; scalar reference bitwise-equal) | `52a28e8` | **920 passed** (911 + 9) | **338** |
| P6-A4 | real-path generation over the paged KV cache (K≠V, RoPE before storage, 4-token pages of 4096 B, prefix sharing + COW, LRU, budget charging; incremental ≡ one-shot, bit for bit) | `38770e3` | **932 passed** (920 + 12) | **340** |
| P6-A6 | EOS stop (derived from the tokenizer's special-token table; prompt-borne EOS never stops) + the full chain (bytes → native BPE → generate → decode) | `6c3f0a2` | **939 passed** (932 + 7) | **342** |
| P6-A8 | local probe of the real §4-shaped fixture on HP-SKY (median timings, peak RSS, 5/5 reproducible; artefact gitignored; local observation only; not published) | `3bc7c55` | **939 passed** (unchanged — no test measures anything) | **343** |

Delivered as **separate units and commits**: P6-A1 → P6-A2 → P6-A4 → P6-A6 → P6-A8 (the five commits listed, in that order).
**Units P6-A3 (SwiGLU), P6-A5 (GQA) and P6-A7 (vocab-262 wiring) were never separate commits and are recorded here honestly as subsumed:** P6-A3's scope shipped inside P6-A2 (`52a28e8`) — the SwiGLU gate/up/down projections and `act.swiglu` are exercised in `real_forward` and covered by the bitwise suite. P6-A5's scope was present from P6-A2 (`kv_heads = 2`, GQA shapes, explicit q-head→kv-head mapping `0,1→0 · 2,3→1`) and confirmed end-to-end in P6-A4 (`38770e3`) — the KV page layout stores exactly `kv_heads × head_dim` per K/V per layer, and the GQA mapping is pinned by the attention block and the page-geometry tests. P6-A7's scope shipped inside P6-A2 (vocabulary 262 end to end, tied embeddings, `id < 262` refusal semantics) and P6-A6 (`6c3f0a2`) — the full chain runs the byte-level BPE tokenizer over arbitrary bytes against the real path. No separate commits exist for these three; nothing was retroactively renamed.

### 21.2 What the Addendum established — plainly

* **The §4-shaped architecture is buildable, computable and generative on this machine — as a path sample of random weights.** The `.nvm` container loads and validates; pre-norm blocks execute; RoPE rotates the q/k projections; grouped-query attention computes with 2 KV heads; SwiGLU feeds forward; tied embeddings produce logits over 262 ids; the paged KV cache stores K (RoPE'd) and V (raw) distinctly; generation emits token sequences; the full chain round-trips bytes through the native BPE tokenizer.
* **The acceptance stands frozen.** §15 (project lead, 2026-11-14) is untouched by this closure: conditions 1–6 hold verbatim (synthetic/random path sample; no capability; 1B/4 GB research target unproven and unclaimed; specs unratified; measurements local and unpublished; Phase 7 closed).
* **No model runs here.** The weights are random Gaussian draws from a fixed seed; the emitted bytes are noise; there is no trained, usable or meaningful output; no capability is implemented or claimed — not loading, not generating, not quality, not speed.
* **The 1B/4 GB research target remains a research target — unproven and unclaimed.**
* **All measurements are local-only observations on this host (HP-SKY); none is published; none is a claim about any other host.**

### 21.3 What remains — honestly

* **No real model exists in this repository.** No weights were trained or downloaded; nothing here can produce text anyone should read.
* **Training is the prerequisite that does not exist yet.** The §4-shaped path is a substrate, not a product; making a model from it is separate work with its own gates (Phase 7 territory), which is why this Addendum changes nothing about Phase 7's status.
* **Specs remain unratified** (`MODEL_FORMAT_SPEC.md` draft · `INFERENCE_ENGINE_SPEC.md` proposed · `TENSOR_ENGINE_SPEC.md` §7 unratified); every provisional id and parameter is recorded as provisional; ratification, if ever, is the project lead's decision.
* **Phase 7 remains closed** until the project lead explicitly orders it.

### 21.4 The state of the record

939 passed, 0 failed; 343 tracked files; the artefact set of this Addendum is recorded per unit in §16–§20 and in `DOCUMENT_MANIFEST.md` §54–§58; `STATE.md` carries the ledger rows through `T-314` (this closure adds `T-315`); `stash@{0}` and `stash@{1}` remain untouched; no `.nvm`/`.nvt` is committed; no spec, no ADR, no tolerance changed; **no acceptance was re-opened, amended or superseded**.

**Now only training remains — and Phase 7 stays closed until the project lead explicitly orders it.**

**Reading order note.** §15 (acceptance) is frozen verbatim. §16–§21 are additive addenda and this closure record. None of them is one decision with §15. **Phase 7 remains closed.**

## 22. P6-RAT — §7 ratified (2026-11-14)

**Decision of the project lead, 2026-11-14 (verbatim): «أصادقه الآن كما هو»** — `TENSOR_ENGINE_SPEC.md` §7 is ratified **as-is**. No value in the table moved; no row was added, removed or widened; no tolerance was widened to accommodate anything.

**The three spec lines changed (and only these):**

| Line | Before | After |
|---|---|---|
| `TENSOR_ENGINE_SPEC.md` line 5 | `**Status:** Proposed — awaiting ratification` | `**Status:** Ratified — project lead, 2026-11-14` |
| `TENSOR_ENGINE_SPEC.md` line 10 (Phase-0 note) | «Every numeric value in §7 is a *proposed tolerance policy parameter*, not a result.» | «§7 was ratified by the project lead on 2026-11-14 — every numeric value in §7 is a *ratified tolerance value*, not a result.» |
| `TENSOR_ENGINE_SPEC.md` §7.1 preamble, line 169 | «The values below are **proposed tolerance policy parameters** — specification values, not measurements — ratified independently of any benchmark result.» | «The values below are **ratified tolerance values** — specification values, not measurements — ratified by the project lead on 2026-11-14, independently of any benchmark result.» |

**What this closes — and what it does not.** `O-phase5-06` (§7 tolerance table proposed, not ratified) is **closed**. `O-03` (the numeric thresholds of `ADR-0011`) remains **open** — a separate decision the lead explicitly kept out of this ratification. The other specifications remain exactly as they were: `MODEL_FORMAT_SPEC.md` draft · `INFERENCE_ENGINE_SPEC.md` proposed · `MEMORY_ENGINE_SPEC.md` proposed · `TENSOR_ENGINE_SPEC.md` §7 now **ratified** (status line), with every other section of that document unchanged.

**What this section does NOT do.** No code was touched, nothing measured, nothing published, no tolerance was moved, no acceptance was re-opened. §15 of every report is untouched — the historical «proposed §7» wording inside the acceptance conditions and Addenda is the record as it was written at the time and is **not** retroactively edited; the ratification lifts only the *current* status of the specification. Phase 7 remains closed until the project lead explicitly orders it.

**Verification at this commit.** `git diff -- TENSOR_ENGINE_SPEC.md` shows exactly the three lines above; the §7 table is byte-identical; `cargo test --offline --workspace` = **942 passed, 0 failed** (unchanged); **343→344 tracked** (unchanged in this unit); `stash@{0}` and `stash@{1}` untouched; Phase 7 remains closed.

**Reading order note.** §15 (acceptance) is frozen verbatim. §16–§21 are additive addenda and the Addendum closure record. This §22 records a ratification decision only. **Phase 7 remains closed.**


## 23. Addendum P6-A10 — the engine is generalized: dimensions from `ARCH_DESC`, not constants (2026-11-15)

**Ordered as P6-A10** (project lead, 2026-11-15: «نعم — نفذ P6-A10 الآن» — explicit). Scoped deliberately: **infrastructure only**. No GGUF reader, no converter, no measurement, no change to anything about NOVA-1 itself — the `.nvm` fixture is unchanged, the format's 40-byte `ARCH_DESC` layout is unchanged, wrong architecture ids are still refused, **§15 stands frozen**.

**The project-lead constraints (recorded, not reinterpreted).** id 2 stays «§4-shaped» (hidden 64 · 4 blocks · 4 heads · 2 kv heads · head_dim 16 · ffn 256 · vocab 262 · tied); no other dimensions are introduced in the product; the only change is that the engine reads the container instead of compiled-in constants.

**What changed (crate `nova-engine` only).**

* `real_forward.rs` — every `REAL_*` dimension constant removed from production code (`REAL_HIDDEN` · `REAL_LAYERS` · `REAL_HEADS` · `REAL_KV_HEADS` · `REAL_HEAD_DIM` · `REAL_FFN_WIDTH` · `REAL_VOCAB` · `REAL_KV_WIDTH`); `REAL_RMSNORM_EPS` and `REAL_ROPE_THETA` are kept (provisional, non-dimensional). At load time, `RealModel::from_bytes` derives everything from the container's `ARCH_DESC`: `layers` ← `block_count` · `heads` ← `head_count` · `kv_heads` ← `kv_head_count` · `head_dim` · `ffn_width` · `vocab` ← `vocab_size`; **`hidden` is not an `ARCH_DESC` field** — it is derived as `head_count × head_dim` (= 64 for the id-2 fixture); `kv_width` = `kv_heads × head_dim`; tying/position/norm ids recorded. KV page geometry is computed at load, not constants: `kv_elems_per_token = 2 × layers × kv_heads × head_dim` (= 256) · `kv_elems_per_page` (= 1024) · **`kv_page_bytes`** (= **4096**, fp32). The mandated fields `hidden`, `layers`, `heads`, `kv_heads`, `head_dim`, `ffn_width`, `vocab`, `tying_flags`, `position_type`, `norm_type`, `quant_scheme_id` are on the struct (`pub(crate)`; no public API added — the struct keeps its shape; the array fields became `Vec<Vec<_>>` since lengths are now container-derived). The attention scale is `1/sqrt(head_dim)` instead of the hardwired `0.25` — **bitwise identical for `head_dim = 16`**.
* New **load-time validation**, all with registered error codes (no new codes): degenerate geometry (any zero dimension) ⇒ `NOVA8007` · odd `head_dim` (RoPE pairs) ⇒ `NOVA8007` · `heads % kv_heads != 0` (GQA) ⇒ `NOVA8007` · `norm_type ≠ 1` (RMSNorm, scale only) ⇒ `NOVA8007` · `position_type ≠ 1` (RoPE) ⇒ `NOVA8007` · tying bit 0 clear ⇒ `NOVA8007` · `quant_scheme_id ≠ 0` (this path serves unquantised fp32 only) ⇒ `NOVA8007`. Execution errors (`NOVA2104`) and refusal codes (`NOVA8007/8009/…`) are unchanged.
* The tensor-directory shapes are checked against the **derived** contract — a container whose tensors do not match its descriptor is refused (`NOVA8007`). The id-2 fixture resolves to hidden 64 · layers 4 · heads 4 · kv_heads 2 · head_dim 16 · ffn 256 · vocab 262 · tying bit 0 · RoPE · RMSNorm, and behaves bitwise as before (the whole suite's assertions are unchanged).
* `real_generate.rs` — same treatment: `REAL_KV_PAGE_TOKENS` / `REAL_KV_ELEMS_PER_TOKEN` / `REAL_KV_ELEMS_PER_PAGE` removed; `KV_PAGE_TOKENS = 4` (the lead's page-size ruling — a **cache parameter, not an architecture dimension**) is private to the engine; `kv_config(model)` is derived from the loaded model (F32, `KVQuant::None`); `kv_offset`/`gather_current_head`/`write_kv` take the dims from the model; `kv_page_bytes` is computed at load.
* `lib.rs` re-exports unchanged; `#![forbid(unsafe_code)]` unchanged; no public getter added (dims are `pub(crate)` deliberately); `weights_fingerprint` unchanged.
* Tests: the mandated P6-A10 tests were added as `#[cfg(test)] mod p6_a10_tests` in `src/real_forward.rs` — `real_model_dims_match_arch_desc_on_load` · `real_model_two_dimensions_are_independent` (the fixture's `REAL_*` constants remain test material; the engine never sees them) · `changed_fixture_dimensions_will_not_load_id2` (**see note**) · `architecture_id_one_still_refused` · `real_model_kv_page_geometry_is_derived`. Existing integration suites unchanged except the vocabulary figure 262 is now a local `const REAL_VOCAB` in each of `tests/real_forward.rs` and `tests/real_generate.rs` — **no assertion was edited**.
* Note (`changed_fixture_dimensions_will_not_load_id2`): the fixture deliberately carries no «different-hidden» variant (`fixture.rs` is untouched by this unit), so the dimension-inconsistency refusal is exercised through the deliberately broken variant `RealModelVariant::WrongTensorShape` (a tensor whose shape disagrees with the descriptor-derived contract is refused with `NOVA8007`). A fully self-consistent id-2 container with different dims would, by design, load — that is the point of this unit; the refusal applies to **inconsistent** declarations only, and to wrong architecture ids, exactly as before.
* The only remaining `REAL_*` tokens in `crates/nova-engine/src` are (i) the doc reference in `real_forward.rs` («nothing is taken from `REAL_*` constants») and (ii) `nova_models::fixture::REAL_*` references inside `#[cfg(test)] mod p6_a10_tests` — the mandated consistency check (test material; the fixture is untouched). **Zero in production code, zero `pub const REAL_*` anywhere in the engine.**

**The mandated verification (verbatim from the local run).**

* `cargo metadata --no-deps --format-version 1` → OK
* `cargo build --offline` → **0 warnings**
* `cargo test --offline --workspace` → **957 passed, 0 failed** (952 + 5 new)
* `cargo test --offline -p nova-engine` → **80 passed** (75 + 5; the order text's «71» is a stale figure — the engine count immediately before this unit was 75)
* `git diff 3347a81 -- TENSOR_ENGINE_SPEC.md MEMORY_ENGINE_SPEC.md MODEL_FORMAT_SPEC.md spec/ decisions/` → **empty (0 bytes)**
* `find . -name '*.nir'` → **0**
* surviving matches of `REAL_HIDDEN|REAL_LAYERS|REAL_HEADS|REAL_KV|REAL_FFN|REAL_VOCAB` in `crates/nova-engine/src` → only the `#[cfg(test)]` fixture-consistency-check references above; zero in production code

**What this is NOT.** Not a new architecture; not a GGUF/llama.cpp feature; not a converter; not a measurement; no claim — not about quality, not about scale, not about the 1B/4 GB research target (it remains labelled, unproven, unclaimed). No capability, no inference-engine feature is advertised; Phase 7's open state and Phase 8's closed state are untouched; **§15 frozen; `bench/results/` untouched; `stash@{0}`/`stash@{1}` intact**.
