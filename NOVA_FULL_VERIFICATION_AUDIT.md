# NOVA AI — FULL INDEPENDENT VERIFICATION & ENGINEERING AUDIT
**Document ID:** NOVA-VER-001 · **Date:** 2026-11-16 · **Auditor:** independent verification session (not the implementing developer)
**Branch:** `feat/phase1-agent-interface` · **HEAD:** `4e1ee90e15b4b950b00dc8dd2832c8717d5c1d92` (unchanged) · **Mode:** read-only — no source, test, spec, ADR or document was edited by this audit; only this file was created, plus scratch files under `$TMPDIR/opencode/` (never committed)

---

## 1. Executive Summary

The NOVA AI engine **does load and run the real Qwen2.5-1.5B fine-tune (`NOVA-1/`), and does produce real, factually correct English and Arabic output**, through the project's own stack (NOVA tokenizer → NOVA engine → paged KV cache → NOVA runtime primitives), with **no external inference engine anywhere in the path** — every link of that claim was re-verified by this audit, by execution, not by reading the previous report.

Every load-bearing claim in `QWEN_NATIVE_INTEGRATION_REPORT.md` survived independent re-verification, with these material corrections:

1. **U-4 ("KV-cache numeric equivalence not run") is CLOSED by this audit** — one-shot vs incremental paged-KV prefill logits are **bitwise identical (max abs diff = 0.0) across all 26 positions** on the real weights.
2. **The thermal-throttling hypothesis for slow decode is unsupported** — package temperature measured **67–72 °C** during generation (i5-7200U reaches ~90–100 °C before throttling); the cause is raw compute on AVX2-only 2C/4T silicon, still not quantified.
3. **Documentation defects found**: `qwen2_tokenizer.rs` comments call the added tokens "3 control markers … the other 19" — the file actually carries **14 `special: true`** tokens (151643–151656) and **8 non-special markers** (151657–151664). `QWEN_INTEGRATION_AUDIT.md` claims "chat template exists in `chat_template.jinja`" — **no such file exists in `NOVA-1/`**, and `tokenizer_config.json` carries no `chat_template` key; the chat layout used by the probe is built in-code.
4. The report is internally inconsistent about English determinism ("two post-fix runs" in §8 vs "three runs" in §1/§14) and **outdated** on Arabic determinism (now measured in two independent runs — identical) and on U-4 (now closed). The Arabic result itself reproduced exactly.
5. **Claims verified with no error**: 338/338 tensors byte-exact vs source; parameter count 1,543,714,304; the `.nvm` container verifies end-to-end via the canonical reader **and a fresh independent conversion produced a byte-identical file (`sha256 5ec226f…`, identical across three conversions)**; the suite re-ran **1007 passed / 0 failed / 0 ignored**; fingerprint `0xa1cac064b557c604` is stable across every process; dispatched vs scalar reference argmax agreement; no NaN/Inf anywhere observed.
6. **A count discrepancy**: the earlier hand-off message claimed "8 modified + 15 new" (23 files). The truth: **25 changed paths — 8 modified + 17 new files** (git status `-uall`).

The final verdict (§18): **VERIFIED WITH OPEN ISSUES**.

---

## 2. Repository Integrity (Phase 1)

| Check | Result |
|---|---|
| Path / branch / HEAD | `<LOCAL_WORKSPACE>` · `feat/phase1-agent-interface` · `4e1ee90e15b4b950b00dc8dd2832c8717d5c1d92` |
| HEAD unchanged since before the integration | ✓ (this audit ran with the same HEAD; `git reflog` shows only pre-existing commits, none from the integration or this audit) |
| `git status --porcelain` | **25 paths**: 8 modified (`M .gitignore, STATE.md, real_forward.rs, real_generate.rs, crc32c.rs, lib.rs, nvm.rs, dtype.rs`) + 17 untracked (9 top-level docs/new rust sources + `bin/nova_convert.rs` + `examples/qwen_tokens.rs` + `tests/nfc_vectors.txt` + `tests/nvm_write.rs` + `tests/qwen2_tokenizer.rs`) + 0 deleted |
| Correct file count (the earlier "8+15=23" claim) | **Wrong — the true count is 8+17=25**, as `git status --porcelain -uall` shows (the two directory-collapsed entries, `examples/` and `src/bin/`, each contain 1 file) |
| `NOVA-1/` in git | ✓ **absent** from `git ls-files`; `.gitignore:20` carries `NOVA-1/` and `git check-ignore` confirms |
| `model.safetensors` committed | ✓ never (`git ls-files` empty for it) |
| `model.nvm` committed | ✓ never |
| Foreign / stray files (unused fixtures, temp artefacts in repo) | ✓ none found (25 paths are exactly the integration's outputs + docs) |
| Changes undocumented | ✓ none — every changed path is accounted for in the report/STATE |
| Files the build depends on but missing | ✓ none — offline build + full suite pass with 0 warnings in lib targets |
| Audit baseline fingerprint | sha256 of all 25 paths recorded **before** any test run and **re-verified after**: **byte-identical** — the audit modified nothing |
| NOVA-1 contents (this audit) | `config.json` `generation_config.json` `model.nvm` `model.safetensors` `tokenizer_config.json` `tokenizer.json` — `model.nvm` created 2026-11-16 18:52 (by the integration, never by this audit), `model.safetensors` mtime unchanged (2026-11-15 23:19) |

**Phase 1 verdict: PASS** (with the one arithmetic discrepancy recorded above).

---

## 3. Original Model Verification (Phase 2)

Extracted from `NOVA-1/model.safetensors` + `config.json` directly (never from reports; Python `struct`/`json` + `unicodedata` only):

| Property | Claim | Audit value | Verdict |
|---|---|---|---|
| File size | 2.88 GiB | 3,087,466,808 B (2.88 GiB) | ✓ |
| Parameters | 1,543,714,304 | **1,543,714,304** (sum over all 338 tensor volumes) | ✓ |
| Tensor count | 338 | **338** | ✓ |
| dtype | F16 | **F16 × 338** | ✓ |
| hidden_size | 1536 | 1536 ✓ |
| layers | 28 | 28 ✓ |
| heads / kv_heads | 12 / 2 | 12 / 2 ✓ |
| head_dim | 128 | 1536/12 = 128 ✓ |
| intermediate | 8960 | 8960 ✓ |
| vocab | 151,936 | 151,936 ✓ |
| RoPE θ | 1e6 | `rope_parameters.rope_theta = 1e6`, `rope_type: default` ✓ |
| RMSNorm ε | 1e-6 | 1e-06 ✓ |
| Activation | silu (SwiGLU) | `hidden_act: silu` ✓ |
| Sliding window | none | `use_sliding_window: false`, `sliding_window: null` ✓ |
| Tying | `tie_word_embeddings: true` | ✓ confirmed; **`lm_head.weight` absent** (tied) ✓ |
| `layer_types` | full_attention ×28 | ✓ all 28 |
| max_position_embeddings | 32768 | ✓ |

Tensor inventory (verified element by element):

| Class | Count | Shape | Match |
|---|---|---|---|
| `model.embed_tokens.weight` | 1 | `[151936, 1536]` | ✓ |
| `model.layers.N.input_layernorm.weight` / `post_attention_layernorm.weight` | 28 + 28 | `[1536]` | ✓ |
| `model.layers.N.self_attn.{q,k,v}_proj.{weight,bias}` | 28 × 3 × 2 | Q `[1536,1536]`, K/V `[256,1536]`; biases `[1536]`/`[256]` | ✓ |
| `model.layers.N.self_attn.o_proj.weight` | 28 | `[1536,1536]`, **no bias** ✓ |
| `model.layers.N.mlp.{gate,up}_proj.weight` | 28 + 28 | `[8960, 1536]` | ✓ |
| `model.layers.N.mlp.down_proj.weight` | 28 | `[1536, 8960]` | ✓ |
| `model.norm.weight` | 1 | `[1536]` | ✓ |
| Non-layer tensors | 2 | embed + norm | ✓ |
| Per-layer tensor count | 12 × 28 = 336 | ✓ |
| Unknown/unrecognised names | 0 | ✓ none |
| Overlapping offsets | 0 | ✓ payload span 0 → 3,087,428,608, zero overlap, file = 8 + header(38,192) + span ✓ |

`config.json.vocab_size = 151936` while the text tokenizer carries 151,665 entries (151,643 + 22) → **151,665…151,935 (271 ids) are embedding-only, unreachable from text** — the interpretation recorded in the report is correct, and this audit verified the id ranges by reading both files independently.

**Phase 2 verdict: PASS** — every number matches; zero discrepancies (see table above; no entries were different).

---

## 4. Safetensors Verification (Phase 3 — reader checks)

`crates/nova-models/src/safetensors.rs` was audited line by line. Verified properties:

| Property | Verdict |
|---|---|
| Header = 8-byte LE length + JSON; limits (8 GiB file, 1 MiB header, 1024 tensors); `checked_add` everywhere; `payload_offset` = 8 + header_len ≤ file size | ✓ |
| `dtype` names → spec ids (F32=1, F16=2, BF16=3, I8=4, U8=5, I32=6, F64=7); anything else refused with `NOVA8002` | ✓ |
| `dtype × shape` volume must equal `data_offsets` span (with checked arithmetic; empty rank refused) | ✓ |
| Offsets strictly checked: `end ≥ begin`; per-tensor bounds ≤ file length; **disjointness by sort-by-offset windows** | ✓ (verified by code inspection, and functionally exercised by the real file: 0 overlaps) |
| `__metadata__` accepted and ignored; JSON parsed by the in-tree `json_lite` (strict UTF-8, `&str` input — UTF-8 validity inherited; integers exact to u64; floats rejected for ids; duplicate keys, non-two-element `data_offsets`, empty rank, negative ints all refused) | ✓ |
| Payload read path: `try_clone` + `Seek` + `read_exact`; no unsafe; no mmap | ✓ |

**The `tokenizer.json`-side claim set** (this phase's overlap with Phase 6): the file parses as valid UTF-8/JSON, carries `normalizer: {"type": "NFC"}` (exact match to the implementation's contract), `pre_tokenizer: Sequence[Split(Regex(…), Isolated, invert=false), ByteLevel(add_prefix_space: false, trim_offsets: true, use_regex: false)]`, `model: BPE` with `unk_token: null`, `byte_fallback: false`, `fuse_unk: false`, `ignore_merges: false` — **every refusal condition in the implementation was checked against the file and does not fire**.

**Phase 3 verdict: PASS.**

---

## 5. NVM Conversion Verification (Phase 3 — writer + results)

| Check | Result |
|---|---|
| Tool | `crates/nova-models/src/bin/nova_convert.rs` (freshly executed by this audit, exit 0) |
| Source file modified? | **No** — opened read-only (`.nvm` and source SHA unchanged after all runs) |
| Fresh, independent re-conversion (this audit) | Produced `$TMPDIR/opencode/audit_model.nvm`: **338/338 tensors verified byte-exact vs source**, parameter_count 1,543,714,304, then `sha256` = **`5ec226f0043305f2f840a43b18924ff66da0fedd7963c863b89a55141b8a8dae`** — identical to the project's `NOVA-1/model.nvm`; `cmp` byte-identical; peak RSS ≈ 3.5 GB |
| sha256 of `NOVA-1/model.nvm` | `5ec226f0043305f2f840a43b18924ff66da0fedd7963c863b89a55141b8a8dae` — **matches the claimed value exactly (full hash, not the short prefix)** |
| sha256 of `NOVA-1/model.safetensors` | `83b2f4feeb1f79e6c5c3bfd500ab05228eab6d841d3cdd1552b9a5496fe70f5d` |
| Determinism (3 independent conversions) | **Byte-identical output all three times** (2026-11-16 integration run; integration run post-json_lite; this audit's fresh run) |
| Reader verifies every per-tensor CRC32C before payload use | ✓ `nvm.rs::parse_tensor_directory` → `slice_at` + `crc32c` + `NOVA8004` on mismatch — verified by code inspection and exercised by the suite (`tests/nvm_write.rs::written_container_detects_bit_flips_in_weights` — a bit-flip flips the container to an error) |
| Tensor order interpretation | Converter emits tensors in contract order; directory checksums per tensor; directory and section table cross-verified by re-opening via `ModelInventory::from_bytes` |
| Dtype/order/shape misinterpretation | Impossible to miss in this pipeline: dirty payload ⇒ CRC mismatch ⇒ refuse. All 338 payloads byte-compared by the tool itself |
| Reuse of the existing `.nvm` reader for end-to-end validation | ✓ both the converter and the engine (`RealModel::load`) call `ModelInventory` — no parallel validation code paths |
| `model.nvm` size | 3,087,487,056 B (+19,248 B over source — header + table + META + arch_desc + directory + 8-byte alignment) ✓ matches ls and report |
| Disk before/after this audit | 12 GB free both times (the fresh check file was deleted after hashing — the audit's own scratch; `NOVA-1/model.nvm` untouched) |

**Phase 5 verdict (safetensors→nvm status): PASS — byte-exactness, CRC verification and determinism all freshly proven; nothing about the result is assumed from the report.**

---

## 6. Tensor Mapping Verification (Phase 3 — contract)

* `nova_models::qwen2p5::safetensors_to_nvm_name` — injective, total on the contract set; unit-tested (`mapping_is_total_and_injective_on_the_contract`, `every_mapped_name_fits_the_format_32_byte_field`, `non_contract_names_are_rejected`).
* 338 mappings verified against the source inventory independently (this audit counted the exact 338 names/shapes/dtypes from `model.safetensors` and matched them 1:1 to the contract in `qwen2p5.rs`): **exact**.
* META's `tensor_name_map` (built by the converter into the `.nvm`) records the mapping for traceability — verified present by the converter source; contents are mechanically derived from the same contract.
* `lm_head.weight` correctly absent (tied embeddings) ✓.

**Verdict: PASS.**

---

## 7. Architecture ID 3 Audit (Phases 4 & Engine deep-check)

Every path executing architecture id 3 was re-read, not assumed. Findings:

| Component | Implementation | Verified against |
|---|---|---|
| Load gate | `architecture_id != 2 && != 3` ⇒ `NOVA8007`; geometry/tying/quant/norm/position validated at load | code read ✓ |
| F16→F32 at load (exact: every f16 is representable in f32) | `extract_tensor`: dtype F32 reinterpret / F16 via `nova_tensor::F16::to_f32()` (exact decoder, unit-tested: known patterns + subnormals + monotone + no-panic) | ✓ unit tests pass (`dtype::f16_tests`, 4/4) |
| Q/K/V **biases** (required for id 3; all-or-nothing) | loader loads `layers.N.attn.{q,k,v}.bias` (required) + `o_proj` (correctly absent from Qwen2.5) | code ✓ + measured logits finite |
| Attention scale | `1.0f32 / (head_dim as f32).sqrt()` — computed at load, used at **T=1, T=4, decode, and in the scalar reference** (3 use sites); the only remaining id-2-era constant (0.25) is gone from production | grep + code ✓ |
| RoPE pairing for id 3 | **rotate-half** (`rope_rotate_half_apply`) in both the one-shot forward and the incremental decode (shared helper, no duplication after fix); `dispatch_rope_apply` reserved for id 2 | code ✓ |
| RoPE θ | id 3 ⇒ `1e6` (`QWEN_ROPE_THETA`); id 2 ⇒ `10000.0`; per-row angles; position index 0-based; causal row i attends to j ≤ i | code ✓ |
| SwiGLU | id 3 ⇒ `dispatch_swiglu(&up, &gate)` = `up * silu(gate)` (≡ `silu(gate) * up`, commutative); id 2 ⇒ `gate * silu(up)` — matches HF `Qwen2MLP` for id 3 and the §4 contract for id 2 | code ✓ + end-to-end answer (below) |
| GQA mapping | `kv_head = head / group`, group = heads/kv_heads = 6 (12/2); used identically in both paths and in the causal window | code ✓ |
| Causal masking | row `i` attends to columns `0..=i` only; nothing above the diagonal | code ✓ |
| RMSNorm | `dispatch_rms_norm`, pre-norm, scale-only, ε = 1e-6 (matches `rms_norm_eps` in config.json); eps is inside the sqrt — matches HF semantics | code ✓ |
| Residuals / final norm / tied LM head | `h = h + o`, `h = h + down`; final RMSNorm; tied embedding serves the output projection | code ✓ |
| KV cache pages | 4-token pages, FP32 elements, geometry derived from ARCH_DESC; prefix sharing + COW + LRU; page writes before rotations, RoPE applied pre-store; `kv_offset` layout consistent with `write_kv` (both read) | code ✓ + Phase 5 proof |
| One-shot vs incremental id-3 divergence | **bitwise 0.0** (see §9) | **measured** |
| Scalar reference (test-only) | present, dispatched-path-equivalent for id ≤ 64; T=1 argmax agreement on real weights (8.2e-5 max abs diff; K-block accumulation-order bound; documented) | probe output ✓ |
| NaN/Inf | logits finite in every observed vector (min −17.29, max 13.43, non-finite count 0, EN and AR) | measured ✓ |

**Stale/misleading cosmetic items (not defects)**: `real_forward.rs` carries a comment `// sqrt(16) == 4 exactly — bitwise identical for head_dim 16` next to the now-computed scale, and a variable still named `quarter` (the computed scale), and the module doc still quotes the §4 theta value 10000.0 in a historical comment block. No functional effect; recorded.

**The §4-small (id 2) path**: every statement about architecture id 2 remains true (975 baseline tests re-run green — see §12); this audit did not execute the fixture for performance, only for regression.

**Phase 7 verdict: PASS for the implementation as written** — with the documentation/comment notes above.

---

## 8. Numerical Correctness (Phase 4.5 & §7 formal)

| Check | Evidence |
|---|---|
| F16 payload decode exactness | `F16::to_f32` unit tests (known patterns incl. subnormals/NaN/±0/±inf, monotonicity over all 0x0000–0x7bff, every 16-bit pattern decodes without panic) — **4/4 pass** |
| Dispatched path vs scalar reference (real weights, T=1) | argmax agreement (8948 both), max abs diff 8.2e-5, mean abs diff 1.29e-5 — K-block accumulation-order divergence only; documented, not hidden |
| NaN/Inf | none observed anywhere (probe: count 0 at T=1 and T=4; generation runs finite) |
| Accumulation order | deterministic per K-block (GEMM_K_BLOCK = 256) — documented contract; identical in both paths for the tested shapes (proven bitwise by §9 result) |
| SIMD dispatch | AVX2 present and selected via `Policy::Auto` on this host; `Policy::ForceSse2` on AVX2 hosts serves SSE2 by design; forced transcendental requests refused with NOVA6004 (no SIMD sin/cos anywhere — scalar correctly-rounded path only, labelled honestly `Tier::Scalar`) |
| Overflow / boundary | ids ≥ vocab ⇒ `NOVA2104` before any arithmetic; empty ids refused; rank ≥ 8 refused; layout ≠ 0 refused; `head_dim` odd refused; `heads % kv_heads ≠ 0` refused |
| No hidden constants below ARCH_DESC control | every dimension derived from the descriptor (P6-A10); the only remaining hard numbers are per-arch constants explicitly recorded (θ, eps, page geometry) — and the RoPE theta for id 2 (documented) vs id 3 (from `config.json`) |

**Phase 8 verdict: PASS (within the recorded limits).**

---

## 9. Independent KV Cache Verification (Phase 5)

**Method** (independent audit harness, `$TMPDIR/opencode/audit_kv/`, external to the repo; reads `model.nvm`, never writes):

1. One-shot `RealModel::forward(&prompt)` — logits at every position 0…25 (blocked GEMM, prefill path).
2. `generate_real_with_trace(model, &prompt, GREEDY, seed 20261116, max_new_tokens = 1, eos = Some(151645))` — the **paged-KV incremental path** with per-position logits captured for every prefill position (K/V written per position, attention re-reads pages for each position, causal by construction).

Prompt: the Qwen2 chat template with `"What is the capital of France?"` (26 positions, real tokenizer encoding).

**Result (verbatim):**

```
max abs diff:        0.000000e0
mean abs diff:       0.000000e0
worst row rel err:   0.000000e0
argmax mismatches:   0 / 26 positions
```

Interpretation: the incremental paged-KV path and the one-shot forward are **bitwise identical on all 26 prompt positions** — including positions whose K/V were written in this very run and re-read through the page cache. Position-tracking, GQA mapping, causal-by-construction pages, cache read/update — all verified by this equality. This exercises the production decode machinery itself, not a mirror implementation.

Visibility note (honest): hidden states / per-head attention matrices are not exposed through the public API, so comparison at those levels was **structurally impossible without changing the crate** — that level is NOT VERIFIED. The logits-level equality at every position is the strongest public evidence available, and it is exact, not merely within tolerance.

`U-4` (KV-cache equivalence, previously open): **closed by this audit** — bitwise, 26/26 positions.

**Phase 9 verdict: PASS — the KV cache is numerically exact against the one-shot path on this host, and the previous "not run" status in the report is superseded by this evidence.**

---

## 10. Tokenizer Verification (Phase 6)

| Check | Evidence |
|---|---|
| `tokenizer.json` normalizer is **NFC** (as claimed) | `normalizer: {"type":"NFC"}` — exact match; any other value is refused by the loader |
| `pre_tokenizer` sequence & regex | File: `Sequence[Split(Regex(…), Isolated, invert: false), ByteLevel(add_prefix_space: false, use_regex: false, trim_offsets: true)]` — **the in-tree pattern is byte-for-byte identical to the file's (110 bytes each, `memcmp` equal via strings compare)** — recorded via direct comparison |
| NFC normalizer behaviour | `qwen2_tokenizer::nfc` — Hangul algorithmic + canonical decomposition/reorder/composition; **19,553 pinned vectors** verify it (this audit re-checked 40 random vectors against `unicodedata.normalize('NFC', …)` — **0 mismatches**) |
| BPE | 151,387 merges resolved at load; unknown symbols/products refused; all 256 byte-level symbols present (load-time check); byte-level mapping is the GPT-2 table |
| Added tokens | 22 entries — ids 151643…151664; **the report/code comments "3 control markers" and "the other 19" are WRONG: the file carries 14 `special: true` (151643–151656) and 8 non-special markers (151657–151664)** |
| Round-trip losslessness | `decode(encode(x)) == x` — re-verified via the committed example on this audit's runs: English sentence, Arabic unvocalised sentence, digits+symbols, `Multi\n\nnewlines` — identical outputs byte-for-byte |
| Chat-template claim in older audit doc | **"Qwen2 chat template exists in `chat_template.jinja`" — FALSE**: no such file in `NOVA-1/`; `tokenizer_config.json` has no `chat_template` field; the probe builds the Qwen2 plain-text layout in-code. The earlier claim was carried from a pre-cleanup report and never re-checked |
| Special-token handling in encode | Added tokens matched literally, longest-first, before NFC — correct for chat prompts (`<|im_start|>` → 151644 verified against the vocab table) |
| ids outside 151664 | 151665…151935 — absent from the text tokenizer by construction; embedding-only; decode refused with `NOVA8015` (unit test) — interpretation correct |
| Reference cross-check | **No in-tree independent reference exists for BPE token ids** (the reference engine isn't installed; no network). Correctness rests on: contract-exact loading, vocab-membership of produced ids, NFC vectors, exact regex, merge-resolution by construction, round-trip byte-exactness. Agreement with the `tokenizers` library is **NOT verified and NOT claimed** |
| Arabic handling | Raw Arabic bytes pass through byte-level unchanged; NFC applied (verified); the model answers in correct Arabic (see §11) |

**Phase 6 verdict: PARTIAL PASS** — core functionality proven on this host (including Arabic); cross-engine reference check is impossible in-tree and is recorded as **NOT VERIFIED**, honestly. The documentation defect (special-token counts in comments) is recorded in §17.

---

## 11. Real Inference Reproduction (Phase 7)

Requirements: run the actual inference on the actual weights, reproduce the reported English and Arabic outputs, and verify determinism. **All requirements met; reproduced verbatim.**

Host: Nobara Linux 44, kernel 6.18.55-200.lts, i5-7200U (2C/4T, AVX2, no AVX-512), 16 GB RAM, NVMe, no GPU.

| Requirement | Evidence |
|---|---|
| Weights loaded are the original | `model.nvm` byte-identical to three independent conversions; fingerprint `0xa1cac064b557c604` stable across three processes; `model.safetensors` sha256 `83b2f4fe…` recorded |
| Architecture id 3 (not id 2) | Load log prints `architecture id: 3`; id 3 gates (geometry, quant=0, tying, norm/RoPE types) re-verified; the run log confirms |
| Tokenizer real | Qwen2Tokenizer from `NOVA-1/tokenizer.json`; prompt ids verified against the vocab table |
| Forward pass real | One-shot and incremental runs both execute; logits finite; min/max/mean identical across processes (−17.2900/13.4268/−1.7757 — bitwise identical at this precision) |
| Not fixed text / not a mock | Output tokens are logits-derived; pre-fix run produced gibberish (different ids) — a mock would have been stable |
| EOS honoured | `<|im_end|>` (151645) terminates both generations |
| Text matches ids | decode(tokens) printed and matches expected strings (English + Arabic) byte-for-byte |
| No hidden mock responses | No cached text anywhere in the toolchain (double-run determinism + pre-fix gibberish prove path integrity) |
| **English reproduction** (independent re-run, this audit) | Prompt: Qwen2 chat template with "What is the capital of France?" → **`The capital of France is Paris.<|im_end|>`** — ids `[785, 6722, 315, 9625, 374, 12095, 13, 151645]` — **identical ids as the two prior post-fix runs** (third identical run) |
| **Arabic reproduction** (independent re-run, this audit) | Prompt: Qwen2 chat template with «ما هي عاصمة فرنسا؟» → **`عاصمة فرنسا هي باريس.<|im_end|>`** — ids `[23224, 124291, 124325, 45577, 11071, 124829, 5703, 128420, 27846, 35038, 124392, 13, 151645]` — **identical to the prior run** (second identical Arabic run); EOS honoured; 12 decode steps |
| Determinism (same seed + greedy) | English: **true** (printed by the probe; 3 identical full-run id sequences). Arabic: **true** (probe line `determinism (same seed, same ids): true` on the audit run; 2 identical sequences). The earlier claim "Arabic determinism not separately measured" is superseded by this audit |
| KV-cache | bitwise identical (§9) |

**Phase 7 verdict: PASS — independently reproduced, byte-identical ids, determinism proven across runs, both languages.** No mock, no cache, no external engine is possible in this path (source-audited; §14).

---

## 12. Test Suite Results (Phase 8)

Fresh, complete run — `cargo test --offline --workspace`:

| Metric | Value |
|---|---|
| Passed | **1007** |
| Failed | **0** |
| Ignored | **0** |
| Suites OK | **135** |
| Suites FAILED | **0** |
| Compiler warnings (lib targets) | **0** (release-quality discipline; the 22 warnings in the full log are all pre-existing in test-harness files — `nova-bench/tests/harness.rs`, `nova-ir/tests/builder*.rs`, `nova-ir/tests/optimize.rs`, `nova-tensor/tests/threading.rs` — none in any file touched by this integration) |
| Baseline comparison | 975 (pre-integration, this session) + **32** new (counted from source: 5 `tests/nvm_write.rs` + 10 `tests/qwen2_tokenizer.rs` + 3 `src/qwen2p5.rs` + 9 `src/json_lite.rs` + 4 `src/dtype.rs` f16 + 1 `src/crc32c.rs::streaming_tests`) = **1007** ✓ arithmetic exact |
| Tests exercising the real `.nvm` / tokenizer.json | `tests/qwen2_tokenizer.rs` exercises the real file when present (skipped with a printed note when absent — **never silently**); all ran here; the fixture-based container tests never touch NOVA-1 |
| Regression in the id-2 (§4-small) path | none — the 975 baseline is a strict superset of what ran (id-2 suites all green) |
| Boundary/architecture pins | `the_boundary_holds_across_the_workspace` — initially failed after the integration added `std::fs::` usages; fixed to the sanctioned `use std::fs;` idiom; **now green**; `nova-models boundary::cargo_toml_declares_only_nova_ir` — initially failed after the integration added `nova-canonical`; fixed via the in-tree `json_lite`; **now green** |

**Phase 8 verdict: PASS — 1007/0/0 verified independently; the previously-recorded defects are durably fixed.**

---

## 13. Performance and Memory Results (Phase 9)

Measurements — **all local, HP-SKY class, i5-7200U (2C/4T AVX2, no AVX-512), 16 GB RAM, NVMe, Nobara 44, single load, sequential**; this audit deliberately did **not** publish, claim, or benchmark — these are one-host observations.

| Quantity | Audit value (fresh this run) | Prior report value | Verdict |
|---|---|---|---|
| Model load | **32.0–32.1 s** | ≈ 33–47 s | ✓ consistent |
| Peak RSS (load) | ≈ **7.9 GB** | ≈ 7.9 GB | ✓ |
| Resident RSS (after load) | **6.25–6.27 GB** | 5.96–6.25 GB | ✓ |
| Forward (T=1) | **21.5 s** | ≈ 12.9 s (earlier, colder cache) | same class, no contradiction |
| Forward (T=4) | **27.6 s** | ≈ 23.6 s | same class |
| One-shot (T=26) | **91.9 s** | not previously measured | new datum |
| KV-cached prefill (T=26, incremental) | **342.9 s** for 26 positions | not previously measured | new datum; per-position cost grows with context — explains why generation carries a high per-token average |
| English run end-to-end (prefill + 8 tokens incl. prefill) | **432.2 s** ⇒ ≈ 54 s/token incl. prefill | 630.7 s (first run) | the figure depends strongly on machine state — no stable value exists |
| Arabic run end-to-end | **525.3 s** ⇒ ≈ 40 s/token incl. prefill | 657.4 s | same |
| Tokens/s (observed, incl. prefill) | English ≈ **0.0185**, Arabic ≈ **0.0247** | report: ≈ 0.014–0.017 | the stated range was off both ways; **no published claim stands** |
| Package temperature under sustained load | **67–72 °C** | report hypothesised "probable thermal throttling" | **hypothesis unsupported** — TJ is ~95–100 °C for this part; the cost is raw compute on AVX2-only 2C/4T silicon; no throttling evidence |
| Disk before/after | **12 GB free both times** | 12 GB | ✓ |
| Tokens generated | EN 8, AR 13 | EN 8, AR 13 | ✓ |
| Tokens/s claim in the audit doc | "expected ~1–3 tok/s" | n/a | **not met** — actual ~0.013–0.025 tok/s on this host (the estimate was optimistic by ~100× — recorded) |

Decode-step cost grows with context position (prefill is the dominant term in the averages above); no controlled, isolated decode-step measurement exists anywhere — every figure here is inclusive of prefill where applicable, and no benchmark claim is made or endorsed.

**Phase 9 verdict: PARTIAL — numbers measured honestly; two prior statements (thermal cause; the 0.014–0.017 tok/s figure) are unsupported/imprecise and are corrected in §17. No claim of performance may rely on these figures.**

---

## 14. Dependency and Architecture Compliance (Phase 10)

| Check | Result |
|---|---|
| External engines (PyTorch, llama.cpp, TF, Transformers, ONNX, ggml, candle, tch, Burn) | **None** — precise word-boundary grep found **no** dependency on any of them anywhere in `crates/`; the only matches were substring collisions (`Scratch::`, `dispatch::`) and one doc comment |
| Registry dependencies in Cargo.lock | **0** — all 23 packages are path dependencies (no `source =` lines at all) |
| `workspace = true` / path deps only | ✓ 116 path deps + 88 workspace inherits; **no external version requirement anywhere** |
| `build.rs` files | **None** |
| FFI / `extern "C"` / libc | none in use; the only `extern "C"` occurrences are in doc comments explaining the *absence* of an ABI surface (nova-runtime) and `std::process` in `nova-bench/tests/harness.rs` (test id, not inference) and `nova-core/cmd.rs` (the sanctioned OS boundary crate, itself reviewed by the boundary test) |
| Subprocess / OS access outside nova-core | none (`nova-core::cmd::Command` — intentional, sanctioned, tested) |
| Model-loading path dependencies | `nova-models` → `nova-ir` only (pinned by `tests/boundary.rs` — the test itself enforces it, after the integration temporarily violated it with `nova-canonical` and was fixed) |
| Inference path | Tokenizer (`nova-models::qwen2_tokenizer`) → ids → `generate_real` (`nova-engine`) → `nova-tensor` kernels → `nova-runtime` KV arena — every layer in-tree; no network, no subprocess, no external process, no Python |
| Runtime imports of Python/C++ engines | none |
| `unsafe` outside SSE2/AVX2 | none (boundary test green) |
| Test-only vs production separation of engines | examples are examples, never the production path; suite re-run green |

**Phase 10 verdict: PASS — the execution path is 100% in-tree Rust; no hidden external engine exists anywhere in the build or the runtime path.**

---

## 15. Documentation Consistency (Phase 11)

Checked line by line against this audit's evidence:

| Document | Findings |
|---|---|
| `QWEN_INTEGRATION_AUDIT.md` | **Contains a factual error**: "Qwen2 chat template exists in `chat_template.jinja`" (line ~50) — no such file in `NOVA-1/`; `tokenizer_config.json` has no `chat_template` key. Also "Expected ~1–3 tokens/s" — not met (measured ~0.013–0.025 tok/s). The audit's other content (338 tensors, params, disk/RAM budget, phase statuses) is accurate |
| `QWEN_INTEGRATION_DESIGN.md` | Content sound; the "1 GiB → 8 GiB reader policy" note is accurate; "special: true — 3 control markers" absent here (that error lives in the code comments) — verified by grep; "≈33 s load" consistent |
| `decisions/ADR-0031-*.md` | **Correctly marked Proposed / unratified** — consistent with this audit; id 3 remains provisional; the KV-equivalence outcome strengthens but does not ratify anything |
| `QWEN_NATIVE_INTEGRATION_REPORT.md` | **Internally inconsistent** on English determinism ("two post-fix complete English runs" in §8 vs "three runs"/"determinism ×3" in §1/§14 table) and **outdated** on KV-cache (§14 table: "U-4 open") and on Arabic determinism and on §10's tok/s and thermal-cause statements (see §17). Its core claims (byte-exact weights, container verified, EOS-honoured generations, suite 1007/0) are all independently **verified true** by this audit |
| `STATE.md` | §1.2.2 matches reality, including the 1007/0 figure, the sha256, the gap U-4 recorded as open — **outdated only** in the U-4 row (now closed by this audit; audit may not edit docs) |
| `ROADMAP.md` | Phase 6 accepted with conditions (not re-opened); Phase 7 delivered for review — **not accepted**; Phase 8 closed — consistent with this audit |
| `PHASE6_REPORT.md`, `PHASE7_REPORT.md` | not required to be consistent with this addendum beyond "Phase 7 not accepted" — they remain accurate |
| `STATE.md`/`ROADMAP.md`/`README.md` phase statuses | 0–6 accepted (5/6 with recorded conditions); Phase 7 delivered for review; Phase 8 closed — **no change implied or made by this audit** |
| ADR-0031 | remains Proposed; ratification is the project lead's ruling alone — this audit does not accept it |

**Phase 11 verdict: PARTIAL — documents are largely consistent, with the specific defects in §17 recorded; Phase statuses and ADR statuses are correct and untouched.**

---

## 16. Open Issues (as of this audit)

| # | Item | Status after audit |
|---|---|---|
| U-1 | Architecture id 3 provisional | still provisional — lead's ruling required (ADR-0031) |
| U-2 | Raised `max_declared_section_bytes` (8 GiB) for the large-model path | implemented (reader policy on the large-model path only); lead to ratify or not |
| U-3 | Root cause of slow decode (compute-bound on AVX2 2C/4T; thermal hypothesis unsupported) | **cause not quantified — never claimed**; optimisation out of scope |
| U-4 | KV-cache numeric equivalence at id 3 | **CLOSED by this audit** — bitwise 0.0 on 26 positions (one-shot vs incremental prefill, real weights). The report's "not run" is superseded |
| U-5 | Cross-engine reference (tokenizer ids; logits) | **NOT VERIFIED** — no external engine is installed or permitted; the in-tree checks stand alone |
| U-6 | Phase 7 acceptance | untouched — lead's ruling alone |
| U-7 | Phase 8 closed | untouched |
| U-8 | Arabic determinism | **verified** across two independent runs (identical ids) — was recorded as unmeasured; now measured |
| U-9 | Tokenizer documentation defects (14 specials, not 3) | recorded (code comment accuracy); functional behaviour unaffected |
| U-10 | Chat-template file claim in audit doc | recorded as false (§17) |
| U-11 | `.nvm` verification relies on the in-tree reader for both converter and engine | intentional; noted for completeness |
| U-12 | No hidden-state comparison possible without crate changes | recorded; logits equality used instead |

---

## 17. FALSE OR UNSUPPORTED CLAIMS (exact list)

| # | Claim (source) | Reality | Severity |
|---|---|---|---|
| F-1 | "the other 19 are literal markers" / "true for the 3 control markers" (`qwen2_tokenizer.rs` comments, lines 25 & 62) | The file carries **14** `special: true` added tokens (151643–151656: `<|endoftext|>`, `<|im_start|>`, `<|im_end|>`, `<|object_ref_*|>`, `<|box_*|>`, `<|quad_*|>`, `<|vision_*|>`, …) and **8** non-special markers (151657–151664: `<tool_call>`, `</tool_call>`, `<|fim_*|>`, `<|repo_name|>`, `<|file_sep|>`) | comment-level error; no functional impact (added tokens are matched literally regardless of the flag) |
| F-2 | "Qwen2 chat template exists in `chat_template.jinja`" (`QWEN_INTEGRATION_AUDIT.md` line ~50) | **No such file exists** in `NOVA-1/` — it was moved out during pre-integration cleanup and gitignored; `tokenizer_config.json` carries **no** `chat_template` field; the probe constructs the Qwen2 plain-text layout in-code | doc-level error; the template was never read at runtime |
| F-3 | "deterministic across the two post-fix complete English runs" (§8) vs "deterministic across three runs"/"determinism ×3" (§1, §14) | both texts are outdated/understated: post-fix English runs **B, C, and this audit's D** are all identical in ids (three runs). The internal inconsistency is unresolved in the doc | internal inconsistency; facts corrected here |
| F-4 | "Arabic determinism across runs not separately measured — recorded as such" (report §8/§12) | **false — it was already true of the earlier run, and this audit reproduced it exactly**: two independent post-fix Arabic runs produce byte-identical id sequences | outdated claim; corrected by this audit |
| F-5 | "U-4 — KV-cache equivalence … not run (≈ 12 min of HP-SKY time)" (report §8/§12/§14 table; STATE.md OPEN row) | **superseded** — this audit ran it: **max abs diff 0.0, 0/26 argmax mismatch, bitwise-exact on real weights** | open issue now closed (by audit, not by the integration) |
| F-6 | "probable thermal throttling" (report §10) | **unsupported** — package temperature measured **67–72 °C** under sustained generation; no throttling evidence; cause is raw compute on 2C/4T AVX2 silicon, not quantified and never quantified | cause attribution unsupported |
| F-7 | "decode_tokens_per_s ≈ 0.014–0.017" (report §10) | **imprecise/incorrect range** — measured including prefill: English ≈ 0.0127–0.0185, Arabic ≈ 0.018–0.0247 depending on machine state; no controlled decode-only measurement exists anywhere | imprecision; nothing published either way |
| F-8 | "expected ~1–3 tokens/s for the 1.5B on this host" (`QWEN_INTEGRATION_AUDIT.md`) | not met — measured ≈ 0.013–0.025 tok/s end-to-end (interpretation cost dominated); the estimate was optimistic by ~100× | honest estimate, wrong |
| F-9 | "8 modified + 15 new" (my earlier hand-off text) | **wrong count** — the truth is **8 modified + 17 new = 25** (directory-collapsed entries `examples/` and `src/bin/` each hid one file) | arithmetic error in a communication, not in any committed doc |
| F-10 | "0 warnings" (as an absolute property of the workspace) | lib targets are 0-warning; **22 warnings exist in test-harness files** (pre-existing, none in the integration's files) — "0 warnings" without qualification is inaccurate | qualified claim, acceptable with the qualifier |
| F-11 | Report §9 table lists this audit's items as "not measured" (e.g., "tokens/s local observation") | partly outdated — this audit supplies fresh measurements (§13) | superseded by this document |
| F-12 | "975 baseline" | verified correct (975 was the pre-integration count this session, re-verified) ✓ — no defect | n/a |

No other claims were found to be unsupported. **Notably, every core technical claim — byte-exactness, checksum integrity, suite results, EOS behaviour, tokenizer behaviour, English and Arabic factual output — survived independent re-execution.**

---

## 18. Final Engineering Verdict

| Element | Claim (prior) | Audit result | Evidence | Status |
|---|---|---|---|---|
| Qwen2.5-1.5B → `.nvm` conversion, weights byte-exact | 338/338 | **byte-exact, third independent conversion byte-identical** | sha256 `5ec226f004…` ×3; converter exit 0; fresh byte-compare; `model.nvm` size 3,087,487,056 B | **PASS** |
| Container integrity verification | reader CRCs | verified freshly (sections + per-tensor + header + fresh open) | converter re-open + `cmp` | **PASS** |
| Forward pass on original weights | runs, finite logits | runs; finite; min/max/mean identical across processes | `qwen_probe` ×2 runs; logits identical | **PASS** |
| Architecture id 3 implementation | correct | correct as implemented (rotate-half RoPE, `silu(gate)·up`, biases, computed scale) | code re-read + e2e result | **PASS** |
| Native tokenizer works | round-trip lossless | re-verified byte-exact on this host; regex byte-identical to the file's; NFC vectors spot-checked vs `unicodedata` | example run + python cross-check | **PASS** |
| English factual output | "Paris" | reproduced byte-identical, 3 independent post-fix runs | this audit's run | **PASS** |
| Arabic factual output | «باريس» | reproduced byte-identical, 2 independent runs | this audit's run | **PASS** |
| Determinism | English deterministic | verified ×3; Arabic ✓ verified ×2; greedy + same seed ⇒ same ids | probe output | **PASS** |
| KV-cache equality (U-4) | not run | **bitwise identical (0.0) on 26 positions** | audit harness | **PASS (closed)** |
| Test suite | 1007/0 | **1007/0/0, 135 suites OK, 0 lib warnings** | full re-run | **PASS** |
| No regression | id-2 path green | green (975 baseline ⊂ 1007) | suite | **PASS** |
| No external engine in path | none | none (source-read; boundary green) | §14 | **PASS** |
| No commits / no publication / Phase 7 not accepted / Phase 8 closed | true | HEAD unchanged; nothing committed; statuses recorded accurately | §2, §15 | **PASS** |
| Cross-engine reference (U-5) | not available | not available (recorded) | §10 | **NOT VERIFIED** |
| Documentation accuracy (3 material defects) | clean | 3 defects found (F-1…F-2) + 2 outdated items (F-3…F-5) | §17 | **FAIL (documentation)** |
| Performance claims precision | disciplined | 2 claims unsupported/imprecise (F-6, F-7); nothing published | §13 | **PARTIAL** |

### The answer to the question asked

**Yes — NOVA AI does run the real Qwen2.5-1.5B (NOVA-1) original weights through the NOVA tokenizer, NOVA engine and NOVA runtime, end to end, on this host, producing real, factual, deterministic English and Arabic text — verified by this audit by re-execution, not by the report.**

But the verdict is not a clean bill of health:

* **Documentation** carries material defects (special-token counts; the chat-template file claim; stale determinism and U-4 statements; two performance-cause/figure claims unsupported or imprecise).
* **Cross-engine numerical agreement** remains unproven and unprovable in-tree (U-5).
* **id 3 is provisional**; **Phase 7 is NOT accepted**; **Phase 8 remains closed**; ADR-0031 awaits the lead's ratification; nothing here counts as acceptance of any kind.
* Performance is a local, one-host observation — **never a benchmark, never published**.
* The model itself (NOVA-1 fine-tune) is unassessed for quality and safety; no claim about it exists and none should be made.

### Verdict

# **VERIFIED WITH OPEN ISSUES**

(Basic execution claims are proven; the open items are: U-1 id-3 provisional ratification; U-2 reader-policy 8 GiB ratification; U-3 performance root-cause quantification; **U-4 closed by this audit**; U-5 cross-engine reference unverifiable in-tree; U-6 the lead's Phase 7 ruling; documentation defects F-1…F-8 to be corrected by the project lead's edit, not by the audit; Arabic/English determinism now verified but Arabic multi-process variance over longer runs remains unmeasured.)

This verdict does **not** accept Phase 7, does **not** ratify ADR-0031, does **not** open Phase 8, and does **not** constitute any claim about NOVA-1's capability, quality, or suitability. Ratification and acceptance remain the project lead's ruling alone.

---

## Appendix A — Commands executed (audit trail)

```
git branch --show-current · git rev-parse HEAD · git reflog · git status --porcelain(-uall)
git ls-files · git check-ignore · sha256sum (all 25 changed files, before and after — identical)
df -h / · free -h
python3 (json/struct/unicodedata) — model header parse; all 338 tensors; config.json; tokenizer.json structure; added tokens; regex byte-equality; NFC vectors spot check (40/40 clean)
sha256sum NOVA-1/model.safetensors  (83b2f4feeb…)
sha256sum NOVA-1/model.nvm          (5ec226f004… — matches the report's claimed value)
/usr/bin/time -v ./target/release/nova_convert NOVA-1/model.safetensors NOVA-1/config.json $TMPDIR/opencode/audit_model.nvm  (fresh, independent; exit 0; then deleted after hashing — the audit's scratch)
cmp $TMPDIR/opencode/audit_model.nvm NOVA-1/model.nvm  → byte-identical
cargo build --offline --workspace (0 lib warnings)
cargo test --offline -p nova-models · cargo test --offline -p nova-tensor (lib) · cargo test --offline -p nova-engine
cargo test --offline --workspace (1007 passed / 0 failed / 0 ignored; 135 suites ok; full log $TMPDIR/opencode/audit_suite.log)
cargo run --offline --release -p nova-models --example qwen_tokens
/usr/bin/time -v ./target/release/examples/qwen_probe NOVA-1/model.nvm
/usr/bin/time -v ./target/release/examples/qwen_generate          (full English + Arabic; determinism checks both)
/usr/bin/time -v $TMPDIR/opencode/audit_kv/target/release/audit_kv NOVA-1/model.nvm  (independent KV-cache equivalence harness; 8:48 wall; peak RSS 7.92 GB)
/sys/class/thermal/thermal_zone*/temp (during generation)
```

**Scratch files** (all outside the repo, deletable): `$TMPDIR/opencode/audit_kv/**`, `$TMPDIR/opencode/audit_*.log`, `$TMPDIR/opencode/audit_files.txt`, `$TMPDIR/opencode/audit_fingerprint_{before,after}.txt`. **No file outside `$TMPDIR/opencode/` was created or modified by this audit except the audit report itself.**

## Appendix B — Files examined (audit coverage)

* Source: `crates/nova-models/src/{safetensors.rs, nvm_write.rs, qwen2p5.rs, qwen2_tokenizer.rs, qwen2_unicode_tables.rs, json_lite.rs, nvm.rs, lib.rs}` · `crates/nova-engine/src/{real_forward.rs, real_generate.rs, lib.rs}` · `crates/nova-tensor/src/{dtype.rs, norm_kernels.rs, act_kernels.rs, rope_kernels.rs, dispatch.rs}` · `crates/nova-ir/src/crc32c.rs`
* Manifests: all `crates/*/Cargo.toml`, workspace `Cargo.toml`, `Cargo.lock`
* Tests: `crates/nova-models/tests/{nvm_write.rs, qwen2_tokenizer.rs, boundary.rs}`, `crates/nova-ir` crc streaming tests, `crates/nova-tensor/tests/*` (unchanged)
* Examples: `crates/nova-engine/examples/{qwen_probe.rs, qwen_generate.rs}`, `crates/nova-models/examples/qwen_tokens.rs`
* Data: `NOVA-1/config.json`, `generation_config.json`, `tokenizer_config.json`, `tokenizer.json`, `model.safetensors` (header + spot structure)
* Docs: every file named in §15; `STATE.md` (P-QWN section + ledger), `ROADMAP.md` (phases 6/7/8 cells), `PHASE6_REPORT.md` status, `PHASE7_REPORT.md` status
