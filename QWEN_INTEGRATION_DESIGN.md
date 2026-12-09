# NOVA AI — Qwen2.5-1.5B (NOVA-1) Native Integration — Design

**Document ID:** NOVA-QWAI-002 · **Date:** 2026-11-16 · **Companion to:** `decisions/ADR-0031-qwen2p5-native-integration.md` (provisional, awaiting ratification) · **Preceded by:** `QWEN_INTEGRATION_AUDIT.md` (Phase 1, done)
**Phase 2 of the integration brief — design of record. The implementation followed this document; where reality diverged, the divergence is recorded (§8).**

---

## 1. Tensor mapping (source safetensors → `.nvm` engine contract)

The `.nvm` tensor directory's name field is 32 bytes; the raw safetensors names do not fit (`model.layers.27.self_attn.q_proj.weight` = 38 B). The `.nvm` container therefore carries the **engine-contract names** this project's `RealModel` already resolves (id `2` fixture uses the same), and the full injective mapping is compiled into META (`tensor_name_map`), verified at load:

| safetensors (source) | `.nvm` | shape | dtype |
|---|---|---|---|
| `model.embed_tokens.weight` | `embed.weight` | `[151936, 1536]` | F16 |
| `model.norm.weight` | `final_norm.weight` | `[1536]` | F16 |
| `model.layers.{N}.input_layernorm.weight` | `layers.{N}.norm.attn.weight` | `[1536]` | F16 |
| `model.layers.{N}.post_attention_layernorm.weight` | `layers.{N}.norm.ffn.weight` | `[1536]` | F16 |
| `model.layers.{N}.self_attn.q_proj.weight` | `layers.{N}.attn.q.weight` | `[1536, 1536]` | F16 |
| `model.layers.{N}.self_attn.q_proj.bias` | `layers.{N}.attn.q.bias` | `[1536]` | F16 |
| `model.layers.{N}.self_attn.k_proj.weight` | `layers.{N}.attn.k.weight` | `[256, 1536]` | F16 |
| `model.layers.{N}.self_attn.k_proj.bias` | `layers.{N}.attn.k.bias` | `[256]` | F16 |
| `model.layers.{N}.self_attn.v_proj.weight` | `layers.{N}.attn.v.weight` | `[256, 1536]` | F16 |
| `model.layers.{N}.self_attn.v_proj.bias` | `layers.{N}.attn.v.bias` | `[256]` | F16 |
| `model.layers.{N}.self_attn.o_proj.weight` | `layers.{N}.attn.o.weight` | `[1536, 1536]` | F16 |
| `model.layers.{N}.mlp.gate_proj.weight` | `layers.{N}.ffn.gate.weight` | `[8960, 1536]` | F16 |
| `model.layers.{N}.mlp.up_proj.weight` | `layers.{N}.ffn.up.weight` | `[8960, 1536]` | F16 |
| `model.layers.{N}.mlp.down_proj.weight` | `layers.{N}.ffn.down.weight` | `[1536, 8960]` | F16 |

For `N` in `0…27`: 2 + 28×12 = **338 tensors**, all F16, payload span 0 → 3,087,428,608 bytes, zero overlap, no duplicates, injective mapping (338 distinct `.nvm` names), `lm_head.weight` **absent** (tied embeddings — embedding serves the LM head).

The converter refuses: a source carrying a tensor outside this contract, a missing contract tensor, any dtype other than F16, any shape other than the contract, a name collision after mapping, or a `config.json` whose geometry contradicts the template. The source file is opened read-only and never modified.

## 2. `.nvm` container layout (as written and verified)

```
NVM\x01 · format_major 1 · format_minor 0 · flags 0x1 (EMBEDDED_WEIGHTS)
endianness 01 02 03 04 · producer_toolchain "nova-convert (NOVA AI) 0.1.0"
architecture_id 3 (provisional) · parameter_count 1543714304 · tensor_count 338
quant_scheme_id 0 · metadata_length = len(META) · header_length (8-aligned)
section_table_offset · section_count 4 · header_checksum (CRC32C)
── section table (40 B/entry, name ≤ 16 B, offset/size/CRC32C/flags) ──
META       JSON document: tool, source (basename only), model_type, all config
           facts cross-checked against the template, architecture status
           (provisional id 3), storage policy ("F16 payloads preserved
           verbatim"), parameter_count, and the full 338-entry tensor_name_map
ARCH_DESC  40 bytes: {28, 12, 128, 2, 8960, 1, 1, 151936, 1, 0} + 6 zero bytes
TENSORS    338 entries × (78 + 16·rank) bytes: engine-contract names, F16
           dtype id 2, shape, row-major strides (layout 0), (scale 1.0,
           zero_point 0.0, group 0, flags 0), absolute payload offset (8-aligned),
           payload length, per-tensor CRC32C
WEIGHTS    PAYLOAD_INLINE (flags 0x2): F16 payloads verbatim, each aligned
           to 8 bytes; zero padding between tensors; per-section CRC32C
```

`WEIGHTS` size 3,087,428,608 B ≈ **2.88 GB** — above the reader's 1 GiB default cap, which is a reader policy, not a format rule (§3.2 sets no section limit); the large-model loader passes an explicit `ReaderConfig` (8 GiB).

Verification (already executed, on disk): `nova-convert` re-opens the written container with the canonical in-tree reader — every section CRC32C and every per-tensor CRC32C verified — **and** byte-compares every one of the 338 payloads against the source safetensors. Result: **338/338 byte-exact** (see `STATE.md` and the final report).

## 3. Architecture support in the engine (architecture id `3`)

Everything is data-driven from `ARCH_DESC` (P6-A10 discipline): `hidden = head_count × head_dim`, layers/FFN/vocab/tying from the descriptor. Flags/types validated at load (norm_type 1 RMSNorm, position_type 1 RoPE, quant 0, tying bit 0). RoPE θ is per-architecture in code (`QWEN_ROPE_THETA = 1e6` for id 3; id 2 keeps 10000.0).

Semantics for id 3 (wired in both the one-shot forward and the incremental KV-cache decode, plus the test-only scalar reference):

| Step | id 3 behaviour |
|---|---|
| Q/K/V projections | `[T,h]·Wᵀ + b` — bias required and loaded (`q:1536`, `k/v:256`); O projection has no bias |
| RoPE | rotate-half pairing, per-position θ=1e6, applied to q/k only, per head |
| Attention | GQA, causal, scale `1/√head_dim` (computed, never hard-coded) |
| SwiGLU | `z = silu(gate) · up` — `act.swiglu(up, gate)`, bitwise-equal to HF's `silu(gate) * up` by commutativity |
| RMSNorm | pre-norm, scale only, eps 1e-6 (unchanged) |
| LM head | tied embedding (unchanged) |
| KV cache | paged FP32, 4-token pages, prefix sharing, COW, LRU (unchanged) |

The full one-shot forward was initially wrong — RoPE interleaved pairing and fixture-swapped SwiGLU were carried over — and produced deterministic gibberish. Both were found by the integration's own audit step and fixed (see §8). The incremental decode path duplicated the same math; it was aligned in the same unit.

## 4. Loading strategy (memory)

| Pass | What | Peak |
|---|---|---|
| A | `fs::read` the 2.88 GB image → reader verification (header, directory, per-section and per-tensor CRC32C) → FNV-1a-64 weights fingerprint (folded into the KV prefix key — P6 behaviour) → **drop the image** | ≈ 2.9 GB + baseline |
| B | re-open the file; materialise tensors one at a time; **F16 → F32 decode** into the model (exact; every f16 is representable in f32) | ≈ 6.2 GB + baseline, never co-resident with the image |

Measured on this host (HP-SKY class, 16 GB RAM): model load ≈ 33 s, peak RSS during load ≈ 7.9 GB, decode RSS ≈ 6.25 GB.

## 5. Tokenizer (native, in-tree)

`tokenizer.json` is executed literally, not approximated:

* **NFC** — canonical decompose (recursive, Hangul algorithmic) → reorder by canonical combining class (stable) → compose (table pre-verified against Python's NFC at table-generation time). 19,553 pinned vectors verify it.
* **Pre-tokenizer** — the exact `Split(Regex(...))` pattern, matched by a hand-written matcher (leftmost, greedy): contractions, `[^\r\n\p{L}\p{N}]?\p{L}+`, single `\p{N}`, ` ?[^\s\p{L}\p{N}]+[\r\n]*`, `\s*[\r\n]+`, `\s+(?!\S)`, `\s+`. Unicode classes (`\p{L}` 677 ranges, `\p{N}` 144 ranges) generated locally from `unicodedata`, committed as source (`qwen2_unicode_tables.rs`, ~470 KB).
* **BPE** — the file's 151,387 merges resolved at load with product-collision and missing-symbol refusal; byte-level symbols (GPT-2 byte→unicode table) — all 256 must exist or the file is refused.
* **Added tokens** — 22 explicit ids (151643…151664), matched literally, longest-first, before normalization; deterministic decode; embedding-only ids (151665…151935) are refused with a message naming the gap.
* **Verification** — `decode(encode(x)) == x` byte-exact over the English/Arabic/mixed/chat corpus; determinism; pre-tokenizer totality on every corpus position; contract refusals (non-NFC normalizer, wrong pattern, broken merges); pinned Python-NFC vectors (19,553). The real `tokenizer.json` is exercised when present (gitignored; skipped with a printed note otherwise — never silently).

## 6. Memory/time budget on this host (measured, local only)

| Operation | Measured |
|---|---|
| `.nvm` conversion (safetensors → .nvm) | wall ≈ 57 s (both passes + re-open + 338 byte-compares); peak RSS ≈ 3.5 GB |
| Model load (pass A + B) | ≈ 33 s; peak RSS ≈ 7.9 GB |
| Forward, one position (T=1) | ≈ 12.9 s |
| Prefill (T=26) | included in generation run |
| Decode step | ≈ 59–71 s under sustained load (thermal throttling plausible on the 15 W part) — **local observation, never a benchmark, never published** |
| End-to-end chat probe ("capital of France?", English) | completed; EOS hit; ≈ 9.5 min for the English case |

## 7. What is verified (and how)

* **Container integrity** — canonical reader verifies every section CRC32C and every one of 338 per-tensor CRC32C before any byte is used; the converter then byte-compares all 338 against the source. **338/338 exact.**
* **Tokenizer** — see §5. Round-trip lossless on the pinned corpus; NFC verified against 19,553 pinned vectors; pre-tokenizer totality; contract refusals.
* **Engine** — dispatched path vs the test-only scalar reference: at T=1 on the real weights, argmax agreement, max-abs-diff 8.2e-5 (K-block accumulation order; documented, not hidden). The id-2 path is untouched (975 baseline + all prior tests stay green).
* **End-to-end** — prompt → token ids → paged-KV decode → text. English "capital of France" → `The capital of France is Paris.` + `<|im_end|>` (deterministic, EOS honoured). Arabic run recorded in the report.

## 8. Divergences from this design (honest record)

| Divergence | Resolution |
|---|---|
| Interleaved RoPE (fixture) vs rotate-half (Qwen2) — produced deterministic gibberish on the first e2e run | fixed in both the one-shot forward and the incremental decode; id 2 unchanged |
| SwiGLU `gate · silu(up)` (fixture) vs `silu(gate) · up` (Qwen2 MLP) — produced garbage with the above | fixed likewise (commutative operand swap); id 2 unchanged |
| Attention scale `0.25f32` hard-coded for head_dim 16 in the decode path | computed from `ARCH_DESC` (`1/√head_dim`) |
| Q/K/V biases absent from the decode path initially | loaded and added broadcast; required for id 3 (all-or-nothing check) |
| Reader's 1 GiB section cap rejects the real container | explicit 8 GiB reader configuration on the large-model path (format unchanged) |
| `nova-models` boundary pins (`std::fs` token scan; `nova-ir`-only dependency) | all OS access routed through the sanctioned `use std::fs;` idiom; the META writer and the safetensors header parser re-implemented in-tree (`json_lite`) — no dependency widened |
| Decode ≈ 59–71 s/token vs one-shot ≈ 13 s/token | recorded; probable sustained-load throttling; **not** investigated further in this delivery; never claimed as a benchmark |

## 9. Known limits

* No external/cross-engine numerical verification exists — correctness rests on the in-tree checks in §7. This is a recorded constraint, not a closed question.
* NOVA-1's quality, fine-tuning objective and safety posture are unknown and unassessed — nothing is claimed.
* 271 embedding-only ids (151665…151935) are unreachable from text input and refused for decode with a named error.
* No KV-cache eviction test at 32k context (RAM-bound; short prompts only).
* Greedy decoding only in the probes; generation_config sampling params (temperature 0.7, top-p 0.8) are recorded but were not exercised e2e.
