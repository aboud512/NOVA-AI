# NOVA AI — QWEN INTEGRATION AUDIT
**Document ID:** NOVA-QWAI-001 · **Date:** 2026-11-16 · **HEAD before work:** `4e1ee90` (branch `feat/phase1-agent-interface`)
**Mode:** audit only — no repository modification beyond the three new documents listed here (this file; `docs/adr/ADR-0031-qwen2p5-native-integration.md`; `QWEN_INTEGRATION_DESIGN.md`).

---

## 1. Repository audit (verified on disk, 2026-11-16)

| Fact | Value | Command |
|---|---|---|
| Working tree | `feat/phase1-agent-interface` | `git status --short` |
| Modified, uncommitted files | `.gitignore` (NOVA-1 ignore rule, `??`-set untouched) | `git status --short` |
| Untracked model directory | `NOVA-1/` (ignored, never committed) | `git status --short`, `.gitignore:NOVA-1/` |
| HEAD | `4e1ee90` | `git log --oneline -1` |
| Tracked files | 362 | `git ls-files \| wc -l` |
| Rust LOC (all crates) | ~72,891 | `git ls-files '*.rs' \| xargs wc -l` |
| Crates | 23, zero external dependencies | `ls crates/`; `grep -rn 'path = ' crates/*/Cargo.toml` |
| Total commits | 94 | `git log \| wc -l` |
| Passing tests (baseline) | **975 passed, 0 failed** | `cargo test --offline --workspace` |
| Phase status | 0–6 accepted (5/6 with recorded conditions); Phase 7 delivered for review, **NOT accepted**; Phase 8 **closed** | `STATE.md` header |
| Phase 7 vs this brief | This brief is **not Phase 7 work**; it is an addendum to Phase 6's delivered-for-review stack. It does not open Phase 8. | Per rule of engagement (`STATE.md`, `PHASE6_REPORT`) |
| Specs | All ratified (2026-11-14) **except** `MODEL_FORMAT_SPEC.md` (`Phase 0 — draft`) and `spec/ir/nir-format.md` (`Phase 0 — draft`) — now also Approved by `P6-SPECS` | `grep -rn 'Status:'` of spec files |
| Tolerance table §7 | **Ratified — project lead, 2026-11-14** | `TENSOR_ENGINE_SPEC.md` line 10 |
| Open issue O-phase6-01 | **Closed (O6-FIX, 2026-11-14)** — weights fingerprint in the KV prefix key | `STATE.md` §4 |

### 1.1 Crate layout relevant to this brief

| Crate | Role | LOC |
|---|---|---|
| `nova-models` | `.nvm` / `.nvt` / `.nvd` readers + synthetic fixture | ~4,740 |
| `nova-engine` | RealModel + synthetic path + prefill/decode + paged KV | ~5,625 |
| `nova-tensor` | Scalar/SSE2/AVX2 kernels, dispatch, gemm | ~8,136 |
| `nova-vm` | IR semantic interpreter (reference) | ~4,220 |
| `nova-runtime` | Allocator, ledger, KV arena | ~7,114 |
| `nova-training` | Autodiff core (P7) | ~4,066 |

No `safetensors` parser exists anywhere in the workspace (grep across all `.rs`).

---

## 2. Model compatibility analysis (Qwen2.5-1.5B, fine-tuned)

Files under `NOVA-1/` (verified, never modified, never tracked by git):

| File | Size | Format |
|---|---|---|
| `model.safetensors` | 2.88 GiB (3,087,466,808 B) | SafeTensors, 338 tensors, **F16**, header CRC-not-required (safetensors has no per-tensor checksums; only an 8-byte LE header length + JSON) |
| `config.json` | 1,372 B | `Qwen2ForCausalLM`, `model_type: qwen2` |
| `tokenizer.json` | 11.4 MB | Qwen2 BPE (`family: Qwen2Tokenizer`), ByteLevel pretokenizer + NFC |
| `tokenizer_config.json` | 693 B | eos `<\|im_end\|>`, Qwen2 chat template exists in `chat_template.jinja` |
| `generation_config.json` | 242 B | eos [`151645`=`<\|im_end\|>`, `151643`=`<\|endoftext\|>`], rep-penalty 1.1, temperature 0.7, top-p 0.8, top-k 20 |

### 2.1 Architecture (derived from `config.json`, verified against tensor shapes)

| Field | Value |
|---|---|
| Model family | `Qwen2ForCausalLM` — fine-tuned (weight layout, RoPE θ, RMSNorm match §4 pattern of Qwen2.5) |
| Parameters | **1,543,714,304 (1.54 B)** |
| Layers | 28 |
| Hidden size | 1536 |
| Attention heads | 12 |
| KV heads (GQA) | **2** |
| Head dim | 128 |
| Intermediate size | 8960 |
| Vocab size | **151,936** |
| Max position embeddings | 32,768 |
| RMSNorm ε | 1e-6 |
| RoPE θ | **1,000,000** (note: NOT 10,000 — the engine currently hardcodes 10,000) |
| Activation | `silu` (SwiGLU pair) |
| Tying | `tie_word_embeddings: true` (embed == lm_head) |
| Sliding window | none (`use_sliding_window: false`) |
| Dtype | `F16` (float16) — **full precision weights, NOT quantised** |

Tensor directory (338 tensors, all F16, payload span 0 → 3,087,428,608, zero overlap):

| Class | Count | Shape (typical) |
|---|---|---|
| `embed_tokens.weight` | 1 | `[151936, 1536]` (234.6 MB) |
| `layers.N.input_layernorm.weight` | 28 | `[1536]` |
| `layers.N.self_attn.{q_proj,k_proj,v_proj,o_proj}.weight(+bias)` | 28 × 8 | Q `[1536,1536]`, K/V `[256,1536]`, O `[1536,1536]`; Q/K/V have **biases**, O does not |
| `layers.N.post_attention_layernorm.weight` | 28 | `[1536]` |
| `layers.N.mlp.{gate_proj,up_proj,down_proj}.weight` | 28 × 3 | gate/up `[8960,1536]`, down `[1536,8960]` |
| `model.norm.weight` | 1 | `[1536]` |

### 2.2 Tokenizer coverage

`tokenizer.json`: base vocab 0–151,642 (151,643 entries) + 22 added tokens (ids up to **151,664**, `<\|im_start\|>`=151644, `<\|im_end\|>`=151645). Total 151,665 explicit entries. `config.json.vocab_size` = **151,936** — the remaining 271 ids (151,665…151,935) are absent from the text tokenizer vocabulary (reserved, vision-related pads) — they appear in the embed table but are unreachable from text inputs. Text-only inference is unaffected.

### 2.3 Compatibility with the current `.nvm` / engine stack

| Pressure point | Status | Verdict |
|---|---|---|
| `.nvm` container (magic, CRC32C, sections) | P6-W1 supports `F16` payloads? TensorDType ids 1–7 ⇔ `f32, f16, bf16, i8, u8, i32, f64` | **YES**, spec §3.3 authorises F16 payload storage |
| Arch descriptor `ARCH_DESC` (40 B) | Has exactly the fields a decoder-only needs: block_count, head_count, head_dim, kv_head_count, ffn_width, norm_type, position_type, vocab_size, tying_flags, quant_scheme_id | **YES** — Qwen2.5 values fit exactly |
| Architecture id | 1 = synthetic tiny, 2 = §4-small. Need new **id 3 = Qwen2/Qwen2.5 decoder-only** | **REQUIRES NEW ID** (proposed; ratification is the lead's decision) |
| Engine loader (`RealModel::from_bytes`) | refuses any dtype ≠ F32 (`tensor.dtype != TensorDType::F32` ⇒ `NOVA8007`) | **REQUIRES CHANGE**: F16 payload must be accepted (or cast F16→F32 at load) |
| GEMV kernels | `gemm_blocked` requires F32 operands in memory | **REQUIRES CAST** F16→F32 at load (simplest, zero kernel changes, 6.2 GB resident) |
| Q/K/V **biases** | Engine does NOT support biases (Qwen2 standard has them) | **REQUIRES CHANGE**: extend matmul with optional bias add, or fold bias into projection kernels |
| RoPE θ = 1e6 | engine carries `REAL_ROPE_THETA: f32 = 10000.0` (single global) | **REQUIRES CHANGE**: per-architecture theta (new constant or ARCH_DESC-extended spec — see §5) |
| SwiGLU | `dispatch_act` SwiGLU is correct (`gate × silu(up)`) | **NO CHANGE** |
| RMSNorm | `dispatch_rms_norm` is correct, eps passed per call | **NO CHANGE** (eps = 1e-6 will be passed) |
| KV cache | Paged KV (Phase 4) supports any n_layers/n_heads/head_dim | **NO CHANGE** (config: layers=28, heads=2 kv, head_dim=128) |
| Perplexity harness | None exists in project | **NOT TESTED — no ground-truth reference available in-tree** |
| Test vectors | None vs an external engine/reference | **BLOCKED** (local-only policy: we write our own references and cross-check numerically inside NOVA) |
| Disk space | 16 GiB free; F16 `.nvm` needs 3.1 GB; F32 `.nvm` would need 6.2 GB | **TIGHT**: F16-on-disk + F32-on-load |
| RAM | ~8.7 GiB available; f32 weights = 6.2 GiB + activations + KV cache (32k ctx won't fit) | **FEASIBLE** with short context (prompt ≤ 256 positions) |
| Speed | i5-7200U, AVX2, 4 logical cores; 1.5B params ≈ 3 GFLOP per token per matrix multiply | Expected ~1–3 tokens/s — **NOT a defect**; a CPU inference fact |
| Avoided externals | `transformers`, `llama.cpp`, `torch` — all off-limits | **WILL NOT USE** — pure Rust in-tree |
| Tokenizer | Qwen2 BPE present locally (`tokenizer.json`) | **SUPPORTED IN PRINCIPLE**; must be implemented from scratch (~300–500 lines + tests) |
| `.nvc` checkpoint | NVC magic etc. exists for training resume | OUT OF SCOPE for this brief (no training) |

---

## 3. Decision — is it possible to begin?

**YES, with recorded constraints:**

1. **New architecture id `3`** (`decoder-only Transformer, Qwen2.5-1.5B fine-tune "NOVA-1"`) — provisional until the project lead ratifies the id.
2. **F16 payload in `.nvm`; engine casts F16 → F32 at load** (over the spec's §3.3 which already authorises F16); memory peak ~6.2 GiB — acceptable on 16 GiB RAM.
3. **Language modifications**: Q/K/V projection kernels take an optional bias; RoPE angle computed with per-architecture θ (id 3 → 1e6). No spec change required — θ carried by code constant for id 3 (documented, like `EPS=1e-6`).
4. **Honest benchmarking limits**: no cross-engine reference; all reference vectors are generated inside NOVA by the same kernels; all loss/logit deltas are recorded, never published as claims; nothing in this integration makes any 1B/4GB claim; nothing is published.
5. **Rule compliance**: no external crates, no unsafe outside the SIMD kernels, all direct OS access stays inside `nova-core`; no Phase 8; no Phase 7 acceptance.

**Blocking items that must be resolved BEFORE any code lands** (all resolved by explicit decision in this audit):

| # | Item | Resolution |
|---|---|---|
| B-1 | Architecture id number for Qwen2.5-FT | **id `3`** (provisional; binding id assignment remains the lead's ratification) |
| B-2 | Weight storage precision in `.nvm` | **F16 payloads** (spec-legal; zero information loss vs source) |
| B-3 | F16→F32 cast location | **At load inside the loader** (single cast per tensor, no kernel changes elsewhere) |
| B-4 | Bias support | **Extend Q/K/V matmul kernels with optional bias** (new code path in `nova-engine` only — no nova-tensor rewrite) |
| B-5 | RoPE θ handling | **Constant for id 3, documented in code** (θ is an architecture-invariant, not a runtime parameter) |
| B-6 | Tokenizer strategy | **Native Qwen2 BPE**, byte-level, identical byte-to-unicode table as the file, NFC normalisation; no approximation |
| B-7 | Reference verification | **Cross-check inside NOVA** (F32 reference vs F16-stored path) — never claim external-engine agreement |
| B-8 | Commit discipline | Only units are committed after tests pass & review; no big-bang commits; `.gitignore` keeps `NOVA-1/` out of history forever |
| B-9 | Speed expectations | Report real observed tokens/s; never publish; never claim against any other engine |
| B-10 | Anything touching §15/§14 of reports | NOT in scope — this brief integrates a model, it does not reopen Phase 6 acceptance |

---

## 4. What is currently TRUE (baseline before this work)

- `.nvm` and `.nvt` containers are read/written in-tree (P6-W1) with CRC32C validation.
- The engine runs the synthetic id-2 path end-to-end, bitwise-verified vs a scalar reference.
- The training phase closed NOT accepted (`PHASE7_REPORT` v0.8).
- Nothing about Qwen2.5 exists in-tree today; nothing exists for F16 anywhere (all dtype checks fail with `NOVA8007`).

## 5. Success criteria (this brief)

| # | Criterion | Status after the work lands |
|---|---|---|
| 1 | `model.safetensors` converts to `.nvm` with byte-exact checksums | to be recorded |
| 2 | NOVA Engine executes a forward pass on the real weights | to be recorded |
| 3 | Tokenizer round-trips Arabic+English byte-exactly vs its own spec | to be recorded |
| 4 | Generation produces real tokens in English & Arabic | to be recorded |
| 5 | KV cache verified across ≥ 4 generation steps | to be recorded |
| 6 | All existing 975+ tests remain green | to be recorded |
| 7 | A report making honest claims (no benchmark claims, no 1B/4GB) | this file + the final report |
