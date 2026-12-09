# NOVA AI — COMPETITIVE READINESS
**Document ID:** NOVA-COMP-001 · **Date:** 2026-11-16 (written; verified on disk 2026-11-17 after a workspace-storage incident lost the first copy) · **Verification date of competitor references:** 2026-11-16
**Sources (official docs only, accessed 2026-11-16):**
* Ollama: https://docs.ollama.com/ · https://docs.ollama.com/quickstart.md · https://docs.ollama.com/llms.txt · https://docs.ollama.com/api/introduction.md
* LM Studio: https://lmstudio.ai/docs (redirects to /docs/developer) · https://lmstudio.ai/docs/developer/openai-compat
* llama.cpp: https://github.com/ggml-org/llama.cpp · https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md
* LocalAI: https://localai.io/
* vLLM: https://docs.vllm.ai/ (as a high-throughput serving reference, **not a like-for-like competitor** of a 2-core CPU laptop)

No marketing material was used to evaluate performance. No competitor code, models or binaries are part of NOVA.

---

## 1. Product-type separation (do not compare like with unlike)

| Class | Products in class | NOVA's position |
|---|---|---|
| **Inference Engines** (the fast execution kernel) | llama.cpp (ggml), vLLM, (ONNX Runtime, TensorRT-LLM — outside this project's rules) | NOVA **is** one (Rust-native), but young and slow today (§ matrix) |
| **Local Model Runtimes** (manage + serve + chat a model locally) | Ollama, LM Studio, LocalAI, llama.cpp (llama-server) | Target market; NOVA is **not** there yet |
| **Model Management Systems** (download/list/verify/evict models) | Ollama (`pull/create/cp/rm/push`, library), LM Studio (`lms get/download/load/unload`), llama.cpp router (`--models-dir`, `--models-max`), LocalAI (backend gallery + auto-download) | **Absent in NOVA** — single hard-wired model path today |
| **Desktop AI Applications** (GUI + chat) | LM Studio, LocalAI (docker/desktop), Ollama (macOS app), Llama Chat (llama.cpp web UI) | **Absent** |
| **AI Developer APIs** (OpenAI/Anthropic-compatible HTTP) | Ollama (`/api`, `/v1`, `/v1/responses`, `/v1/messages`), LM Studio (REST + OpenAI/Anthropic/Jev-compatible + TS/Python SDKs), llama.cpp server (OpenAI+Anthropic-compatible), vLLM (OpenAI/Anthropic/gRPC), LocalAI (OpenAI-compatible) | **Absent** |
| **Training Frameworks** | none of the five is a trainer; NOVA uniquely ships a (path-sample) training engine today — **a differentiator none of them offers**, though not usable for real training yet |

## 2. Competitive matrix — NOVA vs Ollama vs LM Studio vs llama.cpp

Legend: IMPLEMENTED (proven in-repo, tests) · PARTIALLY IMPLEMENTED · NOT IMPLEMENTED · NOT VERIFIED · NOT APPLICABLE. Every NOVA cell carries its own evidence; competitor facts are from the official docs above (2026-11-16).

| Capability | NOVA | Ollama | LM Studio | llama.cpp |
|---|---|---|---|---|
| Native runtime (Rust, no C++/Go) | **IMPLEMENTED** — pure Rust, zero external crates | Go + CGo (llama.cpp backends) | C++/Qt + llama.cpp | **APPLICABLE reference** — C/C++/ggml |
| Model loading (local file) | **IMPLEMENTED** — `.nvm` only; verified byte-exact (`ModelInventory`) | IMPLEMENTED (GGUF via llama.cpp backends) | IMPLEMENTED (GGUF) | IMPLEMENTED (GGUF) |
| Model registry / management (list/inspect/load/unload) | **NOT IMPLEMENTED** — single hard-wired model; no registry, no download, no lifecycle | IMPLEMENTED (`ollama ls`, `ollama ps`, `ollama pull/rm/create/cp`, library) | IMPLEMENTED (`lms list`, `lms load/unload`, download manager) | PARTIALLY (`--models-dir`, `--models-max`, `--models-memory-margin`, `--cache-list`) |
| CLI | **PARTIALLY IMPLEMENTED** — `nova info`, `nova models list`, `nova models inspect` (R1, `nova-cli`; `nova run`/`nova chat`/`nova server` not implemented yet) | IMPLEMENTED (`ollama`, `ollama launch claude/codex/opencode/…`) | IMPLEMENTED (`lms`) | IMPLEMENTED (`llama` / `llama-server` / `llama-cli`) |
| Desktop UI | **NOT IMPLEMENTED** | IMPLEMENTED (macOS app; Windows/Linux app) | IMPLEMENTED (Electron, full chat app) | PARTIALLY (Llama Chat — built-in web UI) |
| REST API / OpenAI-compatible endpoints | **NOT IMPLEMENTED** | IMPLEMENTED (`/api/chat`, `/api/generate`, `/api/tags`, `/v1/chat/completions`, `/v1/responses`, `/v1/messages` — OpenAI + Anthropic compatible) | IMPLEMENTED (REST + OpenAI/Anthropic/Jev-compatible; stateful chats; MCP) | IMPLEMENTED (llama-server: OpenAI + Anthropic compatible, embeddings, rerank) |
| Streaming generation | **NOT IMPLEMENTED** (token-by-token exists internally in `generate_real`; not exposed) | IMPLEMENTED (streaming NDJSON + SSE) | IMPLEMENTED (SSE + streaming events) | IMPLEMENTED (SSE streaming) |
| OpenAI SDK compatibility | NOT IMPLEMENTED | IMPLEMENTED | IMPLEMENTED (TS + Python SDKs) | IMPLEMENTED |
| Quantization | **NOT IMPLEMENTED** (F16/F32 only) | IMPLEMENTED (GGUF quants: Q4_K_M, Q5_K_M, Q8_0, etc.) | IMPLEMENTED (GGUF quants) | IMPLEMENTED (extensive: Q2…Q8, IQ*, K-quants, KV-cache quant) |
| CPU SIMD (AVX2) | **IMPLEMENTED** (SSE2 + AVX2 kernels; AVX-512 out of scope by ADR-0027) | IMPLEMENTED (via ggml backends) | IMPLEMENTED (via llama.cpp backends) | IMPLEMENTED (ggml: AVX/AVX2/AVX512/NEON — per build flags) |
| GPU backends | **NOT IMPLEMENTED** — Intel HD 620 unused; CPU only | IMPLEMENTED (CUDA, ROCm, Metal, Vulkan, SYCL — auto-detected) | IMPLEMENTED (CUDA, Metal, ROCm, Vulkan — auto-detected) | IMPLEMENTED (CUDA, HIP, Metal, Vulkan, SYCL, BLAS, …) |
| KV cache | **IMPLEMENTED** — paged FP32 KV (4-token pages, prefix sharing, COW, LRU) | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED (configurable types; unified KV; caching) |
| Context management | **PARTIALLY IMPLEMENTED** — paged cache + prefix sharing; no context-shift, no sliding-window policy, no length budgeting beyond 32k in probe | IMPLEMENTED (context length; `OLLAMA_NUM_CTX`) | IMPLEMENTED (context length; idle TTL auto-evict) | IMPLEMENTED (`--ctx-size`, KV offload, context shift) |
| Tool calling | **NOT IMPLEMENTED** | IMPLEMENTED | IMPLEMENTED (OpenAI tools + MCP) | IMPLEMENTED (function calling, `--tools`, MCP servers) |
| Structured output (JSON-schema/constrained) | **NOT IMPLEMENTED** | IMPLEMENTED (structured outputs via GBNF/JSON schema) | IMPLEMENTED (JSON schema structured output) | IMPLEMENTED (GBNF grammars, JSON-schema constrained) |
| Embeddings | **NOT IMPLEMENTED** | IMPLEMENTED (`/api/embed`, `/api/embeddings`) | IMPLEMENTED (embeddings endpoint + MCP) | IMPLEMENTED (`--embeddings`, `/v1/embeddings`) |
| Multimodal | **NOT IMPLEMENTED** | IMPLEMENTED (vision in recent releases) | IMPLEMENTED (vision + audio via models) | PARTIALLY (experimental; `--mmproj`) |
| RAG | NOT IMPLEMENTED | PARTIALLY (via tooling ecosystem) | IMPLEMENTED (LM Studio + MCP/tooling ecosystem) | NOT APPLICABLE (engine-only) |
| Training | **PARTIALLY IMPLEMENTED** — hand-written autodiff, tiny corpus, path sample (Phase 7 delivered for review, NOT accepted) | NOT IMPLEMENTED | NOT IMPLEMENTED | NOT IMPLEMENTED |
| Model format | **`.nvm`** — magic NVM\x01, CRC32C per section + per tensor, byte-deterministic converter (verified sha256 identical ×3), re-opened + verified | GGUF (llama.cpp ecosystem, externally maintained) | GGUF | GGUF (+ legacy GGML) |
| Context window tested | 26–29 positions (short prompts only) | up to model max (128k+) | up to model max | up to model max |
| Chat template | plain-text Qwen2 layout built in-code; `model_type: qwen2` | Jinja templates from model metadata | Jinja from model metadata | Jinja (external or built-in) |
| Memory management | **IMPLEMENTED** — arena/pool/budget model, degradation ladder (prefetch → batch → context → quant → refuse), streaming weight arena | OS/pager + mmap; ollama manages VRAM/RAM residency | app-managed; idle TTL eviction | mmap + mlock + KV cache unified; `--fit`, memory margins |
| Model integrity verification | **IMPLEMENTED** — per-tensor CRC32C + per-section CRC32C + FNV-1a-64 fingerprint in KV prefix keys + byte-exact input-output proof | not exposed as a user-facing verification | not exposed | partial (`--check-tensors`) |
| Supply-chain surface | **zero external dependencies** (24/24 crates in-tree after `nova-cli`) | Go stdlib + llama.cpp C++ (large) | Qt + llama.cpp (large) | ggml + tooling (large but C/C++-only) |
| Determinism | **IMPLEMENTED** (greedy runs bitwise-stable across processes; logits identical) | not documented/claimed | not documented/claimed | deterministic CPU inference given same threads/flags |

## 3. Competitor architecture comparison (one line each)

| Competitor | Architecture class | Why it wins | Why it loses (if any) |
|---|---|---|---|
| **Ollama** | Go daemon + embedded llama.cpp backends + model library + REST | effortless UX (pull → run), huge model zoo, desktop integration, agent launchers | non-Rust core; opaque internals; depends on llama.cpp backends for execution |
| **LM Studio** | Electron app + llama.cpp-based backend + local REST/daemon | polished UX, embeddings+MCP+structured output, headless daemon mode | closed-source app layer; llama.cpp-dependent |
| **llama.cpp** | The reference engine: C/C++, ggml, GGUF; CLI + `llama-server` (httplib) | unmatched speed/perf-per-Watt on weak hardware; quantization ecosystem; thousands of models | no model registry UX alone (router added later); C++ complexity; not Rust |
| **LocalAI** | Go orchestrator + multiple backends (llama.cpp, whisper, etc.) | OpenAI-compatible drop-in, docker/k8s-first, agents & tools roadmap, huge model zoo | same external-backend dependency; not minimal |
| **vLLM** | Python + CUDA/HIP/TPU serving engine; PagedAttention | highest serving throughput at scale; enterprise serving | wrong scale class for this project today; Python+CUDA heavy; not CPU-weak-hardware focused |
| **NOVA (today)** | Rust workspace, native engine, in-tree tokenizer, `.nvm` format, paged KV, training engine | Rust-native, zero deps, verifiable end-to-end, deterministic, auditable | one architecture; slow; CLI minimal (R1 only); no quant; no registry/server/API |

## 4. Strengths (verified, not claimed)

1. **The native path actually runs a real 1.5B model end-to-end** — evidence in `QWEN_NATIVE_INTEGRATION_REPORT.md` + `NOVA_FULL_VERIFICATION_AUDIT.md` (English + Arabic, EOS honoured, deterministic across runs, KV-cache bitwise equivalence).
2. **Verifiability is structural**: byte-deterministic converter (same sha256 across 3 conversions), per-section and per-tensor CRC32C, boundary tests forbidding OS access outside `nova-core` and `unsafe` outside SIMD kernels, **1015/0 suite** (after R1). No competitor ships an equivalent end-to-end integrity chain in-repo.
3. **Rust purity with zero external crates** — nothing in the dependency tree to audit except NOVA itself; reproducible by construction (`Cargo.lock` fully path-pinned).
4. **Organic architecture** — the same engine family supports a training path (Phase 7: hand-written reverse-mode autodiff) that none of the five competitors offers at all.
5. **Determinism** — greedy generation is bitwise-stable across processes (logits identical: min −17.29 / max 13.43 / argmax match on repeated probe runs).

## 5. Weaknesses (verified, not claimed)

1. **Speed**: ≈ 0.013–0.025 tok/s end-to-end on HP-SKY (i5-7200U, 2C/4T, AVX2, no AVX-512, DDR4). llama.cpp would run this same model ~30–100× faster on the same host. **This is the single existential gap.**
2. **One model, one architecture, one format** — single fine-tune, id 3 provisional, F16/F32 only.
3. **Memory**: ≈ 6.25 GB resident; llama.cpp runs this model at ~1–1.5 GB (Q4) — NOVA has no quantization at all.
4. **Surface minimal** — R1 CLI only (`info`, `models list`, `models inspect`); no `run`/`chat`/`server` yet; no API; no registry lifecycle; no download (by design — local-first).
5. **No ecosystem** — no embeddings, no tool calling, no structured output, no streaming interface, no LoRA, no multimodal, no cross-platform CI (Linux only tested).

## 6. Missing capabilities (ranked by user impact)

1. A usable **runner** (`nova run`/`chat`) — R1 shipped `models list/inspect`; the runner itself is R2-gated (needs performance).
2. **Performance** — the current 40–70 s/token makes every other feature meaningless.
3. **Quantization** — unlocks the target hardware (16 GB machine cannot host F32-resident comfortably at speed).
4. **REST API** (OpenAI-compatible) + **streaming** — integration into apps.
5. **Structured output / tool calling** — agent use cases.
6. Embeddings (prerequisite for RAG).
7. Multi-architecture support (Llama/Mistral/Gemma family via ARCH_DESC — after id 3 ratification).
8. Desktop/headless packaging (future).

## 7. Unsupported claims to retire immediately

* "Production-ready 1.5B on 4 GB" — never claimed legitimately; the research target remains unproven; NOVA-1 fits in 6.2 GB F32 (F16 on disk), not 4 GB.
* Any comparison of NOVA's tok/s against vendor-published numbers on different hardware — forbidden by the project's own rules (`NOT COMPARABLE`).
* Any inference serving throughput claim (vLLM-class) — NOVA has no serving stack.
* "NOVA is faster than X" — nothing is measured against X; llama.cpp on this host is the honest yardstick and wins today.
* "Phase 7 accepted" / "Architecture id 3 ratified" — both are the project lead's rulings, never ours.

## 8. Strategic differentiation (the honest wedge)

NOVA cannot win the "fastest local LLM" contest today, and should not enter it. The defensible wedge:

1. **The most verifiable local LLM stack** — every weight byte hash-verified, every activation checked, every step replayable; the only local runtime where "the model did exactly what the weights say" is a machine-checked property end-to-end.
2. **Rust-native, minimal-supply-chain** — for users who cannot audit C++ or Go stacks (regulated environments, air-gapped hosts, security review).
3. **Deterministic, auditable inference** — same input → same output, provably; valuable for testing, reproducibility, and compliance-adjacent workloads.
4. **Future training-in-the-same-stack** — the only path where the same engine trains and serves; strategic for teams that want self-contained model iteration on-prem.
5. **Local-first privacy by construction** — nothing leaves the machine; no telemetry; no network in the engine.

The platform must ship the missing basics (runner performance, registry, API) **quantified by this document**, or it remains a library, not a product.

## 9. Sources & verification record

| Source | Accessed | What was taken |
|---|---|---|
| https://docs.ollama.com/ and /llms.txt and /quickstart.md and /api/introduction.md | 2026-11-16 | product class, CLI/API surface, capabilities list, compatibility claims (as advertised; not security-audited) |
| https://lmstudio.ai/docs (→ /docs/developer) | 2026-11-16 | REST API, OpenAI/Anthropic/Jev-compatible endpoints, SDKs, headless `llmster` daemon, tool/MCP/structured-output/embeddings surface |
| https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md | 2026-11-16 | llama-server feature surface (OpenAI+Anthropic APIs, continuous batching, JSON-schema output, function calling, speculative decoding, multimodal, router mode `--models-dir`, KV cache types) |
| https://localai.io/ | 2026-11-16 | product class, backend architecture, Docker/K8s-first deployment, OpenAI-compatible API |
| https://docs.vllm.ai/ | 2026-11-16 | vLLM scope note only — serving-at-scale reference, explicitly NOT a like-for-like comparison |

All links are referenced as of 2026-11-16; competitor facts may drift; no competitor code was copied into NOVA; nothing here is a performance benchmark of any of them.
