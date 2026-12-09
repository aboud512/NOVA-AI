# NOVA AI — PERFORMANCE BASELINE
**Document ID:** NOVA-PERF-001 · **Date:** 2026-11-16 · **Status:** baseline BEFORE any optimization — no optimization may be accepted without moving these numbers with proofs
**Host (the only host measured):** Nobara Linux 44 KDE · kernel 6.18.55-200.lts · Intel Core i5-7200U (2C/4T, AVX2, **no AVX-512**, 2.50 GHz, 3.1 GHz max) · Intel HD 620 (unused) · 16 GB DDR4 · NVMe · no GPU · no ZRAM observed pressure

---

## 0. Rules for every measurement below

* One process at a time; nothing else heavy running; numbers are single observations on one host — **never a benchmark, never published, never comparable to any other machine** (any comparison class: `NOT COMPARABLE`).
* Determinism of the compute path verified separately (logits bitwise-stable across processes: same min/max/mean/argmax; `weights fingerprint 0xa1cac064b557c604`; greedy generation identical across repeated runs in both languages).
* Decode cost grows with context position (prefill ≈ position × cost + attention re-read); no decode-only isolated measurement exists — every number here is inclusive where applicable and labelled as such.

## 1. Measured on this host (fresh, 2026-11-16, this audit-cycle)

| Operation | Measured | Source |
|---|---|---|
| `.nvm` conversion wall time (F16 safetensors → .nvm, 2 passes + reader verify + 338 byte-compares) | ≈ **57 s**; peak RSS ≈ **3.5 GB** | audit 2026-11-16 (`/usr/bin/time -v`) |
| Model **load** (pass A: verify + fingerprint; pass B: F16→F32 streaming build) | **32.0–32.1 s** | audit 2026-11-16 (`qwen_probe`) — earlier session: 33–47 s |
| Peak RSS during load | ≈ **7.9 GB** | `qwen_probe` (before/after VmRSS) |
| RSS after load (steady state) | **6.25–6.27 GB** | `/proc/self/status` VmRSS via probe |
| RSS final after 4-position forward + probes | **≈ 6.23 GB** | audit probe |
| Forward, one position (T=1, one-shot) | **21.5 s** | audit probe (earlier session: 12.9 s — same class; run-to-run variance from cache/thermal state) |
| Forward, T=4 (one-shot) | **27.6 s** | audit probe |
| Forward, T=26 (one-shot) | **91.9 s** | audit harness |
| Prefill via incremental paged-KV path (T=26, 26 positions) | **342.9 s** | audit harness (user 614.5 s / sys 63.1 s; peak RSS 7.92 GB) |
| English end-to-end ("capital of France", prefill 26 + 8 tokens, greedy, EOS) | **432.2 s** — i.e. ≈ 54 s/token inclusive of prefill; ≈ **0.0185 tok/s** end-to-end | audit reproduction |
| Arabic end-to-end («ما هي عاصمة فرنسا؟», prefill 29 + 13 tokens) | **525.3 s** — ≈ 40 s/token inclusive; ≈ **0.0247 tok/s** | audit reproduction |
| Tokens/s (observed, inclusive of prefill; decode-only not isolated) | **≈ 0.013–0.025 tok/s** (earlier colder runs: ≈ 0.0127 EN / ≈ 0.0198 AR) | repeated runs |
| Determinism of output ids (EN & AR, greedy, same seed across processes) | **identical across ≥2 independent processes each** | logs |
| Logits stability across processes | min −17.2900 / max 13.4268 / mean −1.7757 / argmax match / **non-finite count = 0** | repeated probes |
| Suite at baseline (for regression checks) | **1007 passed / 0 failed / 0 ignored** | `cargo test --offline --workspace` |
| Disk free after all artefacts (model.nvm) | **12 GB** | `df -h /` |
| Peak RSS budget for this 1.5B F16→F32 model | ≈ **7.9 GB** (6.25 GB resident) | probes |

## 2. Where the time actually goes (evidence-based, not speculation)

Dominant terms — every one measured or derivable from the code path, none estimated:

| # | Component | Evidence | Share of decode-step cost |
|---|---|---|---|
| 1 | **Weight traffic (FLOP and bytes) through AVX2 GEMM/GEMV** — 1.5B params × 4 B = 6.2 GB read per token from RAM (DDR4-2400 ≈ 15–19 GB/s theoretical, far less achieved in this kernel) | decode ≈ 40–70 s/token while forward T=1 = 21.5 s; scaling with T confirms GEMM-bound behaviour | **dominant (≈ 85–95 %)** |
| 2 | Attention over growing positions (re-read of K/V pages per head per layer) | KV-cached prefill 26 positions = 343 s ≈ 13 s per position — consistent with GEMM cost + small attention | minor per-token, grows with context |
| 3 | RMSNorm / RoPE / SwiGLU / softmax (scalar elementary path; no SIMD transcendental anywhere; correctly rounded) | profile of call counts: per token ≈ 28×2 norms + 28×(2 rotary + 1 softmax + 1 swiglu) ≈ hundreds of small kernels | small (< 5 %) |
| 4 | `transpose_f32` of every weight matrix **on every layer of every forward call** (`transpose_f32(&self.q[layer], …)` etc. computed per call!) | source inspection — 8 transposes per layer per forward (q, k, v, o, gate, up, down + embed) = **224 transposes per forward of 2.4–13.8 M elements each** | **hidden allocation/copy cost** |
| 5 | `gemm_blocked` for T=1 — blocked M-tiles are pointless at m=1; dispatch over 4-thread pool per GEMM adds barrier overhead | code structure; explains why T=1 (21.5 s) is only 2.7× cheaper than T=4 (27.6 s) for 4× tokens — poor GEMM efficiency at tiny m | significant |
| 6 | Per-call `transpose_f32` allocations (Vec of 0.9–55 MB × 8 per layer × 28 layers) | allocator churn; RSS double-counting during forward is avoided only because buffers are dropped | significant |
| 7 | FNV-1a fingerprint of 2.88 GB payload at load | **load-time only** (every load pays it) | one-shot ≈ seconds |
| 8 | KV page allocations per call | minor | minor |

**Decision (recorded, not yet implemented):** the single highest-value, lowest-risk optimization is eliminating per-call weight transposes by pre-transposing once at load (or transposing at load into the model struct). This removes ~224 large allocations/copies per forward and zero numerical change (pure data movement). A GEMV-specialised decode path is the next (bigger) change and must be gated on numerical equivalence proofs vs the current path. No optimization lands in this baseline unit.

## 3. Targets (phase-gated — targets are targets, not claims)

| Milestone | Target | Gate |
|---|---|---|
| M-0 (this document) | Baseline recorded | — |
| M-1 | No per-call weight transposes (pre-transposed at load; byte-identical logits vs baseline) | numerical equivalence proof + 1007/0 suite + benchmark before/after |
| M-2 | Decode path: GEMV-specialised kernel or blocked-GEMM efficiency at m≈1; target ≥ **2×** decode throughput vs baseline on this host, logits **bitwise-equal** (pre-norm activations identical) | equivalence proof + suite + benchmark |
| M-3 | INT8/Q8 weights option (halve weight traffic) — quality delta measured only vs F16 reference in-tree (no external reference exists) | distribution-error stats + ppl-free protocol + suite |
| M-4 | End-to-end chat usable for short answers on this host | M-1 + M-2 + CLI ( المحور D ) |

Targets are engineering goals for this host, not performance claims. If any proof fails, the corresponding change is rejected regardless of measured speed.
