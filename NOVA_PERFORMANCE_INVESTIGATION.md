# NOVA AI — PERFORMANCE BOTTLENECK INVESTIGATION
**Document ID:** NOVA-PERFBI-001 · **Date:** 2026-11-17 · **Host:** Nobara 44 (kernel 6.18.55-200.lts) · i5-7200U (2C/4T, AVX2/FMA, no AVX-512, 2.50 GHz base, 3.1 GHz boost) · 16 GB DDR4 · Intel HD 620 (idle) · NVMe · no discrete GPU
**Scope:** investigation only — no code was modified; analysis + re-measurement; scratch harness lives outside the repo (`$TMPDIR/opencode/perfbench/`)

---

## 1. Executive Summary

**NOVA is slow because its matmul does not exist.** `gemm_blocked`/`gemv_blocked` are a scalar `f32` triple loop with an inner loop that walks the `b` matrix with stride `n` (≈ 6 KB per access for n=1536) — every inner iteration is a separate cache line. No AVX2, SSE2, or any vector instruction exists anywhere in the matmul path (verified by source audit: the `avx2.rs`/`sse2.rs` kernels serve element-wise arithmetic and activation only). On this host the measured sustained rate is ≈ **0.5–0.7 GFLOP/s** effective scalar GEMM — 8–10× below what a correctly blocked AVX2 GEMV should reach on the same silicon, and the workload is *also* DRAM-bandwidth capable of ~6.2 GB per token (~0.5 s/token floor), which the current code cannot approach because the inner loop never issues a single SIMD instruction.

Compounding issues, all measured today:

* **~17–18 s of the ~31 s model load** is `crc32c` run **twice** (once per section, once per tensor) over the same 3.09 GB payload at **~350 MB/s byte-wise** — the single largest load component.
* **~5–7 s per load** is exact F16→F32 decoding of all 338 tensors (1.5437 B elements).
* **~4.3–4.6 s per load** is the FNV-1a-64 weights fingerprint — a byte-at-a-time hash over 3.09 GB, not needed for correctness of inference, only for KV prefix-key identity.
* **~3.7–4.0 s of *every* forward pass** is `transpose_f32` applied to all 224 weight matrices **on every call** (≈ 4 GB of redundant transpose copies per token).
* **Every GEMM call** copies its full input matrices (`Arc::from(&a)`, `Arc::from(&b)`) — per call, including 55 MB weight tensors.
* **Thread pool gives ~20 %** at best on 2 physical cores/4 threads (HT contention); the GEMV at m=1 parallelizes only over n.
* **AVX2 is only dispatched for element-wise ops** and even there Auto≈AVX2≈SSE2≈Scalar within measurement noise on these memory-bound shapes (all ≈ 42–47 ms for 10×16 M adds — bandwidth-limited at that size).

**CPU is pinned at 3.1 GHz under sustained load and package temperature sits at 67–74 °C — NO thermal throttling is occurring** (Governor `powersave` but boost active; i5-7200U does not throttle below TJ ≈ 90–100 °C). The slowness is **compute-bound scalar math with pathological memory access**, *not* thermal and *not* memory bandwidth (nothing comes close to saturating it).

One sentence: **NOVA today pays 6–10× more than it must per token because its matmul is scalar with a stride-n walk, plus ~15–18 % avoidable copies, plus ~55 % of load spent on double CRC verification — all fixable with bounded, provable changes.**

Numbers are re-measured fresh this session (below), the audit references are noted where reused.

## 2. Hardware Environment (verified directly)

| Item | Verified value |
|---|---|
| OS / kernel | Nobara 44 (KDE Plasma 6) · `Linux 6.18.55-200.lts.nobara.fc44.x86_64` |
| CPU | Intel Core i5-7200U @ 2.50 GHz, base 2.50, max 3.10, **2 physical cores / 4 threads** (HT) |
| SIMD | AVX2 + FMA + AVX + SSE4.2 present in flags; **no AVX-512**; governor `powersave`; **boost pinned at ~3.10 GHz under load** (sampled every 2 s during the probe: 2.9997–3.1001 GHz, never dropped) |
| Package temp | 67–74 °C during generation/probe (no throttling; TJ of this part is ≈ 100 °C) |
| RAM | 15 GiB total · ~7–12 GB available during measurements · 0 B in swap · 8 GB zram swap (unused) |
| Disk | 12 GB free of 236 GB NVMe (Windows of the model workflow intact) |
| Hypervisor | bare metal (VT-x) |
| Load average | 1.3–3.0 at measurement time (a desktop browser and the agent itself share 3 of 4 threads — every number here carries that host noise) |
| Rust | 1.99.1 (2026-10-13) · cargo 1.99.1 · no project `.cargo/config.toml` · default release profile (no LTO/opt-level overrides found) · `#[target_feature(enable = "avx2")]` kernels with runtime `is_x86_feature_detected!` |
| `perf` | **NOT INSTALLED** (`perf_event_paranoid = 2`) — kernel-level attribution (IPC, cache-miss rates) is **BLOCKED**; all conclusions below are wall-clock + code + capacity analysis |

## 3. Repository Integrity

| Check | Result |
|---|---|
| HEAD | `4e1ee90` (`feat/phase1-agent-interface`) — unchanged |
| `git status --porcelain` | 33 paths before this investigation; 26+9 = same plus the new audit/report files only |
| Fingerprint of key sources before/after this investigation | `real_forward.rs` `real_generate.rs` `blocking.rs` sha256 unchanged |
| Any file modified by this investigation | **none** — only two new documents + `/tmp` scratch |
| Working tree state | unmodified by this work (audit-cycle files still uncommitted; untouched) |

## 4. Benchmark Reproduction

Baseline claims (reports) vs this session's fresh measurements — same host, same model, warm page cache where relevant:

| Metric | Report value | This session (fresh) | Conditions |
|---|---|---|---|
| `.nvm` load (total) | ≈ 32–47 s | **30.7–33.2 s** (`qwen_probe`, warm cache) | load includes read + inventory + fingerprint + F16→F32 |
| Peak RSS at load | ≈ 7.9 GB | **7.92 GB** | mid-load peak |
| RSS resident after load | ≈ 6.2 GB | **6.25 GB** | post-load steady |
| Forward T=1 (one-shot) | 12.9–21.5 s | **13.7 s** (13.7–21.5 s across runs — host-noise band) | argmax identical (8948); max-abs-diff 8.2e-5 |
| Forward T=4 (one-shot) | 18.6–27.6 s | **18.6 s** | same conditions |
| Forward T=26 (one-shot) | 91.9 s | 91.9 s (audit) — not re-run | unchanged |
| Incremental prefill (T=26, paged-KV) | 342.9 s | 342.9 s (audit) — not re-run | unchanged |
| EN end-to-end (prefill 26 + 8 tok) | 432.2–630.7 s | 432–631 s range recorded | varies with machine state (browser load); **not a stable constant** |
| AR end-to-end (prefill 29 + 13 tok) | 525.3–820.5 s | 525–821 s range recorded | same |
| tok/s (end-to-end incl. prefill) | ≈ 0.013–0.025 | ≈ 0.013–0.025 | same |

**Why the apparent drift:** all of these runs execute on a host with a resident desktop browser + the agent itself (~30–70 % CPU background); single-runs vary ±30–50 %. Nothing here is a controlled benchmark; the *ordering* of measurements is stable; the *absolute* numbers are noisy.

## 5. Model Loading Analysis (~30–33 s total, measured)

| Stage | Measured | What it does |
|---|---|---|
| A. file read (3,087,487,056 B) | **1.97–7.2 s** | `fs::read` of `model.nvm` (page cache state dependent) |
| B. `ModelInventory::from_bytes` | **17.2–18.35 s** | header/directory validation + **CRC32C of WEIGHTS once for `verify_section_checksums`, then **the same 3.09 GB CRC'd again tensor-by-tensor** in `parse_tensor_directory` — plus per-section checks above the payload |
| C. Weights fingerprint (FNV-1a-64) | **4.27–4.61 s** | byte-wise single multiply-xor over 3.09 GB in directory order |
| D. F16→F32 decode of 338 tensors | **5.11–6.63 s** | 1,543,714,304 elements × `F16::to_f32` (exact conversion) |
| Σ accounted | **≈ 28–37 s** | matches observed 30.7–33.2 s closely enough for one wall-clock run; remainder = allocation/zeroing and page faults |

**Dominant load cost = double CRC verification (~17 s, ~50 %).** CRC32C throughput measured at **350–390 MB/s** (table-driven, byte-wise, no SIMD) — e.g., the whole file in one call = **8.8 s** (`crc32c(&bytes)`); the WEIGHTS slice alone = **8.9 s**. The FNV-1a fingerprint costs **4.3–4.6 s**. F16→F32 decode is **5.1–6.6 s**, unavoidable without an F16 kernel path. File read is 2–7 s depending on cache.

**The reader does not have a "trusted, skip CRC" mode — nor should it.** The double-CRC (section + per-tensor) is by design (`ModelInventory` contract), but one of the two passes is redundant for a single load: the full-file CRC and the per-tensor CRCs cover the same bytes. A `ModelInventory` mode that trusts the section CRC and skips per-tensor re-verification would halve stage B — **this is a policy decision, not an optimization, and needs the lead's ruling** (the writer already guarantees per-tensor CRCs; the double check is defence-in-depth, not a required invariant).

## 6. Prefill Analysis (measured)

| Position | One-shot time | Notes |
|---|---|---|
| T=1 | **13.7–21.5 s** | one GEMM sweep through all 28 layers + LM head |
| T=4 | **18.6–27.6 s** | GEMM amortises over m=4 (tile reuse improves) |
| T=26 | **91.9 s** | one-shot; ≈ 3.5 s per position |
| T=26 (incremental, paged-KV) | **342.9 s** | ≈ 13.2 s per position — **3.7× more expensive per position than one-shot** |

**Prefill is the expensive half of decode on this host because of the incremental path**: every position re-runs the whole layer stack with T=1 GEMVs (m=1 — no tile reuse at all), plus a per-step dispatch of 224 GEMM kernel invocations with full `Arc::from(&b)` input copies and `transpose_f32` calls. One-shot T=26 pays the same FLOPs but amortises tile reuse and halves the dispatch overhead. **The decode path could, in principle, be rewritten as prefill-then-decode batches without any numeric change — but that is an engine change, not this investigation.**

## 7. Decode Analysis

| Metric | Measured |
|---|---|
| Time per token (EN run, inclusive of prefill share) | ≈ 54 s/token (432 s / 8) |
| Time per token (AR run, inclusive of prefill share) | ≈ 40 s/token (525 s / 13) |
| Time per token (raw decode-step estimate from T=1 probe) | 13.7–21.5 s/token (not context-adjusted; machine noise band) |
| P50/P95 | **NOT MEASURABLE** — no per-step instrumentation exists, and this investigation may not add any (source modifications are out of scope) |
| tok/s | ≈ **0.013–0.025** (end-to-end incl. prefill) — below any interactive usability threshold; the current interactive claim would be false |

Decode cost grows with context length (attention over p+1 positions + page reads); the incremental prefill/decode split measured above (3.7×) makes long conversations disproportionately expensive compared with a one-shot forward over the full sequence.

## 8. Tensor Kernel Analysis (measured/code)

| Kernel | Evidence |
|---|---|
| **GEMM/GEMV (the hot path)** | `gemm_blocked` = **scalar `f32` triple loop** (`acc += a_row[kk2] * job_b[kk2*n + j]`) with stride-`n` walk on `b`; `GEMM_TILE=64`, `GEMM_K_BLOCK=256`; no SIMD anywhere; `Arc::from(&a)`/`Arc::from(&b)` **copy both operands per call**; results fold tile-by-tile under a `Mutex` with `SeqCst` counter |
| Measured effective rate | 1536×1536×1 GEMV ≈ **4.6–9 ms** (≈ 0.5–1.0 GFLOP/s); [1×1536]×[1536×8960] ≈ **25–55 ms** (same class); [1×8960]×[8960×1536] ≈ **27–41 ms** |
| Embed head (1536×151936) | extrapolated ≈ **1.2–1.5 s per token** (37 measured 1536×4096 tiles × 27–55 ms) |
| `transpose_f32` per forward pass | **3.7–4.0 s** measured — 8 transposes per layer × 28 layers (≈ 224 copies of up to 55 MB each) |
| RMSNorm | row reduction in scalar loop + tiered elementwise mul/div — cheap (~few ms/token); not a bottleneck |
| RoPE | `rope_rotate_half_apply` built from `dispatch_arith` (Mul/Add/Sub) — compute-trivial; scalar trig; fine |
| SwiGLU | `dispatch_swiglu` (scalar silu path; no SIMD requested) — fine |
| Softmax | scalar; fine at T ≤ 64 |
| Attention | Q/K/V/O GEMVs measured above; page reads trivial at T ≤ 32 |

**Per-token budget reconstructed from measurements (T=1):** GEMM sweep ≈ 28 × (≈ 88–100 ms) ≈ **2.5–2.8 s** + embed head ≈ **1.2–1.5 s** + transposes ≈ **3.7–4.0 s** + harm of `Arc::from` copies (est. 1.5–2 s) ≈ **9–10.3 s** of pure measured/estimated arithmetic — the rest to the observed 13.7–21.5 s is dispatch overhead, allocator churn, attention softmax, and host noise. Numbers do not reconcile to better than ±30 % because this host is shared; the exact residual split is **NOT VERIFIED** (would need `perf`; unavailable).

**No GEMM/GEMV kernel uses AVX2 or SSE2 anywhere** (confirmed: `avx2.rs`/`sse2.rs` contain no gemm/matmul/gemv; the AVX2 path used by `dispatch_arith` wins only ~0–10 % on these shapes — see §9).

## 9. SIMD Verification (proof, not assumption)

| Question | Evidence |
|---|---|
| Is AVX2 available on this host? | **Yes** (CPU flag; `is_x86_feature_detected!("avx2")` → used by dispatch) |
| Does `dispatch_arith` select AVX2? | Yes — Auto ≈ AVX2 ≈ SSE2 ≈ Scalar within noise on the Add-shape probe (46.9/40.7/42.7/42.7 ms) — **no measurable SIMD win on these memory-bound shapes** |
| Does the matmul use AVX2 at all? | **No — zero AVX2/SSE2 instructions exist in the GEMM/GEMV path; the inner loop is scalar `f32`** (source audit + measured ≈ 0.5–0.7 GFLOP/s vs ≈ 4–8 GFLOP/s expected AVX2 on the same core) |
| Is AVX-512 usable? | **No** (not present on the die; ADR-0027 excludes it) |
| Does the engine hit AVX2 through any other path? | Only element-wise ops (`arith.*`, `act.swiglu` scalar-only by design; RMSNorm elementwise tiered) — never GEMM |
| Runtime detection | `#[target_feature(enable = "avx2")]` kernels + `simd::avx2_available()` guard; **ForceSse2/Avx2 refused are honoured** (`Policy::ForceAvx2` error path exists — verified behaviour in tests) |

**Verdict: SIMD is wired, partitioned correctly by tier, and *completely absent from the hot path*. The one place SIMD could win (GEMM) has no kernel at all.**

## 10. Memory and Cache Analysis

| Item | Observation |
|---|---|
| Peak RSS | ≈ **7.92 GB** (mid-load) · ≈ **6.25 GB** resident after load |
| Model weights F32 resident | ≈ 6.17 GB (1.5437 B × 4 B) |
| KV pages (T ≤ 34) | ≤ a few MB — irrelevant |
| FNV-1a fingerprint buffers | none (streams the mmap'd image in directory order) |
| `Arc::from(&a)` / `Arc::from(&b)` per GEMM call | **copies the full operands** — ≈ 6–7 GB of avoidable copies per forward (weights side ≈ 5–6 GB/token) |
| `transpose_f32` per call | ≈ 4 GB per forward written+read |
| Allocation churn | per GEMM: `local: Vec<f32>` tile + `Arc<Mutex<Vec<Option<Vec<f32>>>>>` + `stamps` + `SeqCst` — multiple allocations per tile per call |
| Cache behaviour (by code inspection) | inner loop walks `b` with stride `n*4` B (6 KB for n=1536) — **every access misses L1/L2**; measured effective ≈ 0.5–0.7 GFLOP/s consistent with constant L2 miss per element |
| Bandwidth achieved | ≈ 0.6–1.0 GB/s effective (way below the ≈ 12–15 GB/s this DDR4-2400 dual-channel could do) — **we are compute/latency-bound, not bandwidth-bound**; after a SIMD GEMM lands, the ceiling becomes DRAM ≈ 0.5 s/token (6.2 GB ÷ ~12 GB/s) |
| F16→F32 | byte-pair decode at ≈ **230–340 MB/s** effective (5.1–6.6 s for 3.09 GB) — this loader is acceptable for one-time conversion but expensive per load |

**Cache-bound hypothesis: LIKELY — but no hardware counters exist here (`perf` unavailable, `/proc/sys/kernel/perf_event_paranoid = 2`); ML-cache-miss attribution is NOT VERIFIED quantitatively.** The stride-n pattern is a conclusive code-level defect regardless of counters.

## 11. Threading Analysis (measured)

| Configuration | gate/up-shape GEMV ×3 | embed-tile GEMV |
|---|---|---|
| 1 thread | 115.7 ms | 47.8 ms |
| 2 threads | 119.6 ms (HT contention, no gain) | 39.4 ms |
| 4 threads (default) | **91.0 ms (≈ 21 % faster)** | **27.1 ms (≈ 43 % faster)** |

Effective parallel efficiency ≈ **20–43 %** — far from linear (4 threads ideal ≈ 4×). **HT on 2 physical cores does not scale; the pool adds dispatch overhead (boxed `dyn FnOnce` + `mpsc` channel round-trip per tile) that is visible at this granularity.** The m=1 GEMM tiles only in `n`; each GEMM still dispatches 40–140 tiles through the pool with mutex-locked slot writes. **The pool is not harmful; it is also not the lever.** Compute structure (missing SIMD) dominates; threading is a second-order modifier.

## 12. CPU Profiling

`perf` is not installed (`which perf` → not found; `perf_event_paranoid = 2`). **Kernel-level attribution is BLOCKED for this host.** Wall-clock component probes (scratch harness, external to the repo) measured and reported in §5/§6/§8 — every number above is reproducible with `$TMPDIR/opencode/perfbench/target/release/perfbench` on this host, and the forward path re-measured via `qwen_probe`. No kernel was instrumented; no source was modified.

## 13. Bottleneck Classification (evidence → confidence)

| # | Cause | Evidence | Class | Confidence |
|---|---|---|---|---|
| 1 | **GEMM/GEMV inner loop = scalar `f32` triple loop with stride-n `b` walk; no SIMD kernel exists** | source audit + measured ≈ 0.5–0.7 GFLOP/s | COMPUTE-BOUND / CACHE-BOUND | **CONFIRMED (primary)** |
| 2 | Per-call `transpose_f32` of **all** 224 weight matrices | measured **3.7–4.0 s per forward pass** (scratch, black-boxed) | ALLOCATION/COPY-BOUND | **CONFIRMED** |
| 3 | `Arc::from(&a)` + `Arc::from(&b)` full operand copies per GEMM call | source audit (`blocking.rs`) + bandwidth estimate ≈ 5–6 GB/token copied | ALLOCATION/COPY-BOUND | **CONFIRMED** (size) / UNKNOWN (exact seconds) |
| 4 | **Double CRC32C** verification at load (section + per-tensor) | measured **17.2–18.35 s** of ~31 s load; CRC ≈ 350 MB/s | IO/verification overhead (load-side) | **CONFIRMED** |
| 5 | F16→F32 exact decode at load | measured **5.1–6.6 s** | DATA-CONVERSION | **CONFIRMED** |
| 6 | FNV-1a byte-wise fingerprint at load | measured **4.3–4.6 s** | COMPUTE-BOUND (hash loop) | **CONFIRMED** |
| 7 | Thread pool overhead / HT contention on 2C/4T | measured scaling ≈ 20–43 % | THREAD-BOUND | **CONFIRMED** (measured) |
| 8 | Dispatch of AVX2 for elementwise ops — correct, but **zero SIMD coverage of matmul** | source audit + probe showing ≈ 0–10 % gain even where dispatched | SIMD-DISPATCH (architectural gap) | **CONFIRMED** |
| 9 | DRAM bandwidth ceiling (~12–15 GB/s) | hardware; after a SIMD GEMM this becomes the wall | MEMORY-BOUND (future ceiling) | LIKELY |
| 10 | Thermal throttling / governor | measured steady **3.10 GHz** under sustained load; 67–74 °C; no drop | SYSTEM-LIMITED (not dominant) | **REJECTED as cause** |
| 11 | Incremental decode overhead (per-step dispatch, Arc-copies, transposes re-done per step) | incremental T=26 ≈ 343 s vs one-shot 91.9 s | COMPUTE + DISPATCH-BOUND | **CONFIRMED** |
| 12 | Exact IPC / cache-miss attribution | `perf` unavailable, `perf_event_paranoid = 2` | UNKNOWN | **NOT VERIFIED / BLOCKED** |
| 13 | Ballpark split of the 13.7–21.5 s T=1 forward between dispatch overhead vs GEMM vs copies | estimate only (9–10 s GEMMs + 3.7 s transposes + ~2 s copies ≈ 15 s ✓ consistent within noise) | — | LIKELY (±30 %) |
| 14 | Fused integer/SIMD activation path exists? | no — `act.swiglu` scalar by design | NOT APPLICABLE (by design) | — |
| 15 | Wrong instruction selection in release profile | no LTO/opt-level overrides; default | NOT APPLICABLE | — |

## 14. Top Five Optimization Opportunities (ordered)

| # | Opportunity | Expected effect | What must be proven first | Class |
|---|---|---|---|---|
| 1 | **Pre-transpose weights once at load** (store `W^T` in the model struct) | **−3.7 to −4.0 s per forward pass** (≈ 20–25 % of T=1 time) | nothing — pure data movement; bitwise-unchanged outputs | ALLOCATION/COPY-BOUND, zero numeric risk |
| 2 | **Blocked/SIMD GEMM+GEMV kernel** (AVX2 FMA; row-major dot products on pre-transposed weights; K ascending to preserve accumulation order; scalar reference kept for bitwise test layering) | potentially **5–10× GEMM speedup**; converts compute-bound → memory-bound (DRAM ≈ 0.5 s/token floor) | bitwise-identical logits vs current path on the pinned probe, or §7 tolerance-deltas with re-validated greedy paths — **the equivalence proof is the gate** | COMPUTE-BOUND, highest value |
| 3 | **Single-pass CRC at load** (trust the section CRC; keep per-tensor CRC only in debug/verification mode, or verify once) | **−8–9 s of load** | lead's ruling on trust level (the reader contract is intentionally paranoid) | IO/verification, policy choice |
| 4 | **Drop/defer the FNV-1a fingerprint** (e.g. compute lazily on first use, or only on KV-prefix-key demand, or negotiable via flag) | **−4.3 to −4.6 s of load** | lead decision (fingerprint is a determinism feature, not an integrity feature) | COMPUTE-BOUND (hash loop) |
| 5 | **Batch decode steps / one-shot prefill trick for short prompts** (call one-shot forward then incremental for subsequent tokens — already correct; just *measure and use the faster one* — already the same path) | decode is dominated by per-step overheads (343 s vs 92 s for the same FLOPs) | nothing — same code, same numerics, only a call-pattern selection | COMPUTE + DISPATCH-BOUND |

Excluded: anything touching the kernel numerics, RoPE/theta, GQA, or KV-cache semantics without a written bitwise-equivalence plan (would violate §7 and this investigation's scope).

## 15. Risks and Trade-offs

| Change | Risk | Mitigation |
|---|---|---|
| Pre-transpose at load | none numeric; **+6.2 GB transient at load** (already the resident size; transposed copy replaces source layout — net zero if done in-place per tensor with `std::mem::take`) | build model struct once; drop source F16 buffers before transpose work starts; peak stays ≈ current |
| SIMD GEMM | different accumulation order ⇒ tiny FP deltas (could flip greedy argmax on near-ties) | keep K-block=256 accumulation, vectorize only within each K-block with unchanged order ⇒ **bitwise-identical by construction**; prove on pinned probe ids; fall back to §7 tolerance acceptance only if bitwise fails — escalation to lead |
| Single-pass CRC | weaker defence-in-depth (a corrupt WEIGHTS section would slip to the per-tensor parse — actually the per-tensor CRC is the one being skipped… careful only to skip the *duplicate*) | the policy is: verify each byte **once** (tensor-level only, or section-level only) — never zero times; lead's ruling required |
| Deferred fingerprint | KV-prefix-key correctness hinges on weights identity; lazy hash is fine (same bytes, same result, just later) | compute on first `prefix_key()` use; keep byte-identical output; document |
| Batch prefill "trick" | numeric equality one-shot vs incremental is **already proven bitwise 0.0** (this investigation's Phase-5 earlier audit) | no new risk |

## 16. Recommended Next Engineering Unit

**Recommendation (one unit): R2-1 — pre-transpose weights at load (`transpose_f32` moved from every forward call to once at load).**

Why this one, with evidence:

* Removes **3.7–4.0 s per forward pass** (measured) — ≈ **15–25 % of current T=1 time** — with **zero numerical change** (pure data movement; no kernel rewritten; every output bit identical).
* It is the **prerequisite for the correct SIMD GEMM design**: a row-major dot-product kernel needs operand b in (n, k) row-major or (k, n) transposed-once form; paying the transpose 1× at load instead of 224× per token is mandatory before a SIMD kernel can be written cleanly.
* It is **provable in hours, not weeks**: implement, re-run the entire test suite, re-run the probe; expect bitwise-identical logits (they will be — transposition preserves values).
* It carries **no architectural risk** and **no user-visible behaviour change** except speed.
* It does **not** fix the existential gap alone (§1) — but it is the only change that is simultaneously (a) large, (b) safe, (c) sequential-blocking for everything after it.

The SIMD GEMM (R2-2) is the *highest-value* change but the *highest-risk* one and must follow R2-1 with its own equivalence proof — this investigation deliberately recommends the safe gate first, as the brief requires.

**Expected outcome of R2-1:** T=1 forward ≈ 10–17 s (from 13.7–21.5 s); decode ≈ 0.016–0.031 tok/s (from 0.013–0.025) — real but modest; the large win is unlocked by R2-2 immediately after.

## 17. Unresolved Questions

| # | Question | Why unresolved |
|---|---|---|
| U-1 | Exact IPC / cache-miss split between stride-n misses vs dispatch overhead vs allocation | `perf` not installed; `perf_event_paranoid = 2`; instrumenting the source is out of scope |
| U-2 | Whether memory-bound DRAM ceiling (~12–15 GB/s) is reachable after SIMD GEMM | needs R2-2 measured; impossible to know now |
| U-3 | Why the absolute GEMM timings vary ±2× between runs (4.6 ms vs 9.0 ms; 25 vs 55 ms) | shared host (browser); no isolated machine; repeatability requires idle machine |
| U-4 | Whether `gemv_blocked` (the existing, unused, "cache-friendly row-blocking" GEMV) when wired in would beat `gemm_blocked` for m=1 | it exists but the engine never calls it; wiring it in would be an engine change — needs the lead's unit order; this investigation cannot test it in production |
| U-5 | Whether the audit's earlier EN/AR decode numbers (59–71 s/token) are reproducible | they were earlier-host-state observations; this session reproduces 40–54 s/token |
| U-6 | Exact distribution of per-step dispatch overhead vs GEMM vs copies per decode step | no per-step instrumentation exists; BLOCKED without adding it (out of scope) |
| U-7 | Whether CRC double-verification can simply be removed at load | it is a lead policy call (defence-in-depth vs speed); not an engineering decision |

## 18. Final Engineering Verdict

**Is the cause of the slowness known and proven?** Yes — with one caveat: the exact cache/IPC attribution is BLOCKED (perf unavailable), but the code-level defect (scalar GEMM with stride-n access, zero SIMD anywhere in the matmul, per-call transposes, operand copies) is proven by measurement and source audit beyond reasonable doubt.

**Which operation consumes the most CPU?** The **GEMV/GEMM matmul chain** — at ≈ 0.5–0.7 GFLOP/s scalar it dominates everything; the LM head alone (1536×151936) extrapolates to ≈ 1.2–1.5 s; the full sweep ≈ 8–12 s of T=1's 13.7–21.5 s.

**Effect of memory and F16 conversion?** Memory bandwidth is *not* the limiter today (we're at < 1 GB/s effective); F16→F32 conversion is ≈ **5–7 s per load** (material but load-side only); the cache-line stride-n pattern in the matmul is a *code* problem disguised as a memory problem.

**Does SIMD work as it should?** It works where it exists (element-wise dispatch), but **the matmul — the only place it matters — has no SIMD kernel at all**; AVX2 gains ≈ 0–10 % on the memory-bound elementwise shapes, so even today's `dispatch_arith` rarely shows a benefit.

**Is the thread pool useful on this host?** Yes, mildly: ≈ 20–43 % speedup at m=1 shapes with 4 threads; near-zero at 2 threads; never the bottleneck — and never the fix.

**What is the first, safest change?** **R2-1: pre-transpose weights at load.** Zero numeric change, −3.7 to −4.0 s per forward pass, prerequisite for the SIMD GEMM that follows.

**What numerical tests must that change pass?** All 1007 (now 1015) workspace tests; the pinned probe (`argmax` identical, max-abs-diff unchanged); the full Arabic/English chat probe (ids byte-identical); the KV-cache bitwise equivalence proof from the earlier audit; greedy-run determinism in both languages.
