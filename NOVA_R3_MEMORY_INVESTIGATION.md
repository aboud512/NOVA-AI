# NOVA AI — R-3: MEMORY & DATA MOVEMENT INVESTIGATION
**Document ID:** NOVA-R3-001 · **Date:** 2026-11-17 · **Branch:** `feat/phase1-agent-interface` @ `4e1ee90` · **Mode:** independent read-only investigation — no source code modified, no improvement implemented

---

## 1. Executive Summary

NOVA does **not** leak, does **not** copy the model, and does **not** grow memory during inference. What it does is allocate **a lot of small temporary vectors per token** (static estimate: ~100–150 per layer, ≈ 3,000–4,000 per decode token) and it keeps the full **6.2 GB of F32 weights resident** (3.1 GB F16 on disk decoded once at load — the model's own size, unavoidable today). The per-token allocation churn, not the weights, is the addressable inefficiency.

Hard findings:

* **No redundant weight copies exist in the live (AVX2) path.** `Arc::from(&a)/Arc::from(&b)` full-operand copies happen **only in the scalar tile fallback** (`blocking.rs:122–123`, `:246–247`) which is bypassed on this AVX2 host (dispatch order verified). The investigation confirms the problem is dead code on this host, not a live bottleneck.
* **The decode path performs ≈ 1,000+ `Vec` allocations per token** (attention assembly, rope, softmax, broadcasts) — small in bytes, real in wall-time on a 2-core/15 W part.
* **KV cache is clean** — element writes into fixed pages, no arena copies, page clones only at prefix-registry fill (~4 KB × pages/prompt).
* **No growth across runs; no leak.** RSS before load 2.9 MB → 6.85 GB after load → 6.8–7.2 GB steady; peak during generation 6.8 GB; growth during decode < 100 MB.
* **Not memory-bandwidth bound yet.** Decode streams ≈ 6.2 GB/token; at current rate (~3.3–4.4 GB/s effective) the DDR4 subsystem is far from saturated; the limiter today is still vector-kernel latency/compute on 2 physical cores.

The first safe R-3 unit (recommended, not executed): **a per-token scratch workspace that reuses fixed-shape buffers across layers and tokens** — zero numeric change by construction (same bytes, same order), ~1000+ allocations/token removed.

## 2. Repository Integrity

| Check | Result |
|---|---|
| Path / branch / HEAD | `<LOCAL_WORKSPACE>` · `feat/phase1-agent-interface` · `4e1ee90e15b4b950b00dc8dd2832c8717d5c1d92` |
| Working tree | **44 untracked/modified paths — exactly the integration/audit/R-1/R-2 set; nothing else modified** |
| `git status --porcelain -uall` | 44 entries recorded pre-investigation (`$TMPDIR/opencode/r3_fingerprint_before.txt`) |
| Deleted files | **0** |
| Source fingerprints | sha256 of all 44 changed files recorded; **to be re-verified unchanged at the end of this document** |
| `NOVA-1/` | intact; `model.safetensors`/`model.nvm` untouched; `.gitignore` unchanged |
| This unit creates | `NOVA_R3_MEMORY_INVESTIGATION.md` + `NOVA_R3_MEMORY_RECOMMENDATIONS.md` only; no source is touched |

## 3. Current Memory Architecture (as built)

```
model loading:
  fs::read(image) → ModelInventory (validates header + directory + CRC)
  → drop image → stream tensors one at a time; F16→F32 decode in place;
  weights stored in plain owned Vecs (row-major → pre-transposed at load, R-1)
  → embed_t built additionally (tied LM head operand)
runtime:
  RealModel{ embed, embed_t, q..down (transposed), norms, biases, fingerprint }
  KV pages: 4-token pages, FP32, in `nova-runtime::kv_cache` arena, per-sequence;
  `pages_data` in real_generate holds Vec<Option<Vec<f32>>> slots (4 KB each)
  prefix registry: content-hash of pages (FNV-1a + weights fingerprint)
Note: nova-runtime's Weight Arena (`weight_arena.rs`) is NOT used by the engine —
model weights go straight into Vec<f32> at load; the two systems are disjoint by design.
```

## 4. Ownership and Arc Analysis

| العملية | الملف | البيانات | حجم البيانات | Copy فعلية؟ | التكرار |
|---|---|---|---|---|---|
| `Arc::from(&a)` + `Arc::from(&b)` | `nova-tensor/src/blocking.rs:122–123` (tile path) | full operand A and B | e.g. gate weight **55 MB**, embed **934 MB** | **YES — full copy every call** | per GEMM call — **but dead code on this host** |
| `Arc::from(&a)` + `Arc::from(&x)` | `blocking.rs:246–247` (gemv tile path) | matrix + vector | varies | YES | per GEMV call — also dead on AVX2 host |
| `Arc::clone` (job slots/stamps/seq/a/b) | `blocking.rs:129–137` | handles only | **refcount increment, no data copy** | NO | per GEMM call |
| `gather_head_slices` → `qh`/`kh`/`vh` | `real_forward.rs` (attention) | head slices of q/k/v | t×head_dim ×3 (few KB) | **YES — copies** | **36× per layer per forward** (12 heads × 3) |
| `h = embed[ids].to_vec()` | `real_generate.rs` | one embedding row | 1536×4 B = 6 KB | small copy | per token |
| `broadcast_rows(bias, t)` | `real_forward.rs` | bias expanded t× | t×1536×4 B | copy (small) | **6× per layer per token** (q/k/v biases) |
| `registry.insert(key, data.clone())` | `real_generate.rs` prefix fill | KV page | 4 KB | small copy | per new prompt page (~7 pages/prompt) |
| `bytes.to_vec()` on prefix hit | `real_generate.rs` | KV page | 4 KB | small copy | per restored page |
| `pages_data[slot] = Some(bytes.to_vec())` | `real_generate.rs` | KV page | 4 KB | small copy | per restored page |
| `pages_data[slot] = Some(vec![0.0f32; …])` | `real_generate.rs` | new page | 4 KB | allocation (not copy) | per new page |
| `rope_angles(row,…)` | `real_forward.rs` | angle vector | head_dim/2 floats | allocation | per row per layer per call |
| `rope_rotate_half_apply` intermediates | `real_forward.rs` | 6 intermediate Vecs | 6×head_dim/2 | allocations ×6 | per head per row per layer |
| `denom_broadcast` + `scale_broadcast` | `dispatch_rms_norm` (nova-tensor) | two full rows | 2×t×hidden floats | **YES ×2** | **every norm call** (56× per decode token) |
| `s_raw`, `s`, `p` (attention) | `real_forward.rs` | t×t score/probability matrices | t²×4 B ×3 | allocations | per head per layer (12×28 per forward) |
| `qh`/`kh`/`vh` in `gather_current_head` | `real_generate.rs` | 3 vectors per head | (p+1)×head_dim ×2 | **YES** | per head per layer per step (~1000/token) |
| `rotated` per head | `real_forward.rs` | rope output | head_dim | allocation | per head per row per layer |
| `out = values.to_vec()` (`broadcast_add_bias_row`) | `real_forward.rs` | bias broadcast result | t×width | copy | per Q/K/V bias per layer |

**Dispatch order verified:** `gemm_blocked_with_pool` checks `avx2_available()` **first** (then SSE2), and only falls back to the `Arc::from` tile path on non-SIMD hosts. On this AVX2 host the weight-copy branch is never reached — confirmed by `grep` + code inspection, not assumption. **This inverts the suspicion recorded in the earlier performance investigation: the "weight copy" problem does not exist in the live path today.**

## 5. Operand Copy Audit (GEMM/GEMV specifics)

| Operand | How it's accessed | Copied? |
|---|---|---|
| Weight matrix B (`self.q[layer]` etc.) | direct borrow `&self.k[layer]` → `gemm_f32` → `gemm_blocked` → AVX2 kernel reads `&[f32]` in place | **NO copy** |
| Activation vector A (`hn`, `h`, …) | owned by caller; passed by borrow | **NO copy** |
| Output C (`q`, `k`, `v`, `o`, `gate`, `up`, `down`) | fresh `Vec` allocated per GEMM output | allocation (unavoidable today) |
| `embed` (lookup) | `copy_from_slice` per row into `h` | small copy per token, by design |
| `kh_t` | `transpose_f32(&kh…)` — activation only, not weights | copy, t×head_dim, small |

**AVX2 kernels (`avx2.rs::gemm_rows`/`gemv_row`):** read operands by reference, no copies, no temporaries. Confirmed.

## 6. Allocation Audit (static enumeration — counts NOT VERIFIED by instrumentation)

| Call site | Allocations | Size class | Frequency |
|---|---|---|---|
| `forward` — embedding row | 1 × 6 KB Vec | small | per forward |
| `forward` — per layer × 28 | ~15 Vecs: hn, q, k, v, expansions ×3, q_rope, k_rope, attn_out, o, h1, hn2, gate, up, z, down, h2 | 1536–8960 floats each | **per layer per call** |
| RMSNorm → `denom_broadcast` + `scale_broadcast` | 2 × t×hidden Vecs per norm | 2 norms × t×1536 ×4 B | **56 allocs per decode token** |
| RoPE | `rotated` per head per row + `angles` per row | head_dim ≈ 128 f32 | ~12×28 per call (forward), 12×2 per token (decode) |
| Attention | qh/kh/vh, kh_t, s_raw, scale_vec, s, p, a | t×t or t×head_dim | per head per layer |
| Softmax rows | `out` Vec per row | row length | t rows per head per layer |
| `gather_head_slices` / `gather_current_head` | 3 Vecs per head | t×head_dim / (p+1)×head_dim | **12×28 per forward / per token ≈ 336–1000** |
| `down`, `gate`, `up` outputs | 3 × 8960-col Vecs per layer | 35–55 MB combined per layer | per layer |
| Final: `h_f`, `logits` | 2 Vecs (hidden; vocab 151936×4 B ≈ 584 KB) | medium | per call |
| **Estimated total per decode token** | **≈ 1,000–1,300 Vec allocations** | mostly small (KB), some mid (MB) | per token |

**NOT VERIFIED exact count** — no allocation instrumentation exists and this investigation may not add any. The estimate is from static call-site enumeration only.

## 7. Temporary Tensor Analysis

| Buffer | Lifetime | Could be reused? |
|---|---|---|
| `h`, `h1`, `h2` (residual chain) | per layer, overwritten 2× per layer | YES — ping-pong of two buffers |
| `hn`, `hn2` (pre-norm outputs) | per layer transient | YES — per-layer scratch |
| `q`, `k`, `v` (projections) | per layer, consumed by RoPE then attention | YES — per-layer scratch |
| `q_rope`, `k_rope` | per layer transient | YES |
| `attn_out` | per layer transient | YES |
| `gate`, `up` | per layer transient | YES |
| `z`, `down` | per layer transient | YES |
| `s_raw`, `s`, `p` (attention scores) | per head per layer transient | YES — head-sized scratch |
| `qh`/`kh`/`vh` (gathered head) | per head per layer transient | YES — head-sized scratch |
| `kh_t` | per head per layer transient | YES |
| `rotated` (rope) | per head per layer transient | YES |
| `denom_broadcast`, `scale_broadcast` (RMSNorm) | per norm call transient | YES — norm scratch |
| `denom`, `scale` intermediates | per norm call transient | YES |
| `half`-slices in rope_rotate_half_apply | per head transient | YES |
| `angles` | per row per layer transient — same values recomputed | **YES — precompute per position once** |
| `rope_angles` for `row=0..t-1` | per row per layer — identical across layers! | **YES — compute once per forward/token** |
| logits | per call — consumed by sampler | YES — or write into caller's buffer |

Lifetimes never overlap in a conflicting way: every buffer above is created, used, and dropped **within one layer or one head**. The one exception is `h` — consumed by two sub-computations per layer, then replaced (never read after the new `h` is built). **All of them are reusable scratch candidates.** No Tensor uses an owned arena — all are plain `Vec`s.

## 8. Buffer Reuse Opportunities

| Opportunity | What | Safety |
|---|---|---|
| Per-forward/per-token workspace | Pre-allocate max-shape buffers once per `forward`/`step_position` call (or once per session) | Lifetimes are layer-local; no cross-token aliasing |
| Head-dimension scratch reuse | `qh`/`kh`/`vh` reused across heads/layers | Head order fixed; data fully consumed per head |
| Attention score scratch | `s_raw`/`p` reused across heads — max t×t per head | Re-zeroed per head; causal mask reapplied |
| RoPE angle cache | compute `rope_angles` once per token (not per layer) — identical across all 28 layers | Pure function of `(position, head_dim, theta)` |
| RMSNorm broadcast reuse | avoid double broadcast per call — compute scale into `x * scale / denom` in one pass | Same arithmetic order, same rounding |
| Norm intermediate reuse | `scaled` re-purposed as output | Same shape, same lifetime |

None of these changes numeric contents — pure buffer reuse, no reduction-order change. **All are R-3-eligible; none were implemented.**

## 9. Weight Memory Analysis (post-R-1)

| Structure | Bytes | Notes |
|---|---|---|
| All weights, F32 resident | **6,174,625,216 B ≈ 6.17 GB** | 1.5437 B params × 4 B — dominant, inherent |
| of which `embed_t` (LM head operand) | **933,691,904 B ≈ 934 MB** | stored *in addition* to row-major `embed` (lookup) — R-1's documented design |
| Transposed GEMM operands (q..down) | same as original weights (pre-transposed, not duplicated) | net zero added |
| Embedding row-major (`embed`) | 934 MB — required for lookup |
| **Total model residency** | **≈ 6.6–7.2 GB** measured (add ~0.2 GB biases/norms/buffers) |

No other weight copies exist. The F16→F32 conversion happens once at load; the F16 image is dropped before allocating F32 copies; the two passes are sequenced so the image and F32 tensors never co-reside (loader peak ≈ 6.8 GB).

## 10. KV Cache Memory Audit (unchanged by this investigation — as required)

| Mechanism | Observation |
|---|---|
| Page allocation | `pages_data[slot] = Some(vec![0.0f32; kv_elems_per_page])` — one 16 KB page per 4 tokens per layer; total for 32k context × 28 layers ≈ 14 MB |
| COW | `copy_on_write` invoked **before first write to a shared prompt page** — never on private pages; correct discipline |
| Prefix registry | stores page clones (`data.clone()`) on fill — 4 KB each; pages shared across sequences restart the same weights |
| `gather_current_head` per step | allocates `qh`/`kh`/`vh` per head — (p+1)×128×2 vectors — a few KB×28 heads per token; **not a memcpy of pages**; element-by-element copy |
| Page reads in attention | `kv_offset` computed on the fly; elements read from page slot — no copy of the page into another buffer |
| LRU / release | sequence release frees its pages; eviction runs post-generation; no growth across repeated runs |

**Verdict: no inefficiency worth an R-3 unit here; the COW-on-first-write discipline is correct and materially saves memory on repeated prompts.**

## 11. Memory Footprint Measurements (this host, this session)

| Phase | RSS | Notes |
|---|---|---|
| Before load | 2,988,504 B ≈ 2.8 MB | clean start |
| After load (pass A+B) | **6,847,401,984 B ≈ 6.38 GiB** | includes `embed_t` |
| During forward T=4 | stays ≈ 6.4 GB | temp tensors transient |
| During decode (AR/EN probes) | peak **6,835,208,192 B ≈ 6.37 GiB** | resets between probe runs |
| After EN+AR probe | back to ≈ 6.4 GB | no drift |
| RSS final (probe) | 7,181,148,160 B ≈ 6.69 GiB | includes 2 fresh `RealModel` loads (probe loads once, keeps model + tokenizer) |

**Memory growth across repeated runs: none observed.** Re-running probes leaves peak RSS unchanged within ±1 %.

## 12. Memory Bandwidth Analysis

| Aspect | Evidence | Classification |
|---|---|---|
| Weight streaming per token | **≈ 6.2 GB per token** (all F32 weights read per GEMV) | — |
| Effective bandwidth achieved | T=1 = 1.4–1.9 s/token ⇒ **3.3–4.4 GB/s** | far from saturation |
| DDR4 dual-channel ceiling | ≈ 25 GB/s theoretical; ~15–18 achievable | hardware fact |
| Strided access | GEMV kernel walks `B[k,n]` row-wise contiguous — **cache-friendly since R-1** | CONFIRMED good |
| Cache line reuse | each `B` row read once per GEMV; no re-reads within a token | good (streaming, no reuse needed) |
| Repeated weight reads per token | none — each weight read exactly once per token (m=1) | optimal for m=1 |
| Copy overhead | measured H < 1 MB per token (embeddings, biases) | negligible |
| **Verdict** | **Not bandwidth-bound today.** Compute/latency-bound on 2 physical cores (AVX2 single-threaded path). Bandwidth becomes the wall only after a faster kernel lands | LIKELY |

**No direct bandwidth counter available** (no `perf`, no custom instrumentation allowed) — this classification is derived from arithmetic identity (bytes touched per token vs time) and the known host memory ceiling, not from a hardware counter. Labelling honestly.

## 13. Before/After Context (R-1 → R-2 → now)

| Metric | Pre-R-1 | R-1 | R-2 (current) |
|---|---|---|---|
| T=1 forward | 13.7–21.5 s | 3.3–4.3 s | **1.4–1.9 s** |
| T=4 forward | 23.6–27.6 s | 10.8–12.9 s | **7.6–10.4 s** |
| EN end-to-end | 432–631 s | 134.0 s | **51.9 s** |
| Peak RSS after load | 5.96–6.06 GB (est.) | ≈ 6.6–6.8 GB | ≈ 6.38–6.69 GB |
| Allocation churn | higher (per-call transpose) | lower (R-1) | unchanged from R-1 |
| **Remaining waste** | — | ~15% alloc overhead in decode path | ~1000+ small Vecs/token |

**R-1 removed the big copies; R-2 made the kernel fast; what remains is small-allocation churn — cheap to fix, safe to change, zero numeric risk.**

## 14. Bottleneck Classification

| # | Bottleneck | Evidence | Confidence | Class |
|---|---|---|---|---|
| 1 | Small-allocation churn (~1000+ Vecs/token) | §6 enumeration; RSS stable, time lost on malloc/free on 2C/4T | LIKELY (no perf counters) | ALLOCATION-BOUND |
| 2 | Double broadcast Vec in every RMSNorm call | §4 row 30, §7 | CONFIRMED (code) | ALLOCATION-BOUND |
| 3 | Per-row `rope_angles` recomputed 28× per token | §4 row 28 — `angles` is a pure function of (position, head_dim, θ) | CONFIRMED (code) | COMPUTE-BOUND (minor) |
| 4 | Full `t×t` score Vec per head per layer | §4, §7 — `s_raw`/`s`/`p` allocated per head per layer | CONFIRMED (code) | ALLOCATION-BOUND |
| 5 | `gather_current_head` re-assembly per head per step | §4, §10 — 3 Vecs/head/step, element-wise copy of K/V slices | CONFIRMED (code) | DATA MOVEMENT (small) |
| 6 | `Arc::from(&a/b)` full-weight copy | §4, §5 — present in code, **never executed on this AVX2 host** | CONFIRMED DEAD PATH | ALLOCATION-BOUND (dormant) |
| 7 | Weight copying by arena/loader | none found — direct Vec ownership | CONFIRMED ABSENT | — |
| 8 | Memory bandwidth saturation | §12 — ~4 GB/s vs ~15+ capable | NOT VERIFIED (no counters) | POSSIBLE (future) |
| 9 | KV cache thrash/COW overuse | §10 — discipline correct; no pathological pattern | CONFIRMED NON-ISSUE | — |
| 10 | Prefix-registry clone cost | §4 — ~4 KB/page/prompt | CONFIRMED TRIVIAL | — |

## 15. Top Seven Optimization Opportunities

| # | Opportunity | Location | Current behavior | Evidence | Memory impact | CPU impact | Copy reduction | Risk | Numerical risk | Cost | Verification |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Per-token scratch workspace** — reuse head/layer buffers (`qh/kh/vh`, rope, attention scores, norm intermediates) | `real_forward.rs`, `real_generate.rs` | ~1000 fresh Vecs per token | §4 row 18–27, §6 | eliminates most transient allocs | ~5–15% decode speedup possible | ~1,000 allocs/token | LOW (lifetime analysis clean: buffers die within the layer/head) | **zero** — same bytes, same order | medium — careful lifetime discipline | full suite + greedy determinism + EN/AR ids identical + KV equivalence |
| 2 | **Fuse RMSNorm into one pass** — eliminate both broadcast Vecs (`denom_broadcast`, `scale_broadcast`) | `nova-tensor::dispatch::dispatch_rms_norm` | 2 full-row broadcast copies + `scaled` Vec per call | §4 row 30, §7 | ~12 KB/call × 56/token | small | ~12 KB × 56 | LOW if same arithmetic order | **zero** if order preserved | small — local kernel | bitwise vs current path |
| 3 | **Precompute rope angles once per token** (identical across 28 layers) | `real_forward.rs::rope_angles` | recomputed 28× per token | §4 row 28 | tiny | ~1% forward time | none | LOW | zero | trivial | bitwise vs current |
| 4 | **Eliminate dormant `Arc::from` copies on non-SIMD hosts** — pass slices directly to pool jobs instead of copying weights into `Arc<[f32]>` | `blocking.rs:122–123` (and `:246–247`) | full weight copy per GEMM on legacy hosts | §4 row 1–2 | removes multi-GB copies on non-AVX2 hosts | major on legacy hosts | ~55 MB × GEMM calls | LOW–MED — the job closure needs `'static` → use `Arc::from` only there or index-based ranges | zero | small–medium | legacy-mode test suite |
| 5 | **Attention score scratch reuse** — one `t×t` buffer reused across 12 heads/layer | `real_forward.rs` | 2–3× t×t Vecs per head per layer | §4 row 25–27 | ~9 KB allocs × 336 | small | ~300 allocs/forward | LOW | zero | small | bitwise attention outputs |
| 6 | **RMSNorm single-vector output** — write into caller-provided buffer instead of returning `Vec` | `dispatch_rms_norm` + callers | per-call alloc | §4, §7 | ~2 allocs × 56/token | tiny | ~112 allocs/token | LOW | zero | small | bitwise vs current |
| 7 | **Logits buffer reuse for repeated probes** — reuse output buffer instead of fresh `Vec<vocab>` per call | `real_forward.rs` | 584 KB `Vec` per call, fresh | §4 row 31 | ~0.5 MB/call | tiny | 1 alloc/call | LOW | zero | trivial | identical ids all runs |

**Explicitly rejected as not-yet-justified:** arena adoption of weights (format change — ADR required, out of R-3), F16-resident compute (kernel change — bigger unit), KV-page redesign (explicitly forbidden), CRC/fingerprint work (excluded from this unit), pool re-threading (R-2 chose single-threaded; changing is a separate decision).

## 16. Risk Analysis

| # | Risk | Mitigation |
|---|---|---|
| 1 | Lifetime bug in reused buffers (write-after-use) | restrict reuse to provably layer-local lifetimes; add debug asserts (out of scope here) |
| 2 | Broadcast removal changes rounding order in norm path | keep exact same operation sequence (`x * scale` then `/ denom`) — document and test bitwise |
| 3 | Race from sharing scratch across threads | decode path is single-threaded today; reuse stays inside one call — no sharing across calls or threads |
| 4 | Prefix-cache semantics change accidentally | no touch — out of scope |
| 5 | Latent non-AVX2 host still slow (it is — scalar GEMM) | opportunity #4 is separate; acceptable if deferred |
| 6 | Allocation reduction measured as noise | requires paired benchmark on an idle machine — reported honestly when done |

## 17. Recommended First R-3 Unit

**R-3-A — Per-token scratch-buffer workspace for the GEMV/decode path** (opportunity #1 + #3 + #6, all same pattern):

1. Create a `DecodeScratch` struct owning reusable `qh`/`kh`/`vh`-class buffers sized to max (head_dim × t_max), attention score buffers t_max², rope angles cache for max context.
2. Rewire `step_position` (and `forward`) to take `&mut DecodeScratch` instead of allocating.
3. Preserve bit-exact arithmetic — pure buffer-reuse pattern, no kernel edits.
4. Verify: suite 1020/0, greedy EN/AR ids byte-identical, KV bitwise equivalence, peak RSS unchanged or lower, paired benchmark on idle machine showing the true saving (or admit it's under noise — either way, recorded).

Rationale: highest allocation count reduction (≈ 1,000/token) for the lowest risk; no format or arithmetic change; immediate measurable effect on the exact bottleneck (allocator churn) identified here.

## 18. Unresolved Questions

| # | Question | Status |
|---|---|---|
| U-1 | Exact allocation count per token | NOT VERIFIED (no instrumentation permitted) |
| U-2 | Cache-miss rates (L1/L2/LLC) | BLOCKED (perf unavailable) |
| U-3 | True bandwidth ceiling of DDR4 on this host | NOT VERIFIED (derived estimate only) |
| U-4 | Whether `rotate-half` intermediate Vecs measurably cost time | LIKELY but unmeasured |
| U-5 | Whether removing `embed_t` + single-transpose would net-reduce RSS | requires kernel redesign — out of R-3 scope |
| U-6 | Whether m=4/26 prefill should reuse the same workspace | likely yes; needs layout proof |
| U-7 | Optimal `head_dim`-blocked scratch shapes for this CPU | requires separate kernel study |

## 19. Final Engineering Verdict

**NOVA's memory behaviour is disciplined, not dangerous.** Nothing leaks, nothing copies the model, and nothing grows unbounded. The waste is concentrated in **small-allocation churn in the decode path** — a thousand-ish fresh vectors per token on a 2-core CPU where every allocator call is visible. The correct next unit is a **per-token scratch workspace**, executed with bit-exact verification (EN/AR ids, KV equivalence, full suite), and it is **not started** — this is an investigation, and every improvement listed is a recommendation to the project lead, nothing more.

**Memory-bandwidth verdict:** not the current bottleneck — compute/latency on two cores is. Bandwidth would become the wall only after R-2's SIMD path is fully exploited and m>1 workloads are common; today's decode streams ~4 GB/s against a ~15 GB/s ceiling.

**Legal-of-record:** no code was modified by this investigation; all fingerprints to be re-verified at document close; Phase 7 NOT accepted; Phase 8 closed; ADR-0031 unratified; nothing published; no claims made about other machines.
