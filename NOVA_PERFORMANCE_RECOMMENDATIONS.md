# NOVA AI — PERFORMANCE RECOMMENDATIONS (NOT EXECUTED)
**Document ID:** NOVA-PERFRECS-001 · **Date:** 2026-11-17 · **Status:** recommendations only — nothing here has been executed, no code has been changed, no phase has been opened or advanced. All execution is subject to the project lead's order.

Every recommendation below derives from `NOVA_PERFORMANCE_INVESTIGATION.md` (same date). Each lists the measured evidence that justifies it, the exact preconditions, and the verification it must pass before acceptance.

---

## R-1. Pre-transpose weights at load (**first unit to execute**)

*Evidence:* measured **3.7–4.0 s per forward pass** spent inside `transpose_f32` — eight transposes per layer ×28 layers (≈ 224 copies of up to 55 MB each), all of which are **identical bytes, every time**. Powered by: `crates/nova-engine/src/real_forward.rs` (per-call `transpose_f32(&self.q[layer], …)` for q, k, v, o, gate, up, down + `self.embed` for the output projection) — confirmed in both the one-shot forward and the scalar reference.
*Change:* at load, after F16→F32 conversion, transposed copies are stored in the model struct (store the transposed `Vec<f32>` instead of, or beside, the row-major original); per-call `transpose_f32` disappears entirely. Row-major original layout is kept only if something else needs it (nothing does for the matmul chain).
*Risk:* zero numeric risk (pure data movement; every output bit unchanged). Transpose at load adds one pass over ~6.2 GB — absorbed by the existing load budget (which is already dominated by CRC/fingerprint work).
*Preconditions:* none technical. Project-gate: the lead's explicit unit order.
*Verification:* all 1015 tests; pinned probe (identical ids/logits); KV-cache bitwise proof; EN/AR chat probes byte-identical; benchmark before/after (mandatory: record both on this host, same probe).
*Expected effect:* −3.7 to −4.0 s per forward pass; ≈ 15–25 % of T=1 time; 0 numeric change.

## R-2. Blocked AVX2 GEMV/GEMM kernel with K-ascending accumulation (**the big one — execute after R-1**)

*Evidence:* matmul is the only arithmetic that dominates; measured ≈ 0.5–0.7 GFLOP/s; no SIMD kernel exists anywhere in the path (`avx2.rs`/`sse2.rs` contain zero matmul/gemv code; `dispatch_rms_norm` runs on tiered elementwise ops only).
*Change:* (1) blocked kernel, AVX2 FMA, row-major dot products on the pre-transposed weights (R-1 makes operand access unit-stride); (2) K ascending inside each GEMM_K_BLOCK=256 to preserve accumulation order exactly — **bitwise-identical outputs by construction**; (3) the existing `gemv_blocked` (unused in the engine) either replaced or used as the m=1 fast path with the same numerics; (4) scalar reference stays for verification (never in production).
*Preconditions:* R-1 done and merged; equivalence plan written and lead-approved; a golden probe (the pinned forward T=1 + T=4 logits + both language chats) recorded.
*Verification:* bitwise-identical logits for T=1/T=4 (or explicit §7 tolerance acceptance **with the lead's written ruling** — preferred is bitwise by construction); all 1015 tests; KV-cache bitwise equivalence re-proven; EN/AR outputs byte-identical.
*Expected effect:* GEMM 5–10×; forward T=1 potentially 3–8 s; token decode ≈ 0.05–0.15 tok/s end-to-end; DRAM ceiling becomes the new wall (~0.5 s/token floor).
*Risks:* development time; subtle accumulation-order bugs hidden by tolerance-based checks (bitwise proof is mandatory, not optional); engineering capacity — this is a kernel project, not a patch.

## R-3. Trust-on-second-load for the WEIGHTS CRC (lead policy call)

*Evidence:* ~**17 s of the ~31 s load** is double verification (per-section + per-tensor CRC of the same 3.09 GB).
*Change:* lead chooses: (a) keep paranoid double-checking; (b) verify per-tensor CRCs only (section CRC skipped for WEIGHTS); (c) verify once per file identity per process (memoize on file path+size+mtime for the process; still byte-exact on first load).
*Preconditions:* lead ruling on security/trust level. Recommended: (b) — every byte still verified exactly once; zero integrity loss vs (a).
*Expected effect:* −8 to −9 s of load (~30 %).
*Risks:* none technical; purely a policy trade.

## R-4. Defer or eliminate the FNV-1a-64 weights fingerprint

*Evidence:* measured **4.3–4.6 s per load** for a byte-at-a-time hash whose only consumer is the KV prefix key's identity component.
*Change:* compute lazily on first `prefix_key()` need (same bytes, same result, later) — zero behaviour change; or negotiable flag `NOVA_SKIP_FINGERPRINT` (default off) with a lead decision.
*Preconditions:* lead decision. Lazy evaluation requires no new information and no format change.
*Expected effect:* −4 to −5 s per load; load ≈ 15–20 s total.
*Risks:* none; if lazily computed the result is byte-identical to today's.

## R-5. Single-thread-over-1-worker default for tiny m GEMV (micro)

*Evidence:* measured at m=1: 2 threads give **no** speedup over 1 (HT contention on 2 physical cores); 4 threads give ≈ 20 % (gate/up-shape) to ≈ 43 % (embed-tile).
*Change:* for `m == 1` and small n, bypass the thread pool entirely (call the kernel directly); keep the pool for larger tiles — gate on tile count and m. Requires only a design note + the lead's OK; no numeric change (same kernel, same tile sizes).
*Preconditions:* R-1 or R-2 merged (the exact win changes after R-2 lands — this recommendation must be re-measured then).
*Expected effect:* removes mpsc dispatch overhead (boxed `dyn FnOnce` + channel round trips) at the smallest shapes; few % at best. **Not a driver; do only after R-1/R-2.**
*Risks:* none numeric; overhead to measure, not assume.

## R-6. Instrument the load path **without** changing formats (load-side visibility)

*Evidence:* this investigation needed a scratch external harness to decompose the 31 s load; the in-tree loader has no stage timing, and this task could not add it.
*Change:* (lead's call) a `#[cfg(feature = "load-stats")]` or an unconditionally compiled `load_report()` struct on `RealModel` that records wall-clock per stage (read / inventory / fingerprint / F16→F32) — exposed only via a getter used by the probe; zero cost in production builds.
*Preconditions:* lead's approval to touch the loader; better done **with** R-1's rewrite.
*Expected effect:* future investigations stop re-measuring from scratch; a permanent, cheap answer to "why is load slow?"
*Risks:* touching the loader for observability only — must remain additive.

## R-7. Record every optimization against `NOVA_PERFORMANCE_BASELINE.md`

*Evidence:* this investigation and every prior one had to re-establish the machine state (CPU, freq, temp, background load) before comparing anything.
*Change:* a single documented measurement protocol in `NOVA_PERFORMANCE_BASELINE.md` (idle machine; fixed probe; three repetitions; report median; machine state header) — then every future unit records before/after against it.
*Preconditions:* none; document-only change.
*Expected effect:* comparable numbers across sessions; otherwise the next optimization will be unfalsifiable.

## R-8. Explicitly rejected ideas (so they are not re-litigated)

| Rejected | Why |
|---|---|
| "Reduce AVX-512 pressure" / "use AVX-512" | AVX-512 does not exist on the die; ADR-0027 forbids it; no change possible |
| "Raise CPU governor to performance" | **Forbidden by this investigation's charter** (no system changes); also pointless — boost is already pinned at 3.1 GHz |
| "Skip CRC verification entirely at load" | acceptable only with the lead's written ADR-level ruling; default is keep-verify-once |
| "Quantise weights now (Q8/INT8)" | blocked by R2 and by the format ADR; not this task; do not start |
| "Rewrite the KV-cache layout" | proven bitwise-equivalent already; changing it risks correctness without measurable win here |
| "Switch the engine to Python/torch as a reference" | forbidden by the project identity; no external engines anywhere in NOVA |
| "Benchmark against Ollama/llama.cpp" | forbidden by this investigation's scope (and by the project's rules for this phase) |
| "Ship a `nova run` to demo progress" | out of scope; the CLI runner is R1-excellent-but-not-`run`; wait for ordered units |
