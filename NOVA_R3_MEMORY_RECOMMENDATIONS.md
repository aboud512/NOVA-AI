# NOVA AI — R-3 MEMORY RECOMMENDATIONS
**Document ID:** NOVA-R3-REC · **Date:** 2026-11-17 · **Mode:** recommendations only — nothing executed; every item requires the project lead's order

Priority order puts evidence first, risk second, benefit third. Numbers in "Impact" are estimates from static analysis unless marked MEASURED; none is a published benchmark; verification is mandatory before any unit is accepted.

| # | Recommendation | Evidence | Why now | Risk | Numerical risk | Verification |
|---|---|---|---|---|---|---|
| 1 | **Per-token scratch workspace for the decode path** (`DecodeScratch`): reuse `qh`/`kh`/`vh`, rope intermediates, score matrices across layer/head/token calls | ~1000+ Vecs/token; all lifetimes layer-local (§6–8 of the investigation) | Highest count of recoverable allocations; pure buffer-reuse; engine already restructured by R-2 for in-place GEMMs | LOW — ownership contained in one struct; no cross-token aliasing | **Zero** — same bytes, same order, same kernels | Suite 1020/0; EN+AR ids identical; KV bitwise; paired idle-machine benchmark (report raw, no cherry-picking) |
| 2 | **RMSNorm single-pass** — remove `denom_broadcast` + `scale_broadcast`; fuse into one kernel or reuse one buffer | 2 full-row broadcast Copies per call × 56 calls/token (~12 KB each) — pure redundancy | Direct win, tiny code, provably same arithmetic | LOW — kernel change, must keep `x * scale` then `/ denom` order | Zero if order kept — bitwise-checkable vs current path | Bitwise vs dispatched path on pinned probe; norm suite green; EN/AR ids identical |
| 3 | **RoPE angle cache** — compute angles once per token, reuse across 28 layers | `rope_angles` is a pure function of (position, head_dim, θ); recomputed 28× identically per token | Free ~1% forward; trivially safe | LOW | Zero — identical values, same uses | Bitwise logits vs current on the pinned probe |
| 4 | **Attention score scratch** — reuse one `t×t` buffer across 12 heads per layer | `s_raw`/`s`/`p` allocated per head per layer (12 allocs/layer) | Reduces forward-pass allocations one third in attention | LOW | Zero — same math per head, independent buffers overwritten | Bitwise attention + full suite + probe ids |
| 5 | **Eliminate dormant `Arc::from(&a/b)` copies in scalar tile path** — pool jobs borrow by index instead of copying weights into `Arc<[f32]>` | `blocking.rs:122–123`, `:246–247` — copies full gate/embed weights per GEMM **on non-AVX2 hosts only** | Real bug for legacy hosts; zero effect on this host — do it only if a legacy-mode host is in scope | MEDIUM — closure lifetime forces `'static` jobs → either rely on `Arc::from` narrowly or restructure with scoped threads | Zero — same kernel, same order | `legacy-mode` test suite; `hp_tiny`; bitwise check on scalar path |
| 6 | **RMSNorm buffer reuse in decode** — pass scratch into `dispatch_rms_norm` instead of returning fresh Vec | 2 allocs per call × 56 | Part of #1; do together with the workspace | LOW | Zero (same arithmetic, same buffer order) | Bitwise vs current on pinned probe |
| 7 | **Logits buffer reuse for repeated probes/batches** — write into caller buffer | 584 KB `Vec` per call; used by sampler exactly once | Trivial, clean win | LOW | Zero — identical bytes to caller | Determinism probes; suite green |

**Explicitly NOT recommended now** (documented rejections):

- **Weight-arena migration / mmap-streaming weights** — format change, ADR required, engine refactor — not R-3.
- **F16-resident compute** — kernel rewrite, quantisation-class verification burden — not R-3; maybe R-4+ with new SIMD F16 paths.
- **KV-cache redesign** — explicitly forbidden by the unit brief and the numerical-equivalence contract.
- **CRC32C/FNV-1a load-path work** — explicitly excluded from R-3 scope.
- **Thread pool re-threading** — R-2 decision; re-opening it is a separate debate with data, not a sub-task.
- **Zero-copy as a slogan** — every recommendation above deletes measured copies; no claim beyond that.

**Acceptance conditions for any R-3 unit:** bitwise outputs on the pinned probe; suite green; EN/AR ids identical; KV equivalence intact; paired benchmark on an idle machine showing honest measured delta (or "effect below measurement noise — reported as such"); peak RSS reported before/after; `STATE.md` updated; no spec/ADR touched.
