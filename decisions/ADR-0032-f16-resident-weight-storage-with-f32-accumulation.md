# ADR-0032 — F16-Resident Weight Storage with F32 Accumulation

| Field | Value |
|---|---|
| **ID** | ADR-0032 |
| **Status** | **Approved** (2026-11-19) — *the architectural decision* is approved by the project lead's ordering on 2026-11-19 (G-1 of `NOVA_F16_IMPLEMENTATION_CONTRACT_2026-11-19.md`). This ADR records the decision, not the start of implementation: no F-task has begun, and this is not a runtime acceptance. |
| **Date** | 2026-11-19 |
| **Deciders** | Project lead (ordering of this ADR, 2026-11-19) · Architecture agent (draft) |
| **Approval evidence** | Project lead's explicit ordering (2026-11-19): approved Mixed-Resident-Storage design; approved targets — RSS ≤ 4.5 GiB during standardized post-load inference (memory acceptance, §Memory Consequences); approved unsafe boundaries in `avx2_f16.rs`/`sse2_f16.rs` (G-3); approved retention of id-2 F32 fixtures behaviour (G-4); approved ADR-0032 as a new record (G-5). |
| **Scope** | How the F16 payloads stored in `NOVA-1/model.nvm` are kept resident in `nova-engine`, and how GEMV/GEMM execute them. No capability claim, no performance claim, no implementation-completion claim (see Acceptance Criteria). |
| **Related** | ADR-0031 (Qwen2.5 id-3 — ratified for NOVA-1 by REV1, 2026-12-06; ADR-0032 scope unchanged) · ADR-0027 (execution tiers) · ADR-0028 (engine/kernel language policy) · ADR-0029 (spec conventions) · `MODEL_FORMAT_SPEC.md` §3 · `INFERENCE_ENGINE_SPEC.md` §4 · `MEMORY_ENGINE_SPEC.md` §6 · R-1 (pre-transpose) · `NOVA_MODEL_SCALING_STRATEGY.md` · `NOVA_F16_RESIDENT_ARCHITECTURE_STUDY_2026-11-19.md` (NOVA-F16-001) · `NOVA_F16_IMPLEMENTATION_CONTRACT_2026-11-19.md` (NOVA-F16-CONTRACT-001) |

---

## 1. Context

- `NOVA-1/model.nvm` carries 338 tensors, **1,543,714,304 elements, all F16** (architecture id 3, `quant_scheme_id 0`). The `id 2` §4-small fixture stores F32 payloads and keeps behaving F32.
- The engine today decodes F16→F32 at load (`extract_tensor` → `F16::to_f32()`), keeping **every** weight resident in F32: resident weights = **7,108,352,000 B**; measured local envelope (HP-SKY, idle): RSS ≈ 6.5–6.97 GB; peak during load ≈ 6.6–6.8 GB; load ≈ 28–31 s. Fingerprint `0xa1cac064b557c604`, WEIGHTS CRC32C `0x67b7c215`.
- F16→F32 decode is exact for every 16-bit pattern; F16 residency of this payload is therefore a lossless half of the current footprint. Measured scan (2026-11-19, read-only): global absmax **316.0** (vs F16 max 65504 — ×207 headroom), 0 Inf, 0 NaN.

## 2. Problem

Current F32 residency makes the weights' footprint the **double** of what is already stored on disk in F16. The project goal is a lower-footprint resident state *without* losing any bit of the arithmetic contract: the F16 payloads are already exact F16; converting them to F32 is lossless. The only thing required is to (a) keep the weights F16 in memory and (b) compute with F32, preserving today's arithmetic exactly (accumulation order, scalar-reference behaviour, SIMD behaviour, and the contracts of R-1, R-2, R-3, R-4).

## 3. Decision

### 3.1 Weight storage (approved)

| Component | Storage | Layout |
|---|---|---|
| `q`, `k`, `v`, `o` (all layers) | **F16** | pre-transposed `[hidden, in]` row-major at load (R-1 successor); transpose executed on 2-byte elements with the same 32×32 blocking |
| `gate`, `up`, `down` (all layers) | **F16** | pre-transposed `[hidden, ffn]`/`[ffn, hidden]` row-major |
| `embed.weight` | **F16** | row-major `[vocab, hidden]` — the token lookup uses one row per token (3 KiB per token; F16 decode) |
| `embed_t` | **F16** | transposed `[hidden, vocab]` — the tied LM-head GEMM operand |
| Biases `q/k/v` ×84 | **F32** (no F16 gain; keeps GEMV bias-add paths unchanged) | — |
| Norm weights `norm.attn/norm.ffn` ×56 + `final_norm` | **F32** (unchanged) | — |
| F32-payload tensors (`id 2` fixture) | **F32** (dtype-driven: F32 stays F32 — current behaviour) | — |
| Activations, KV cache, logits | **F32** (unchanged) | — |

### 3.2 Numerical execution (approved)

1. **F32 accumulation everywhere**: GEMV/GEMM of F16 weight operands accumulate in F32, per-lane scalar chains, k-ascending — identical ordering semantics to today (`avx2_gemv_f32`'s lane chain: `acc = acc + x·b` per k step; no FMA).
2. **F16→F32 conversion inside the kernel, at operand-load** (e.g. 8 halves → `cvtph` → 8 F32 registers; scalar decode on non-F16C hosts — exact by the same bit layout as `F16::to_f32`).
3. **No resident F32 copy of F16 weights** — and never an F32 full-copy of the model during decode. The only F32 copies of weights are smalls (§3.1).
4. **Per-use decode**, not decode-per-token-in-global — the operand tile is decoded right where it is consumed.
5. **No change to RoPE, SwiGLU, RMSNorm, attention, residual, softmax, KV-cache, greedy sampling, and all EOS behaviour**.
6. A `weight_storage_f32` rollback path remains available (§11).

### 3.3 CPU dispatch (mandatory runtime feature detection)

1. **AVX2 + F16C** (requires both; detection via `std::arch::is_x86_feature_detected!("f16c")` — registered in `nova-capabilities` and to be *reused* by the new kernels, after verifying the detection is present there),
2. **AVX2** (F16C absent: scalar decode inside the AVX2 kernels),
3. **SSE2** (scalar decode + SSE2 lanes),
4. **Scalar** (portable reference — the gold for lane-for-lane parity).

Forcing an unavailable tier remains refused (`NOVA6004`), as today.

### 3.4 Unsafe boundaries (approved)

- New `unsafe` code authorized **only** inside `avx2_f16.rs` and `sse2_f16.rs` — same pattern as the existing `avx2.rs`/`sse2.rs` (`#[target_feature]` + availability-gated public wrappers).
- No `unsafe` expansion into `dispatch.rs`, `blocking.rs`, `real_forward.rs`, `real_generate.rs`, `scratch.rs`, `simd.rs`.

### 3.5 Architecture ID 2 (approved)

F32 fixtures retain their current behaviour. The implementation is dtype-driven: a F32 payload stores F32; a F16 payload stores F16.

### 3.6 Memory targets (approved)

| Target | Value | Status of the statement |
|---|---|---|
| Resident weight bytes | **3,554,465,792 B** | **Accounting target** — computed as Σ elements of the resident weights; not yet measured |
| Peak sampled RSS, post-load, standardized inference | **≤ 4.5 GiB** (4,831,838,208 B) | Acceptance target — to be measured per §Memory Consequences and recorded with the measurement method; current baseline ≈ 6.5–6.97 GB |
| Model-loading peak RSS | to be recorded separately | Separate figure; target ≤ 4.2 GB |

### 3.7 Compatibility (approved)

- `.nvm` format, `ARCH_DESC`, architecture id 3 semantics, `ADR-0031` — unchanged.
- Model files (`NOVA-1/model.nvm`) — byte-preserved; sha256 `5ec226f0…dae` as is.

---

## 4. Technical Design (consistency with NOVA-F16-CONTRACT-001)

- **Load flow**: Pass A (CRC+FNV verification) unchanged; Pass B streams tensors; the F16 weights enter `RealModel` as F16; `extract_keep_f16` validates the same shape/layout/dtype gate; the `weight_storage_f32` toggle restores `extract_tensor` for rollback.
- **Resident structure**: `q/k/v/o/gate/up/down` as F16 transposed `[k,n]`; `embed` + `embed_t` F16 (transpose executed at load, two F16 copies of the single big row-major tensor — the deliberate R-1 pattern, halved); smalls F32.
- **Compute flow per GEMV**: operand `b: &[u16]`; per k step per 8 lanes: load 16 B → decode (F16C or scalar-exact) → broadcast activation → `mul_ps` → `add_ps`; accumulator = output lane; tail lanes scalar per lane; `ReduceOrder::Deterministic` unchanged.
- **No temporaries of consequence**: decode is in-registers (T-Register design); per-GEMM buffers: caller-provided or reused (`DecodeScratch` pattern); only per-tensor `read_payload` buffer in Pass B (≤ 467 MB for `embed`, freed at tensor end).
- **Dtypes of activations, norms, RoPE, etc.**: F32 (unchanged).

## 5. Alternatives Considered

- **A — F16 resident + decode-to-F32 of the whole weight before each use, then F32 GEMM**: numerically fine but creates a transient F32 copy of the model at every operation (≈ +6.17 GB each call in decode) — **rejected** as it defeats the memory goal and changes buffer behaviour vs. today.
- **B — F16 Tile-Based, T-Register**: decode per 8 lanes in registers; **chosen**; k-ascending; bitwise-identical by construction.
- **C — Mixed resident storage (big-7 + embed/embed_t F16, smalls F32)**: **the boundary of this ADR** — reduces surface (smalls keep F32 GEMV paths) at the cost of no F16-arithmetic anyway.
- **D — Native F16 arithmetic**: on Kaby Lake there is no F16 arithmetic hardware (F16C converts only; no AVX512-FP16), so this changes rounding and would flip argmax/EN/AR ids; **rejected** — it is not implementable on the target class of hardware within this project's constraints, and it cannot be shown benign without cross-engine evidence that the project does not want and cannot publish.
- **T-Panel (decode-whole-weight-to-F32 per GEMM call)**: rejected for hot path (memory + bandwidth per token).
- **T-KBlock (F16 weights + K-blocked accumulation tiles)**: rejected — it changes today's accumulation grouping on the AVX2 host path (today's AVX2 path accumulates k-ascending in one chain).

## 6. Numerical Consequences (NOVA-F16-CONTRACT-001 §6)

- **Expectation: bitwise-identical logits** (SHA-256) and **byte-identical EN/AR ids** vs the current build on the same host — because decode is exact, accumulation order is unchanged, and no FMA is introduced.
- Where bit-exact cannot be claimed: any *future* change that alters accumulation order (e.g., adding FMA or K-blocking to the AVX2 host path) is forbidden by this ADR's scope; scalar-tail parity to today's scalar reference is an acceptance criterion; the pre-existing K-block caveat (>256 positions, scalar-blocked path) is unchanged.

## 7. Memory Consequences (NOVA-F16-CONTRACT-001 §7)

| Item | Accounting | Measurement-style |
|---|---|---|
| Resident weight bytes | **3,554,465,792 B** | computed from the directory (primary, deterministic) |
| Steady-state RSS (post-load) | ≤ 4.5 GiB target | sampled (secondary, noisy) |
| Loading peak RSS | ≤ 4.2 GB target | recorded separately |
| Pre-transpose cost of `embed_t` | −933,494,784 B (F32) → −466,747,392 B (F16) | accounting |
| Temporary buffers | none of consequence (per-tensor payload ≤ 467 MB, freed at tensor end; in-kernel decode in registers) | — |

Measurement protocol (per contract §10): HP-SKY host, idle machine, ≥3 runs, median, post-load `VmRSS`/`VmHWM` sampling — documented; not published; loading peak recorded separately. These are targets; the actual measurement verifies at F-10.

## 8. CPU Compatibility (NOVA-F16-CONTRACT-001 §4.4)

- Tier priority: AVX2+F16C → AVX2 → SSE2 → Scalar; runtime detection mandatory; AVX2 ≠ F16C is assumed and explicit F16C use is gated by a real `f16c` detection.
- Detection reuse: `nova-capabilities` `CpuFeatures::f16c` / `HardwareProfile` are the registry of F16C capability; the new `nova-tensor` kernels consume the same detection (verified present there).
- Legacy-mode / modern-mode behaviour: unchanged (legacy = no F16C kernel; modern = AVX2 tier).

## 9. Unsafe Boundaries

- Authorized: `avx2_f16.rs`, `sse2_f16.rs` — same pattern as `avx2.rs`/`sse2.rs` (gated public wrappers + unsafe internals; `#[target_feature(enable = "avx2", "f16c")]` where applicable).
- Not authorized anywhere else; no expansion into `dispatch.rs`/`blocking.rs`/`simd.rs` (nova-tensor) or the engine modules.

## 10. Compatibility Constraints (NOVA-F16-CONTRACT-001 §1.3)

- `.nvm`, `ARCH_DESC`, id 3, `ADR-0031`, model files — unchanged.
- `weight_storage_f32` rollback path — available during implementation (F-11; toggle restores today's `extract_tensor`; no data touched).
- Fingerprint `0xa1cac064b557c604`, WEIGHTS CRC `0x67b7c215`, model sha256 — stable by construction.

## 11. Rollback Strategy (NOVA-F16-CONTRACT-001 §9)

- Code: unit-level `git revert` of F-2..F-11 plus toggle activation; the old path is never deleted by this ADR.
- Data: `.nvm` untouched — rollback changes no byte; fingerprints/CRCs valid on both paths.
- Git: history preserved (`7a9363e` reachable); no history rewrite.
- If the project later wants to delete the F32 path: separate ADR, not this record.

## 12. Acceptance Criteria (for this ADR — decision, not implementation)

- EN/AR greedy ids: byte-identical to today's build on this host.
- Whole-vector logits SHA-256: identical pre/post.
- `F16::to_f32` decode: exhaustive (65,536 patterns).
- Resident weight bytes accounting: 3,554,465,792 B.
- RSS measurement: ≤ 4.5 GiB steady post-load on HP-SKY (verification result recorded — target is from the lead's ordering).
- KV-cache equivalence (id 2 suite) green; determinism green; EOS honoured.
- `.nvm` byte-preserved; fingerprints unchanged.
- **F16 execution acceptance (F-2..F-12) is not part of this ADR** — implementation, TID 2 behaviour, EN/AR evidence on id 3, and RSS measurement are gate-run later (contract F-10); nothing in this ADR asserts their completion.

## 13. Implementation Roadmap (condensed — full unit detail in `NOVA_F16_IMPLEMENTATION_CONTRACT_2026-11-19.md` §8)

- **F-1** — ratify this ADR-0032; **F-2** — F16 storage in `nova-tensor` + exhaustive decode tests; **F-3** — scalar F16 GEMV/GEMM reference kernels + bitwise tests; **F-4+F-5** — engine storage switch + F16 pre-transpose; **F-6** — AVX2+F16C kernels + dispatch; **F-7** — SSE2 parity; **F-8** — end-to-end re-verify (EN/AR, logits SHA); **F-9** — accounting assertion; **F-10** — local measurement + RSS gate; **F-11** — rollback toggle; **F-12** — implementation report (no acceptance claim); **F-13** — documentation updates by the project lead.

## 14. Risks and Limitations

- Numerical risk: kernel lane/k-order divergence — mitigated by exhaustive decode tests + bitwise golden comparisons (acceptance gate).
- Engineering risk: F4/F5 couple tightly (call-site updates) — mitigated by single buildable unit and review gates.
- Performance expectations: bandwidth savings, not speed, at this scale; no perf claim made.
- KV cache stays F32 by decision; RSS tolerance ±15% (sampling) vs. accounting bytes (deterministic) — the two figures are documented separately.
- No FMA anywhere in the new paths; any FMA use would require the project-lead's independent approval.
- Acceptance of this ADR is the *decision* — F16 implementation and its evidence gates are pending by design; nothing here claims they exist.
