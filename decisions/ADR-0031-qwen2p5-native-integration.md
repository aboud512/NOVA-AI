# ADR-0031 (Ratified REV1) — Qwen2.5-1.5B (NOVA-1) native integration — architecture id 3

**Status:** **Approved** (2026-12-06) — ratified by the project owner under decision D-06. Scope: NOVA-1 / Architecture ID 3.  
**Document type:** Official ratified revision REV1 of `decisions/ADR-0031-qwen2p5-native-integration.md`  
**Approval Decision:** D-06 · **Ratification Date:** 2026-12-06 · **Approved Revision:** REV1 · **Approval Scope:** NOVA-1 / Architecture ID 3 · **Limitations:** documented in this ADR  
**Prepared:** 2026-12-06 (D-06; Option C; owner positions 1-6; owner-confirmed Interpretation A)  
**Previous version:** the original ADR-0031 (`PROPOSED`, SHA-256 `c877bc2e0b57da4e704fc914d2af76141273dfabac80c32eb666f023d2d9fe6f`) is preserved in the S010 ratification evidence (`S010/owner-approvals/D-06/ratification/originals/ADR-0031_PRE_RATIFICATION.md`); this REV1 text is now the official ADR-0031.

> **Publication note:** the S010/D-06 external evidence directory and the `S010_D06_*.md` records are **not present in this repository**. They are owner-approval records held outside the publication repository; this ADR records their outcome and does not reproduce or verify them here. No new approval evidence is claimed.
**Related:** ADR-0032 (`APPROVED` 2026-11-19) · `MODEL_FORMAT_SPEC.md` §3-4 · `INFERENCE_ENGINE_SPEC.md` §4 · `MEMORY_ENGINE_SPEC.md` §6

> This is the ratified ADR-0031. It records documented limitations and open questions, which remain open. It changes no runtime behavior and makes no production-readiness claim.

---

## 1. ADR Title

Qwen2.5-1.5B (NOVA-1) native integration — architecture id 3 (ratified identity for NOVA-1, model format contract, and engine semantics; broader compatibility unverified)

## 2. Status

**Approved** (2026-12-06) — ratified by the project owner under decision D-06. Architecture ID 3 is ratified for NOVA-1 only; broader model compatibility remains unverified unless separately established. Documented limitations and open questions remain (see §23).

## 3. Date and Revision Metadata

| Field | Value |
|---|---|
| Original ADR | 2026-11-16, Proposed |
| Revision authorized | 2026-12-06, D-06 Option C (`OWNER APPROVED` for the revision path only) |
| Owner positions incorporated | Positions 1-6 (`S010_D06_OWNER_POSITIONS_APPROVED.md`) |
| Interpretation incorporated | `INTERPRETATION A — OWNER CONFIRMED` (2026-12-06, `S010_D06_INTERPRETATION_A_OWNER_CONFIRMATION.md`) |
| Revision status | `APPROVED REV1` (2026-12-06) |
| Ratification | 2026-12-06, D-06 final owner approval (`APPROVE ADR-0031 REV1 WITH DOCUMENTED LIMITATIONS`) |
| Changes vs the prior candidate | §22 governance clarification for Interpretation A; no technical change |

### Revision History

| Date | Change |
|---|---|
| 2026-11-16 | Original ADR-0031 issued as `PROPOSED` (Qwen2.5-1.5B integration, provisional architecture id 3). |
| 2026-12-06 | Revised under D-06 Option C (owner-approved revision path); Interpretation A of ADR-0032's `ADR-0031 unchanged` clause confirmed by the owner in a separate decision. |
| 2026-12-06 | ADR-0032 compatibility review completed: `COMPATIBLE WITH OPEN ITEMS` (no change to ADR-0032). |
| 2026-12-06 | Owner ratified REV1 with documented limitations (D-06 final ratification); Architecture ID 3 ratified for NOVA-1. |

## 4. Context

The project runs a real language model on its own Rust-only stack. `NOVA-1/` holds a fine-tune of Qwen2.5-1.5B: 1,543,714,304 parameters, 28 layers, hidden 1536, 12 attention heads, 2 KV heads (GQA), head_dim 128, intermediate 8960, vocabulary 151,936 (tied embeddings), RMSNorm ε = 1e-6, RoPE θ = 1e6, SwiGLU, all weights F16. These values are verified from `NOVA-1/config.json` and the `.nvm` directory (338 tensors, all F16, payload 3,087,428,608 B).

The `.nvm` container and `RealModel` already served a §4-shaped architecture (id 2, synthetic fixture path). This ADR defines how the fine-tune is represented and executed as architecture id 3, without changing the ratified format.

## 5. Problem Statement

- Which architecture identity binds NOVA-1, where it is defined, and how it is validated.
- How the model is represented in `.nvm` without changing the format.
- Which engine semantics differ from §4 for id 3.
- Which parts are **format contract** (stable) and which are **loader implementation** (may differ between Standard and DART).
- How on-disk representation, resident storage, and numerical accumulation relate, without duplicating or contradicting ADR-0032.

## 6. Scope

In scope: NOVA-1 representation in `.nvm`, architecture identity id 3 (ratified for NOVA-1; broader compatibility unverified), engine semantics for id 3, tensor mapping, KV geometry statement, format/loader boundary, tokenizer contract statement, compatibility with ADR-0032.

Out of scope: resident storage and numerical rules (ADR-0032), DART qualification (C21-C25), DART component promotion, performance claims, NOVA-1 quality/capability, context-window policy changes (S006-S008 runtime safety), any runtime code change.

## 7. Architecture Identity

1. Architecture id `3` identifies Qwen2/Qwen2.5 decoder-only fine-tunes with this exact geometry envelope. It is **RATIFIED for NOVA-1** by ADR-0031 REV1 (owner decision D-06, 2026-12-06). The original PROPOSED revision used the word `PROVISIONAL`; that wording is superseded by REV1. Broader model compatibility remains unverified.
   - id `1` — synthetic tiny (unchanged);
   - id `2` — §4-shaped small fixture (unchanged);
   - id `3` — Qwen2.5 fine-tunes (ratified for NOVA-1 only).
2. Source of record: `ARCHITECTURE_QWEN2P5_DECODER_ONLY: u32 = 3` in `crates/nova-models/src/nvm.rs` L89-92, documented as ratified for NOVA-1.
3. The `.nvm` reader accepts ids 1, 2, 3 (`nvm.rs` L453-460). The real loader accepts only 2 and 3 (`crates/nova-engine/src/real_forward.rs` L1010-1017).
4. Identity lives in ARCH_DESC and is re-read at load; it is not inferred from file size or tensor names alone.
5. Architecture ID 2 keeps its fixture path and policies, including its 64-token context limit (`crates/nova-engine/src/context.rs` L16-22).

## 8. Supported Model Scope

- **Supported by this ADR:** the NOVA-1 fine-tune of Qwen2.5-1.5B with the geometry in §4.
- **Not claimed:** all Qwen models, other Qwen versions, or other fine-tunes. The converter validates the exact template (`crates/nova-models/src/bin/nova_convert.rs` L110-119); other geometries would need their own decision.

## 9. Serialized Model Representation

Only what is stored inside the `.nvm` file:

- Format major 1: magic `NVM\x01`, version, flags (`EMBEDDED_WEIGHTS` set), endianness marker, producer toolchain, header, 40-byte section-table entries, tensor directory, ARCH_DESC, META, WEIGHTS.
- Payloads F16 exactly as shipped: never quantised, re-packed, or re-ordered; `quant_scheme_id = 0`.
- WEIGHTS: 3,087,428,608 B; 338 tensors; total elements 1,543,714,304 = declared parameter count.
- Tensor directory entries: name, dtype, shape, layout, strides, scale/zero-point, group, flags, offset, size, CRC32C.

**On-disk dtype is not resident dtype and not accumulation dtype.**

## 10. Model Metadata and ARCH_DESC

The 40-byte layout is unchanged. For NOVA-1:

| Field | Value |
|---|---|
| block_count | 28 |
| head_count | 12 |
| head_dim | 128 |
| kv_head_count | 2 |
| ffn_width | 8960 |
| norm_type | 1 (RMSNorm) |
| position_type | 1 (RoPE) |
| vocab_size | 151936 |
| tying_flags | bit 0 set |
| quant_scheme_id | 0 |

`hidden = head_count × head_dim = 1536` is derived, never stored. `rope_theta` (1e6) and RMSNorm ε (1e-6) are code constants, not descriptor fields. The tensor directory is cross-checked against the descriptor; a mismatch is refused (`NOVA8007`).

## 11. Architecture Semantics

For id 3 the engine differs from §4 in exactly these ways, each architecture-conditional:

| Aspect | §4 / id 2 | Qwen2.5 / id 3 | Source |
|---|---|---|---|
| RoPE pairing | interleaved `(2i, 2i+1)` | rotate-half | `real_forward.rs` L1520/L1641; `real_generate.rs` L720 |
| SwiGLU | `z = gate · silu(up)` | `z = silu(gate) · up` | `real_forward.rs` L1573-1585/L1691-1695; `real_generate.rs` L836 |
| Q/K/V biases | none | required | `real_forward.rs` L1158-1175; `real_generate.rs` L755 |
| Attention scale | `1/√16` (head_dim-derived) | `1/√head_dim` | `real_forward.rs` |
| RoPE θ | 10000.0 (provisional) | 1e6 (provisional) | `real_forward.rs` L1345-1355 |

Evidence: `VERIFIED FROM SOURCE`; historically exercised by S008 actual-model runs. Limitation: no external numerical reference in-tree.

## 12. RoPE Contract

- Id 3: `out = x·cos ⊕ rotate_half(x)·sin` (LLaMA/Qwen2 convention), per head, per dimension pair.
- θ = 1e6 for id 3 (`QWEN_ROPE_THETA`), 1e4 elsewhere.
- `v` is never rotated.
- Positions are bounded by the runtime context policy: `prompt_ids.len() + requested_max_new_tokens <= limit`, limit 32768 for id 3 (`context.rs` L16-22; S006-S008 evidence).
- Prefill and decode use the same variant.

## 13. Attention Contract

- GQA: 12 query heads, 2 KV heads (group = 6); head_dim 128; causal masking.
- Scale `1/√head_dim`, computed from ARCH_DESC.
- q/k/v biases are part of the id-3 tensor contract; `o_proj` has none.
- Softmax F32; KV cache F32 elements per the unchanged KV geometry (§16).

## 14. FFN Contract

- `z = silu(gate) · up` for id 3 (HF Qwen2 MLP); bitwise-equal to `act.swiglu(up, gate)` by commutativity.
- RMSNorm pre-norm, ε = 1e-6, scale only.
- `down: [hidden, ffn]` with residual add.

## 15. Tensor Naming and Mapping

- Engine-contract names reused: `embed.weight`, `final_norm.weight`, `layers.N.{norm.attn,norm.ffn,attn.q,attn.k,attn.v,attn.o,ffn.gate,ffn.up,ffn.down}[.weight|.bias]`.
- The complete injective source→`.nvm` mapping is recorded in META (`tensor_name_map`) and enforced by `nova_models::qwen2p5` (`expected_inventory`, L25-76).
- The converter asserts architecture id 3 on write (`nova_convert.rs` L184, L239-240, L273).

## 16. KV Geometry

KV page geometry (4 tokens/page, FP32 elements) is unchanged and is **cache geometry**, not architecture. Id 3 does not change KV structure or the Memory Engine contract (`MEMORY_ENGINE_SPEC.md` §6). Any future change is a separate memory-engine decision.

## 17. Resident Weight Storage Reference

Decided by **ADR-0032** (`APPROVED`, 2026-11-19): large weights F16-resident, small tensors F32, storage plan selected by payload dtype (`crates/nova-tensor/src/resident.rs` L137-165), id-2 fixtures keep F32. Accounting target: 3,554,465,792 B. This ADR does not redefine it.

## 18. Numerical Accumulation Reference

F32 accumulation per ADR-0032 §3.2: GEMV/GEMM of F16 operands accumulate in F32, k-ascending, no FMA on the default path. This ADR adds no numerical rule.

## 19. Model Format Contract

A file is a valid id-3 model when: magic/version/endianness are valid; architecture_id = 3; ARCH_DESC matches the geometry; every mandatory tensor is present with the contract dtype/shape/layout/size; section and tensor CRC32C verify; parameter count matches; `EMBEDDED_WEIGHTS` is set. These are format requirements, independent of which loader reads the file.

## 20. Loader Implementation Boundaries

- **Format contract:** §19, stable across loaders.
- **Loader implementation (not architecture):** how bytes become resident tensors. The Standard Loader reads the image, validates it, and materialises tensors (`real_forward.rs` `load_impl`); the DART Loader validates by streaming (`ModelInventory::validate_streaming`) and keeps residual tiles file-backed (`load_dart_impl`). Both must honour §19.
- Two-pass loading is an implementation strategy, not a format requirement.
- Streaming validation is an implementation strategy, not a mandatory `.nvm` definition.
- Reader policy: the 1 GiB default `max_declared_section_bytes` is policy; the large-model path raises it to 8 GiB. Permanence is an open owner decision (§23-B).
- The runtime context policy is a separate runtime-safety decision, referenced not redefined.

**Text diagram:**

```
NOVA-1/model.nvm (F16 payload, ARCH_DESC, tensor directory)   [Serialized Representation]
        │  format contract: §19
        ├── Standard Loader: read → validate → materialise
        └── DART Loader: validate_streaming + .dart residuals (file-backed tiles)
                │
                ▼
Resident Weight Storage  [ADR-0032: F16 large weights, F32 smalls, plan by dtype]
                │
                ▼
Numerical Execution / Accumulation  [F32 accumulation per ADR-0032 §3.2]
```

DART is a loader/storage path within this design; it is not an automatic replacement for every Standard Loader policy, and its components keep their C21-C25 qualification boundaries (D-04).

## 21. Tokenizer Contract

The tokenizer is the file's real Qwen2 BPE (`NOVA-1/tokenizer.json`), implemented natively in `crates/nova-models/src/qwen2_tokenizer.rs` with a hand-written pre-tokenizer matcher (no regex engine in-tree). Behavioural compatibility is evidenced by S008 CLI run/chat. The regex-engine question remains open (§23-C).

## 22. Compatibility with ADR-0032

- ADR-0032 remains `APPROVED` and unchanged. Its SHA-256 is `20e68a74dfb0e11a03fa5975659d3e4d7a24fe8b51df926e346cf6049c117ae4` at the time of this revision.
- This revision adopts ADR-0032 for storage/numerics and removes stale F32-at-load wording.
- It does not ratify ADR-0031 and does not change id-3 semantics, ARCH_DESC, `.nvm`, or model files.
- It requests no change to ADR-0032.

**Governance clarification (owner-confirmed later, not part of ADR-0032's original text):** the phrase `ADR-0031 unchanged` in ADR-0032 means that ADR-0032 did not modify ADR-0031 and did not adopt it automatically when ADR-0032 was approved. It does not freeze ADR-0031's text forever, and it does not prevent a future revision by a separate owner decision (Interpretation A, confirmed 2026-12-06; `S010_D06_INTERPRETATION_A_OWNER_CONFIRMATION.md`). This interpretation is a later owner reading of the clause; it is not attributed to the original ADR-0032 text, and it does not modify ADR-0032.

## 23. Open Questions

**A. Architecture ID 3 ratification**
**Status:** `RATIFIED FOR NOVA-1` (2026-12-06); broader model compatibility remains unverified unless separately established.
1. Question: is id 3 officially adopted?
2. Why open: no owner ratification exists.
3. Evidence: working, tested implementation (S008 actual model; S009 standard probe; S007 context verification).
4. Missing: explicit owner decision.
5. Risk (historical): the PROPOSED revision rested product claims on a provisional ID; REV1 ratifies the ID for NOVA-1 only and still makes no product-capability claim.
6. Required action: owner decision.
7. Blocks final ratification: **yes — it is the ratification itself.**

**B. Reader policy**
**Status:** `REQUIRES OWNER DECISION`
1. Question: is the elevated `max_declared_section_bytes` (8 GiB) policy permanent?
2. Why open: the original ADR did not decide it.
3. Evidence: NOVA-1 needs >1 GiB (3.09 GB file); 8 GiB works.
4. Missing: owner decision on the permanent trust boundary.
5. Risk: too permissive for untrusted files; too strict breaks NOVA-1.
6. Required action: owner decision, documented in the reader configuration.
7. Blocks final ratification: **no** — can be ratified with the policy explicitly deferred, but the owner should decide.

**C. Tokenizer regex**
**Status:** `REMAINS OPEN`
1. Question: is the hand-written pre-tokenizer matcher sufficient indefinitely?
2. Why open: no general regex engine in-tree.
3. Evidence: real tokenizer loads and works (S008).
4. Missing: differential tests against the reference regex on adversarial text.
5. Risk: edge-case tokenization divergence.
6. Required action: future technical validation.
7. Blocks final ratification: **no** (behaviourally evidenced), but it should stay visible.

**D. Embedding-only IDs**
**Status:** `REMAINS OPEN`
1. Question: what to do with tokens 151665-151935 unreachable from text?
2. Why open: documented, not fixed.
3. Evidence: they exist in the embedding.
4. Missing: a decision to keep or remove them.
5. Risk: none for inference; confusion for future work.
6. Required action: owner/tokenizer decision.
7. Blocks final ratification: **no**.

**E. Physical CPU without AVX2**
**Status:** `REQUIRES FUTURE VALIDATION`
1. Question: does the legacy path behave identically on real no-AVX2 hardware?
2. Why open: only simulation exists.
3. Evidence: legacy-mode simulation tests.
4. Missing: physical hardware run.
5. Risk: unverified compatibility claim.
6. Required action: future validation when hardware is available.
7. Blocks final ratification: **no** (environment limitation).

## 24. Consequences

**Positive:** identity, format contract, and semantics are stated precisely; storage wording matches ADR-0032; loader implementation is separated from the format; open items are explicit; NOVA-1 scope is clear.

**Negative / risks:** ratification for NOVA-1 is recorded (D-06, 2026-12-06) but its external S010 evidence is not shipped in this repository; reader policy, tokenizer regex, and embedding IDs remain open; no external numerical reference exists in-tree.

## 25. Limitations

- Evidence is in-tree tests plus S008/S009 runtime logs, not an external reference implementation.
- Architecture id 3 is ratified for NOVA-1 only (REV1, D-06); the context policy is a runtime decision verified in S006-S008.
- No claim about NOVA-1 quality or capability.
- The Standard Loader's one measured success came from an uncommitted probe not bound to HEAD (D-02/D-03 policies apply).
- DART component qualification is not changed by this ADR (D-04 boundaries).

## 26. Compatibility and Migration Notes

- **No model or format migration is required:** no byte of `model.nvm` changes; this is a documentation-level revision.
- If ratified, only the ADR text changes (a future documentation edit by the owner); no runtime, Cargo, or test change follows.
- ADR-0032 is neither modified nor superseded.
- The Interpretation A clarification is a later owner reading, not an amendment of ADR-0032.

## 27. Approval Requirements

Ratified on 2026-12-06 by the project owner under decision D-06 (`APPROVE ADR-0031 REV1 WITH DOCUMENTED LIMITATIONS`). Architecture ID 3 is ratified for NOVA-1 only. Open questions in §23 remain open. This ADR approves no runtime change and makes no production-readiness claim; future implementation changes follow the project's normal reviewed development.
