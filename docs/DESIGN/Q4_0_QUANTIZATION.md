# Q4_0 Block Quantization Design (Phase 1 — Memory-Bandwidth Reduction)

**Date:** 2026-12-26
**Status:** Staged standalone (`crates/nova-tensor/src/q4_0.rs`) — not yet wired into `crates/nova-tensor/src/lib.rs`.
**Constraint:** Zero external Rust dependencies (`std` only, ADR-0010); zero `unsafe` in the scalar reference path.

---

## Why Q4_0 Comes First

Single-token LLM decode is **memory-bandwidth bound**. Shrinking resident weights lowers bytes streamed from RAM per token directly:

| Format | Bytes / 32 weights | Bits / weight | Size vs. F16 |
|---|---:|---:|---:|
| F32 | 128 B | 32.0 | 0.50× (2× larger) |
| F16 (current resident baseline) | 64 B | 16.0 | 1.00× |
| `Q4_0` (`f32` scale, this module) | **20 B** | **5.0** | **3.20× smaller** |
| `Q4_0` (`f16` scale, follow-up) | 18 B | 4.5 | 3.56× smaller |

*Note:* These are **byte-size ratios**, not measured `tok/s` speedups. Actual throughput gains must be measured with paired A/B benchmarks on the same host and model before claiming any speedup.

---

## Block Format (`Q4_0Block`)

- `scale: f32` (4 bytes) — symmetric scale `max(|w_0..w_31|) / 7.0` (`0.0` for all-zero blocks).
- `qs: [u8; 16]` (16 bytes) — two 4-bit unsigned nibbles per byte with `+8` bias (`0..=15` maps to signed `-8..=7`):
  - low nibble (`qs[i] & 0x0F`): weight `i` (`0..16`)
  - high nibble (`qs[i] >> 4`): weight `i + 16` (`16..32`)

---

## Integration & Next Steps to Close the `llama.cpp` CPU Gap

1. **Wire module:** export `pub mod q4_0;` in `crates/nova-tensor/src/lib.rs` (once `lib.rs` is edited/uploaded) and run `cargo test -p nova-tensor`.
2. **SIMD kernel:** add an AVX2 fused `q4_0 · f32` dot kernel behind `avx2_available()` with a `// SAFETY:` block and bitwise/tolerance tests against `dot_q4_0_f32_scalar`.
3. **Parallel GEMV:** partition output rows across worker threads without shared mutex contention.
4. **Honest benchmark:** compare F16 vs. `Q4_0` on the same CPU/model and record `tok/s`, peak RSS, and perplexity/logit drift.
