# NOVA AI — Engineering Execution Roadmap

**Date:** 2026-12-25
**Governing constraints (unchanged):**
- Zero external Rust dependencies (`std` only, ADR-0010).
- Three-contract architecture (`Agent Interface -> Structured Request -> NOVA IR`).
- Project-owned engines; no embedded LLM/host dependency (ADR-0026).
- Honest measurements only — no unverified speed or capability claims.

---

## Completed in Phase 1 (`feat/phase1-ci-and-foundation`, PR #1)

1. Removed unfilled default template `.github/agents/my-agent.agent.md`.
2. Added unit/contract tests for `nova-vm-executor` (`crates/nova-vm-executor/tests/executor.rs`).
3. Added `// SAFETY:` comments to `crates/nova-tensor/src/int8_fused_avx2.rs` (`apply_int8_residual_gemv_f32_avx2` and `apply_int8_residual_gemv_f32_fma`).

### Pending Manual Step (GitHub OAuth `workflow` scope)
Add `.github/workflows/ci.yml` once via GitHub UI (`Add file -> Create new file`) to run:
- ADR-0010 zero-external-dependency check on `Cargo.lock`.
- `cargo check --workspace --all-targets`.
- `cargo test --workspace` (default, `dart-backend`, `dart-int8-experimental`).

---

## Next Verified Engineering Milestones

### Priority 1 — Quick Codebase Cleanups
- Add the remaining `// SAFETY:` comment in `crates/nova-tensor/src/avx2.rs:729` (`decode_int8_block_avx2`).
- Fix stale doc comment in `crates/nova-dart/src/file_store.rs:74` (`256 KiB` comment vs actual `4 * 1024 * 1024` / 4 MiB `READAHEAD_BYTES`).
- Archive superseded root-level phase reports into `docs/archive/` while keeping `README.md`, `STATUS.md`, and `ARCHITECTURE.md` at the root.
- Verify or adjust `rust-version = "1.99"` in root `Cargo.toml` against the intended toolchain.

### Priority 2 — Expose Existing Sampling Controls in `nova-cli`
`crates/nova-engine/src/sample.rs` already implements `temperature`, `top_k`, `top_p`, `min_p`, and `repetition_penalty`, but `crates/nova-cli/src/main.rs` currently hardcodes `RUN_GREEDY`.
- Add `--temperature`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, and `--seed` (for `chat`) to `cmd_run` and `cmd_chat`, defaulting to `RUN_GREEDY` when omitted.

### Priority 3 — Local Inference Performance (Core Bottleneck)
Per `STATUS.md`:
- Default F16 path measured ~27 s for 8 tokens end-to-end on the reference host.
- DART BF16 path reduced load RSS to ~2,257 MiB but exceeded 300 s/token due to disk residual reads.

Action items (each requires paired local benchmark verification):
1. Profile `file_store.rs` using existing `dart_io_snapshot()` counters (`read_ops`, `read_ns`, `crc_ns`, `window_refills`).
2. Optimize sequential tile prefetch/batching and reduce per-tile CRC/mutex overhead on repeated reads.
3. Implement fused INT4/Q8 weight layouts in `nova-tensor` (AVX2/FMA) to reduce memory-bandwidth pressure while staying strictly `std`-only.

### Priority 4 — Engine Surface & Portability
- Add runtime compatibility for additional decoder architectures beyond `arch=3` (ratified for NOVA-1).
- Add a minimal local HTTP server (pure `std::net`) implementing structured request submission and streaming token output.
- Resolve `NOVA-1` model-weight licensing (`docs/RELEASE/MODEL_DISTRIBUTION.md` currently marks distribution `BLOCKED`).
