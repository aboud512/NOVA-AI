# Publication Snapshot — NOVA AI (2026-12-08; staging update 2026-12-09)

## 1. Scope and state preservation

- Repository: `<LOCAL_WORKSPACE>`
- Branch: `feat/phase1-agent-interface`
- HEAD at snapshot: `44dde0eaa737ec1d07c4c00fa26289285b31d2ba`
- Git history was not rewritten; no remote, tag or commit was created; both pre-existing stashes were left untouched.
- All pre-existing Modified (37) and Untracked (60) files were preserved. Remediation was additive/targeted; no file was replaced wholesale and no Untracked source, test or documentation file was deleted.

## 2. Provable workspace facts

| Fact | Value |
|---|---|
| Crates in workspace | **27 member packages** (27 `crates/*/Cargo.toml`); the root manifest is virtual and is not a package |
| External Rust dependencies | **none** — `[workspace.dependencies]` is empty; builds resolve against `std` only (ADR-0010) |
| Toolchain | `rust-version = "1.99"`; observed locally `rustc/cargo 1.99.1` |
| `Cargo.lock` | tracked deliberately (ADR-0025 pillar 5) |
| Source licence | Apache-2.0 (`LICENSE`, ADR-0010) for project-owned source/docs — **not for model weights** |
| Architecture ids | 1 synthetic tiny, 2 §4-shaped fixture, 3 Qwen2.5 decoder-only fine-tunes **ratified for NOVA-1 only** (ADR-0031 REV1, D-06, 2026-12-06). Ids ≥4 rejected. Broader Qwen2.5 compatibility is unverified; ADR-0032 scope unchanged. |
| Git history | 114 commits; 1990 loose objects; largest blob 790,728 B — no model/weight blobs in history |
| Source working tree | ~7.9 MB tracked + ~0.3 MB previously untracked (now candidates for inclusion) |
| Excluded by size | `target/` ≈ 21.58 GB (regenerable); `NOVA-1/` ≈ 12.44 GB (local assets, `.gitignore` rules `NOVA-1/` and `*.nvm`) |

## 3. Build instructions

```bash
# Standard F16 path (default)
cargo build --release -p nova-cli
cargo build --release -p nova-models --bin nova_convert

# DART BF16 path (opt-in)
cargo build --release -p nova-cli --features dart-backend

# DART INT8 experimental path (opt-in; implies dart-backend)
cargo build --release -p nova-cli --features dart-int8-experimental
```

`dart-int8-fused-experimental` is a further opt-in feature defined in `crates/nova-cli/Cargo.toml`, `crates/nova-engine/Cargo.toml` and `crates/nova-dart/Cargo.toml`. The default build leaves the F16 path unchanged.

**Test status (NOVA-STABILIZATION-006, 2026-12-09):** validated on this working tree with an external target directory, `--offline --locked`, `CARGO_INCREMENTAL=0`:

```bash
cargo check --workspace --all-targets                          # PASS, 0 warnings, 0 errors
cargo test --workspace                                        # 1430 passed / 0 failed / 11 ignored
cargo test --workspace --features dart-backend                 # 1435 / 0 / 15
cargo test --workspace --features dart-int8-experimental       # 1442 / 0 / 18
cargo test -p nova-dart --features dart-int8-fused-experimental # 94 / 0 / 11
cargo test -p nova-tensor --features legacy-mode               # 343 / 0 / 4
cargo test -p nova-tensor --features modern-mode               # 341 / 0 / 4
cargo test -p nova-engine --features weight-storage-f32        # 138 / 0 / 0
cargo check --release -p nova-cli --features dart-int8-fused-experimental  # PASS
```

`legacy-mode` and `modern-mode` are mutually exclusive and must be tested separately; `--all-features` is not a valid configuration. Counts are a point-in-time record. Tests needing the real model remain `#[ignore]`; none were converted to passes. Earlier counts in `STATUS.md`, `STATE.md` and phase reports are retained as dated records.

## 4. Runtime instructions

Local model files are **not** part of the source repository. Provide a directory via `NOVA_MODEL_DIR` (default: `<workspace>/NOVA-1` when running from a source checkout):

```bash
export NOVA_MODEL_DIR=/path/to/NOVA-1

# Standard model loading
cargo run --release -p nova-cli -- run \
  --model "$NOVA_MODEL_DIR/model.nvm" \
  --tokenizer "$NOVA_MODEL_DIR/tokenizer.json" \
  --prompt "What is the capital of France?" --max-tokens 8

# DART BF16 (requires --features dart-backend)
cargo run --release -p nova-cli --features dart-backend -- run \
  --model "$NOVA_MODEL_DIR/model.nvm" \
  --dart "$NOVA_MODEL_DIR/model.dart" \
  --tokenizer "$NOVA_MODEL_DIR/tokenizer.json" \
  --prompt "What is the capital of France?" --max-tokens 8
```

Platform summary (needs no model):

```bash
cargo run -p nova-cli -- info
```

`--dart-int8` additionally requires `model_int8exp.bin` and the `dart-int8-experimental` feature. Both DART paths are optional; the Standard path needs only `model.nvm` and `tokenizer.json`. The DART features are experimental: BF16 remains the DART default, INT8 does not reduce RSS or total on-disk storage, and FMA is not on the default path.

Model conversion (documented from in-tree CLI flags):

```bash
cargo run --release -p nova-models --bin nova_convert -- \
  "$NOVA_MODEL_DIR/model.safetensors" "$NOVA_MODEL_DIR/config.json" "$NOVA_MODEL_DIR/model.nvm"

cargo run --release -p nova-cli --features dart-backend -- \
  convert --model "$NOVA_MODEL_DIR/model.nvm" --out "$NOVA_MODEL_DIR/model.dart"

cargo run --release -p nova-cli --features dart-int8-experimental -- \
  convert-int8 --model "$NOVA_MODEL_DIR/model.nvm" --out "$NOVA_MODEL_DIR/model_int8exp.bin"
```

**Portability:** 15 Rust files previously hard-coded `<LOCAL_WORKSPACE>/...`; they now resolve assets through `NOVA_MODEL_DIR`, falling back to `<crate>/../../NOVA-1`. Ignored tests remain ignored; tests that require real model files still fail (or skip, exactly as authored) when the files are absent — no fake pass was introduced. In this staging snapshot, local absolute paths in published reports were replaced with placeholders (`<LOCAL_WORKSPACE>`, `$NOVA_EVIDENCE_DIR`, `$TMPDIR/opencode`); no numbers, measurements or claims were changed — verified by replaying the substitutions against the originals.

## 5. Hardware and benchmark limitations (retained, not softened)

- Lab host: Dell Latitude 5480, Intel i5-7200U (2C/4T, AVX2+FMA, **no AVX-512**), 16 GB RAM, Linux. Profiles HP-LEGACY / HP-SKY / HP-MODERN / HP-ARM / HP-TINY.
- Mandatory fallback chain: AVX2 → SSE2 → Scalar. NEON is a future Phase 10 target, not claimed.
- `perf` is unavailable on the lab host (`perf_event_paranoid = 2`), so IPC/cache-miss attribution is **BLOCKED**; all numbers are wall-clock and code-level observations.
- All timings in `STATE.md` / `STATUS.md` / phase reports are **local observations on one host**, never published benchmarks and never capability claims.
- DART evidence is explicitly limited: C12/C13 are `PASS WITH LIMITATIONS`; the INT8 path does not reduce RSS and does not reduce total on-disk storage because the BF16 `.dart` file is still required; a real-model DART generation run exceeded 300 s for one token in a recorded test; full DART generation parity is not claimed.
- Model quality/safety is unassessed; no quality or performance claim may be attached to NOVA-1 in release notes.
- `NOVA_MODEL_DIR` must point to real assets for the real-model tests; those tests are not part of the default green suite.

## 6. Source Repository classification

**Include (Source Repository):**

| Category | Contents |
|---|---|
| Required Source | `crates/**/src/*.rs` (including the 10 previously untracked source files), root and crate `Cargo.toml`, `Cargo.lock` |
| Required Tests / Examples | `crates/**/tests/*.rs` (including the 26 previously untracked test files and `nova-cli/tests/common/mod.rs`), `crates/**/examples/*.rs` |
| Required Documentation | `README.md`, `ARCHITECTURE.md`, `PROJECT_SPEC.md`, `ROADMAP.md`, `STATE.md`, `STATUS.md`, `*_SPEC.md`, `PHASE0..7_REPORT.md`, `DOCUMENT_MANIFEST.md`, `S_ALL_AUDIT.md`, `NOVA_FULL_VERIFICATION_AUDIT.md`, `QWEN_*.md`, `decisions/*.md`, `docs/`, `spec/`, `bench/README.md` |
| Optional / evidence documentation | `DART_C3_*` … `DART_C25_*` reports (23 previously untracked files), `DART_MEMORY_FORENSICS.md`, `DART_SHARED_INDEX_IMPLEMENTATION.md`; include after claim review, keeping "PASS WITH LIMITATIONS" wording |
| Release documentation | this `docs/RELEASE/` directory |

**Exclude (not in Source Repository):**

- `target/` — build cache, incremental data, debug/release binaries and test executables; fully regenerable from source.
- `NOVA-1/` — local model assets; excluded by `.gitignore` (`NOVA-1/` and `*.nvm`). Do not force-add.
- `.git/` internals, `Modelfile` (stale reference to a missing `demo-model-q4_k_m.gguf`), `chat_template.jinja` (ignored, unused at runtime; an older audit's claim about it is documented as a defect), `gitattributes` (misnamed — no leading dot — and ignored, so its LFS rules are inert), `.directory` (KDE local metadata), `bench/results/` (local observations, ignored).

`.gitignore` was **not** modified; its existing rules already exclude `target/` and `NOVA-1/`.

## 7. Outstanding blockers

See `MODEL_DISTRIBUTION.md` §Licensing (model weights BLOCKED), plus: no Git remote configured; publication identity still `agent@nova.local`; external S010/D-06 approval evidence referenced by ADR-0031 but absent from the repository; README/STATUS/STATE phase narratives still contain dated historical wording that is superseded by this snapshot; no release workflow or signed tag exists. This staging snapshot is for review only; model assets remain BLOCKED and are not included.
