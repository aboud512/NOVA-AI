# NOVA AI — Developer Quickstart (v0.1.0 staging)

This quickstart is for a new developer who does **not** have the NOVA-1 model files. The source builds and the default test suite runs without them.

## 1. Requirements

- **Rust 1.99** (`rustc` and `cargo`); the workspace declares `rust-version = "1.99"`.
- A Linux x86-64 host for the validated kernels (AVX2 → SSE2 → scalar fallback). Other targets are not claimed.
- **No external Rust crates** and no network access for an offline build.

## 2. Clone (placeholder)

No public repository URL exists yet. Replace the placeholder when the owner creates the remote:

```bash
# PLACEHOLDER — not a working URL yet
git clone <PUBLIC_REPOSITORY_URL> NOVA_AI
cd NOVA_AI
```

## 3. Build

```bash
# Default standard path
cargo build --release -p nova-cli

# Optional DART paths (experimental, feature-gated)
cargo build --release -p nova-cli --features dart-backend
cargo build --release -p nova-cli --features dart-int8-experimental
```

## 4. Test

```bash
# Default suite; needs no model files
cargo test --workspace

# Feature suites, one configuration at a time
cargo test --workspace --features dart-backend
cargo test --workspace --features dart-int8-experimental
cargo test -p nova-dart --features dart-int8-fused-experimental

# legacy-mode and modern-mode are mutually exclusive: never combine them
cargo test -p nova-tensor --features legacy-mode
cargo test -p nova-tensor --features modern-mode
```

Tests that need the real model are `#[ignore]`; run them explicitly only when the assets are available.

## 5. Platform summary

```bash
cargo run -p nova-cli -- info
```

## 6. Model assets and `NOVA_MODEL_DIR`

Model assets are **not distributed with this source**, and their distribution is **BLOCKED pending licence resolution**. There is no working download URL yet.

When the owner approves distribution, place the Tier A files (`model.nvm`, `tokenizer.json`) in a local directory and point `NOVA_MODEL_DIR` at it:

```bash
# PLACEHOLDER asset source — do not treat as a working link
# <MODEL_ASSET_BASE_URL>

export NOVA_MODEL_DIR=/path/to/NOVA-1
cargo run --release -p nova-cli -- run \
  --model "$NOVA_MODEL_DIR/model.nvm" \
  --tokenizer "$NOVA_MODEL_DIR/tokenizer.json" \
  --prompt "What is the capital of France?" --max-tokens 8
```

The resolver falls back to `<crate>/../../NOVA-1` when `NOVA_MODEL_DIR` is unset. Asset tiers, SHA256 values and regeneration commands are in [`MODEL_DISTRIBUTION.md`](MODEL_DISTRIBUTION.md).

## 7. Feature and performance notes

- The standard path is F16 storage with F32 compute. DART BF16 is the DART default; INT8 and FMA are experimental and **not** defaults.
- DART INT8 does not reduce RSS or total on-disk storage, because the BF16 `.dart` file is still required.
- All timings are local observations on one host (i5-7200U, 2C/4T, AVX2, no AVX-512), never published benchmarks. `perf` is unavailable on that host, so IPC/cache attribution is blocked.
- Architecture ID 3 is ratified for NOVA-1 only (ADR-0031 REV1); broader Qwen2.5 compatibility is unverified. ADR-0032 scope is unchanged.
- No claim is made that models larger than available RAM can be run.

## 8. Current validation

NOVA-STABILIZATION-006 = PASS: default tests 1430 passed / 0 failed / 11 ignored; `dart-backend` 1435/0/15; `dart-int8-experimental` 1442/0/18; boundary violations 0; default build warnings 0; 27 member packages.
