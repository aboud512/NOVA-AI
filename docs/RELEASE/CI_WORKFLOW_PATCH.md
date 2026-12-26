# CI Workflow Patch (`.github/workflows/ci.yml`)

GitHub OAuth integrations without the `workflow` scope receive `403 Forbidden`
when modifying `.github/workflows/*.yml`. Apply the file below directly in the
GitHub web editor to resolve `P-15` (PR #6 `device fingerprint tooling` failure)
and `P-17` (ADR-0010 zero-external-dependency enforcement).

```yaml
name: nova-ci

on:
  push:
    branches: [main]
  pull_request:

env:
  CARGO_TERM_COLOR: always

jobs:
  build-and-test:
    strategy:
      fail-fast: false
      matrix:
        os: [ubuntu-22.04, ubuntu-22.04-arm]
    runs-on: ${{ matrix.os }}
    steps:
      - uses: actions/checkout@v4

      - uses: dtolnay/rust-toolchain@stable
        with:
          components: clippy, rustfmt

      - uses: Swatinem/rust-cache@v2

      - name: Zero external dependencies check (ADR-0010)
        run: |
          if grep -q '^source = ' Cargo.lock; then
            echo "ERROR: External dependencies found in Cargo.lock (violates ADR-0010 std-only policy):" >&2
            grep -n -B2 '^source = ' Cargo.lock >&2
            exit 1
          fi
          echo "OK: Zero external dependencies in Cargo.lock"

      - name: Format check
        run: cargo fmt --all --check

      - name: Build (locked dependencies)
        run: cargo build --workspace --locked

      - name: Test
        run: cargo test --workspace --locked

      - name: Clippy
        run: cargo clippy --workspace --all-targets --locked -- -D warnings

  bench-harness:
    name: bench harness self-test
    runs-on: ubuntu-22.04
    steps:
      - uses: actions/checkout@v4
      - uses: dtolnay/rust-toolchain@stable
      - uses: Swatinem/rust-cache@v2
      - name: nova-bench self-test
        run: cargo test -p nova-bench --locked

  evidence-protocol:
    name: device fingerprint & manifest tooling
    runs-on: ubuntu-22.04
    steps:
      - uses: actions/checkout@v4
      - name: capture + round-trip check
        run: |
          bash scripts/capture_device.sh /tmp/dev.json
          bash scripts/capture_device.sh --check /tmp/dev.json
      - name: manifest validator self-test
        run: python3 scripts/validate_manifest.py --self-test
      - name: resume planner self-test
        run: python3 scripts/dart_resume_plan.py --self-test
```

## Notes
- Changes `scripts/capture_device.sh` to `bash scripts/capture_device.sh` so runs do not depend on the git `+x` file mode.
- Adds `Zero external dependencies check (ADR-0010)` to fail CI immediately if any crate introduces an external dependency.
- Runs `scripts/validate_manifest.py --self-test` and `scripts/dart_resume_plan.py --self-test` for `DART-RESUME-PROTOCOL-001`.
- Small style note spotted in PR #5 (`crates/nova-dart/src/file_store.rs`): move `use std::time::Instant;` above `fn cached_crc_policy()` to keep imports grouped cleanly for `rustfmt`.
