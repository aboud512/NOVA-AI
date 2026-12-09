# NOVA AI — Publication staging documents

Prepared 2026-12-08; staged 2026-12-09. These documents were added during a **preparation-only** pass: no commit, tag, remote, push, reset, checkout or stash change was performed, and no model or build artifact was modified.

| Document | Purpose |
|---|---|
| [`QUICKSTART.md`](QUICKSTART.md) | Requirements, clone placeholder, build, test, `nova info`, `NOVA_MODEL_DIR`, and model-asset availability. |
| [`PUBLICATION_SNAPSHOT.md`](PUBLICATION_SNAPSHOT.md) | Provable current state, correct crate count, build/runtime commands, hardware and benchmark limitations, source-file classification. |
| [`MODEL_DISTRIBUTION.md`](MODEL_DISTRIBUTION.md) | Tier A–D model assets, byte sizes, SHA256, verification, regeneration, download procedure with **placeholders**, and the licensing audit. **Model distribution status: BLOCKED.** |
| [`SHA256SUMS.model-assets`](SHA256SUMS.model-assets) | SHA256 manifest of the eight local `NOVA-1/` files, computed from the bytes on disk in this repository. |

## Licensing decisions pending

- **Source code:** Apache-2.0, governed by `LICENSE` (ADR-0010).
- **SPDX headers / NOTICE:** not added in this staging pass. ADR-0010 expects an owner decision before distribution; no `NOTICE` file was invented and no third-party notice is assumed.
- **Third-party code:** none bundled in the source snapshot (zero external Rust crates).
- **NOVA-1 model weights:** not covered by the source licence; distribution is **BLOCKED** until provenance and licence are proven (`MODEL_DISTRIBUTION.md`).

Status rule: this tree is ready for **final review**, not for public release, while the blockers in `MODEL_DISTRIBUTION.md` and `PUBLICATION_SNAPSHOT.md` remain open.
