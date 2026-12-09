# NOVA-1 Model Asset Distribution (2026-12-08; staging review 2026-12-09)

## 1. Publication decision

**Status: BLOCKED — model weights must not be published or linked yet.**

NOVA-STABILIZATION-006 validated the **source code only** (27 member packages; default tests 1430 passed / 0 failed / 11 ignored). It did not change model licensing and produced no distribution evidence: no model asset is included in the publication staging snapshot and no download URL exists.

The repository contains a Qwen2.5-1.5B-derived fine-tune (`NOVA-1/`, 1,543,714,304 parameters, 338 tensors, all F16). The upstream Qwen2.5-1.5B model card marks that upstream repository Apache-2.0, but **no in-repository evidence establishes the source revision, fine-tuning process, training-data rights or licence of this particular fine-tune**. `model.safetensors` carries only `{"__metadata__":{"format":"pt"}}`; `NOVA-1/` has no `LICENSE`/`NOTICE`; the project `LICENSE` (Apache-2.0) governs project-owned source and documentation only. No Apache-2.0 claim is made for the weights.

Consequently: no model file is part of the GitHub source repository; no working download URL is published here; the URLs below are **placeholders** to be replaced only after legal approval and after an external asset repository actually exists.

## 2. Asset tiers

| Tier | File | Bytes | SHA256 | Role |
|---|---|---:|---|---|
| A | `NOVA-1/model.nvm` | 3,087,487,056 | `5ec226f0043305f2f840a43b18924ff66da0fedd7963c863b89a55141b8a8dae` | Runtime canonical container; required by all three execution paths |
| A | `NOVA-1/tokenizer.json` | 11,421,892 | `3fd169731d2cbde95e10bf356d66d5997fd885dd8dbb6fb4684da3f23b2585d8` | Native Qwen2 BPE tokenizer; required by all three execution paths |
| B | `NOVA-1/model.safetensors` | 3,087,466,808 | `83b2f4feeb1f79e6c5c3bfd500ab05228eab6d841d3cdd1552b9a5496fe70f5d` | Source weights; needed only to regenerate `.nvm`; 338 F16 tensors |
| B | `NOVA-1/config.json` | 1,372 | `32bd7307be5be0cf2a31b6d64b494e6c3526c2f9eac2d548eacf4ed22d5cbf8d` | Geometry used by `nova_convert` only; not read at runtime (ARCH_DESC is embedded in `.nvm`) |
| B | `NOVA-1/generation_config.json` | 242 | `6751d37a3c74a8d12d916b3d8abba9982025f8093729ed2c7186d11cec991099` | Sampling parameters recorded as documentation; greedy decoding was used in probes |
| B | `NOVA-1/tokenizer_config.json` | 693 | `2e3bd3cb5055f7a903a54e7062b2fd14d21b70f4174c3ffcd9fc81ec50a25631` | EOS/chat metadata; EOS id is hard-coded in the CLI, so this file is informational |
| C | `NOVA-1/model.dart` | 4,659,365,304 | `495ac9c8841c0c114986f42d60d66bdeb5649b35269fdcdcfa25db3ee44642fc` | DART BF16 residual store (INT8 base + F32 scales + 376,848 F16 residual tiles); optional, feature-gated |
| D | `NOVA-1/model_int8exp.bin` | 1,591,806,016 | `0e789939ebbc200d0bb4e287f9211a29ef64fc03aca9cc95def8b87b782fe17e` | `DARTEXP1` v2Experiment INT8 residuals; optional, experimental, feature-gated |

Total local footprint: 12,437,548,383 bytes. Tier A ≈ 3.10 GB; Tier B ≈ 3.09 GB; Tier C ≈ 4.66 GB; Tier D ≈ 1.59 GB.

## 3. Dependency map

```
Tier B: model.safetensors + config.json
              │  nova_convert  (338/338 tensors byte-exact; byte-deterministic, SHA reproduced 3×)
              ▼
Tier A: model.nvm ────────────────┬──────────────────────────────┐
        + tokenizer.json          │ nova convert (dart-backend)  │ nova convert-int8 (experimental)
                                  ▼                              ▼
                   Tier C: model.dart            Tier D: model_int8exp.bin
                   (needed by DART BF16)          (needs .nvm + .dart at runtime)
```

- Standard loading: Tier A only.
- DART BF16: Tier A + Tier C.
- INT8 experimental: Tier A + Tier C + Tier D.
- Conversion: Tier B produces Tier A; Tier A produces Tier C/D.
- Tier D does **not** replace Tier C: the experimental path still reads the original `.dart` for its base weights.
- `.dart` and `.int8exp` are lossy/experimental representations of the same weights. No in-tree evidence proves byte-identical regeneration for them, so their published SHA must be pinned if distributed. `model.nvm` regeneration **is** byte-deterministic and independently verified in project records.

## 4. SHA256 manifest and verification

The manifest [`SHA256SUMS.model-assets`](SHA256SUMS.model-assets) lists the eight files above. From a checkout that has the assets staged under `NOVA-1/`:

```bash
sha256sum -c docs/RELEASE/SHA256SUMS.model-assets
```

A download procedure must stop on any mismatch, delete the corrupt copy, and re-download. `.nvm` additionally supports in-reader CRC32C verification of every tensor and section plus the FNV-1a fingerprint `0xa1cac064b557c604` (`ModelInventory::validate_streaming`). `.dart` carries per-tile CRC32C and a `DARTBASE` footer; `.int8exp` carries header, index and per-tile CRCs.

## 5. Download procedure — PLACEHOLDERS ONLY, DO NOT EXECUTE

The following is a **template**, not a working link. `<OWNER>`, `<REPO>` and `<REV>` must be replaced only after the asset repository is created and legal approval is recorded.

```bash
# PLACEHOLDER — not a working URL; distribution is BLOCKED.
export ASSET_BASE='https://huggingface.co/<OWNER>/<REPO>/resolve/<REV>'

# Tier A (required)
curl -L --fail -o NOVA-1/model.nvm      "${ASSET_BASE}/model.nvm?download=true"
curl -L --fail -o NOVA-1/tokenizer.json "${ASSET_BASE}/tokenizer.json?download=true"

# Tier B (optional, reproducibility) — only after licence clearance
curl -L --fail -o NOVA-1/model.safetensors "${ASSET_BASE}/model.safetensors?download=true"
curl -L --fail -o NOVA-1/config.json        "${ASSET_BASE}/config.json?download=true"

# Tier C / D (optional, feature-gated)
curl -L --fail -o NOVA-1/model.dart         "${ASSET_BASE}/model.dart?download=true"
curl -L --fail -o NOVA-1/model_int8exp.bin  "${ASSET_BASE}/model_int8exp.bin?download=true"

sha256sum -c docs/RELEASE/SHA256SUMS.model-assets
```

GitHub Releases are not suitable for these files: each release asset must be under 2 GiB, while the model files are 3.09–4.66 GB. Use an external model host or a signed object-store URL once approved.

## 6. Recovery / regeneration (when source files are available)

```bash
export NOVA_MODEL_DIR=/path/to/NOVA-1

# Tier B -> Tier A; documented byte-deterministic; peak RSS about 3.5 GB
cargo run --release -p nova-models --bin nova_convert -- \
  "$NOVA_MODEL_DIR/model.safetensors" "$NOVA_MODEL_DIR/config.json" "$NOVA_MODEL_DIR/model.nvm"

# Tier A -> Tier C; 197 tensors, 376,848 tiles
cargo run --release -p nova-cli --features dart-backend -- \
  convert --model "$NOVA_MODEL_DIR/model.nvm" --out "$NOVA_MODEL_DIR/model.dart"

# Tier A -> Tier D
cargo run --release -p nova-cli --features dart-int8-experimental -- \
  convert-int8 --model "$NOVA_MODEL_DIR/model.nvm" --out "$NOVA_MODEL_DIR/model_int8exp.bin"
```

`tokenizer.json` has no local generator: if lost, it must be re-obtained from the approved asset source. None of these commands were executed during this preparation pass.

## 7. Licensing audit

Searched locally: root `LICENSE`, `README.md`, `decisions/ADR-0010*`, `ADR-0031/0032`, all `QWEN_*`, `NOVA_*`, `DART_*` reports, `MODEL_FORMAT_SPEC.md`, `chat_template.jinja`, `Modelfile`, and the `model.safetensors` header. Also read the public `Qwen/Qwen2.5-1.5B` model card, which labels that upstream repository `apache-2.0`.

Findings:

1. No record of the exact upstream repository/revision used for the local F16 fine-tune.
2. No fine-tuning script, dataset description, or training-data rights record.
3. No licence grant or attribution/NOTICE for the derivative weights; no `LICENSE`/`NOTICE` inside `NOVA-1/`.
4. No SPDX/licence header in any of the 380 Rust files and no root `NOTICE` file (against ADR-0010 §95 for distributed artefacts).
5. `tokenizer.json` contains vision special tokens while `config.json` is text-only; tokenizer provenance is unverified.
6. The upstream model card's Apache-2.0 label applies to the upstream repo, not automatically to this fine-tune.

Information required before legal approval: exact base model repo + commit revision; fine-tuning method and code; training/evaluation data provenance and rights; licence of the derivative weights and required attribution; confirmation of the F16 conversion; tokenizer source; a model card with intended use and limitations.

**Decision:** keep distribution BLOCKED; publish no weight links; make no Apache-2.0 claim for the weights. The project's source licence stays Apache-2.0 and was not changed.
