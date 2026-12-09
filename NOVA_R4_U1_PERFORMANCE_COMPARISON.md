# NOVA AI — R-4-U1 PERFORMANCE COMPARISON
**Document ID:** NOVA-R4U1-CMP · **Date:** 2026-11-18 · **Host:** i5-7200U (2C/4T), Nobara 44, NVMe · **Single host; not a published benchmark; nothing here generalizes.**

Background load ≈ 3–4 (KDE desktop + user) during all runs; page cache warm (file read repeatedly); no cold-load measurement possible (BLOCKED: drop_caches needs root — refused by policy).

## Model load (task headline metric)

| Measurement | Before (R-4 investigation, n=3) | After R-4-U1 (n=5) | Δ |
|---|---:|---:|---:|
| Load — run 1 | 39.0 s | 34.5 s | |
| Load — run 2 | 37.0 s | 33.9 s | |
| Load — run 3 | 38.2 s | 29.1 s | |
| Load — run 4 | — | 31.1 s | |
| Load — run 5 | — | 30.1 s | |
| **Median** | **38.2 s** | **31.1 s** | **−7.1 s (≈ −19%)** |
| Min | 37.0 s | 29.1 s | |
| Max | 39.0 s | 34.5 s | |
| RSS after load (band) | 6.37–7.18 GB | 6.41–7.01 GB | unchanged |
| Peak RSS (time -v) | 7.01 GB | 6.71–7.01 GB | unchanged |

## CRC verification phase (attribution)

| Measurement | Before | After | Δ | Method |
|---|---:|---:|---:|---|
| Section CRC pass (whole-file envelope) | 8.533 s / 8.494 s | **0 s — eliminated** (Section CRC derived) | −17.0% of load | direct crate call, pre vs post code path |
| Per-tensor CRCs (whole WEIGHTS) | 8.49 s | **9.06 s** (one walk) | — | direct crate calls on the real payloads |
| Section CRC derived by combination | — | **43 ms** | — | fold of 338 segment CRCs, real data |
| Total verification work | ≈ 17.0 s (2 walks) | **≈ 9.1 s (1 walk)** | **≈ −7.9 s expected** | consistent with observed −7.1 s median |

## Correctness / regression (all this session, after the change)

| Check | Result |
|---|---|
| sha256 `model.nvm` | `5ec226f0…dae` — intact |
| WEIGHTS CRC derived == declared | `0x67b7c215` ✓ |
| Tensor CRCs | 338/338 match declared |
| max abs diff (T=1) | **0.000000e0** |
| argmax dispatched / reference | 8948 / 8948 — agreement `true` |
| EN token ids | `[785, 6722, 315, 9625, 374, 12095, 13, 151645]` — **byte-identical** |
| AR token ids | — **byte-identical** |
| top-5 next-token (T=4) | `[(2701, 14.75656), (4226, 14.170146), (3974, 14.090573), (1196, 14.0020485), (198, 13.837432)]` — identical |
| KV-cache bitwise equivalence | green |
| Suite | **1051 / 0** |
| Wall EN+AR probe | 5:38 (same band as pre-change) |

## Noise disclosure

- Run-to-run load variance pre-change was ±10–15%; post-change spread (29.1–34.5 s) overlaps it partially. The claim of improvement rests on: (a) the deterministic 8.5 s work elimination measured directly, (b) medians, (c) identical numerics — not on any single run.
- Background CPU load (≈ 3–4) affected all runs equally; no run was excluded.
- The two pre/post measurements used the same machine, same file, same build profile; nothing else in the build changed.
