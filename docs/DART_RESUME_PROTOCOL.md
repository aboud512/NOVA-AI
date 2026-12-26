# DART Resume Protocol — Evidence Durability & Campaign Continuation

**Document id:** `DART-RESUME-PROTOCOL-001`
**Date:** 2026-12-26
**Status:** Proposed (مقترح) — awaiting ratification by the project lead.
**Scope:** all DART campaigns (C22+), and any future benchmark campaign that
produces statistical evidence for a release decision.

This protocol closes two recurring failure modes observed in the DART campaign
history:

1. **Evidence loss.** The C22 main-campaign peak-RSS data was lost when `/tmp`
   was wiped (`STATUS.md`: "C22 main-campaign peak RSS NOT VERIFIED due to
   /tmp wipe"). Evidence that lives only in volatile storage cannot support a
   publication claim.
2. **Statistical gaps.** C25 ended at 45 runs per Prompt/Mode against a
   100-run target, leaving P95 tail confidence wide (e.g. Short FMA
   `[106, 189] s`). Without a resume protocol, additional runs are ad hoc and
   risk double-counting or contaminating the existing sample.

---

## R1. Evidence location (normative)

* **R1.1** No campaign artefact (run logs, `result.json`, VmHWM/PSS captures,
  statistics reports) may be written *only* under `/tmp`, `/var/tmp`, or any
  other path not guaranteed to survive a reboot.
* **R1.2** The canonical evidence root is `bench/results/<campaign>/<date>/`.
  It remains git-ignored (per `bench/README.md`) but must be on persistent
  storage. Where the working tree is itself volatile, an external archive copy
  is mandatory before the session ends (R3).
* **R1.3** Every run writes its artefact incrementally (append-only JSONL
  during the run; finalised `result.json` at completion) so a crash mid-campaign
  loses at most the in-flight run.

## R2. Run identity and manifest

* **R2.1** Each campaign maintains a machine-readable manifest
  `bench/results/<campaign>/manifest.jsonl`, one record per completed run:

  ```json
  {
    "run_id": "C26-S-FMA-0042",
    "campaign": "DART-C26",
    "prompt_class": "Short|Medium|Long",
    "mode": "FMA|BF16|legacy",
    "seed": 20261226,
    "device_fingerprint": "<sha256 of /proc/cpuinfo + total RAM + kernel>",
    "started_utc": "2026-12-26T10:00:00Z",
    "duration_s": 121.4,
    "decode_tps": 0.838,
    "vmhwm_kib": 1327104,
    "pss_kib": 1298304,
    "artefact": "bench/results/DART-C26/2026-12-26/C26-S-FMA-0042/result.json",
    "status": "complete|partial|failed"
  }
  ```

* **R2.2** `run_id` is unique within a campaign; re-running a failed run gets a
  new id and the old record is marked `failed`, never deleted.
* **R2.3** Seeds are drawn deterministically from the campaign seed (recorded
  once in the campaign header) so the full prompt/run sequence is reproducible.

## R3. Session-end checklist (anti-wipe)

Before ending any machine session that produced evidence:

1. Flush all in-flight runs to their finalised artefacts (R1.3).
2. Append every completed run to `manifest.jsonl` (R2.1).
3. Compute `sha256sums.txt` over the campaign directory.
4. Copy the campaign directory to the durable archive location recorded in the
   campaign header (`archive_root` field); verify with `sha256sum -c`.
5. Record the archive path and checksum head in `STATUS.md` under the campaign
   entry.

A campaign whose evidence cannot pass this checklist must report its affected
cells as `NOT VERIFIED — EVIDENCE DURABILITY GAP`, exactly as C22 did.

## R4. Resume procedure (statistical continuation)

When extending a campaign toward a higher per-cell run count (e.g. 45 → 100):

* **R4.1** The resume run set is derived from the manifest: only cells with
  `count(complete) < target` are scheduled; already-complete runs are never
  repeated or re-counted.
* **R4.2** Resumed runs use fresh seeds generated from the *original* campaign
  seed plus the resume epoch, keeping the design reproducible.
* **R4.3** Homogeneity gate: resumed runs must share the same
  `device_fingerprint` and software build hash as the original cell, otherwise
  they join a *new* stratum and the report must present pooled and stratified
  estimates separately. This preserves the C25 lesson that multi-CPU coverage
  was `NOT VERIFIED` on a single physical CPU.
* **R4.4** Blinding/ordering: resumes interleave modes (as in C24/C25) rather
  than appending one mode block, to avoid thermal/scheduling drift biasing the
  comparison arms.
* **R4.5** On completion, regenerate the extended statistical report; the P95
  interval is recomputed from the pooled sample and the rank interval is
  reported alongside (no silent restatement of the earlier interval).

## R5. Reporting vocabulary

| Marker | Meaning |
|---|---|
| `VERIFIED` | Artefact exists, passes checksum, device fingerprint matches stratum |
| `NOT VERIFIED — EVIDENCE DURABILITY GAP` | Artefact lost (wipe/reformat); cite R3 step that failed |
| `LIMITED TAIL CONFIDENCE` | n < 100 per cell; report rank interval, do not quote a point P95 alone |

## R6. Acceptance criteria for the next campaign (proposed DART-C26)

1. Manifest present and complete for 100% of runs (R2).
2. Zero cells reporting a durability gap (R3).
3. ≥100 complete runs per Prompt/Mode cell if a P95 claim is made (R4),
   otherwise the claim stays `LIMITED TAIL CONFIDENCE`.
4. Ratify or reject the tie-aware Top-5 proposal (carried from C25 §J) on a
   near-tie-rich validation set before any numerical-threshold change.

## Reference Tooling (zero external dependencies)

* `bash scripts/capture_device.sh [output.json | --check <file>]` — deterministic
  device fingerprint capture and homogeneity comparison (R2.1, R4.3).
* `python3 scripts/validate_manifest.py <manifest.jsonl>` (`--self-test`) —
  validates schema keys, unique `run_id` (R2.2), and blocks volatile `/tmp/` or
  `/var/tmp/` artefact paths (R1.1).
* `python3 scripts/dart_resume_plan.py <manifest.jsonl> [--target 100]`
  (`--self-test`) — computes remaining per-cell runs (R4.1), checks
  `device_fingerprint` homogeneity (R4.3), and emits round-robin interleaved
  mode ordering (R4.4).
* `python3 scripts/archive_campaign.py {checksum|verify|copy} ...`
  (`--self-test`) — generates and verifies `sha256sums.txt` and copies
  campaign artefacts to a durable `archive_root` (R3.3, R3.4).
