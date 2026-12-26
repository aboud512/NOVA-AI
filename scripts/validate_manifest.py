#!/usr/bin/env python3
"""Validate DART campaign manifest.jsonl against DART-RESUME-PROTOCOL-001.

Zero external dependencies (Python 3 standard library only).

Usage:
  python3 scripts/validate_manifest.py <manifest.jsonl>
  python3 scripts/validate_manifest.py --self-test
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REQUIRED_FIELDS = (
    "run_id",
    "campaign",
    "prompt_class",
    "mode",
    "seed",
    "device_fingerprint",
    "started_utc",
    "duration_s",
    "decode_tps",
    "vmhwm_kib",
    "pss_kib",
    "artefact",
    "status",
)
VALID_PROMPT_CLASSES = {"Short", "Medium", "Long"}
VALID_MODES = {"FMA", "BF16", "legacy"}
VALID_STATUSES = {"complete", "partial", "failed"}
VOLATILE_PREFIXES = ("/tmp/", "/var/tmp/")


def validate_record(rec: object, line_no: int, seen_ids: set[str]) -> list[str]:
    errs: list[str] = []
    if not isinstance(rec, dict):
        return [f"line {line_no}: expected JSON object"]

    for field in REQUIRED_FIELDS:
        if field not in rec:
            errs.append(f"line {line_no}: missing required field {field!r}")

    run_id = rec.get("run_id")
    if isinstance(run_id, str) and run_id.strip():
        if run_id in seen_ids:
            errs.append(f"line {line_no}: duplicate run_id {run_id!r} (violates R2.2)")
        seen_ids.add(run_id)
    elif "run_id" in rec:
        errs.append(f"line {line_no}: run_id must be a non-empty string")

    pc = rec.get("prompt_class")
    if "prompt_class" in rec and pc not in VALID_PROMPT_CLASSES:
        errs.append(f"line {line_no}: invalid prompt_class {pc!r}")

    mode = rec.get("mode")
    if "mode" in rec and mode not in VALID_MODES:
        errs.append(f"line {line_no}: invalid mode {mode!r}")

    status = rec.get("status")
    if "status" in rec and status not in VALID_STATUSES:
        errs.append(f"line {line_no}: invalid status {status!r}")

    for num_field in ("duration_s", "decode_tps"):
        val = rec.get(num_field)
        if num_field in rec and status == "complete":
            if not isinstance(val, (int, float)) or isinstance(val, bool) or val <= 0:
                errs.append(f"line {line_no}: {num_field} must be > 0 for complete runs")

    for int_field in ("vmhwm_kib", "pss_kib", "seed"):
        val = rec.get(int_field)
        if int_field in rec:
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                errs.append(f"line {line_no}: {int_field} must be a non-negative integer")

    artefact = rec.get("artefact")
    if isinstance(artefact, str):
        if artefact.startswith(VOLATILE_PREFIXES):
            errs.append(
                f"line {line_no}: volatile artefact path {artefact!r} (violates R1.1)"
            )
    elif "artefact" in rec:
        errs.append(f"line {line_no}: artefact must be a string path")

    return errs


def validate_file(path: Path) -> list[str]:
    errors: list[str] = []
    seen_ids: set[str] = set()
    lines = path.read_text(encoding="utf-8").splitlines()
    non_empty = 0
    for idx, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        non_empty += 1
        try:
            rec = json.loads(stripped)
        except json.JSONDecodeError as exc:
            errors.append(f"line {idx}: invalid JSON ({exc.msg})")
            continue
        errors.extend(validate_record(rec, idx, seen_ids))
    if non_empty == 0:
        errors.append("manifest contains no records")
    return errors


def _self_test() -> int:
    sample = {
        "run_id": "C26-S-FMA-0001",
        "campaign": "DART-C26",
        "prompt_class": "Short",
        "mode": "FMA",
        "seed": 20261226,
        "device_fingerprint": "deadbeef",
        "started_utc": "2026-12-26T10:00:00Z",
        "duration_s": 121.4,
        "decode_tps": 0.838,
        "vmhwm_kib": 1327104,
        "pss_kib": 1298304,
        "artefact": "bench/results/DART-C26/2026-12-26/C26-S-FMA-0001/result.json",
        "status": "complete",
    }
    with tempfile.TemporaryDirectory() as tmp:
        good = Path(tmp) / "good.jsonl"
        good.write_text(json.dumps(sample) + "\n", encoding="utf-8")
        assert validate_file(good) == [], f"expected valid, got {validate_file(good)}"

        bad_tmp = dict(sample, run_id="C26-S-FMA-0002", artefact="/tmp/wipe/result.json")
        bad_file = Path(tmp) / "bad.jsonl"
        bad_file.write_text(
            json.dumps(sample) + "\n" + json.dumps(sample) + "\n" + json.dumps(bad_tmp) + "\n",
            encoding="utf-8",
        )
        errs = validate_file(bad_file)
        assert any("R2.2" in e for e in errs), errs
        assert any("R1.1" in e for e in errs), errs
    print("OK: validate_manifest self-test passed")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        return 0 if len(argv) == 2 and argv[1] in ("-h", "--help") else 2
    if argv[1] == "--self-test":
        return _self_test()
    manifest_path = Path(argv[1])
    if not manifest_path.is_file():
        print(f"ERROR: manifest not found: {manifest_path}", file=sys.stderr)
        return 2
    errs = validate_file(manifest_path)
    if errs:
        for err in errs:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"OK: {manifest_path} passed DART-RESUME-PROTOCOL-001 checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
