#!/usr/bin/env python3
"""Compute DART campaign resume plan from manifest.jsonl (DART-RESUME-PROTOCOL-001 R4).

Zero external dependencies (Python 3 standard library only).

Usage:
  python3 scripts/dart_resume_plan.py <manifest.jsonl> [--target 100]
  python3 scripts/dart_resume_plan.py --self-test
"""

from __future__ import annotations

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

PROMPT_CLASSES = ("Short", "Medium", "Long")
MODES = ("FMA", "BF16", "legacy")


def load_records(path: Path) -> list[dict]:
    records: list[dict] = []
    for idx, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError(f"line {idx}: expected JSON object")
        records.append(obj)
    return records


def build_resume_plan(records: list[dict], target: int = 100) -> dict:
    if target <= 0:
        raise ValueError("target must be > 0")

    fingerprints: set[str] = set()
    complete_counts: Counter[tuple[str, str]] = Counter()
    failed_counts: Counter[tuple[str, str]] = Counter()

    for rec in records:
        fp = rec.get("device_fingerprint")
        if isinstance(fp, str) and fp:
            fingerprints.add(fp)
        pc = rec.get("prompt_class")
        mode = rec.get("mode")
        status = rec.get("status")
        if pc in PROMPT_CLASSES and mode in MODES:
            if status == "complete":
                complete_counts[(pc, mode)] += 1
            elif status == "failed":
                failed_counts[(pc, mode)] += 1

    cells = []
    remaining_by_mode: dict[str, int] = {m: 0 for m in MODES}
    for pc in PROMPT_CLASSES:
        for mode in MODES:
            done = complete_counts[(pc, mode)]
            rem = max(0, target - done)
            remaining_by_mode[mode] += rem
            cells.append(
                {
                    "prompt_class": pc,
                    "mode": mode,
                    "complete": done,
                    "failed": failed_counts[(pc, mode)],
                    "remaining": rem,
                }
            )

    # R4.4: interleave modes round-robin to reduce thermal/scheduling drift.
    schedule_modes: list[str] = []
    left = dict(remaining_by_mode)
    while any(v > 0 for v in left.values()):
        for m in MODES:
            if left[m] > 0:
                schedule_modes.append(m)
                left[m] -= 1

    return {
        "target_per_cell": target,
        "homogeneity_ok": len(fingerprints) <= 1,
        "device_fingerprints": sorted(fingerprints),
        "total_complete": sum(c["complete"] for c in cells),
        "total_remaining": sum(c["remaining"] for c in cells),
        "cells": cells,
        "interleaved_mode_count": len(schedule_modes),
        "interleaved_preview": schedule_modes[:12],
    }


def _self_test() -> int:
    sample = [
        {"prompt_class": "Short", "mode": "FMA", "status": "complete", "device_fingerprint": "fp1"},
        {"prompt_class": "Short", "mode": "FMA", "status": "complete", "device_fingerprint": "fp1"},
        {"prompt_class": "Short", "mode": "FMA", "status": "failed", "device_fingerprint": "fp1"},
        {"prompt_class": "Short", "mode": "BF16", "status": "complete", "device_fingerprint": "fp1"},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "manifest.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in sample) + "\n", encoding="utf-8")
        plan = build_resume_plan(load_records(p), target=3)
        assert plan["homogeneity_ok"] is True
        assert plan["total_complete"] == 3
        assert plan["total_remaining"] == (9 * 3) - 3
        short_fma = next(c for c in plan["cells"] if c["prompt_class"] == "Short" and c["mode"] == "FMA")
        assert short_fma["complete"] == 2 and short_fma["failed"] == 1 and short_fma["remaining"] == 1
        assert plan["interleaved_preview"][:3] == ["FMA", "BF16", "legacy"]

        mixed = sample + [{"prompt_class": "Long", "mode": "legacy", "status": "complete", "device_fingerprint": "fp2"}]
        p2 = Path(tmp) / "mixed.jsonl"
        p2.write_text("\n".join(json.dumps(r) for r in mixed) + "\n", encoding="utf-8")
        plan2 = build_resume_plan(load_records(p2), target=3)
        assert plan2["homogeneity_ok"] is False
    print("OK: dart_resume_plan self-test passed")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        return 0 if len(argv) >= 2 and argv[1] in ("-h", "--help") else 2
    if argv[1] == "--self-test":
        return _self_test()

    manifest = Path(argv[1])
    if not manifest.is_file():
        print(f"ERROR: manifest not found: {manifest}", file=sys.stderr)
        return 2

    target = 100
    if len(argv) == 4 and argv[2] == "--target":
        target = int(argv[3])
    elif len(argv) != 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2

    plan = build_resume_plan(load_records(manifest), target=target)
    print(json.dumps(plan, indent=2))
    return 0 if plan["homogeneity_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
