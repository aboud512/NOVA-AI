#!/usr/bin/env python3
"""Create and verify sha256sums.txt and durable archive copies for DART campaigns.

Implements DART-RESUME-PROTOCOL-001 R3.3 / R3.4 (anti-wipe checklist).
Zero external dependencies (Python 3 standard library only).

Usage:
  python3 scripts/archive_campaign.py checksum <campaign_dir>
  python3 scripts/archive_campaign.py verify <campaign_dir>
  python3 scripts/archive_campaign.py copy <campaign_dir> <archive_root>
  python3 scripts/archive_campaign.py --self-test
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

SUMS_NAME = "sha256sums.txt"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_checksums(campaign_dir: Path) -> Path:
    if not campaign_dir.is_dir():
        raise FileNotFoundError(f"campaign directory not found: {campaign_dir}")
    entries: list[str] = []
    for p in sorted(campaign_dir.rglob("*")):
        if not p.is_file() or p.name == SUMS_NAME:
            continue
        rel = p.relative_to(campaign_dir).as_posix()
        entries.append(f"{sha256_file(p)}  {rel}")
    out = campaign_dir / SUMS_NAME
    out.write_text("\n".join(entries) + ("\n" if entries else ""), encoding="utf-8")
    return out


def verify_checksums(campaign_dir: Path) -> list[str]:
    sums_path = campaign_dir / SUMS_NAME
    if not sums_path.is_file():
        return [f"missing {SUMS_NAME} in {campaign_dir}"]
    errors: list[str] = []
    lines = sums_path.read_text(encoding="utf-8").splitlines()
    expected_files: set[str] = set()
    for idx, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            errors.append(f"line {idx}: malformed checksum entry")
            continue
        digest, rel = parts
        expected_files.add(rel)
        target = campaign_dir / rel
        if not target.is_file():
            errors.append(f"missing file: {rel}")
            continue
        actual = sha256_file(target)
        if actual != digest:
            errors.append(f"checksum mismatch: {rel}")
    for p in sorted(campaign_dir.rglob("*")):
        if p.is_file() and p.name != SUMS_NAME:
            rel = p.relative_to(campaign_dir).as_posix()
            if rel not in expected_files:
                errors.append(f"untracked file not in {SUMS_NAME}: {rel}")
    return errors


def copy_and_verify(campaign_dir: Path, archive_root: Path) -> Path:
    write_checksums(campaign_dir)
    dest = archive_root / campaign_dir.name
    if dest.exists():
        raise FileExistsError(f"archive destination already exists: {dest}")
    shutil.copytree(campaign_dir, dest)
    errs = verify_checksums(dest)
    if errs:
        raise RuntimeError("archive verification failed: " + "; ".join(errs))
    return dest


def _self_test() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        camp = root / "DART-C26"
        (camp / "run1").mkdir(parents=True)
        (camp / "manifest.jsonl").write_text('{"run_id":"1"}\n', encoding="utf-8")
        (camp / "run1" / "result.json").write_text('{"ok":true}\n', encoding="utf-8")

        archive_root = root / "archive"
        archive_root.mkdir()
        dest = copy_and_verify(camp, archive_root)
        assert verify_checksums(dest) == []

        (dest / "run1" / "result.json").write_text('{"ok":false}\n', encoding="utf-8")
        errs = verify_checksums(dest)
        assert any("checksum mismatch" in e for e in errs), errs
    print("OK: archive_campaign self-test passed")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[1] == "--self-test":
        return _self_test()
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        return 0 if len(argv) >= 2 and argv[1] in ("-h", "--help") else 2

    cmd = argv[1]
    if cmd == "checksum" and len(argv) == 3:
        out = write_checksums(Path(argv[2]))
        print(f"wrote {out}")
        return 0
    if cmd == "verify" and len(argv) == 3:
        errs = verify_checksums(Path(argv[2]))
        if errs:
            for e in errs:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print(f"OK: {argv[2]} verified against {SUMS_NAME}")
        return 0
    if cmd == "copy" and len(argv) == 4:
        dest = copy_and_verify(Path(argv[2]), Path(argv[3]))
        print(f"OK: archived and verified at {dest}")
        return 0

    print(__doc__.strip(), file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
