#!/usr/bin/env bash
# capture_device.sh — deterministic device fingerprint for benchmark evidence.
# Part of DART-RESUME-PROTOCOL-001 (docs/DART_RESUME_PROTOCOL.md), rules R2.1/R4.3.
#
# Usage:
#   scripts/capture_device.sh [output.json]        # write fingerprint to file (default stdout)
#   scripts/capture_device.sh --check <file>       # compare current device to a saved fingerprint
#
# Exit codes: 0 ok / match, 1 mismatch (--check), 2 usage error.
set -euo pipefail

fingerprint_json() {
    local cpuinfo_hash mem kernel arch avx2 fma
    cpuinfo_hash=$(sha256sum /proc/cpuinfo | cut -d' ' -f1)
    mem=$(awk '/MemTotal/ {print $2}' /proc/meminfo)
    kernel=$(uname -r)
    arch=$(uname -m)
    avx2=no; fma=no
    if grep -q '\bavx2\b' /proc/cpuinfo; then avx2=yes; fi
    if grep -q '\bfma\b' /proc/cpuinfo; then fma=yes; fi
    cat <<EOF
{
  "schema": "nova-device-fingerprint/1",
  "captured_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "arch": "${arch}",
  "kernel": "${kernel}",
  "cpuinfo_sha256": "${cpuinfo_hash}",
  "memtotal_kib": ${mem},
  "avx2": "${avx2}",
  "fma": "${fma}"
}
EOF
}

# The stable identity fields exclude the timestamp so re-capture on the same
# machine compares equal.
stable_fields() {
    python3 - "$1" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
print(json.dumps({k: d[k] for k in sorted(d) if k != "captured_utc"}, sort_keys=True))
PY
}

case "${1:-}" in
    "")          fingerprint_json ;;
    --check)
        [ $# -ge 2 ] || { echo "usage: $0 --check <file>" >&2; exit 2; }
        saved=$(cat "$2")
        cur=$(fingerprint_json)
        if [ "$(stable_fields "$saved")" = "$(stable_fields "$cur")" ]; then
            echo "MATCH: current device equals ${2}"
            exit 0
        else
            echo "MISMATCH: current device differs from ${2}" >&2
            echo "--- saved ---"; echo "$saved" >&2
            echo "--- current ---"; echo "$cur" >&2
            exit 1
        fi ;;
    *)           fingerprint_json > "$1"; echo "wrote $1" >&2 ;;
esac
