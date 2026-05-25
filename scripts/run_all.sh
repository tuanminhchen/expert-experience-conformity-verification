#!/usr/bin/env bash
# Full manuscript protocol (requires data/raw/ downloads).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "== Brazil detector + combo scan =="
python3 src/run_brazil_scan.py --n-repeats 200 --output outputs/brazil

echo "== Bakken detector + combo scan =="
python3 src/run_bakken_scan.py --n-repeats 100 --output outputs/bakken

echo "== Brazil well-blocked robustness =="
python3 src/run_brazil_well_blocked.py --n-repeats 100 --n-train 80 --output outputs/brazil

echo "All scans complete."
