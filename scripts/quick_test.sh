#!/usr/bin/env bash
# Quick smoke test — synthetic data, minimal repeats (no raw download required).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TMP_OUT="$ROOT/outputs/tmp"
mkdir -p "$TMP_OUT/brazil" "$TMP_OUT/bakken"

echo "== Brazil synthetic scan (3 repeats) =="
python3 src/run_brazil_scan.py \
  --synthetic \
  --n-repeats 3 \
  --n-train 40 \
  --skip-combo \
  --no-resume \
  --output "$TMP_OUT/brazil"

echo "== Bakken synthetic scan (3 repeats) =="
python3 src/run_bakken_scan.py \
  --synthetic \
  --n-repeats 3 \
  --n-train 30 \
  --skip-combo \
  --no-resume \
  --output "$TMP_OUT/bakken"

echo "== Brazil well-blocked synthetic (2 repeats) =="
python3 src/run_brazil_well_blocked.py \
  --synthetic \
  --n-repeats 2 \
  --n-train 30 \
  --output "$TMP_OUT/brazil"

echo "Quick test passed. Outputs in outputs/tmp/ (gitignored except via outputs/tmp in .gitignore)"
