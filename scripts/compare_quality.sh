#!/usr/bin/env bash
# Accuracy comparison (GSM8K, greedy decoding) between the FP16 baseline and the AWQ model.
# Usage (project root, in WSL):  bash scripts/compare_quality.sh
# Tunables: N=200 (questions; use 500 for tighter bounds)
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

N="${N:-200}"
PY=".venv/bin/python"
OUT="results/quality_$(date +%Y%m%d_%H%M%S)"
[[ -x "$PY" ]] || { echo "Run ./start.sh once first so .venv exists."; exit 1; }
"$PY" -m pip install --quiet datasets
mkdir -p "$OUT"
echo "Results folder: $OUT"

for cfg in baseline-1.5b awq-1.5b; do
  echo "=== $cfg: starting server ==="
  bash ./start.sh --down --log-file "$OUT/${cfg}_down_before.log" >/dev/null 2>&1 || true
  bash ./start.sh --env-file "env/$cfg.env" --skip-tests --skip-benchmark --log-file "$OUT/${cfg}_start.log"
  "$PY" scripts/quality_check.py run --n "$N" --label "$cfg" --out "$OUT/$cfg.json" | tee -a "$OUT/summary.txt"
  bash ./start.sh --down --log-file "$OUT/${cfg}_down_after.log" >/dev/null 2>&1 || true
  sleep 10
done

echo | tee -a "$OUT/summary.txt"
"$PY" scripts/quality_check.py compare "$OUT/baseline-1.5b.json" "$OUT/awq-1.5b.json" | tee -a "$OUT/summary.txt"
echo "Saved: $OUT/summary.txt"