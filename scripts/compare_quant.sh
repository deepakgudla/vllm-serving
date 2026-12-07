#!/usr/bin/env bash
# Runs the baseline-vs-AWQ comparison under identical conditions.
# For each config: start the server, record the model-load memory lines,
# run the benchmark N times with the same flags (with a cool-down between runs),
# sample GPU clocks/temperature/power, then stop the server.
# Finally prints a summary table.
#
# Usage (from the project root, in WSL):  bash scripts/compare_quant.sh
# Tunables via env vars: RUNS=3 REQUESTS=64 CONC=4 MAXTOK=128 COOLDOWN=30
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

RUNS="${RUNS:-3}"; REQUESTS="${REQUESTS:-64}"; CONC="${CONC:-4}"
MAXTOK="${MAXTOK:-128}"; COOLDOWN="${COOLDOWN:-30}"
CONFIGS=(baseline-1.5b awq-1.5b)
OUT="results/compare_$(date +%Y%m%d_%H%M%S)"
PY=".venv/bin/python"

NVSMI="$(command -v nvidia-smi || true)"
if [[ -z "$NVSMI" && -x /usr/lib/wsl/lib/nvidia-smi ]]; then NVSMI=/usr/lib/wsl/lib/nvidia-smi; fi
[[ -n "$NVSMI" ]] || { echo "nvidia-smi not found"; exit 1; }

DOCKER=(docker)
if ! docker info >/dev/null 2>&1; then DOCKER=(sudo -E docker); fi

[[ -x "$PY" ]] || { echo "Run ./start.sh once first so .venv exists."; exit 1; }
mkdir -p "$OUT"
echo "Results folder: $OUT"
MON=""
trap '[[ -n "$MON" ]] && kill "$MON" 2>/dev/null || true' EXIT

for cfg in "${CONFIGS[@]}"; do
  d="$OUT/$cfg"; mkdir -p "$d"
  echo "=== $cfg: starting server ==="
  ./start.sh --down --log-file "$d/down_before.log" >/dev/null 2>&1 || true
  ./start.sh --env-file "env/$cfg.env" --skip-tests --skip-benchmark \
             --log-file "$d/start.log"

  # What the engine says about weights, KV cache and the kernel it picked.
  "${DOCKER[@]}" logs vllm-server 2>&1 \
    | grep -E "Model loading took|GPU KV cache size|Maximum concurrency|Available KV cache memory|awq|marlin|quantization=" \
    > "$d/engine_memory_and_kernel.txt" || true
  "$NVSMI" --query-gpu=memory.used,memory.total --format=csv,noheader > "$d/vram_after_load.txt"

  "$NVSMI" --query-gpu=timestamp,utilization.gpu,clocks.sm,clocks.max.sm,power.draw,temperature.gpu,memory.used \
    --format=csv -l 1 > "$d/gpu.csv" &
  MON=$!

  for i in $(seq 1 "$RUNS"); do
    echo "=== $cfg: benchmark run $i/$RUNS ==="
    "$PY" scripts/benchmark.py --model chat-model --requests "$REQUESTS" \
      --concurrency "$CONC" --max-tokens "$MAXTOK" --out "$d/run$i.json" | tee -a "$d/bench.log"
    if [[ $i -lt $RUNS ]]; then sleep "$COOLDOWN"; fi
  done

  kill "$MON" 2>/dev/null || true; MON=""
  ./start.sh --down --log-file "$d/down_after.log" >/dev/null 2>&1 || true
  sleep 15
done

"$PY" scripts/summarize.py "$OUT" | tee "$OUT/summary.txt"
echo "Saved: $OUT/summary.txt"