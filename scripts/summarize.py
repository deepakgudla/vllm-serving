#!/usr/bin/env python3
"""Summarize a results/compare_* folder: medians across runs, run-to-run spread,
engine memory lines, VRAM after load, and GPU throttling hints."""
import csv
import glob
import json
import os
import re
import statistics
import sys

METRICS = [
    ("throughput_tokens_per_s", "throughput (tok/s)"),
    ("itl_p50_ms", "ITL p50 (ms)"),
    ("itl_p95_ms", "ITL p95 (ms)"),
    ("e2e_p50_s", "E2E p50 (s)"),
    ("e2e_p95_s", "E2E p95 (s)"),
    ("ttft_p50_s", "TTFT p50 (s)  [prefix-cache flattered]"),
]


def nums(s):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", s)]


def load_runs(d):
    runs = []
    for p in sorted(glob.glob(os.path.join(d, "run*.json"))):
        with open(p) as f:
            runs.append(json.load(f))
    return runs


def gpu_hints(path):
    if not os.path.exists(path):
        return "no gpu.csv"
    util, clk, clkmax, temp, power = [], [], [], [], []
    with open(path) as f:
        rows = list(csv.reader(f))[1:]
    for r in rows:
        if len(r) < 7:
            continue
        u, c, cm, p, t = (nums(r[1]), nums(r[2]), nums(r[3]), nums(r[4]), nums(r[5]))
        if u and c and cm and t and p and u[0] >= 50:  # only while the GPU is busy
            util.append(u[0]); clk.append(c[0]); clkmax.append(cm[0]); temp.append(t[0]); power.append(p[0])
    if not util:
        return "no busy samples"
    ratio = min(c / m for c, m in zip(clk, clkmax))
    return (f"busy samples={len(util)}  max temp={max(temp):.0f}C  max power={max(power):.0f}W  "
            f"lowest SM clock={min(clk):.0f} MHz ({ratio:.0%} of max)")


def main(root):
    cfgs = [d for d in sorted(glob.glob(os.path.join(root, "*"))) if os.path.isdir(d)]
    table = {}
    for d in cfgs:
        name = os.path.basename(d)
        runs = load_runs(d)
        if not runs:
            continue
        table[name] = runs
        print(f"\n=== {name}  ({len(runs)} runs) ===")
        for key, label in METRICS:
            vals = [r[key] for r in runs]
            print(f"  {label:<42} median {statistics.median(vals):>9.3f}   min {min(vals):>9.3f}   max {max(vals):>9.3f}")
        vram = os.path.join(d, "vram_after_load.txt")
        if os.path.exists(vram):
            print("  nvidia-smi VRAM after load:", open(vram).read().strip())
        mem = os.path.join(d, "engine_memory_and_kernel.txt")
        if os.path.exists(mem):
            print("  engine lines:")
            for line in open(mem):
                m = re.search(r"(Model loading took.*|GPU KV cache size.*|Maximum concurrency.*|Available KV cache memory.*|.*awq_marlin.*|.*kernel.*)", line)
                if m:
                    print("    ", m.group(1).strip()[:160])
        print("  GPU while busy:", gpu_hints(os.path.join(d, "gpu.csv")))

    base = next((k for k in table if k.startswith("baseline")), None)
    quant = next((k for k in table if k.startswith("awq")), None)
    if base and quant:
        print(f"\n=== {quant} relative to {base} (median {quant} / median {base}) ===")
        print("  >1.00x is higher; for throughput higher is better, for latency lower is better")
        for key, label in METRICS[:5]:
            mb = statistics.median(r[key] for r in table[base])
            mq = statistics.median(r[key] for r in table[quant])
            print(f"  {label:<24} {mq / mb:.2f}x")
    print("\nNote: nvidia-smi VRAM is similar for both configs because vLLM reserves a fixed "
          "fraction of GPU memory. Use the 'Model loading took' and 'GPU KV cache size' lines "
          "to show what quantization actually saved.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: summarize.py <results/compare_...>")
    main(sys.argv[1])