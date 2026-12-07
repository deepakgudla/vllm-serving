#!/usr/bin/env python3
"""Draw the README charts from the measurement files under results/.

    pip install matplotlib
    python scripts/make_charts.py                    # reads results/, writes docs/img/*.png

Inputs (the curated folders in the repo):
  results/quantization_comparison/{baseline-1.5b,awq-1.5b}/run*.json + engine_memory_and_kernel.txt
  results/quality_gsm8k/{baseline-1.5b,awq-1.5b}.json
  results/awq_kernel_fix/{before_awq_kernel,after_awq_marlin_kernel}.json
Every number in a chart comes from those files; nothing is typed in by hand.
"""
import argparse
import glob
import json
import os
import re
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated two-colour categorical pair (blue / orange) on a white surface.
FP16, AWQ, GENERIC = "#257de0", "#f47230", "#8a8a8a"
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
FOOT = "RTX 4060 Laptop GPU (8 GB), vLLM v0.10.1.1, concurrency 4, 128 output tokens"


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, colors=INK2, labelsize=9)
    ax.tick_params(axis="x", colors=INK, labelsize=9.5)


def title(ax, text, sub):
    ax.set_title(text, loc="left", fontsize=11, fontweight="bold", color=INK, pad=24)
    ax.text(0, 1.04, sub, transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")


def bars(ax, names, values, colors, fmt, dots=None):
    xs = range(len(names))
    ax.bar(xs, values, width=0.5, color=colors, edgecolor=SURFACE, linewidth=2, zorder=2)
    top = max(list(values) + [max(pts) for pts in (dots or [])])
    for i, (x, v) in enumerate(zip(xs, values)):
        anchor = max([v] + (list(dots[i]) if dots else []))  # keep the label clear of the run dots
        ax.text(x, anchor + top * 0.035, fmt(v), ha="center", va="bottom", fontsize=10, fontweight="bold",
                color=INK, zorder=4)
    if dots:
        for x, pts in zip(xs, dots):
            n = len(pts)
            off = [(-0.12 + 0.24 * i / max(n - 1, 1)) for i in range(n)] if n > 1 else [0]
            ax.scatter([x + o for o in off], pts, s=26, color=INK, edgecolor=SURFACE, linewidth=1.2, zorder=3)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(names)
    ax.set_ylim(0, top * 1.25)
    style(ax)


def footer(fig, extra=""):
    fig.text(0.01, 0.01, (FOOT + extra), fontsize=7.5, color=INK2)


def load_runs(folder):
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(folder, "run*.json")))]


def parse_engine(path):
    t = open(path, errors="ignore").read()
    g = lambda pat: re.search(pat, t)
    w = g(r"Model loading took ([\d.]+) GiB")
    k = g(r"GPU KV cache size: ([\d,]+) tokens")
    return (float(w.group(1)) if w else None, int(k.group(1).replace(",", "")) if k else None)


def fig_memory(res, out):
    base = os.path.join(res, "quantization_comparison")
    try:
        (w0, k0), (w1, k1) = (parse_engine(os.path.join(base, c, "engine_memory_and_kernel.txt"))
                              for c in ("baseline-1.5b", "awq-1.5b"))
        assert None not in (w0, k0, w1, k1)
    except (OSError, AssertionError):
        print("skip memory chart: engine_memory_and_kernel.txt missing or unparsable")
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.9), facecolor=SURFACE)
    bars(axes[0], ["FP16", "AWQ (Marlin)"], [w0, w1], [FP16, AWQ], lambda v: f"{v:.2f} GiB")
    title(axes[0], "Weights in GPU memory", f"lower is better  |  {100*(1-w1/w0):.0f}% smaller")
    bars(axes[1], ["FP16", "AWQ (Marlin)"], [k0 / 1000, k1 / 1000], [FP16, AWQ], lambda v: f"{v:.0f}K tokens")
    title(axes[1], "KV-cache capacity", f"higher is better  |  {100*(k1/k0-1):+.0f}% more room for concurrent requests")
    fig.suptitle("Qwen2.5-1.5B-Instruct: what AWQ saves", x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    footer(fig, "  |  from the engine's own log lines")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(os.path.join(out, "fig_memory.png"), dpi=200, facecolor=SURFACE)


def fig_speed(res, out):
    base = os.path.join(res, "quantization_comparison")
    runs = {c: load_runs(os.path.join(base, c)) for c in ("baseline-1.5b", "awq-1.5b")}
    if not all(runs.values()):
        print("skip speed chart: no run*.json found")
        return
    metrics = [("itl_p50_ms", "Inter-token latency (p50)", "lower is better", lambda v: f"{v:.1f} ms"),
               ("e2e_p50_s", "End-to-end latency (p50)", "lower is better", lambda v: f"{v:.2f} s"),
               ("throughput_tokens_per_s", "Throughput", "higher is better; runs overlap, no reliable difference", lambda v: f"{v:.0f} tok/s")]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), facecolor=SURFACE)
    for ax, (key, name, sub, fmt) in zip(axes, metrics):
        pts = [[r[key] for r in runs[c]] for c in ("baseline-1.5b", "awq-1.5b")]
        bars(ax, ["FP16", "AWQ (Marlin)"], [statistics.median(p) for p in pts], [FP16, AWQ], fmt, dots=pts)
        title(ax, name, sub)
    fig.suptitle("Qwen2.5-1.5B-Instruct: speed (bars = median, dots = individual runs)", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    footer(fig, f"  |  {len(runs['awq-1.5b'])} runs each; laptop GPU clocks throttled during runs")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(os.path.join(out, "fig_speed.png"), dpi=200, facecolor=SURFACE)


def fig_accuracy(res, out):
    d = os.path.join(res, "quality_gsm8k")
    try:
        a, b = (json.load(open(os.path.join(d, f"{c}.json"))) for c in ("baseline-1.5b", "awq-1.5b"))
    except OSError:
        print("skip accuracy chart: quality json missing")
        return
    fig, ax = plt.subplots(figsize=(5.6, 4.0), facecolor=SURFACE)
    vals = [a["accuracy"] * 100, b["accuracy"] * 100]
    ax.bar([0, 1], vals, width=0.5, color=[FP16, AWQ], edgecolor=SURFACE, linewidth=2, zorder=2)
    for x, r in zip((0, 1), (a, b)):
        lo, hi = r["ci95"][0] * 100, r["ci95"][1] * 100
        ax.plot([x, x], [lo, hi], color=INK, linewidth=1.6, zorder=3)
        for y in (lo, hi):
            ax.plot([x - 0.07, x + 0.07], [y, y], color=INK, linewidth=1.6, zorder=3)
        ax.text(x + 0.3, r["accuracy"] * 100, f"{r['accuracy']*100:.1f}%\n({r['correct']}/{r['n']})", fontsize=9.5,
                fontweight="bold", color=INK, va="center", ha="left")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["FP16", "AWQ (Marlin)"])
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.5, 1.9)
    ax.set_ylabel("correct answers (%)", fontsize=9, color=INK2)
    style(ax)
    title(ax, "GSM8K accuracy, first 200 test questions",
          f"whiskers = 95% interval  |  difference {vals[1]-vals[0]:+.1f} points, not conclusive at n={a['n']}")
    fig.text(0.01, 0.01, "Qwen2.5-1.5B-Instruct, greedy decoding (temperature 0), identical prompts", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(out, "fig_accuracy.png"), dpi=200, facecolor=SURFACE)


def fig_kernel(res, out):
    d = os.path.join(res, "awq_kernel_fix")
    try:
        before = json.load(open(os.path.join(d, "before_awq_kernel.json")))
        after = json.load(open(os.path.join(d, "after_awq_marlin_kernel.json")))
    except OSError:
        print("skip kernel chart: awq_kernel_fix json missing")
        return
    names = ["awq\n(generic kernel)", "awq_marlin\n(Marlin kernel)"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2), facecolor=SURFACE)
    bars(axes[0], names, [before["itl_p50_ms"], after["itl_p50_ms"]], [GENERIC, AWQ], lambda v: f"{v:.1f} ms")
    title(axes[0], "Inter-token latency (p50)", f"lower is better  |  {before['itl_p50_ms']/after['itl_p50_ms']:.1f}x faster")
    t0, t1 = before["throughput_tokens_per_s"], after["throughput_tokens_per_s"]
    bars(axes[1], names, [t0, t1], [GENERIC, AWQ], lambda v: f"{v:.1f} tok/s")
    title(axes[1], "Throughput", f"higher is better  |  {t1/t0:.1f}x")
    fig.suptitle("One flag, about 5x: AWQ kernel choice (Qwen2.5-3B-Instruct-AWQ)", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 0.01, f"{FOOT}  |  request counts differed ({before['requests']} vs {after['requests']}), so the ratio is approximate",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(os.path.join(out, "fig_kernel_fix.png"), dpi=200, facecolor=SURFACE)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="docs/img")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in (fig_memory, fig_speed, fig_accuracy, fig_kernel):
        f(a.results, a.out)
    print("charts written to", a.out)


if __name__ == "__main__":
    main()