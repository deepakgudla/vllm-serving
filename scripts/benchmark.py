#!/usr/bin/env python3
"""Streaming load test: TTFT, inter-token latency, E2E latency, throughput and
(optionally) cost per million output tokens. Can act as an SLO gate in CI."""
import argparse
import asyncio
import json
import sys
import time

from openai import AsyncOpenAI

PROMPTS = [
    "Explain how a KV cache speeds up transformer inference.",
    "Describe the difference between prefill and decode in LLM serving.",
    "Write a short story about Badminton .",
]


def pct(values, q):
    if not values:
        return float("nan")
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q / 100 * (len(s) - 1))))]


async def one_request(client, model, prompt, max_tokens, sem):
    async with sem:
        t0 = time.perf_counter()
        first = None
        last = None
        itls = []
        out_tokens = 0
        stream = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )
        async for chunk in stream:
            now = time.perf_counter()
            if chunk.choices and chunk.choices[0].delta.content:
                if first is None:
                    first = now
                else:
                    itls.append(now - last)
                last = now
            if chunk.usage:
                out_tokens = chunk.usage.completion_tokens
        end = time.perf_counter()
        return {
            "ttft": (first - t0) if first else None,
            "itls": itls,
            "e2e": end - t0,
            "out_tokens": out_tokens,
        }


async def run(args):
    client = AsyncOpenAI(base_url=args.base_url, api_key="not-needed", timeout=600)
    sem = asyncio.Semaphore(args.concurrency)

    # Warm-up so CUDA graph capture and caches don't pollute the numbers.
    await one_request(client, args.model, PROMPTS[0], 16, asyncio.Semaphore(1))

    start = time.perf_counter()
    results = await asyncio.gather(
        *[
            one_request(client, args.model, PROMPTS[i % len(PROMPTS)], args.max_tokens, sem)
            for i in range(args.requests)
        ]
    )
    wall = time.perf_counter() - start

    ttfts = [r["ttft"] for r in results if r["ttft"] is not None]
    itls = [x for r in results for x in r["itls"]]
    e2es = [r["e2e"] for r in results]
    total_tokens = sum(r["out_tokens"] for r in results)
    throughput = total_tokens / wall

    summary = {
        "requests": args.requests,
        "concurrency": args.concurrency,
        "wall_seconds": round(wall, 2),
        "output_tokens": total_tokens,
        "throughput_tokens_per_s": round(throughput, 1),
        "ttft_p50_s": round(pct(ttfts, 50), 4),
        "ttft_p95_s": round(pct(ttfts, 95), 4),
        "itl_p50_ms": round(pct(itls, 50) * 1000, 2),
        "itl_p95_ms": round(pct(itls, 95) * 1000, 2),
        "e2e_p50_s": round(pct(e2es, 50), 3),
        "e2e_p95_s": round(pct(e2es, 95), 3),
    }
    if args.gpu_hourly_usd:
        summary["usd_per_million_output_tokens"] = round(
            args.gpu_hourly_usd / (throughput * 3600) * 1e6, 3
        )
    return summary


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", default="chat-model")
    p.add_argument("--requests", type=int, default=32)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--gpu-hourly-usd", type=float, default=0.0, help="GPU price per hour, for cost per token")
    p.add_argument("--max-p95-ttft", type=float, default=0.0, help="SLO gate in seconds; 0 disables")
    p.add_argument("--out", default="benchmark.json")
    args = p.parse_args()

    summary = asyncio.run(run(args))
    print(json.dumps(summary, indent=2))
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    if args.max_p95_ttft and summary["ttft_p95_s"] > args.max_p95_ttft:
        print(f"SLO FAILED: p95 TTFT {summary['ttft_p95_s']}s > {args.max_p95_ttft}s")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
