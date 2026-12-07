#!/usr/bin/env python3
"""Accuracy check for a running vLLM server on GSM8K (grade-school math, auto-gradable).

Run mode:      python scripts/quality_check.py run --n 200 --out results/quality_baseline.json
Compare mode:  python scripts/quality_check.py compare results/quality_baseline.json results/quality_awq.json

Greedy decoding (temperature 0), same questions in the same order for every model.
Compare mode reports accuracy with 95% Wilson intervals and a paired test (exact
McNemar) on the questions where the two models disagree.
"""
import argparse
import asyncio
import json
import math
import re
import sys

PROMPT = (
    "Solve the following math problem. Think step by step, then finish with a final "
    "line of exactly this form: 'Answer: <number>' (digits only, no units).\n\n{q}"
)
NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"


def to_float(s):
    try:
        return float(s.replace("$", "").replace(",", ""))
    except ValueError:
        return None


def gold_answer(ans):
    return to_float(ans.split("####")[-1].strip())


def model_answer(text):
    m = re.findall(r"Answer:\s*(" + NUM + ")", text)
    if m:
        return to_float(m[-1])
    nums = re.findall(NUM, text)  # fall back to the last number in the reply
    return to_float(nums[-1]) if nums else None


def load_questions(args):
    if args.data_file:
        rows = [json.loads(line) for line in open(args.data_file) if line.strip()]
    else:
        from datasets import load_dataset  # imported here so compare mode needs no extra packages
        rows = list(load_dataset("openai/gsm8k", "main", split="test"))
    return rows[: args.n]


async def ask(client, model, q, max_tokens, sem):
    async with sem:
        r = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": PROMPT.format(q=q)}],
            temperature=0,
            max_tokens=max_tokens,
        )
        return r.choices[0].message.content or "", r.choices[0].finish_reason


async def run(args):
    from openai import AsyncOpenAI
    rows = load_questions(args)
    client = AsyncOpenAI(base_url=args.base_url, api_key="not-needed", timeout=900)
    sem = asyncio.Semaphore(args.concurrency)
    replies = await asyncio.gather(*[ask(client, args.model, r["question"], args.max_tokens, sem) for r in rows])

    results = []
    for r, (text, finish) in zip(rows, replies):
        gold, pred = gold_answer(r["answer"]), model_answer(text)
        ok = pred is not None and gold is not None and abs(pred - gold) < 1e-6
        results.append({"correct": ok, "gold": gold, "pred": pred, "truncated": finish == "length"})
    n = len(results)
    correct = sum(x["correct"] for x in results)
    lo, hi = wilson(correct, n)
    out = {
        "model": args.model, "label": args.label or args.model, "n": n, "correct": correct,
        "accuracy": correct / n, "ci95": [lo, hi],
        "no_answer": sum(x["pred"] is None for x in results),
        "truncated": sum(x["truncated"] for x in results),
        "results": results,
    }
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"{out['label']}: {correct}/{n} correct = {out['accuracy']:.1%} "
          f"(95% CI {lo:.1%} to {hi:.1%}); no answer: {out['no_answer']}, cut off by max_tokens: {out['truncated']}")


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(b, c):
    """Two-sided exact p-value for b vs c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(args):
    a, b = (json.load(open(p)) for p in (args.a, args.b))
    if a["n"] != b["n"]:
        sys.exit(f"Different question counts ({a['n']} vs {b['n']}); rerun both with the same --n.")
    for x in (a, b):
        lo, hi = x["ci95"]
        print(f"{x['label']:<28} {x['correct']:>4}/{x['n']}  {x['accuracy']:.1%}  (95% CI {lo:.1%} to {hi:.1%})"
              f"   no answer: {x['no_answer']}, truncated: {x['truncated']}")
    only_a = sum(ra["correct"] and not rb["correct"] for ra, rb in zip(a["results"], b["results"]))
    only_b = sum(rb["correct"] and not ra["correct"] for ra, rb in zip(a["results"], b["results"]))
    p = mcnemar_exact(only_a, only_b)
    diff = (b["accuracy"] - a["accuracy"]) * 100
    print(f"\nDifference ({b['label']} minus {a['label']}): {diff:+.1f} percentage points")
    print(f"Questions only {a['label']} got right: {only_a};  only {b['label']} got right: {only_b}")
    print(f"Paired exact test p-value: {p:.3f}  "
          f"({'no statistically detectable difference' if p >= 0.05 else 'difference is statistically detectable'})")
    width = max(x["ci95"][1] - x["ci95"][0] for x in (a, b))
    print(f"With n={a['n']}, each accuracy is uncertain by roughly +/-{width*50:.0f} points; "
          "only large drops are detectable. Use --n 500 or more for tighter bounds.")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--base-url", default="http://localhost:8000/v1")
    r.add_argument("--model", default="chat-model")
    r.add_argument("--label", default="")
    r.add_argument("--n", type=int, default=200)
    r.add_argument("--concurrency", type=int, default=4)
    r.add_argument("--max-tokens", type=int, default=768)
    r.add_argument("--data-file", default="", help="local jsonl with question/answer fields (for testing)")
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a"); c.add_argument("b")
    args = p.parse_args()
    if args.cmd == "run":
        asyncio.run(run(args))
    else:
        compare(args)


if __name__ == "__main__":
    main()