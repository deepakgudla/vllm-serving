# Quantized LLM Serving and Evaluation with vLLM

Serves Qwen2.5 models with [vLLM](https://github.com/vllm-project/vllm) in Docker behind an
OpenAI-compatible API on a single consumer GPU, and measures what quantization (AWQ) buys and costs:
memory, latency, throughput and accuracy.

Everything below was measured on one machine: **RTX 4060 Laptop GPU (8 GB), WSL2 + Docker Desktop,
vLLM v0.10.1.1**. Results are specific to that hardware and these small models.

> **Two findings worth your time**
>
> - **A flag cost 5x.** vLLM's log said the 3B AWQ model could run the fast `awq_marlin` kernel, but
>   passing `--quantization awq` explicitly forced the generic one. Fixing it took inter-token latency
>   from 102.5 ms to 18.4 ms and throughput from 33.7 to 167.8 tok/s at concurrency 4 (different
>   request counts — treat the ratio as approximate). → [details](#1-a-configuration-mistake-worth-5x-awq-vs-awq_marlin)
>
> - **AWQ's accuracy cost is real but not pinned down.** 71.0% → 64.5% on 200 GSM8K questions, a
>   6.5-point gap whose 95% interval runs from roughly zero to 13 points (McNemar exact p = 0.079).
>   Cheaper in memory, faster at p50, and the accuracy question needs N ≈ 500 to settle.
>   → [details](#2-accuracy-cost-gsm8k)

![Effect of the AWQ kernel choice](docs/img/fig_kernel_fix.png)

## Results

### 1. A configuration mistake worth 5x: `awq` vs `awq_marlin`

With Qwen2.5-3B-Instruct-AWQ at concurrency 4, setting `--quantization awq` made vLLM use its generic
AWQ kernel, even though its log said the model could run `awq_marlin`. Switching fixed it:

| Setting | Inter-token latency p50 | Throughput |
| --- | --- | --- |
| `--quantization awq` (generic kernel) | 102.5 ms | 33.7 tok/s |
| `--quantization awq_marlin` | 18.4 ms | 167.8 tok/s |

The two runs used different request counts (16 and 64) at the same concurrency and output length, so
treat the ratio (about 5x) as approximate. Found by reading the engine log: it printed the kernel it
was about to use, and it wasn't the one the log had recommended. Raw data:
[`results/awq_kernel_fix/`](results/awq_kernel_fix/).

### 2. Accuracy cost: GSM8K

First 200 questions of the GSM8K test set, greedy decoding (temperature 0), identical prompts.

| Model | Correct | Accuracy | 95% interval |
| --- | --- | --- | --- |
| FP16 baseline | 142 / 200 | 71.0% | 64.4% to 76.8% |
| AWQ (Marlin) | 129 / 200 | 64.5% | 57.7% to 70.8% |
| **Difference (FP16 − AWQ)** | 13 / 200 | **6.5 pts** | **−0.2 to +13.2 pts** |

![GSM8K accuracy with 95% intervals](docs/img/fig_accuracy.png)

The difference is estimated from the paired outcomes: the baseline alone was right on 30 questions and
AWQ alone on 17, which gives a 6.5-point gap (McNemar exact p = 0.079). The interval on the
*difference* is the number that matters, and it includes zero — the data are compatible with no
accuracy cost through to about a 13-point cost. At n = 200 this is suggestive, not conclusive. If the
effect holds at its current size, N = 500 would narrow the interval to roughly 2.3 to 10.7 points and
settle the question; `N=500 bash scripts/compare_quality.sh` does that. (Interval is a Wald interval
computed from the discordant counts; see `scripts/quality_check.py`.)

Raw data: [`results/quality_gsm8k/`](results/quality_gsm8k/).

### 3. FP16 vs AWQ, Qwen2.5-1.5B-Instruct

Same flags for both: 64 requests, concurrency 4, 128 output tokens, 3 runs (medians shown),
`--dtype half`, `--max-model-len 4096`, `--gpu-memory-utilization 0.85`. AWQ ran with the
`awq_marlin` kernel.

| Metric | FP16 baseline | AWQ (Marlin) | Change |
| --- | --- | --- | --- |
| Weights in GPU memory | 2.89 GiB | 1.10 GiB | 62% smaller |
| KV-cache memory available | 3.73 GiB | 5.52 GiB | +48% |
| KV-cache capacity | 139,504 tokens | 206,640 tokens | +48% |
| Max concurrency at 4,096 tokens/request | 34.1x | 50.5x | +48% |
| Inter-token latency, p50 | 20.2 ms | 15.1 ms | 25% lower |
| End-to-end latency, p50 | 2.62 s | 1.90 s | 27% lower |
| Throughput | 171.6 tok/s (113 to 182) | 179.8 tok/s (169 to 212) | **No reliable difference** (ranges overlap) |
| `nvidia-smi` memory after load | 7217 MiB | 7055 MiB | About the same |

![Weights and KV-cache capacity, FP16 vs AWQ](docs/img/fig_memory.png)

![Latency and throughput, FP16 vs AWQ](docs/img/fig_speed.png)

Why `nvidia-smi` barely moves: vLLM reserves a fixed fraction of GPU memory (85% here) regardless of
model size. The saving shows up as smaller weights and more KV-cache room, which the engine log
reports ("Model loading took ...", "GPU KV cache size ...").

Raw data: [`results/quantization_comparison/`](results/quantization_comparison/).

### Caveats

- One laptop GPU that throttles under load: GPU clocks dropped to 33% of max during the baseline runs
  and 61% during AWQ runs, which makes throughput noisy. Medians and ranges are shown for this reason.
- Small models (1.5B and 3B). Results for larger models may differ.
- The benchmark repeats 4 prompts, and vLLM's prefix cache was on, so time-to-first-token is
  flattered and is deliberately not reported. Load is closed-loop (fixed concurrency), not a real
  arrival-rate test.
- Inter-token latency is measured from gaps between streamed chunks.
- Accuracy is GSM8K only, 200 questions. Nothing is claimed about tool calling or other tasks.
- "Model loading took" seconds in the logs include the first-time download and are not comparable.

## How it fits together

```mermaid
flowchart LR
  LAUNCH["start.sh<br/>launcher"]
  CLIENTS["Python clients<br/>smoke_test.py<br/>benchmark.py<br/>quality_check.py"]
  RES[("results/*.json")]
  subgraph DOCKER["Docker container (WSL2), --gpus all"]
    VLLM["vLLM server<br/>OpenAI-compatible API :8000"]
    CACHE[("hf-cache volume<br/>model weights")]
  end
  HF[("Hugging Face Hub<br/>Qwen2.5 models<br/>downloaded on first run")]
  GPU["RTX 4060 Laptop (8 GB)<br/>AWQ Marlin kernels"]
  LAUNCH -->|"docker build and run"| VLLM
  CLIENTS -->|"HTTP requests"| VLLM
  CLIENTS --> RES
  VLLM --- CACHE
  HF --> CACHE
  VLLM --> GPU
```

## What `start.sh` does

```mermaid
flowchart TD
  A["./start.sh --env-file env/X.env"] --> B{"Docker, NVIDIA toolkit<br/>and venv present?"}
  B -->|"no"| C["install missing tools"]
  B -->|"yes"| D["build image"]
  C --> D
  D --> E["start container with the env file"]
  E --> F{"GET /health"}
  F -->|"not ready"| W["wait, up to 30 min"]
  W --> F
  F -->|"container exited"| X["print last log lines, exit 1"]
  F -->|"healthy"| G["smoke_test.py"]
  G --> H["benchmark.py, writes results/*.json"]
  H --> I["server keeps running<br/>./start.sh --down stops it"]
```

## What has and has not been run

| Component | Status |
| --- | --- |
| Docker image, vLLM serving with OpenAI-compatible API (`Dockerfile`, `serve/start.sh`) | Run |
| One-command launcher, local mode (`start.sh`) | Run |
| Benchmark and FP16-vs-AWQ comparison (`scripts/benchmark.py`, `compare_quant.sh`, `summarize.py`) | Run |
| GSM8K accuracy comparison (`scripts/quality_check.py`, `compare_quality.sh`) | Run |
| Smoke tests: chat, token usage, tool calling, structured output (`scripts/smoke_test.py`) | Run |
| Weight gate (`scripts/check_weights.py`) | Not run; the server itself is started with `--load-format safetensors` |
| Kubernetes manifests (`k8s/`), launcher `--mode k8s` | **Untested design** (no GPU cluster available) |
| Terraform EKS cluster (`terraform/`) | **Untested design**, not validated or applied |
| GitHub Actions release pipeline (`.github/workflows/release.yml`) | **Untested design**, never run |

## Quick start (Linux or WSL2 with an NVIDIA GPU)

On Windows: install the NVIDIA driver on Windows, then WSL2 (`wsl --install`) and Docker Desktop
with the WSL2 backend. vLLM does not run natively on Windows.

```bash
chmod +x start.sh scripts/*.sh
./start.sh --dry-run                       # preview every step, change nothing
./start.sh                                 # 3B AWQ model: build, start, wait, smoke tests, benchmark
./start.sh --env-file env/awq-1.5b.env --skip-tests --log-file logs/awq/run1.log
./start.sh --down                          # stop the container
```

`start.sh` checks for the tools it needs and installs missing ones (Docker, the NVIDIA Container
Toolkit, a Python venv, and in k8s mode kubectl and helm). Every command is logged to
`logs/<name>` before it runs. The installer paths were only exercised on one machine, so read the
log if something fails. Note `serve/start.sh` is a different file: the container entrypoint.

Reproduce the numbers above (each takes 15 to 25 minutes; keep the laptop plugged in and close
GPU-heavy apps):

```bash
bash scripts/compare_quant.sh              # FP16 vs AWQ speed and memory, 3 runs each
bash scripts/compare_quality.sh            # GSM8K accuracy; N=500 bash scripts/compare_quality.sh for tighter bounds
pip install matplotlib && python scripts/make_charts.py   # redraw docs/img/*.png from results/
```

```mermaid
flowchart LR
  subgraph speed["compare_quant.sh, per config"]
    direction LR
    S1["start server"] --> B1["benchmark x3<br/>30 s cool-down, GPU sampling"] --> D1["stop server"]
  end
  subgraph acc["compare_quality.sh, per config"]
    direction LR
    S2["start server"] --> Q1["GSM8K, 200 questions<br/>temperature 0"] --> D2["stop server"]
  end
  speed --> SUM["summarize.py"]
  acc --> CMP["quality_check.py compare<br/>paired exact test"]
  SUM --> CH["make_charts.py"]
  CMP --> CH
  CH --> IMG["docs/img/*.png"]
```

## Model configs (`env/`)

| File | Model | Use |
| --- | --- | --- |
| `baseline-1.5b.env` | Qwen2.5-1.5B-Instruct, FP16 | Quantization baseline |
| `awq-1.5b.env` | Qwen2.5-1.5B-Instruct-AWQ (`awq_marlin`) | Quantized side of the comparison |
| `tools-3b-awq.env` | Qwen2.5-3B-Instruct-AWQ (`awq_marlin`) | Default; large enough to try tool calling |
| `stretch-7b-awq.env` | Qwen2.5-7B-Instruct-AWQ (`awq_marlin`) | Tight fit on 8 GB at 2K context |

Tool-call parser is `hermes` (right for Qwen2.5; other model families need a different
`--tool-call-parser`). Qwen3.8-27B does not fit in 8 GB.

## Layout

| Path | Purpose |
| --- | --- |
| `Dockerfile`, `serve/start.sh` | vLLM image and env-driven server flags (tool calling, safetensors-only load) |
| `start.sh` | Host-side launcher with tool checks, health wait, tests, benchmark and logging |
| `env/` | Model configurations |
| `scripts/benchmark.py` | Streaming load test: inter-token latency, E2E, throughput, optional cost per 1M tokens |
| `scripts/smoke_test.py` | Chat, token usage, streaming usage, tool calling, structured output |
| `scripts/quality_check.py`, `compare_quality.sh` | GSM8K accuracy run and paired comparison |
| `scripts/compare_quant.sh`, `summarize.py` | Repeated runs, GPU clock sampling and summary table |
| `scripts/make_charts.py` | Draws the charts in `docs/img/` from the files in `results/` |
| `scripts/check_weights.py` | Release gate: pinned commit SHA, safetensors only, no pickle weights |
| `docs/img/` | Chart images used in this README |
| `results/` | Curated measurement data behind the tables above |
| `k8s/`, `terraform/`, `.github/workflows/` | Untested designs (see status table) |

## Conclusions

On a single 8 GB consumer GPU, AWQ quantization is a clear win on memory and a modest win on latency,
but it is not free.

- **Memory is the headline.** AWQ cut Qwen2.5-1.5B-Instruct's weights from 2.89 GiB to 1.10 GiB (62%
  smaller), which translated almost directly into 48% more KV-cache room — enough to raise max
  concurrency at 4K context from 34.1x to 50.5x. That is the difference between a tight fit and a
  comfortable one on 8 GB.
- **Latency improved, throughput did not.** Inter-token latency fell 25% (20.2 → 15.1 ms p50) and
  end-to-end latency 27% (2.62 → 1.90 s p50). Throughput ranges overlapped (171.6 vs 179.8 tok/s), so
  no reliable throughput gain is claimed — consistent with the GPU being the bottleneck at this
  concurrency, and with laptop throttling.
- **Accuracy paid for it.** GSM8K dropped 6.5 points (71.0% → 64.5%, n = 200), with an interval on the
  difference of −0.2 to +13.2 points. That is suggestive of a real cost rather than conclusive; N = 500
  is needed before treating the number as settled.
- **Configuration matters as much as the quantization format.** Forcing `--quantization awq` instead
  of letting vLLM pick `awq_marlin` cost roughly 5x in both latency and throughput on the 3B model —
  the engine log said so, and the benchmark confirmed it. Reading the log is not optional.
- **Measure the right things.** `nvidia-smi` memory barely moved between FP16 and AWQ because vLLM
  pre-allocates a fixed fraction of the GPU; the real saving shows up in the engine's own weight and
  KV-cache figures. Similarly, speed and accuracy have to be measured together: here AWQ was faster at
  p50 and lost accuracy, which a speed-only benchmark would have hidden.

Overall, for this class of model and hardware, AWQ is the right default when memory headroom or
latency matters more than a few points of task accuracy — and `awq_marlin` should be selected
explicitly rather than assumed. The caveats above (one throttling laptop GPU, small models, 200 GSM8K
questions, prefix-cache-on closed-loop load) bound how far these numbers should be generalized.