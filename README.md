# vLLM Serving and Release Pipeline

Serves an open LLM on vLLM behind an OpenAI-compatible API, packaged as a container,
deployed to Kubernetes on GPU nodes, and released through a gated pipeline.

```
GitHub Actions: validate -> build -> canary -> promote
  validate : pinned revision + safetensors-only weight check
  build    : docker build, Trivy scan, SBOM, push
  canary   : deploy vllm-canary, run smoke tests + benchmark SLO gate; delete canary on failure
  promote  : swap stable, smoke test, `kubectl rollout undo` on failure
```

**Status: this code has not been run on a GPU yet.**  
**Github Actions is not tested yet**

## Layout

| Path | Purpose |
| --- | --- |
| `Dockerfile`, `serve/start.sh` | Pinned vLLM image; env-driven server flags (tool calling, safetensors-only load) |
| `scripts/check_weights.py` | Release gate: commit-SHA pin, no pickle weights, safetensors present |
| `scripts/smoke_test.py` | Chat, token usage, streaming usage, tool calling, structured output |
| `scripts/benchmark.py` | TTFT, inter-token latency, E2E, throughput, cost per 1M tokens, SLO gate |
| `k8s/` | PVC + Deployment template (weight pre-staging init container), stable and canary Services |
| `terraform/main.tf` | VPC + EKS cluster with a GPU node group |
| `.github/workflows/release.yml` | The release pipeline |

## One-command launcher: `start.sh`

`start.sh` in the project root checks for the tools it needs, installs any that are missing, builds the
image, starts the server, waits until it is healthy, runs the smoke tests and the benchmark, and logs
everything to `logs/<name>`. (`serve/start.sh` is a different file: the container entrypoint.)

Run it on Linux or inside WSL2 (Ubuntu). In WSL2 you must also have the NVIDIA driver installed on Windows.

```bash
chmod +x start.sh
./start.sh --dry-run                      # preview every step, change nothing
./start.sh                                # 3B AWQ model on this machine
./start.sh --env-file env/awq-1.5b.env --skip-tests --log-file logs/awq/run1.log
./start.sh --down                         # stop the container
```

| Tool | When it is needed | If missing |
| --- | --- | --- |
| curl, unzip, python3 + venv, gnupg | Always | Installed with apt (needs sudo) |
| Docker | Local mode, or `--push` | Installed with Docker's official script; `sudo docker` is used until you re-login |
| NVIDIA Container Toolkit | Local mode | Installed from NVIDIA's apt repo only if containers cannot see the GPU |
| Python venv + packages | Always | Created in `.venv` from `scripts/requirements.txt` |
| kubectl, helm | `--mode k8s` | Latest stable downloaded to `~/.local/bin`; kubectl is checksum-verified |
| terraform, AWS CLI | Only with `--create-cluster --yes` | Latest stable downloaded to `~/.local/bin`; terraform is checksum-verified |

Logs: the main log is `logs/start_<timestamp>.log` (or your `--log-file`), with a `logs/latest.log` link.
The container's own output goes to `logs/container_<timestamp>.log`.

Kubernetes mode deploys to a cluster you already have, or creates one with `--create-cluster --yes`
(which bills for GPU nodes until you `terraform destroy`):

```bash
./start.sh --mode k8s --image ghcr.io/<you>/vllm-server:<tag> --push --env-file env/tools-3b-awq.env
./start.sh --mode k8s --track canary --image ghcr.io/<you>/vllm-server:<tag>
```

The installer paths were not exercised during development (the build sandbox could not reach the
download sites); only `--dry-run` and the error handling were tested. Expect to fix small issues on a
first real run, and read the log: every command is printed before it runs.

## 1. Run it on a laptop GPU (RTX 4060, 8 GB, Windows)

vLLM does not run natively on Windows, so use WSL2 + Docker Desktop. Your Windows NVIDIA driver is
shared with WSL2; you do not install a separate Linux driver.

One-time setup:

1. Admin PowerShell: `wsl --install`, then reboot.
2. Install Docker Desktop and turn on the WSL2 backend.
3. Check the GPU is visible in containers: `docker run --rm --gpus all ubuntu nvidia-smi`

Build and serve (PowerShell, from the project folder). Pick a config from `env/`:

```powershell
docker build -t vllm-server .
docker run --rm --gpus all -p 8000:8000 --shm-size=2g -v hf-cache:/cache --env-file env/tools-3b-awq.env vllm-server
```

In a second terminal:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r scripts/requirements.txt
python scripts/smoke_test.py
python scripts/benchmark.py --concurrency 4 --requests 16 --max-tokens 128 --out result.json
```

| Env file | Model | Use it for |
| --- | --- | --- |
| `baseline-1.5b.env` | Qwen2.5-1.5B-Instruct (BF16) | Quantization baseline |
| `awq-1.5b.env` | Qwen2.5-1.5B-Instruct-AWQ | Quantized side of the comparison |
| `tools-3b-awq.env` | Qwen2.5-3B-Instruct-AWQ | Default; smoke test with tool calling (1.5B is too weak for it) |
| `stretch-7b-awq.env` | Qwen2.5-7B-Instruct-AWQ | Tight fit at 2K context; close GPU-heavy apps first |

Quantization comparison on your laptop: run `baseline-1.5b.env` and `awq-1.5b.env` one after the
other, benchmark each with the same flags, and keep both JSON files. Also compare answer quality on a
fixed set of prompts. State the hardware (RTX 4060 Laptop 8 GB) whenever you quote the numbers.


## 1b. Try it locally on a larger GPU (~24 GB)

```bash
docker build -t vllm-server .
docker run --gpus all -p 8000:8000 -v $HOME/.cache/huggingface:/cache \
  -e MODEL=Qwen/Qwen2.5-7B-Instruct --ipc=host vllm-server

pip install -r scripts/requirements.txt
python scripts/smoke_test.py
python scripts/benchmark.py --concurrency 8 --requests 32 --gpu-hourly-usd 1.0
```

## 2. Compare quantization (this gives you the resume numbers)

Run the benchmark against each configuration and keep the JSON outputs:

```bash
# baseline
docker run ... -e MODEL=Qwen/Qwen2.5-7B-Instruct vllm-server
python scripts/benchmark.py --out baseline.json --gpu-hourly-usd <your price>

# AWQ
docker run ... -e MODEL=Qwen/Qwen2.5-7B-Instruct-AWQ -e QUANTIZATION=awq vllm-server
python scripts/benchmark.py --out awq.json --gpu-hourly-usd <your price>
```

Also run a small quality check (even 50 prompts) so you can say what quantization cost in accuracy.

## 3. Deploy to AWS

```bash
cd terraform && terraform init && terraform apply     # GPU nodes bill hourly; run `terraform destroy` when done
aws eks update-kubeconfig --name vllm-demo --region ap-south-1

# One-time cluster add-ons
helm repo add nvdp https://nvidia.github.io/k8s-device-plugin
helm install nvdp nvdp/nvidia-device-plugin -n nvidia-device-plugin --create-namespace
aws eks create-addon --cluster-name vllm-demo --addon-name aws-ebs-csi-driver   # needs an IAM role for PVCs
kubectl apply -f k8s/services.yaml
```

Pipeline secrets/settings: `AWS_ROLE_ARN` (OIDC role that can use the cluster), a `production`
GitHub environment (add reviewers for manual approval). If the GHCR image is private, create a
`ghcr-pull` image pull secret in the cluster.

## 4. Release a model

Actions > model-release > Run workflow, with a model id and a pinned commit SHA from the model's
Hugging Face page. Rollback is automatic: a failed canary is deleted, a failed promotion runs
`kubectl rollout undo`.

## Notes and limits

- `TOOL_PARSER=hermes` fits Qwen2.5. Other model families need a different `--tool-call-parser`
  (and `REASONING_PARSER` for reasoning models); check the vLLM docs for your model.
- The canary is a separate Service you test directly, not a weighted traffic split. A real split
  needs an ingress or gateway layer.
- Promotion uses `Recreate` because each replica holds a whole GPU, so there is a short outage.
  With spare GPUs, switch to `RollingUpdate` with `maxSurge: 1`.
- For multi-GPU models, set `TP_SIZE` and request the matching `nvidia.com/gpu` count in the template.
- Bump `VLLM_VERSION` in the Dockerfile deliberately and confirm its CUDA version works with your
  node driver.
