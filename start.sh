#!/usr/bin/env bash
# =============================================================================
# start.sh - one-command bootstrap, run, test and benchmark for the vLLM project
#
# This is the HOST-side launcher. (serve/start.sh is the container entrypoint.)
# Run it on Linux or inside WSL2 (Ubuntu). It will:
#   1. check for required tools and install any that are missing, using the
#      latest stable release (docker, NVIDIA container toolkit, python venv;
#      in k8s mode also kubectl and helm; terraform and the AWS CLI only when
#      --create-cluster is used)
#   2. build the image, start the server, wait until it is healthy, then run
#      the smoke tests and the benchmark
# Everything is logged to <log-dir>/<log-name> and echoed to the terminal.
#
# Run  ./start.sh --help  for options, or  ./start.sh --dry-run  to preview.
# =============================================================================
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ----------------------------- defaults --------------------------------------
MODE="local"                       # local (docker on this machine) | k8s
ENV_FILE="env/tools-3b-awq.env"    # model configuration, see env/
IMAGE_TAG="vllm-server"            # local image name
IMAGE_REF=""                       # k8s mode: image the cluster can pull
CONTAINER="vllm-server"
PORT=8000
LOG_DIR="$SCRIPT_DIR/logs"
LOG_NAME=""
VLLM_VERSION=""                    # empty = use the Dockerfile's pinned default
READY_TIMEOUT=1800                 # seconds to wait for the model to load
CONCURRENCY=4
REQUESTS=16
MAX_TOKENS=128
TRACK="stable"                     # k8s: stable | canary
CLUSTER_NAME="${CLUSTER_NAME:-vllm-demo}"
AWS_REGION="${AWS_REGION:-ap-south-1}"
SKIP_INSTALL=0; SKIP_TESTS=0; SKIP_BENCH=0; DRY_RUN=0
DOWN=0; PUSH=0; CREATE_CLUSTER=0; ASSUME_YES=0

BIN_DIR="$HOME/.local/bin"
VENV_PY="$SCRIPT_DIR/.venv/bin/python"
DOCKER=(docker)
ARCH=""; AWS_ARCH=""; IS_WSL=0
BG_PIDS=()
SUDO_CMD=""

usage() {
  cat <<'EOF'
Usage: ./start.sh [options]

Modes
  --mode local|k8s        local: run in Docker on this machine (default)
                          k8s:   deploy to a Kubernetes cluster with GPU nodes
  --down                  stop what this script started (container or deployment)

Model and image
  --env-file FILE         model config from env/ (default: env/tools-3b-awq.env)
  --vllm-version TAG      vLLM base image tag to build with (default: Dockerfile pin)
  --image REF             k8s mode: image reference the cluster can pull
  --push                  k8s mode: build and push --image before deploying
  --track stable|canary   k8s mode: which deployment to roll out (default: stable)
  --create-cluster        k8s mode: terraform apply the EKS cluster first (billable!)
  --yes                   confirm billable actions such as --create-cluster

Logging
  --log-dir DIR           log folder (default: ./logs)
  --log-name NAME         log file name (default: start_<timestamp>.log)
  --log-file PATH         shortcut for --log-dir and --log-name together

Behaviour
  --port N                local port for the API (default: 8000)
  --ready-timeout SEC     max wait for the model to load (default: 1800)
  --concurrency N         benchmark concurrency (default: 4)
  --requests N            benchmark request count (default: 16)
  --max-tokens N          benchmark max output tokens (default: 128)
  --skip-install          never install anything; fail if a tool is missing
  --skip-tests            skip the smoke tests
  --skip-benchmark        skip the benchmark
  --dry-run               print what would run, change nothing
  -h, --help              show this help

Environment: HF_TOKEN (optional, passed to the container without being logged),
AWS_REGION, CLUSTER_NAME.

Examples
  ./start.sh                                   # 3B AWQ model on this machine
  ./start.sh --env-file env/awq-1.5b.env --skip-tests --log-file logs/awq/run1.log
  ./start.sh --down
  ./start.sh --mode k8s --image ghcr.io/me/vllm-server:abc --push --env-file env/tools-3b-awq.env
EOF
}

# ----------------------------- arguments -------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="${2:?--mode needs a value}"; shift 2 ;;
    --env-file) ENV_FILE="${2:?--env-file needs a value}"; shift 2 ;;
    --vllm-version) VLLM_VERSION="${2:?--vllm-version needs a value}"; shift 2 ;;
    --image) IMAGE_REF="${2:?--image needs a value}"; shift 2 ;;
    --push) PUSH=1; shift ;;
    --track) TRACK="${2:?--track needs a value}"; shift 2 ;;
    --create-cluster) CREATE_CLUSTER=1; shift ;;
    --yes) ASSUME_YES=1; shift ;;
    --log-dir) LOG_DIR="${2:?--log-dir needs a value}"; shift 2 ;;
    --log-name) LOG_NAME="${2:?--log-name needs a value}"; shift 2 ;;
    --log-file) LOG_DIR="$(dirname "${2:?--log-file needs a value}")"; LOG_NAME="$(basename "$2")"; shift 2 ;;
    --port) PORT="${2:?--port needs a value}"; shift 2 ;;
    --ready-timeout) READY_TIMEOUT="${2:?--ready-timeout needs a value}"; shift 2 ;;
    --concurrency) CONCURRENCY="${2:?--concurrency needs a value}"; shift 2 ;;
    --requests) REQUESTS="${2:?--requests needs a value}"; shift 2 ;;
    --max-tokens) MAX_TOKENS="${2:?--max-tokens needs a value}"; shift 2 ;;
    --skip-install) SKIP_INSTALL=1; shift ;;
    --skip-tests) SKIP_TESTS=1; shift ;;
    --skip-benchmark) SKIP_BENCH=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --down) DOWN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$MODE" in local|k8s) ;; *) echo "--mode must be local or k8s" >&2; exit 2 ;; esac
case "$TRACK" in stable|canary) ;; *) echo "--track must be stable or canary" >&2; exit 2 ;; esac
if [[ "$MODE" == "k8s" && $DOWN -eq 0 && -z "$IMAGE_REF" ]]; then
  echo "--image <registry/repo:tag> is required in k8s mode (the cluster must be able to pull it)." >&2; exit 2
fi
if [[ $CREATE_CLUSTER -eq 1 && $ASSUME_YES -eq 0 ]]; then
  echo "--create-cluster provisions billable GPU nodes. Re-run with --yes to confirm." >&2; exit 2
fi
if [[ $CREATE_CLUSTER -eq 1 && "$MODE" != "k8s" ]]; then
  echo "--create-cluster only applies with --mode k8s." >&2; exit 2
fi

# ----------------------------- logging ---------------------------------------
mkdir -p "$LOG_DIR"
LOG_DIR="$(cd "$LOG_DIR" && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_NAME="${LOG_NAME:-start_${STAMP}.log}"
LOG_FILE="$LOG_DIR/$LOG_NAME"
exec > >(tee -a "$LOG_FILE") 2>&1
ln -sfn "$LOG_FILE" "$LOG_DIR/latest.log" 2>/dev/null || true

log()  { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
warn() { log "WARN: $*"; }
die()  { log "ERROR: $*"; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

# run: log a command, then execute it (or skip when --dry-run)
run() {
  log "+ $*"
  if [[ $DRY_RUN -eq 1 ]]; then return 0; fi
  "$@"
}

if [[ $EUID -ne 0 ]] && have sudo; then SUDO_CMD="sudo"; fi
as_root() {
  if [[ $EUID -eq 0 ]]; then run "$@"
  elif have sudo; then run sudo "$@"
  else die "root access (sudo) is needed for: $*"
  fi
}

on_error() {
  local rc=$1 line=$2 cmd=$3
  log "ERROR: command failed (exit $rc) at line $line: $cmd"
}
trap 'on_error $? $LINENO "$BASH_COMMAND"' ERR

cleanup() {
  local rc=$?
  local p
  for p in "${BG_PIDS[@]:-}"; do
    if [[ -n "$p" ]]; then kill "$p" 2>/dev/null || true; fi
  done
  if [[ $rc -eq 0 ]]; then log "Finished OK. Log: $LOG_FILE"
  else log "Finished with errors (exit $rc). Log: $LOG_FILE"; fi
  sleep 0.3
}
trap cleanup EXIT

# ----------------------------- helpers ---------------------------------------
env_val() { # env_val KEY -> value from the env file (no shell evaluation)
  grep -E "^$1=" "$ENV_FILE" | tail -1 | cut -d= -f2- || true
}

preflight() {
  log "== Preflight =="
  [[ "$(uname -s)" == "Linux" ]] || die "This script needs Linux. On Windows, run it inside WSL2 (Ubuntu)."
  case "$(uname -m)" in
    x86_64|amd64) ARCH="amd64"; AWS_ARCH="x86_64" ;;
    aarch64|arm64) ARCH="arm64"; AWS_ARCH="aarch64" ;;
    *) die "Unsupported CPU architecture: $(uname -m)" ;;
  esac
  if grep -qi microsoft /proc/version 2>/dev/null; then IS_WSL=1; log "Environment: WSL2"; fi
  mkdir -p "$BIN_DIR"
  export PATH="$BIN_DIR:$PATH"

  [[ -f "$ENV_FILE" ]] || die "Env file not found: $ENV_FILE (see the env/ folder)"
  log "Model config: $ENV_FILE (MODEL=$(env_val MODEL))"

  local free_gb
  free_gb="$(df -Pk "$SCRIPT_DIR" | awk 'NR==2{print int($4/1024/1024)}')"
  log "Free disk space here: ${free_gb} GB"
  if [[ "${free_gb:-0}" -lt 40 ]]; then warn "Less than 40 GB free; the image and model weights need space."; fi

  if [[ "$MODE" == "local" && $DOWN -eq 0 ]]; then
    local nvsmi="" info=""
    if have nvidia-smi; then nvsmi="nvidia-smi"
    elif [[ -x /usr/lib/wsl/lib/nvidia-smi ]]; then nvsmi="/usr/lib/wsl/lib/nvidia-smi"; fi
    if [[ -n "$nvsmi" ]] && info="$("$nvsmi" --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null)"; then
      log "GPU: $info"
    elif [[ $DRY_RUN -eq 1 ]]; then
      warn "No NVIDIA GPU detected (continuing because of --dry-run)."
    else
      die "No NVIDIA GPU/driver detected (nvidia-smi failed). Install the NVIDIA driver on the host (Windows driver for WSL2) and retry."
    fi
  fi
}

ensure_packages() {
  log "== Base packages =="
  local missing=() c
  for c in curl unzip python3 gpg; do have "$c" || missing+=("$c"); done
  if [[ "$MODE" == "k8s" ]]; then have envsubst || missing+=(envsubst); fi
  if ! python3 -c 'import ensurepip, venv' >/dev/null 2>&1; then missing+=(python3-venv); fi

  if [[ ${#missing[@]} -eq 0 ]]; then log "All base packages present."; return 0; fi
  log "Missing: ${missing[*]}"
  if [[ $SKIP_INSTALL -eq 1 ]]; then die "Missing tools and --skip-install is set: ${missing[*]}"; fi
  have apt-get || die "Cannot auto-install on this distro. Install manually: curl unzip python3 python3-venv gnupg gettext (envsubst)."
  as_root apt-get update -y
  as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y \
    curl ca-certificates unzip python3 python3-venv python3-pip gnupg gettext-base
}

pick_docker() {
  if [[ $DRY_RUN -eq 1 ]]; then DOCKER=(docker); return 0; fi
  have docker || die "docker not found."
  if docker info >/dev/null 2>&1; then DOCKER=(docker); return 0; fi
  if have sudo && sudo docker info >/dev/null 2>&1; then
    DOCKER=(sudo -E docker)   # -E keeps HF_TOKEN in the environment
    warn "Using 'sudo docker'. Log out and back in (or run: newgrp docker) to use docker without sudo."
    return 0
  fi
  log "Docker daemon is not responding; trying to start it."
  as_root service docker start || as_root systemctl start docker || true
  sleep 5
  if docker info >/dev/null 2>&1; then DOCKER=(docker); return 0; fi
  if have sudo && sudo docker info >/dev/null 2>&1; then DOCKER=(sudo -E docker); return 0; fi
  die "Docker is installed but the daemon is not reachable. On WSL2, start Docker Desktop (with WSL integration) or enable systemd."
}

ensure_docker() {
  log "== Docker =="
  if have docker; then
    log "docker found at $(command -v docker)"
  else
    if [[ $SKIP_INSTALL -eq 1 ]]; then die "docker not found and --skip-install is set."; fi
    if [[ $IS_WSL -eq 1 ]]; then
      warn "No docker in WSL. Docker Desktop with WSL integration is the easier route; installing Docker Engine instead."
    fi
    local tmp; tmp="$(mktemp -d)"
    run curl -fsSL https://get.docker.com -o "$tmp/get-docker.sh"
    if [[ $DRY_RUN -eq 0 ]]; then log "get-docker.sh sha256: $(sha256sum "$tmp/get-docker.sh" | cut -d' ' -f1)"; fi
    as_root sh "$tmp/get-docker.sh"
    if [[ $EUID -ne 0 ]]; then as_root usermod -aG docker "${USER:-$(id -un)}"; fi
  fi
  pick_docker
}

install_nvidia_toolkit() {
  have apt-get || die "Automatic NVIDIA Container Toolkit install supports apt-based distros only."
  local keyring=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  run bash -c "curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | ${SUDO_CMD} gpg --dearmor --yes -o ${keyring}"
  run bash -c "curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=${keyring}] https://#g' | ${SUDO_CMD} tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null"
  as_root apt-get update -y
  as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y nvidia-container-toolkit
  as_root nvidia-ctk runtime configure --runtime=docker
  as_root systemctl restart docker || as_root service docker restart
  sleep 5
}

ensure_gpu_in_docker() {
  log "== GPU access inside Docker =="
  if [[ $DRY_RUN -eq 1 ]]; then log "Would test: docker run --rm --gpus all ubuntu nvidia-smi -L"; return 0; fi
  if "${DOCKER[@]}" run --rm --gpus all ubuntu nvidia-smi -L >/dev/null 2>&1; then
    log "Containers can see the GPU."
    return 0
  fi
  if "${DOCKER[@]}" info --format '{{.OperatingSystem}}' 2>/dev/null | grep -qi 'docker desktop'; then
    die "Docker Desktop cannot see the GPU. Update the NVIDIA driver, enable the WSL2 backend, restart Docker Desktop, and retry."
  fi
  if [[ $SKIP_INSTALL -eq 1 ]]; then die "GPU not visible in Docker and --skip-install is set."; fi
  log "GPU not visible in containers; installing the NVIDIA Container Toolkit."
  install_nvidia_toolkit
  "${DOCKER[@]}" run --rm --gpus all ubuntu nvidia-smi -L >/dev/null 2>&1 \
    || die "GPU still not visible in Docker after installing the toolkit. Check 'nvidia-smi' on the host."
  log "Containers can see the GPU."
}

# ---- tool installers: each installs the latest stable release into ~/.local/bin
need_tool() { # need_tool <cmd> -> 0 if present, 1 if must install; dies when installs are off
  if have "$1"; then log "$1 found at $(command -v "$1")"; return 0; fi
  if [[ $SKIP_INSTALL -eq 1 ]]; then die "$1 not found and --skip-install is set."; fi
  return 1
}

install_kubectl() {
  need_tool kubectl && return 0
  if [[ $DRY_RUN -eq 1 ]]; then log "Would install latest stable kubectl into $BIN_DIR"; return 0; fi
  local v tmp; tmp="$(mktemp -d)"
  v="$(curl -fsSL https://dl.k8s.io/release/stable.txt)"
  log "Installing kubectl $v"
  curl -fsSL "https://dl.k8s.io/release/${v}/bin/linux/${ARCH}/kubectl" -o "$tmp/kubectl"
  curl -fsSL "https://dl.k8s.io/release/${v}/bin/linux/${ARCH}/kubectl.sha256" -o "$tmp/kubectl.sha256"
  (cd "$tmp" && echo "$(cat kubectl.sha256)  kubectl" | sha256sum --check --quiet)
  install -m 0755 "$tmp/kubectl" "$BIN_DIR/kubectl"
}

install_helm() {
  need_tool helm && return 0
  if [[ $DRY_RUN -eq 1 ]]; then log "Would install latest stable helm (v3 line) into $BIN_DIR"; return 0; fi
  local tmp; tmp="$(mktemp -d)"
  curl -fsSL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 -o "$tmp/get-helm.sh"
  log "get-helm.sh sha256: $(sha256sum "$tmp/get-helm.sh" | cut -d' ' -f1)"
  USE_SUDO=false HELM_INSTALL_DIR="$BIN_DIR" bash "$tmp/get-helm.sh"
}

install_terraform() {
  need_tool terraform && return 0
  if [[ $DRY_RUN -eq 1 ]]; then log "Would install latest stable terraform into $BIN_DIR"; return 0; fi
  local v zip tmp; tmp="$(mktemp -d)"
  v="$(curl -fsSL https://checkpoint-api.hashicorp.com/v1/check/terraform | python3 -c 'import sys,json;print(json.load(sys.stdin)["current_version"])')"
  zip="terraform_${v}_linux_${ARCH}.zip"
  log "Installing terraform $v"
  curl -fsSL "https://releases.hashicorp.com/terraform/${v}/${zip}" -o "$tmp/$zip"
  curl -fsSL "https://releases.hashicorp.com/terraform/${v}/terraform_${v}_SHA256SUMS" -o "$tmp/SHA256SUMS"
  (cd "$tmp" && grep " ${zip}\$" SHA256SUMS | sha256sum --check --quiet)
  unzip -q -o "$tmp/$zip" -d "$tmp/out"
  install -m 0755 "$tmp/out/terraform" "$BIN_DIR/terraform"
}

install_awscli() {
  need_tool aws && return 0
  if [[ $DRY_RUN -eq 1 ]]; then log "Would install the latest AWS CLI v2 into $BIN_DIR"; return 0; fi
  local tmp; tmp="$(mktemp -d)"
  curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-${AWS_ARCH}.zip" -o "$tmp/awscliv2.zip"
  unzip -q "$tmp/awscliv2.zip" -d "$tmp"
  "$tmp/aws/install" -i "$HOME/.local/aws-cli" -b "$BIN_DIR" --update
}

ensure_venv() {
  log "== Python environment =="
  if [[ ! -x "$VENV_PY" ]]; then run python3 -m venv "$SCRIPT_DIR/.venv"; fi
  run "$VENV_PY" -m pip install --quiet --upgrade pip
  run "$VENV_PY" -m pip install --quiet -r scripts/requirements.txt
}

wait_ready() { # wait_ready <local|k8s>
  local kind="$1" deadline
  deadline=$(( $(date +%s) + READY_TIMEOUT ))
  log "Waiting for http://localhost:${PORT}/health (up to ${READY_TIMEOUT}s)"
  if [[ $DRY_RUN -eq 1 ]]; then return 0; fi
  while (( $(date +%s) < deadline )); do
    if curl -fsS "http://localhost:${PORT}/health" >/dev/null 2>&1; then
      log "Server is healthy."
      return 0
    fi
    if [[ "$kind" == "local" ]] && [[ -z "$("${DOCKER[@]}" ps -q -f "name=^${CONTAINER}\$")" ]]; then
      log "Container exited early. Last log lines:"
      "${DOCKER[@]}" logs --tail 60 "$CONTAINER" 2>&1 || true
      die "The container stopped before becoming healthy (often out of GPU memory: lower MAX_MODEL_LEN or GPU_MEM_UTIL in the env file)."
    fi
    sleep 10
  done
  die "Timed out after ${READY_TIMEOUT}s waiting for the server."
}

run_checks() {
  local served base out
  served="$(env_val SERVED_NAME)"; served="${served:-chat-model}"
  base="http://localhost:${PORT}/v1"
  if [[ $SKIP_TESTS -eq 0 ]]; then
    log "== Smoke tests =="
    if [[ "$ENV_FILE" == *1.5b* ]]; then
      warn "1.5B models are weak at tool calling; that test may fail. Use --skip-tests for benchmark-only runs."
    fi
    run "$VENV_PY" scripts/smoke_test.py --base-url "$base" --model "$served"
  fi
  if [[ $SKIP_BENCH -eq 0 ]]; then
    log "== Benchmark =="
    if [[ $DRY_RUN -eq 0 ]]; then mkdir -p results; fi
    out="results/$(basename "$ENV_FILE" .env)_${STAMP}.json"
    run "$VENV_PY" scripts/benchmark.py --base-url "$base" --model "$served" \
      --concurrency "$CONCURRENCY" --requests "$REQUESTS" --max-tokens "$MAX_TOKENS" --out "$out"
    log "Benchmark results saved to $out"
  fi
}

# ----------------------------- local mode ------------------------------------
local_flow() {
  log "== Build image =="
  local build_args=(build -t "$IMAGE_TAG")
  if [[ -n "$VLLM_VERSION" ]]; then build_args+=(--build-arg "VLLM_VERSION=$VLLM_VERSION"); fi
  run "${DOCKER[@]}" "${build_args[@]}" .

  log "== Start server container =="
  run "${DOCKER[@]}" rm -f "$CONTAINER" || true
  local run_args=(run -d --name "$CONTAINER" --gpus all -p "${PORT}:8000" --shm-size=2g
                  -v hf-cache:/cache --env-file "$ENV_FILE")
  if [[ -n "${HF_TOKEN:-}" ]]; then run_args+=(-e HF_TOKEN); fi
  run "${DOCKER[@]}" "${run_args[@]}" "$IMAGE_TAG"

  if [[ $DRY_RUN -eq 0 ]]; then
    "${DOCKER[@]}" logs -f "$CONTAINER" >>"$LOG_DIR/container_${STAMP}.log" 2>&1 &
    BG_PIDS+=("$!")
    log "Container output is being written to $LOG_DIR/container_${STAMP}.log"
  fi

  wait_ready local
  run_checks
  log "Server is running at http://localhost:${PORT}/v1 (model name: $(env_val SERVED_NAME))"
  log "Stop it with: ./start.sh --down"
}

# ----------------------------- k8s mode --------------------------------------
create_cluster() {
  log "== Create EKS cluster with Terraform =="
  install_terraform
  install_awscli
  run aws sts get-caller-identity
  run terraform -chdir=terraform init
  run terraform -chdir=terraform apply -auto-approve -var "cluster_name=${CLUSTER_NAME}" -var "region=${AWS_REGION}"
  run aws eks update-kubeconfig --name "$CLUSTER_NAME" --region "$AWS_REGION"
}

ensure_device_plugin() {
  log "== NVIDIA device plugin =="
  if [[ $DRY_RUN -eq 1 ]]; then log "Would install the NVIDIA device plugin with helm if missing."; return 0; fi
  if kubectl get daemonset -A -o name 2>/dev/null | grep -qi 'nvidia-device-plugin'; then
    log "NVIDIA device plugin already installed."
    return 0
  fi
  run helm repo add nvdp https://nvidia.github.io/k8s-device-plugin
  run helm repo update
  run helm upgrade -i nvdp nvdp/nvidia-device-plugin -n nvidia-device-plugin --create-namespace
}

k8s_flow() {
  if [[ $CREATE_CLUSTER -eq 1 ]]; then create_cluster; fi

  if [[ $DRY_RUN -eq 0 ]]; then
    kubectl cluster-info >/dev/null 2>&1 || die "kubectl cannot reach a cluster. Check your kubeconfig, or use --create-cluster --yes."
    if [[ -z "$(kubectl get storageclass -o name 2>/dev/null)" ]]; then
      warn "No StorageClass found; the PVC will stay Pending. On EKS enable the aws-ebs-csi-driver add-on."
    fi
  fi
  ensure_device_plugin

  if [[ $PUSH -eq 1 ]]; then
    log "== Build and push image =="
    local build_args=(build -t "$IMAGE_REF")
    if [[ -n "$VLLM_VERSION" ]]; then build_args+=(--build-arg "VLLM_VERSION=$VLLM_VERSION"); fi
    run "${DOCKER[@]}" "${build_args[@]}" .
    run "${DOCKER[@]}" push "$IMAGE_REF"
  fi

  local name="vllm" svc="vllm"
  if [[ "$TRACK" == "canary" ]]; then name="vllm-canary"; svc="vllm-canary"; fi
  export NAME="$name" TRACK IMAGE="$IMAGE_REF"
  export MODEL REVISION QUANTIZATION SERVED_NAME MAX_MODEL_LEN GPU_MEM_UTIL EXTRA_ARGS
  MODEL="$(env_val MODEL)"; REVISION="$(env_val REVISION)"; QUANTIZATION="$(env_val QUANTIZATION)"
  SERVED_NAME="$(env_val SERVED_NAME)"; MAX_MODEL_LEN="$(env_val MAX_MODEL_LEN)"
  GPU_MEM_UTIL="$(env_val GPU_MEM_UTIL)"; EXTRA_ARGS="$(env_val EXTRA_ARGS)"
  if [[ -z "$REVISION" ]]; then warn "No REVISION in $ENV_FILE. Pin a commit SHA for real releases."; fi

  log "== Deploy ($TRACK) =="
  run kubectl apply -f k8s/services.yaml
  log "+ envsubst < k8s/deployment.tpl.yaml | kubectl apply -f -"
  if [[ $DRY_RUN -eq 0 ]]; then
    # shellcheck disable=SC2016
    envsubst '${NAME} ${TRACK} ${IMAGE} ${MODEL} ${REVISION} ${QUANTIZATION} ${SERVED_NAME} ${MAX_MODEL_LEN} ${GPU_MEM_UTIL} ${EXTRA_ARGS}' < k8s/deployment.tpl.yaml | kubectl apply -f -
  fi
  run kubectl rollout status "deployment/${name}" --timeout="${READY_TIMEOUT}s"

  log "== Port-forward and validate =="
  if [[ $DRY_RUN -eq 0 ]]; then
    kubectl port-forward "svc/${svc}" "${PORT}:8000" >>"$LOG_DIR/port-forward_${STAMP}.log" 2>&1 &
    BG_PIDS+=("$!")
    sleep 5
  else
    log "+ kubectl port-forward svc/${svc} ${PORT}:8000 &"
  fi
  wait_ready k8s
  run_checks
  log "Deployment '${name}' is serving. To remove it: ./start.sh --mode k8s --track ${TRACK} --down"
}

# ----------------------------- down ------------------------------------------
down() {
  log "== Stop =="
  if [[ "$MODE" == "local" ]]; then
    pick_docker
    run "${DOCKER[@]}" rm -f "$CONTAINER" || true
  else
    have kubectl || die "kubectl not found."
    local name="vllm"; if [[ "$TRACK" == "canary" ]]; then name="vllm-canary"; fi
    run kubectl delete "deployment/${name}" --ignore-not-found
  fi
}

# ----------------------------- main ------------------------------------------
main() {
  log "start.sh | mode=$MODE env=$ENV_FILE track=$TRACK dry_run=$DRY_RUN"
  log "Log file: $LOG_FILE"
  preflight

  if [[ $DOWN -eq 1 ]]; then down; return 0; fi

  ensure_packages
  if [[ "$MODE" == "local" ]]; then
    ensure_docker
    ensure_gpu_in_docker
    ensure_venv
    local_flow
  else
    install_kubectl
    install_helm
    if [[ $PUSH -eq 1 ]]; then ensure_docker; fi
    ensure_venv
    k8s_flow
  fi
}

main