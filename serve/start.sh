#!/usr/bin/env bash
# Starts vLLM's OpenAI-compatible server. All settings come from environment
# variables so the same image serves any model.
set -euo pipefail

: "${MODEL:=Qwen/Qwen2.5-7B-Instruct}"
: "${SERVED_NAME:=chat-model}"
: "${MAX_MODEL_LEN:=8192}"
: "${GPU_MEM_UTIL:=0.90}"
: "${TP_SIZE:=1}"
: "${TOOL_PARSER:=hermes}"     # hermes works for Qwen2.5; other families need other parsers
: "${REASONING_PARSER:=}"      # e.g. deepseek_r1 for reasoning models; empty = off
: "${QUANTIZATION:=}"          # e.g. awq, fp8; empty = use the checkpoint's own config
: "${REVISION:=}"              # pinned model commit SHA
: "${EXTRA_ARGS:=}"            # any extra vllm flags, space separated

args=(
  "$MODEL"
  --host 0.0.0.0
  --port 8000
  --served-model-name "$SERVED_NAME"
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --tensor-parallel-size "$TP_SIZE"
  --load-format safetensors      # refuse pickle-based weight formats at load time
  --enable-auto-tool-choice
  --tool-call-parser "$TOOL_PARSER"
)

if [[ -n "$QUANTIZATION" ]]; then args+=(--quantization "$QUANTIZATION"); fi
if [[ -n "$REVISION" ]]; then args+=(--revision "$REVISION"); fi
if [[ -n "$REASONING_PARSER" ]]; then args+=(--reasoning-parser "$REASONING_PARSER"); fi
if [[ -n "$EXTRA_ARGS" ]]; then
  # shellcheck disable=SC2206
  args+=($EXTRA_ARGS)
fi

echo "Starting: vllm serve ${args[*]}"
exec vllm serve "${args[@]}"
