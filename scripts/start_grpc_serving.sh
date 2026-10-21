#!/usr/bin/env bash
set -euo pipefail

MODEL_JSON="${MODEL_JSON:-model.json}"
MODEL_NPZ="${MODEL_NPZ:-weights.npz}"
GRPC_HOST="${GRPC_HOST:-0.0.0.0}"
GRPC_PORT="${GRPC_PORT:-50051}"
GRPC_MAX_WORKERS="${GRPC_MAX_WORKERS:-4}"
GRPC_QUANTIZED="${GRPC_QUANTIZED:-false}"

args=(
  serving/grpc_server.py
  --model_json "${MODEL_JSON}"
  --model_npz "${MODEL_NPZ}"
  --host "${GRPC_HOST}"
  --port "${GRPC_PORT}"
  --max_workers "${GRPC_MAX_WORKERS}"
)

if [ "${GRPC_QUANTIZED}" = "true" ] || [ "${GRPC_QUANTIZED}" = "1" ]; then
  args+=(--quantized)
fi

exec python "${args[@]}"
