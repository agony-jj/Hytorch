#!/usr/bin/env bash
set -euo pipefail

MODEL_JSON="${MODEL_JSON:-model.json}"
MODEL_NPZ="${MODEL_NPZ:-weights.npz}"
SERVING_HOST="${SERVING_HOST:-0.0.0.0}"
SERVING_PORT="${SERVING_PORT:-8000}"
SERVING_QUANTIZED="${SERVING_QUANTIZED:-false}"

args=(
  serving/server.py
  --model_json "${MODEL_JSON}"
  --model_npz "${MODEL_NPZ}"
  --host "${SERVING_HOST}"
  --port "${SERVING_PORT}"
)

if [ "${SERVING_QUANTIZED}" = "true" ] || [ "${SERVING_QUANTIZED}" = "1" ]; then
  args+=(--quantized)
fi

exec python "${args[@]}"
