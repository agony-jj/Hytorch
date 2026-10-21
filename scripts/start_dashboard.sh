#!/usr/bin/env bash
set -euo pipefail

RUNS_DIR="${RUNS_DIR:-runs/phase4_dashboard_demo}"
DASHBOARD_HOST="${DASHBOARD_HOST:-0.0.0.0}"
DASHBOARD_PORT="${DASHBOARD_PORT:-8010}"

exec python serving/train_dashboard.py \
  --runs_dir "${RUNS_DIR}" \
  --host "${DASHBOARD_HOST}" \
  --port "${DASHBOARD_PORT}"
