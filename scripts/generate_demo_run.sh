#!/usr/bin/env bash
set -euo pipefail

RUNS_DIR="${RUNS_DIR:-runs/phase4_dashboard_demo}"

exec python examples/phase4_dashboard_demo.py --runs-dir "${RUNS_DIR}"
