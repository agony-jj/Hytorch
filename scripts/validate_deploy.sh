#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
IMAGE_NAME="${IMAGE_NAME:-hytorch-demo:latest}"

echo "[1/5] Python syntax checks"
"${PYTHON_BIN}" -m py_compile \
  serving/server.py \
  serving/grpc_server.py \
  serving/grpc_client.py \
  serving/train_dashboard.py \
  examples/phase4_dashboard_demo.py \
  deploy/kubeflow/hytorch_pipeline.py

echo "[2/5] Unit tests"
"${PYTHON_BIN}" -m unittest \
  tests.test_deploy_artifacts \
  tests.test_train_dashboard_visualization \
  tests.test_phase4_dashboard \
  -v

echo "[3/5] docker compose config"
if command -v docker >/dev/null 2>&1; then
  if docker compose config >/tmp/hytorch-docker-compose-config.txt; then
    echo "docker compose config: ok"
  else
    echo "docker compose config: failed; check Docker Desktop or compose plugin"
  fi
else
  echo "docker not found; skipped"
fi

echo "[4/5] docker build"
if command -v docker >/dev/null 2>&1; then
  if docker build -t "${IMAGE_NAME}" .; then
    echo "docker build: ok"
  else
    echo "docker build: failed; Docker daemon may be stopped or image dependencies may be unavailable"
  fi
else
  echo "docker not found; skipped"
fi

echo "[5/5] kubectl dry-run"
if command -v kubectl >/dev/null 2>&1; then
  if kubectl apply --dry-run=client -k deploy/k8s; then
    echo "kubectl dry-run: ok"
  else
    echo "kubectl dry-run: failed; local Kubernetes API may be unavailable"
    if kubectl kustomize deploy/k8s >/tmp/hytorch-k8s-rendered.yaml; then
      echo "kubectl kustomize: ok; rendered YAML saved to /tmp/hytorch-k8s-rendered.yaml"
    else
      echo "kubectl kustomize: failed"
      exit 1
    fi
  fi
else
  echo "kubectl not found; skipped"
fi
