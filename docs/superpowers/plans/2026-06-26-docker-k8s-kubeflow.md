# Docker Kubernetes Kubeflow Deployment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add deployable Docker, Kubernetes, and Kubeflow artifacts for HyTorch serving, training Dashboard, and demo training run generation.

**Architecture:** Build one reusable Python container image from the project root. Use scripts to select runtime mode: inference serving, training Dashboard, or demo run generation. Kubernetes uses Deployments for long-running services, Job/CronJob for run generation, and PVC for persisted `runs/` data; Kubeflow expresses the same training-run-to-report flow as pipeline steps.

**Tech Stack:** Python 3.11 slim container, Flask services, Docker Compose, Kubernetes YAML, Kubeflow Pipelines Python DSL.

---

### Task 1: Deployment Artifact Tests

**Files:**
- Create: `tests/test_deploy_artifacts.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_deploy_artifacts.py` to assert the expected deploy files exist, reference the correct project entrypoints, and define the required Kubernetes resources.

- [ ] **Step 2: Run test to verify it fails**

Run: `/Users/MR/.pyenv/versions/3.14.3/bin/python -m unittest tests.test_deploy_artifacts -v`

Expected: FAIL because `Dockerfile`, `docker-compose.yml`, `deploy/k8s/*`, and `deploy/kubeflow/*` do not exist yet.

### Task 2: Docker and Local Scripts

**Files:**
- Create: `Dockerfile`
- Create: `.dockerignore`
- Create: `docker-compose.yml`
- Create: `scripts/start_serving.sh`
- Create: `scripts/start_dashboard.sh`
- Create: `scripts/generate_demo_run.sh`
- Create: `scripts/validate_deploy.sh`

- [ ] **Step 1: Add Dockerfile**

Use a single image with `/app` workdir, install `requirements.txt`, expose ports `8000` and `8010`, and default to the Dashboard command.

- [ ] **Step 2: Add scripts**

Add shell scripts that start `serving/server.py`, start `serving/train_dashboard.py`, generate demo run data, and run local deployment validations.

### Task 3: Kubernetes Manifests

**Files:**
- Create: `deploy/k8s/namespace.yaml`
- Create: `deploy/k8s/configmap.yaml`
- Create: `deploy/k8s/pvc.yaml`
- Create: `deploy/k8s/serving-deployment.yaml`
- Create: `deploy/k8s/serving-service.yaml`
- Create: `deploy/k8s/dashboard-deployment.yaml`
- Create: `deploy/k8s/dashboard-service.yaml`
- Create: `deploy/k8s/train-demo-job.yaml`
- Create: `deploy/k8s/train-demo-cronjob.yaml`
- Create: `deploy/k8s/kustomization.yaml`

- [ ] **Step 1: Add namespace/config/storage**

Create a `hytorch-demo` namespace, config values for paths and ports, and a PVC for shared `runs/` data.

- [ ] **Step 2: Add services and workloads**

Create deployments/services for inference and Dashboard plus Job/CronJob for generating demo run data.

### Task 4: Kubeflow Pipeline

**Files:**
- Create: `deploy/kubeflow/hytorch_pipeline.py`
- Create: `deploy/kubeflow/README.md`

- [ ] **Step 1: Add pipeline source**

Define a minimal Kubeflow pipeline with components for generating demo runs, validating metrics, and producing a report instruction artifact.

- [ ] **Step 2: Add README**

Document how to compile/submit the pipeline in an environment with Kubeflow Pipelines installed.

### Task 5: Chinese Documentation

**Files:**
- Create: `docs/docker_kubernetes_kubeflow_guide.md`

- [ ] **Step 1: Add guide**

Document Docker encapsulation, Kubernetes service management, Kubeflow task scheduling, file responsibilities, local validation commands, and答辩 explanation.

### Task 6: Verification

- [ ] **Step 1: Run Python syntax checks**

Run: `/Users/MR/.pyenv/versions/3.14.3/bin/python -m py_compile serving/server.py serving/train_dashboard.py examples/phase4_dashboard_demo.py deploy/kubeflow/hytorch_pipeline.py`

- [ ] **Step 2: Run unit tests**

Run: `/Users/MR/.pyenv/versions/3.14.3/bin/python -m unittest tests.test_deploy_artifacts tests.test_train_dashboard_visualization tests.test_phase4_dashboard -v`

- [ ] **Step 3: Run optional deploy tool checks**

Run if available: `docker compose config`, `docker build -t hytorch-demo:latest .`, and `kubectl apply --dry-run=client -k deploy/k8s`.

---

Self-review: This plan covers Docker, scripts, Kubernetes, Kubeflow, documentation, and verification. It intentionally avoids refactoring HyTorch core modules.
