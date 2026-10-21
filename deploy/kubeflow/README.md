# HyTorch Kubeflow Pipeline

This directory contains a minimal Kubeflow Pipelines example for the HyTorch deployment task.

## What the pipeline does

1. `generate_demo_run` runs `examples/phase4_dashboard_demo.py` inside the `hytorch-demo:latest` image.
2. `validate_metrics` checks that each generated run contains `metrics.jsonl` and epoch metrics.
3. `write_dashboard_hint` writes a small Markdown report pointing to the Dashboard URL.

The pipeline demonstrates how HyTorch training or metric-generation logic can be wrapped as task operators and scheduled by Kubeflow.

## Compile

Install Kubeflow Pipelines in your Kubeflow environment, then run from the project root:

```bash
python deploy/kubeflow/hytorch_pipeline.py
```

This generates:

```text
hytorch_pipeline.yaml
```

## Submit

Upload `hytorch_pipeline.yaml` through the Kubeflow Pipelines UI, or submit it with your cluster's preferred KFP client workflow.

## Image

The pipeline uses:

```text
hytorch-demo:latest
```

Build and push this image to the registry visible to your Kubeflow cluster before running the pipeline in a real cluster.
