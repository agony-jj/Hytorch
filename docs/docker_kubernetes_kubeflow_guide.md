# HyTorch Docker / Kubernetes / Kubeflow 部署说明

本文档对应任务书第（5）项：

> 框架结构优化：Docker 封装服务和 Kubernetes 管理服务，Kubeflow 与框架结合调度任务算子。

当前项目已经有三个可长期运行的服务入口，以及一个可作为训练任务算子的脚本：

- HTTP 推理服务：`serving/server.py`
- gRPC 推理服务：`serving/grpc_server.py`
- Web 训练可视化 Dashboard：`serving/train_dashboard.py`
- 训练 run 数据生成任务：`examples/phase4_dashboard_demo.py`

本次部署补充的目标是：不重构 HyTorch 核心框架，只把已有能力封装为可部署、可管理、可调度的工程结构。

## 1. Docker 封装了什么

新增文件：

```text
Dockerfile
.dockerignore
docker-compose.yml
scripts/start_serving.sh
scripts/start_grpc_serving.sh
scripts/start_dashboard.sh
scripts/generate_demo_run.sh
scripts/validate_deploy.sh
```

### 1.1 Dockerfile

`Dockerfile` 使用 `python:3.11-slim` 作为基础镜像，安装 `requirements.txt` 中的依赖，并复制当前项目代码。

镜像中包含：

- HyTorch 框架代码
- Flask 推理服务
- gRPC 推理服务
- 训练 Dashboard
- demo run 数据生成脚本
- 默认模型文件 `model.json` 和 `weights.npz`

容器暴露三个端口：

```text
8000  推理服务
8010  Web 训练可视化 Dashboard
50051 gRPC 推理服务
```

### 1.2 本地 Docker Compose

`docker-compose.yml` 定义了四个服务：

| 服务 | 作用 | 入口 |
| --- | --- | --- |
| `serving` | 启动 HyTorch 推理 HTTP 服务 | `scripts/start_serving.sh` |
| `grpc-serving` | 启动 HyTorch gRPC 推理服务 | `scripts/start_grpc_serving.sh` |
| `dashboard` | 启动 Web 训练可视化 Dashboard | `scripts/start_dashboard.sh` |
| `train-demo` | 生成 demo 训练 run 数据 | `scripts/generate_demo_run.sh` |

其中 `dashboard` 和 `train-demo` 都挂载本地：

```text
./runs:/app/runs
```

这样训练指标、可视化数据和报告可以持久保存在项目目录中。

### 1.3 本地运行命令

生成 demo 训练数据：

```bash
bash scripts/generate_demo_run.sh
```

启动推理服务：

```bash
bash scripts/start_serving.sh
```

启动 Dashboard：

```bash
bash scripts/start_dashboard.sh
```

启动 gRPC 推理服务：

```bash
bash scripts/start_grpc_serving.sh
```

使用 Docker Compose：

```bash
docker compose build
docker compose up serving grpc-serving dashboard
```

访问：

```text
推理服务: http://127.0.0.1:8000/demo
Dashboard: http://127.0.0.1:8010/train
gRPC 服务: 127.0.0.1:50051
```

gRPC 客户端调用：

```bash
python serving/grpc_client.py \
  --target 127.0.0.1:50051 \
  --input "[0.1, 0.2, 0.3, 0.4]" \
  --request_id docker-grpc-demo
```

可选运行 demo 数据生成容器：

```bash
docker compose run --rm train-demo
```

## 2. Kubernetes 如何管理服务

新增目录：

```text
deploy/k8s/
```

包含文件：

| 文件 | 作用 |
| --- | --- |
| `namespace.yaml` | 创建 `hytorch-demo` 命名空间 |
| `configmap.yaml` | 保存模型路径、端口、runs 数据目录等配置 |
| `pvc.yaml` | 为 `runs/` 创建持久化存储 |
| `serving-deployment.yaml` | 管理推理服务 Pod |
| `serving-service.yaml` | 暴露推理服务集群内访问入口 |
| `grpc-serving-deployment.yaml` | 管理 gRPC 推理服务 Pod |
| `grpc-serving-service.yaml` | 暴露 gRPC 推理服务集群内访问入口 |
| `dashboard-deployment.yaml` | 管理训练 Dashboard Pod |
| `dashboard-service.yaml` | 暴露 Dashboard 集群内访问入口 |
| `train-demo-job.yaml` | 一次性生成训练 run 数据 |
| `train-demo-cronjob.yaml` | 周期性刷新训练 run 数据 |
| `kustomization.yaml` | 统一组织所有 Kubernetes 资源 |

### 2.1 推理服务

Kubernetes 中的推理服务由：

```text
serving-deployment.yaml
serving-service.yaml
```

共同管理。

Deployment 负责保证推理服务容器持续运行，Service 负责给集群内部提供稳定访问地址。

推理服务启动命令等价于：

```bash
python serving/server.py \
  --model_json /app/model.json \
  --model_npz /app/weights.npz \
  --host 0.0.0.0 \
  --port 8000
```

### 2.2 gRPC 推理服务

Kubernetes 中的 gRPC 推理服务由：

```text
grpc-serving-deployment.yaml
grpc-serving-service.yaml
```

共同管理。

Deployment 负责运行 `serving/grpc_server.py`，Service 在集群内部暴露 `50051` 端口。该服务与 HTTP 推理服务复用同一份模型结构和权重，只是通信协议从 HTTP/JSON 变成 gRPC/Protobuf。

gRPC 服务启动命令等价于：

```bash
python serving/grpc_server.py \
  --model_json /app/model.json \
  --model_npz /app/weights.npz \
  --host 0.0.0.0 \
  --port 50051 \
  --max_workers 4
```

### 2.3 Dashboard 服务

Dashboard 由：

```text
dashboard-deployment.yaml
dashboard-service.yaml
```

共同管理。

Dashboard 挂载同一个 PVC：

```text
/app/runs
```

因此 Job 或 CronJob 生成的新训练指标，会被 Dashboard 读取并展示。

Dashboard 启动命令等价于：

```bash
python serving/train_dashboard.py \
  --runs_dir /app/runs/phase4_dashboard_demo \
  --host 0.0.0.0 \
  --port 8010
```

### 2.4 训练任务 Job / CronJob

训练任务由：

```text
train-demo-job.yaml
train-demo-cronjob.yaml
```

管理。

它们运行：

```bash
python examples/phase4_dashboard_demo.py --runs-dir /app/runs/phase4_dashboard_demo
```

这体现了 Kubernetes 对“训练任务算子”的基础管理方式：

- Job：执行一次训练/指标生成任务。
- CronJob：按周期调度训练/指标生成任务。
- PVC：把任务输出的数据保存下来，供 Dashboard 读取。

### 2.5 Kubernetes 部署命令

构建镜像：

```bash
docker build -t hytorch-demo:latest .
```

应用资源：

```bash
kubectl apply -k deploy/k8s
```

查看资源：

```bash
kubectl get all -n hytorch-demo
```

端口转发：

```bash
kubectl port-forward -n hytorch-demo svc/hytorch-serving 8000:8000
kubectl port-forward -n hytorch-demo svc/hytorch-grpc-serving 50051:50051
kubectl port-forward -n hytorch-demo svc/hytorch-dashboard 8010:8010
```

访问：

```text
http://127.0.0.1:8000/demo
http://127.0.0.1:8010/train
127.0.0.1:50051
```

## 3. Kubeflow 如何调度任务算子

新增目录：

```text
deploy/kubeflow/
```

包含文件：

| 文件 | 作用 |
| --- | --- |
| `hytorch_pipeline.py` | Kubeflow Pipelines 示例 |
| `README.md` | 编译和提交说明 |

### 3.1 Pipeline 结构

`hytorch_pipeline.py` 定义了三个组件：

| 组件 | 作用 |
| --- | --- |
| `generate_demo_run` | 调用 `examples/phase4_dashboard_demo.py` 生成训练 run 数据 |
| `validate_metrics` | 检查 `metrics.jsonl` 是否存在并包含 epoch 指标 |
| `write_dashboard_hint` | 生成 Markdown 报告，说明 Dashboard 访问地址和指标摘要路径 |

Pipeline 表达的流程是：

```text
生成训练指标 -> 校验指标文件 -> 输出 Dashboard 报告提示
```

这就是“框架结合 Kubeflow 调度任务算子”的最小可展示版本。

### 3.2 编译 Pipeline

在安装了 Kubeflow Pipelines SDK 的环境中运行：

```bash
python deploy/kubeflow/hytorch_pipeline.py
```

会生成：

```text
hytorch_pipeline.yaml
```

之后可以在 Kubeflow Pipelines UI 中上传该 YAML。

## 4. 本项目新增文件作用总览

```text
Dockerfile
  构建统一 HyTorch 运行镜像。

.dockerignore
  排除本地缓存、大数据集、临时产物，避免镜像过大。

docker-compose.yml
  本地同时启动 HTTP 推理服务、gRPC 推理服务和 Dashboard，也可运行 demo 数据生成任务。

scripts/start_serving.sh
  容器或本机启动 HTTP 推理服务。

scripts/start_grpc_serving.sh
  容器或本机启动 gRPC 推理服务。

scripts/start_dashboard.sh
  容器或本机启动 Web 训练可视化 Dashboard。

scripts/generate_demo_run.sh
  生成 Dashboard 可展示的训练 run 数据。

scripts/validate_deploy.sh
  运行语法检查、单元测试、Docker/Kubernetes 可选验证。

deploy/k8s/
  Kubernetes 服务、存储、任务调度资源。

deploy/kubeflow/
  Kubeflow Pipeline 示例。

docs/docker_kubernetes_kubeflow_guide.md
  中文部署说明和答辩材料。
```

## 5. 本地验证命令

Python 语法检查：

```bash
/Users/MR/.pyenv/versions/3.14.3/bin/python -m py_compile \
  serving/server.py \
  serving/grpc_server.py \
  serving/grpc_client.py \
  serving/train_dashboard.py \
  examples/phase4_dashboard_demo.py \
  deploy/kubeflow/hytorch_pipeline.py
```

单元测试：

```bash
MPLCONFIGDIR=/private/tmp/mplconfig \
/Users/MR/.pyenv/versions/3.14.3/bin/python -m unittest \
  tests.test_deploy_artifacts \
  tests.test_train_dashboard_visualization \
  tests.test_phase4_dashboard \
  -v
```

Docker Compose 配置检查：

```bash
docker compose config
```

Docker 镜像构建：

```bash
docker build -t hytorch-demo:latest .
```

Kubernetes dry-run：

```bash
kubectl apply --dry-run=client -k deploy/k8s
```

一键验证脚本：

```bash
PYTHON_BIN=/Users/MR/.pyenv/versions/3.14.3/bin/python bash scripts/validate_deploy.sh
```

## 6. 答辩时可以怎么解释

可以按下面逻辑说明：

1. **Docker 封装运行环境**

   项目原来需要手动安装 Python 依赖并手动启动服务。现在用 Dockerfile 把 HyTorch 框架、HTTP 推理服务、gRPC 推理服务、Dashboard 和 demo 训练任务封装到一个镜像中，保证不同机器上的运行环境一致。

2. **Kubernetes 管理服务**

   HTTP 推理服务、gRPC 推理服务和 Dashboard 都被封装成 Deployment，由 Kubernetes 保证持续运行；Service 提供稳定访问入口；PVC 保存训练 run 数据；Job/CronJob 负责执行一次性或周期性训练任务。

3. **Kubeflow 调度任务算子**

   Kubeflow Pipeline 把训练数据生成、指标校验和报告输出拆成多个组件。每个组件可以理解为一个任务算子，由 Kubeflow 负责调度、记录和编排。

4. **与 HyTorch 框架结合**

   训练任务输出统一的 `metrics.jsonl`，Dashboard 从同一份 `runs/` 数据读取 loss、accuracy、权重分布、梯度分布和热图，实现从训练任务到 Web 可视化的闭环。

最终可以总结为：

```text
HyTorch 训练/推理能力
  -> Docker 统一封装
  -> Kubernetes 管理长期服务与训练任务
  -> Kubeflow 编排训练算子
  -> Dashboard 展示训练指标
```
