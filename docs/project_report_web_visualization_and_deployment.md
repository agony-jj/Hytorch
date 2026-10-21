# HyTorch Web 可视化与工程化部署项目报告说明

本文档用于给队友理解当前项目中“Web 端实时可视化训练界面”和“Docker / Kubernetes / Kubeflow 工程化部署”两部分工作，也可以直接改写进项目报告、结题报告或答辩稿。

对应任务书中的两个重点要求：

```text
（3）完成 web 端实时可视化训练界面，实时展示关键训练指标，
如损失函数值、准确率等，并通过图表展示权重分布和梯度变化、
图像热图等等的可视化手段。

（5）框架结构优化：Docker 封装服务和 Kubernetes 管理服务，
Kubeflow 与框架结合调度任务算子。
```

## 1. 本部分工作的总体目标

原始 HyTorch 项目主要是一个本地深度学习框架，用户需要在本机配置 Python 环境、运行训练脚本、手动查看输出结果。为了让框架更接近完整工程项目，本阶段补充了两类能力：

1. 训练过程可视化能力。
2. 框架部署与任务调度能力。

训练过程可视化解决的是“训练过程是否直观可观察”的问题。模型训练过程中会产生 loss、accuracy、val_loss、val_accuracy、梯度范数、权重分布等数据，如果只在终端打印，很难判断训练状态、收敛趋势和不同实验之间的差异。因此项目中新增了 Web 训练可视化 Dashboard，用浏览器页面实时展示训练指标曲线、诊断指标、分布图和多 run 对比结果。

工程化部署解决的是“别人是否能复用和部署我们的框架”的问题。只把代码放在本地运行，不能说明框架具有工程落地能力。因此项目中新增了 Docker、Kubernetes 和 Kubeflow 相关文件，用于把 HyTorch 推理服务、Web 可视化 Dashboard 和训练任务封装为可运行、可管理、可调度的服务和任务。

可以总结为：

```text
HyTorch 核心框架负责训练与推理；
MetricRecorder / run_inspector 负责记录和解析训练指标；
Web Dashboard 负责可视化展示训练过程；
Docker 负责统一运行环境；
Kubernetes 负责管理服务和任务；
Kubeflow 负责编排机器学习训练流水线。
```

## 2. 当前实现的整体架构

项目当前可以按下面的层次理解：

```mermaid
flowchart TD
    A["HyTorch 核心框架"] --> B["Trainer / Evaluator"]
    B --> C["MetricRecorder 记录训练日志"]
    C --> D["runs/run_id/metrics.jsonl"]
    D --> E["run_inspector 解析指标数据"]
    E --> F["Flask Dashboard API"]
    F --> G["Web 训练可视化页面"]

    A --> H["serving/server.py 推理服务"]
    G --> I["Docker 容器封装"]
    H --> I
    I --> J["Kubernetes Deployment / Service"]
    D --> K["Kubernetes Job / CronJob"]
    K --> L["Kubeflow Pipeline 训练任务算子"]
```

这个架构说明：

- HyTorch 框架本身仍然是核心。
- 训练过程中的指标会被统一写入 `runs/` 目录。
- Dashboard 不直接侵入训练逻辑，而是读取统一的 run 数据。
- Docker 把推理服务、Dashboard 和训练任务封装成统一镜像。
- Kubernetes 用 Deployment、Service、Job、CronJob 管理服务和任务。
- Kubeflow Pipeline 把训练、验证、结果输出组织成机器学习流水线。

## 3. Web 端训练可视化部分

### 3.1 为什么要做 Web 可视化

深度学习训练过程通常包含多个动态变化指标，例如：

- 训练损失 loss。
- 训练准确率 accuracy。
- 验证集损失 val_loss。
- 验证集准确率 val_accuracy。
- 梯度范数 gradient norm。
- 权重分布 weight distribution。
- 不同训练实验之间的指标差异。

如果只在终端输出这些数值，用户很难快速判断：

- 模型是否在正常收敛。
- 是否出现过拟合。
- 梯度是否异常。
- 不同训练配置哪个效果更好。
- 数据增强、量化、模型结构变化是否带来提升。

因此项目实现了 Web Dashboard，将训练指标以图表方式展示出来，方便开发者和使用者观察训练过程。

### 3.2 Web 可视化实现思路

Web 可视化不是直接读取终端输出，而是建立在统一训练日志系统之上。

训练时，`MetricRecorder` 会把每个 epoch 或 batch 的指标写入：

```text
runs/
  run_id/
    config.json
    metrics.jsonl
    summary.json
```

其中：

| 文件 | 作用 |
| --- | --- |
| `config.json` | 保存本次训练配置，例如 epoch、batch size、学习率等 |
| `metrics.jsonl` | 按行保存训练过程指标，是曲线绘制的数据来源 |
| `summary.json` | 保存训练完成后的总结信息 |

Dashboard 后端通过 `hytorch/run_inspector.py` 解析这些文件，然后通过 Flask API 提供给前端页面。前端再使用 HTML、CSS、JavaScript 和 Canvas 绘制曲线和图表。

### 3.3 Web 可视化相关文件

当前 Web 可视化主要涉及以下文件：

| 文件 | 作用 |
| --- | --- |
| `serving/train_dashboard.py` | Flask 后端服务，提供页面和训练指标 API |
| `serving/templates/train_dashboard.html` | Dashboard 页面结构 |
| `serving/static/train_dashboard.css` | Dashboard 页面样式 |
| `serving/static/train_dashboard.js` | Dashboard 前端交互和图表绘制逻辑 |
| `hytorch/run_inspector.py` | 读取、解析、对比训练 run 数据 |
| `examples/phase4_dashboard_demo.py` | 生成示例训练 run，用于演示 Dashboard |
| `tests/test_phase4_dashboard.py` | Dashboard 基础 API 和 run 数据解析测试 |
| `tests/test_train_dashboard_visualization.py` | Web 可视化区域和诊断指标测试 |

### 3.4 Dashboard 具备的功能

当前 Dashboard 支持：

- 查看历史训练 run。
- 展示单个 run 的训练曲线。
- 展示 loss、accuracy、val_loss、val_accuracy 等关键指标。
- 展示梯度范数等训练诊断指标。
- 支持多个 run 的指标对比。
- 支持导出 Markdown 格式的对比报告。
- 支持通过浏览器访问训练过程数据。

页面访问地址：

```text
http://127.0.0.1:8010/train
```

本地启动命令：

```bash
python examples/phase4_dashboard_demo.py --runs-dir runs/phase4_dashboard_demo
python serving/train_dashboard.py --runs_dir runs/phase4_dashboard_demo --host 127.0.0.1 --port 8010
```

### 3.5 报告中可以这样描述 Web 可视化

项目报告中可以写：

```text
本项目在 HyTorch 框架中补充了 Web 端训练可视化模块。训练过程中，框架通过 MetricRecorder 将 loss、accuracy、val_loss、val_accuracy、训练耗时、吞吐率、梯度范数等指标统一记录到 runs 目录下的 metrics.jsonl 文件中。随后，run_inspector 模块负责读取和解析这些训练日志，并由 Flask Dashboard 对外提供 API。前端页面通过浏览器实时展示关键训练指标曲线，同时支持多次训练 run 的对比和 Markdown 报告导出。

该模块使用户不再只能通过终端输出观察训练状态，而是可以在 Web 页面中直观看到模型收敛趋势、验证效果和不同实验之间的差异，提高了框架的可用性和实验分析效率。
```

## 4. Docker 封装服务部分

### 4.1 Docker 的作用

Docker 的核心作用是统一运行环境。

如果没有 Docker，其他人要运行我们的框架，需要手动安装 Python、依赖库、Flask、NumPy 等环境，并且还可能出现版本不一致的问题。Docker 将代码、依赖和启动命令封装到一个镜像中，使别人可以用统一方式运行项目。

在本项目中，Docker 封装了三个主要能力：

1. HyTorch 推理服务。
2. Web 训练可视化 Dashboard。
3. 示例训练 run 数据生成任务。

### 4.2 Docker 相关文件

| 文件 | 作用 |
| --- | --- |
| `Dockerfile` | 定义项目镜像构建方式，安装依赖并复制项目代码 |
| `.dockerignore` | 排除缓存、临时文件、训练输出等不需要进入镜像的内容 |
| `docker-compose.yml` | 定义本地多服务启动方式 |
| `scripts/start_serving.sh` | 启动 HyTorch 推理服务 |
| `scripts/start_dashboard.sh` | 启动 Web Dashboard |
| `scripts/generate_demo_run.sh` | 生成示例训练 run 数据 |
| `scripts/validate_deploy.sh` | 执行部署相关验证命令 |

### 4.3 Docker Compose 中的服务

`docker-compose.yml` 中定义了三个服务：

| 服务名 | 作用 | 入口 |
| --- | --- | --- |
| `serving` | 启动推理 HTTP 服务 | `scripts/start_serving.sh` |
| `dashboard` | 启动 Web 训练可视化界面 | `scripts/start_dashboard.sh` |
| `train-demo` | 生成 Dashboard 示例训练数据 | `scripts/generate_demo_run.sh` |

其中：

- `serving` 对应任务是模型推理。
- `dashboard` 对应任务是训练可视化展示。
- `train-demo` 对应任务是模拟训练输出，生成可视化数据。

### 4.4 Docker 本地使用方式

构建镜像：

```bash
docker build -t hytorch-demo:latest .
```

启动推理服务和 Dashboard：

```bash
docker compose up serving dashboard
```

生成 demo 数据：

```bash
docker compose run --rm train-demo
```

访问页面：

```text
推理服务: http://127.0.0.1:8000/demo
Dashboard: http://127.0.0.1:8010/train
```

### 4.5 报告中可以这样描述 Docker

项目报告中可以写：

```text
为提升框架的可移植性和复用性，本项目使用 Docker 对 HyTorch 相关服务进行了封装。Dockerfile 负责构建统一运行镜像，将项目代码、Python 依赖、推理服务和训练可视化服务打包到同一环境中。docker-compose.yml 进一步定义了 serving、dashboard 和 train-demo 三类服务，分别对应模型推理、Web 可视化和训练数据生成。通过 Docker 封装后，其他用户无需手动配置复杂环境，只需要安装 Docker 即可按照统一命令启动项目服务。
```

## 5. Kubernetes 管理服务部分

### 5.1 Kubernetes 的作用

Docker 解决的是“如何封装并运行一个容器”的问题，而 Kubernetes 解决的是“如何管理多个容器和服务”的问题。

在实际服务器或集群环境中，服务需要长期运行，并且需要具备：

- 自动启动。
- 异常后自动重启。
- 稳定的服务访问入口。
- 配置管理。
- 存储管理。
- 训练任务调度。

因此项目中新增了 Kubernetes 部署文件，将 HyTorch 推理服务、Dashboard 服务和训练任务纳入 Kubernetes 管理。

### 5.2 Kubernetes 相关文件

Kubernetes 文件位于：

```text
deploy/k8s/
```

文件说明：

| 文件 | 作用 |
| --- | --- |
| `namespace.yaml` | 创建独立命名空间 `hytorch-demo` |
| `configmap.yaml` | 保存端口、模型路径、runs 数据目录等配置 |
| `pvc.yaml` | 创建持久化存储，用于保存训练 run 数据 |
| `serving-deployment.yaml` | 管理 HyTorch 推理服务 Pod |
| `serving-service.yaml` | 暴露推理服务访问入口 |
| `dashboard-deployment.yaml` | 管理 Web Dashboard Pod |
| `dashboard-service.yaml` | 暴露 Dashboard 服务访问入口 |
| `train-demo-job.yaml` | 执行一次训练数据生成任务 |
| `train-demo-cronjob.yaml` | 周期性生成或刷新训练数据 |
| `kustomization.yaml` | 统一组织所有 Kubernetes 资源 |

### 5.3 Kubernetes 中的服务关系

Kubernetes 中包含两类长期运行服务：

1. 推理服务 `hytorch-serving`。
2. 可视化服务 `hytorch-dashboard`。

也包含两类训练任务：

1. 一次性任务 `hytorch-train-demo`。
2. 周期性任务 `hytorch-train-demo-refresh`。

训练任务会把输出写入 PVC 持久化存储，Dashboard 挂载同一个存储目录，因此 Dashboard 可以读取训练任务生成的指标数据并展示。

可以理解为：

```text
Train Job / CronJob 生成 runs 数据
        ↓
PVC 持久化保存训练指标
        ↓
Dashboard Deployment 读取 runs 数据
        ↓
用户通过浏览器查看训练曲线
```

### 5.4 Kubernetes 使用方式

构建镜像：

```bash
docker build -t hytorch-demo:latest .
```

应用 Kubernetes 资源：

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
kubectl port-forward -n hytorch-demo svc/hytorch-dashboard 8010:8010
```

访问：

```text
http://127.0.0.1:8000/demo
http://127.0.0.1:8010/train
```

### 5.5 报告中可以这样描述 Kubernetes

项目报告中可以写：

```text
为进一步提升 HyTorch 框架的服务管理能力，本项目新增 Kubernetes 部署文件，将推理服务、训练可视化 Dashboard 和训练数据生成任务统一纳入集群管理。项目通过 Deployment 保证推理服务和 Dashboard 服务持续运行，通过 Service 提供稳定访问入口，通过 ConfigMap 管理端口和路径配置，通过 PVC 保存训练指标数据，通过 Job 和 CronJob 管理一次性或周期性训练任务。该设计使框架能够从本地脚本运行扩展到集群化部署环境，体现了框架结构优化和工程化管理能力。
```

## 6. Kubeflow 调度任务算子部分

### 6.1 Kubeflow 的作用

Kubeflow 是面向机器学习任务的流水线和调度平台。相比普通 Kubernetes Job，Kubeflow 更适合表达完整的机器学习工作流。

例如一次训练实验可以拆成多个步骤：

1. 生成训练 run 数据。
2. 检查训练指标是否有效。
3. 输出 Dashboard 访问提示或结果摘要。

这些步骤可以被看作不同的“任务算子”。Kubeflow Pipeline 可以把这些任务算子串成一个有依赖关系的流水线。

### 6.2 Kubeflow 相关文件

Kubeflow 文件位于：

```text
deploy/kubeflow/
```

| 文件 | 作用 |
| --- | --- |
| `hytorch_pipeline.py` | 定义 HyTorch 训练可视化 Pipeline |
| `README.md` | 说明 Kubeflow Pipeline 的安装、编译和运行方式 |

### 6.3 当前 Pipeline 的逻辑

当前 `hytorch_pipeline.py` 中定义了三个组件：

| 组件 | 作用 |
| --- | --- |
| `generate_demo_run` | 调用 `examples/phase4_dashboard_demo.py` 生成训练指标数据 |
| `validate_metrics` | 检查生成的 `metrics.jsonl` 是否存在 |
| `write_dashboard_hint` | 输出 Dashboard 访问提示 |

组件之间的关系为：

```text
generate_demo_run
        ↓
validate_metrics
        ↓
write_dashboard_hint
```

这说明 HyTorch 的训练脚本可以被封装成 Kubeflow Pipeline 中的任务算子，后续可以继续扩展为真实训练任务、模型评估任务、模型导出任务和部署任务。

### 6.4 报告中可以这样描述 Kubeflow

项目报告中可以写：

```text
本项目使用 Kubeflow Pipeline 对 HyTorch 训练任务进行了初步编排，将训练数据生成、指标验证和结果提示封装为可调度的任务算子。通过 Kubeflow，训练流程不再只是单个脚本，而是可以被组织为具有依赖关系的机器学习流水线。该设计为后续扩展自动训练、模型评估、模型导出和服务部署提供了基础，也体现了 HyTorch 框架与云原生机器学习调度平台结合的能力。
```

## 7. 别人是否可以使用我们的框架

可以，但需要区分“代码复用”和“在线访问”两个概念。

当前项目完成的是框架工程化封装，也就是说：

- 如果别人拿到项目代码，可以按文档运行。
- 如果别人拿到 Docker 镜像，可以直接启动服务。
- 如果部署到 Kubernetes 集群，别人可以通过服务地址访问推理服务和 Dashboard。
- 如果放到 Kubeflow 环境，别人可以运行训练流水线。

但这不等于现在全网用户都能直接访问。要让别人远程访问，还需要把服务部署到服务器、云平台或学校/团队的集群中，并开放对应端口或域名。

可以这样向队友解释：

```text
我们现在做的是让框架具备“可交付、可部署、可复用”的结构。别人只要拿到代码或镜像，就可以按照 Docker、Kubernetes 或 Kubeflow 的方式运行我们的框架。它不是简单的本地 demo，而是已经具备工程化部署入口。
```

## 8. 当前新增文件总览

### 8.1 Docker 与脚本

```text
Dockerfile
.dockerignore
docker-compose.yml
scripts/start_serving.sh
scripts/start_dashboard.sh
scripts/generate_demo_run.sh
scripts/validate_deploy.sh
```

### 8.2 Kubernetes

```text
deploy/k8s/namespace.yaml
deploy/k8s/configmap.yaml
deploy/k8s/pvc.yaml
deploy/k8s/serving-deployment.yaml
deploy/k8s/serving-service.yaml
deploy/k8s/dashboard-deployment.yaml
deploy/k8s/dashboard-service.yaml
deploy/k8s/train-demo-job.yaml
deploy/k8s/train-demo-cronjob.yaml
deploy/k8s/kustomization.yaml
```

### 8.3 Kubeflow

```text
deploy/kubeflow/hytorch_pipeline.py
deploy/kubeflow/README.md
```

### 8.4 文档与测试

```text
docs/docker_kubernetes_kubeflow_guide.md
docs/project_report_web_visualization_and_deployment.md
tests/test_deploy_artifacts.py
```

## 9. 当前验证情况

已经完成的验证：

```text
Python 语法检查：通过
部署文件测试：通过
训练 Dashboard 回归测试：通过
docker compose config：通过
kubectl kustomize deploy/k8s：通过
```

测试结果：

```text
Ran 10 tests
OK
```

当前环境中未完全完成的验证：

```text
docker build 未真正构建成功
原因：本机 Docker daemon 没有启动，无法连接 /Users/MR/.docker/run/docker.sock

kubectl apply --dry-run=client -k deploy/k8s 未完全执行成功
原因：本机没有可用 Kubernetes API，localhost:8080 connection refused
```

但是 Kubernetes 清单已经可以通过：

```bash
kubectl kustomize deploy/k8s
```

离线渲染成功，说明资源文件之间的组织结构是正确的。后续只需要在 Docker Desktop 和本地 Kubernetes 集群启动后，再运行：

```bash
bash scripts/validate_deploy.sh
```

即可继续完成真实环境验证。

## 10. 项目报告可直接使用的完整段落

下面这段可以直接放进项目报告中，再根据篇幅删减。

```text
本项目围绕 HyTorch 深度学习框架，进一步补充了训练过程可视化与工程化部署能力。在训练可视化方面，框架通过 MetricRecorder 统一记录训练过程中的 loss、accuracy、val_loss、val_accuracy、训练耗时、吞吐率、梯度范数等关键指标，并将指标保存到 runs 目录下的 metrics.jsonl 文件中。随后，run_inspector 模块负责解析训练日志，Flask Dashboard 负责提供 Web API 和页面入口，前端页面通过图表方式展示训练曲线、诊断指标和多次训练 run 的对比结果。该模块使用户可以通过浏览器实时观察模型训练状态，直观判断模型收敛趋势、验证效果和实验差异。

在工程化部署方面，项目新增 Dockerfile、docker-compose.yml、Kubernetes 资源清单和 Kubeflow Pipeline 示例。Docker 用于封装 HyTorch 推理服务、Web Dashboard 和训练数据生成任务，解决环境依赖不一致的问题；Kubernetes 使用 Deployment、Service、ConfigMap、PVC、Job 和 CronJob 对推理服务、可视化服务和训练任务进行统一管理；Kubeflow Pipeline 将训练数据生成、指标验证和结果输出封装为可调度的任务算子，体现了框架与机器学习流水线平台结合的能力。

通过上述改进，HyTorch 不再只是一个只能在本地运行的教学型框架，而是具备了训练指标可观察、服务可封装、任务可调度、环境可复现的工程化能力。其他用户在获得项目代码或 Docker 镜像后，可以按照文档使用 Docker Compose 在本地运行，也可以将服务部署到 Kubernetes 集群，并进一步使用 Kubeflow 组织训练流水线。
```

## 11. 答辩时可以怎么讲

如果老师问“Web 可视化做了什么”，可以回答：

```text
我们不是简单做了一个静态页面，而是把训练过程中的指标统一记录到 metrics.jsonl，再通过后端解析和前端图表展示。Dashboard 可以展示 loss、accuracy、验证指标、梯度范数等训练状态，也支持多个 run 对比和报告导出，因此能帮助用户分析训练是否收敛、是否过拟合以及不同实验配置的效果差异。
```

如果老师问“Docker 的意义是什么”，可以回答：

```text
Docker 的意义是把框架运行环境、依赖和启动入口统一封装起来。这样别人不用手动配置 Python 环境和依赖，只要有 Docker，就可以按照统一命令启动推理服务和训练可视化界面，提升了项目的可复现性和可交付性。
```

如果老师问“Kubernetes 管理了什么”，可以回答：

```text
Kubernetes 主要管理两个长期运行服务和训练任务。长期运行服务包括 HyTorch 推理服务和 Web Dashboard，可通过 Deployment 保证运行，通过 Service 提供稳定访问入口。训练任务通过 Job 或 CronJob 执行，输出数据保存到 PVC 中，再由 Dashboard 读取展示。
```

如果老师问“Kubeflow 和框架怎么结合”，可以回答：

```text
我们将 HyTorch 的训练脚本封装成 Kubeflow Pipeline 中的任务组件，例如生成训练 run、验证指标文件、输出 Dashboard 提示。这样训练流程就可以从单个脚本升级为可编排、可调度、可扩展的机器学习流水线。后续还可以继续加入模型评估、模型导出和自动部署步骤。
```

如果老师问“别人能不能用你们的框架”，可以回答：

```text
可以。当前项目已经提供 Docker、Kubernetes 和 Kubeflow 的部署入口。别人拿到代码或镜像后，可以用 Docker Compose 在本地启动服务，也可以部署到 Kubernetes 集群。如果有 Kubeflow 环境，还可以运行训练流水线。因此我们的项目不只是本地代码，而是具备了被别人部署和复用的工程结构。
```

## 12. 队友理解时的重点

队友可以按下面的顺序理解这部分内容：

1. 先理解训练数据从哪里来：`MetricRecorder` 写入 `runs/`。
2. 再理解 Web 页面怎么看数据：`run_inspector` 解析，`train_dashboard.py` 提供 API。
3. 再理解 Docker 做什么：把推理服务、Dashboard 和训练任务封装成可运行镜像。
4. 再理解 Kubernetes 做什么：管理长期服务和训练任务。
5. 最后理解 Kubeflow 做什么：把训练过程封装成可调度流水线。

最简单的一句话：

```text
Web 可视化让训练过程看得见，Docker 让项目跑得起来，Kubernetes 让服务管得住，Kubeflow 让训练任务调得动。
```

