# HyTorch ONNX Serving、Web 可视化与 Docker 封装实现说明

本文档用于帮助组员快速理解当前项目已经完成的几个重要工程模块，方便撰写项目报告、结题材料和答辩讲稿。

本文重点说明三部分：

1. ONNX 与 Serving：模型如何导出、如何变成 HTTP 推理服务。
2. Web 训练可视化：训练指标如何记录、解析并在浏览器中展示。
3. Docker 封装：项目服务如何被打包成可复用、可部署的工程形态。

可以用一句话概括目前的工作：

```text
我们不仅实现了 HyTorch 的训练与推理能力，还补充了模型导出、服务化调用、
训练过程可视化和容器化部署，使框架从本地代码进一步扩展为可观察、可调用、
可部署的工程化深度学习框架。
```

## 1. 项目整体理解

HyTorch 原本是一个轻量级深度学习框架，核心目标是实现类似 PyTorch 的自动求导、网络层、优化器和训练流程。为了让它更接近一个完整的工程项目，本阶段在原有框架基础上增加了三个方向的能力：

| 方向 | 解决的问题 | 对应成果 |
| --- | --- | --- |
| ONNX | 模型如何导出为通用格式 | `hytorch/onnx.py` |
| Serving | 模型如何通过网络接口被调用 | `serving/server.py`、`serving/predictor.py` |
| Web 可视化 | 训练过程如何被实时观察和分析 | `serving/train_dashboard.py`、前端页面 |
| Docker 封装 | 别人如何稳定复现和部署我们的服务 | `Dockerfile`、`docker-compose.yml` |

整体链路可以理解为：

```mermaid
flowchart TD
    A["HyTorch 模型训练"] --> B["MetricRecorder 记录训练指标"]
    B --> C["runs/metrics.jsonl"]
    C --> D["Web Dashboard 可视化训练过程"]

    A --> E["模型保存 model.json + weights.npz"]
    E --> F["Predictor 本地推理封装"]
    F --> G["Flask Serving HTTP 接口"]
    G --> H["浏览器 / curl / Client SDK 调用"]

    A --> I["ONNX 导出"]
    I --> J["ONNX Runtime 校验"]

    D --> K["Docker 镜像封装"]
    G --> K
    K --> L["docker compose / Kubernetes 部署"]
```

也就是说：

- ONNX 负责解决模型格式标准化问题。
- Serving 负责解决模型服务化调用问题。
- Web Dashboard 负责解决训练过程可视化问题。
- Docker 负责解决环境统一和部署复现问题。

## 2. ONNX 模块实现情况

### 2.1 为什么要做 ONNX

HyTorch 自己训练出来的模型默认只能在 HyTorch 框架内部运行。如果希望模型能够被其他推理引擎或框架识别，就需要导出成一种通用格式。

ONNX 是一种开放的神经网络模型交换格式。将 HyTorch 模型导出为 ONNX 后，可以用 ONNX Runtime 等工具进行推理验证，也为后续跨平台部署提供基础。

报告中可以这样写：

```text
ONNX 模块的作用是将 HyTorch 内部的动态计算图导出为标准 ONNX 静态图，
从而提高模型的通用性和跨框架部署能力。项目通过执行一次前向传播获得计算图，
再沿着输出变量的 creator 链反向收集 Function，最后将 HyTorch Function 映射为 ONNX 节点。
```

### 2.2 ONNX 相关文件

| 文件 | 作用 |
| --- | --- |
| `hytorch/onnx.py` | ONNX 导出、加载、保存、校验、节点查看和简单节点编辑 |
| `tests/test_onnx_export.py` | ONNX 导出和校验测试 |
| `examples/onnx_advanced_demo.py` | ONNX 功能演示脚本 |
| `docs/onnx_serving_implementation.md` | ONNX 与 Serving 的详细实现文档 |
| `docs/midterm_report_onnx_serving.md` | 期中汇报版说明文档 |
| `docs/onnx_serving_defense_qa.md` | 答辩问答准备文档 |

### 2.3 ONNX 导出的核心流程

HyTorch 是动态计算图框架，模型执行前向传播时才会产生真实计算路径。ONNX 是静态图格式，需要提前把计算过程整理成节点。

当前导出流程如下：

```text
准备一个样例输入 inputs
        ↓
执行一次 model(inputs)
        ↓
得到输出 Variable
        ↓
从输出 Variable 沿 creator 链反向收集所有 Function
        ↓
按照 generation 排序，恢复前向传播顺序
        ↓
将 HyTorch Function 映射为 ONNX Node
        ↓
将权重 Parameter 转换为 ONNX initializer
        ↓
生成 onnx.GraphProto 和 onnx.ModelProto
        ↓
保存为 .onnx 文件
```

对应核心 API：

```python
hytorch.onnx.export(
    model,
    inputs,
    path,
    input_names=("input",),
    output_names=("output",),
    opset_version=13,
    dynamic_batch=True,
)
```

### 2.4 当前支持的 ONNX 能力

当前 ONNX 模块已经支持：

- HyTorch MLP 模型导出。
- HyTorch CNN 模型导出。
- 动态 batch 维度。
- ONNX 模型 `load`、`save`、`check`。
- 打印 ONNX 节点信息。
- 获取 ONNX 节点元信息。
- 添加 Identity 节点用于图编辑演示。
- 删除指定 ONNX 节点用于图编辑演示。
- PyTorch 模型转 ONNX。
- PyTorch 自定义 symbolic 算子导出演示。
- 遇到不支持算子时抛出清晰错误。

支持的部分算子映射：

| HyTorch Function | ONNX Node |
| --- | --- |
| `Linear` | `Gemm` / `MatMul` |
| `MatMul` | `MatMul` |
| `ReLU` | `Relu` |
| `Sigmoid` | `Sigmoid` |
| `Tanh` | `Tanh` |
| `Conv2d` | `Conv` |
| `Pooling` | `MaxPool` |
| `AveragePooling` | `AveragePool` |
| `Reshape` | `Reshape` |
| `Transpose` | `Transpose` |
| `Add/Sub/Mul/Div` | `Add/Sub/Mul/Div` |

### 2.5 当前边界

需要在报告中实事求是地说明：

```text
当前 ONNX 模块属于 v1 版本，主要支持单输入、单输出、推理图导出。
它已经能够覆盖 MLP、CNN 和常见基础算子，但还没有完整覆盖 Transformer、
Attention、Embedding、BMM、Mask 等复杂结构，也不导出训练图和反向传播图。
```

这不是缺点，而是阶段边界。可以解释为：

```text
本阶段重点验证 HyTorch 动态图到 ONNX 静态图的导出链路是否可行，
因此优先支持基础网络结构和常见算子，为后续扩展复杂模型导出打基础。
```

## 3. Serving 模块实现情况

### 3.1 为什么要做 Serving

模型在本地能推理，只说明它能被当前 Python 程序调用。但真实应用中，模型往往需要被网页、其他服务或远程客户端访问。

Serving 的作用就是把本地模型预测函数封装为 HTTP 服务，使外部可以通过接口调用模型。

报告中可以这样写：

```text
Serving 模块将 HyTorch 模型推理能力封装为 HTTP 服务，使模型不再局限于本地 Python 代码调用，
而是可以通过 `/predict` 接口被浏览器、命令行工具或其他系统远程访问。
```

### 3.2 Serving 相关文件

| 文件 | 作用 |
| --- | --- |
| `serving/predictor.py` | 模型加载和本地预测封装 |
| `serving/server.py` | Flask HTTP 服务入口 |
| `serving/client.py` | 客户端 SDK，用于调用 Serving 接口 |
| `serving/schema.py` | 请求校验、错误码和响应格式 |
| `serving/metrics.py` | 请求次数、成功失败数、延迟统计 |
| `serving/logger.py` | 请求日志记录 |
| `serving/templates/demo.html` | 浏览器预测演示页面 |
| `serving/static/demo.css` | 浏览器 demo 样式 |
| `serving/static/demo.js` | 浏览器 demo 交互逻辑 |
| `serving/tests/` | Serving 相关测试 |

### 3.3 Serving 总体结构

Serving 的设计将“模型推理逻辑”和“HTTP 服务逻辑”分开：

```text
model.json + weights.npz
        ↓
Predictor.load()
        ↓
构建 HyTorch MLP 模型并加载权重
        ↓
Predictor.predict(input)
        ↓
Flask Server 调用 Predictor
        ↓
/predict 返回 JSON 预测结果
```

其中：

- `Predictor` 只负责模型加载、权重加载和推理。
- `server.py` 负责 HTTP 路由、请求解析、错误处理、日志和 metrics。

这种分层设计的好处是：

```text
模型预测逻辑和网络接口逻辑解耦，后续如果换成其他服务框架，
Predictor 仍然可以复用。
```

### 3.4 模型文件格式

当前 Serving 使用两个文件描述模型：

```text
model.json   保存模型结构
weights.npz  保存模型权重
```

示例 `model.json`：

```json
{
  "model_name": "demo_mlp",
  "model_version": "1.0",
  "input_size": 4,
  "layers": [
    {"type": "Linear", "out_size": 5, "activation": "relu"},
    {"type": "Linear", "out_size": 3, "activation": null}
  ]
}
```

当前 Serving v1 支持基于 Linear 层的 MLP 模型重建，激活函数支持：

- `relu`
- `sigmoid`
- `tanh`
- `null`

### 3.5 HTTP 接口

当前 Serving 提供以下接口：

| 接口 | 方法 | 作用 |
| --- | --- | --- |
| `/` | GET | 跳转到浏览器 demo 页面 |
| `/demo` | GET | 浏览器模型预测演示页面 |
| `/ping` | GET | 检查服务是否可连通 |
| `/health` | GET | 检查模型是否加载成功 |
| `/predict` | POST | 执行模型预测 |
| `/metrics` | GET | 查看请求统计和延迟 |

### 3.6 `/predict` 调用流程

请求示例：

```json
{
  "request_id": "demo001",
  "input": [0.1, 0.2, 0.3, 0.4]
}
```

响应示例：

```json
{
  "code": 0,
  "message": "ok",
  "request_id": "demo001",
  "prediction": [0.12, 0.75, 0.13],
  "label": 1,
  "time_ms": 1.62
}
```

内部流程：

```text
接收 HTTP POST 请求
        ↓
解析 JSON 请求体
        ↓
校验 input 是否存在、格式是否正确、维度是否匹配
        ↓
调用 Predictor.predict()
        ↓
HyTorch 模型执行前向传播
        ↓
统计推理耗时
        ↓
记录 metrics 和日志
        ↓
返回 JSON 响应
```

### 3.7 错误处理与可观测性

Serving 不仅能正常预测，也处理了异常输入。例如：

- 请求不是 JSON。
- 输入为空。
- 输入维度不对。
- 模型没有加载。
- 推理过程异常。

错误码设计：

| 错误码 | 含义 |
| --- | --- |
| `0` | 成功 |
| `4001` | 输入格式错误 |
| `4002` | 输入维度错误 |
| `4003` | 非 JSON 请求 |
| `5001` | 模型预测失败 |
| `5002` | 模型未加载 |
| `5003` | 服务内部错误 |

`/metrics` 接口可以返回服务运行指标：

```json
{
  "total_requests": 1,
  "success_requests": 1,
  "failed_requests": 0,
  "avg_latency_ms": 1.6275,
  "max_latency_ms": 1.6275
}
```

这说明 Serving 模块不仅实现了接口调用，还具备基本服务可观测性。

### 3.8 INT8 量化 Serving

项目中还加入了教学型 INT8 权重量化流程：

```text
FP32 weights.npz
        ↓
计算每个权重数组的 scale
        ↓
保存 int8 权重和 scale
        ↓
得到 weights_int8.npz
        ↓
Serving 使用 --quantized 加载
```

启动 INT8 权重服务的命令：

```bash
python serving/server.py \
  --model_json model.json \
  --model_npz weights_int8.npz \
  --quantized \
  --host 127.0.0.1 \
  --port 8000
```

需要说明边界：

```text
当前 INT8 是权重存储量化，推理时会反量化回 float32 复用现有 HyTorch 算子。
它主要用于展示 FP32 到 INT8 权重文件的压缩流程，还不是原生 INT8 矩阵乘 kernel。
```

## 4. Web 训练可视化实现情况

### 4.1 为什么要做 Web 可视化

训练深度学习模型时，只看终端输出不够直观。我们需要观察：

- loss 是否下降。
- accuracy 是否上升。
- 验证集指标是否稳定。
- 是否出现过拟合。
- 梯度是否异常。
- 不同实验 run 之间哪个更好。

Web 可视化模块的目标是把训练过程中的指标通过浏览器页面展示出来，让使用者能直观看到训练状态。

报告中可以这样写：

```text
Web 可视化模块将训练过程中产生的 loss、accuracy、val_loss、val_accuracy、
梯度范数、权重分布、梯度分布和热图等数据从日志文件中解析出来，
并通过浏览器页面进行可视化展示，使训练过程从终端文本输出变成可观察的交互式界面。
```

### 4.2 Web 可视化相关文件

| 文件 | 作用 |
| --- | --- |
| `serving/train_dashboard.py` | Flask Dashboard 后端服务 |
| `serving/templates/train_dashboard.html` | Dashboard 页面结构 |
| `serving/static/train_dashboard.css` | Dashboard 页面样式 |
| `serving/static/train_dashboard.js` | 前端交互和图表绘制逻辑 |
| `hytorch/run_inspector.py` | 读取、解析、对比训练 run 数据 |
| `examples/phase4_dashboard_demo.py` | 生成示例训练 run 数据 |
| `tests/test_phase4_dashboard.py` | Dashboard API 和 run 数据解析测试 |
| `tests/test_train_dashboard_visualization.py` | 可视化指标和诊断接口测试 |

### 4.3 训练指标数据来源

训练过程中，指标会被保存到统一的 run 目录：

```text
runs/
  run_id/
    config.json
    metrics.jsonl
    summary.json
```

三个文件的作用：

| 文件 | 作用 |
| --- | --- |
| `config.json` | 记录训练配置，如模型、数据集、epoch、batch size 等 |
| `metrics.jsonl` | 按行保存训练过程指标，是图表绘制的数据来源 |
| `summary.json` | 保存训练结束后的摘要结果 |

`metrics.jsonl` 中每一行都是一条 JSON 记录，可能包含：

- `loss`
- `accuracy`
- `val_loss`
- `val_accuracy`
- `epoch_time`
- `samples_per_sec`
- `global_grad_norm`
- `weight_histogram`
- `gradient_histogram`
- `weight_heatmap`

### 4.4 Dashboard 后端 API

`serving/train_dashboard.py` 提供的主要接口：

| 接口 | 作用 |
| --- | --- |
| `/train` | 返回训练 Dashboard 页面 |
| `/api/runs` | 获取所有训练 run 列表 |
| `/api/runs/<run_id>` | 获取指定 run 的配置、摘要和最后记录 |
| `/api/runs/<run_id>/metrics` | 获取指定 run 的指标曲线 |
| `/api/runs/<run_id>/latest` | 获取最新训练指标和诊断信息 |
| `/api/runs/<run_id>/diagnostics` | 获取梯度、权重分布和热图等诊断数据 |
| `/api/compare` | 对比多个 run 的指标 |
| `/api/report` | 导出 Markdown 对比报告 |

### 4.5 Dashboard 前端展示内容

当前 Dashboard 页面支持：

- 历史 run 列表。
- 当前 run 的 loss 曲线。
- 当前 run 的 accuracy 曲线。
- 验证指标展示。
- 最新训练指标卡片。
- 梯度范数曲线。
- 权重分布直方图。
- 梯度分布直方图。
- 权重热图。
- 多 run 对比。
- Markdown 报告导出。

测试中已经确认页面包含这些关键可视化区域：

```text
lossChart
accuracyChart
weightHistogram
gradientHistogram
heatmapCanvas
```

### 4.6 Web 可视化运行方式

先生成示例训练数据：

```bash
python examples/phase4_dashboard_demo.py --runs-dir runs/phase4_dashboard_demo
```

启动 Dashboard：

```bash
python serving/train_dashboard.py \
  --runs_dir runs/phase4_dashboard_demo \
  --host 127.0.0.1 \
  --port 8010
```

浏览器访问：

```text
http://127.0.0.1:8010/train
```

### 4.7 Web 可视化的意义

这部分的意义不只是“做了一个网页”，而是让训练过程形成完整闭环：

```text
Trainer 训练模型
        ↓
MetricRecorder 记录指标
        ↓
run_inspector 解析指标
        ↓
Flask API 提供数据
        ↓
浏览器页面绘制图表
        ↓
用户分析训练状态
```

因此报告中应强调：

```text
Web 可视化模块将训练日志、指标解析和浏览器图表展示连接起来，
提升了框架的可观察性和实验分析效率。
```

## 5. Docker 封装实现情况

### 5.1 为什么要做 Docker

如果项目只能在某一个人的电脑上跑，就很难证明它具有工程复用价值。不同电脑上的 Python 版本、依赖库版本和系统环境可能不同，导致同样的代码运行结果不一致。

Docker 的作用是把运行环境、代码和启动命令封装成镜像，使其他人能够用统一方式运行项目。

报告中可以这样写：

```text
Docker 封装解决了项目环境复现和服务交付问题。通过 Dockerfile 将 HyTorch 框架代码、
Python 依赖、Serving 服务和 Dashboard 服务打包为统一镜像，其他用户只需要安装 Docker，
即可按照统一命令启动推理服务和训练可视化服务。
```

### 5.2 Docker 相关文件

| 文件 | 作用 |
| --- | --- |
| `Dockerfile` | 构建 HyTorch 项目镜像 |
| `.dockerignore` | 排除缓存、临时文件、训练输出等不需要进入镜像的内容 |
| `docker-compose.yml` | 本地多服务编排 |
| `scripts/start_serving.sh` | 容器内启动推理服务 |
| `scripts/start_dashboard.sh` | 容器内启动 Dashboard |
| `scripts/generate_demo_run.sh` | 容器内生成 demo run 数据 |
| `scripts/validate_deploy.sh` | 执行部署验证 |

### 5.3 Dockerfile 封装内容

当前 `Dockerfile` 的主要逻辑：

```text
使用 python:3.11-slim 作为基础镜像
        ↓
设置 Python 运行环境变量
        ↓
设置默认模型路径、端口和 runs 路径
        ↓
安装 bash
        ↓
安装 requirements.txt 中的 Python 依赖
        ↓
复制项目代码到 /app
        ↓
暴露 8000 和 8010 端口
        ↓
默认启动 Dashboard
```

暴露端口：

| 端口 | 作用 |
| --- | --- |
| `8000` | HyTorch Serving 推理服务 |
| `8010` | Web 训练可视化 Dashboard |

### 5.4 docker-compose 服务

`docker-compose.yml` 中定义了三个服务：

| 服务名 | 作用 | 启动入口 |
| --- | --- | --- |
| `serving` | 启动 HyTorch 推理服务 | `scripts/start_serving.sh` |
| `dashboard` | 启动 Web 训练可视化界面 | `scripts/start_dashboard.sh` |
| `train-demo` | 生成示例训练 run 数据 | `scripts/generate_demo_run.sh` |

服务关系：

```text
train-demo 生成 runs/phase4_dashboard_demo
        ↓
dashboard 挂载 ./runs:/app/runs 并读取指标

serving 挂载 model.json 和 weights.npz
        ↓
启动 /predict 推理服务
```

### 5.5 Docker 使用方式

构建镜像：

```bash
docker build -t hytorch-demo:latest .
```

启动推理服务和 Dashboard：

```bash
docker compose up serving dashboard
```

生成 demo 训练数据：

```bash
docker compose run --rm train-demo
```

访问：

```text
Serving:   http://127.0.0.1:8000/demo
Dashboard: http://127.0.0.1:8010/train
```

### 5.6 Docker 封装的意义

Docker 封装后，项目从“本地代码”变成了“可交付服务”：

- 队友可以用同样命令启动。
- 老师可以更容易复现实验。
- 服务可以进一步部署到服务器或 Kubernetes。
- 推理服务和 Dashboard 可以独立运行。
- 训练 run 数据可以通过 volume 持久化保存。

可以向队友这样解释：

```text
Docker 不是新算法，而是项目工程化能力。它让我们的框架更容易被别人运行、
验证和部署，是从实验代码走向可交付系统的重要一步。
```

## 6. Kubernetes 与 Kubeflow 补充说明

虽然本次重点是 Docker 封装，但项目中还进一步补充了 Kubernetes 和 Kubeflow 示例，用于体现任务书中的“框架结构优化”。

### 6.1 Kubernetes 文件

Kubernetes 文件位于：

```text
deploy/k8s/
```

主要资源：

| 文件 | 作用 |
| --- | --- |
| `namespace.yaml` | 创建 `hytorch-demo` 命名空间 |
| `configmap.yaml` | 保存端口、模型路径、runs 路径等配置 |
| `pvc.yaml` | 保存训练 run 数据 |
| `serving-deployment.yaml` | 管理推理服务 Pod |
| `serving-service.yaml` | 暴露推理服务 |
| `dashboard-deployment.yaml` | 管理 Dashboard Pod |
| `dashboard-service.yaml` | 暴露 Dashboard |
| `train-demo-job.yaml` | 一次性生成训练 run 数据 |
| `train-demo-cronjob.yaml` | 周期性生成训练 run 数据 |
| `kustomization.yaml` | 统一组织所有资源 |

可以这样理解：

```text
Docker 负责把服务装进容器；
Kubernetes 负责管理容器如何长期运行、如何暴露服务、如何保存数据、如何调度任务。
```

### 6.2 Kubeflow 文件

Kubeflow 文件位于：

```text
deploy/kubeflow/
```

主要文件：

| 文件 | 作用 |
| --- | --- |
| `hytorch_pipeline.py` | 定义 HyTorch 训练可视化 Pipeline |
| `README.md` | 说明 Pipeline 使用方式 |

当前 Pipeline 包含三个任务组件：

```text
generate_demo_run
        ↓
validate_metrics
        ↓
write_dashboard_hint
```

含义：

- `generate_demo_run`：生成训练指标数据。
- `validate_metrics`：检查 `metrics.jsonl` 是否存在。
- `write_dashboard_hint`：输出 Dashboard 查看提示。

报告中可以简单写：

```text
Kubeflow 部分将 HyTorch 的训练数据生成、指标验证和结果提示封装为可调度的 Pipeline 组件，
说明框架训练任务可以进一步扩展为机器学习流水线。
```

## 7. 当前验证情况

当前项目中已经补充了对应测试和验证脚本。

### 7.1 ONNX 测试

测试文件：

```text
tests/test_onnx_export.py
```

覆盖内容：

- MLP 导出 ONNX 后与 HyTorch 输出一致。
- CNN 导出 ONNX 后与 HyTorch 输出一致。
- 动态 batch 可用。
- 不支持算子时给出清晰错误。
- ONNX load / save / check / node info 可用。
- 添加和删除 Identity 节点后模型仍合法。
- PyTorch 模型转 ONNX。
- 自定义 symbolic 算子导出演示。

### 7.2 Serving 测试

测试目录：

```text
serving/tests/
```

主要覆盖：

- `Predictor` 模型加载和预测。
- HTTP 服务接口。
- 输入校验和错误响应。
- schema 格式。

### 7.3 Web Dashboard 测试

测试文件：

```text
tests/test_phase4_dashboard.py
tests/test_train_dashboard_visualization.py
```

主要覆盖：

- run 数据读取。
- 多 run 对比。
- Markdown 报告导出。
- `/train` 页面。
- `/api/runs`、`/api/compare`、`/api/report` 等 API。
- 最新指标接口。
- 诊断指标接口。
- loss、accuracy、权重直方图、梯度直方图、热图区域是否存在。

### 7.4 Docker / 部署测试

测试文件：

```text
tests/test_deploy_artifacts.py
```

主要覆盖：

- Dockerfile 是否引用 `requirements.txt`。
- Dockerfile 是否暴露 `8000` 和 `8010`。
- docker-compose 是否包含 `serving` 和 `dashboard` 入口。
- 脚本是否包含对应启动命令。
- Kubernetes 文件是否齐全。
- Kubeflow Pipeline 和说明文档是否存在。

验证脚本：

```bash
bash scripts/validate_deploy.sh
```

脚本会执行：

- Python 语法检查。
- 单元测试。
- `docker compose config`。
- Docker build。
- Kubernetes dry-run 或 kustomize 渲染。

需要注意：

```text
Docker build 需要本机 Docker daemon 已启动；
Kubernetes dry-run 需要本机可用 Kubernetes API；
如果环境未启动，脚本会提示原因，并尽可能完成离线检查。
```

## 8. 项目报告可直接使用的文字

下面这段可以直接放进项目报告，根据篇幅删减即可。

```text
本项目在 HyTorch 深度学习框架基础上，进一步完成了模型导出、服务化推理、训练过程可视化和容器化部署等工程扩展。在 ONNX 模块中，项目通过执行一次前向传播获取 HyTorch 动态计算图，再从输出变量沿 creator 链反向收集 Function，并按照 generation 排序恢复前向拓扑顺序，最终将 HyTorch Function 映射为 ONNX 节点，将模型参数转换为 initializer，生成标准 ONNX 模型。该模块支持 MLP、CNN、动态 batch、ONNX 模型校验、节点信息查看、简单节点编辑、PyTorch 转 ONNX 和自定义算子导出演示，为模型跨框架部署提供基础。

在 Serving 模块中，项目将 HyTorch 模型推理封装为 HTTP 服务。Predictor 负责读取 model.json 和 weights.npz，重建 MLP 模型并加载权重；Flask Server 负责提供 /ping、/health、/predict、/metrics 等接口，并实现输入校验、错误码、请求日志和延迟统计。通过 Serving，模型不再只能在本地 Python 程序中调用，而是可以被浏览器、命令行工具或其他系统通过 HTTP 请求远程访问。

在 Web 训练可视化模块中，项目通过 MetricRecorder 将训练过程中的 loss、accuracy、val_loss、val_accuracy、训练耗时、吞吐率、梯度范数、权重分布、梯度分布和热图等指标记录到 runs 目录下的 metrics.jsonl 文件中。随后，run_inspector 模块负责解析训练日志，train_dashboard.py 提供 Flask API 和页面入口，前端页面通过图表展示训练曲线、诊断指标和多 run 对比结果。该模块提升了训练过程的可观察性，使用户能够直观分析模型收敛情况、验证效果和不同实验配置之间的差异。

在 Docker 封装方面，项目新增 Dockerfile、docker-compose.yml 和服务启动脚本，将 HyTorch 推理服务、Web Dashboard 和示例训练数据生成任务封装为统一镜像和多个可启动服务。Dockerfile 负责安装依赖并复制项目代码，docker-compose.yml 定义 serving、dashboard 和 train-demo 三个服务，分别对应模型推理、训练可视化和示例 run 数据生成。通过 Docker 封装后，其他用户可以在统一环境中复现和运行项目，也为后续 Kubernetes 集群部署和 Kubeflow 训练流水线调度提供了基础。

综上，本项目不再只是一个本地运行的深度学习框架，而是具备了模型标准化导出、HTTP 服务化调用、训练过程可视化分析和容器化部署复现能力，体现了从算法框架到工程系统的完整扩展。
```

## 9. 答辩时可以怎么讲

### 9.1 老师问：ONNX 做了什么？

可以回答：

```text
ONNX 模块把 HyTorch 的动态计算图导出为标准 ONNX 静态图。我们通过样例输入执行一次前向传播，从输出变量沿 creator 链收集计算节点，再转换成 ONNX Node 和 initializer。导出后可以用 ONNX Runtime 校验结果，说明 HyTorch 模型可以转成通用模型格式。
```

### 9.2 老师问：Serving 做了什么？

可以回答：

```text
Serving 模块把本地模型预测封装成 HTTP 服务。Predictor 负责加载 model.json 和 weights.npz 并执行推理，Flask Server 提供 /predict、/health、/metrics 等接口。这样模型可以通过浏览器、curl 或客户端 SDK 调用，而不是只能在本地 Python 脚本里运行。
```

### 9.3 老师问：Web 可视化做了什么？

可以回答：

```text
Web 可视化模块读取训练过程中记录的 metrics.jsonl，将 loss、accuracy、验证指标、梯度范数、权重分布、梯度分布和热图等数据通过浏览器页面展示出来。它支持单个 run 的训练曲线，也支持多个 run 的指标对比和报告导出，方便分析训练效果。
```

### 9.4 老师问：Docker 封装有什么意义？

可以回答：

```text
Docker 封装的意义是统一运行环境和启动方式。我们把 HyTorch 代码、依赖、推理服务和 Dashboard 都打包进镜像，并用 docker-compose 定义 serving、dashboard 和 train-demo 服务。这样别人拿到代码后，不需要手动配置复杂环境，就可以用统一命令启动项目。
```

### 9.5 老师问：别人可以用我们的框架吗？

可以回答：

```text
可以。别人拿到项目代码或 Docker 镜像后，可以用 Docker Compose 启动推理服务和 Web Dashboard。如果部署到 Kubernetes 集群，还可以用 Kubernetes 管理服务运行和训练任务。当前项目已经具备被他人复现、部署和调用的工程入口。
```

## 10. 队友快速理解版

如果队友只想快速理解，可以记住下面几句话：

```text
ONNX：让 HyTorch 模型可以导出成通用模型格式。
Serving：让 HyTorch 模型可以通过 HTTP 接口被调用。
Web 可视化：让训练过程中的 loss、accuracy、梯度和权重变化能在网页上看到。
Docker：让服务和依赖被统一封装，别人可以按同样命令运行。
Kubernetes：让服务可以在集群中被长期管理。
Kubeflow：让训练任务可以被组织成机器学习流水线。
```

最核心的一句话：

```text
ONNX 解决模型格式问题，Serving 解决模型调用问题，Web 可视化解决训练观察问题，
Docker 解决环境复现和部署问题。
```

