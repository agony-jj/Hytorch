# 个人工作报告：框架完善与可视化指标扩展

## 1. 工作背景

根据组长当前安排，项目现阶段完成前四个阶段的内容已经基本满足当前分工要求。由于 Web 可视化界面组长已有实现，只是当前仓库这边尚未完全同步，因此本文不把完整 Web 前端界面作为本人主要工作成果重复说明。

本人完成的工作重点是：围绕 HyTorch 深度学习框架已有能力，补齐训练、指标、日志、保存、增强、量化、Serving 和可视化数据接口，使框架能够统一记录更多训练过程指标，并为后续 Web 可视化模块提供稳定的数据来源。

## 2. 我的主要工作内容

### 2.1 统一训练与指标记录接口

为了解决原来训练脚本分散、指标记录不统一的问题，新增并完善了统一训练基础设施：

- 新增 `hytorch/metrics.py`
- 新增 `hytorch/recorder.py`
- 新增 `hytorch/callbacks.py`
- 新增 `hytorch/training.py`
- 新增 `hytorch/serialization.py`

这些模块完成了以下能力：

- 统一训练入口 `Trainer`
- 统一验证入口 `Evaluator`
- 统一指标计算接口
- 统一训练日志记录接口 `MetricRecorder`
- 统一 run 目录结构
- 统一 `metrics.jsonl` 日志格式
- 统一模型 JSON+NPZ 保存和加载接口

训练后会自动形成如下目录：

```text
runs/
  run_id/
    config.json
    metrics.jsonl
    summary.json
    checkpoints/
    artifacts/
```

其中 `metrics.jsonl` 是后续训练曲线、实验对比和 Web 可视化的数据基础。

### 2.2 完善和新增可视化指标

原来的 `hytorch/visualizer.py` 主要支持本地 Matplotlib 绘图，核心指标集中在：

- loss
- accuracy / acc
- val_loss
- val_accuracy / val_acc
- 权重分布直方图
- 梯度分布直方图
- 梯度 L2 范数
- 卷积核热力图
- 混淆矩阵热力图

在前四阶段工作中，我新增并接入统一日志体系的指标包括：

| 新增指标 | 含义 | 来源模块 | 用途 |
| --- | --- | --- | --- |
| `batch_time` | 单个 batch 训练耗时 | `Trainer` | 分析训练过程耗时 |
| `epoch_time` | 单个 epoch 总耗时 | `Trainer` / `Evaluator` | 对比不同训练配置效率 |
| `samples_per_sec` | 每秒处理样本数 | `Trainer` | 衡量吞吐率 |
| `augment_lambda` | MixUp/CutMix 混合比例 | `augmentations.py` + `Trainer` | 观察 batch 增强强度 |
| `val_loss` | 验证集损失 | `Trainer.evaluate()` | 判断泛化效果 |
| `val_accuracy` | 验证集准确率 | `Trainer.evaluate()` | 判断验证效果 |
| `precision` | 分类精确率 | `metrics.py` | 分类任务评估 |
| `recall` | 分类召回率 | `metrics.py` | 分类任务评估 |
| `f1` | F1 分数 | `metrics.py` | 分类任务综合评估 |
| `topk_accuracy` | Top-K 准确率 | `metrics.py` | 多分类任务评估 |
| `mse` | 均方误差 | `metrics.py` | 回归任务评估 |
| `mae` | 平均绝对误差 | `metrics.py` | 回归任务评估 |
| `rmse` | 均方根误差 | `metrics.py` | 回归任务评估 |
| `r2` | R2 分数 | `metrics.py` | 回归任务评估 |

此外，在量化和 Serving 阶段，还补充了可用于可视化或报告展示的工程指标：

| 指标 | 含义 | 来源 |
| --- | --- | --- |
| `fp32_bytes` | FP32 模型参数大小 | `quantization_report()` |
| `int8_bytes` | INT8 权重量化后大小 | `quantization_report()` |
| `compression_ratio` | 模型压缩比 | `quantization_report()` |
| `max_abs_error` | 量化前后最大绝对误差 | `quantization_report()` |
| `mean_abs_error` | 量化前后平均绝对误差 | `quantization_report()` |
| `qps` | 每秒请求数 | `benchmark_client.py` |
| `avg_latency_ms` | 平均推理延迟 | `benchmark_client.py` |
| `p95_latency_ms` | P95 推理延迟 | `benchmark_client.py` |
| `p99_latency_ms` | P99 推理延迟 | `benchmark_client.py` |
| `success_requests` | 成功请求数 | Serving metrics |
| `failed_requests` | 失败请求数 | Serving metrics |

这些指标相比原有 `visualizer.py` 的主要提升在于：不再只是在本地绘图时临时使用，而是可以被统一写入 run 日志或 summary 中，便于后续 Web 可视化、实验对比和报告生成。

### 2.3 扩展可视化数据来源

为了让组长已有的 Web 可视化模块能够接入统一数据，我新增了 run 数据解析模块：

```text
hytorch/run_inspector.py
```

该模块提供：

- `list_runs()`
- `load_run()`
- `metric_series()`
- `compare_runs()`
- `export_markdown_report()`

它的作用是把训练产生的 `metrics.jsonl` 转换成前端可直接使用的曲线数据，例如：

```json
{
  "x": 1,
  "y": 0.8532,
  "record_type": "epoch"
}
```

这样 Web 可视化模块只需要读取统一 API 或统一数据结构，就可以展示训练曲线、多 run 对比和报告内容。

### 2.4 补充 Dashboard 数据接口

虽然完整 Web 可视化界面组长已有实现，但为了验证指标链路，我这边也补充了一个轻量 Dashboard 服务：

```text
serving/train_dashboard.py
```

它提供以下 API，可供组长的 Web 前端复用：

- `GET /api/runs`
- `GET /api/runs/<run_id>`
- `GET /api/runs/<run_id>/metrics`
- `GET /api/compare`
- `POST /api/report`

这些接口支持：

- 查看历史 run
- 查询某个 run 的所有指标
- 获取单个指标曲线
- 多个 run 的同一指标对比
- 导出 Markdown 对比报告

因此，即使最终使用组长的 Web 页面，本人完成的数据接口和指标整理逻辑也可以直接作为后端数据来源。

### 2.5 数据增强与量化指标接入

第二阶段补充了 MixUp/CutMix 和 INT8 量化能力：

- 新增 `hytorch/augmentations.py`
- 新增 `hytorch/quantization.py`
- 在 `Trainer` 中加入 `batch_augment`
- 在 `functions.py` 中加入 `softmax_cross_entropy_soft_label`

这部分不仅补齐功能，也给可视化带来了新的指标来源：

- MixUp/CutMix 的混合比例 `augment_lambda`
- 量化模型大小变化
- 量化压缩比
- 量化前后误差

这些指标可以用于说明数据增强策略和模型压缩效果。

### 2.6 Serving 与推理性能指标接入

第三阶段补充了模型推理和服务化相关能力：

- 扩展 `serving/predictor.py`
- 新增 `serving/onnx_predictor.py`
- 新增 `serving/grpc_server.py`
- 新增 `serving/grpc_client.py`
- 新增 `serving/benchmark_client.py`

这部分使框架可以记录和展示推理服务指标：

- QPS
- 平均延迟
- P95/P99 延迟
- 成功请求数
- 失败请求数
- 最大延迟

这些指标为后续“训练效果 + 推理效率 + 服务性能”的综合展示提供基础。

## 3. 完善后的框架新增功能

经过前四阶段完善后，当前 HyTorch 框架相比原始版本新增了以下系统能力。

### 3.1 统一训练流程

新增 `Trainer` 后，不同模型不再需要在各个脚本中重复写训练循环。训练、验证、指标计算、日志记录、回调和模型保存可以通过统一接口完成。

示例：

```python
trainer = Trainer(
    model=model,
    optimizer=optimizer,
    loss_fn=F.softmax_cross_entropy_simple,
    metrics={"accuracy": accuracy_score},
    recorder=recorder,
)
trainer.fit(train_loader, val_loader=test_loader, epochs=3)
```

### 3.2 统一指标系统

框架现在支持分类、回归和性能相关指标：

- 分类：accuracy、top-k accuracy、precision、recall、F1、confusion matrix
- 回归：MSE、MAE、RMSE、R2
- 训练性能：batch time、epoch time、samples/sec
- 增强指标：augment lambda
- 量化指标：模型大小、压缩比、量化误差
- Serving 指标：QPS、延迟、成功/失败请求数

### 3.3 统一 Run 管理

通过 `MetricRecorder`，每次实验都有独立 run 目录。训练配置、训练曲线、summary、模型文件和中间产物可以统一管理。

这使得后续实验复现、多实验对比、报告生成都更加方便。

### 3.4 模型保存与加载能力增强

新增 JSON+NPZ 保存机制后，模型不再只是保存权重，还可以保存结构信息。

当前支持：

- `Sequential`
- `MLP`
- `Linear`
- `Conv2d`
- `Dropout`
- `BatchNorm`
- `LayerNorm`
- 常用激活函数

这为 Serving 和模型复现提供了基础。

### 3.5 Batch 级数据增强

新增 MixUp 和 CutMix：

- `MixUp`
- `CutMix`
- soft label loss
- Trainer batch augmentation 接入

这补齐了任务书中要求的数据增强方向，也使增强过程可以被日志记录和可视化。

### 3.6 INT8 权重量化

新增最小可用 INT8 权重量化推理链路：

- Linear 权重量化
- Conv2d 权重量化
- 量化模型推理
- 量化前后误差对比
- 模型大小与压缩比统计

这为模型压缩和部署展示提供了基础。

### 3.7 Serving 与推理增强

Serving 部分现在支持：

- HyTorch JSON+NPZ 模型推理
- 旧版 MLP Serving JSON 兼容
- CNN JSON+NPZ 推理
- ONNX Runtime Predictor
- HTTP Serving
- gRPC Serving
- benchmark client

这使框架不仅能训练模型，也能完成基本推理部署和性能评估。

### 3.8 可视化数据接口与多实验对比

第四阶段新增的 `run_inspector.py` 和 Dashboard API 支持：

- 历史 run 列表
- 单 run 指标曲线
- 多 run 指标对比
- epoch/batch 维度切换
- run 配置展示
- summary 展示
- Markdown 报告导出

这部分可以与组长已有的 Web 可视化模块对接，作为统一后端数据来源。

## 4. 与原可视化模块的区别

原来的 `visualizer.py` 更偏向本地训练时的 Matplotlib 可视化，特点是：

- 直接在 Python 训练过程中绘图
- 训练结束后查看 loss/acc 曲线
- 查看权重、梯度、卷积核、混淆矩阵等图像

本次完善后的可视化指标体系更偏向系统化记录和工程展示，特点是：

- 指标先统一写入 `metrics.jsonl`
- 可离线读取和复现曲线
- 可跨 run 对比
- 可导出报告
- 可供 Web 前端读取
- 可扩展到训练、增强、量化、Serving 多个环节

两者不是替代关系，而是互补关系：

- `visualizer.py` 适合训练时本地即时观察。
- `MetricRecorder + run_inspector + Dashboard API` 适合实验管理、Web 展示和汇报材料生成。

## 5. 可视化指标扩展总结

本人的工作可以概括为：

1. 把原来分散在脚本中的训练指标统一到 `MetricRecorder`。
2. 增加分类、回归、训练性能、增强、量化、Serving 等更多指标。
3. 建立 `metrics.jsonl` 作为可视化统一数据源。
4. 提供 run 读取、指标曲线、多 run 对比和报告导出接口。
5. 为组长已有 Web 可视化模块提供可直接对接的数据基础。

因此，当前工作重点不是重复实现完整 Web 页面，而是完善框架内部的指标采集、指标记录、指标读取和实验对比能力。这样无论最终使用组长的 Web 可视化界面，还是使用当前仓库中的轻量 Dashboard，都可以基于同一套数据进行展示。

## 6. 相关文件

与本人工作相关的主要文件包括：

```text
hytorch/
  metrics.py
  recorder.py
  callbacks.py
  training.py
  serialization.py
  augmentations.py
  quantization.py
  run_inspector.py

serving/
  predictor.py
  onnx_predictor.py
  grpc_server.py
  grpc_client.py
  benchmark_client.py
  train_dashboard.py

examples/
  phase1_training_demo.py
  phase2_augmentation_quantization_demo.py
  phase3_serving_demo.py
  phase4_dashboard_demo.py

tests/
  test_phase1_foundation.py
  test_phase2_foundation.py
  test_phase3_serving.py
  test_phase4_dashboard.py

docs/
  phase1_completion_report.md
  phase2_completion_report.md
  phase3_completion_report.md
  phase4_completion_report.md
```

## 7. 结论

前四阶段完成后，HyTorch 框架已经从原来的“具备基础模型和算子能力”进一步完善为“具备统一训练、统一指标、统一日志、模型保存、数据增强、量化推理、Serving、可视化数据接口和多实验对比能力”的系统化框架。

本人负责的核心贡献是：完善训练过程中的指标采集与记录机制，添加更多可视化指标，并为组长已有或后续同步的 Web 可视化模块提供统一、稳定、可复用的数据接口。
