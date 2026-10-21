# HyTorch 训练过程可视化模块完善与拓展执行方案

本文档基于 `docs/task_book_gap_analysis.md` 和当前 `hytorch/visualizer.py` 的实现，给出训练过程可视化模块的完善路线。目标是把现有 Matplotlib 可视化工具升级为一套可记录、可回放、可 Web 实时展示、可支持实验对比和报告生成的训练监控子系统。

## 1. 建设目标

当前可视化模块已经具备：

- `TrainVisualizer`：记录并绘制训练/验证 loss、accuracy。
- `RealtimeVisualizer`：实时展示 loss、accuracy、权重分布、梯度分布、第一层卷积核热图。
- 混淆矩阵绘制。
- 梯度 L2 范数绘制。
- 权重直方图绘制。

后续拓展目标：

- 建立统一训练指标记录格式。
- 将可视化从“内存绘图对象”升级为“训练日志 + 可视化前端 + 历史实验管理”。
- 增加更多任务书要求的训练指标、模型指标和性能指标。
- 支持 DonkeyCar、MNIST、VGG/ResNet 等多个训练任务复用。
- 支持 HyTorch 与 PyTorch 等框架的实验对比展示。
- 为最终报告提供可直接引用的 CSV、JSON、图片和 Markdown 汇总结果。

## 2. 建设范围

### 纳入本方案

- 训练过程指标记录。
- 模型评价指标记录。
- 权重、梯度、卷积核、特征图等模型诊断可视化。
- Web 端实时训练 Dashboard。
- 多次训练 Run 管理与对比。
- 可视化模块与 Trainer / Callback / Metrics 的联动。
- 为 VGG/ResNet、DonkeyCar、跨框架对比实验输出可视化材料。

### 不纳入本方案

- YOLO v3 目标检测实验。
- Docker / Kubernetes / Kubeflow 封装部署。
- DonkeyCar 数据集继续搜集。

## 3. 总体架构设计

建议把可视化拓展拆成 5 层：

```text
训练脚本 / Trainer
    |
    v
Callback 事件层
    |
    v
MetricRecorder / ArtifactRecorder
    |
    v
runs/ 持久化目录
    |
    v
Matplotlib 离线绘图 + Web Dashboard + 实验对比报告
```

核心思想：

- 训练脚本不直接依赖具体绘图库。
- 所有训练指标先统一写入 `runs/<run_id>/`。
- Matplotlib 和 Web 前端都从同一套日志读取数据。
- 后续跨框架对比也只需要把 PyTorch/TensorFlow/PaddlePaddle 的结果转成同一格式。

推荐目录结构：

```text
runs/
  20260618_153000_mnist_cnn/
    config.json
    metrics.jsonl
    summary.json
    checkpoints/
      best.npz
      epoch_001.npz
    artifacts/
      weight_hist_epoch_001.npy
      grad_hist_epoch_001.npy
      grad_norm_epoch_001.json
      conv_kernel_epoch_001.png
      confusion_matrix_epoch_001.npy
      dashboard_epoch_001.png
```

## 4. 执行阶段总览

| 阶段 | 目标 | 主要产出 |
| --- | --- | --- |
| 第 1 阶段 | 指标记录标准化 | `MetricRecorder`、`metrics.jsonl`、`summary.json` |
| 第 2 阶段 | Callback 化改造 | `hytorch/callbacks.py`、训练事件接口 |
| 第 3 阶段 | 扩展训练指标 | loss、acc、val_loss、val_acc、lr、耗时、吞吐、回归指标 |
| 第 4 阶段 | 扩展模型诊断可视化 | 权重/梯度统计、梯度范数曲线、卷积核、特征图 |
| 第 5 阶段 | Web Dashboard | 实时前端页面、历史 run 查看、指标 API |
| 第 6 阶段 | 多实验对比 | 多 run 曲线叠加、跨框架对比表 |
| 第 7 阶段 | 报告材料导出 | Markdown/CSV/PNG 自动汇总 |

## 5. 详细执行步骤

### 步骤 1：建立统一训练日志格式

#### 目标

解决当前指标只存在 `TrainVisualizer.history` 或 `RealtimeVisualizer` 内存中的问题，让训练过程可以持久保存、断点查看、Web 读取和报告复用。

#### 建议新增模块

- `hytorch/recorder.py`

#### 核心类设计

```python
class MetricRecorder:
    def __init__(self, run_dir, config=None):
        ...

    def log_step(self, metrics: dict):
        ...

    def log_epoch(self, metrics: dict):
        ...

    def save_summary(self, summary: dict):
        ...
```

#### 指标记录格式

每个 batch 或 epoch 写入一行 JSON：

```json
{
  "type": "epoch",
  "epoch": 3,
  "step": 240,
  "train_loss": 0.312,
  "train_acc": 0.91,
  "val_loss": 0.356,
  "val_acc": 0.89,
  "lr": 0.001,
  "epoch_time_s": 12.4,
  "samples_per_sec": 835.2
}
```

#### 需要保存的文件

| 文件 | 内容 |
| --- | --- |
| `config.json` | 模型、数据集、batch size、lr、optimizer、epoch 等配置 |
| `metrics.jsonl` | batch/epoch 指标流 |
| `summary.json` | 最终最优指标、总耗时、最佳 epoch |

#### 验收标准

- 任意训练脚本能生成完整 `runs/<run_id>/` 目录。
- 训练结束后不依赖 Python 对象，也能重新读取曲线。
- `metrics.jsonl` 能被脚本解析为 loss/acc 曲线。

### 步骤 2：引入 Callback 机制

#### 目标

把训练循环和可视化逻辑解耦。训练脚本只负责训练，日志、绘图、模型保存、早停等通过 Callback 扩展。

#### 建议新增模块

- `hytorch/callbacks.py`

#### 核心类设计

```python
class Callback:
    def on_train_begin(self, trainer): pass
    def on_epoch_begin(self, trainer, epoch): pass
    def on_batch_end(self, trainer, step, logs): pass
    def on_epoch_end(self, trainer, epoch, logs): pass
    def on_train_end(self, trainer): pass
```

建议实现的 Callback：

| Callback | 作用 |
| --- | --- |
| `MetricLoggerCallback` | 写入 `metrics.jsonl` |
| `VisualizationCallback` | 生成曲线图、权重/梯度图 |
| `CheckpointCallback` | 保存最优权重和周期性 checkpoint |
| `DashboardCallback` | 向 Web Dashboard 输出最新指标 |
| `ProfilerCallback` | 记录耗时、吞吐、资源占用 |

#### 验收标准

- MNIST/DonkeyCar 训练脚本可以通过 callbacks 插拔可视化。
- 不启用可视化时，训练逻辑不受影响。
- 同一个 Callback 能在不同模型训练中复用。

### 步骤 3：扩展训练指标

#### 目标

从当前主要记录 loss/accuracy，扩展到任务书要求的“关键训练指标”和实验对比所需指标。

#### 需要补充的训练指标

| 指标 | 说明 | 用途 |
| --- | --- | --- |
| `train_loss` | 训练集平均损失 | 判断收敛情况 |
| `val_loss` | 验证集平均损失 | 判断泛化能力 |
| `train_acc` | 训练准确率 | 分类任务表现 |
| `val_acc` | 验证准确率 | 分类任务泛化表现 |
| `lr` | 当前学习率 | 分析学习率调度效果 |
| `epoch_time_s` | 每轮训练耗时 | 性能对比 |
| `batch_time_ms` | batch 耗时 | 定位训练瓶颈 |
| `data_time_ms` | 数据加载耗时 | 验证异步 DataLoader 优化效果 |
| `samples_per_sec` | 每秒处理样本数 | 训练吞吐对比 |
| `best_metric` | 当前最优指标 | 模型选择 |

#### 回归任务指标

DonkeyCar 当前更接近转向角回归任务，需要补充：

| 指标 | 说明 |
| --- | --- |
| `mae` | 平均绝对误差 |
| `mse` | 均方误差 |
| `rmse` | 均方根误差 |
| `r2` | 回归拟合程度 |
| `angle_error_mean` | 转向角平均误差 |
| `angle_error_std` | 转向角误差标准差 |

#### 分类任务指标

VGG/ResNet/MNIST 分类任务建议补充：

| 指标 | 说明 |
| --- | --- |
| `precision` | 精确率 |
| `recall` | 召回率 |
| `f1` | F1 值 |
| `top1_acc` | Top-1 准确率 |
| `top5_acc` | Top-5 准确率 |
| `confusion_matrix` | 混淆矩阵 |

#### 建议新增模块

- `hytorch/metrics.py`

#### 验收标准

- 分类和回归任务均能输出对应指标。
- DonkeyCar 训练日志中至少包含 `train_loss`、`val_loss`、`mae`、`rmse`。
- 分类任务日志中至少包含 `loss`、`acc`、`precision`、`recall`、`f1`。

### 步骤 4：扩展权重与梯度可视化

#### 目标

把当前“所有参数拼接成一个直方图”的粗粒度视图，拓展为按层诊断、随时间变化的训练健康检查。

#### 当前已有能力

- 所有权重分布直方图。
- 所有梯度分布直方图。
- 每个参数梯度 L2 norm 条形图。

#### 需要补充的内容

| 可视化项 | 描述 | 价值 |
| --- | --- | --- |
| 每层权重均值/标准差曲线 | 记录每层参数均值和标准差随 epoch 变化 | 检查权重是否漂移或塌缩 |
| 每层梯度均值/标准差曲线 | 记录梯度分布统计 | 判断梯度是否稳定 |
| 总梯度范数曲线 | `global_grad_norm` 随 epoch 变化 | 检查梯度爆炸/消失 |
| 每层梯度范数曲线 | 每层单独画线 | 定位异常层 |
| 零梯度比例 | 统计梯度为 0 的参数比例 | 检查死 ReLU 或断图 |
| 权重更新比例 | `||delta_w|| / ||w||` | 判断学习率是否过大/过小 |
| NaN/Inf 数量 | 统计参数和梯度异常值 | 提前发现训练崩溃 |

#### 建议新增接口

```python
collect_param_stats(model)
collect_grad_stats(model)
collect_grad_norms(model)
collect_numerical_health(model)
```

#### 建议保存格式

```text
artifacts/
  param_stats_epoch_001.json
  grad_stats_epoch_001.json
  grad_norm_epoch_001.json
```

#### 验收标准

- 可以按层查看权重和梯度统计。
- 可以定位某一层是否出现梯度异常。
- Web Dashboard 能展示至少一张“梯度范数随 epoch 变化”曲线。

### 步骤 5：扩展卷积核、特征图和热图可视化

#### 目标

从当前第一层卷积核热图，拓展到 CNN 模型诊断可视化。尤其服务 DonkeyCar、VGG/ResNet 图像任务。

#### 当前已有能力

- 自动寻找第一个 4D 权重参数。
- 绘制第一层卷积核热图。

#### 需要补充的内容

| 可视化项 | 描述 | 适用任务 |
| --- | --- | --- |
| 多层卷积核可视化 | 支持选择第 N 个卷积层 | CNN/VGG/ResNet |
| Feature Map 可视化 | 对指定输入样本绘制中间层激活 | DonkeyCar、图像分类 |
| 激活分布直方图 | 统计中间层输出分布 | 检查激活饱和/死亡 |
| 类 Grad-CAM 热图 | 展示模型关注区域 | 分类任务、DonkeyCar 解释 |
| 输入样本 + 预测结果展示 | 展示图片、真实标签、预测标签/误差 | 结果解释 |

#### 实施建议

第一阶段先做简单 feature map：

- 在模型中提供可选 hook 或手动指定层。
- 对固定样本保存前几张 feature map。
- 输出为 PNG 到 `artifacts/`。

第二阶段再做 Grad-CAM 风格热图：

- 先支持最后一个卷积层。
- 对分类模型输出目标类别热力图。
- 对 DonkeyCar 回归任务可以展示转向角输出对特征图的敏感区域。

#### 验收标准

- CNN 模型每隔若干 epoch 能保存卷积核热图。
- 给定一张输入图片，能保存 feature map 网格图。
- 至少在 MNIST CNN 或 DonkeyNet 上跑通。

### 步骤 6：改造 `TrainVisualizer` 和 `RealtimeVisualizer`

#### 目标

保留现有易用性，同时让它们接入统一日志体系。

#### `TrainVisualizer` 改造方向

当前：

```python
viz.log_batch(loss, acc, batch_size)
viz.end_epoch()
viz.log_val_epoch(val_loss, val_acc)
```

建议保留这些接口，并新增：

```python
viz.attach_recorder(recorder)
viz.from_run(run_dir)
viz.save_plots(out_dir)
```

改造后能力：

- 训练时可以写入 `MetricRecorder`。
- 训练结束后可以从 `runs/` 目录恢复历史曲线。
- 可以把图保存为 PNG，而不只是 `plt.show()`。

#### `RealtimeVisualizer` 改造方向

当前依赖 Matplotlib 交互窗口。建议拆成两层：

| 层 | 作用 |
| --- | --- |
| `RealtimeVisualizer` | 保留 Matplotlib 实时图，用于本地调试 |
| `DashboardEventWriter` | 输出 Web 前端可读事件 |

建议新增：

```python
viz.update_from_logs(logs)
viz.save_snapshot(epoch)
```

#### 验收标准

- 原有示例代码基本不需要大改。
- 新的训练日志能被旧的 plot 函数读取。
- 所有图都支持保存到文件。

### 步骤 7：实现 Web 端实时 Dashboard

#### 目标

满足任务书“完成 web 端实时可视化训练界面”的要求。

#### 推荐技术方案

继续复用现有 `serving/` 的 Flask 基础，不引入过重依赖：

```text
Flask 后端
  /train-dashboard
  /api/runs
  /api/runs/<run_id>/metrics
  /api/runs/<run_id>/latest
  /api/runs/<run_id>/artifacts

前端
  train_dashboard.html
  train_dashboard.js
  train_dashboard.css
  Chart.js 或 ECharts
```

#### 页面布局建议

| 区域 | 展示内容 |
| --- | --- |
| Run 信息区 | 模型名、数据集、batch size、lr、optimizer、开始时间 |
| 训练曲线区 | train_loss、val_loss、train_acc、val_acc |
| 性能指标区 | epoch_time、samples/sec、data_time、batch_time |
| 模型诊断区 | 权重分布、梯度分布、梯度范数 |
| 图像诊断区 | 卷积核热图、feature map、样本预测 |
| 对比区 | 多个 run 曲线叠加 |

#### 实时刷新方式

第一版建议使用轮询，简单稳定：

```text
前端每 1 秒请求 /api/runs/<run_id>/latest
```

后续可以升级为 SSE 或 WebSocket：

```text
训练进程 -> SSE stream -> 浏览器实时接收
```

#### 验收标准

- 训练过程中打开网页可以看到 loss/acc 更新。
- 训练结束后仍能查看历史 run。
- 至少能展示曲线图、权重分布、梯度分布、卷积核热图。

### 步骤 8：支持多实验 Run 管理与对比

#### 目标

支撑任务书中的“同等条件下不同框架训练时间、资源占用、FLOPS 等指标对比”。

#### 需要补充的功能

| 功能 | 描述 |
| --- | --- |
| Run 列表 | 展示所有历史训练 |
| Run 标签 | 标注 `framework=HyTorch/PyTorch`、`model=CNN/VGG/ResNet` |
| 曲线叠加 | 多个 run 的 loss/acc 曲线画在同一张图 |
| 指标表格 | 最终 acc、最优 val_loss、总耗时、samples/sec |
| 导出对比报告 | 自动生成 CSV/Markdown |

#### 统一对比字段

```json
{
  "framework": "HyTorch",
  "model": "VGG16",
  "dataset": "MNIST",
  "batch_size": 64,
  "epochs": 20,
  "total_time_s": 240.5,
  "best_val_acc": 0.981,
  "best_val_loss": 0.052,
  "avg_samples_per_sec": 812.3,
  "params": 1234567,
  "flops": 987654321
}
```

#### 验收标准

- 可以选择两个以上 run 进行曲线对比。
- 可以导出 `comparison.csv`。
- 可以自动生成一段 Markdown 对比结论。

### 步骤 9：增加资源监控和性能分析

#### 目标

让可视化模块不仅展示模型是否收敛，也展示训练是否高效。

#### 需要记录的性能指标

| 指标 | 说明 |
| --- | --- |
| `epoch_time_s` | 每个 epoch 耗时 |
| `batch_time_ms` | 每个 batch 耗时 |
| `data_time_ms` | 数据加载耗时 |
| `forward_time_ms` | 前向传播耗时 |
| `backward_time_ms` | 反向传播耗时 |
| `optimizer_time_ms` | 参数更新耗时 |
| `samples_per_sec` | 吞吐 |
| `cpu_memory_mb` | CPU 内存占用 |
| `gpu_memory_mb` | GPU 显存占用，无法获取则为 N/A |

#### 与异步 DataLoader 成果联动

可以在 Dashboard 中增加：

- 同步 DataLoader vs 异步 DataLoader 吞吐对比。
- `data_time_ms` 占 batch 时间比例。
- `num_workers` 与 `samples/sec` 的关系图。

#### 建议新增模块

- `hytorch/profiler.py`

#### 验收标准

- DonkeyCar benchmark 结果能进入可视化页面。
- 能展示 `num_workers=0/2/4` 的吞吐对比柱状图。
- 至少记录 epoch_time 和 samples/sec。

### 步骤 10：自动生成报告材料

#### 目标

减少最终报告整理成本，让实验结果可以直接进入课程报告。

#### 需要生成的材料

| 文件 | 内容 |
| --- | --- |
| `training_curves.png` | loss/acc 曲线 |
| `gradient_norms.png` | 梯度范数曲线 |
| `weight_distribution.png` | 权重分布 |
| `confusion_matrix.png` | 混淆矩阵 |
| `run_summary.md` | 单次训练总结 |
| `comparison_report.md` | 多框架/多模型对比 |
| `metrics.csv` | 指标表 |

#### 建议接口

```python
from hytorch.visualizer import export_run_report

export_run_report(run_dir, out_dir="reports/run_001")
```

#### 验收标准

- 一个训练 run 可以一键导出图表和 Markdown。
- 图表中的标题、坐标轴、图例完整。
- 报告包含训练配置、最优指标、耗时、模型诊断图。

## 6. 每个补充完善部分的说明

### 6.1 `MetricRecorder`

`MetricRecorder` 是整个可视化拓展的基础。它负责把训练过程中的指标从临时内存转成持久化日志。后续 Web 页面、Matplotlib 绘图、多实验对比、报告导出都依赖它。

应支持：

- 写入 batch 指标。
- 写入 epoch 指标。
- 写入验证指标。
- 写入最终 summary。
- 自动创建 run 目录。
- 支持恢复已有 run。

### 6.2 `Callback` 系统

Callback 系统负责把训练过程中的关键时刻开放出来，让可视化、保存模型、记录指标、性能分析都能以插件形式接入。

应支持：

- 训练开始/结束事件。
- epoch 开始/结束事件。
- batch 结束事件。
- 验证结束事件。
- 多个 callback 顺序执行。
- callback 异常时给出清晰报错。

### 6.3 `hytorch/metrics.py`

该模块负责统一模型评价指标，避免指标散落在 `functions.py`、`visualizer.py`、训练脚本和 Serving 中。

应支持：

- 分类指标。
- 回归指标。
- 混淆矩阵。
- top-k accuracy。
- 指标聚合器，例如按 batch 累积平均。

### 6.4 `hytorch/profiler.py`

该模块负责性能指标和资源占用统计，支撑任务书中的训练时间、资源占用、FLOPS 对比。

应支持：

- 计时器。
- 样本吞吐统计。
- 参数量统计。
- FLOPS 估算。
- CPU/GPU 内存统计。
- benchmark 结果导出。

### 6.5 `hytorch/visualizer.py` 改造

现有 `visualizer.py` 不建议推倒重写，而是保留现有接口并增强。

需要改造：

- 绘图函数支持 `save_path`。
- 支持从 `run_dir` 读取历史数据。
- 支持按层权重/梯度可视化。
- 支持特征图和激活分布。
- 保留 `plt.show()` 用于本地调试。

### 6.6 Web Dashboard

Web Dashboard 是任务书最显性的成果展示部分，建议作为可视化拓展的重点。

应支持：

- 当前训练 run 实时刷新。
- 历史 run 列表。
- 指标曲线。
- 权重/梯度图。
- 卷积核/特征图。
- 多 run 对比。
- 图表下载。

### 6.7 实验对比报告导出

该部分服务于课程报告和答辩。

应支持：

- 单次训练报告。
- 多 run 对比报告。
- HyTorch vs PyTorch 对比。
- CSV + Markdown 双格式导出。
- 自动引用关键图表路径。

## 7. 推荐优先级

### 第一优先级：必须先完成

1. `MetricRecorder`
2. `Callback` 机制
3. 基础指标扩展：loss、acc、val_loss、val_acc、lr、epoch_time、samples/sec
4. Matplotlib 图表保存
5. 从 `run_dir` 回放历史曲线

原因：这些是 Web 化、实验对比和报告导出的基础。

### 第二优先级：任务书展示效果强

1. Web Dashboard
2. 权重/梯度按层统计
3. 梯度范数曲线
4. 卷积核热图保存
5. 混淆矩阵和回归误差图

原因：这些最容易在汇报中体现“训练过程可视化”。

### 第三优先级：实验对比支撑

1. Run 管理
2. 多 run 曲线叠加
3. FLOPS/参数量统计
4. 资源占用统计
5. 自动导出对比报告

原因：这些直接服务跨框架对比和最终报告。

### 第四优先级：高级模型诊断

1. Feature Map 可视化
2. Grad-CAM 风格热图
3. 激活分布统计
4. 权重更新比例
5. NaN/Inf 自动告警

原因：这些更偏深度诊断，适合冲“良好/优秀”的可选亮点。

## 8. 建议里程碑

### Milestone 1：日志化可视化

目标：训练过程完整落盘。

交付物：

- `hytorch/recorder.py`
- `runs/<run_id>/metrics.jsonl`
- `runs/<run_id>/config.json`
- `runs/<run_id>/summary.json`

验收：

- MNIST 或 DonkeyCar 训练能生成 run 目录。
- 训练结束后能重新绘制 loss 曲线。

### Milestone 2：Callback 与 Trainer 接入

目标：训练过程可插拔地接入可视化。

交付物：

- `hytorch/callbacks.py`
- `MetricLoggerCallback`
- `VisualizationCallback`
- 示例训练脚本改造。

验收：

- 不改模型代码，只加 callback 即可记录指标和图表。

### Milestone 3：指标和诊断图扩展

目标：补齐训练诊断能力。

交付物：

- `hytorch/metrics.py`
- 权重/梯度统计函数。
- 梯度范数曲线。
- 混淆矩阵/回归误差图。

验收：

- 分类任务和回归任务均有对应图表。

### Milestone 4：Web Dashboard

目标：完成 Web 端实时训练可视化界面。

交付物：

- `serving/templates/train_dashboard.html`
- `serving/static/train_dashboard.js`
- `serving/static/train_dashboard.css`
- `/api/runs`
- `/api/runs/<run_id>/metrics`
- `/api/runs/<run_id>/latest`

验收：

- 浏览器能实时看到训练曲线刷新。
- 可以查看历史 run。

### Milestone 5：实验对比和报告导出

目标：服务最终课程报告。

交付物：

- `comparison.csv`
- `comparison_report.md`
- 多 run 对比图。
- 单 run 训练报告。

验收：

- 能对比 HyTorch 与至少一个外部框架的训练指标。
- 图表和 Markdown 可直接放入最终报告。

## 9. 风险与注意事项

| 风险 | 说明 | 应对 |
| --- | --- | --- |
| 可视化逻辑侵入训练代码 | 如果训练脚本直接操作太多绘图对象，后期难维护 | 用 Callback 解耦 |
| Web 实时通信过早复杂化 | WebSocket/SSE 会增加调试成本 | 第一版用轮询 |
| 指标格式不统一 | 后续多 run 对比会困难 | 先定义 `metrics.jsonl` 标准 |
| 图表过多影响训练速度 | 每个 batch 都画图会拖慢训练 | 按 epoch 或固定间隔采样 |
| GPU 资源指标不稳定 | 不同环境获取显存方式不同 | 获取不到则记录 N/A |
| Feature Map 占用空间大 | 保存过多中间图会膨胀 | 只保存固定样本、固定层、固定间隔 |

## 10. 最终建议

最推荐的推进顺序是：

1. 先做 `MetricRecorder`，统一日志格式。
2. 再做 `Callback`，让训练过程可插拔地接入记录和可视化。
3. 改造现有 `TrainVisualizer` / `RealtimeVisualizer`，保留原接口但支持从 run 目录读取和保存图表。
4. 补充训练指标、回归指标、分类指标和性能指标。
5. 实现 Web Dashboard 第一版，先用轮询读取 `metrics.jsonl`。
6. 做多 run 对比和报告导出。
7. 最后补 Feature Map、Grad-CAM、资源监控等高级诊断能力。

这样可以让可视化模块从“能看训练曲线”升级为“能支撑训练、调试、对比实验和最终汇报”的完整训练监控系统。
