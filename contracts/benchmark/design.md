# Benchmark Agent 多任务首版设计

Benchmark Agent 接收 Master 已识别的任务及用户要求，生成数据集、切分、指标和图表配置。**自动驾驶是课程应用主线**，目标是用 Hytorch 构建和训练的 DonkeyNet CNN 在 Udacity 模拟器中控制转向。MNIST 保留为图像分类系统测试。两类任务共用同一配置生成和交接流程。 [飞书工作流设计](https://ucnh61avqxfp.feishu.cn/wiki/OkxkwxmICirQ4pk36olcpTInnxG) · [参考小车项目](https://github.com/jm12138/car-behavioral-cloning-paddle) · [Benchmark 接口](output.schema.json)

## 项目级验收目标

《深度学习框架-16 综合项目 III》第 2 页将自研框架实现、CNN、模型评估与预测服务部署列为项目内容，并以自动驾驶为应用。第 3 页要求在训练系统优化后，与其他框架持续比较同等条件下的训练时间、资源占用等指标。第 4 页明确包含图像分类系统测试。第 10 页列出训练性能和硬件监测指标。第 11 页将 Benchmark 放在自动实验调度和优化体系中。

| 验收项 | 输出与判定 |
| --- | --- |
| 自研 CNN 离线任务 | 使用 Hytorch 训练的 DonkeyNet，在固定驾驶测试集上输出 MAE、RMSE、样本数、预测 CSV 和转向曲线 |
| 同等条件训练对比 | 对照 Hytorch 基线、Hytorch 优化配置与等价 PyTorch CNN。记录训练耗时、吞吐、资源占用和任务误差，确认优化收益及其代价 |
| 自动驾驶应用 | 在选定的 Udacity 模拟器中使用 Hytorch 模型的推理结果控制转向，记录完圈、接管、出界、超时和回放 |
| 系统与算子测试 | 保留 MNIST 分类测试。Agent 调优记录实际应用的策略及其效果。NumPy、CuPy、CUDA C 的算子实验按输入规模报告平均耗时、加速比、最大绝对误差和相对误差 |

任务书要求同等条件的框架对比。PyTorch 作为对照、Udacity 作为演示环境、无接管完圈作为演示目标，是本项目采用的验收方案。以下项目级实验共享 Benchmark 交付的数据和评估配置，各自的执行模块负责产出实测结果。

## 职责与处理流程

1. Master 识别任务及用户明确指定或关闭的内容，例如小车转向回归、指定数据目录或关闭图表。Scheduler 读取 `modules.benchmark.requirements`，并将顶层 `default_policy` 一同转交给 Benchmark。旧版 Master 输出仍可通过文字摘要和原文依据接入。 [Master 输出 Schema](../master/output.schema.json)
2. Benchmark 直接使用配置生成器匹配已登记的任务，选择或校验数据源和切分，按授权补指标与图表默认值，并记录选择原因。无法满足的要求返回具体问题。文本摘要仍可通过现有兼容入口转成结构化需求。 [配置生成入口](../../autopilot/benchmark.py)
3. Benchmark 交付 `AgentResult`，其中成功结果的 `payload` 可序列化为配置 JSON。只请求 Benchmark 时可直接使用这份配置。Master 启用训练时，Scheduler 将 `payload` 放入 Builder 的 `TaskContext.upstream.benchmark`。Builder 装配数据、模型和评估组件，Runner 执行训练、推理、指标计算及图表生成，Reporter 汇总实际结果。 [Scheduler 实现](../../autopilot/module_scheduler.py)

任务配置登记任务标识、可匹配的目标、兼容的数据源及必填参数、候选指标和图表、默认值及其依赖。图像分类与转向回归复用选择流程和交接结构。接入调度时还要核对 Builder 或相应执行器能消费所选配置，并对未接入的下游能力返回具体缺项。

## 两套首版任务配置

| 项目 | MNIST 图像分类 | Udacity 小车转向回归 |
| --- | --- | --- |
| `task.type` | `image_classification` | `steering_regression` |
| 数据源 | `MNIST`，10 类，`source.params={}` | `UdacityCenterFrames`。使用中心相机图像和连续转向标签，`source.params.data_dir` 指向现有 `DonkeyDataset` 可读取的准备目录 |
| 划分 | 从官方训练集留出验证集，官方测试集用于最终评价 | 用 `dataset.split` 指向固定清单，按驾驶记录或连续路段分配训练、验证和测试 |
| 默认指标 | `accuracy` | `mae` 主指标、`rmse` 辅指标 |
| 默认图表 | 有验证集时用 `loss_epoch`，有 `accuracy` 时再加 `accuracy_epoch` | `loss_epoch` 和 `steering_trace` |
| 下游状态 | 当前 Builder 可消费交接样例 | 现有数据加载器和回归指标函数可复用。Builder 的回归任务、数据装配、指标和图表需要接入 |

目前已有 Udacity 中心相机图像适配，输入图像处理后为 `[3, 66, 200]`，标签是形状为 `[1]` 的转向值。小车样例沿用该数据入口。数据加载后的张量格式、预处理和推理后端需要在装配训练与接入模拟器时一起对齐。 [Udacity 数据准备](../../docs/Udacity数据准备.md) · [DonkeyDataset](../../donkeycar_hy/tub_dataset.py) · [Builder 能力表](../../autopilot/profiles/training_builder/capabilities.v1.json)

### 数据和固定切分

MNIST 使用 `dataset.validation_fraction`，范围为 `0 ≤ fraction < 1`，`0` 表示关闭验证集。训练集和启用的验证集必须非空。

小车使用 `dataset.split = {type, path}`，其中 `type` 为 `driving_segment_manifest`。选择器校验数据目录和清单路径的配置，Builder 装配时读取文件。清单格式见 [驾驶片段清单样例](examples/driving_segment_manifest.json)，其中的帧号用于演示格式。实际清单由数据准备者按所用驾驶录制生成。

| 清单字段 | 含义与校验 |
| --- | --- |
| `schema_version` | 首版为 `"1.0"` |
| `guard_frames` | 同一录制中不同集合间保留的最少未使用帧数。跨录制切分可填 0，同一录制跨集合时须为正整数 |
| `segments[].segment_id` 和 `recording_id` | 片段标识全局唯一，录制标识取自数据准备记录。只有一份录制时可给它统一标识 |
| `segments[].split` | `train`、`validation` 或 `test`，三个集合均须非空 |
| `segments[].start_frame`、`end_frame_exclusive` | 左闭右开的整数区间。帧号取自 `{index}_{angle}.jpg` 中的原始全局 `index`。区间非空，所引用帧均存在，所有片段之间无重叠 |

优先将同一驾驶录制保留在同一个集合。只有一份录制时按连续片段切分，相邻且属于不同集合的片段之间留出 `guard_frames` 个未使用帧。该结果描述这份录制的留出路段表现。装配测试数据时保留原始帧号和片段 ID，供评估和绘图关联。模型选择用验证集，最终离线分数用测试集。同组实验共用一份清单，在运行配置或评估摘要中记录清单版本及文件哈希。 [Udacity 数据切分说明](../../docs/Udacity数据准备.md)

### 指标与图表

| 类型 | 配置与计算口径 |
| --- | --- |
| 分类指标 | `accuracy` 无参数。`top_k_accuracy` 的 `k` 是 1 到类别数之间的整数。`precision_recall_f1` 的 `average` 可为 `macro`、`micro` 或 `weighted`，每次运行选择一种 |
| 转向 MAE、RMSE | 对测试集全部帧的预测值和人工转向标签计算，沿用数据源的 steering 标度。MAE 为绝对误差均值，RMSE 为全体样本平方误差均值开方。同时报告测试帧数 |
| 转弯 MAE | 扩展项。按人工转向标签的绝对值和约定阈值筛选，同时报告阈值与样本数。使用统一阈值后再比较模型 |
| `loss_epoch` | 训练和验证 loss 对 epoch 的曲线，需要验证集 |
| `accuracy_epoch` | 训练和验证 accuracy 对 epoch 的曲线，需要验证集和 `accuracy` 指标 |
| `steering_trace` | 在测试集的一段连续记录上按原始帧序画人工转向值和模型预测值。首版选起始帧号最小的测试片段，图表标注片段 ID、帧范围与转向标度 |

小车训练候选使用已有 DonkeyNet 和 MSE。首版按验证 loss 最低的轮次保存检查点，同分取较早轮次。正式离线验收启用 `test_after_fit`，恢复选定检查点后评估测试集。评估时将预测与标签转成一维浮点数组，每帧各对应一个有限数值，并按原始帧号核对一一对应。空测试集、缺失或重复预测、非有限值均使评估失败，并报告对应字段或帧。可复用 Hytorch 的 MAE 和 RMSE 函数。流式累计时分别累加绝对误差和平方误差，结束时除以全量样本数，RMSE 最后开方。 [DonkeyNet](../../donkeycar_hy/model.py) · [Hytorch 回归指标](../../hytorch/metrics.py)

| 离线产物 | 内容 |
| --- | --- |
| `metrics.jsonl` 和 `summary.json` | 保留现有训练日志和摘要。测试完成时写入所选指标 `test_mae`、`test_rmse` 和样本数 `test_sample_count` |
| `artifacts/steering_predictions.csv` | 测试集每帧一行，列为 `segment_id`、`frame_index`、`steering_true`、`steering_pred`。以片段和原始帧号排序 |
| `artifacts/loss_epoch.png` 和 `artifacts/steering_trace.png` | 由所选图表生成。关闭图表时保留所选指标及可复核的预测记录 |

数值验收可用四帧的人工值 `[-0.5, 0, 0.25, 0.5]` 和模型值 `[-0.25, 0, -0.25, 0.5]`。期望 `test_sample_count = 4`、`test_mae = 0.1875`、`test_rmse ≈ 0.2795084972`。将这四帧拆成大小不等的批次后，结果仍应一致。 [现有运行记录器](../../hytorch/recorder.py) · [现有 Builder 绘图](../../autopilot/training_builder/loaders/outputs.py)

### 同等条件训练对比

沿用当前驾驶切分清单。固定数据来源与哈希、原始训练帧顺序、图像预处理、CNN 结构和初始权重、优化器与学习率、批大小、训练步数、精度、硬件及计时范围。记录框架与后端版本。以独立进程重复运行，预热后恢复初始权重再计时，验证耗时单列。验证和测试集用于核对训练配置的效果。 [现有同条件 GPU 对比约定](../../docs/CUDA开发与GPU验收指南.md)

| 对照 | 固定项与唯一变化 |
| --- | --- |
| Hytorch 基线、Hytorch 优化配置 | 保持同一负载与设备，记录实际启用的 CUDA 后端或优化策略。对单项优化实验，只更改该项 |
| Hytorch、PyTorch | 使用等价 DonkeyNet 和同一份初始权重，保持数据管线、训练预算和硬件一致。PyTorch 提供独立框架基线 |
| 单进程训练、单机多进程 PS | 固定全局批大小与训练预算，记录实际 Worker 数、设备映射、通信时间。单机模拟结果注明执行方式 |

必报训练总耗时、样本吞吐量、GPU 利用率和峰值显存。诊断记录包含 CPU 利用率、GPU 温度和功耗，以及 step、forward、backward、optimizer update、数据加载或准备时间。CPU 运行的 GPU 指标标记为不适用，采集失败的指标保留缺失原因。每个对照保留实际环境、运行配置、样本数、计时范围和各次原始结果。Reporter 汇总同条件结果，Verifier 校验对比条件并用同一测试集的 MAE、RMSE 核对模型质量。

自动调优验收沿用相同的驾驶负载。记录基线配置、Agent 提议、实际生效的策略及优化后数据。效果按预先约定的目标衡量，例如减少训练耗时，并检查任务误差是否超过约定容差。建议已生成、策略已执行、收益已实测分别留有执行记录。

训练对照复用 Benchmark 给出的数据、切分和任务质量指标。对照组、运行顺序与训练预算由实验规划侧组织，Runner、GPU Monitor 和已有实验脚本执行采集。当前网络、初始化和计时方式已能复用。接入前需要让训练对照程序读取正式分段清单，其现有数据入口调用 `DonkeyDataset.split()` 进行随机划分。 [Hytorch／PyTorch 对照入口](../../scripts/run_cuda_comparison.py) · [训练对照程序](../../benchmarks/bench_cuda_training.py)

### 模拟器验收

模拟器验收加载离线评估使用的同一检查点。参考项目的 `drive.py` 加载 Paddle 权重，其预处理转为 YUV。现有 DonkeyDataset 使用 RGB 图像并输出 CHW 张量。推理适配器须加载 Hytorch 检查点并复用训练时的预处理。联调先将同一张中心相机图送入离线和模拟器推理路径，对照预处理张量、转向值和符号。两条路径使用同一转向标度，油门沿用固定策略，首版模型只预测转向。 [参考模拟器入口](https://github.com/jm12138/car-behavioral-cloning-paddle/blob/main/drive.py) · [参考预处理](https://github.com/jm12138/car-behavioral-cloning-paddle/blob/main/car/utils.py) · [Hytorch 数据预处理](../../donkeycar_hy/tub_dataset.py)

每次试验固定赛道、起点、油门策略和超时时长，并从同一状态重置。记录检查点标识、试验编号、用时、终止原因和回放引用。终止原因使用完圈、人工接管、驶出赛道、超时或推理异常。完圈成功要求小车走完整圈，期间持续由模型控制。首轮演示以至少一次无接管完圈验证链路，同时列出每次试验结果和成功次数／总试次数。对照实验在开始前约定相同的试验次数和条件。

首版可根据回放人工标注完圈和出界，接入稳定事件后沿用同一判定标准自动统计。报告分别展示离线转向误差和模拟器实际驾驶表现。闭环记录可先作为运行报告附件，当前 Builder 的指标和图表配置覆盖训练与离线测试。

## 默认值与缺参

合法显式值优先。只在 `default_policy=allowed` 时补用户委托决定的缺项。用户明确关闭附加指标或图表时，输出对应的空数组。用户未指定可选项且未授权默认设置时，也可输出空数组，并在选择理由中保留两种情况的区别。

| 情况 | 处理 |
| --- | --- |
| 任务明确，且获准用默认设置 | 手写数字可选 MNIST，默认验证比例 0.1。小车使用已约定的驾驶数据入口和固定切分，再按任务配置补指标和图表 |
| 只说“训练一个模型”或出现多个同等匹配的任务 | 询问要解决的任务、数据源或比较目标 |
| 小车缺少数据目录或切分清单 | 请求用户补齐相应字段，或由上游传入运行环境中事先登记且符合任务的路径 |
| 明确要求 Top-k 或 F1，但缺参数 | 获准用默认设置时分别取 `k=5` 或 `average=macro`，否则请求该参数 |
| 明确关闭验证集且要求训练和验证双曲线 | 说明依赖冲突，请用户选择是否启用验证集或取消该图 |
| 分类与回归配置混用 | 说明不兼容的字段 |

必要字段缺失、有歧义或不兼容时，按当前接口返回 `status: "failed"`，在 `error` 中给出字段和补充要求，`payload` 可为 `{}`。现有 Scheduler 会停止启动后续准备，入口在用户补充后可用更新的 `TaskContext` 重试。 [AgentResult Schema](../common/agent_result.schema.json)

## Builder 交接

| 字段 | 约定 |
| --- | --- |
| `task` | `{type, description}`，决定采用哪类数据与输出校验 |
| `dataset` | 共同字段为 `source: {type, params}`。分类用 `num_classes` 和 `validation_fraction`，小车用 `split` 引用分段清单 |
| `metrics` | `[{type, params}]`。对应设计大纲的 `evaluation.metrics`，当前 Builder 映射到 `outputs.metrics` |
| `visualization` | `[{type}]`。保持图表标识稳定，等执行端具备能力后再登记 |
| `selection_reason` | 用 `task`、`dataset`、`metrics`、`visualization` 四项说明依据，供 Reporter 使用 |

[MNIST 交接样例](examples/training_builder_context.json) 可由当前 Builder 消费。[小车交接样例](examples/steering_regression_context.json) 是回归联调用的配置，示例路径对应运行环境需要准备的文件。Benchmark 输出 Schema 已包含两类任务，Builder 仍需接入回归能力和字段映射。 [Builder 映射实现](../../autopilot/training_builder/configuration.py)

### 小车离线联调与 Builder 配合项

仓库根目录的独立离线入口使用固定切分、CPU DonkeyNet 和验证集最优检查点，可先核对训练产物和回归评估口径。

```bash
python -m donkeycar_hy.offline_evaluation \
  --data data/udacity/donkey_center \
  --split data/udacity/benchmark_split.json \
  --output runs/udacity-steering-offline-01 \
  --epochs 3 --batch-size 16
```

本次准备使用仓库记录的 Udacity 数据包，归档 SHA-256 已核对。按原 CSV 顺序准备 8,036 张中心相机图，使用相机时间戳大间隔推断录制边界。实际切分使用原始帧号 `[28, 4500)` 训练、`[4500, 5500)` 验证和 `[5600, 8036)` 测试，验证与测试之间留 100 帧。切分、来源信息和归档保存在本地忽略目录 `data/udacity`，运行目录保留所用清单副本和哈希。该切分度量这份 Udacity 数据的留出时段表现。 [数据来源与原始格式](../../docs/Udacity数据准备.md) · [独立离线入口](../../donkeycar_hy/offline_evaluation.py)

本地运行 `udacity-steering-offline-01` 完成三轮 CPU 训练，第 2 轮验证 loss 最低。恢复该检查点后，2,436 帧测试集的 MAE 为 0.071633，RMSE 为 0.104802。已将预测 CSV 按原始帧号与源标签逐行核对，并用 CSV 独立复算指标。

Scheduler 本地验收入口使用固定的 Master 和 Benchmark 模型响应，并将 Benchmark 的数据、指标和图表交给临时小车适配器。适配器完成 Builder 两阶段交接，并调用同一套离线评估逻辑。成功后 `scheduler_result.json` 保存节点状态、训练指标和产物路径。 [本地适配器](../../donkeycar_hy/scheduled_evaluation.py)

```bash
python -m donkeycar_hy.scheduled_evaluation \
  --data data/udacity/donkey_center \
  --split data/udacity/benchmark_split.json \
  --output runs/udacity-steering-scheduled-01 \
  --epochs 3 --batch-size 16
```

已用上述命令在本地完成三轮 CPU 训练。Benchmark、Builder 本地适配、程序构建、Runner 和报告节点均成功，调度汇总引用了 2,436 帧测试数据的预测 CSV、指标摘要和两张曲线。

| 待与同学对齐 | Builder／Runner 需要实现的交接 |
| --- | --- |
| 回归任务配置 | 在 Builder 能力表和内部 Schema 中登记 `steering_regression` 与 `UdacityCenterFrames`。按回归配置读取 `dataset.split` 及 `source.params.data_dir`，分类继续使用自己现有的字段 |
| 数据与模型装配 | 复用独立入口的 `load_driving_splits` 校验清单，按 `DonkeyDataset.frame_indices` 映射原始帧号，保留测试片段与帧 ID。装配已有 DonkeyNet，目标和输出使用浮点 `[N, 1]`，损失用 MSE |
| 回归输出与检查点 | 从 `outputs.metrics` 和 `outputs.visualization` 读取所选回归组件。Trainer 保存验证 loss 最低的 Hytorch 检查点，Runner 恢复该检查点后按固定帧序评估整个测试集，输出样本级预测、全量 MAE／RMSE、图表及对应产物路径。发布给模拟器推理适配器时附预处理约定和检查点标识 |
| 同条件复跑 | Builder 与性能实验入口约定同一训练帧清单、模型配置、初始权重和训练预算。Runner、GPU Monitor 产出耗时与资源记录供 Reporter 和 Verifier 使用 |

## 实施顺序与验收

| 阶段 | 负责人 | 验收 |
| --- | --- | --- |
| 任务交接与配置生成 | Master 与 Benchmark | 已用固定 Master 响应验证 Scheduler 从正式字段读取需求，覆盖 MNIST、小车、关闭图表和缺路径。选择器单测覆盖默认许可和依赖冲突 |
| MNIST 全链路 | Benchmark 与 Builder | 本地已用固定响应和小型测试数据接通 Scheduler、Builder、CPU Runner，验证了 20% 验证比例、Top-3 和两张曲线 |
| 小车离线装配 | 本地适配器已可验收，正式接入由 Builder 与数据准备负责 | 以回归交接 JSON 和分段清单为输入，装配中心相机数据、DonkeyNet、MSE 和训练／验证／测试三组数据 |
| 小车离线评估 | 本地已用真实驾驶记录验收，Benchmark 定义口径，Runner 执行 | 固定切分产出 MAE、RMSE、样本数、预测 CSV、loss 曲线和转向叠图 |
| 同条件训练性能 | 实验规划、GPU Monitor 和训练执行侧 | 复用 Benchmark 配置，使用同一固定驾驶负载产出 Hytorch 基线、优化配置与 PyTorch 对照的耗时、吞吐和资源报告，附共同条件及回归误差 |
| 模拟器闭环 | 小车推理与评估联调 | 用同一检查点跑模拟器，记录每次完圈、接管或失败和对应回放 |

正式 Builder 接入后，沿用当前真实数据和固定切分，复验离线指标与图表。随后复跑同条件训练对照，并用选定的 Hytorch 检查点验收模拟器闭环。 [本地验证入口](README.md#scheduler-联调)
