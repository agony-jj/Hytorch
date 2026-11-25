# Benchmark Agent 首版详细设计

课堂对接稿。首版覆盖手写数字和服饰图像分类。Benchmark 在训练前把用户需求转成数据集、划分、指标和图表配置，提供选择理由。Training Builder 接收这些配置并装配 Hytorch 组件，Training Runner 执行训练和评估，Reporter 展示选择理由与实际结果。[飞书工作流设计](https://ucnh61avqxfp.feishu.cn/wiki/OkxkwxmICirQ4pk36olcpTInnxG) · [现有 Benchmark 接口](output.schema.json) · [Builder 接口](../training_builder/README.md)

## 输入与处理流程

1. Scheduler 提供 `TaskContext`。Benchmark 使用 `module_context` 提取模块需求，用 `module_evidence` 和 `shared_context.raw_input` 核对用户指定、否定或委托决定的内容。准备阶段的 `epoch` 为 `null`，`upstream` 为 `{}`。 [TaskContext Schema](../common/task_context.schema.json)
2. LLM 提取任务目标、数据集和位置、划分、指标及参数、图表要求，保留对应的原文片段。字段状态区分明确指定、明确关闭、未提及和有歧义。`default_policy` 由 Scheduler 原样传入，程序读取原值。
3. 程序根据 profile 统一名称，匹配任务与数据集，按默认许可补齐缺项，再检查参数和跨字段依赖。未知名称、互相冲突的要求和无法识别的任务目标进入失败处理。
4. 校验输出并返回 `AgentResult`。成功时 Scheduler 将 `payload` 原样交给 Builder，Reporter 用其中的 `selection_reason` 解释选择。 [Scheduler 实现](../../autopilot/module_scheduler.py)

## 首版支持范围

### 任务与数据集

`task.type` 固定为 `image_classification`，对应单标签图像分类。`task.description` 写用户要解决的问题，例如“手写数字识别”。首版每次运行选一个数据集。

| 数据集标识 | 可匹配的任务 | 规格 | `source.params` |
| --- | --- | --- | --- |
| `MNIST` | 手写数字识别，或由用户委托选择的通用图像分类演示 | 10 类，`[1, 28, 28]` | `{}`，由 Hytorch 使用自身的数据缓存和下载流程 |
| `FashionMNIST` | 服饰类别识别 | 10 类，`[1, 28, 28]` | `{"data_dir": "用户提供的目录"}`，目录参数必填 |

`FashionMNIST.data_dir` 用于数据缓存和查找，下载及文件读取由 Builder 的数据加载器处理。首版对 `EMNIST`、`SVHN`、`Spiral`、自定义数据集和多数据集对比返回范围提示。Builder 的组件能力表包含额外的数据源，Benchmark 首版按上表选择。 [Builder 能力表](../../autopilot/profiles/training_builder/capabilities.v1.json) · [数据装配](../../autopilot/training_builder/loaders/dataset.py)

`dataset.validation_fraction` 表示从官方训练集留出的比例，范围为 `0 ≤ fraction < 1`，`0` 表示关闭验证集。正比例对应的训练和验证样本都须非空，由数据加载器按实际样本数和 Builder 的运行种子划分。官方测试集保留给最终评价。 [数据划分说明](../training_builder/internal.md)

### 评价指标与图表

| 指标 `type` | `params` | 校验与结果 |
| --- | --- | --- |
| `accuracy` | `{}` | 输出分类准确率 |
| `top_k_accuracy` | `{"k": 3}` | `k` 为整数，范围为 `1` 到 `num_classes`，例如 Top-3 对应 `k=3` |
| `precision_recall_f1` | `{"average": "macro"}` | `average` 为 `macro`、`micro` 或 `weighted`。当前组件同时输出 precision、recall 和 F1，每次运行支持一种平均方式 |

| 图表 `type` | 内容 | 前置条件 |
| --- | --- | --- |
| `loss_epoch` | 每轮训练和验证 loss 曲线 | `validation_fraction > 0`，loss 由 Trainer 自动记录 |
| `accuracy_epoch` | 每轮训练和验证 accuracy 曲线 | `validation_fraction > 0`，且 `metrics` 含 `accuracy` |

同义表达先归一化。例如 `loss_curve` 转为 `loss_epoch`，“宏平均 F1”转为 `precision_recall_f1` 并指定 `average=macro`。完全相同的配置去重。多个不同的 `k` 可同时保留，多种 F1 平均方式会发生输出名冲突，需要用户选择一种。ROC、AUC、混淆矩阵图和单独的训练曲线请求超出首版范围。 [指标参数 Schema](../training_builder/internal.schema.json) · [指标和图表装配](../../autopilot/training_builder/loaders/outputs.py)

## 默认值与缺参

合法的显式值优先。`0` 和明确关闭得到的 `[]` 都是有效值。默认值只填补用户未指定的字段，显式冲突需要用户确认如何取舍。

| 缺项 | `allowed` | `undecided` 或 `declined` |
| --- | --- | --- |
| 数据集 | 手写数字目标匹配 `MNIST`，服饰分类匹配 `FashionMNIST`。用户只要求通用图像分类并允许默认设置时，选择 `MNIST` 作为演示数据。任务目标不明时请用户描述要识别的对象 | 请用户指定数据集。已明确指定支持的数据集时，可由该数据集确定任务类型 |
| `FashionMNIST` 的 `data_dir` | 请用户提供运行环境中的目录 | 请用户提供运行环境中的目录 |
| `validation_fraction` | `0.1` | 请用户给出比例或明确关闭验证集 |
| 指标列表 | `accuracy` | 未提出指标要求时填 `[]`。明确要求评估指标但没有可解析选项时，请用户指定 |
| 已要求 Top-k，缺少 `k` | `5` | 请用户指定 `k` |
| 已要求 F1，缺少 `average` | `macro` | 请用户指定平均方式 |
| 图表列表 | 有验证集时补 `loss_epoch`，有验证集且配置了 `accuracy` 时再补 `accuracy_epoch`。关闭验证集时填 `[]` | 未提出图表要求时填 `[]`。明确要求绘图但没有可解析选项时，请用户指定 |

用户说“不要图表”时，始终输出 `visualization: []`。用户明确关闭验证集却要求 loss 或 accuracy 双曲线时，指出冲突并询问要保留哪一项。用户要求 accuracy 曲线但明确选的指标只含 F1 时，请用户确认是否加入 `accuracy`。用户未指定指标且允许默认时，默认的 `accuracy` 可以直接满足曲线依赖。

## Builder 交接

成功的 Benchmark `AgentResult` 使用 `status: "succeeded"`、`events: []`、`error: null`、`mock: false`。以下字段组成 `payload`，Scheduler 将它放在 Builder 的 `upstream.benchmark`。

| 字段 | 首版约定 | 下游用途 |
| --- | --- | --- |
| `task` | `{type, description}` | Builder 确认分类任务并理解模型目标 |
| `dataset` | `{source: {type, params}, validation_fraction, num_classes}` | Builder 装配数据和划分，按类别数校验分类头 |
| `metrics` | `[{type, params}]`，可为空 | Builder 写入 `outputs.metrics` |
| `visualization` | `[{type}]`，可为空 | Builder 提取 `type` 写入 `outputs.visualization` |
| `selection_reason` | `{task, dataset, metrics, visualization}`，四项均为短文本 | Reporter 区分用户明确要求、按任务匹配和获准采用的默认值。划分理由放在 `dataset` 项 |

[Training Builder TaskContext 样例](examples/training_builder_context.json) 可以直接作为现有 Builder CLI 的 `--context` 输入。样例里，用户指定了三个指标和两张图，MNIST 与 10% 验证集由 Benchmark 按已获准的默认规则补齐。Builder 的 `module_context` 和 `module_evidence` 记录 MLP、CPU 和训练轮数。 [Builder 映射实现](../../autopilot/training_builder/configuration.py)

## 失败与补充输入

沿用公共 `AgentResult` 的 `failed` 状态。`error` 写清失败类别、字段、原因和需补充的值，`payload` 可用 `{}`。当前 Scheduler 在 Benchmark 失败后停止准备流程，Reporter 可汇总失败原因。用户补充后由入口重新构造 `TaskContext` 执行。 [AgentResult Schema](../common/agent_result.schema.json) · [Scheduler 实现](../../autopilot/module_scheduler.py)

| 情形 | 返回方式 |
| --- | --- |
| 有可用默认值，但 `default_policy=undecided` | 指出缺失字段，并提示可补值或允许使用默认设置 |
| 用户拒绝默认值，或字段没有默认值 | 请求补充具体字段，例如 `dataset.source.params.data_dir` |
| 显式值格式错误、超出范围或互相冲突 | 指出冲突字段和允许的值，例如 `metrics.top_k_accuracy.params.k` 超过 10 |
| 请求超出首版范围 | 说明哪些要求无法执行，例如用 `CIFAR-10` 训练或输出混淆矩阵图 |

例如用户指定 `FashionMNIST`，但遗漏 `data_dir`。

```json
{
  "status": "failed",
  "payload": {},
  "events": [],
  "error": "缺少 dataset.source.params.data_dir。请提供 FashionMNIST 在训练环境中的数据目录。",
  "mock": false
}
```

## 联调验收

| 用例 | 预期 |
| --- | --- |
| 手写数字识别，允许默认，指标和图表均未指定 | MNIST、10% 验证集、accuracy、loss 与 accuracy 双曲线，附选择依据 |
| 明确用 FashionMNIST，提供目录、20% 验证集、macro F1，并关闭图表 | 保留明确选项，输出 macro F1 对应组件和空图表列表 |
| 明确关闭验证集，未要求图表，允许默认 | `validation_fraction: 0`，图表列表为空 |
| 要画 accuracy 曲线，同时关闭验证集 | 返回冲突，Builder 和 Runner 不启动 |
| Top-11、缺少 FashionMNIST 目录、拒绝默认时缺少验证比例 | 分别给出对应字段、允许范围或补充方式 |
| 交接 JSON 进入真实 Builder 和 CPU Runner | Builder 接收三个指标和两张图的选择，Runner 输出评价指标和曲线文件 |

课堂需确认的产品约定包括 FashionMNIST 是否纳入首版、10% 验证比例、Top-5、宏平均 F1 和有验证集时的默认图表，以及缺参后由哪个入口接收补充并重试。
