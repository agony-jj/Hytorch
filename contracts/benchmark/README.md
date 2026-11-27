# Benchmark Agent 接口说明

## 配置生成入口

`autopilot.benchmark.select_benchmark(requirements, default_policy=...)` 接收 Master 识别出的结构化任务需求，并返回公共 AgentResult。需求沿用下方 `payload` 中的 `task`、`dataset`、`metrics` 和 `visualization` 字段。程序匹配已登记的任务，按默认许可补缺并校验配置。显式传空数组表示关闭指标或图表。成功结果的 `payload` 即可保存成 Benchmark 配置 JSON。

```python
from autopilot.benchmark import select_benchmark

result = select_benchmark(
    {"task": {"description": "手写数字识别"}},
    default_policy="allowed",
)
```

小车配置可用 `steering_regression` 或目标“小车转向回归”，并传入 `dataset.source.params.data_dir` 和 `dataset.split.path`。独立入口校验配置及依赖，实际数据与切分清单由后续数据装配时读取。两条路径均可通过 `python -m pytest -q tests/test_benchmark.py` 离线验证。 [多任务设计与样例](design.md)

## 兼容当前文本摘要的提取入口

`autopilot.benchmark.run_benchmark(context, model)` 接收下方的 `TaskContext` 和实现了 `complete(messages) -> str` 的 `SemanticModel`。模型输出包含结构化 `requirements`、各字段的原文 `evidence`，以及需要澄清的显式要求 `unresolved`。程序核对原文片段和提取的数据路径，按 `TaskContext.default_policy` 运行选择器。用户说“不要画图”时，提取结果用 `visualization: []` 保留这一要求。

格式错误或缺乏原文依据的响应会要求模型修正一次。显式要求无法满足时，返回需澄清的字段和原文。可用固定模型响应运行 `python -m pytest -q tests/test_benchmark_extraction.py`，覆盖 MNIST、小车及关闭图表。

## Scheduler 联调

`autopilot.module_scheduler.execute` 读取 Master 输出中的 `modules.benchmark.requirements`，沿用顶层 `default_policy` 调用配置生成器。只请求 Benchmark 时，生成成功的配置在 `report_input.configuration.benchmark` 中，配置状态为 `complete`。Master 启用训练时，成功结果的 `payload` 进入 Builder 的 `upstream.benchmark`，模型运行由训练链路处理。[Master 输出契约](../master/output.schema.json) · [本地 Udacity 小车配置](examples/udacity_steering_config.json)

旧版 Master 输出没有 `requirements` 时，Scheduler 仍接受调用方的 `benchmark_requirements`，也可通过 `benchmark_model` 使用原有文本提取入口。单独请求 Benchmark 且缺少可用输入时返回缺参。Benchmark 失败时，调度器将原因交给已启用的 Reporter，并停止训练准备。

从仓库根目录运行 `python -m pytest -q tests/test_benchmark.py tests/test_benchmark_extraction.py` 可用固定响应验证正式入口、MNIST、小车、关闭图表、缺参及 Builder 收到的配置。`tests/test_training_builder_integration.py` 另有使用真实 CPU Runner 的 MNIST 联调。

## 输入

结构化入口使用 Master 契约中的 `modules.benchmark.requirements`。文本提取入口复用 [TaskContext](../common/task_context.schema.json)，由 Scheduler 提供共享原文、Benchmark 专属摘要、原文依据和默认设置许可。Benchmark 位于准备流程起点，`upstream` 为空对象，`epoch` 为 `null`。

```json
{
  "run_id": "example-run-001",
  "shared_context": {
    "raw_input": "训练CNN用于手写数字识别，允许默认设置。",
    "summary": "训练手写数字识别CNN"
  },
  "module_context": "手写数字识别",
  "module_evidence": ["手写数字识别"],
  "default_policy": "allowed",
  "epoch": null,
  "upstream": {},
  "memory_summary": [],
  "prior_trace": []
}
```

## 输出

输出遵循 [output.schema.json](output.schema.json)，复用公共 AgentResult 信封。成功时 `payload` 必须包含以下五类信息：

| 字段 | 宏观内容 |
| --- | --- |
| `task` | 任务类型及描述，`type` 使用枚举 |
| `dataset` | 数据集选择、来源、定位信息、划分及规格 |
| `metrics` | 评价指标及要求的列表 |
| `visualization` | 可视化方案列表，无需求时为空数组 |
| `selection_reason` | 上述选择的依据 |

选择器支持 `image_classification` 和 `steering_regression`。当前 Builder 可消费图像分类结果，转向回归的训练集成仍待接入。

下例保留早期 mock 的字段形态。独立选择器的规范字段及配置见 [两类任务的交接样例](design.md#builder-交接)。

```json
{
  "status": "succeeded",
  "payload": {
    "task": {"type": "image_classification", "description": "手写数字识别"},
    "dataset": {"name": "MNIST", "source": "示例数据集目录"},
    "metrics": [{"name": "accuracy"}],
    "visualization": [{"name": "loss_curve"}],
    "selection_reason": {
      "dataset": "示例：MNIST对应手写数字识别任务",
      "metrics": "示例：用准确率衡量分类结果",
      "visualization": "示例：用损失曲线展示训练变化"
    }
  },
  "events": [],
  "error": null,
  "mock": true
}
```

失败时允许 `payload` 为空或包含已有部分结果，必须提供错误信息：

```json
{
  "status": "failed",
  "payload": {},
  "events": [],
  "error": "示例：未找到符合用户要求的数据集",
  "mock": true
}
```

Scheduler 收集业务结果并传递到下游，Training Builder 将其映射到最终训练配置的位置，Reporter 使用选择结果及依据生成报告。本接口采用 Benchmark 自身的字段名，不绑定最终训练配置中的嵌套路径。

## 当前边界

Schema 校验公共状态、五类信息的结构和任务类型枚举。独立选择入口另外检查任务与数据集匹配、选项参数和图表依赖。默认 Autopilot CLI 继续使用现有的 mock 演示配置。
