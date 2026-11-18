# Benchmark Agent 接口说明

## 输入

输入复用 [TaskContext](../common/task_context.schema.json)，不单独创建输入 Schema。Scheduler 提供共享原文、Benchmark 专属摘要、原文依据和默认设置许可。当前 Benchmark 位于准备流程起点，无上游业务结果，`upstream` 为空对象，`epoch` 为 `null`。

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

初版 `task.type` 仅列入当前讨论明确的 `image_classification`。这只是接口范围的初始取值，不表示已经实现真实训练能力；新增任务类型需在确认模块支持范围后扩展枚举，不应将其他任务强行归入图像分类。

以下为模拟成功结果。除 `task.type` 和 `task.description` 外，各业务对象内部的 `name`、`source` 等字段均为说明用途的示例，尚未定稿；示例中的数据集、指标和图表由 Benchmark 模拟选择，不代表用户显式指定。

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

本次仅记录接口设计，尚未改造现有 Benchmark mock、Training Builder 或 Reporter。Schema 能检查公共状态、五类信息的结构和任务类型枚举，但数据集与任务是否兼容、指标是否适用等仍需后续模块校验。内部字段完善前，宏观结构校验通过不代表完整业务配置可执行。
