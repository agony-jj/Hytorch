# Training Builder 接口说明

配置生成阶段交给 PS Training 的信息见 [output.schema.json](output.schema.json)。完整训练配置属于 Builder 内部协议。构建阶段交付可执行的 Python 训练程序对象，Scheduler 将其作为 `run(program, controls)` 的第一个参数传给同进程 Runner。见 [Runner 交接约定](../training_runner/README.md)。

## 输入示例：Scheduler → 配置生成阶段

输入复用 [TaskContext](../common/task_context.schema.json)。`upstream.benchmark` 是 Benchmark 的业务 `payload`，不包含 AgentResult 信封。下例的 Benchmark 内部业务字段仅作示例，具体字段尚待细化。

```json
{
  "run_id": "example-run-001",
  "shared_context": {"raw_input": "训练CNN用于手写数字识别，使用两张GPU，允许默认设置。", "summary": "使用两张GPU训练手写数字识别CNN"},
  "module_context": "训练CNN用于手写数字识别",
  "module_evidence": ["训练CNN", "手写数字识别"],
  "default_policy": "allowed",
  "epoch": null,
  "upstream": {
    "benchmark": {
      "task": {"type": "image_classification", "description": "手写数字识别"},
      "dataset": {"name": "MNIST"},
      "metrics": [{"name": "accuracy"}],
      "visualization": [{"name": "loss_curve"}],
      "selection_reason": {"dataset": "示例：适合手写数字识别"}
    }
  },
  "memory_summary": [],
  "prior_trace": []
}
```

## 输出示例：配置生成阶段 → Scheduler → PS Training

Scheduler 接收以下 AgentResult 后，将其 `payload` 作为 PS 调用输入的 `upstream.training_builder` 传递。用户的 GPU 使用要求另由 Scheduler 通过上下文传递；可用 GPU 由 PS 内部查询。示例值均为假设，并非真实训练结果。

```json
{
  "status": "succeeded",
  "payload": {
    "task": {"type": "image_classification", "description": "手写数字识别"},
    "model": {"name": "CNN"},
    "data": {"training_samples": 60000, "sample_shape": [1, 28, 28], "sample_dtype": "float32"},
    "training": {"global_batch_size": 32, "precision": "float32"}
  },
  "events": [],
  "error": null,
  "mock": true
}
```

成功输出要求 `task`、`model`、`data`、`training` 四类，以及模型标识和全局 batch size；无法可靠取得的样本数、形状、参数数量等可选信息应省略，不应猜测。失败时沿用 AgentResult 约定：`status` 为 `failed`，`error` 提供非空说明，`payload` 可为空或保留部分结果，Scheduler 不应将其视为成功结果继续执行。

默认 CLI 的 Builder mock 使用本协议，构建阶段将 PS 的 Worker 映射带入 MockProgram，并由 Scheduler 一次交给 Runner。
