# Training Builder 接口说明

内部配置及两个完整样例见 [训练配置 v1 与加载映射](internal.md)。模块间传递的 PS 业务子集继续使用本页的输出协议。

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

## 生成内部配置

`ConfigurationBuilder.draft(context, ps_enabled=...)` 接收 Scheduler 的 TaskContext。Benchmark payload 需提供 task、dataset、metrics 和 visualization。dataset 使用已选定的数据集名称或 `source.type/params`，并提供 `validation_fraction`。类别数可由已选数据集的 Profile 取得。指标和可视化沿用 Benchmark 的选择。

Builder 使用与 Master 相同的 `SemanticModel.complete` 接口和 DeepSeek 客户端。程序从内部 Schema 投影 LLM 可写字段，保留模型层、优化器与变换组件的参数约束。模型一次返回局部配置和待确认项。JSON 或 Schema 校验失败时提供错误并重试一次。

程序按字段补值，先确定映射所需的模型族、优化器及标签编码，再应用条件映射和固定默认值。显式值、`null` 和空列表均保留。采用默认表需要 `default_policy=allowed`。输出附带字段来源，配置校验会检查预处理后的样本形状和分类头。设备可用性在装配训练程序时检查。

在仓库根目录的 PowerShell 中设置 `DEEPSEEK_API_KEY` 后，可以用现成的 [TaskContext 示例](examples/configuration_context.json) 在线生成并验证配置。

```powershell
python -m autopilot.training_builder.configuration --context contracts/training_builder/examples/configuration_context.json --output generated_training.json
if ($LASTEXITCODE -eq 0) {
    python -m autopilot.training_builder.train --config generated_training.json --check-config
}
```

启用 PS 时，Scheduler 可读取 `draft.ps_request` 交给 PS Training。收到结果后，调用同一份草案的 `draft.finalize(ps_payload)`，完成分布式配置及 Worker 映射校验。独立 CLI 的 `--ps` 可查看待回填配置和 PS 请求。默认 Autopilot 演示仍使用模块 mock。

## 阶段验收

Training Builder 单进程 MVP 已完成。集成验收覆盖 Master 意图理解、Scheduler 转发、Benchmark mock、真实配置生成、训练程序装配和真实 Runner 的结果回传。可在仓库根目录运行 `python -m pytest -q tests/test_training_builder_integration.py` 离线复验。默认 Autopilot 演示使用模拟链路，真实 Runner 可从内部配置入口执行或由 Scheduler 显式接入。真实 Benchmark 和多卡 PS 执行由各自的集成阶段交付。
