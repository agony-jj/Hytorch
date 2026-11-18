# PS Training Agent 接口说明

PS Training 在训练前结合用户要求、Builder 生成的训练信息和自身查询的 GPU 资源，提出并经程序校验后输出分布式配置。单次训练期间 Worker 数量固定；当前仅设计接口，真实多卡适配和资源查询尚未完成。

## 输入：Scheduler → PS Training

复用公共 [TaskContext](../common/task_context.schema.json)。用户的分布式要求来自共享及本模块上下文；`upstream.training_builder` 是 [Builder 配置生成阶段](../training_builder/output.schema.json)的 `payload`。GPU 资源由 PS 内部工具查询，不由 Builder 传入。

```json
{
  "run_id": "example-run-001",
  "shared_context": {
    "raw_input": "训练CNN用于手写数字识别，使用两张GPU，允许默认设置。",
    "summary": "使用两张GPU训练手写数字识别CNN"
  },
  "module_context": "使用两张GPU",
  "module_evidence": ["使用两张GPU"],
  "default_policy": "allowed",
  "epoch": null,
  "upstream": {
    "training_builder": {
      "task": {"type": "image_classification", "description": "手写数字识别"},
      "model": {"name": "CNN"},
      "data": {"training_samples": 60000, "sample_shape": [1, 28, 28], "sample_dtype": "float32"},
      "training": {"global_batch_size": 32, "precision": "float32"}
    }
  },
  "memory_summary": [],
  "prior_trace": []
}
```

## 输出：PS Training → Scheduler → Training Builder

输出符合 [output.schema.json](output.schema.json)，通过 AgentResult 信封传递。成功结果中，`distributed_config` 包含模式、Worker 数量、Worker 到 GPU 的映射和通信元信息；`selection_reason` 记录选择依据。Scheduler 将业务 `payload` 交给 Builder 构建阶段，配置本身由 Builder 使用，依据也供 Reporter 汇总。

以下是假设资源查询成功后的示例，地址、端口等通信字段只是演示，具体字段及由谁、何时分配仍待确定；不代表真实训练已运行或端口已被占用。

```json
{
  "status": "succeeded",
  "payload": {
    "distributed_config": {
      "mode": "ps",
      "worker_count": 2,
      "workers": [
        {"worker_id": 0, "gpu_id": 0},
        {"worker_id": 1, "gpu_id": 1}
      ],
      "communication": {"host": "127.0.0.1", "port": 29500}
    },
    "selection_reason": "示例：用户要求使用两张 GPU，且资源查询和配置校验均满足要求。"
  },
  "events": [],
  "error": null,
  "mock": true
}
```

查询失败或配置无法满足要求时返回失败，Scheduler 不应把空配置当作成功结果：

```json
{
  "status": "failed",
  "payload": {},
  "events": [],
  "error": "示例：无法获取可用 GPU 资源信息。",
  "mock": true
}
```

## 后续程序校验

Schema 约束字段类型和基础范围；程序还需检查 Worker 数量与列表长度一致、Worker 编号与 GPU 分配无重复、设备确实可用且满足用户限制，以及全局 batch 等配置是否兼容。GPU 编号规则和通信配置的具体语义需在适配实现时确定。不能仅凭 Schema 通过就认定配置可执行或最优。

默认 CLI 的 PS mock 会返回该协议的配置，Builder 在构建时读取 Worker 映射。设备与通信地址均为模拟值。
