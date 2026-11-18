# Scheduler 接口引用

## 当前职责边界

Scheduler 根据 Master 输出初始化任务图、接收并转发上下文及上游结果、保存已经完成或失败的模块返回信息，并组织后续模块执行。模块在完成本次职责后返回；例如 Builder 的配置生成与程序构建仍按已约定的两个阶段交接，PS 配置补充关系不变。

Runner 启动后负责整个训练过程，内部组织监控、指标及产物记录、启用时的算子优化调用、策略应用、效果评估及回退。启用的 GPU Monitor 在训练期间持续工作，Runner 在训练结束或失败后统一返回结果。Scheduler 不再按轮次推进训练、定期调用监控，或持续累计训练快照；它只保存 Runner 完成后的结果与模块间调用记录。

训练期间监控和优化模块的结果先交给 Runner，再随 Runner 结果返回 Scheduler。训练完成后的报告材料由 Scheduler 从已保存的模块结果中整理。Reporter 调用后，其成功或失败仍需记录。

默认 CLI 使用 module_scheduler 完成上述交接。旧阶段入口保留在 workflow.py。

本目录按交互方向提供以下 Schema 入口，详细字段通过相对引用维护在对应公共或模块定义中：

| 文件 | 方向 |
| --- | --- |
| [input.schema.json](input.schema.json) | Master → Scheduler，启动输入，要求 ready |
| [output.schema.json](output.schema.json) | Scheduler → 普通子模块，每次调用分发的数据 |
| [module_result.schema.json](module_result.schema.json) | 子模块 → Scheduler，执行结果 |
| [reporter_input.schema.json](reporter_input.schema.json) | Scheduler → Reporter，报告汇总输入 |

Scheduler 启动输入引用 [Master 输出](../master/output.schema.json)，仅在 `status=ready` 时启动调度。

- 向子模块发起调用：[TaskContext](../common/task_context.schema.json)。
- 接收子模块返回：[AgentResult](../common/agent_result.schema.json)。
- 汇总信息交给 Reporter：[Reporter 输入](../reporter/input.schema.json)。

上述定义各维护一份，Scheduler 通过引用使用；模块业务字段后续在各模块接口中细化。

## 1. 接收任务并确定执行节点

输入示例对应 `input.schema.json`。用户要求训练 CNN、使用两张 GPU，并允许默认设置。Scheduler 读取启用状态，按既定任务图安排 Benchmark、Builder 配置生成、PS 配置补充、Builder 构建和训练等步骤。

```json
{
  "schema_version": "1.0",
  "status": "ready",
  "primary_intent": "train",
  "default_policy": "allowed",
  "shared_context": {
    "raw_input": "训练CNN用于手写数字识别，使用两张GPU，允许默认设置。",
    "summary": "使用两张GPU训练手写数字识别CNN"
  },
  "modules": {
    "benchmark": {"activation": "on", "context_summary": "手写数字识别", "evidence": ["手写数字识别"], "trigger": null},
    "training_builder": {"activation": "on", "context_summary": "训练CNN用于手写数字识别", "evidence": ["训练CNN", "手写数字识别"], "trigger": null},
    "transfer_learning": {"activation": "off", "context_summary": "", "evidence": [], "trigger": null},
    "gpu_monitor": {"activation": "off", "context_summary": "", "evidence": [], "trigger": null},
    "operator_optimization": {"activation": "off", "context_summary": "", "evidence": [], "trigger": null},
    "ps_training": {"activation": "on", "context_summary": "使用两张GPU", "evidence": ["使用两张GPU"], "trigger": null},
    "reporter": {"activation": "on", "context_summary": "", "evidence": [], "trigger": null}
  },
  "clarification": null
}
```

若 Master 返回 `needs_rephrase` 或 `needs_more_info`，交互程序先处理用户补充，不将该结果作为有效启动输入。

## 2. 收集模块结果并向下游分发

以下演示 Builder 配置生成阶段返回结果，Scheduler 再调用 PS。`payload` 内的训练配置字段仅为说明数据流而举例，尚未作为具体模块的正式字段约定。

Builder → Scheduler，对应 `module_result.schema.json`：

```json
{
  "status": "succeeded",
  "payload": {
    "training_config": {"model": "CNN", "global_batch_size": 32}
  },
  "events": [],
  "error": null,
  "mock": true
}
```

Scheduler → PS，对应 `output.schema.json`。将 Builder 的 `payload` 放入 `upstream.training_builder`，同时传入用户共享上下文和 PS 专属要求。PS 在训练前调用，因此 `epoch` 为 `null`。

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
      "training_config": {"model": "CNN", "global_batch_size": 32}
    }
  },
  "memory_summary": [],
  "prior_trace": []
}
```

此处 `prior_trace` 为空表示本次调用没有附带执行记录，不代表 Scheduler 没有保存记录。模块成功或失败由返回状态表明，Scheduler 另行维护节点状态和完整调用记录。

## 3. 保存完成结果并汇总给 Reporter

下面延续同一示例，假设 PS 配置阶段失败。所有数据均为文档模拟示例，不代表真实运行。

PS → Scheduler，对应 `module_result.schema.json`：

```json
{
  "status": "failed",
  "payload": {},
  "events": [],
  "error": "示例：无法取得可用GPU资源信息",
  "mock": true
}
```

Scheduler 记录 PS 失败，阻断依赖它的训练构建及训练步骤，汇集已有结果交给 Reporter。下面对应 reporter_input.schema.json。

```json
{
  "task": {
    "run_id": "example-run-001",
    "description": "训练CNN用于手写数字识别，使用两张GPU，允许默认设置。",
    "default_policy": "allowed",
    "mock": true
  },
  "execution": {
    "status": "failed",
    "calls": [
      {"node_id": "benchmark", "status": "succeeded"},
      {"node_id": "training_builder", "status": "succeeded"},
      {"node_id": "ps_training", "status": "failed", "error": "示例：无法取得可用GPU资源信息"}
    ],
    "blocked_steps": ["training_build", "training_start"],
    "reason": "PS配置失败，未启动训练"
  },
  "configuration": {
    "status": "incomplete",
    "note": "已有部分准备结果，但尚未形成并实际执行完整训练配置"
  },
  "training": {
    "status": "not_started",
    "reason": "训练准备阶段失败"
  },
  "resource_optimization": {
    "status": "not_enabled",
    "note": "本任务未启用GPU监控与算子优化"
  },
  "artifacts": []
}
```

报告输入中的 `execution` 描述 Reporter 调用前的执行事实。Reporter 自身的成功或失败，由其返回结果交给 Scheduler 后另行记录。
