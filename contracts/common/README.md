# 公共调用接口

当前设计中，模块完成本次职责或失败后返回 AgentResult；Runner 的一次职责覆盖整个训练过程，不在每个检查点向 Scheduler 返回。训练期间的内部信息由 Runner 收集，完成后一起交接。Builder 已约定的配置生成和构建两个阶段分别完成后交接。

- [TaskContext](task_context.schema.json)：Scheduler 传给子模块的输入。共享及模块专属上下文来自 Master，`upstream` 由 Scheduler 根据依赖关系整理，通常取自前序模块的 `payload`。
- [AgentResult](agent_result.schema.json)：子模块返回的执行结果。Scheduler 保存调用状态和错误信息，再按依赖关系传递业务结果。

成功结果示例：

```json
{"status": "succeeded", "payload": {}, "events": [], "error": null, "mock": true}
```

失败结果示例：

```json
{"status": "failed", "payload": {}, "events": [], "error": "模块执行失败", "mock": true}
```

这些公共结构对应 `autopilot/contracts.py` 的现有类型。具体模块仍需进一步约定 `payload`、`upstream`、历史记录与执行记录中的业务内容。原文依据是否确实来自用户输入、上游结果是否满足依赖等语义约束需要程序检查。
