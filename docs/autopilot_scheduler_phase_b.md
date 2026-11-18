# 调度器阶段 B：训练模拟与检查点事件

> 历史阶段记录：PS 已调整为训练前的可选配置步骤，不再参与训练中策略选择。现行 mock 流程见[实现说明](autopilot_implementation.md)。

## 目标与边界

阶段 B 在阶段 A 的 `prepare()` 之后推进一段模拟训练。调度器依据显式 `RunPolicy` 把会话推进到下一个检查点，读取 `TrainingSnapshot`，并在**尚未训练结束**的检查点调用已启用的 GPU Monitor。监控事件和逐次调用 trace 留给阶段 C 使用。本阶段不选择或应用 Operator Optimization、PS Training 策略，不写 Memory，也不生成最终 Reporter；这些节点保持 `not_started`。

训练和 GPU 状态都来自固定 fixture。模拟的 loss、吞吐和显存数字仅用来验证流程，不能用于评价真实 Hytorch 性能。

## 契约与执行规则

`RunPolicy` 必须显式提供 `total_epochs`、`checkpoint_interval`、`evaluation_window`、`workload_key`、`objective_metric`、`objective_direction`。前三项为正整数；`evaluation_window` 必须是检查间隔的整数倍。调度器不推断轮数或检查间隔。策略在调用任何子模块前校验。

`TrainingRunner` 接收每一轮的 `metrics`、`throughput`、累计 `elapsed_seconds` 和 `resources`；可为某轮指定 `events` 或 `failed/error`。`start(session, policy)` 校验 fixture 轮数，`advance_to_next_checkpoint(K)` 推进至下一 `K` 的整数倍或最后一轮。如果中途出现失败，则立即返回失败轮次，不跳到检查点。`TrainingSnapshot` 包含 epoch、指标、资源、事件、运行状态和 `mock` 标记；调度器再次校验返回值，防止接入真实 Runner 后因无效快照导致错误循环。

`ScriptedAgent` 按调用次序返回预设 `AgentResult`，可声明预期 epoch，保存实际收到的 `TaskContext`。因此测试能够验证监控调用的轮次、次数和上下文。普通启用的 GPU Monitor 在每个**中途**检查点调用；条件启用的 GPU Monitor 仅在该检查点的训练快照含匹配触发事件时调用。只有 Monitor 自己输出的注册事件会进入 `observed_events`，供阶段 C 判断后续策略；未满足条件时 trace 记 `trigger_not_met`。最终轮次无论是否恰好为 `K` 的整数倍，均不再调用 Monitor。

`run_training_stage()` 返回阶段 A 的图、状态、输出和 trace，并增加 `checkpoints`。状态为 `training_completed`、`training_failed`、`preparation_failed` 或非训练任务的 `prepared`。每个 checkpoint 保留快照、Monitor 结果及观察到的事件。Monitor 失败会记录失败但训练继续；训练失败则立即停止，且不会产生成功的 `training_finish` 输出。Reporter 的最终汇总将在阶段 D 实现。

## 验收与运行

固定 fixture 自动验证：检查点和监控调用次数、条件事件、未启用监控、训练轮数小于 `K`、监控失败后继续、训练中途失败、策略及 fixture 校验，以及阶段 A 的回归测试。无需 API Key、GPU 或外部服务。

在项目目录执行：

```powershell
python -m unittest discover -s tests -p test_autopilot.py
python -m unittest discover -s tests -p test_autopilot_scheduler_phase_b.py -v
python -m autopilot --demo --simulate-training
python -m autopilot --demo --simulate-training --mock-resource-pressure
```

命令行演示固定为 5 轮、`K=2`、评估窗口 2 轮；监控仅在第 2、4 轮运行。`--mock-resource-pressure` 使演示 Monitor 在检查点输出模拟资源压力事件，但阶段 B 不调用优化 Agent。这些数字只属于演示 fixture，不是系统默认训练配置。
