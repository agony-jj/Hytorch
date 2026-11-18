# 调度器阶段 D：Reporter 与完整流程验收

> 历史阶段记录：PS 已调整为训练前的可选配置步骤，不再参与训练中策略选择。现行 mock 流程见[实现说明](autopilot_implementation.md)。

## 目标和边界

阶段 D 增加 `Scheduler.run_full()`，把阶段 A 的准备、阶段 B 的检查点训练、阶段 C 的单策略与 Memory，以及最后的 Reporter 串成一个完整的 mock 工作流。Reporter 在准备或训练失败后仍会运行，汇总已发生的事实。用户明确关闭 Reporter 时不调用；Reporter 自身失败时保留先前执行结果与 trace，并将总状态标记为 `report_failed`。

完整训练必须显式提供 `RunPolicy` 和 Runner；启用优化模块时还必须提供 Memory。当前无训练会话的监控或优化意图只完成 Master 路由，不能通过 `run_full()` 假装已执行。`run_full()` 也不会下载数据、执行 Hytorch 训练、GPU 采样或真实优化。既有 `Scheduler.run()` 仍是兼容旧演示的一次性接口；新完整流程使用 `run_full()`。

## Reporter 输入与输出

调度器按既有 `TaskContext` 向 Reporter 传递共享用户摘要、Reporter 自己的上下文、上游模块输出、执行状态、图节点状态、检查点、策略记录、Memory 完整性标记与 Reporter 调用前的 trace。Reporter 若被设为条件启用，仅在相应监控事件出现后调用。Reporter mock 在 `autopilot/reporter.py` 中按程序规则构造 v1 报告，不使用 LLM 推断指标或配置。

报告字段为：

| 字段 | 内容 |
| --- | --- |
| `run_id`、`run_status`、`mock` | 关联运行、保留执行本身的状态并标明模拟结果 |
| `module_calls`、`agent_trace`、`node_states` | 实际成功调用及轮次；各 Agent 的调用、跳过、失败和输出；Reporter 调用前的节点状态 |
| `benchmark` | 实际选用内容、数据集、指标、可视化和选用原因；未成功时为 `null` |
| `training` | Builder 配置与计划、迁移结果、会话 ID、检查点、最终指标或失败前最后观测值 |
| `optimization` | 已评估策略及效果、未评估策略、优化调用 trace |
| `failures`、`memory_incomplete` | 准备、训练、监控、优化或 Memory 的失败信息与历史可靠性 |

`validate_report()` 校验字段、运行身份、状态及关键事实是否与调度器的结构化输入一致。Reporter 输出缺字段、伪造指标或错误状态时，报告被拒绝，`report=null`、`report_status=failed`、总 `status=report_failed`；原始 `execution_status`、`outputs` 和 `trace` 保留。成功报告不会把失败训练写成成功，也不会给未评估策略编造效果。

## 验收标准

`tests/test_autopilot_scheduler.py` 覆盖完整成功路径、迁移学习顺序、无监控事件、Benchmark/Builder/训练/Monitor/Memory 各类失败、Reporter 失败和伪造指标、用户关闭 Reporter、固定 fixture 重复报告一致，以及命令行演示。阶段 A–C 的专项测试继续通过。测试全部离线，不需要 API Key、GPU 或 Hytorch 训练环境。

在项目目录执行：

```powershell
python -m unittest discover -s tests -p test_autopilot*.py
python -m autopilot --demo --simulate-full --mock-resource-pressure --memory-file .\autopilot_runs\strategy_history.jsonl
```

第二条命令会输出 Master 结果和完整调度结果，并向指定 JSONL 文件追加一条模拟策略评估记录；重复运行会读取同类历史。演示固定轮数与指标仅用于验证调度，不能当作真实训练效果。全项目其他测试需要其各自的 NumPy、Flask 等依赖；Autopilot 验收可由上述专项命令独立完成。

## 在线 Master 与完整 mock 调度联测

不加 `--demo` 时，`--simulate-full` 会调用 DeepSeek 的 `deepseek-flash` 完成 Master 意图识别，然后把真实 Master 输出交给固定的 A–D mock 调度。测试前在**同一个 PowerShell 会话**设置环境变量；密钥不会在程序里再次输入，也不会打印：

```powershell
$env:DEEPSEEK_API_KEY = '<你的 DeepSeek API Key>'
$memFile = Join-Path $env:TEMP ("autopilot-online-" + [guid]::NewGuid().ToString() + ".jsonl")
python -m autopilot --master-only
python -m autopilot --simulate-full --mock-resource-pressure --memory-file $memFile
```

两次运行分别输入同一条明确的训练请求，例如“训练一个使用 MNIST 的图像分类模型，评估准确率和 F1，绘制 loss 曲线；训练时监控显存，显存紧张时优化算子，训练结束输出报告。”若 Master 提示信息不足，可输入 `d` 允许后续模块使用默认设置，或按提示补充。第一条命令应得到 `status=ready` 及相关模块上下文；第二条应得到 `execution_status=training_completed`、`report_status=succeeded`。当 Master 激活算子优化时，模拟资源压力会在第 2 轮触发一次策略评估。

在线范围仅为 Master。Benchmark 的数据集与指标、Builder 配置、训练指标、资源事件、策略效果和 Reporter 内容仍由固定 mock 生成。报告中的 `mock_dataset` 和模拟 loss 不是对 MNIST 的真实执行结果。若 DeepSeek 调用、模型输出或账户权限异常，本在线联测可能失败；离线自动测试不依赖这些外部条件。
