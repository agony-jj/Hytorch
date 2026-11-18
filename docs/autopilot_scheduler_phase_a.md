# 调度器阶段 A：契约、固定图与准备流程

> 历史阶段记录：PS 已调整为训练前的可选配置步骤，不再参与训练中策略选择。现行 mock 流程见[实现说明](autopilot_implementation.md)。

## 目标和边界

阶段 A 接收**已经通过 Master v1 校验且状态为 `ready`** 的结果，生成完整任务图的激活快照，并只运行准备节点。执行顺序固定为 `benchmark → training_builder → transfer_learning（可选）→ training_start`。`training_start` 在本阶段仅返回模拟训练会话描述，不推进 epoch。Master 状态为 `needs_rephrase` 或 `needs_more_info` 时禁止调度。

本阶段不实现真实 Benchmark 匹配、训练代码构建、迁移学习、训练循环、监控、策略选择、Memory 和最终 Reporter。现有 `Scheduler.run()` 为兼容旧演示保留；阶段 A 的入口是 `Scheduler.prepare()`。

## 输入与调用契约

`autopilot/contracts.py` 定义了调度器传给 executor 的 `TaskContext` 和 executor 的 `AgentResult`：

| 字段 | 作用 |
| --- | --- |
| `run_id` | 将一次准备流程与后续训练、trace 关联 |
| `shared_context` | Master 保存的用户完整输入及共享摘要 |
| `module_context`、`module_evidence` | Master 针对当前模块提取的语义摘要和原文依据 |
| `default_policy` | 用户是否允许缺省配置；子模块自行据此解析配置 |
| `epoch` | 阶段 A 恒为 `null`，留给后续训练检查点 |
| `upstream` | 当前节点直接依赖节点的结构化 `payload`；关闭节点不产生结果 |
| `memory_summary`、`prior_trace` | 阶段 A 为空，后续阶段可填充 |

子模块的新接口返回 `{status, payload, events, error, mock}`。成功时 `status=succeeded`、`error=null`；失败时 `status=failed` 且提供错误文本。调度器只校验接口并传递 `payload`，不会从摘要中推断数据集、网络或训练参数。现有返回普通对象的 mock 会被包装为成功 `AgentResult`，供逐步迁移。`mock=true` 在 trace 中保留，避免把模拟结果误认作真实训练结果。

## 图与停止规则

完整图在 `FULL_GRAPH` 中静态声明；`build_graph()` 先校验 Master 输出，再按模块 `on/off/conditional` 建立激活快照。准备节点必须是 `on` 或 `off`，因为训练事件尚未产生；条件式准备节点直接报配置错误。Transfer Learning 启用时必须启用 Train Builder。训练起止节点由 Train Builder 的激活状态推导。Operator Optimization 或 PS Training 启用时仍要求 GPU Monitor 激活。

`prepare()` 给出 `run_id`、`graph`、`states`、`outputs`、`trace` 和 `training_session`。准备节点失败后，后续准备节点标记 `skipped/upstream_failed`，不会创建训练会话；完整图中的训练监控和 Reporter 节点保持 `not_started`，交给后续阶段处理。仅 Benchmark 运行而无需训练时返回 `prepared`；训练会话创建成功返回 `ready_for_training`；准备失败返回 `failed`。

## 验收标准与验证

1. 普通训练中，Benchmark 结果进入 Builder，Builder 的 `train_plan` 进入会话；关闭的 Transfer 标记 `skipped`。
2. 开启 Transfer 后，调用顺序为 Benchmark、Builder、Transfer、会话创建；Transfer 结果进入会话。
3. Master 阻塞状态不调用任何 executor；准备节点条件激活或 Transfer 缺少 Builder 时拒绝建图。
4. Benchmark、Builder 或 Transfer 失败时，后续准备节点不运行，`training_session=null`，trace 记录原因。
5. 既有 Master 和旧调度演示测试继续通过；不需要 API Key、GPU 或外部服务。

在项目目录执行：

```powershell
python -m unittest discover -s tests -p test_autopilot.py -v
python -m autopilot --demo --prepare-only
```

第二条命令使用固定离线意图和 mock executor，输出完整激活图及准备阶段 trace。真实模型的运行仍通过当前 PowerShell 会话的 `$env:DEEPSEEK_API_KEY` 配置。
