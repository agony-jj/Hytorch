# Autopilot 调度器与 mock 工作流开发计划

> 历史阶段记录：PS 已调整为训练前的可选配置步骤，不再参与训练中策略选择。现行 mock 流程见[实现说明](autopilot_implementation.md)。

## 1. 目标与现状

本次开发的目标是：给定已通过校验的 Master v1 输出，调度器按固定工作流启用模块、传递上下文和上游结果，并用可重复的 mock 数据跑通准备、训练检查点、单策略优化、Memory 回写和 Reporter 汇总。**验证对象是调度流程，不是真实训练效果。**

依据：[Master 输出协议](autopilot_master_first_development_guide.md)、[输出 Schema](autopilot_master_v1.schema.json)及[调度流程图](diagrams/autopilot_scheduler_flow.drawio)。

阶段 A 已校正准备图的顺序并实现 `prepare()`；阶段 B 已加入训练检查点循环、固定 fixture 和监控事件记录；阶段 C 已加入单策略效果评估与 Memory；阶段 D 已加入 Reporter 和完整入口。既有 `Scheduler.run()` 仍是一次性 mock 演示，完整流程入口为 `run_full()`。

## 2. 本次开发边界

### 包含

1. **完整图的激活与校验**：先根据固定图声明全部节点，再按 Master 的 `on / off / conditional` 标记启用、跳过或等待事件。`needs_rephrase`、`needs_more_info` 不进入执行。
2. **准备阶段**：按 `Benchmark → Train Builder → 可选 Transfer Learning → 训练会话创建` 的顺序执行，并将共享原文、模块摘要与依据、上游结构化结果传给对应模块。
3. **训练循环控制**：模拟训练至下一个检查点；每到指定间隔 `K` 轮，才检查监控/资源调度条件。训练结束或失败后进入 Reporter。
4. **单策略优化与评估**：监控事件满足条件时，从当前启用的 Operator Optimization、PS Training 中按程序规则选**一个**；观察一个完整评估窗口后计算效果，再决定采纳或回退。前一策略未完成评估时不应用下一策略。
5. **Memory**：保存已评估策略的上下文、改动、前后指标、效果和采纳状态；后续选择能够读取同类工作负载的历史。初版使用本地 JSONL 存储和内存测试替身。
6. **Reporter mock**：汇总实际执行的模块、Benchmark 结果、训练配置和指标、优化 trace、Memory 记录及失败信息，输出结构化 JSON。
7. **确定性 mock 与测试**：用事先给定的训练指标、资源事件和策略效果验证所有分支；不需要真实 API Key、GPU 或 Hytorch 训练。

### 不包含

- 实际数据下载、Benchmark profile 匹配、评价指标计算或可视化绘制。
- 实际 Hytorch 训练代码生成与运行、模型迁移、GPU 采样、算子优化或 PS Training 调参。
- 子模块自己的 LLM 解析与配置知识库；本次只固定其接口，真实实现可由各组并行接入。
- 多任务并行、分布式调度、训练中断后的跨进程恢复、自动超参数搜索，以及用模拟指标声称真实优化收益。
- 产品级默认训练轮数或检查间隔。测试 fixture 显式给出 `total_epochs` 和 `checkpoint_interval=K`；运行时参数缺失或非法时返回配置错误。

## 3. 工作流分层

**固定图负责声明能力和依赖；状态机负责训练循环。**不要把带回边的训练循环当作一次性拓扑遍历。

### 3.1 准备阶段

1. 校验 Master 输出和节点激活状态，生成 `run_id` 与任务图快照。
2. 调用 Benchmark，得到模拟的 `dataset_spec`、`metrics`、`visualizations` 和 `selection_reason`。
3. 将 Benchmark 结果与用户上下文传给 Train Builder，得到模拟的 `train_plan`。Train Builder 不重选 Benchmark 已确定的内容。
4. 仅当 `transfer_learning` 已启用时，调用 Transfer Learning，并把迁移结果加入训练会话输入。
5. 创建训练会话。若 Benchmark 或 Train Builder 失败，不启动训练；仍交给 Reporter 生成失败摘要。

### 3.2 训练循环

```text
while training not finished:
    snapshot = runner.advance_to_next_checkpoint(K)
    if training failed:
        mark pending strategy as unevaluated; break
    if an applied strategy has completed its evaluation window:
        effect = compare(before_snapshot, snapshot)
        memory.append(evaluated_strategy_record)
        accept_or_rollback(effect)
    if training finished:
        break
    if monitoring is enabled at this checkpoint:
        event = gpu_monitor(snapshot)
        if event requires optimization and no strategy is pending:
            candidates = enabled strategies compatible with event
            choice = deterministic_select(candidates, memory_history)
            apply exactly one choice if enough epochs remain to evaluate it
reporter(all results, trace, memory records)
```

检查点间隔 `K` 从经校验的运行策略传入，必须为正整数；`evaluation_window` 必须是 `K` 的正整数倍。若 `total_epochs < K`，训练仍正常结束，只是不发生中途检查。`conditional` 节点只在其注册事件出现时运行；未触发应记录 `skipped` 原因。训练最后一个检查点若已没有完整评估窗口，不再发起新优化，避免留下只有策略、没有效果的 Memory 记录。

### 3.3 策略选择规则（本阶段）

- 先按 Master 的启用状态和监控事件过滤候选。
- 只比较相同 `workload_key`、相同 `objective_metric` 的历史记录；优先选择平均模拟收益较高的候选。无可比历史或评分相同时采用固定顺序（Operator Optimization 在 PS Training 之前）。排序、评分和并列处理都由程序实现。
- 任一时刻最多有一个待评估改动。效果窗口完成前不得应用另一策略；采纳后以新状态为下一次比较基线，未采纳则回退。
- 本阶段的收益来自 fixture 中的模拟吞吐、耗时或资源指标，只用于验证规则和记录结构，不代表真实优化结论。

## 4. 最小接口契约

| 契约 | 必需信息 | 用途 |
| --- | --- | --- |
| `RunPolicy` | `total_epochs`、`checkpoint_interval`、`evaluation_window`、`workload_key`、`objective_metric` 及其增减方向 | 控制训练循环及可比的效果计算；数值均由 fixture 或后续真实模块明确提供并校验 |
| `TaskContext` | `run_id`、`shared_context`、`module_context`、`module_evidence`、当前 epoch、上游结果、相关 Memory 摘要 | 调度器传给子模块 |
| `AgentResult` | `status`、结构化 `payload`、`events`、错误信息、trace 元数据 | 子模块或 mock 的统一返回形状 |
| `TrainingSnapshot` | `epoch`、训练指标、吞吐/耗时、资源快照、完成/失败状态 | 训练模拟器在检查点返回 |
| `StrategyRecord` | `run_id`、`workload_key`、`objective_metric`、Agent/策略 ID、应用 epoch、唯一改动、评估前后指标、计算效果、采纳/回退状态 | Memory 持久化与后续检索 |

各模块 mock 不需要伪造完整算法。Benchmark、Builder、Transfer、Monitor、Optimizer、Reporter 可用按角色配置的 `ScriptedAgent` 返回 fixture；训练会话单独实现 `TrainingRunner`，按调用推进 epoch 并提供预设指标序列。调度器只依赖上述接口，不依赖 mock 类的内部实现。mock 结果必须标记 `mock: true`。

Memory 初版采用可替换的存储接口：测试用内存实现，演示用工作区内的 JSONL 文件。只记录策略与指标等必要内容，不写 API Key 或完整模型请求。写入失败时保留错误 trace，训练可继续，Reporter 标记“历史记录不完整”。

## 5. 状态、错误与 trace

- 节点状态：`pending / running / succeeded / skipped / failed`。每次调用记录节点、epoch、输入摘要、输出摘要、开始/结束顺序及跳过或失败原因。
- Benchmark、Train Builder、训练会话创建失败：停止后续训练节点，调用 Reporter 汇总已完成步骤和错误。
- GPU Monitor 或优化 Agent 失败：记录失败；训练按未修改的策略继续，不能生成虚假的效果记录。
- Memory 写入失败：训练继续，Reporter 明确指出该次策略历史未可靠保存。
- Reporter 失败：保留完整原始 trace，并将运行结果标记为报告失败；不能把整次运行伪装成成功。

## 6. 实施顺序与交付文件

| 阶段 | 主要交付 | 可独立验证的结果 |
| --- | --- | --- |
| A. 契约与图 | `autopilot/contracts.py`；重构 `workflow.py` 的固定图和激活校验 | Master `ready` 可生成节点激活快照；阻塞状态不能执行；准备阶段顺序正确 |
| B. 训练模拟与事件 | `autopilot/mocks.py` 中的 `ScriptedAgent`、`TrainingRunner`；调度器检查点状态机 | 给定 epoch/事件 fixture，调用顺序与次数确定 |
| C. 策略与 Memory | `autopilot/memory.py`；单策略选择、效果评估和 JSONL/内存存储 | 只改一个策略；评估后写入；下一次运行可读取历史 |
| D. 报告与验收 | Reporter mock、`tests/test_autopilot_scheduler.py`、运行示例与文档 | 成功和失败路径都有 trace 与结构化报告 |

阶段 A 已按[单独的实施说明](autopilot_scheduler_phase_a.md)实现；阶段 B 已按[训练模拟与事件说明](autopilot_scheduler_phase_b.md)实现；阶段 C 已按[单策略与 Memory 说明](autopilot_scheduler_phase_c.md)实现；阶段 D 已按[Reporter 与完整验收说明](autopilot_scheduler_phase_d.md)实现。

上述文件名是本次实现的预期划分，可在保持接口契约不变的前提下调整。各组真实 Agent 以后通过 executor registry 替换对应 mock，不修改调度器的业务顺序。

## 7. 验收场景

使用不联网、固定输入的 fixture 验证以下结果；每个场景检查节点顺序、调用次数、状态、上下文/上游结果传递和 Reporter 内容。

| 场景 | 关键验收断言 |
| --- | --- |
| Master 尚需重述或补充 | 不调用任何 Agent、不创建训练会话 |
| 普通训练 | Benchmark → Builder → 分段训练 → Reporter；关闭的模块标为 `skipped` |
| 启用迁移学习 | Transfer 在 Builder 后、训练开始前调用；训练收到迁移结果 |
| 未启用监控 | 训练完成；Monitor/优化/Memory 均不调用 |
| 启用监控但无异常 | 仅在 `K` 的整数倍检查；没有优化记录 |
| 资源压力且只启用一种优化 | 只调用对应 Agent；下一评估窗口结束后计算效果并写入一条 Memory 记录 |
| 两种优化均启用 | 单窗口只执行一种；有同类历史时按评分选，没有时按固定顺序选；无重叠待评估策略 |
| 最后检查点无评估窗口 | 不启动新策略，并在 trace 中记录 `no_evaluation_window` |
| 第二次运行读取历史 | 相同 `workload_key` 可检索上次已评估结果，并影响确定性候选排序 |
| Benchmark/Builder/Monitor/Memory 分别失败 | 按第 5 节的规则停止或继续；Reporter 和 trace 如实呈现失败，不出现伪造效果 |
| Reporter 失败或输出与事实不符 | 保留原始执行状态和 trace；标记 `report_failed`，不提供伪造报告 |

**完成标准：**上述场景全部自动通过；现有 `tests.test_autopilot` 不回退；固定 fixture 重复运行得到相同节点顺序、Memory 内容和 Reporter JSON；所有输出能区分 mock 数据与真实结果。本次不以真实模型调用、GPU 训练指标或图形界面观感作为验收条件。
