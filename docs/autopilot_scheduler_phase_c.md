# 调度器阶段 C：单策略优化与 Memory

> 历史阶段记录：PS 已调整为训练前的可选配置步骤，不再参与训练中策略选择。现行 mock 流程见[实现说明](autopilot_implementation.md)。

## 目标和边界

阶段 C 在阶段 B 的每个中途检查点读取 GPU Monitor 输出的注册事件，由程序筛选并选择 Operator Optimization 或 PS Training。任一时刻最多有一个待评估策略；评估窗口完成后才计算效果、采纳或回退，并写入 Memory。它使用 `run_optimization_stage(master_output, policy, runner, memory)` 入口，复用阶段 A 的准备流程和阶段 B 的训练循环。

本阶段仍使用固定训练指标和 Agent fixture，不运行真实算子优化、并行训练调参或 Hytorch 训练。Reporter 的完整汇总属于阶段 D；本阶段返回结构化 trace、`strategy_records`、`unevaluated_strategies` 与 `memory_incomplete` 供 Reporter 使用。

## 契约与确定性规则

优化 Agent 返回标准 `AgentResult`，其 `payload` 必须且只能包含：

```json
{"strategy_id":"double_batch","change":{"parameter":"batch_size","before":32,"after":64}}
```

`change` 只能改变一个具名配置值。调度器检查字段与前后值，随后调用 Runner 的 `apply_strategy(change)`；效果为负或零时调用 `rollback_strategy(change)`。测试 Runner 只记录配置变动；预设训练指标不会因模拟改动自动改变，因此计算出的效果仅用于验证选择和记录流程。

只有 Monitor 输出了注册事件，才会考虑优化模块。`on` 模块可响应任一注册事件；`conditional` 模块仅响应其声明的事件。候选先按 Master 激活状态过滤，再按 Memory 中**相同 `workload_key`、`objective_metric`、`objective_direction`** 的历史平均 `effect` 排序。无历史的候选按 0 分处理；同分时固定选择 Operator Optimization，再选择 PS Training。LLM 不参与筛选、评分或采纳判断。

应用轮次为 `e` 时，必须有 `e + evaluation_window <= total_epochs`；否则记录 `no_evaluation_window` 且不调用优化 Agent。评估窗口内出现新事件时记录 `strategy_pending`，不应用第二个改动。目标值可取训练快照 `metrics` 中的指标、`throughput` 或 `resources` 中的指标；累计 `elapsed_seconds` 不作为直接比较目标。达到评估轮次时，`minimize` 的效果为应用前值减评估后值，`maximize` 的效果为评估后值减应用前值；`effect > 0` 才采纳。评估完成后可在同一检查点考虑下一策略，此时前一个改动已采纳或回退。

训练在窗口内失败时，待评估策略标记为 `unevaluated`，不生成效果记录，也不写入 Memory。优化 Agent 失败或改动格式不合法时不应用策略，训练继续。Memory 读取失败时按无历史的固定顺序选择；写入失败时训练继续，并设置 `memory_incomplete=true`、留下错误 trace。若回退失败，记录 `rollback_failed` 并停用后续策略选择，避免在配置状态不明时叠加改动。

## Memory

`autopilot/memory.py` 提供同一接口的 `InMemoryMemory` 与 `JsonlMemory`。每条 `StrategyRecord` 包含运行 ID、可比工作负载和指标、Agent/策略 ID、唯一改动、应用及评估轮次、前后指标、效果、采纳与回退结果、mock 标记。JSONL 不保存完整用户原文、模型请求或 API Key。演示文件路径由使用者显式指定；调度器没有隐式持久化位置。

## 验收与运行

自动测试覆盖：单策略应用和评估、窗口内阻止叠加、负效果回退、两个 Agent 串行选择、历史影响第二次运行、固定并列顺序、训练失败留下未评估策略、非法多参数改动、Memory 写入失败、JSONL 持久化及离线命令行演示。阶段 A、B 的测试必须继续通过。

在项目目录执行：

```powershell
python -m unittest discover -s tests -p test_autopilot*.py
python -m autopilot --demo --simulate-optimization --mock-resource-pressure --memory-file .\autopilot_runs\strategy_history.jsonl
```

第二条命令会在指定路径写入模拟策略历史；重复运行会读取此前可比记录。演示固定为 5 轮、检查间隔和评估窗口均为 2 轮。这些值属于测试 fixture，不是产品默认配置。
