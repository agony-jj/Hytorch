# Autopilot Agent 分阶段实现说明

> 2026-11-18：默认 CLI 及 --simulate-full 已使用 Runner 管理训练过程的新版 mock 调度。下文的 A–D 检查点实现供历史阶段验收使用。当前入口及验收指令见 [模块 mock 说明](autopilot_module_mocks.md)。

本实现沿用 [首次开发指导文档](autopilot_master_first_development_guide.md)及其 [Master 输出 Schema](autopilot_master_v1.schema.json)。代码位于仓库根目录的 `autopilot/`，不修改 Hytorch 训练核心。

调度器阶段 [A](autopilot_scheduler_phase_a.md)、[B](autopilot_scheduler_phase_b.md)、[C](autopilot_scheduler_phase_c.md)、[D](autopilot_scheduler_phase_d.md) 和[开发计划](autopilot_scheduler_development_plan.md)是历史记录；涉及旧 PS 训练中选择逻辑的内容以本文为准。

## 阶段一：Master 意图识别

- `autopilot/master.py` 定义模型的内部语义提取协议、Master 输出生成规则和无额外依赖的输出校验。
- `autopilot/profiles/agents.v1.json` 是版本化子 Agent 能力库；`autopilot/profiles.py` 在模型调用前校验并加载它。Master 把能力、要提取的上下文和职责边界提供给 LLM，基础启用规则从 profile 的 `base_intents` 读取。
- `autopilot/deepseek.py` 调用 DeepSeek Chat Completions，模型固定为 `deepseek-flash`，启用 JSON 模式；如响应因长度截断，会报告明确错误。
- 模型只提取总体意图、用户明确提及或否定的模块、条件词、上下文摘要、原文依据及信息不足之处。程序按固定规则生成最终的七模块输出。
- 模型若给普通启用模块附带 `trigger`，程序会清除该无关字段；只有 `conditional` 模块需要合法事件。格式错误重试时会向模型说明具体校验失败原因。
- 对训练意图，基础路由包含 Benchmark、训练构建和 Reporter；用户明确否定的可选模块关闭。算子优化需要 GPU Monitor；PS 作为训练前的可选准备模块，不依赖训练中监控事件。训练中条件调整 PS 当前需要用户重新明确。
- 数据集、评价指标和可视化的用户要求归入 Benchmark 的模块摘要；调度器同时传递完整共享原文与该摘要的原文依据。训练构建通过上游 Benchmark 输出获取其最终选择。
- 意图不明返回 `needs_rephrase`；任务明确但信息少且尚未允许默认设置时返回 `needs_more_info`。用户补充内容会与原文合并后重新解析。
- 默认设置许可由界面维护，模型不能自行授予。允许默认设置不等于选定具体配置。具体 profile、训练参数和默认值均留给真实子模块。

外部输出遵循文档中的 `autopilot_master_v1.schema.json`。当前运行环境未安装 JSON Schema 库，因此执行时使用 `validate_master_output()` 对相同字段及关键跨字段约束做程序校验；该 JSON Schema 仍作为独立的机器可读接口文件提供。

## 阶段二：完整任务图与 mock 子模块

- `autopilot/workflow.py` 的 `FULL_GRAPH` 是固定完整图。每次先构建包含全部节点的图，再根据 Master 的 `on / off / conditional` 标记启用、跳过或等待事件。
- `training_builder` 先生成配置；启用时 `ps_training` 接收配置并补充分布式设置；`training_build` 再构建训练计划。未启用 PS 时构建单进程 mock 配置。`training_start` 和 `training_finish` 表达训练起止，目前均为 mock。
- `Scheduler.run()` 把共享上下文、模块摘要及上游结果传给节点，记录 `succeeded / skipped / failed` 和原因。未满足条件的节点跳过。
- PS 不参与训练中策略选择。训练中仅处理算子策略；完整入口 `run_full()` 通过评估窗口和 Memory 记录策略效果。旧的 `run()` 仅为一次性调用原型，不模拟完整评估窗口。
- `make_default_mocks()` 提供 Benchmark、训练构建、迁移学习、GPU Monitor、算子优化、PS Training 和 Reporter 等模拟执行器。Reporter 汇总模拟的模块调用、benchmark 选择原因、训练配置、训练指标和优化 trace。所有模拟值均标记为 `mock`，不能作为真实训练结果。

## 调度器阶段 A–D

`Scheduler.run_full()` 是完整 mock 工作流入口：按 Benchmark、Builder 配置生成、可选 PS、Builder 构建、可选 Transfer、训练会话、检查点监控、算子策略评估与 Memory、Reporter 的顺序执行。PS 失败会阻断后续准备。Reporter 的 `training.distributed_config` 反映构建结果中的 mock 配置；PS 配置记录不作为训练中优化效果。准备或训练失败仍可生成失败报告；Reporter 自身失败则保留原始 trace 并标记 `report_failed`。真实配置 schema、多卡设备和策略切换尚未实现。

## 运行方式

在 `hytorch_gpu_transformer/` 目录下运行：

```powershell
python -m unittest tests.test_autopilot -v
python -m autopilot --demo --mock-resource-pressure
python -m unittest discover -s tests -p test_autopilot*.py
python -m autopilot --demo --simulate-full --mock-resource-pressure --memory-file .\autopilot_runs\strategy_history.jsonl
python -m autopilot --master-only
```

`--demo` 使用固定离线语义样例，无需网络或 API Key。在线模式仅从当前进程的 `DEEPSEEK_API_KEY` 环境变量读取密钥；请在启动程序前于**同一个 PowerShell 会话**设置该变量。程序不询问密钥，也不打印其值。旧的 `SILICONFLOW_API_KEY` 和通用 `API_KEY` 不再读取，避免误用其他平台的密钥。`--master-only` 只显示 Master 结果；不加阶段选项时运行保留的一次性原型，`--simulate-full` 执行新的完整 mock 工作流。不加 `--demo` 的 `--simulate-full` 仅让 Master 在线，后续仍使用固定 mock；具体步骤见[在线联测说明](autopilot_scheduler_phase_d.md#在线-master-与完整-mock-调度联测)。

## 后续替换点

1. 保持 Master v1 输出协议稳定，将 `make_default_mocks()` 中的执行器逐个替换为真实子模块。
2. 子模块读取共享上下文、本模块摘要及上游输出，再查询自身 profile。计划允许 PS 的 LLM 提出配置建议，最终有效性由程序校验；当前 PS 仍为固定 mock。
3. 将真实策略效果写入现有 Memory 接口，并校验可比指标；保留一次只改动一个策略的程序规则。
4. 将训练运行时事件接入 GPU Monitor。当前事件由 mock 参数提供，不能反映真实显存或训练状态。
5. 分别建设各子模块的**配置 profile**（例如数据集、指标、训练参数的合规选项）。它们与当前的 Agent 能力 profile 分层存放；Master 只使用能力 profile 做意图匹配。
