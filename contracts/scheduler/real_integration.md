# 阶段二：真实模块统一接入

## 实现流程与边界

保留现有 module_scheduler.execute 的固定任务图及上下文分派，用 RealModules 替换执行对象，通过 execute_real 提供统一入口。旧 Mock 入口继续用于回归，不自动切换为耗费 GPU 或调用在线模型的真实任务。

主入口：`python -m autopilot --real --run-dir 新目录`。沿用原 Master 自然语言输入、重新描述、补充及默认许可交互；随后交给同一 Scheduler 执行真实 Benchmark、Builder 配置生成、可选单进程 PS 节点、训练构建、Runner 和 Reporter。

Benchmark 采用 Master 明确提取的 requirements 时由程序校验选择；没有结构化要求时调用真实 Benchmark 的语义解析器。Builder 使用同一个 DeepSeek 客户端形成完整配置，程序校验并加载。运行对象只在同进程传递，不写入 JSON。

初版仅单进程执行。PS 节点启用时仅接受明确单卡/单进程要求，输出 mode=single，不启动参数服务器，不声称执行了分布式。明确多卡或分布式要求返回失败原因，进入报告收尾，要求用户确认修改后重新运行，不静默转换。未启用 PS 时 Builder 默认保持 single。

迁移学习以及条件事件动态启用监控/优化暂不支持；真实适配器明确拒绝，避免把跳过或无条件执行伪装为已满足请求。用户应在初始输入明确是否启用监控与算子优化，启用后由 Runner 内部管理。GPU 监控和优化仍采用前几阶段的真实实现。

## 信息归集与收尾

同一 run_id 贯穿子模块和报告。共享/模块上下文与上游输出由 Scheduler 分派。Builder 内部保存完整配置，只向 PS 暴露任务、模型、数据规格和训练负载子集。

Reporter 的 configuration.training 使用真正用于构建的完整配置，selection_reason 保存 Benchmark 依据和 Builder 字段来源；task.mock=false。训练错误写入 execution.reason 和 training.reason，训练前失败保留 not_started。Reporter 生成是否成功与 training.status 分别记录。

运行目录包括 master.json、workflow.json、configuration_sources.json、training/ 下的配置/指标/权重/监控优化记录，以及 report/ 下的报告材料、事实与正文。前序模块失败仍调用 Reporter；报告保存失败记录为 Reporter 失败，已有训练文件不删除。

Reporter 默认采用基础报告。真实 LLM 总结仍受上一轮在线审批限制，execute_real 保留显式 report_model 参数，但当前 CLI 不主动向其发送实验事实。本阶段未绕过该限制。

## 协议调整

- Builder 对外任务类型增加 steering_regression，与真实 Benchmark 和小车训练一致。
- PS 输出支持单进程 mode=single，同时保留原 PS 格式。
- Builder 内部 distributed_config 改为 anyOf，避免 single 同时符合本地分支及 PS 协议引用时造成 oneOf 重叠失败。

## 测试与启动

```powershell
python -m pytest -q tests/test_real_workflow.py tests/test_reporter.py
```

新集成测试 5 项通过：真实 CPU 小车训练、构建失败报告、Runner 失败报告、单进程 PS 节点、多卡拒绝。模型语义输出使用可控客户端，训练组件和 Reporter 均为真实实现。已有相关回归 189 项通过（在补充最后两项集成测试前执行）。

在项目目录、Tpytorch 环境，预先通过环境变量提供 DeepSeek Key：

```powershell
python -m autopilot --real --run-dir runs/autopilot-real-new
```

输入须包含系统支持的数据来源和所需路径。普通 `python -m autopilot` 继续使用原 Mock 工作流；终端会明确提示该执行方式。

本阶段确认模块装配与调度可用；在线自然语言开始的完整 GPU 链路实验属于下一阶段。尚未把脚本化模型测试表述为真实在线验收。
