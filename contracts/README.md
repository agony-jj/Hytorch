# 模块交互接口

训练执行阶段由 [Runner](training_runner/README.md) 组织。内部接口见 [GPU Monitor](gpu_monitor/README.md)、[Operator Optimization](operator_optimization/README.md)、[Strategy Evaluator](evaluator/README.md) 和 [Memory](memory/README.md)。报告交接见 [Reporter](reporter/README.md)。当前检查点 mock 仍使用旧调用方式。

讨论 Schema 时产生的程序处理建议，统一记录在 [程序设计建议](program_design_notes.md) 中。

新增 [Benchmark 输出与接口示例](benchmark/README.md)：定义五类宏观业务信息，输入复用公共 TaskContext。具体业务参数和运行代码接入待后续完成。

[Training Builder 接口说明](training_builder/README.md)定义配置生成阶段传给 PS Training 的信息。构建阶段产出的训练程序按 Runner 的同进程调用约定交接。

[PS Training 接口说明](ps_training/README.md)定义训练前的 Worker、GPU 分配、通信信息和选择依据；真实多卡适配及通信细节待后续设计。

- `common/`：共享上下文、执行结果等公共结构。
- `master/`、`scheduler/`：意图理解与调度接口。
- `benchmark/`、`training_builder/`、`ps_training/`、`training_runner/`：训练准备与执行接口。
- `gpu_monitor/`、`operator_optimization/`、`evaluator/`、`memory/`：监控、优化、评估和历史记录接口。
- `reporter/`：报告生成接口。

已有 Master 输出 Schema 暂保留在 `docs/autopilot_master_v1.schema.json`，后续确定迁移和引用方式后再统一整理。运行对象等无法完整表示为 JSON 的接口，需另行说明调用约定。
