# 子模块 mock 设计

实现位于 `autopilot/module_mocks.py`。构造一个 `ModuleMocks(gpu_ids=(0, 1))` 实例即可调用各模块，实例内共享模拟设备清单和历史记录。新接口使用本地 JSON Schema 校验，依赖 jsonschema 4.18 以上和 referencing。所有结果标记 `mock=true`。以下耗时、吞吐量、设备信息和策略名仅用于验证交互。

| 模块 / 调用入口 | 输入、输出与模拟规则 |
|---|---|
| Benchmark · `benchmark(ctx)` | 读取模块摘要，返回固定手写数字分类场景的 MNIST、accuracy、loss 曲线及选择依据。|
| Builder · `training_builder(ctx)` | 从 upstream.benchmark 取得并校验基准，返回任务、CNN、样本规格和全局 batch 32。|
| PS · `ps_training(ctx)` | 用实例的设备清单模拟资源查询。支持示例中明确的 GPU 数量要求，按全局 batch 均分条件校验，生成 Worker 映射与模拟通信地址。|
| Builder · `training_build(ctx)` | 根据已确认的 Builder 输出和可选 PS 配置，交付同进程 MockProgram。|
| Runner · `run(program, controls)` | 逐轮调用模拟程序。监控启用后每轮取一份窗口，优化在偶数轮检查条件，第 2 轮模拟资源压力。变更在下一轮评估；失败或结束时一次返回已有结果。|
| GPU Monitor · `gpu_monitor(request)` | 为本轮分配的每个设备生成固定利用率与显存数据；采样窗口和事件交给 Runner。|
| Operator · `operator_optimization(request)` | 在候选中选一个不同于当前实现、且在相同负载下未被回退的策略，否则返回 skip。|
| Evaluator · `evaluator(request)` | 用优化方向修正相对变化量，正奖励建议保留，其余建议回退；零基线返回失败。|
| Memory · `memory(request)` | 按 workload_key 查询，按运行、轮次和策略保存实际处置记录。模拟写入的生命周期为当前实例。|
| Reporter · `reporter(request)` | 校验六类输入，用固定 Markdown 模板呈现传入的实验事实和错误。|

可复用的调用顺序和参数见 `tests/test_autopilot_module_mocks.py`。在仓库根目录的 Tpytorch 环境运行：

```powershell
python -m unittest tests.test_autopilot_module_mocks -v
```

默认 CLI 通过 module_scheduler 执行完整流程。`python -m autopilot --demo --mock-resource-pressure` 完成 4 轮模拟训练；追加 `--mock-fail-epoch 3` 可验证异常退出码 1、已完成的 2 轮和失败报告。Transfer Learning 在此版标记为跳过。旧阶段 D 可用 `--legacy-full --memory-file 路径` 复现。新版可选 `--memory-file` 写入新版记录，请为两种协议分别指定文件。
