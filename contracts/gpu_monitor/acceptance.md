# GPU Monitor 阶段二至四完成记录

## 实现

- `autopilot/gpu_monitor.py`：封装现有 TrainingMonitor，提供 start、read_window、phase、stop 与 artifacts；分卡采集、窗口快照、缺测质量、幂等停止和原始文件导出。
- `ConfiguredTrainer`：训练、验证、测试各自建立窗口，在边界等待当前 CUDA 流完成。采样保持后台运行，不逐采样同步。
- `TrainingRunner`：消费初始启用状态，训练结束或异常时统一清理；将窗口、会话错误和监控文件索引返回 Scheduler。监控启动失败时记录原因并继续训练。
- 训练入口及真实 Benchmark→Builder→Runner 入口均支持 `--gpu-monitor`。关闭时不创建监控目录。算子优化尚未接入。
- Reporter 输入协议增加 monitor_errors，避免真实监控结果在下游结构校验时被拒绝。

## 验收证据

2026-12-01，在 Tpytorch 环境执行普通回归测试及底层 CUDA Monitor 测试：207 passed。覆盖窗口边界、模拟多卡、缺测、快照防修改、重复读取、异常窗口、清理和原始异常保留。另以真实 GPU 运行 Udacity 96 帧小车回归训练两轮。

真实结果位于 `runs/steering-monitor-02/result.json`。产生 2 个训练、2 个验证、1 个测试窗口，窗口逐一通过 GPU Monitor Schema，资源汇总通过 Reporter 对应 Schema。显存采样为非零，结束后没有残留 HyTorchTrainingMonitor 线程。

监控文件位于该运行的 `artifacts/monitor/`：windows.json、session.json，以及每张卡的底层 GPU/CPU 采样与 SUMMARY.json。

小数据集窗口很短，部分窗口为 insufficient 或 unavailable，这是缺测处理的预期结果。当前设备实测部分利用率为 0，不据此声称性能提升或触发优化。训练/验证/测试分窗排除了相互混用，但 NVML 自身采样周期限制仍存在。真实多卡、PS Worker 关联及算子骤降规则不属于本轮已验证能力。

## 复现

在项目目录、Tpytorch 环境中，使用已有完整训练配置执行：

```powershell
python -m autopilot.training_builder.train --config runs/steering-final-check/config.json --run-dir runs/steering-monitor-new --gpu-monitor
```

若要从真实 Benchmark 开始（需要预先通过环境变量设置 DeepSeek Key）：

```powershell
python -m autopilot.training_pipeline --context contracts/training_builder/examples/steering_context.json --run-dir runs/pipeline-monitor-new --gpu-monitor
```

运行目录使用新目录。验收预期：训练 succeeded、完成两轮；监控文件存在，窗口遵循 Schema。监控状态 completed 表示所有窗口核心数据充分，partial 表示存在缺测或诊断错误，不等同于训练失败。

```powershell
python -m pytest -q tests/test_autopilot_gpu_monitor.py tests/test_training_monitor.py tests/test_training_monitor_cuda.py tests/test_steering_pipeline.py
```
