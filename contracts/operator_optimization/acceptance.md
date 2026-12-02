# 阶段四、五：真实训练闭环与验收

## 交付范围

OperatorLoop 已接入 TrainingRunner、独立 train CLI 和真实 Benchmark→Builder→Runner CLI。单进程、单卡，每次一项改动，以一轮基准和一轮试验组成周期。训练阶段全部通过完整 backend 配置上下文运行；验证、测试使用已接受配置。实际执行阶段覆盖前向、反向、优化器更新，正常退出和失败均恢复外层配置。

候选资格由隔离模型副本上的前向结果、loss、梯度比较和真实调度计数生成，覆盖当前数据的完整批次及尾批尺寸。误差阈值 rtol=2e-3、atol=2e-5；不合格目标排除并记录原因。数据增强产生动态形状、复杂自定义模型和其他 dtype 仍需对应资格验证，不保证任意模型都适用。

探测保存并恢复 NumPy、Python、CuPy RNG；不推进正式 DataLoader，不更新正式模型或优化器。延迟初始化在计时前完成；优化器预热在模型/优化器副本执行，首次编译、探测与预热不进入奖励计时。数值检查覆盖训练 loss、参数和梯度；数值故障终止训练并记录失败，初版不自动恢复检查点。

单项评价后，收益超过 delta 才保存新 accepted_config；否则仅撤销当前变更，其他已接受项保留。返回默认实现也核对实际路径计数。失败和不可比记录不生成正常奖励。Memory 结算失败标记 memory_incomplete 并停止后续探索。

GPU 异常检查默认启用，基准利用率至少 20% 时检查试验期连续 3 个短窗口（每个 2 次有效采样），相对降幅超过 50% 且绝对超过 20 个百分点时触发；低基准不具备检测条件，不因此制造异常，数据缺失则不产生可比奖励。触发后回退并暂停该运行后续探索。严重数值/CUDA 故障终止，不尝试在损坏上下文中继续。

## 输出和复用

- 每个运行的 artifacts/optimization/qualification.json：资格证据和不通过原因。
- experiments.json：实际窗口、评价、处置、已接受配置、未评估项及错误状态。
- 默认共享 Memory 位于运行目录父目录下 operator-memory.sqlite，可跨运行复用严格匹配的上下文。通过 controls.optimization_options.memory_path 可指定其他文件。框架源文件指纹和算子库指纹参与上下文，避免实现变化后沿用旧 Q。
- Runner 将正常处置记录放入 resource_optimization.strategy_records；监控和优化记录文件路径汇入 artifacts。数值故障等完整诊断保存在 experiments.json，不伪装为正常 kept/rolled_back 记录。

算法初值：W=1、delta=.02、alpha=.2、tau=.1、epsilon=.1。当前 Runner 周期固定 W=1，Evaluator 支持更大 W，后续 Runner 多轮窗口聚合再扩展。本轮没有多卡联合策略、底层参数搜索、自动超参数校准。

## 验收记录（2026-12-01）

相关回归 291 项通过；补充默认路径计数后，与算子选择、评价、闭环及 CUDA 相关的 114 项测试再次通过。真实 GPU 受控计时测试确保先保留一项再撤销下一项时，保留配置持续存在；注入第二轮数值故障验证终止和上下文恢复。受控计时只用于判断分支测试，不作为速度证据。

真实小车数据验收：runs/operator-real-final/result.json。Udacity 96 帧，64/16/16 划分，DonkeyNet + Adam，batch_size=1，训练 6 轮，启用监控与算子优化。

| 试验 | 局部耗时改善 | 处置 |
| --- | --- | --- |
| 1 | 1.53% | rolled_back |
| 2 | 2.70% | kept |
| 3 | 6.89% | kept |

三个试验均通过可比性检查，输出通过 Reporter 对应协议，训练成功、backend 上下文恢复、无残留监控线程。这是短窗口功能验收，尚未通过多次独立重复实验确认稳定加速。

排错期间 runs/operator-real-01 含首次编译导致的高估收益，属于作废诊断结果，不作为验收或后续 Q 复用来源。预热修复后已重新验收；当前实现版本的上下文指纹与旧诊断不同。

## 复现指令

项目目录、Tpytorch 环境，使用现有本地数据和完整配置，运行目录需为新目录：

```powershell
python -m autopilot.training_builder.train --config runs/operator-acceptance-config.json --run-dir runs/operator-new --operator-optimization
```

从真实上游配置生成开始，预先通过环境变量提供 DeepSeek Key：

```powershell
python -m autopilot.training_pipeline --context contracts/training_builder/examples/steering_context.json --run-dir runs/operator-pipeline-new --operator-optimization
```

该示例上下文只要求两轮，最多完成一项试验；六轮配置可完成三个周期。CLI 开关同时启用监控；Scheduler 调用真实 Runner 时应显式提供两个模块启用状态。

```powershell
python -m pytest -q tests/test_operator_loop.py tests/test_operator_selection.py tests/test_strategy_evaluator.py
```

GPU 集成测试需要本地小车验收数据、runs/steering-final-check/config.json 及 CUDA 环境，缺少时跳过。CPU 测试验证算法，不能代替真实 GPU 集成验收。
