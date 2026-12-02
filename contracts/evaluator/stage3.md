# 阶段三：效果评估与反馈结算

后续进展：已在 Runner 中使用，见 [闭环验收](../operator_optimization/acceptance.md)。下文描述阶段三独立评估组件的交付边界。

实现：autopilot/strategy_evaluator.py。本阶段完成独立评估组件、计时工具和 Memory 结算，尚未在 Runner 内自动组织基准/试验窗口、切换算子或恢复检查点。这些属于阶段四。

## 协议

窗口见 window.schema.json；输出继续使用 AgentResult，payload 的 schema_version=2.0。output.schema.json 通过 oneOf 保留旧 Mock 格式，真实组件只输出 v2。

完整输入输出示例位于 examples/comparable.json、examples/incomparable.json、examples/failed.json。示例中的测量是说明数据，selection_id 来自本地示例 Memory；独立运行时需先由选择器产生自己的选择记录。

每个窗口包含：运行与上下文标识、窗口编号、起止轮次、完整性、训练完成耗时、计时范围、预热排除标记、同步标记、完整算子配置、配置稳定性、数值/正确性检查、目标生效情况、GPU 异常检查结果和工作量描述。

workload 的 samples/batches 为整个窗口的实际样本数和批次数；batch_size/worker_count 是配置值。data_signature 标识数据及划分，input_signature 标识输入形状分布和 dtype，training_config_signature 标识模型、优化器、学习率、增强等非算子配置，validation_every 标识验证频率。两侧完全一致才允许计算奖励。不能用每次变化的运行 ID 代替这些指纹，也不能省略配置变化。

context_key 始终使用本次选择时的基准上下文哈希；试验配置通过独立 config 字段记录。评估器核对基准配置与选择记录一致，试验配置恰好只发生所选改动。

## 计时与窗口规则

- W 默认 1 个完整轮次，两窗口顺序不重叠且各包含 W 轮；可配置更长窗口。
- CompletedTimer 在开始前和正常结束后调用 Runner 提供的同步函数，以同步后的时间差为 completed_train_time_s。同步函数必须覆盖参与该窗口计算的设备/流，不能传空函数冒充 GPU 同步。
- 每轮计时覆盖数据加载至 optimizer 完成，逐轮耗时相加；验证、测试、绘图、保存、编译和预热不计入。不能用含验证的整个 fit 墙钟时间替代。
- 初次编译及切换后的预热由 Runner 在测量前完成，预热耗时另外记录。计时工具本身不会自动识别预热，warmup_excluded 必须由执行端据实填写。
- 工作量变化、额外配置变化、目标未生效、窗口不完整、采样检查不可用等记录 incomparable，无正常奖励。

## 奖励和决策

r=(T_base-T_trial)/T_base，两个时间均必须是有限正数。

初值 delta=0.02、alpha=0.2、W=1，均可配置。delta 是初版工程阈值，尚未经当前机器重复基线实验校准；阶段四真实测量前应评估波动并记录实际阈值。

- comparable 且 r>delta：keep。
- comparable 且 r<=delta：rollback，仍按真实 r 更新 Q。
- incomparable：rollback，不更新 Q、不禁用动作。
- 执行异常或数值检查失败：failed/abort。恢复训练检查点或终止，不能仅回退算子配置继续。
- 试验 GPU guard=collapse：failed/rollback；只禁用当前运行及上下文中的该动作，不伪造奖励。

GPU 利用率检查采用 UtilizationGuard，初值 U_min=20%、rho=0.5、d=20 个百分点、K=3。相对与绝对降幅必须同时严格超过阈值；按设备独立计数，缺测/不可比较数据重置计数。短窗口长度由后续 Runner 配置，输入必须已经排除预热、验证和已知停顿。同一个窗口只能 observe 一次；新的试验使用新实例。默认没有请求此检查时窗口明确填写 disabled；请求检查却没有数据则填写 missing，不用零替代。

这些异常阈值属于可配置起点，不代表 GPU 负载骤降一定由算子导致。利用率不进入奖励或选择概率。

## 结算和存储

调用顺序：evaluate(selection_id, baseline, trial) → Runner 实际处置 → settle(evaluation, outcome)。

evaluate 不写 Q。settle 会重新计算并核对评价结果，防止调用方修改奖励；实际结果必须符合建议。允许结果包括 kept、rolled_back、rollback_failed、aborted、checkpoint_restored。回退失败或中止按失败反馈处理，不更新正常 Q。

Memory 事务保存评价、窗口、策略关联和实际处置，并执行 Q_new=Q_old+alpha*(r-Q_old)、N+=1。正常同 ID 重试幂等，冲突反馈拒绝。Memory 错误向调用方抛出，由 Runner 记录历史不完整，不能报告保存成功。

## 验证与复现

```powershell
python -m pytest -q tests/test_strategy_evaluator.py tests/test_operator_selection.py
```

覆盖正负奖励、阈值边界、窗口不完整、预热/同步缺失、工作量变化、多项配置变化、数值故障、GPU 连续骤降及缺测重置、结算幂等、实际处置矛盾、篡改拒绝、输出 Schema 兼容。

本轮验证：选择与评估专项共 31 项通过；包含 Master/Scheduler、Benchmark、Builder、Runner 的相关回归共 208 项通过。

此阶段使用可控测量数据验证公式和流程，不宣称已在真实训练中获得算子加速。下一阶段由 Runner 生成可信窗口和资格证据，执行应用与回退，并完成真实训练验证。
