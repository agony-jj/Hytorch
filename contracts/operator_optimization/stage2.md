# 阶段二：候选过滤、选择与 Memory

后续进展：Runner 闭环已完成，见 [阶段四、五验收](acceptance.md)。下文保留阶段二交付时的接口边界说明。

## 本阶段交付

实现位于 autopilot/operator_optimization.py，机器候选库位于 autopilot/profiles/operator_candidates.v1.json。真实选择器与旧 Mock 独立，尚未接入 Runner 的训练优化循环。

OperatorMemory 使用独立 SQLite 文件，与 autopilot/memory.py 的旧接口分开。事务同时写入反馈与 Q 更新，防止重复结算；多个连接串行写入。文件损坏、读写失败会抛出异常，不静默改用空历史。

默认 tau=0.1、epsilon=0.1、反馈更新 alpha=0.2，均为可配置初值，未声称是实验最优值。相同上下文冷启动 Q=0、N=0，概率均匀。选中动作后不在本阶段直接应用配置。

## 输入与返回

`OperatorSelector(memory, tau=.1, epsilon=.1, seed=None).select(run_id, context, evidence)` 返回现有公共 AgentResult，payload 继续使用 apply/skip、strategy_id、change 或 reason。events 中 selection_record:ID 对应持久化审计记录，skip 也保存审计。

context 必须提供 hardware、framework_version、operator_version、model_structure、input_spec、batch_size、precision、optimizer、worker_count、current_config。使用排序后的 JSON 内容计算 SHA256；当前完整算子配置也参与匹配。配置变化后会使用新上下文，不把不同配置下的 Q 混用。调用方提供稳定版本/结构标识，不应把运行目录或随机任务 ID 当作模型结构。

evidence 是程序生成的资格证明，不交 LLM 填写。顶层包括 gpu_fp32、library_ready、symbols、first_order；每个配置键（如 matmul）包含 observed_calls、geometry_valid、verified_targets。verified_targets 只能包含已经完成对应目标实现正确性和实际生效检查的名称。缺少证明时保守排除，返回过滤原因；不会仅看 DonkeyNet/CNN 名称就填满候选。

阶段四接入时，需要由 Runner 的隔离探测/预热流程生成证据；当前 API 不会擅自执行用户模型、额外更新参数或自动把布尔声明视为实测报告。未知/未验证目标均不能被选中。

## 选择与追溯

1. 校验当前实现，排除当前已生效目标、未观测路径、不支持几何、未验证目标、缺库/符号或非一阶 ReLU 反向。
2. 读取当前运行及上下文禁用列表，过滤失败动作。
3. 读取所有合法动作 Q/N；计算 softmax(Q/tau)，再混入 epsilon 的均匀分布。
4. 按概率抽一个动作。审计保存完整上下文、资格信息、拒绝原因、候选、Q/N、概率及最终动作。

新增 path_linear_* 与 path_matmul_*_forward/gradient 计数区分调用来源。卷积内部 runtime.gemm 不经过这些计数，因此不会被误识别成全连接。取前后差值，不在多任务运行中清零全局计数。现有 gemm_* 计数保持原样。

## 历史反馈接口

`memory.record_feedback(selection_id, status=..., reward=..., alpha=.2, details=...)`：

- comparable：要求有限奖励，更新 Q += alpha*(r-Q)，N += 1。
- incomparable：不接受奖励，不更新 Q/N，仅保存结算记录。
- failed：不接受奖励，不更新 Q/N，在当前 run/context 禁用本动作。

相同 selection_id 和相同反馈重试返回 False，不重复更新。相同 ID 的冲突反馈报错。未知 ID、skip 动作不允许结算。details 可以保存后续评估窗口及实际处置结果。

奖励是否可比、保留或回退的判断属于下一阶段 Evaluator，调用方不能把任意失败包装成 comparable。本阶段只提供持久化更新接口。

## 完整配置保护

`configuration_change(current, change)` 校验配置完整且 before 未过期，只改一个键，通过 runtime.backend 进入临时上下文；异常退出也恢复外层配置。Runner 后续需自行保存 accepted_config 并在每个完整训练阶段重入，临时上下文不会替 Runner 永久保留修改。

## 验证

在项目目录、Tpytorch 环境运行：

```powershell
python -m pytest -q tests/test_operator_selection.py
```

验证冷启动、候选过滤、Q 更新、混合概率、反馈幂等、失败禁用范围、跨运行复用、不可比反馈、异常配置恢复和全连接来源计数。该测试使用确定性资格数据，不表示全部候选已在小车模型上通过性能验收。
