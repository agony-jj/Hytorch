# GPU Monitor 第一阶段：协议与统计规则

状态：设计已确定，真实适配器与 Runner 接入待第二、三阶段实现。本文不表示这些运行能力已经实现。

## 1. 职责和开发边界

GPU Monitor 负责采集参与训练的设备资源数据，按 Runner 指定的时间范围统计，输出缺测情况及规则事件。启用状态在训练开始前确定；启用后持续采集到训练结束或失败。Runner 负责生命周期和窗口读取，Scheduler 只接收 Runner 最终结果。

不负责选择算子、计算奖励、更新价值函数、执行回退或判定分布式 Worker 数量。GPU 利用率仅作为异常检查依据，不参与算子选择概率。Worker 耗时由训练执行端测量，不能用 GPU 利用率推算。

以 `hytorch/training_monitor.py` 的 TrainingMonitor 为主采集基础；不同时启动 distributed/monitor.py 的第二套采样。现有单实例单设备能力需封装，设备列表结构先支持多卡，真实多卡验收另行进行。

## 2. 指标来源与口径

| 对外字段 / 原始记录 | 来源 | 统计规则与用途 |
| --- | --- | --- |
| devices[].gpu_id | CUDA 运行时 | 当前进程可见的逻辑编号，不是 nvidia-smi 的物理序号 |
| devices[].gpu_uuid | CUDA 身份解析后查询 NVML | 物理 GPU UUID，用于去重及跨进程关联 |
| devices[].utilization_pct | gpu_utilization_pct / NVML | 窗口内有效采样的算术平均，范围 0–100；不代表本进程独占利用率 |
| devices[].memory_used_bytes | gpu_used_bytes / NVML | 窗口内有效采样最大值，字节；属于采样峰值，不是精确瞬时峰值 |
| GPU 总显存、显存控制器利用率、温度、功率、频率 | 现有 GPU_SAMPLES | 保留原始诊断记录，初版不扩展为决策字段；显存控制器利用率不等于显存容量占比 |
| 进程显存、CuPy 活跃/保留内存 | 现有采集器 | 可用时保存；不能替代整卡显存，不能把缓存保留量当作活跃张量量 |
| CPU 使用率、进程 RSS 等 | psutil / CPU_SAMPLES | 可选诊断信息，采集失败不阻止 GPU 窗口输出 |
| 训练窗口耗时、样本数、Worker 耗时 | Runner / Worker | 不属于本模块资源采样输出；奖励计时由执行端负责 |

整卡指标包括其他进程负载。日志和报告必须保留这一限制，不把整卡变化直接解释为某个算子的因果效果。

## 3. 采样与窗口

- `sample_interval_s` 初版默认 0.2 秒，有限且大于零，可由程序配置；不要求用户在自然语言中指定。
- 采样在后台进行，不为每次采样同步 GPU。首次采样、调度延迟和缺测均记录，不伪造补齐。
- Runner 每个完整训练轮次结束后读取一次训练窗口；验证、测试、预热、保存、绘图分别标记阶段，不能混入算子收益比较。采样器保持运行。
- 窗口使用同一协调进程的单调时钟，以监控会话起点为零，区间为 `[start_elapsed_s, end_elapsed_s)`。相邻窗口不重复计入边界采样。
- 以采样开始时刻归属窗口；跨越阶段边界完成的采样排除出比较统计。NVML 利用率本身有硬件采样周期，阶段标签只能说明主机采集范围，不能声称精确归因到 GPU kernel。
- Runner 在训练边界确认 GPU 工作完成后标记时间，不能直接把异步 CPU 提交耗时当作完成耗时。同步只在必要边界进行；计时成本在基准和试验窗口保持一致。
- 初版窗口统计至少需要 2 个有效采样。少于该数时可以记录观察值，但 quality 标记 insufficient；不能据此判定利用率崩落。
- `epoch` 是窗口结束时已经完成的轮数；中断发生在轮次中途时不增加，window.complete 为 false。
- `window_id` 在一次运行中唯一。重复读取相同窗口返回相同快照，不重复写入。读取时锁定数据快照；迟到数据不静默修改已发布结果。
- 整数轮数 W 的奖励窗口属于 Evaluator 的组合逻辑，不等于采样周期；均值合并按有效采样数加权，不能直接平均长短不同窗口的均值。

## 4. 设备身份和多卡边界

Runner 提供实际参与训练的逻辑 GPU 列表；Monitor 不自行选择或分配 GPU。通过运行时 UUID/PCI 身份定位 NVML 设备，不猜测 CUDA_VISIBLE_DEVICES 的数字映射。

每张卡单独统计、单独报告缺测。进程内 gpu_id 不重复；物理 UUID 去重。多 Worker 进程可能各自只有逻辑卡 0，后续 PS 集成必须附带 Worker 到物理 UUID 的映射，不能仅凭 gpu_id 合并。多机单调时钟不能直接比较；跨机聚合不在本轮实现范围。

## 5. 缺测与错误处理

核心字段是利用率和已用显存，分别统计有效采样数；原始 null、非有限数及越界值不参与统计。对外无有效值时省略指标字段，绝不填零。

每张卡 quality：ok 表示两个核心字段在全部采样中有效且各至少 2 次；partial 表示均至少 2 次但部分采样缺失；insufficient 表示至少一个核心指标不足 2 次但仍有有效数据；unavailable 表示两个核心指标均无有效数据。errors 保留采集异常或身份解析失败原因，缺测原因不由 LLM 推测。

窗口顶层 status=succeeded 表示成功完成窗口组织，不保证所有指标可用；质量由各设备 quality 判断。程序无法构造窗口、输入无效或会话损坏时返回 failed 和非空 error。字段省略、设备缺测、采样线程失败必须可追溯。

监控故障默认不终止原本可运行的训练：Runner 记录警告并继续训练；依赖该数据的优化检查暂停，不伪造正常结论。实际训练异常仍按 Runner 的失败处理执行。训练退出时在 finally 中停止、回收线程并保存已有记录；清理错误不得覆盖原始训练错误。

旧 Mock 缺少 window/quality 等可选字段时仍可通过 Schema，但不能被当作满足真实异常评估条件的数据。

## 6. 事件与利用率骤降

本轮基础事件：monitor_data_missing、monitor_data_partial、monitor_window_insufficient、monitor_sampling_failed。payload.events 保存本窗口去重事件；公共 AgentResult.events 同步这些标识。具体设备和原因见 devices[].errors。

后续利用率骤降事件命名 gpu_utilization_collapse，规则沿用 operator_optimization/design.md：基线达到 U_min、相对降幅超过 rho、绝对降幅超过 d，且连续 K 个有效短窗口成立。Monitor 接收已确认基线和显式阈值后才能判断；不自行寻找基线，不使用 LLM。

U_min、rho、d、K 及短窗口长度暂不随意给定。在算子优化接入前该规则保持禁用；缺测或阶段不可比较时中断连续计数，不当作零利用率。信号仅交 Runner，是否回退由优化流程处理。

## 7. 内部生命周期约定

以下为第二阶段拟实现的调用语义，尚非已有 Python API：

1. start：接收 run_id、gpu_ids、output_dir、sample_interval_s，建立会话和身份映射。
2. read_window：接收 window_id、start/end_elapsed_s、phase、epoch、complete，返回 output.schema.json 定义的 AgentResult；不会停止采样。
3. stop：幂等停止，保存原始数据、窗口记录、会话摘要和错误；可返回产物索引供 Runner 收集。

监控未启用时不创建采样线程、不导入 NVML、不生成伪造的空监控窗口。窗口只在 Runner 内部使用，训练结束后监控摘要与产物通过 Runner 的公共 AgentResult 汇入报告输入，不新增 Scheduler 轮次回调。

## 8. 后续实现验收

- 关闭监控不改变原训练行为；开启后完成启动、周期窗口、停止、产物归集。
- 固定样本可准确得到平均利用率及采样峰值；时间边界不重计，验证数据不混入训练窗口。
- 缺测、真实零利用率、样本不足可区分；单卡失败不污染其他卡。
- GPU 身份映射不猜测，模拟多卡按 UUID 关联正确；真实多卡结果未验证时明确标注。
- 正常结束、训练失败和用户中断均释放线程；原始错误保留。
- 当前真实小车训练可开启监控执行，并生成可解析窗口、原始记录和最终产物索引。

本阶段只补充协议、示例和设计说明，不修改 Runner、Mock、底层采集或优化决策代码。
