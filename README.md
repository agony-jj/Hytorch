# Hytorch 与 Autopilot Agent

自制深度学习框架，以及面向训练任务的自然语言理解和工作流调度系统。

当前已接通真实单卡链路：Master → Scheduler → Benchmark → Training Builder（配置生成与组件构建）→ Training Runner → Reporter。启用算子 Agent 后，Runner 默认先试跑并选定一套 GPU 执行方案，再用该方案完成正式训练。GPU Monitor 可独立启用。旧 mock 入口保留用于回归。PS 当前仅支持单进程配置。

算子 Agent 的候选、选择规则、复现命令和 30 轮实测见 [训练前执行方案选择](#7-训练前执行方案选择)。

## RTX 4070 手写 CUDA 交付

GPU FP32 默认使用手写 CUDA C，编译后直接调用普通框架 API 即可。普通稠密卷积按通道、核尺寸、步幅和填充自动选择实现。TrainingRunner 为满足条件的普通 SGD 自动捕获完整训练步。CuPy 负责数组、内存和流，显式 CuPy 对照及覆盖范围见使用说明。

- [手写 CUDA 使用、编译与 ResNet-50 完整复现](docs/cuda_usage.md)
- [本次与历史实验报告、PDF 和原始记录](docs/reports/README.md)
- [三十轮 ResNet-50 最终权重下载](https://github.com/i025/Hytorch-udacity-cuda/releases/tag/rtx4070-udacity-resnet50-20261208)
- [Udacity Unity 模拟器接入说明](docs/simulator.md)

## 目录与协作入口

| 目录 | 内容 |
|---|---|
| `autopilot/` | Agent、调度器、配置构建、训练执行、监控优化及报告 |
| `hytorch/` | 数据、网络、损失函数、优化器及 CPU/CUDA 后端 |
| `contracts/` | 模块交互协议、JSON Schema、示例及实现说明 |
| `tests/` | 自动化测试 |
| `docs/` | 历史设计、开发及迁移文档 |
| `scripts/` | 数据准备、编译和验收脚本 |
| `examples/`、`benchmarks/` | 示例与框架性能测试；后者不是 Benchmark Agent |
| `serving/`、`deploy/` | 服务和部署 |
| `test_cnn/`、`test_transformer/`、`contrast_exp/`、`donkeycar_hy/` | 历史实验与示例 |

模块协作以 [contracts](contracts/README.md) 为准。另见 [真实工作流接入](contracts/scheduler/real_integration.md)、[GPU Monitor 验收](contracts/gpu_monitor/acceptance.md)、[算子优化验收](contracts/operator_optimization/acceptance.md)、[GitHub 协作说明](docs/github_repository_guide.md)。历史文档中的阶段性结论需结合当前实现阅读。

## 1. 运行目录和环境创建

以下指令使用 **Windows PowerShell**，均在本 README 所在目录执行，即包含 `autopilot/`、`hytorch/` 和依赖文件的项目根目录。当前开发机路径如下，其他同学替换成自己的仓库路径：

```powershell
Set-Location 'D:\大二下重要文件备份\综设二\hytorch_gpu_transformer 5\hytorch_gpu_transformer'
```

确保取得包含 `autopilot/real_workflow.py` 的最新开发版本。首次创建 Python 3.11 环境；已有可用的 `Tpytorch` 环境则跳过创建步骤：

```powershell
conda create -n Tpytorch python=3.11 -y
conda activate Tpytorch
python -m pip install -r requirements-cpu.txt
python -m pip install -r requirements-cuda.txt
```

真实 GPU 链路需要 NVIDIA GPU、驱动、CUDA Toolkit 和 CuPy。下面对应 CUDA 12.x（当前开发环境使用 Toolkit 12.6）；其他 CUDA 环境需匹配对应 CuPy 包，不要同时安装多个 CuPy 版本。

```powershell
python -m pip install cupy-cuda12x
python -m pip check
nvidia-smi
nvcc --version
python -c "import cupy as cp; print('GPU count:', cp.cuda.runtime.getDeviceCount()); print(cp.arange(4).sum().item())"
python -c "import pynvml; pynvml.nvmlInit(); print('NVML devices:', pynvml.nvmlDeviceGetCount()); pynvml.nvmlShutdown()"
```

当前小车验收路径不要求安装 PyTorch。`requirements.txt` 包含部署等其他用途的依赖，不代替上述环境准备。CPU 环境可跑部分回归，不能完成 GPU 监控与优化验收。

## 2. 编译与校验 CUDA 算子库

Windows 需要 Visual Studio Build Tools 的 C++ 工具链及 Windows SDK。在 **x64 Native Tools Command Prompt** 中输入 `powershell`，再激活 Conda 环境并进入项目目录，确保当前终端同时能找到 `cl.exe`、`nvcc` 和环境中的 Python。

```powershell
Get-Command cl.exe, nvcc, python
New-Item -ItemType Directory -Force runs | Out-Null
$env:CUPY_CACHE_DIR = Join-Path (Resolve-Path runs).Path 'cupy-cache'
python scripts/build_cuda.py --device 0
$gpuCheckDir = 'runs/gpu-check-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
python scripts/validate_cuda.py --device 0 --output $gpuCheckDir
Get-Content "$gpuCheckDir/environment.json" -Encoding UTF8
```

编译产物为 `hytorch/backends/cuda/build/hytorch_cuda.dll`，需在目标环境构建；拉取源码不等于 DLL 已就绪。校验结果应同时为 `status=PASSED`、`gpu_status=EXECUTED`。找不到 `cl.exe` 时先解决 C++ 编译环境，再继续。校验输出目录必须尚不存在。

## 3. 准备固定验收数据

本阶段使用 Udacity 小车中心摄像头图像和转向标签：

```text
data/udacity/
├── donkey_center/          # 带转向标签的图片文件
└── benchmark_split.json    # 训练/验证/测试划分
```

**数据不随 Git 仓库分发。** 接手同学需要向项目负责人获取上述已准备的数据和划分清单，或获取本项目使用的原始 `data.zip`，然后执行：

```powershell
python scripts/prepare_steering_acceptance.py --archive data/udacity/data.zip --output data/udacity
Test-Path data/udacity/donkey_center
Test-Path data/udacity/benchmark_split.json
```

默认小样本模式读取本地原始压缩包，校验已有的 SHA-256 记录后生成 64 张训练、16 张验证和 16 张测试图片，用于链路验收。已有数据时不必重复准备，脚本要求图片输出目录为空。

完整 Udacity 数据的单卡训练可直接从 Training Builder 的命令行启动。FP32 DonkeyNet 使用零 dropout、SGD 和手写 CUDA C 训练步，支持显式选择 CuPy 对照。构建、复测和 RTX 4070 的记录见 [Udacity CUDA 训练](docs/udacity_cuda_training.md)。

先运行 `python scripts/build_cuda.py` 构建本机 CUDA 库。所有模型的 GPU FP32 运算默认按算子和张量形状分发到手写实现，涵盖二维和批量矩阵乘法、卷积及反传、BatchNorm、池化、常用逐元素运算与归约、MSE、整数标签交叉熵和普通 SGD。CuPy 提供数组、内存和流，缺少手写实现的算子沿用框架的原有路径。

使用普通 SGD 且无更新钩子时，训练器先执行一次真实更新，检查该步的算子，然后对可捕获的固定形状训练步建立 CUDA Graph。输入、标签和学习率决定能否复用该图。含随机 dropout 等尚未支持捕获的训练步继续 eager 执行。查看 `metrics.jsonl` 中的 `steering_dispatch`，其中 `graph_captures` 和 `graph_replays` 分别是实际捕获和重放次数。算子分发计数只在 Python 分发或构图时增加。跳过捕获的原因记录在 `cuda_graph_fallback`。

```bash
python -m autopilot.training_builder.train --config contracts/training_builder/examples/udacity_resnet50.json --run-dir runs/resnet-cuda
python -m autopilot.training_builder.train --config contracts/training_builder/examples/udacity_resnet50.json --cuda-graph off --run-dir runs/resnet-eager
python -m autopilot.training_builder.train --config contracts/training_builder/examples/udacity_resnet50.json --cuda-backend cupy --run-dir runs/resnet-cupy
```

在框架的 Python API 中，`with hytorch.backends.cuda.runtime.backend():` 可为一个对照范围选择 CuPy。CPU 张量沿用 NumPy 路径。

## 4. 启动前提供 API Key

Master、Benchmark 语义提取与 Builder 配置补全共用 DeepSeek 客户端。当前代码接口为 `https://api.deepseek.com/chat/completions`，模型名为 `deepseek-flash`，见 `autopilot/deepseek.py`。

在当前 PowerShell 中通过指令隐藏输入密钥并存入环境变量，再启动程序：

```powershell
$env:DEEPSEEK_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'DeepSeek API Key' -AsSecureString)).Password
```

密钥不写入代码或配置文件，也不需要在 Autopilot 启动后输入。不要把密钥放入提示词或提交到 Git。

若使用代理出现 `URLError` / TLS 提前关闭，且机器可以直连 DeepSeek，可让该域名绕过代理，并保留已有绕过列表：

```powershell
$env:NO_PROXY = (@($env:NO_PROXY, 'api.deepseek.com') | Where-Object { $_ }) -join ','
```

这不是所有机器的必需设置；必须通过代理访问的环境应检查代理和证书，不关闭 TLS 证书校验。

## 5. 真实完整链路与固定提示词

```powershell
conda activate Tpytorch
$runDir = 'runs/full-chain-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
python -m autopilot --real --default-policy allowed --run-dir $runDir
```

出现“请描述任务”后输入本阶段固定提示词：

> 使用 CNN 完成小车转向回归，数据目录为 data/udacity/donkey_center，划分清单为 data/udacity/benchmark_split.json。启用 GPU 监控和算子优化，其余采用默认配置。

- `--real` 才进入真实训练；不带它不是本次完整链路验收。
- `--default-policy allowed` 明确允许补充默认配置，但不跳过冲突或不支持的请求检查。
- 每次使用新的运行目录。当前不请求多卡、迁移学习或训练途中动态启用模块。
- Reporter 默认生成模板报告，`generation.json` 中 `mode=template` 正常，不表示训练或其他模块使用 mock。
- 在线配置生成可能存在差异。复现实验应保留实际 `training/config.json`，不能只记录提示词。

## 6. 查看结果与验收标准

在同一 PowerShell 会话中执行：

```powershell
$acceptance = Get-Content "$runDir/workflow.json" -Raw -Encoding UTF8 | ConvertFrom-Json
$acceptance.status
$acceptance.calls | Format-Table node_id, status
$acceptance.report_input.training | Format-List
$acceptance.report_input.resource_optimization | ConvertTo-Json -Depth 30
Get-Content "$runDir/report/report.md" -Encoding UTF8
```

| 路径（相对本次运行目录） | 内容 |
|---|---|
| `master.json` | 意图识别及模块启用状态 |
| `workflow.json` | 调度结果、模块调用与报告输入 |
| `configuration_sources.json` | 配置来源 |
| `training/config.json` | 实际训练配置 |
| `training/metrics.jsonl`、`training/summary.json` | 指标与训练汇总 |
| `training/artifacts/` | 图表、监控和优化产物 |
| `training/artifacts/optimization/qualification.json` | 逐轮试选模式的候选资格与过滤依据 |
| `training/artifacts/optimization/experiments.json` | 逐轮试选模式的基准/试验窗口、奖励及实际处置 |
| `training/artifacts/execution_plan.json` | 训练前的执行方案、候选校验、分发计数和试选耗时 |
| `operator-memory.sqlite` | 逐轮试选模式的历史及价值记录 |
| `report/report.md`、`report/materials.json` | 报告正文与依据 |

**主链路通过**：整体 `status=succeeded`，`benchmark`、`training_builder`、`training_build`、`training_runner`、`reporter` 均成功；训练 `status=completed`，轮数符合实际配置，指标有效且报告可读。监控与训练前方案选择由 Runner 调用，不要求它们单独出现在上述节点表中。

**逐轮试选旧模式的闭环验收**：监控窗口有足够有效采样，获得可比较的基准/试验窗口及有效奖励，实际执行路径与选中算子一致，保留/回退正确，Memory 记录与价值更新一致。流程成功不等于加速，负收益也可以是有效试验结果。

### 逐轮试选早期实验（2026-12-02）

固定提示词实验已完成 10 轮真实训练，主链路通过。但该次每轮约 0.084 秒，短于监控采样间隔 0.2 秒；5 次优化尝试均因 `trial_guard_unavailable` 判为不可比较并回退。**这次完整链路实验尚未通过有效优化反馈验收。**

接手工作的重点是调整实验负载或监控/评估窗口，验证有效奖励、价值更新和策略保留，再用重复实验评估稳定收益。不要把保护性回退直接当成算法故障。逐轮试选模式的优化窗口固定为单轮，扩展多轮窗口需要实现，不能只修改提示词。更详细的既有测试和局部实验记录见 [算子优化验收说明](contracts/operator_optimization/acceptance.md)。

## 7. 训练前执行方案选择

GPU 训练启用算子优化后，Runner 默认进入 `pretrain` 模式。它比较整套执行方案，覆盖算子后端和 CUDA Graph 设置。

| 方案 | 算子后端 | CUDA Graph |
|---|---|---|
| `cupy` | CuPy | 关闭，作为试选基线 |
| `native-eager` | 手写 CUDA C | 关闭 |
| `native` | 手写 CUDA C | 启用，候选必须验证实际重放 |

1. **试跑与校验。** 从训练集抽取相同批次，在隔离的模型和优化器副本上试跑各候选。校验预测、损失、参数和梯度，并记录分发计数和失败原因。Graph 候选以通过校验的手写常规执行为参照。
2. **选择。** 用合格候选的批次耗时估算全程训练时间。最快候选相对 CuPy 的预计节省超过试选耗时才采用，否则使用 CuPy。这个判断由程序根据当次测量完成，无需 LLM 或 Memory。
3. **正式训练。** 从原始模型和优化器状态开始，整次训练固定所选方案。选中 `native` 时，各轮按框架规则预热、捕图和重放。正式训练逐批检查损失是否有限，参数和梯度的逐项校验在试选阶段完成。

### 30 轮对照与计时

在同一张 GPU 上依次运行以下命令。两组共用 ResNet-50 配置、Udacity 完整切分和随机种子。环境、数据准备及校验细节见 [CUDA 使用说明](docs/cuda_usage.md#正式训练前选择执行方案)。

```bash
python -m benchmarks.bench_resnet_steering --backend cupy --config contracts/training_builder/examples/udacity_resnet50.json --run-dir runs/resnet-fixed-cupy --save
python -m benchmarks.bench_resnet_steering --backend auto --config contracts/training_builder/examples/udacity_resnet50.json --run-dir runs/resnet-plan-selection --save
```

性能测试脚本用 `--backend auto` 启用 Agent。省略 `--backend` 时，脚本固定使用 `native`。

查看 `artifacts/execution_plan.json` 中的候选结果和选中理由，再用 `timing.json` 比较以下耗时。

- `training_seconds` 是正式训练各轮的训练段累计，含数据加载、每批指标和损失检查。搜索、逐轮验证和最终测试分别在训练段之外。
- `search_seconds` 是正式训练前的采样、试跑和候选校验开销。
- `end_to_end_seconds` 覆盖初始化、搜索、训练、验证、测试预测和权重写盘。它反映一次完整运行是否收回搜索开销。

RTX 3090 单次对照每组完成 30 轮、6,000 次更新，在相同的 504 张测试图上评价。Agent 根据试跑选中了 `native`，正式训练记录 5,970 次 Graph 重放。端到端用时下降 37.7%。 [实验记录](https://github.com/agony-jj/Hytorch/pull/7)

| 对照组 | 正式训练段（秒） | 搜索（秒） | 端到端（秒） | 测试 MAE | 测试 RMSE |
|---|---:|---:|---:|---:|---:|
| 关闭 Agent，固定 `cupy` | 907.05 | 0.00 | 1,006.90 | 0.071903 | 0.123412 |
| 开启 Agent，自动选中 `native` | 528.28 | 3.36 | 627.35 | 0.072255 | 0.123410 |

### 逐轮试选模式（历史对照）

Training Builder 可用 `--operator-optimization --operator-optimization-mode online` 复现旧工作流。该模式通过 `OperatorLoop` 按轮比较单项算子改动，以 **softmax 价值抽样与均匀探索的混合策略** 使用 Memory 反馈。以下候选和价值更新规则适用于这一模式。

#### 候选空间与单项试验

候选库为 `autopilot/profiles/operator_candidates.v1.json`，动作定义为 `a=(配置项, before, after)`。以下是实现库范围，不代表任意模型都可以选择全部实现：

| 配置项 | 可选实现 | 生效前提 |
|---|---|---|
| `matmul` | `cupy`、`basic`、`blocked`、`shared` | 实际执行受支持的二维矩阵乘法/全连接路径 |
| `conv` | `cupy`、`direct`、`im2col` | 存在受支持的 Conv2d 前向 |
| `pool` | `cupy`、`native` | 存在最大池化前向 |
| `col2im` | `cupy`、`native` | 反向计算实际调用 col2im |
| `dweight` | `cupy`、`packed` | 存在卷积权重梯度计算 |
| `relu_backward` | `original`、`fused` | 存在受支持的 ReLU 一阶反向 |

运行时根据真实调用计数、GPU/FP32、形状约束、动态库及符号可用性过滤候选，并在隔离副本上验证输出、损失和梯度的一致性及目标路径生效。目标与当前实现相同、未验证或在当前运行/上下文中已因失败禁用的动作不参与选择。所有剩余动作合并成一个集合 `A_t`；为空则跳过本次优化。当前不搜索 tile 等底层参数，SGD native 更新也不在候选空间中。

Runner 维护已接受配置 `C_t`。每个周期先运行基准窗口，再只更改一个配置项运行试验窗口，当前两个窗口各为一个完整训练轮次（`W=1`）。改动被保留后持续生效，下次试验基于新的已接受配置；回退仅撤销本次改动，保留此前接受的其他配置。同一配置项可以进一步替换实现，包括经验证后切回默认实现。

#### 历史上下文与选择概率

Memory 按上下文 `k` 和动作 `a` 存储价值 `Q(k,a)` 与有效反馈次数 `N(k,a)`。上下文包含硬件、框架/算子版本、模型结构、输入规格、batch size、精度、优化器、Worker 数和当前完整算子配置。当前采用严格匹配；未匹配时 `Q=0, N=0`。接受改动后配置变化，可能进入新上下文，不能假定所有历史价值都能沿用。

每次读取当前合法动作的 Q，先计算 softmax，再混入均匀探索：

$$
p_{\mathrm{soft}}(a\mid k)=\frac{\exp(Q(k,a)/\tau)}{\sum_{b\in A_t}\exp(Q(k,b)/\tau)}
$$

$$
P(a\mid k)=(1-\epsilon)\,p_{\mathrm{soft}}(a\mid k)+\frac{\epsilon}{|A_t|}
$$

当前默认 `tau=0.1`、`epsilon=0.1`，按 P 随机抽取一项动作，而非直接取最大 Q。tau 越小越倾向高价值动作；epsilon 给所有合法动作保留探索机会。冷启动 Q 全为零时均匀抽样。程序先减最大 Q 再求指数以保证数值稳定。N 用于记录有效评价次数，当前不参与概率公式。

#### 奖励计算与保留条件

令 `T_base` 为当前已接受配置的基准训练耗时，`T_trial` 为应用单项改动后的试验训练耗时：

$$
r=\frac{T_{\mathrm{base}}-T_{\mathrm{trial}}}{T_{\mathrm{base}}}
$$

例如 100 秒降至 92 秒，奖励为 `0.08`；增加到 105 秒，奖励为 `-0.05`。奖励表示相对耗时下降比例，并非通常定义的加速比 `T_base/T_trial`。

计时在 GPU 同步边界间进行，覆盖训练阶段数据加载到优化器更新完成；预热和首次编译排除在外，验证、测试、绘图和报告不计入奖励窗口。评价前检查两个窗口完整且先后不重叠，工作量、batch size、Worker 数、数据与训练配置签名及计时范围一致，配置只有预期的一项变化，并确认算子正确、生效且无执行/数值异常。相邻轮次比较只是局部收益估计，仍可能受外部负载与训练状态变化影响。

默认保留阈值 `delta=0.02`：可比试验 `r > 0.02` 才保留，否则回退。恰好 2% 也回退。收益不足阈值或为负，只要测量有效，仍用于价值更新。

#### 价值更新与异常处理

在 Runner 实际执行保留/回退后，Evaluator 结算反馈，Memory 仅更新本次上下文及动作：

$$
Q_{\mathrm{new}}(k,a)=Q_{\mathrm{old}}(k,a)+\alpha\left[r-Q_{\mathrm{old}}(k,a)\right],\qquad N_{\mathrm{new}}(k,a)=N_{\mathrm{old}}(k,a)+1
$$

默认 `alpha=0.2`，即旧价值占 80%、本次奖励占 20%；这是固定步长更新，不是累计奖励的算术平均。例如初始 Q=0，观测 r=0.08 后 Q=0.016。其他动作的 Q、N 保持原值，后续选择重新根据 Q 计算概率。

| 评价情况 | 处置与学习行为 |
|---|---|
| 可比较且收益超过阈值 | 保留改动，使用真实 r 更新 Q、N |
| 可比较但收益不足或为负 | 回退本次改动，仍使用真实 r 更新 Q、N |
| 采样不足、窗口不完整、工作量不一致等不可比较情况 | 回退，不生成奖励，不更新 Q、N |
| 执行/数值失败、GPU 持续骤降等失败情况 | 不生成正常奖励，不更新 Q、N；在当前运行及上下文中禁用动作 |

数值或执行故障会终止训练；当前没有自动检查点恢复。GPU 持续骤降触发回退并暂停本次运行后续探索。Memory 写入失败会标记 `memory_incomplete` 并停止后续探索。选择记录保存候选、Q/N 快照、概率和抽样结果；反馈保存窗口、奖励、建议与实际处置。结算按唯一选择编号去重，避免重复更新 Q。

#### GPU 利用率的作用

GPU 利用率不参与候选排序、选择概率或奖励计算，仅作为异常保护。默认基准利用率至少 20% 时，若试验短窗口均值连续 3 次同时满足“相对下降超过 50%”和“绝对下降超过 20 个百分点”，判为持续骤降；当前每个短窗口使用两次采样。

基准利用率低于 20% 时不满足骤降检测前提，可以继续进行其他条件均有效的耗时比较；所需监控数据缺失则不能伪造为零利用率，该次试验可能被判不可比较。本次完整链路中的 `trial_guard_unavailable` 就属于监控证据不足，不产生奖励或 Q 更新。

## 8. 辅助测试入口

无需在线模型的回归（模型响应使用可控替身）：

```powershell
python -m pytest -q tests/test_real_workflow.py tests/test_reporter.py tests/test_default_interaction_regression.py
python -m pytest -q tests/test_execution_plan.py tests/test_operator_selection.py tests/test_strategy_evaluator.py tests/test_operator_loop.py
```

GPU 闭环测试还依赖本地数据、`runs/steering-final-check/config.json` 及 CUDA 环境，新机器可能跳过；`skipped` 不代表真实 GPU 验收通过。

只验证在线 Master 或执行离线 mock：

```powershell
python -m autopilot --master-only
python -m autopilot --demo --simulate-full
```

仓库不分发预生成权重。其他 serving/历史实验按其说明准备依赖、数据和模型。文档索引见 [docs/README.md](docs/README.md)，迁移问题见 [迁移记录](docs/migration/hytorch_migration_issues.md)。
