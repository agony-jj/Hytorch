# Udacity 中心相机转向回归

示例通过 Training Builder 装配模型、数据加载器和 SGD，由 TrainingRunner 执行训练、验证和最终测试。配置固定为 FP32、batch size 4、学习率 0.001、随机种子 42、30 轮和零 dropout。每轮打乱训练样本，按固定顺序验证。

## RTX 4070 Laptop 完整训练

在同一台 WSL2 主机上串行运行，每种配置各一次。基线为上游 `6975102` 的原始 TrainingRunner。输入均来自项目现有的四工作线程 DataLoader，每轮读取中心相机 JPEG。HyTorch 使用 Python 3.10.12、CuPy 13.3.0，PyTorch 使用 2.4.1+cu118。PyTorch 经 DLPack 接收同一加载器的批次，采用确定性 cuDNN 和 FP32。表中 PyTorch 时间包含这层适配。

| 后端 | 启动至结果写盘（秒） | 30 轮训练（秒） | 30 轮验证（秒） | 末轮验证 MSE | 末轮验证 MAE | 独立测试 MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 上游 HyTorch / CuPy | 3915.16 | 3530.50 | 359.69 | 0.01045214 | 0.07079346 | 0.00855417 |
| HyTorch / 手写 CUDA C | 933.80 | 808.68 | 121.23 | 0.01045505 | 0.07077233 | 0.00855690 |
| PyTorch | 1157.59 | 1021.33 | 128.99 | 0.01045176 | 0.07076913 | 0.00855608 |

手写版较上游端到端加速 **4.19 倍**，末轮验证 MSE 相对增加 **0.028%**。本次同加载器对照下，PyTorch 耗时是手写版的 **1.24 倍**。端到端由父进程计时，包含解释器启动、装配、30 轮训练与验证、最终测试和指标写盘。三方均关闭 Monitor 和权重检查点，归档解压与 CUDA 编译在计时前完成。[三方逐轮记录](udacity_cuda_epochs.csv)

原版和手写版在真实批次上的输入、输出、损失及 16 个参数梯度均为 FP32。另开 cuBLAS 日志跑相同诊断任务，原版短测记录到 180 次 `cublasGemmEx`，手写版为 0 次。扩大到每轮 512 张图、连续两轮后，CuPy 对照记录到 6720 次，手写版仍为 0 次。手写库没有链接 cuBLAS。正式计时关闭了此项日志。

验收运行了 46 项 CUDA 设备测试、86 项原有 full_native 测试和 15 项训练入口、Monitor 与 OperatorLoop 测试，全部通过。新增的 GPU 回归用例为一项。

## 复现

先安装项目的 CUDA 依赖。将 Udacity 原始压缩包放到 `data/udacity/data.zip`，在仓库根目录运行以下命令。使用各自独立的输出目录。

```shell
python scripts/prepare_steering_acceptance.py --full
python scripts/build_cuda.py
python -m autopilot.training_builder.train --config contracts/training_builder/examples/udacity_donkey_cuda.json --run-dir runs/udacity-cuda
python -m autopilot.training_builder.train --config contracts/training_builder/examples/udacity_donkey_cuda.json --steering-backend cupy --run-dir runs/udacity-cupy
```

本次 RTX 4070 Laptop 使用 CUDA Toolkit 11.6，构建命令为 `python scripts/build_cuda.py --arch 86`，库中也包含 compute_86 PTX。支持本机计算能力的新版工具链可以直接自动检测。

安装 PyTorch 的 CUDA 版本后，同一个配置也可用于 PyTorch 对照。它复用框架的数据加载器、初始权重、逐轮指标和日志，以 PyTorch 执行模型、反传和 SGD，使用 CUDA Graph、cuDNN 和 cuBLAS，关闭 TF32。

```shell
python -m benchmarks.bench_steering_torch --config contracts/training_builder/examples/udacity_donkey_cuda.json --run-dir runs/udacity-torch
```

数据共 8,036 张中心相机图片。按原始 CSV 的帧序号取 6,400 张训练、1,068 张验证、504 张测试。两处边界各隔开 32 帧。三方均调用现有 DonkeyDataset 预处理，裁掉顶部 40 行，缩放到 66×200，转成 RGB、CHW、FP32 并归一化到 [-1, 1]。每轮更新 1,600 次，30 轮共 48,000 次。

## 后端与监控

手写配置用于单卡 GPU 上的 Udacity DonkeyNet、零 dropout、普通 SGD 和 MSE。支持的训练步使用手写 GEMM、卷积专用前向、权重梯度 split-K、输入梯度列生成、col2im、ReLU 反传以及图内多参数 SGD。CuPy 负责数组、基础逐元素运算、归约、内存和流。自动选算子时由已有 OperatorLoop 控制每个窗口的后端。

诊断运行可在 Training Builder 命令后加 `--gpu-monitor`，正式计时关闭监控。`metrics.jsonl` 的 `training_phase_times` 记录主线程等待数据和处理批次的墙钟时间，`steering_dispatch` 记录算子分发次数和真实 SGD 更新次数。CUDA Graph 重放复用捕获好的调用，分发计数统计 Python 选择实现的次数。每轮的验证 MSE 对应 `val_loss`。

开启 GPU Monitor 时，每轮首个真实训练批次用 CUDA 事件分段计时。`sampled_eager_step` 给出前向与损失、反向和 SGD 三段在计算流上的耗时。首轮包含模型初始化，后续轮可用于观察预热后的 eager 训练步。整轮计时还包含图重放和数据读取。

### Monitor 如何定位这次改动

两种后端各取相同的 512 张训练图片跑 4 轮，每轮 128 次更新。关闭 cuBLAS 详细日志，取第 2 至 4 轮中位数。下表的毫秒值是每轮首批的计算流采样，秒值是完整一轮的主线程墙钟时间。

| 观测项 | CuPy | 手写 CUDA C |
| --- | ---: | ---: |
| GPU 利用率 | 34.2% | 22.5% |
| 主线程等数据（秒/轮） | 0.15 | 1.06 |
| 主线程处理批次（秒/轮） | 2.69 | 1.39 |
| 前向与损失（毫秒/采样批） | 44.77 | 31.59 |
| 反向（毫秒/采样批） | 70.81 | 55.94 |
| SGD（毫秒/采样批） | 21.68 | 33.41 |

CuPy 每轮主要耗在处理批次，采样批里反向耗时最长。分发记录显示卷积权重梯度和矩阵梯度走 CuPy。合入后，在适用层用 split-K 计算权重梯度、复用前向展开矩阵，并在 CUDA Graph 中重放手写反传。计数确认了 `conv2_dweight_images`、`dweight_reused_columns` 和 `backward_gemm_shared` 都被选中。每轮批次处理从 2.69 秒降至 1.39 秒，主线程等待下一批数据的时间随之增加。

采样批的 SGD 变慢，图内多参数更新只在后续重放路径生效；GPU 利用率也下降了。两项读数都不能单独判断整训效果。最终用关闭监控的完整 30 轮衡量组合改动，得到 4.19 倍端到端加速。

## 真实批次的梯度核对

在 Linux 或 WSL 中，用下面的命令在同一数据目录运行梯度短测。

```shell
HYTORCH_UDACITY_TEST_FRAMES=data/udacity/donkey_center_full python -m pytest -q tests/test_cuda_device.py::test_donkey_graph_updates_and_gradients
```

取前 12 张中心相机图片，按每批 4 张连续执行三次 SGD。逐批比较预测、损失、各层权重与偏置、参数梯度。手写 eager 与手写图重放使用绝对容差 2×10⁻⁵ 和相对容差 2×10⁻⁴。与 CuPy 独立实现比较时，卷积梯度沿用仓库已有的绝对容差 2×10⁻³，预测和每次更新后的参数仍使用 2×10⁻⁵。

第二批第五层卷积有一个 ReLU 输入在零点两侧舍入：CuPy 为 +4.94×10⁻¹⁰，手写版为 −2.03×10⁻⁸。该位置的上游梯度为 2.53×10⁻⁴，足以改变相应偏置梯度。单独固定为同一组 ReLU 掩码后，该批所有参数梯度的最大绝对差从 2.53×10⁻⁴ 降至 2.24×10⁻⁸。正式训练使用各自计算得到的掩码。
