# 默认手写 CUDA 与完整训练

## 环境与编译

需要 NVIDIA GPU、CUDA Toolkit、Python、NumPy 和与 Toolkit 匹配的 CuPy。Windows 编译还需要 MSVC x64 工具链，WSL2 使用 Linux CUDA Toolkit。仓库中的源文件在目标 GPU 环境编译。

```bash
python -m pip install -r requirements-cuda.txt
# CUDA 11.x 选 cupy-cuda11x，CUDA 12.x 选 cupy-cuda12x。
python -m pip install cupy-cuda11x
python scripts/build_cuda.py
```

本次 RTX 4070 Laptop 实验在 WSL2 中使用 Python 3.10、CuPy 13.3.0、CUDA Toolkit 11.6。PyTorch 对照为 2.4.1+cu118。GPU 支持运行该 Toolkit 生成的内核。Windows 的 DLL 与 Linux 的 SO 需要分别编译。

本机 CUDA 11.6 使用 `python scripts/build_cuda.py --arch 86`，生成 RTX 4070 可以执行的兼容代码。使用支持该 GPU 原生计算能力的新 Toolkit 时可自动检测架构。

## 默认分发

运行 GPU FP32 网络会自动使用手写后端，包括 GEMM、批量 GEMM、卷积、卷积两种梯度、池化、BatchNorm、激活、归约、MSE 与 SGD。CuPy 保留数组、分配、设备、CUDA 流和拷贝的职责。

普通 Conv2d 使用 NCHW 输入与 OIHW 权重，接受不同通道数、矩形卷积核、每轴步幅与填充。当前公开接口覆盖 groups=1、dilation=1。选中的快路径会计入分发日志。

| 部分 | 自动选择依据 |
| --- | --- |
| 少输入通道前向 | 输入通道不超过 4，动态核尺寸、输出通道、步幅、填充 |
| 相邻窗口复用前向 | 通道、核面积、步幅与输出空间尺寸，适用时融合偏置和写回 |
| 1×1 前向 | 步幅 1、无填充时使用批量手写 GEMM |
| 其他普通卷积 | 原生 im2col、手写 GEMM 和输出打包，大展开工作区使用原生直接卷积 |
| 输入梯度 | 通用分块或批量手写 GEMM，配合支持布局、填充与步幅的 col2im |
| 权重梯度 | 复用本批前向展开结果、直接读取图像或手写 GEMM/split-K |
| 已有专用内核 | 形状匹配时仍可选择，保留编译期常量和原有快路径 |

已有优化能跨模型使用。不同层的最快内核由计算规模与布局决定。实际验证包括 DonkeyNet、ResNet-50 的 53 个卷积和矩形核、奇数通道及尾批。

```python
import cupy as cp
from hytorch import Variable, layers
from hytorch.backends.cuda.runtime import dispatch_stats

layer = layers.Conv2d(17, (3, 5), stride=(1, 2), pad=(1, 2))
layer.to_gpu()
x = Variable(cp.ones((3, 9, 21, 38), dtype=cp.float32))
y = layer(x)
y.sum().backward()
print(y.shape, dispatch_stats())
```

CPU、其他精度以及缺少原生实现的算子按当前支持范围执行。检查分发中的 fallback 和训练日志中的具体原因。显式选择 CuPy 用于对照。

```python
from hytorch.backends.cuda.runtime import backend
with backend():
    y = model(x)
```

## 训练图

TrainingRunner 默认尝试整步 CUDA Graph，适用于 GPU、普通 SGD、无优化器 hook、输入形状固定且实际执行算子可捕获的训练。首次正常批次执行真实更新并检查算子，下一批捕获并执行，后续批次重放。当前每个 epoch 会重新建立图。形状、精度或学习率变化会重新预热。

日志包含 cuda_graph_capture、实际重放计数和 cuda_graph_fallback 原因。随机 Dropout、额外优化器状态和暂未覆盖的算子需要按执行记录判断。手写算子的启用与整步图的可用性各自独立。

## Udacity ResNet-50 复现

数据来源为 Udacity Behavioral Cloning 的 data.zip，使用中心相机图像及 steering 标签。原图裁去顶部 40 行后以 Pillow 双线性缩放到 200×66，RGB 归一化到 [-1,1]，转为 CHW。完整划分为训练 6400、验证 1068、测试 504，连续分段之间留 32 帧。

```bash
python scripts/prepare_steering_acceptance.py --archive data/udacity/data.zip --output data/udacity --full
python -m benchmarks.bench_resnet_steering --config contracts/training_builder/examples/udacity_resnet50.json --run-dir runs/resnet-native --save --checkpoint-each-epoch
```

benchmark 默认 native。它经过框架自己的 TrainingRunner、ConfiguredTrainer 和 DataLoader。使用 ResNet-50 的单输出回归头、随机初始化、全部参数训练、FP32、batch 32、SGD 0.0001、seed 42、30 轮共 6000 次更新。回归头初始权重乘 0.05，三组采用同一设置。

需要 PyTorch 对照时另外安装 torch。对照网络对应 HyTorch 的步幅放置、无填充最大池化和 BatchNorm 参数。三组复用相同 DataLoader，PyTorch 通过 DLPack 接受设备张量，关闭 TF32 和自动调优。

```bash
python -m benchmarks.bench_resnet_steering --backend cupy --config contracts/training_builder/examples/udacity_resnet50.json --run-dir runs/resnet-cupy --save
python -m benchmarks.bench_resnet_steering --backend torch --config contracts/training_builder/examples/udacity_resnet50.json --run-dir runs/resnet-torch --save
python -m benchmarks.bench_resnet_steering --backend native-eager --config contracts/training_builder/examples/udacity_resnet50.json --run-dir runs/resnet-native-eager --save
```

final_weights.npz 为最终模型，latest-epoch.npz 为最近完整轮次的模型与 NumPy 随机状态。检查点通过临时文件替换写入，保持 GPU 参数指针，供故障后恢复数据。默认训练入口也可直接使用。

```bash
python -m autopilot.training_builder.train --config contracts/training_builder/examples/udacity_resnet50.json --run-dir runs/resnet-builder
python -m autopilot.training_builder.train --config contracts/training_builder/examples/udacity_resnet50.json --cuda-backend cupy --run-dir runs/resnet-builder-cupy
```

保存权重后的独立测试集回放采用相同预处理与评估模式。

```bash
python -m benchmarks.verify_resnet_steering_weights runs/resnet-native
```

## Monitor 与正式计时

RTX 4070 固定后端对照的三十轮计时关闭 GPU Monitor、供应商调用日志及算子搜索，包含图预热、数据加载、逐批指标、逐轮验证、检查点和最终权重写盘。单独的监控实验通过 --monitor 启用框架 GPUMonitor。捕图期间的 CUDA 节点数和重放计数属于执行证据，逐算子插桩的耗时需要独立交错复测。

历史 CuPy 与 PyTorch 完整结果各运行一次。本次手写完整结果也单次运行。历史组与本次组并非交错复测，阅读耗时比时同时查看硬件状态、训练窗口与进程总时长。报告及原始记录见 [实验索引](reports/README.md)。

## 正式训练前选择执行方案

在同一张 GPU 上做一组对照。两个目录均保留最终预测和权重，每轮检查点设置保持一致。

```bash
python -m benchmarks.bench_resnet_steering --backend cupy --config contracts/training_builder/examples/udacity_resnet50.json --run-dir runs/resnet-fixed-cupy --save
python -m benchmarks.bench_resnet_steering --backend auto --config contracts/training_builder/examples/udacity_resnet50.json --run-dir runs/resnet-plan-selection --save
```

`auto` 在正式训练前，用隔离的模型和优化器副本比较 CuPy 常规执行、手写 CUDA 常规执行、手写 CUDA Graph。候选共用训练切片中抽取的批次及随机状态，并对照 CuPy 检查预测、损失和更新后的参数，同时检查梯度形状及有限性。首步预测使用相对容差 0.002、绝对容差 0.00002，跨后端多步预测使用绝对容差 0.0001。Graph 候选需要实际发生重放，并对照手写常规执行逐元素检查梯度和参数。估算包括每轮预热和捕图。预计训练节省能覆盖本次试选时间时才采用新方案，否则使用 CuPy。正式训练从原始状态开始，固定执行方案，并检查损失是否有限。

查看 `artifacts/execution_plan.json` 获取各候选的结果、分发计数和选择理由。`timing.json` 记录试选耗时、训练轮次耗时合计、正式 Runner 耗时和包括测试预测及权重写盘的 benchmark 耗时。从进程启动开始比较时，两组命令可以统一使用 `/usr/bin/time`。

真实工作流的算子优化入口和 Training Builder 的 `--operator-optimization` 默认走训练前选择。复现逐轮切换实验可以给 Builder 指定 `--operator-optimization-mode online`。
