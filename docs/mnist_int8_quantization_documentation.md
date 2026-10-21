# MNIST INT8 量化与 INT8 Linear 推理说明文档

## 1. 模块定位

本项目中的 INT8 量化模块用于展示模型在推理阶段的权重量化与低精度计算流程。当前实现采用训练后量化（Post-Training Quantization, PTQ）方式：模型先使用 FP32 完成训练，保存 FP32 权重文件；随后将训练好的权重量化为 INT8，并在推理阶段使用 INT8 Linear 计算路径完成前向传播对比。

需要注意的是，本模块不是 INT8 训练，也不是完整的全算子 INT8 推理框架。目前已经实现并验证的是 Linear/GEMM 场景下的 INT8 计算路径，即 `int8 x int8 -> int32` 累加，再反量化回 FP32 输出。该路径适用于 MNIST MLP、分类头以及 Transformer 中的全连接层；Conv2d、Softmax、LayerNorm 等算子暂未实现原生 INT8 kernel。

## 2. 整体流程

当前 MNIST INT8 实验流程如下：

```text
FP32 训练 MNIST MLP
        ↓
保存 FP32 权重 my_mlp.npz
        ↓
对 FP32 权重做 INT8 对称量化
        ↓
得到 INT8 权重 mnist_mlp_weights_int8.npz
        ↓
推理时将输入激活动态量化为 INT8
        ↓
使用 INT8 Linear 路径计算：
int8 activation × int8 weight -> int32 accumulator
        ↓
乘以 scale 反量化为 FP32 输出
        ↓
与 FP32 推理结果比较准确率、预测一致率和输出误差
```

因此，报告中可以将该模块概括为：

> 本项目采用训练后量化方式，将 FP32 训练得到的 MNIST MLP 权重量化为 INT8，并实现 INT8 Linear 推理路径。在推理阶段，输入激活和权重以 INT8 形式参与矩阵乘法，中间结果使用 INT32 累加，最后再根据量化尺度反量化得到浮点输出，用于与 FP32 模型进行准确率和误差对比。

## 3. 量化方法

### 3.1 对称 INT8 量化

项目采用 per-tensor symmetric INT8 量化。对于一个浮点数组 `x`，先计算其最大绝对值：

```text
max_abs = max(abs(x))
```

然后计算 scale：

```text
scale = max_abs / 127
```

再将浮点值映射到 INT8：

```text
x_int8 = round(x_fp32 / scale)
x_int8 = clip(x_int8, -127, 127)
```

反量化公式为：

```text
x_dequant = x_int8 * scale
```

对应代码位置：

- `quantize_array_int8()`：`hytorch/quantization.py`
- `dequantize_array_int8()`：`hytorch/quantization.py`
- `quantize_npz_weights()`：将 `.npz` 权重文件中的浮点权重转换为 INT8 权重和 scale。

### 3.2 INT8 Linear 计算公式

对于 Linear 层：

```text
y = x @ W + b
```

INT8 推理路径如下：

```text
x_int8 = round(x_fp32 / x_scale)
W_int8 = round(W_fp32 / W_scale)
acc_int32 = x_int8 @ W_int8
y_fp32 = acc_int32 * x_scale * W_scale + b
```

其中：

- `x_int8`：动态量化后的输入激活；
- `W_int8`：提前量化并保存的 INT8 权重；
- `acc_int32`：INT8 乘法后的 INT32 累加结果；
- `x_scale` 和 `W_scale`：输入和权重的量化尺度；
- `b`：bias，目前以反量化后的浮点形式参与加法。

对应核心代码位置：

- `quantized_linear_int8()`：`hytorch/quantization.py`

该函数明确执行：

```text
int8 activation × int8 weight -> int32 accumulator
```

因此它不是单纯的 INT8 权重存储，而是已经包含真实的 INT8 Linear 计算路径。

## 4. MNIST MLP 实验设置

实验使用项目中已有的 MNIST MLP 权重文件：

```text
test_cnn/my_mlp.npz
```

模型结构为：

```text
输入层：784
隐藏层：1000
输出层：10
激活函数：sigmoid
```

权重文件中的参数包括：

```text
l0/W: 784 × 1000
l0/b: 1000
l1/W: 1000 × 10
l1/b: 10
```

前向传播结构为：

```text
x -> Linear(784, 1000) -> sigmoid -> Linear(1000, 10) -> logits
```

实验脚本位置：

```text
examples/mnist_int8_linear_demo.py
```

其中：

- `forward_mnist_mlp_fp32()`：执行 FP32 MLP 前向传播；
- `forward_mnist_mlp_int8()`：执行 INT8 Linear 前向传播；
- `run_mnist_int8_linear_demo()`：读取 MNIST 测试集，运行 FP32/INT8 对比实验并导出 JSON 结果。

运行命令：

```bash
python examples/mnist_int8_linear_demo.py --limit 10000
```

输出文件：

```text
outputs/ppt_figures/int8_quantization/mnist_int8_linear/mnist_int8_linear_results.json
outputs/ppt_figures/int8_quantization/mnist_int8_linear/mnist_mlp_weights_int8.npz
```

## 5. 实验结果

本实验在 MNIST 测试集 10000 张图片上进行对比，结果如下。

### 5.1 权重文件大小对比

| 模型权重 | 文件大小（bytes） | 说明 |
|---|---:|---|
| FP32 权重 | 5,883,591 | 原始 MNIST MLP 权重文件 |
| INT8 权重 | 664,674 | 量化后的 INT8 权重文件 |

INT8 权重文件大小约为 FP32 权重文件的：

```text
0.11297
```

即约为原来的 `11.30%`，文件大小减少约 `88.70%`。

### 5.2 准确率与预测一致性

| 指标 | FP32 | INT8 Linear |
|---|---:|---:|
| MNIST 测试集准确率 | 92.22% | 92.22% |

FP32 与 INT8 Linear 的预测一致率为：

```text
99.91%
```

这说明在当前 MNIST MLP 上，INT8 Linear 推理路径基本保持了 FP32 模型的分类结果。

### 5.3 输出误差

| 指标 | 数值 |
|---|---:|
| 输出最大绝对误差 | 0.073596 |
| 输出平均绝对误差 | 0.014486 |

该误差来自 FP32 logits 与 INT8 Linear logits 的逐元素绝对差。实验结果表明，INT8 量化会带来一定数值误差，但在该 MNIST MLP 上没有造成明显准确率下降。

### 5.4 INT8 计算路径记录

实验脚本记录了两层 Linear 的实际计算类型：

| 层 | 输入 dtype | 权重 dtype | 累加器 dtype | 累加器形状 |
|---|---|---|---|---|
| Linear 0 | int8 | int8 | int32 | 10000 × 1000 |
| Linear 1 | int8 | int8 | int32 | 10000 × 10 |

这可以作为“已经执行 INT8 Linear 计算路径”的证据。

### 5.5 运行时间说明

实验结果中还记录了 FP32 与 INT8 Linear 的运行时间：

| 路径 | 时间 |
|---|---:|
| FP32 forward | 0.0602 s |
| INT8 Linear forward | 2.7476 s |

需要注意，当前 INT8 Linear 是基于 Python/NumPy 实现的演示路径，主要用于证明计算流程、误差和准确率，而不是优化后的高性能 C/AVX kernel。因此，当前 INT8 路径速度慢于 FP32 是正常现象，不能将其描述为已经实现 INT8 加速。

报告中建议这样表述：

> 当前 INT8 Linear 实现侧重验证低精度推理流程和数值一致性，尚未进行底层 C/AVX kernel 优化，因此实验中的运行时间不代表最终优化后的 INT8 推理性能。

## 6. 与原有 INT8 权重存储量化的区别

原先项目已经支持 INT8 权重存储量化，即：

```text
FP32 权重 -> INT8 权重 + scale
```

Serving 加载量化权重时，会将 INT8 权重反量化回 FP32，再复用原有 FP32 算子推理。这种方式可以展示模型文件压缩效果，但还不能说明推理计算本身使用了 INT8 乘加。

本次新增的 INT8 Linear 路径进一步实现：

```text
输入激活 int8
权重 int8
矩阵乘法 int8 × int8
中间结果 int32 accumulator
输出反量化为 fp32
```

因此，当前项目中应区分两种能力：

| 能力 | 是否实现 | 说明 |
|---|---|---|
| INT8 权重存储量化 | 已实现 | 可压缩权重文件，并生成误差报告 |
| INT8 Linear/GEMM 推理路径 | 已实现 | 用于 MLP/Linear 层，执行 int8 × int8 -> int32 |
| INT8 Conv2d kernel | 暂未实现 | CNN 卷积层尚未覆盖 |
| INT8 训练 | 暂未实现 | 当前训练仍为 FP32 |
| C/AVX 优化 INT8 kernel | 暂未实现 | 当前为 NumPy/Python 演示路径 |

## 7. 报告可直接使用的文字

### 7.1 简短版

本项目在 MNIST MLP 上实现了训练后 INT8 量化实验。模型首先使用 FP32 完成训练并保存权重，随后将权重量化为 INT8，并在推理阶段使用 INT8 Linear 计算路径完成前向传播。该路径将输入激活和权重映射为 INT8，中间矩阵乘法采用 INT32 累加，最后再通过 scale 反量化得到浮点输出。实验表明，INT8 权重文件大小由 5,883,591 bytes 降至 664,674 bytes，约减少 88.70%；在 10000 张 MNIST 测试样本上，FP32 与 INT8 Linear 的准确率均为 92.22%，预测一致率达到 99.91%。

### 7.2 详细版

为了验证低精度推理在本框架中的可行性，我们在 HyTorch 中实现了 INT8 Linear 推理路径。该方法属于训练后量化，即模型训练阶段仍采用 FP32，以保证训练稳定性；训练完成后，对保存的 FP32 权重进行对称 INT8 量化，得到 INT8 权重和对应的 scale。在推理阶段，输入激活动态量化为 INT8，与 INT8 权重进行矩阵乘法，乘加结果使用 INT32 累加，随后再乘以输入 scale 与权重 scale，恢复到 FP32 输出域。该实现覆盖了 MLP 中的全连接层，适合用于 MNIST MLP、分类头以及 Transformer 中的 Linear 层。

在 MNIST 实验中，我们使用已有的 `784 -> 1000 -> 10` MLP 权重进行对比。结果显示，INT8 权重文件大小仅为 FP32 权重文件的 11.30%，文件大小减少约 88.70%。在完整 MNIST 测试集 10000 张图片上，FP32 模型准确率为 92.22%，INT8 Linear 推理准确率同样为 92.22%，两者预测一致率为 99.91%。输出误差方面，最大绝对误差为 0.073596，平均绝对误差为 0.014486。实验说明，在该 MLP 模型上，INT8 Linear 推理能够显著降低权重存储开销，同时基本保持 FP32 模型的预测效果。

需要说明的是，当前 INT8 Linear 主要用于验证计算路径和量化误差，尚未实现底层 C/AVX 优化，因此运行速度不能代表最终部署性能。同时，本项目当前仅覆盖 Linear/GEMM 场景，尚未实现 INT8 Conv2d、LayerNorm、Softmax 等算子的原生低精度 kernel。

## 8. PPT 展示建议

建议该部分 PPT 分成 2 到 3 页：

### 第 1 页：INT8 量化流程

展示流程图：

```text
FP32 训练 -> 保存 FP32 权重 -> INT8 量化 -> INT8 Linear 推理 -> 与 FP32 对比
```

配文：

```text
采用训练后量化（PTQ），训练阶段保持 FP32，推理阶段使用 INT8 Linear 计算路径。
```

### 第 2 页：权重大小对比

展示柱状图或表格：

| 权重类型 | 文件大小 |
|---|---:|
| FP32 | 5,883,591 bytes |
| INT8 | 664,674 bytes |

结论：

```text
INT8 权重约为 FP32 的 11.30%，模型权重文件减少约 88.70%。
```

### 第 3 页：准确率与误差对比

展示表格：

| 指标 | 数值 |
|---|---:|
| FP32 accuracy | 92.22% |
| INT8 Linear accuracy | 92.22% |
| 预测一致率 | 99.91% |
| 最大绝对误差 | 0.073596 |
| 平均绝对误差 | 0.014486 |

底部必须加说明：

```text
当前实现的是 INT8 Linear/GEMM 推理路径；Conv2d 和 C/AVX 优化 INT8 kernel 尚未实现。
```

## 9. 答辩问答准备

### 问：你们是不是用 INT8 训练模型？

答：不是。当前采用训练后量化，训练阶段使用 FP32，训练完成后再将权重量化为 INT8，INT8 主要用于推理阶段。

### 问：这是不是只把权重存成 INT8？

答：不完全是。项目原先支持 INT8 权重存储量化；本次进一步实现了 INT8 Linear 推理路径，输入和权重以 INT8 参与矩阵乘法，中间结果使用 INT32 累加。因此在 Linear 层上已经不是单纯存储量化。

### 问：为什么 INT8 推理时间反而更慢？

答：当前实现是 Python/NumPy 演示路径，用于验证 INT8 计算流程和输出误差，没有做 C/AVX kernel 优化。真实部署中的 INT8 加速通常依赖底层高度优化的矩阵乘内核。

### 问：当前 INT8 算子能覆盖哪些模型？

答：当前覆盖 Linear/GEMM 场景，可用于 MLP、分类头、Transformer 中的 Q/K/V 投影和 FFN 等全连接层。卷积层 Conv2d 暂未覆盖。

### 问：量化后准确率有没有下降？

答：在当前 MNIST MLP 实验中没有明显下降。FP32 与 INT8 Linear 在 10000 张 MNIST 测试样本上的准确率均为 92.22%，预测一致率为 99.91%。

## 10. 可以放在报告中的结论

本项目实现了面向 MNIST MLP 的 INT8 Linear 推理实验。实验采用训练后量化方式，在保持 FP32 训练流程不变的基础上，将训练完成的权重转换为 INT8，并在推理阶段执行 `int8 x int8 -> int32` 的 Linear 计算。结果表明，INT8 权重能够显著降低模型文件大小，同时在 MNIST 测试集上保持与 FP32 模型几乎一致的分类效果。该实验验证了 HyTorch 框架中低精度推理路径的可行性，也为后续扩展到 Conv2d、Transformer Linear 层以及底层优化 kernel 提供了基础。
