# 数据增强与 INT8 量化完善说明

本文档说明本次补齐的两项任务：

1. 数据处理模块：颜色抖动、MixUp、CutMix。
2. 模型推理与 INT8 量化：量化误差报告与 Serving 量化推理链路。

## 1. 数据处理模块完善

任务书要求数据处理模块包含：

```text
数据增强、随机裁剪、旋转、颜色抖动、MixUp 和 CutMix 算法
```

项目原来已经在 `hytorch/transforms.py` 中具备：

- `RandomCrop`
- `RandomRotate90`
- `RandomHorizontalFlip`
- `RandomVerticalFlip`
- `RandomBrightness`
- `RandomContrast`
- `RandomGaussianNoise`
- `RandomErasing`

本次进一步补齐：

| 功能 | 实现文件 | 说明 |
| --- | --- | --- |
| 颜色抖动 | `hytorch/transforms.py` | 新增 `ColorJitter`，支持 brightness、contrast、saturation |
| MixUp | `hytorch/augmentations.py` | 新增 batch 级 `MixUp` |
| CutMix | `hytorch/augmentations.py` | 新增 batch 级 `CutMix`，默认支持 NCHW 图像 batch |
| One-hot 标签转换 | `hytorch/augmentations.py` | 新增 `one_hot()`，将整数标签转换为 soft label |
| Soft-label loss | `hytorch/functions.py` | 新增 `softmax_cross_entropy_soft_label()` |

## 2. ColorJitter 使用方式

```python
from hytorch.transforms import Compose, ToArray, Normalize, ColorJitter

transform_train = Compose([
    ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    ToArray(),
    Normalize(0.0, 255.0),
])
```

`ColorJitter` 支持 PIL 图像和 NumPy 图像，参数含义：

| 参数 | 说明 |
| --- | --- |
| `brightness` | 亮度抖动 |
| `contrast` | 对比度抖动 |
| `saturation` | 饱和度抖动 |

标量参数 `0.2` 表示随机采样 `[0.8, 1.2]` 之间的增强系数。

## 3. MixUp 使用方式

```python
import hytorch.functions as F
from hytorch.augmentations import MixUp
from hytorch.training import Trainer

mixup = MixUp(alpha=0.4, num_classes=10)

trainer = Trainer(
    model=model,
    optimizer=optimizer,
    loss_fn=F.softmax_cross_entropy_soft_label,
    metrics=metrics,
    recorder=recorder,
    batch_augment=mixup,
)
```

MixUp 会将一个 batch 内的图像和标签进行线性混合：

```text
x_mix = lambda * x_i + (1 - lambda) * x_j
y_mix = lambda * y_i + (1 - lambda) * y_j
```

由于标签会变成 soft label，因此需要使用：

```python
F.softmax_cross_entropy_soft_label
```

而不是普通整数标签交叉熵。

## 4. CutMix 使用方式

```python
import hytorch.functions as F
from hytorch.augmentations import CutMix

cutmix = CutMix(alpha=1.0, num_classes=10)

trainer = Trainer(
    model=model,
    optimizer=optimizer,
    loss_fn=F.softmax_cross_entropy_soft_label,
    batch_augment=cutmix,
)
```

CutMix 会在图像 batch 中随机选取一个区域，将另一张图像的对应区域贴入当前图像，并根据替换区域面积调整标签混合比例。

默认输入格式为：

```text
NCHW: batch, channel, height, width
```

如果使用 NHWC，可以设置：

```python
CutMix(alpha=1.0, num_classes=10, channel_axis=-1)
```

## 5. INT8 量化完善

项目原来已经具备：

- `hytorch/quantization.py`
- `examples/create_int8_quantized_weights.py`
- `serving/server.py --quantized`
- `serving/predictor.py` 中的量化权重加载逻辑

本次进一步补齐量化误差报告：

| 功能 | 实现文件 | 说明 |
| --- | --- | --- |
| 权重量化 | `hytorch/quantization.py` | `quantize_npz_weights()` |
| 反量化加载 | `hytorch/quantization.py` | `load_quantized_npz_weights()` |
| 误差报告 | `hytorch/quantization.py` | 新增 `quantization_report()` |
| CLI 输出报告 | `examples/create_int8_quantized_weights.py` | 继续输出压缩率、误差等 JSON |

量化报告现在包含：

- `original_bytes`
- `quantized_bytes`
- `compression_ratio`
- `max_abs_error`
- `mean_abs_error`
- 每个 tensor 的 dtype、shape、scale、最大误差、平均误差

## 6. INT8 量化使用方式

生成 INT8 权重：

```bash
python examples/create_int8_quantized_weights.py \
  --input weights.npz \
  --output weights_int8.npz
```

使用量化权重启动 Serving：

```bash
python serving/server.py \
  --model_json model.json \
  --model_npz weights_int8.npz \
  --quantized \
  --host 127.0.0.1 \
  --port 8000
```

访问：

```text
http://127.0.0.1:8000/demo
```

或调用：

```text
POST http://127.0.0.1:8000/predict
```

## 7. 当前边界说明

需要在报告里如实说明：

```text
当前 INT8 量化属于权重存储量化。权重文件以 int8 和 scale 保存，
Serving 加载时会反量化回 float32，再复用现有 HyTorch 算子执行推理。
该实现能够展示 FP32 到 INT8 的量化流程、文件压缩率和误差评估，
但还不是原生 INT8 GEMM 或 INT8 Conv kernel。
```

## 8. 测试验证

新增和更新测试：

```text
tests/test_augmentations.py
tests/test_quantization.py
```

覆盖内容：

- `one_hot()` 标签转换。
- `MixUp` batch 混合和 soft label 输出。
- `CutMix` 区域替换和标签比例调整。
- `softmax_cross_entropy_soft_label()` 数值正确性。
- `ColorJitter` 能改变颜色值。
- INT8 量化报告包含最大误差、平均误差和逐 tensor 统计。
- 量化权重仍可通过 Serving Predictor 推理。

验证命令：

```bash
python -m pytest tests/test_augmentations.py tests/test_quantization.py -q
```

当前验证结果：

```text
9 passed
```

## 9. 报告可写表述

```text
在数据处理模块中，项目已经支持随机裁剪、旋转、翻转、颜色抖动以及 batch 级 MixUp/CutMix 增强。ColorJitter 支持亮度、对比度和饱和度扰动；MixUp 和 CutMix 会将整数标签转换为 soft label，并配合 softmax_cross_entropy_soft_label 完成训练。这样可以增强训练数据多样性，提高模型对图像扰动和局部遮挡的鲁棒性。

在模型推理与量化模块中，项目实现了从 FP32 权重到 INT8 权重文件的量化流程，并支持在 Serving 中通过 --quantized 参数加载量化权重。量化模块能够输出原始字节数、量化后字节数、压缩率、最大绝对误差和平均绝对误差等指标，从而使模型压缩效果和量化误差可被量化评估。当前实现属于权重存储量化，推理时反量化回 float32 复用已有算子，为后续实现原生 INT8 推理 kernel 提供基础。
```

