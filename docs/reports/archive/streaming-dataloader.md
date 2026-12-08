# HyTorch 异步 DataLoader 的 Udacity 流式训练

在 RTX 4070 Laptop GPU 上，以两层手写 split-K 版为基线，仅切换输入路径。四对完整三轮训练的配对加速比中位数为 **9.502 倍**，范围 8.960–9.840，新版在 4/4 对更快。进程启动到写盘退出的配对加速比中位数为 6.556 倍。

## 逐轮读 JPEG 的完整训练

两侧使用同一个公开 DataLoader、四个工作线程、批长 4 和同一训练程序。每轮读取 6,330 张训练图和 1,608 张验证图，末个训练批有 2 张，时间切分中间留出 98 张。每次三轮共 4,749 次 SGD 更新。图片都从 WSL 原生文件系统逐轮读取。操作系统可以复用文件页，应用不跨轮缓存图片。

| 对次 | 次序 | 旧版训练＋验证（秒） | 新版训练＋验证（秒） | 加速比 | 旧版进程（秒） | 新版进程（秒） |
|---|---|---:|---:|---:|---:|---:|
| 1 | 旧、新 | 264.58 | 29.53 | 8.960 | 283.90 | 45.64 |
| 2 | 新、旧 | 261.61 | 27.66 | 9.457 | 276.91 | 42.85 |
| 3 | 旧、新 | 264.11 | 26.84 | 9.840 | 278.96 | 39.78 |
| 4 | 新、旧 | 254.56 | 26.67 | 9.546 | 268.38 | 40.36 |

## PyTorch 与数值结果

PyTorch 2.4.1+cu118 也用这两个输入入口，旧版 264.74 秒，新版 31.29 秒，各一次。进程全程分别为 305.29 秒和 78.95 秒。PyTorch 使用 FP32、确定性 cuDNN 和 CUDA Graph，关闭 TF32、autotune 和 torch.compile。两框架使用相同数据顺序、模型初值、优化器和学习率 0.001。

逐一核对数据集的 8,036 张中心相机图、标签和全部 256 个像素灰度值。新旧路径产生的 FP32 模型输入逐元素相同。三轮中，同一框架新旧路径的每步损失、全部验证预测和最终权重逐元素相同。HyTorch 的末轮 MSE / MAE 为 0.01706023 / 0.08053665，PyTorch 为 0.01706400 / 0.08055923。单一随机种子为 42。

## 分段计时与改动

从真实训练顺序取 2,048 张图，按每批 4 张和 4 个线程调用 DataLoader。为区分磁盘访问与延迟 JPEG 解码，分段诊断先将文件读入内存，再由 Pillow 解码。下表为工作线程累计时间，可相互重叠。

| 阶段 | 工作线程时间（秒） |
|---|---:|
| 打开和读取文件 | 18.06 |
| JPEG 解析、解码为 RGB | 11.41 |
| 裁剪 | 1.46 |
| 双线性缩放 | 9.57 |
| 转数组、归一化和 CHW 排列 | 9.94 |

这次分段诊断的总墙钟为 13.61 秒。正式训练沿程序原有读图路径单独计时。

DataLoader 支持数据集通过 get_batch(indices) 填充整批，batch_transform 在消费者所选的设备上执行。Udacity 的每个工作线程调用已有的 TurboJPEG 解码器、定点双线性缩放代码，直接写出整批连续 uint8 CHW。消费者上传后用一个 CUDA C 元素核生成 FP32。图像载荷从每个完整批 633,600 字节降到 158,400 字节，标签仍为 16 字节。卷积、反向及 SGD 使用上轮交付的实现。

## 输入路径对照

固定 1,024 张真实图片、四线程、相同顺序，每种组合四次，轮换先后位置，统计包含解码、组批、上传与同步的墙钟中位数。该项单独运行，不执行模型。

| 解码与组批 | 主机生成 FP32 后上传（秒） | 上传 uint8 后由 CUDA 归一化（秒） |
|---|---:|---:|
| 逐图 Pillow | 9.978 | 8.304 |
| 整批原生解码 | 1.014 | 0.765 |

保持 FP32 上传时，从逐图 Pillow 切到整批原生解码让输入耗时降低 89.8%。在整批原生解码上，再将上传改为 uint8、在 GPU 归一化，输入耗时继续降低 24.5%。前一步合并了读图、解码、缩放与组批的多处变化。两项比例的基线不同。

另外对两侧各跑一轮完整训练与验证，对 DataLoader 消费者的两次上传调用计时。表内为训练阶段，包含 1,583 批。CUDA 流窗口也会包含主机提交间隙，各列时间可重叠，插桩的运行独立于正式 A/B。

| 输入路径 | 图像与标签字节 | 上传主机时间（秒） | 两次上传的流窗口（秒） | 主线程取批（秒） |
|---|---:|---:|---:|---:|
| 旧版 | 1,002,697,320 | 20.02 | 19.48 | 46.87 |
| 新版 | 250,693,320 | 3.97 | 3.74 | 5.66 |

## 逐轮读图的 30 轮验证

新版通过 HyTorch DataLoader 逐轮读图完成 47,490 次更新，训练加验证共 270.12 秒，进程全程 282.31 秒。第 30 轮 MSE 为 0.01125660，MAE 为 0.07500034。30 轮的逐步损失、逐图验证预测和最终参数已与上轮同种子、相同计算后端的显存驻留实验逐元素核对。

本地 CUDA 回归共 421 项，419 项通过，2 项跳过，0 项失败。

## 复现

在包内 source 目录构建 CUDA 后端与已有的原生解码器。复现实验使用 WSL Ubuntu 20.04、CUDA Runtime 11.8、nvcc 11.6、CuPy 13.3 和本机 RTX 4070 Laptop。令 DATA 指向 driving_log.csv，相邻 IMG 目录含原图。旧版使用相同命令并去掉 --native-stream。PyTorch 对照使用 --framework torch。每次选择新的输出目录。

```bash
export CUPY_TF32=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export NVCC_APPEND_FLAGS=-D__grid_constant__=
python scripts/build_cuda.py --arch 86
python scripts/build_udacity_decoder.py  # 需要 libturbojpeg 的头文件与库
python benchmarks/train_udacity.py --csv "$DATA" --output ../my-run --epochs 3 --batch 4 --graph --training-kernels --backward-gemm splitk2 --loader-workers 4 --native-stream
python ../experiment/evaluate.py ../results "$DATA"
```

在训练代码中也可以直接使用框架入口。这个原生解码器面向该数据集的 320×160 JPEG。以下代码中的 dataset 是 UdacityDataset，indices 是所需顺序的 NumPy 索引数组。

```python
from hytorch import DataLoader
from donkeycar_hy.native_udacity import FrameDecoder, NativeFrameBatches, normalize_batch

frames = NativeFrameBatches(dataset, indices, FrameDecoder(1))
loader = DataLoader(frames, 4, shuffle=False, gpu=True, num_workers=4, batch_transform=normalize_batch)
for images, steering in loader:
    train_step(images, steering)
```
