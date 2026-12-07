# CUDA 实验报告索引

## 当前交付

最新通用手写实现默认启用 GPU FP32，覆盖普通稠密卷积、反传、BatchNorm 与支持捕获的完整 SGD 步。构建与运行命令见 [使用说明](../cuda_usage.md)。

本次 ResNet-50 三十轮完整结果、对照表、学习曲线和原始测量见 [完整训练报告](resnet50-udacity/README.md) 与 [PDF](resnet50-udacity/resnet50-udacity-report.pdf)。读者可从 summary.json、timing.json、epochs.csv 和测试集逐图预测复算结果。

## 历史 RTX 4070 记录

| 阶段 | 报告 | 实验范围 |
| --- | --- | --- |
| Monitor 定位与优化 | [PDF](archive/monitor-optimization.pdf) | 监控观察、局部复测与端到端验收 |
| Udacity 三方对照与讲稿 | [PDF](archive/udacity-three-frameworks.pdf) | 框架 DataLoader 下 DonkeyNet、CuPy 和 PyTorch 对照 |
| 手写反向 GEMM | [报告](archive/handwritten-backward-gemm.md) | cuBLAS 反向与手写反向的梯度、精度和速度 |
| split-K | [报告](archive/split-k.md) | 第一层权重梯度归约及三十轮验证 |
| 第二层权重梯度 | [报告](archive/second-layer-dweight.md) | 前两层优化、完整 SGD 步与训练验证 |
| 流式 DataLoader | [报告](archive/streaming-dataloader.md) | 读图、上传、流同步与框架数据入口 |

历史报告按原始文字保留。它们的绝对路径和压缩包链接对应当时工作目录，当前仓库的交付文件以此索引为准。

早期 239.80 秒降到 8.07 秒的结果包含预解码与缓存，属于整条实验流水线。后续三方对照改为同一 HyTorch DataLoader。早期全连接和部分反传借助过 cuBLAS，后续阶段显式换成手写 GEMM 并重新验证。阅读阶段间数字时需要同时核对批大小、输入是否驻留、数据划分、轮数及计时范围。

第二层权重梯度阶段的三十轮验证 MSE 为 cuBLAS 反向 0.01126871、仅第一层优化 0.01126670、前两层优化 0.01125660。该组对应当时 DonkeyNet 的设置。ResNet-50 使用独立的完整训练协议，详细指标以本次结果为准。

## A100 历史记录

[A100 实验索引](../实验结果索引.md) 保留服务器阶段的硬件、配置、失败记录及结果目录。A100 与 RTX 4070 的数值需要结合各自实验设置阅读。当前可读的服务器报告及数据以仓库实际跟踪文件为准。
