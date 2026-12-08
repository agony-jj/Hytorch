# Udacity Unity 小车模拟器

使用 jm12138/car-behavioral-cloning-paddle 中链接的 Windows 64 位 Udacity Unity 模拟器。原仓库提供 Paddle 模型和 drive.py，HyTorch 服务遵循相同的 Socket.IO telemetry/steer 协议。

- [参考仓库与模拟器下载入口](https://github.com/jm12138/car-behavioral-cloning-paddle)
- [Windows 64 位模拟器](https://d17h27t6h515a5.cloudfront.net/topher/2016/November/5831f3a4_simulator-windows-64/simulator-windows-64.zip)

## 安装与运行

将 Windows 模拟器解压到本地目录，在已有 CUDA 环境安装服务依赖。Unity 2016 客户端采用 Engine.IO 3，服务依赖固定 Socket.IO 4 与 Engine.IO 3。

```bash
python -m pip install -r donkeycar_hy/requirements-simulator.txt
python -m donkeycar_hy.drive_simulator --weights runs/resnet-native/final_weights.npz
```

服务默认使用本仓库的手写 GPU FP32 后端，监听 4567 端口。Windows 模拟器启动后选择 Autonomous Mode、第一条赛道。服务打印 Simulator connected，并针对每张图返回转向与油门。在 WSL2 中运行服务时，Windows 通过 localhost 转发访问该端口。

测试历史 DonkeyNet 权重可指定模型。

```bash
python -m donkeycar_hy.drive_simulator --architecture donkey --weights runs/donkey/final_weights.npz
```

可通过 --speed 调整目标速度，默认 10，速度单位采用模拟器 telemetry。输入按本次训练保持 RGB、顶部裁去 40 行、Pillow 双线性缩放到 200×66、归一化到 [-1,1]。

参考 Paddle 预训练模型使用顶部裁 60 行、底部裁 25 行及 YUV。因此该模型应使用原仓库的 drive.py 和相应预处理。两套参数需要各自的架构与输入处理。

## 验证范围

保存权重后先运行独立测试集回放，再使用 telemetry 图像检查请求、推理和 steer 返回。离线 MSE 描述固定数据上的转向回归误差。模拟器中的完整连续绕行还取决于轨迹偏移、纠偏样本和闭环稳定性，需要在运行记录中注明实测情况。

2026-12-08 在本机 Windows / WSL2 完成安装。Unity 5.4.2f2 程序启动并加载脚本程序集，Direct3D 11 识别到 RTX 4070，Windows localhost 访问模型服务返回 HTTP 200。三张真实测试图通过 telemetry 请求得到 steer 返回，与三十轮保存的离线预测最大绝对差为 0，单次请求约 154–203 ms。原始 [协议记录](reports/resnet50-udacity/simulator-protocol-check.json) 随结果提供。该验证覆盖服务加载和请求响应，连续完整绕行仍待实测。

本机入口位于 `%USERPROFILE%\Documents\Codex\UdacitySimulator`。依次打开 Start-HyTorch.cmd 和 Start-Simulator.cmd。如出现分辨率窗口，先选择窗口模式并点击 Play，再进入 Autonomous Mode 和第一条赛道。

同时安装了独立 CPU Paddle 2.6.2 参考环境，Start-Paddle-Reference.cmd 载入原仓库 model_paddle_test1.pdparams。该服务也已通过三张真实图片的请求响应验证。为适配 Python 3.10 / Paddle 2.6.2，本机 drive_local.py 在推理前将 NumPy 输入转为 Tensor，并将服务绑定到 localhost。切换模型时先在原服务窗口按 Ctrl+C，两种服务共用 4567 端口。

本次训练最终权重可从 [GitHub Release](https://github.com/i025/Hytorch-udacity-cuda/releases/tag/rtx4070-udacity-resnet50-20261208) 下载。默认桌面入口采用本次 HyTorch ResNet-50，参考入口单独标记为 Paddle。
