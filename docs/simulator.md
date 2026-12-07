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
