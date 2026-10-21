# gRPC 服务化部署演示任务说明

这份说明给负责 gRPC 服务化部署模块的同学使用。目标是让同学能够完成代码演示、录屏素材、PPT 展示和答辩说明。

## 1. 任务目标

本任务要展示的是：

> HyTorch 模型已经可以被封装成 gRPC 推理服务，客户端通过 protobuf 定义的接口发送输入，服务端调用模型完成推理，并返回预测结果。

这部分不是展示模型训练精度，也不是展示指标 Dashboard，而是展示“模型服务化调用能力”。

最终要完成 3 个东西：

1. 一段 gRPC 服务演示视频。
2. 2 到 3 页 PPT。
3. 一段报告/答辩说明文字。

## 2. 当前项目已经实现的内容

相关文件如下：

| 文件 | 作用 |
|---|---|
| `serving/proto/predict.proto` | gRPC 接口定义 |
| `serving/grpc_server.py` | gRPC 服务端 |
| `serving/grpc_client.py` | gRPC 客户端 |
| `serving/predictor.py` | 模型加载和推理封装 |
| `model.json` | 示例模型结构 |
| `weights.npz` | 示例模型权重 |
| `docs/grpc_serving_guide.md` | 工程使用说明 |
| `docs/grpc_ppt_documentation.md` | PPT 内容说明 |

当前 gRPC 服务包含 3 个 RPC 接口：

```proto
service HyTorchPredictor {
  rpc Ping(PingRequest) returns (PingResponse);
  rpc Health(HealthRequest) returns (HealthResponse);
  rpc Predict(PredictRequest) returns (PredictResponse);
}
```

接口含义：

| 接口 | 用途 |
|---|---|
| `Ping` | 检查服务是否能连通 |
| `Health` | 检查模型是否加载成功 |
| `Predict` | 发送输入并返回预测结果 |

## 3. 演示前准备

进入项目根目录：

```bash
cd /Users/MR/Downloads/hytorch_gpu_transformer/hytorch_gpu_transformer
```

确认项目里有以下文件：

```bash
ls model.json weights.npz serving/grpc_server.py serving/grpc_client.py serving/proto/predict.proto
```

当前 `model.json` 是一个 demo MLP，输入维度是 4。因此演示时输入必须是 4 个数字，例如：

```text
[0.1, 0.2, 0.3, 0.4]
```

如果输入数量不是 4，会触发输入校验错误，这可以作为错误示例展示。

## 4. 终端演示步骤

建议使用两个终端窗口：

```text
左侧终端：启动 gRPC Server
右侧终端：运行 gRPC Client
```

### 步骤 1：展示 proto 接口

先打开：

```text
serving/proto/predict.proto
```

展示这几行：

```proto
service HyTorchPredictor {
  rpc Ping(PingRequest) returns (PingResponse);
  rpc Health(HealthRequest) returns (HealthResponse);
  rpc Predict(PredictRequest) returns (PredictResponse);
}
```

讲解：

> 这里通过 protobuf 定义了 gRPC 服务接口，包括连通性检查、健康检查和模型预测接口。

### 步骤 2：启动服务端

在左侧终端运行：

```bash
python serving/grpc_server.py \
  --model_json model.json \
  --model_npz weights.npz \
  --host 127.0.0.1 \
  --port 50051
```

正常情况下会看到：

```text
HyTorch gRPC server listening on 127.0.0.1:50051
```

讲解：

> 服务端加载 HyTorch 模型，并监听 50051 端口，等待客户端通过 gRPC 发起请求。

如果想让同一局域网内其他电脑访问，可以把 host 改成：

```bash
--host 0.0.0.0
```

### 步骤 3：客户端发送预测请求

在右侧终端运行：

```bash
python serving/grpc_client.py \
  --target 127.0.0.1:50051 \
  --input "[0.1, 0.2, 0.3, 0.4]" \
  --request_id demo001
```

正常会返回类似：

```json
{
  "code": 0,
  "message": "ok",
  "request_id": "demo001",
  "prediction": [...],
  "label": 1,
  "time_ms": 0.123
}
```

说明字段：

| 字段 | 含义 |
|---|---|
| `code` | 状态码，0 表示成功 |
| `message` | 服务端返回信息 |
| `request_id` | 请求编号 |
| `prediction` | 模型输出向量 |
| `label` | 预测类别 |
| `time_ms` | 服务端推理耗时 |

讲解：

> 客户端通过 gRPC 发送输入向量，服务端接收请求后调用 Predictor 完成模型推理，并返回预测结果、预测类别和推理耗时。

### 步骤 4：更换输入再次请求

运行：

```bash
python serving/grpc_client.py \
  --target 127.0.0.1:50051 \
  --input "[0.8, 0.1, 0.3, 0.6]" \
  --request_id demo002
```

讲解：

> 客户端不需要知道模型内部结构，也不需要直接 import 模型代码，只需要按照接口传入数据即可获得预测结果。

### 步骤 5：展示错误输入校验

运行：

```bash
python serving/grpc_client.py \
  --target 127.0.0.1:50051 \
  --input "[0.1, 0.2]" \
  --request_id bad001
```

由于模型输入维度是 4，这里只传 2 个数字，服务端会返回错误信息。

讲解：

> 当输入维度不符合模型要求时，服务端会返回错误信息，说明 gRPC 服务中包含输入校验逻辑。

## 5. 如果要演示 INT8 量化模型

如果已经有量化权重文件，可以这样启动：

```bash
python serving/grpc_server.py \
  --model_json model.json \
  --model_npz weights_int8.npz \
  --quantized \
  --host 127.0.0.1 \
  --port 50051
```

讲解：

> gRPC 接口不关心服务端加载的是 FP32 权重还是 INT8 权重。客户端仍然使用同一个 Predict 接口，服务端内部可以替换不同模型或不同权重格式。

注意：

> gRPC 本身不提高模型精度，也不直接完成量化。它负责把已经训练或量化好的模型以服务接口暴露出去。

## 6. 视频录制建议

推荐视频长度：1 分钟到 1 分 30 秒。

视频画面建议：

```text
左侧：gRPC Server 终端
右侧：gRPC Client 终端
中间或开头：predict.proto 接口文件
```

视频顺序：

1. 展示 `predict.proto` 接口定义。
2. 左侧终端启动 `grpc_server.py`。
3. 右侧终端运行 `grpc_client.py` 发送一次正常请求。
4. 右侧终端换一个输入再发送一次请求。
5. 右侧终端发送错误输入，展示服务端校验。
6. 最后总结 gRPC 的作用。

视频标题建议：

> HyTorch gRPC 模型推理服务演示

## 7. 视频旁白稿

可以直接照着读：

> 本模块实现的是 HyTorch 模型的 gRPC 服务化部署。首先，我们通过 `predict.proto` 定义了 `Ping`、`Health` 和 `Predict` 三个接口，其中 `Predict` 是核心模型推理接口。
>
> 接着启动 gRPC Server，服务端加载模型结构和权重文件，并监听 50051 端口。客户端通过 gRPC 发送输入向量，服务端收到请求后调用 HyTorch Predictor 完成推理，并返回预测向量、预测类别和推理耗时。
>
> 可以看到，客户端不需要直接调用模型代码，只需要按照 protobuf 接口发送请求即可获得结果。当输入维度错误时，服务端也会返回错误信息。该模块说明 HyTorch 模型已经具备了远程服务化调用能力。

## 8. PPT 建议

建议做 2 到 3 页。

### 第 1 页：gRPC 服务化架构

标题：

> gRPC 服务化部署模块

图示：

```text
Client
  |
  | PredictRequest(input)
  v
gRPC Server
  |
  v
Predictor
  |
  v
HyTorch Model
  |
  v
PredictResponse(prediction, label, time_ms)
```

页面文字：

> 将 HyTorch 模型封装为独立 gRPC 推理服务，客户端通过 protobuf 定义的接口远程调用模型。

### 第 2 页：接口设计与返回结果

放 `predict.proto` 里的接口定义：

```proto
rpc Ping(PingRequest) returns (PingResponse);
rpc Health(HealthRequest) returns (HealthResponse);
rpc Predict(PredictRequest) returns (PredictResponse);
```

再放返回结果表：

| 返回字段 | 说明 |
|---|---|
| `prediction` | 模型输出向量 |
| `label` | 预测类别 |
| `time_ms` | 推理耗时 |
| `request_id` | 请求编号 |

### 第 3 页：运行演示

放两张截图：

1. 服务端启动截图。
2. 客户端返回预测结果截图。

总结文字：

> 该实验验证了客户端可以通过 gRPC 请求调用服务端模型，说明框架具备模型服务化部署能力。

## 9. 报告文字

可以直接放进报告：

> 在服务化部署模块中，本项目新增了基于 gRPC 的模型推理服务。服务端通过 `grpc_server.py` 加载 HyTorch 模型结构和权重文件，并复用 `Predictor` 完成模型推理。通信接口由 `predict.proto` 统一定义，包括 `Ping`、`Health` 和 `Predict` 三类 RPC 方法。客户端通过 `grpc_client.py` 构造 `PredictRequest`，向服务端发送输入向量，服务端返回包含预测向量、预测类别和推理耗时的 `PredictResponse`。该模块使 HyTorch 模型从本地函数调用扩展为远程服务调用，为后续跨语言调用、模型部署和系统集成提供了基础。

## 10. 答辩问答准备

### Q1：gRPC 模块是用来干什么的？

它用于把训练好的 HyTorch 模型封装成远程推理服务。客户端不需要直接调用模型代码，只需要通过 gRPC 接口发送输入，就能获得预测结果。

### Q2：gRPC 和 Flask 有什么区别？

Flask 使用 HTTP/JSON，适合浏览器页面和调试；gRPC 使用 protobuf，接口约束更强，更适合服务间通信和跨语言调用。本项目保留 Flask 用于可视化演示，新增 gRPC 用于满足任务书中的 gRPC 通信要求。

### Q3：为什么单机演示看起来和 Flask 差不多？

因为二者底层都调用同一个 Predictor，模型输出结果会类似。区别不在模型结果，而在通信协议：Flask 是 HTTP/JSON，gRPC 是 protobuf/RPC。

### Q4：gRPC 会提高模型准确率吗？

不会。gRPC 是部署和通信模块，不改变模型结构和权重。模型准确率由训练和量化决定。

### Q5：别人电脑怎么调用这个服务？

如果在同一局域网，服务端使用 `--host 0.0.0.0` 启动，然后客户端把 `--target` 改成服务端电脑的局域网 IP，例如：

```bash
python serving/grpc_client.py \
  --target 192.168.1.23:50051 \
  --input "[0.1, 0.2, 0.3, 0.4]"
```

如果不在同一局域网，需要云服务器、内网穿透工具，或者 Tailscale/ZeroTier 这类虚拟局域网。

### Q6：当前 gRPC 服务有什么限制？

当前实现主要用于教学演示，使用明文 gRPC，没有 TLS 和鉴权。如果部署到公网环境，需要进一步增加身份认证、访问控制和加密通信。

## 11. 完成检查清单

负责同学完成前请逐项检查：

| 检查项 | 是否完成 |
|---|---|
| 能打开 `serving/proto/predict.proto` 并说明接口作用 |  |
| 能启动 `serving/grpc_server.py` |  |
| 能运行 `serving/grpc_client.py` 并获得预测结果 |  |
| 能解释 `prediction`、`label`、`time_ms` 字段 |  |
| 能展示错误输入返回错误信息 |  |
| PPT 中说明了 gRPC 和 Flask 的区别 |  |
| PPT 中说明了 gRPC 的应用场景 |  |
| 视频中出现了服务端和客户端两个终端 |  |
| 报告中没有把 gRPC 说成提升准确率的方法 |  |

## 12. 最终总结句

答辩最后可以这样说：

> 通过 gRPC 服务化部署模块，HyTorch 模型从本地脚本调用扩展为远程服务调用。客户端通过 protobuf 定义的标准接口发送请求，服务端完成模型推理并返回结果，说明框架已经具备基本的模型服务化部署能力。

