# gRPC 服务化部署模块 PPT 文档

这份文档给负责 PPT 的同学使用，重点说明“我们做了什么功能、怎么演示、有什么用、答辩怎么讲”。这部分不要写成模型精度实验页，而应该写成工程部署能力展示页。

## 1. 一句话总结

本项目在原有 HyTorch 模型推理能力基础上，新增了基于 gRPC 的服务化部署模块。训练或量化后的模型可以被封装为独立推理服务，客户端通过 gRPC 接口发送输入数据，服务端完成模型推理并返回预测结果、预测类别和推理耗时。

可以直接放在 PPT 上：

> 本模块实现了 HyTorch 模型的 gRPC 服务化调用能力，使模型不再只能在本地脚本中运行，而是可以通过标准远程接口被外部程序调用。

## 2. 这部分展示的核心点

这一页老师主要想看到：

1. 项目确实实现了 gRPC 通信，而不是只写了普通 HTTP serving。
2. 模型推理逻辑已经被封装成服务端，可以被客户端远程调用。
3. 输入、输出接口是明确的，例如 `PredictRequest` 和 `PredictResponse`。
4. 服务端返回的不只是类别，还包括预测向量、请求编号和耗时，说明它是一个完整推理服务。
5. gRPC 服务可以复用 FP32 模型，也可以加载量化后的 INT8 权重。

## 3. 建议 PPT 结构

建议做 3 页，如果篇幅紧张也可以压缩成 2 页。

### 第 1 页：模块定位

标题建议：

> 服务化部署模块：基于 gRPC 的模型推理服务

页面内容：

| 问题 | 我们的实现 |
|---|---|
| 模型只能在本地脚本运行 | 封装为 gRPC Server |
| 外部系统无法直接调用 | 提供标准 RPC 接口 |
| 输入输出格式不统一 | 使用 protobuf 定义请求和响应 |
| 不方便后续部署 | 服务端和客户端解耦 |

讲解口径：

> 原来的模型训练和推理主要发生在本地 Python 程序中。为了满足任务书中“gRPC 通信”的要求，我们把 HyTorch 的 Predictor 推理核心封装成 gRPC Server。客户端不需要直接 import 模型代码，只需要按照 protobuf 接口发送输入，就可以获得预测结果。

### 第 2 页：gRPC 调用流程图

推荐画这个结构：

```mermaid
flowchart LR
    A["客户端程序<br/>grpc_client.py"] --> B["gRPC Stub"]
    B --> C["protobuf 接口<br/>Ping / Health / Predict"]
    C --> D["gRPC Server<br/>serving/grpc_server.py"]
    D --> E["Predictor<br/>serving/predictor.py"]
    E --> F["HyTorch 模型<br/>FP32 / INT8 权重"]
    F --> E
    E --> D
    D --> C
    C --> A
```

图下面可以写：

> gRPC Server 负责接收远程请求、解析 protobuf 消息、调用 Predictor 完成推理，并将预测结果封装为 protobuf 响应返回客户端。

### 第 3 页：运行演示和接口结果

这一页放真实命令和运行结果截图。

服务端启动命令：

```bash
python serving/grpc_server.py \
  --model_json model.json \
  --model_npz weights.npz \
  --host 127.0.0.1 \
  --port 50051
```

如果展示量化模型：

```bash
python serving/grpc_server.py \
  --model_json model.json \
  --model_npz weights_int8.npz \
  --quantized \
  --host 127.0.0.1 \
  --port 50051
```

客户端调用命令：

```bash
python serving/grpc_client.py \
  --target 127.0.0.1:50051 \
  --input "[0.1, 0.2, 0.3, 0.4]" \
  --request_id grpc001
```

返回结果建议做成表格：

| 字段 | 含义 | 展示价值 |
|---|---|---|
| `code` | 状态码 | 判断请求是否成功 |
| `message` | 返回信息 | 展示服务端响应状态 |
| `request_id` | 请求编号 | 方便追踪一次请求 |
| `prediction` | 模型输出向量 | 说明服务端真的完成了推理 |
| `label` | 预测类别 | 直观展示预测结果 |
| `time_ms` | 推理耗时 | 展示服务化调用的性能信息 |

讲解口径：

> 演示时我们先启动 gRPC Server，再用客户端发送输入向量。服务端调用 HyTorch Predictor 完成推理，最终返回预测向量、预测类别和推理耗时。这个过程说明模型已经具备了远程服务化调用能力。

## 4. 我们具体实现了哪些文件

| 文件 | 作用 |
|---|---|
| `serving/proto/predict.proto` | 定义 gRPC 服务接口和 protobuf 消息格式 |
| `serving/proto/predict_pb2.py` | protobuf 消息类 |
| `serving/proto/predict_pb2_grpc.py` | gRPC Stub 和 Servicer 绑定 |
| `serving/grpc_server.py` | gRPC 服务端入口 |
| `serving/grpc_client.py` | gRPC 客户端调用入口 |
| `serving/tests/test_grpc_serving.py` | gRPC 服务通信测试 |
| `docs/grpc_serving_guide.md` | 更偏工程运行的使用说明 |

PPT 里不需要全部展开，可以放一个“新增文件与作用”的小表格。

## 5. gRPC 接口设计

当前 gRPC 服务名：

```proto
service HyTorchPredictor {
  rpc Ping(PingRequest) returns (PingResponse);
  rpc Health(HealthRequest) returns (HealthResponse);
  rpc Predict(PredictRequest) returns (PredictResponse);
}
```

三个接口的作用：

| 接口 | 作用 | PPT 解释 |
|---|---|---|
| `Ping` | 测试服务是否能连通 | 类似“服务是否在线” |
| `Health` | 查看模型是否加载完成 | 判断服务是否可用于推理 |
| `Predict` | 执行模型预测 | 核心推理接口 |

预测请求：

```proto
message PredictRequest {
  string request_id = 1;
  repeated float input = 2;
}
```

预测响应：

```proto
message PredictResponse {
  int32 code = 1;
  string message = 2;
  string request_id = 3;
  repeated float prediction = 4;
  int32 label = 5;
  double time_ms = 6;
}
```

可以写在报告里：

> 本项目通过 `predict.proto` 明确定义了服务端和客户端之间的通信协议。客户端发送 `PredictRequest`，其中包含请求编号和输入向量；服务端返回 `PredictResponse`，其中包含状态码、预测向量、预测类别和推理耗时。

## 6. gRPC 和原来 HTTP Serving 的区别

项目中原来已经有 HTTP/JSON Serving，现在新增的是 gRPC Serving。两者不是互相替代，而是适合不同场景。

| 对比项 | HTTP/JSON Serving | gRPC Serving |
|---|---|---|
| 数据格式 | JSON 文本 | protobuf 二进制 |
| 接口定义 | 依赖文档约定 | `.proto` 文件强约束 |
| 调试方式 | 浏览器、curl 方便 | 更适合程序间调用 |
| 使用场景 | 演示、Web Demo、简单接口 | 后端服务间通信、跨语言调用 |
| 项目价值 | 便于展示和调试 | 满足任务书 gRPC 通信要求 |

答辩时可以这样说：

> HTTP 接口更适合浏览器演示和 curl 调试，gRPC 接口更适合服务间高效通信。我们保留 HTTP Serving，同时新增 gRPC Serving，这样既方便演示，也满足任务书对 gRPC 通信的要求。

## 7. 这个功能有什么用

可以放在 PPT 的“应用场景”页。

| 应用场景 | 说明 |
|---|---|
| 远程模型推理 | 模型部署在服务器上，客户端远程发送输入并获得结果 |
| 多语言系统调用 | Python 模型服务可以被 Java、C++、Go 等客户端调用 |
| 模型服务解耦 | 客户端不用关心模型内部结构，只需要调用接口 |
| 量化模型部署 | 同一个 gRPC 接口可以加载 FP32 或 INT8 模型 |
| 后续工程扩展 | 可以继续接 Docker、Kubernetes、监控、并发请求等部署模块 |

可以放一句总结：

> gRPC 模块解决的是“训练好的模型如何被外部系统稳定调用”的问题，是从算法实验走向工程部署的一步。

## 8. 和 INT8 量化部分怎么关联

这部分可以和前面的 INT8 页形成衔接：

```mermaid
flowchart LR
    A["FP32 训练模型"] --> B["INT8 权重量化"]
    B --> C["量化权重文件"]
    C --> D["gRPC Server 加载量化模型"]
    D --> E["客户端远程请求预测"]
```

讲解口径：

> INT8 量化部分解决的是模型存储和推理计算形式的问题；gRPC 服务化部分解决的是模型如何被外部系统调用的问题。两者结合后，可以将量化后的模型通过 gRPC 服务暴露出去，客户端不需要知道模型是否量化，只需要按照统一接口发送请求。

注意不要说：

> gRPC 提高了模型准确率。

应该说：

> gRPC 不改变模型本身的准确率，它提供的是部署和远程调用能力。

## 9. PPT 推荐截图

建议队友准备以下截图：

1. `serving/proto/predict.proto` 中的 service 定义截图。
2. 终端启动 `grpc_server.py` 的截图。
3. 终端运行 `grpc_client.py` 返回预测结果的截图。
4. 如果有空间，可以放 `serving/grpc_server.py` 中 `Predict` 方法调用 Predictor 的代码截图。

如果只放两张图，优先放：

1. `predict.proto` 接口定义。
2. 客户端调用后返回 `prediction / label / time_ms` 的终端结果。

## 10. 可以直接放进报告的文字

### 版本 1：简短版

> 为满足任务书中服务化部署模块对 gRPC 通信的要求，本项目新增了 gRPC Serving 模块。该模块通过 Protocol Buffers 定义 `Ping`、`Health` 和 `Predict` 三类 RPC 接口，并在服务端复用原有 `Predictor` 推理核心。客户端通过 gRPC Stub 发送输入向量，服务端完成模型推理后返回预测向量、预测类别和推理耗时。该设计使 HyTorch 模型可以从本地脚本调用扩展为远程服务调用，为后续跨语言调用和工程部署提供基础。

### 版本 2：详细版

> 在服务化部署模块中，项目将 HyTorch 模型推理流程封装为独立的 gRPC 服务。服务端通过 `serving/grpc_server.py` 加载模型结构文件和权重文件，并复用 `serving/predictor.py` 中的模型推理逻辑。通信接口由 `serving/proto/predict.proto` 统一定义，其中 `PredictRequest` 包含请求编号和输入向量，`PredictResponse` 包含状态码、预测向量、预测类别和推理耗时。客户端通过 `serving/grpc_client.py` 建立 gRPC 连接并发送预测请求，从而实现模型的远程调用。相比 HTTP/JSON 接口，gRPC 使用 protobuf 进行强类型接口约束，更适合后端服务间通信和跨语言系统集成。

### 版本 3：答辩口语版

> 这部分我们做的是模型服务化。原来模型只能在本地 Python 里直接调用，现在我们把 Predictor 包成了 gRPC Server。客户端通过 proto 里定义好的 Predict 接口发送输入，服务端收到后调用 HyTorch 模型推理，然后把预测结果、类别和耗时返回。所以这部分的价值不是提升准确率，而是让模型可以被外部系统远程调用。

## 11. 答辩可能被问到的问题

### Q1：你们的 gRPC 和原来的 serving 有什么区别？

原来的 serving 主要是 Flask HTTP/JSON 接口，适合浏览器和 curl 调试。新增的 gRPC Serving 使用 protobuf 定义接口，客户端通过 gRPC Stub 调用，更适合服务间通信，也更符合任务书中“gRPC 通信”的要求。

### Q2：gRPC 会不会提高模型准确率？

不会。gRPC 是通信和部署模块，不改变模型结构和权重。模型准确率由训练和量化决定，gRPC 负责让模型可以被远程调用。

### Q3：为什么要有 `Ping` 和 `Health`？

`Ping` 用于确认服务是否连通，`Health` 用于确认模型是否加载完成。实际部署中，客户端或监控系统可以先检查服务状态，再发送预测请求。

### Q4：这个模块和 INT8 量化有什么关系？

INT8 量化负责减小模型权重或改变推理计算形式，gRPC 负责把模型以服务形式暴露出去。量化后的模型也可以通过同一个 gRPC 接口进行推理，客户端不需要关心服务端加载的是 FP32 还是 INT8 权重。

### Q5：为什么还保留 HTTP 接口？

HTTP 接口适合浏览器可视化演示和调试，gRPC 接口适合任务书要求和服务间调用。两者共用同一个 Predictor 推理核心，因此不是重复实现，而是提供两种不同通信方式。

### Q6：目前这个 gRPC 服务还有什么可以扩展？

可以继续扩展并发请求测试、Docker 部署、Kubernetes 服务暴露、模型版本管理、请求日志、鉴权和流式推理等功能。

## 12. 推荐 PPT 页标题

可以直接选用：

1. 服务化部署模块：gRPC 模型推理服务
2. gRPC 通信流程与接口设计
3. 客户端远程调用模型推理实验
4. gRPC 与 HTTP Serving 对比
5. gRPC 服务化部署的应用场景

如果只能做两页，推荐：

1. gRPC 服务化架构与接口设计
2. gRPC 客户端调用实验与应用价值

## 13. 最终结论

可以作为该模块最后一句：

> 通过 gRPC 服务化部署模块，HyTorch 模型从本地推理程序扩展为可远程调用的模型服务，具备了标准接口定义、客户端调用、服务健康检查和预测结果返回能力，为后续模型部署和系统集成提供了基础。

