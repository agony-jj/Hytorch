# HyTorch gRPC Serving 使用说明

## 1. 模块定位

项目原有的 `serving/server.py` 是 Flask HTTP/JSON 服务，适合浏览器 Demo、curl 调试和 REST 风格调用。根据任务书中“服务化部署模块（gRPC 通信）”的要求，本项目新增 gRPC Serving 入口，并复用原有 `Predictor` 推理核心。

当前服务化结构为：

```text
model.json + weights.npz
        ↓
serving.predictor.Predictor
        ↓
HTTP Flask Server：serving/server.py
gRPC Server：serving/grpc_server.py
```

因此，HTTP 与 gRPC 两套接口共用同一个模型加载和推理逻辑，区别只在通信协议和请求/响应编码方式。

## 2. 新增文件

| 文件 | 作用 |
|---|---|
| `serving/proto/predict.proto` | gRPC 接口定义，包含 Ping、Health、Predict |
| `serving/proto/predict_pb2.py` | Protobuf 消息类 |
| `serving/proto/predict_pb2_grpc.py` | gRPC Stub / Servicer 绑定 |
| `serving/grpc_server.py` | gRPC 服务端入口 |
| `serving/grpc_client.py` | gRPC 客户端和命令行调用入口 |
| `serving/tests/test_grpc_serving.py` | gRPC 通信测试 |

## 3. gRPC 接口

当前定义了三个 RPC 方法：

```proto
service HyTorchPredictor {
  rpc Ping(PingRequest) returns (PingResponse);
  rpc Health(HealthRequest) returns (HealthResponse);
  rpc Predict(PredictRequest) returns (PredictResponse);
}
```

其中 `PredictRequest` 结构为：

```proto
message PredictRequest {
  string request_id = 1;
  repeated float input = 2;
}
```

`PredictResponse` 结构为：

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

该响应字段与 HTTP `/predict` 接口保持一致，便于对比和复用前端/文档中的解释。

## 4. 启动 gRPC 服务

先准备模型：

```bash
python examples/create_serving_demo_model.py --model_json model.json --model_npz weights.npz
```

启动 gRPC Server：

```bash
python serving/grpc_server.py \
  --model_json model.json \
  --model_npz weights.npz \
  --host 127.0.0.1 \
  --port 50051
```

如果使用 INT8 权重量化文件，也可以加 `--quantized`：

```bash
python serving/grpc_server.py \
  --model_json model.json \
  --model_npz weights_int8.npz \
  --quantized \
  --host 127.0.0.1 \
  --port 50051
```

## 5. 客户端调用

命令行调用：

```bash
python serving/grpc_client.py \
  --target 127.0.0.1:50051 \
  --input "[0.1, 0.2, 0.3, 0.4]" \
  --request_id grpc001
```

Python 代码调用：

```python
from serving.grpc_client import GrpcServingClient

client = GrpcServingClient("127.0.0.1:50051")
print(client.ping())
print(client.health())
print(client.predict([0.1, 0.2, 0.3, 0.4], request_id="grpc001"))
client.close()
```

## 6. 测试

gRPC integration test 需要监听本地端口：

```bash
python -m pytest serving/tests/test_grpc_serving.py -q
```

在受限沙箱环境中，如果本地端口监听被拦截，需要在允许 loopback bind 的环境下运行该测试。

## 7. 报告表述建议

可以在报告中这样写：

> 在服务化部署模块中，项目原有 Flask HTTP 接口用于浏览器 Demo 和 REST 调试。为满足任务书中 gRPC 通信要求，项目新增 gRPC Serving 入口，通过 Protocol Buffers 定义 Ping、Health 和 Predict 三类 RPC 方法。gRPC Server 与 HTTP Server 复用同一个 Predictor 推理核心，因此模型加载、输入校验和推理逻辑保持一致，只是通信协议由 HTTP/JSON 扩展为 gRPC/Protobuf。

答辩时可以补充：

> HTTP 接口更方便浏览器和 curl 调试，gRPC 接口更适合服务间通信。两者并存可以同时兼顾演示便利性和任务书要求。
