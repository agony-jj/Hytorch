# HyTorch ONNX 与 Serving 期中汇报说明文档

## 1. 汇报主题

本次汇报展示 HyTorch 框架在“模型部署与服务化”方向上的两个扩展模块：

```text
ONNX：把 HyTorch 模型导出为通用模型格式
Serving：把 HyTorch 模型封装成可以通过网络访问的预测服务
```

可以用一句话概括：

> 我们不仅让 HyTorch 能训练和推理，还进一步实现了模型导出、推理验证、HTTP 服务化调用和浏览器可视化演示。

整体链路：

```text
HyTorch 模型
   ↓
ONNX 导出与 ONNX Runtime 校验
   ↓
model.json + weights.npz
   ↓
Predictor 本地预测封装
   ↓
INT8 权重量化可选
   ↓
Flask HTTP Serving
   ↓
curl / Client SDK / 浏览器 Demo 调用
```

---

## 2. 为什么要做 ONNX 和 Serving

### 2.1 ONNX 解决什么问题

HyTorch 原本的模型只能在 HyTorch 框架内部运行。ONNX 的目标是把模型转换成一种通用格式，让模型可以被其他推理引擎读取。

汇报时可以这样说：

> ONNX 解决的是模型格式标准化问题。我们把 HyTorch 内部的动态计算图转换成 ONNX 静态图，再用 ONNX Runtime 验证导出模型的推理结果是否和 HyTorch 原始模型一致。

### 2.2 Serving 解决什么问题

模型即使能本地预测，也只能被当前 Python 程序调用。Serving 的目标是把本地预测函数变成 HTTP 接口。

汇报时可以这样说：

> Serving 解决的是模型远程调用问题。我们把本地 `predictor.predict(input)` 包装成 `/predict` 接口，让浏览器或另一台电脑可以通过 HTTP 请求调用模型。

### 2.3 两者关系

```text
ONNX    ：模型如何变成标准格式
Serving ：模型如何变成网络服务
```

它们不是互相替代，而是部署链路中的两个层次：

```text
模型文件层：ONNX
服务接口层：Serving
```

---

## 3. ONNX 模块汇报重点

### 3.1 实现位置

主要文件：

```text
hytorch/onnx.py
tests/test_onnx_export.py
examples/onnx_advanced_demo.py
```

### 3.2 核心 API

```python
hytorch.onnx.export(
    model,
    inputs,
    path,
    input_names=("input",),
    output_names=("output",),
    opset_version=13,
    dynamic_batch=True,
)
```

### 3.3 ONNX 导出流程

可以在 PPT 里画成：

```text
示例输入 inputs
   ↓
执行一次 model(inputs)
   ↓
得到输出 Variable
   ↓
沿 creator 链反向收集 Function
   ↓
按 generation 排序
   ↓
HyTorch Function -> ONNX Node
   ↓
Parameter -> ONNX initializer
   ↓
生成并保存 .onnx 模型
   ↓
ONNX Runtime 校验输出
```

讲解话术：

> HyTorch 是动态计算图，只有跑一次前向传播，才能知道这次模型实际经过了哪些 Function。导出时我们从输出变量出发，沿着 `creator` 链反向找到所有 Function，再按生成顺序转换为 ONNX 节点。

### 3.4 已支持能力

```text
MLP 导出
CNN 导出
动态 batch
ONNX 模型 load / save / check
打印 ONNX 节点信息
新增 Identity 节点
删除 ONNX 节点
PyTorch 转 ONNX
自定义算子导出演示
不支持算子时给出清晰错误
```

### 3.5 支持的部分算子

| HyTorch 算子 | ONNX 算子 |
| --- | --- |
| Linear | Gemm / MatMul |
| MatMul | MatMul |
| ReLU | Relu |
| Sigmoid | Sigmoid |
| Tanh | Tanh |
| Conv2d | Conv |
| Pooling | MaxPool |
| AveragePooling | AveragePool |
| Reshape | Reshape |
| Transpose | Transpose |
| Add/Sub/Mul/Div | Add/Sub/Mul/Div |

### 3.6 ONNX 演示命令

在项目根目录运行：

```bash
python -m pytest tests/test_onnx_export.py -v
```

当前结果：

```text
9 passed, 4 warnings
```

解释：

```text
9 passed：ONNX 功能测试全部通过
4 warnings：来自 PyTorch ONNX 导出接口的版本提示，不影响实验正确性
```

可选演示：

```bash
python examples/onnx_advanced_demo.py
```

这个脚本会展示：

```text
HyTorch 导出 ONNX
打印 ONNX 节点
新增 / 删除 Identity 节点
PyTorch 转 ONNX
dynamic_axes
自定义算子节点导出
```

---

## 4. Serving 模块汇报重点

### 4.1 实现位置

主要目录：

```text
serving/
├── predictor.py
├── server.py
├── client.py
├── schema.py
├── metrics.py
├── logger.py
├── templates/demo.html
├── static/demo.css
├── static/demo.js
└── tests/
```

### 4.2 Serving 总体结构

```text
model.json + weights.npz
        ↓
Predictor.load()
        ↓
HyTorch MLP 模型
        ↓
Flask Server
        ↓
/ping /health /predict /metrics
        ↓
curl / Client SDK / 浏览器 Demo
```

### 4.3 Predictor 做什么

`Predictor` 是模型推理逻辑和网络服务逻辑之间的分界线。

它负责：

```text
读取 model.json
根据 JSON 构建 MLP
加载 weights.npz 权重
接收输入数据
调用 HyTorch 模型前向传播
返回 prediction 和 label
```

它不负责：

```text
HTTP 路由
请求解析
错误码
日志
metrics
```

讲解话术：

> 我们先把模型预测封装成稳定的 `Predictor`，然后 HTTP 服务只需要调用 `predictor.predict(input)`。这样模型逻辑和网络逻辑是分开的。

### 4.4 模型文件

Serving v1 使用：

```text
model.json   保存模型结构
weights.npz  保存模型权重
```

示例 `model.json`：

```json
{
  "model_name": "demo_mlp",
  "model_version": "1.0",
  "input_size": 4,
  "layers": [
    {"type": "Linear", "out_size": 5, "activation": "relu"},
    {"type": "Linear", "out_size": 3, "activation": null}
  ]
}
```

当前 v1 支持 MLP，暂不支持 CNN / Transformer 的 JSON 重建。

### 4.5 HTTP 接口

| 接口 | 方法 | 作用 |
| --- | --- | --- |
| `/` | GET | 跳转到 `/demo` |
| `/demo` | GET | 浏览器可视化演示页 |
| `/ping` | GET | 检查服务是否能连通 |
| `/health` | GET | 检查模型是否加载成功 |
| `/predict` | POST | 执行模型预测 |
| `/metrics` | GET | 查看请求数量和延迟统计 |

### 4.6 `/predict` 请求和响应

请求：

```json
{
  "request_id": "demo001",
  "input": [0.1, 0.2, 0.3, 0.4]
}
```

响应：

```json
{
  "code": 0,
  "message": "ok",
  "request_id": "demo001",
  "prediction": [0.12, 0.75, 0.13],
  "label": 1,
  "time_ms": 1.62
}
```

内部流程：

```text
接收 HTTP 请求
   ↓
解析 JSON
   ↓
输入校验
   ↓
调用 Predictor
   ↓
HyTorch 模型推理
   ↓
统计耗时
   ↓
返回 JSON 响应
```

### 4.7 错误处理

错误码：

| 错误码 | 含义 |
| --- | --- |
| 0 | 成功 |
| 4001 | 输入格式错误 |
| 4002 | 输入维度错误 |
| 4003 | 非 JSON 请求 |
| 5001 | 模型预测失败 |
| 5002 | 模型未加载 |
| 5003 | 服务内部错误 |

课堂上可以演示错误输入：

```json
{
  "request_id": "bad001",
  "input": []
}
```

说明：

> 服务端不能相信外部输入。错误输入不会让服务崩溃，而是返回结构化错误码和错误信息。

### 4.8 Metrics 指标

`/metrics` 返回：

```json
{
  "total_requests": 1,
  "success_requests": 1,
  "failed_requests": 0,
  "avg_latency_ms": 1.6275,
  "max_latency_ms": 1.6275
}
```

说明：

```text
total_requests   总预测请求数
success_requests 成功请求数
failed_requests  失败请求数
avg_latency_ms   平均延迟
max_latency_ms   最大延迟
```

这部分体现服务的可观测性。

### 4.9 INT8 权重量化

当前已经实现教学型 INT8 权重量化：

```text
FP32 weights.npz
   ↓
对每个浮点权重数组计算 scale
   ↓
保存 int8 权重和 scale
   ↓
得到 weights_int8.npz
   ↓
Serving 使用 --quantized 加载
```

生成量化权重：

```bash
python examples/create_int8_quantized_weights.py --input weights.npz --output weights_int8.npz
```

用 INT8 权重启动：

```bash
python serving/server.py --model_json model.json --model_npz weights_int8.npz --quantized --host 127.0.0.1 --port 8000
```

为了展示更明显的权重体积变化，还新增了中等规模 MLP：

```text
输入维度 128
Linear(128 -> 256)
ReLU
Linear(256 -> 128)
ReLU
Linear(128 -> 10)
```

生成命令：

```bash
python examples/create_medium_mlp_model.py --output_dir .
```

生成文件：

```text
medium_mlp.json
medium_mlp_weights.npz
medium_mlp_weights_int8.npz
medium_mlp_input.json
```

汇报时可以说明：

```text
这个模型比 4 -> 5 -> 3 的 demo_mlp 大很多，更适合展示 FP32 权重文件和 INT8 权重文件的体积差异。
```

汇报时要说明边界：

```text
当前是权重存储量化，推理时会反量化回 float32 复用现有 HyTorch 算子。
这展示了 FP32 到 INT8 权重文件的量化流程，但还不是原生 INT8 矩阵乘或卷积 kernel。
```

---

## 5. 浏览器 Demo 页面说明

### 5.1 页面任务

浏览器页面展示的是一个“模型预测服务调用演示任务”。

它不是训练模型，也不是编辑 ONNX，而是在演示：

```text
浏览器作为客户端输入 JSON
        ↓
发送 HTTP /predict 请求
        ↓
服务端调用 Predictor
        ↓
HyTorch 模型完成推理
        ↓
返回 prediction、label、time_ms
        ↓
页面展示结果和 metrics
```

### 5.2 页面区域

| 页面区域 | 作用 |
| --- | --- |
| 客户端输入 | 输入要发送给模型服务的 JSON |
| 服务调用流程 | 展示 Client -> HTTP -> Predictor -> Model -> Response |
| 预测结果 | 展示 prediction、label、time_ms |
| 服务状态 | 展示 `/health` 返回结果 |
| HTTP 请求 | 展示浏览器实际发送的请求体 |
| HTTP 响应 | 展示服务端返回的 JSON |
| 运行指标 | 展示请求数、成功数、失败数、平均耗时 |

### 5.3 为什么要做页面

只用 curl 虽然能证明接口正确，但不够直观。页面可以让老师直接看到：

```text
输入是什么
请求发到了哪里
服务端返回了什么
模型预测结果是什么
metrics 是否发生变化
错误输入如何处理
```

汇报话术：

> 这个页面不是普通网页，而是一个 Serving 教学控制台。它把一次模型服务调用过程可视化出来，让我们能同时看到客户端输入、HTTP 请求、模型预测、JSON 响应和服务指标。

---

## 6. 演示步骤

### 6.1 准备 demo 模型

在项目根目录运行：

```bash
cd /Users/MR/Downloads/hytorch_gpu_transformer/hytorch_gpu_transformer
python examples/create_serving_demo_model.py --model_json model.json --model_npz weights.npz
```

### 6.2 启动服务

本机演示：

```bash
python serving/server.py --model_json model.json --model_npz weights.npz --host 127.0.0.1 --port 8000
```

两台电脑局域网演示：

```bash
python serving/server.py --model_json model.json --model_npz weights.npz --host 0.0.0.0 --port 8000
```

如果服务端电脑 IP 是：

```text
192.168.124.10
```

另一台电脑访问：

```text
http://192.168.124.10:8000/demo
```

### 6.3 浏览器演示

打开：

```text
http://127.0.0.1:8000/demo
```

或局域网：

```text
http://192.168.124.10:8000/demo
```

操作顺序：

```text
1. 点击“刷新状态”，确认 /ping 和 /health 正常
2. 点击“正确示例”
3. 点击“发送预测请求”
4. 观察流程高亮、prediction、label、time_ms
5. 观察 HTTP 请求和 HTTP 响应
6. 观察运行指标 success_requests 增加
7. 点击“错误示例”
8. 再次发送预测请求
9. 观察错误码和 failed_requests 增加
```

### 6.4 curl 辅助演示

```bash
curl http://127.0.0.1:8000/ping
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/metrics
```

预测：

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"request_id":"demo001","input":[0.1,0.2,0.3,0.4]}'
```

说明：

> curl 用来证明这确实是 HTTP 接口，浏览器页面用来让调用过程更直观。

---

## 7. 测试结果

### 7.1 ONNX 测试

命令：

```bash
python -m pytest tests/test_onnx_export.py -v
```

结果：

```text
9 passed, 4 warnings
```

### 7.2 Serving 测试

命令：

```bash
python -m pytest serving/tests -v
```

结果：

```text
14 passed
```

### 7.3 综合回归测试

命令：

```bash
python -m pytest serving/tests tests/test_onnx_export.py tests/test_conv2d_gemm_cpu.py tests/test_gemm_blocked_packed.py -v
```

结果：

```text
30 passed, 4 warnings
```

解释：

> Serving 新增功能没有破坏 ONNX、Conv2d GEMM、GEMM blocked/packed 等已有功能。warnings 是 PyTorch ONNX 导出接口的版本提示，不影响实验正确性。

---

## 8. 汇报推荐结构

建议 PPT 按这个顺序：

```text
1. 项目背景：HyTorch 已经能训练和推理，但还缺部署能力
2. ONNX 模块：解决模型格式标准化
3. ONNX 实现流程：动态图 -> 静态图
4. ONNX 测试结果：9 passed
5. Serving 模块：解决模型远程调用
6. Serving 架构：Predictor + Flask Server + Client
7. INT8 权重量化：展示 FP32 权重到 INT8 权重文件
8. 浏览器 Demo：可视化展示一次预测请求
9. 错误处理和 metrics：体现工程保障
10. 测试结果：量化、Serving 和综合回归测试通过
11. 总结和后续扩展
```

---

## 9. 可能被老师问到的问题

### Q1：ONNX 和 Serving 有什么区别？

答：

```text
ONNX 解决模型格式问题，把 HyTorch 模型导出成标准 .onnx 文件。
Serving 解决调用方式问题，把本地预测函数变成 HTTP 接口。
```

### Q2：为什么 ONNX 导出需要先跑一次 forward？

答：

```text
因为 HyTorch 是动态计算图框架，计算图是在前向传播过程中产生的。
只有跑一次 forward，才能得到输出 Variable 的 creator 链，从而知道实际执行了哪些 Function。
```

### Q3：Serving 现在直接加载 ONNX 吗？

答：

```text
当前 v1 还没有直接加载 ONNX。
Serving v1 加载的是 model.json + weights.npz，用来展示 HyTorch 自己的模型结构和权重如何服务化。
后续可以扩展 ONNX Runtime Predictor，直接加载 .onnx 模型提供服务。
```

### Q4：为什么要有 `/ping` 和 `/health` 两个接口？

答：

```text
/ping 只能说明服务端进程可以访问。
/health 能进一步说明模型是否已经加载成功、模型名称和版本是什么。
```

### Q5：为什么要做 metrics？

答：

```text
模型服务不是只看能不能返回结果，还要能观察运行状态。
metrics 可以显示请求数、成功数、失败数和预测耗时，这是服务可观测性的基础。
```

### Q6：为什么浏览器页面里还显示 HTTP 请求和响应？

答：

```text
因为这次展示重点不是单纯做网页，而是展示模型服务化。
显示请求和响应可以让老师看到浏览器确实在通过 HTTP JSON 协议调用后端模型服务。
```

### Q7：两台电脑可以演示吗？

答：

```text
可以。服务端用 --host 0.0.0.0 启动，另一台电脑通过服务端局域网 IP 访问。
例如 http://192.168.124.10:8000/demo。
两台电脑需要在同一个局域网。
```

---

## 10. 当前限制与后续工作

### 当前限制

```text
ONNX v1 只支持单输入单输出
ONNX v1 不支持 Transformer / Attention / Embedding 等复杂结构
Serving v1 只支持 JSON 描述的 MLP
INT8 当前是权重存储量化，不是原生 INT8 kernel
Serving v1 暂不支持批量预测
Serving v1 暂不支持 TCP serving
Serving v1 暂不支持多模型版本管理
Serving v1 暂不直接加载 .onnx
```

### 后续扩展

```text
Serving 支持 ONNX Runtime Predictor，直接加载 .onnx
增加 /batch_predict 批量预测接口
增加 TCP server/client
增加 benchmark_client.py 压测脚本
增加多模型版本管理
增加 Web 页面中的请求历史和延迟曲线
支持 CNN / Transformer 的 model.json 结构描述
```

---

## 11. 最后总结

可以用这段作为汇报结尾：

> 本阶段我们完成了 HyTorch 从本地框架到部署实践的扩展。ONNX 模块让模型可以导出为标准格式，并通过 ONNX Runtime 验证推理一致性；Serving 模块把本地 Predictor 封装成 HTTP 模型服务，并提供健康检查、输入校验、错误码、metrics 和浏览器可视化演示。这样，HyTorch 不仅能训练模型，还具备了模型导出、服务化调用和工程化展示能力。
