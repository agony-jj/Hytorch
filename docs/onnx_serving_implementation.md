# HyTorch ONNX 与 Serving 实现文档

## 1. 项目目标

本项目在已有 HyTorch 深度学习框架基础上，补充了两个面向课堂展示和工程实践的模块：

1. **ONNX 模块**：把 HyTorch 中的模型计算图导出为标准 ONNX 模型，并支持加载、检查、打印节点、简单节点编辑、PyTorch 转 ONNX、自定义算子导出演示。
2. **Serving 模块**：把本地模型预测能力封装成 HTTP 服务，支持 `/ping`、`/health`、`/predict`、`/metrics`，并提供 Client SDK、输入校验、错误码、日志和测试。

两者的定位不同：

```text
ONNX    ：解决模型格式标准化和跨框架推理问题
Serving ：解决模型如何通过网络被远程调用的问题
```

整体路线可以概括为：

```text
HyTorch 模型
   ↓
ONNX 导出与 ONNX Runtime 校验
   ↓
本地 Predictor 封装
   ↓
HTTP Server
   ↓
Client 远程调用
```

---

## 2. ONNX 模块实现

### 2.1 实现文件

ONNX 相关实现集中在：

```text
hytorch/onnx.py
tests/test_onnx_export.py
examples/onnx_advanced_demo.py
```

其中：

```text
hytorch/onnx.py              ONNX 导出、加载、检查、节点信息、节点编辑、PyTorch 转 ONNX
tests/test_onnx_export.py    ONNX 功能测试
examples/onnx_advanced_demo.py 课堂展示脚本
```

在 `hytorch/__init__.py` 中暴露了 `onnx` 子模块，因此可以这样使用：

```python
import hytorch

hytorch.onnx.export(model, x, "model.onnx")
```

### 2.2 ONNX 导出的核心思想

HyTorch 是动态计算图框架，模型在执行前向传播时才会产生计算图。ONNX 是静态图格式，需要提前把计算过程记录成节点和边。

因此导出流程采用：

```text
输入样例 inputs
   ↓
执行一次 model(inputs)
   ↓
得到输出 Variable
   ↓
从输出 Variable 沿 creator 链反向收集 Function
   ↓
按 generation 排序，恢复前向拓扑顺序
   ↓
把 HyTorch Function 映射成 ONNX Node
   ↓
把 Parameter / 常量权重转成 ONNX initializer
   ↓
生成 onnx.GraphProto
   ↓
生成 onnx.ModelProto
   ↓
保存 .onnx 文件
```

对应代码入口：

```python
def export(
    model,
    inputs,
    path,
    input_names=("input",),
    output_names=("output",),
    opset_version=13,
    dynamic_batch=True,
):
```

### 2.3 导出 API

公开 API：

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

参数说明：

| 参数 | 含义 |
| --- | --- |
| `model` | HyTorch 的 `Model` 或 `Layer` |
| `inputs` | 单个 `np.ndarray` 或 HyTorch `Variable` |
| `path` | 输出 `.onnx` 文件路径 |
| `input_names` | ONNX 输入张量名称，v1 只支持一个输入 |
| `output_names` | ONNX 输出张量名称，v1 只支持一个输出 |
| `opset_version` | ONNX opset 版本，默认 13 |
| `dynamic_batch` | 是否把第 0 维导出为动态 batch |

限制：

```text
v1 只支持单输入单输出
v1 只导出推理图，不导出训练图和反向传播图
v1 不支持 Transformer、Attention、Embedding、BMM、Mask 等复杂结构
```

### 2.4 动态图到静态图的转换

HyTorch 中每个 `Variable` 会记录产生它的 `creator`，也就是对应的 `Function`。ONNX 导出时从输出变量开始反向遍历：

```python
def _collect_functions(output):
    funcs = []
    seen = set()

    def add_func(func):
        if func is None or func in seen:
            return
        seen.add(func)
        for x in func.inputs:
            add_func(x.creator)
        funcs.append(func)

    add_func(output.creator)
    return sorted(funcs, key=lambda f: f.generation)
```

这里的关键点：

1. 从输出变量反向找所有依赖的 Function。
2. 用 `seen` 避免重复遍历。
3. 按 `generation` 排序，保证 ONNX 节点顺序符合前向执行顺序。

这样就完成了从 HyTorch 动态图到 ONNX 静态图的第一步。

### 2.5 张量命名与 initializer

ONNX 图中每个输入、输出、中间变量、权重都必须有名字。实现中通过 `_GraphExporter` 维护：

```text
self.names        Variable id -> ONNX tensor name
self.used_names   已使用名称集合，避免重名
self.initializers 权重和常量张量
self.nodes        ONNX 节点列表
```

判断一个变量是否应该导出为 initializer：

```text
有 data
不是模型输入
没有 creator
```

这类变量通常就是模型参数，例如 Linear 的 `W`、`b`，Conv2d 的卷积核和偏置。

### 2.6 支持的 ONNX 算子映射

当前 v1 支持的主要映射如下：

| HyTorch Function | ONNX Node |
| --- | --- |
| `Add` | `Add` |
| `Sub` | `Sub` |
| `Mul` | `Mul` |
| `Div` | `Div` |
| `Neg` | `Neg` |
| `MatMul` | `MatMul` |
| `Linear` | `Gemm` 或 `MatMul` |
| `Reshape` | `Reshape` |
| `Transpose` | `Transpose` |
| `ReLU` | `Relu` |
| `Sigmoid` | `Sigmoid` |
| `Tanh` | `Tanh` |
| `Exp` | `Exp` |
| `Conv2d` | `Conv` |
| `Pooling` | `MaxPool` |
| `AveragePooling` | `AveragePool` |

如果遇到不支持的 Function，会抛出清晰错误：

```python
UnsupportedONNXOpError: SoftmaxCrossEntropy is not supported for ONNX export v1
```

这样在课堂展示时可以说明：导出器不是静默失败，而是明确告诉用户当前 v1 支持范围。

### 2.7 动态 batch

默认 `dynamic_batch=True`。导出时会把输入和输出的第 0 维替换成 `"batch"`：

```python
def _onnx_shape(shape, dynamic_batch):
    dims = list(shape)
    if dynamic_batch and dims:
        dims[0] = "batch"
    return dims
```

效果是：

```text
可以用 batch=2 的样例导出
然后用 batch=3 或其他 batch 进行 ONNX Runtime 推理
```

测试中已经覆盖：

```text
test_exported_model_accepts_dynamic_batch
```

### 2.8 ONNX 加载、保存、检查

新增了以下工具 API：

```python
load(path) -> onnx.ModelProto
save(model, path) -> None
check(model_or_path) -> None
```

用途：

```text
load  ：从磁盘读取 ONNX 模型
save  ：保存模型前先执行合法性检查
check ：调用 onnx.checker.check_model 检查模型结构
```

如果模型结构不合法，会抛出：

```python
ONNXExportError
```

### 2.9 打印 ONNX 节点信息

为了课堂展示，提供：

```python
get_node_info(model_or_path) -> list[dict]
print_node_info(model_or_path) -> None
```

输出信息包括：

```text
index
name
op_type
domain
inputs
outputs
```

示例输出形式：

```text
index=0 name= op_type=Gemm domain= inputs=['input', 'W', 'b'] outputs=['v']
index=1 name= op_type=Relu domain= inputs=['v'] outputs=['v_1']
index=2 name= op_type=Gemm domain= inputs=['v_1', 'W_1', 'b_1'] outputs=['output']
```

这部分适合在报告中展示 ONNX 图的节点结构。

### 2.10 ONNX 节点编辑

为了覆盖课程目录中的“删除和新增 ONNX 节点”，实现了两个教学型工具：

```python
remove_node(model_or_path, node_name=None, op_type=None, index=None)
add_identity_node(model_or_path, input_name, output_name, node_name="AddedIdentity")
```

#### 删除节点

删除节点时要求三种定位方式必须且只能传一种：

```text
node_name
op_type
index
```

例如：

```python
model = hytorch.onnx.remove_node(model, index=3)
```

删除后会立即调用：

```python
onnx.checker.check_model(model)
```

如果删除导致图不合法，会抛出错误，不会静默保存坏模型。

#### 新增 Identity 节点

`add_identity_node` 用于教学演示，不做复杂图重连：

```python
model = hytorch.onnx.add_identity_node(
    model,
    input_name="output",
    output_name="identity_output",
    node_name="DemoIdentity",
)
```

它会在图尾部追加：

```text
Identity(input_name) -> output_name
```

适合课堂展示“如何往 ONNX 图里加一个节点”。

### 2.11 PyTorch 转 ONNX

为了覆盖课程中的 “PyTorch 转 ONNX”，实现了：

```python
export_torch_model(
    model,
    inputs,
    path,
    input_names=("input",),
    output_names=("output",),
    opset_version=13,
    dynamic_axes=None,
)
```

它是 `torch.onnx.export` 的薄封装：

```text
自动 model.eval()
使用 torch.no_grad()
export_params=True
支持 input_names / output_names
支持 opset_version
支持 dynamic_axes
导出后调用 hytorch.onnx.check()
```

如果没有安装 PyTorch，会抛出：

```python
ONNXExportError: PyTorch is required for export_torch_model(). Install torch first.
```

### 2.12 自定义算子导出演示

当前实现的是“自定义算子导出示例”，不是 ONNX Runtime 自定义 kernel。

也就是说：

```text
可以把一个 PyTorch custom symbolic 导出成 ONNX 图里的自定义 domain 节点
但不实现 ONNX Runtime 中真正执行该自定义算子的 kernel
```

测试中会验证 ONNX 图中能看到 custom domain/op_type。

### 2.13 ONNX 演示命令

运行 ONNX 测试：

```bash
python -m pytest tests/test_onnx_export.py -v
```

当前验证结果：

```text
9 passed, 4 warnings
```

其中 warning 来自 PyTorch 对旧版 `torch.onnx.export` 的版本提示，不影响测试正确性。

运行课堂演示脚本：

```bash
python examples/onnx_advanced_demo.py
```

该脚本会依次演示：

```text
1. HyTorch 模型导出 ONNX
2. 加载、检查、保存 ONNX 模型
3. 打印 ONNX 节点信息
4. 新增 Identity 节点
5. 删除 Identity 节点
6. PyTorch 模型导出 ONNX
7. dynamic_axes 动态 batch
8. custom symbolic 自定义算子导出
```

---

## 3. Serving 模块实现

### 3.1 实现文件

Serving 相关代码位于：

```text
serving/
├── __init__.py
├── predictor.py
├── server.py
├── client.py
├── schema.py
├── metrics.py
├── logger.py
└── tests/
    ├── test_predictor.py
    ├── test_schema.py
    └── test_client_server.py
```

辅助演示脚本：

```text
examples/create_serving_demo_model.py
```

### 3.2 Serving 的目标

ONNX 解决的是模型格式问题，但还不能直接解决“别人怎么调用模型”的问题。

Serving 模块的目标是把本地预测函数：

```python
predictor.predict(input_data)
```

包装成网络接口：

```text
POST http://127.0.0.1:8000/predict
```

这样另一个程序、另一个终端、甚至另一台机器，都可以通过 HTTP 请求调用模型。

### 3.3 Serving 总体架构

```text
model.json + weights.npz
        ↓
Predictor.load()
        ↓
HyTorch MLP Model
        ↓
Flask Server
        ↓
HTTP /predict
        ↓
ServingClient / curl
```

模块职责：

| 模块 | 职责 |
| --- | --- |
| `predictor.py` | 加载模型结构和权重，提供本地预测接口 |
| `server.py` | Flask HTTP 服务，处理 `/ping`、`/health`、`/predict`、`/metrics` |
| `client.py` | 客户端 SDK 和命令行调用 |
| `schema.py` | 响应格式、错误码、输入校验 |
| `metrics.py` | 请求数量和延迟统计 |
| `logger.py` | 请求日志 |
| `tests/` | 自动化测试 |

### 3.4 模型 JSON 格式

Serving v1 固定支持 MLP 结构，模型结构由 `model.json` 描述：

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

字段说明：

| 字段 | 含义 |
| --- | --- |
| `model_name` | 模型名称 |
| `model_version` | 模型版本 |
| `input_size` | 输入特征长度 |
| `layers` | MLP 层列表 |
| `type` | 当前只支持 `Linear` |
| `out_size` | Linear 输出维度 |
| `activation` | 支持 `relu`、`sigmoid`、`tanh`、`null` |

权重保存在 `.npz` 文件中，示例 key：

```text
layer0/W
layer0/b
layer1/W
layer1/b
```

### 3.5 Predictor 实现

核心文件：

```text
serving/predictor.py
```

`ServingMLP` 根据 JSON 动态构建 HyTorch MLP：

```text
读取 input_size
遍历 layers
每一层创建 hytorch.layers.Linear
根据 activation 添加 relu / sigmoid / tanh
```

`Predictor` 的职责：

```text
接收 model_json 和 model_npz 路径
读取 JSON 模型结构
创建 ServingMLP
加载 .npz 权重
提供 predict(input_data)
```

预测流程：

```text
输入 list
   ↓
转成 np.float32
   ↓
reshape 成 (1, input_size)
   ↓
with hytorch.test_mode(), hytorch.no_grad()
   ↓
执行 HyTorch 模型前向传播
   ↓
输出 prediction list
   ↓
argmax 得到 label
```

返回格式：

```python
{
    "prediction": [0.12, 0.75, 0.13],
    "label": 1,
}
```

### 3.6 HTTP Server 实现

核心文件：

```text
serving/server.py
```

服务端使用 Flask，提供：

```text
GET  /
GET  /demo
GET  /ping
GET  /health
POST /predict
GET  /metrics
```

同时提供：

```python
create_app(predictor)
```

方便测试时使用 Flask test client。

启动服务时：

```text
先创建 Predictor
调用 Predictor.load()
模型只加载一次
之后每个请求只执行预测
```

启动命令：

```bash
python serving/server.py --model_json model.json --model_npz weights.npz --host 127.0.0.1 --port 8000
```

注意：

```text
server.py 已兼容直接运行 python serving/server.py
也可使用 python -m serving.server
```

### 3.7 `/ping` 接口

用途：验证客户端和服务端网络是否连通。

请求：

```bash
curl http://127.0.0.1:8000/ping
```

响应：

```json
{
  "code": 0,
  "message": "pong"
}
```

课堂解释：

```text
/ping 只能证明服务端进程可访问，不能证明模型一定加载成功。
```

### 3.8 `/health` 接口

用途：验证服务状态和模型加载状态。

请求：

```bash
curl http://127.0.0.1:8000/health
```

响应示例：

```json
{
  "code": 0,
  "status": "healthy",
  "model_loaded": true,
  "model_name": "demo_mlp",
  "model_version": "1.0"
}
```

课堂解释：

```text
/health 比 /ping 更进一步。
/ping 证明服务通了。
/health 证明模型也加载成功了。
```

### 3.9 `/predict` 接口

用途：完成远程模型预测。

请求：

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"request_id":"demo001","input":[0.1,0.2,0.3,0.4]}'
```

请求体：

```json
{
  "request_id": "demo001",
  "input": [0.1, 0.2, 0.3, 0.4]
}
```

成功响应：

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

服务端内部流程：

```text
接收 HTTP 请求
   ↓
检查是否 JSON
   ↓
解析 request_id 和 input
   ↓
输入校验
   ↓
调用 predictor.predict(input)
   ↓
统计耗时
   ↓
记录 metrics
   ↓
返回 JSON 响应
```

### 3.10 `/metrics` 接口

用途：展示服务可观测性。

请求：

```bash
curl http://127.0.0.1:8000/metrics
```

响应示例：

```json
{
  "code": 0,
  "message": "ok",
  "total_requests": 1,
  "success_requests": 1,
  "failed_requests": 0,
  "avg_latency_ms": 1.6275,
  "max_latency_ms": 1.6275
}
```

字段说明：

| 字段 | 含义 |
| --- | --- |
| `total_requests` | 总预测请求数 |
| `success_requests` | 成功预测请求数 |
| `failed_requests` | 失败预测请求数 |
| `avg_latency_ms` | 平均预测延迟 |
| `max_latency_ms` | 最大预测延迟 |

当前 v1 中，metrics 统计的是 `/predict` 请求，不统计 `/ping`、`/health`、`/metrics` 本身。

### 3.11 `/demo` 可视化演示页

为了让课堂展示更直观，Serving v1 新增了浏览器 Dashboard：

```text
GET /      自动跳转到 /demo
GET /demo  展示教学型可视化页面
```

页面不引入 React、Vue、Gradio 等额外框架，只使用 Flask 模板、CSS 和原生 JavaScript。它仍然调用现有 API：

```text
/ping
/health
/predict
/metrics
```

页面包含：

```text
顶部状态条：/ping、/health、最近一次 HTTP 状态码
左侧输入区：JSON 输入框、正确示例、错误示例、Predict 按钮
中部流程区：Client Input -> HTTP Request -> Predictor -> HyTorch Model -> JSON Response
右侧结果区：prediction、label、time_ms 或错误 code/message
底部协议区：HTTP Request JSON、HTTP Response JSON
底部指标区：total_requests、success_requests、failed_requests、avg_latency_ms、max_latency_ms
```

演示时访问：

```text
http://127.0.0.1:8000/demo
```

课堂解释：

```text
浏览器页面本身只是一个 Client。
点击 Predict 时，页面会发送 POST /predict 请求。
服务端完成输入校验、Predictor 调用、HyTorch 模型推理，再返回 JSON。
页面同时展示请求体、响应体和 metrics 更新，让服务化链路更直观。
```

### 3.12 输入校验与错误码

核心文件：

```text
serving/schema.py
```

错误码设计：

| 错误码 | 含义 |
| --- | --- |
| `0` | 成功 |
| `4001` | 输入格式错误 |
| `4002` | 输入维度错误 |
| `4003` | 非 JSON 请求 |
| `5001` | 模型预测失败 |
| `5002` | 模型未加载 |
| `5003` | 服务内部错误 |

校验规则：

```text
请求体必须是 JSON
请求体必须是 object
必须包含 input 字段
input 必须是非空 list
input 中所有元素必须是 int 或 float
bool 不被当作数字接受
input 长度必须等于模型 input_size
```

错误请求示例：

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"input":[]}'
```

可能响应：

```json
{
  "code": 4001,
  "message": "invalid input: input must be a non-empty numeric list"
}
```

课堂解释：

```text
服务端不能相信外部输入。
非法输入不能让服务崩溃，必须返回明确错误码。
```

### 3.13 Client SDK

核心文件：

```text
serving/client.py
```

SDK 用法：

```python
from serving.client import ServingClient

client = ServingClient("http://127.0.0.1:8000", timeout=3)
print(client.ping())
print(client.health())
print(client.predict([0.1, 0.2, 0.3, 0.4], request_id="demo001"))
```

命令行用法：

```bash
python serving/client.py \
  --url http://127.0.0.1:8000/predict \
  --input "[0.1,0.2,0.3,0.4]" \
  --request_id demo001 \
  --timeout 3
```

设计点：

```text
封装 requests.get / requests.post
统一设置 timeout
自动解析 JSON 响应
如果传入 /predict URL，会自动截取 base_url
```

课堂解释：

```text
客户端不应该只靠 curl。
实际工程中通常会封装 Client SDK，让调用方更稳定地访问服务。
```

### 3.14 日志

核心文件：

```text
serving/logger.py
```

每次 `/predict` 请求会记录：

```text
request_id
path
status
input_shape
time_ms
error
```

日志示例：

```text
request_id=demo001 path=/predict status=200 input_shape=(4,) time_ms=1.62
```

课堂解释：

```text
日志用于排查问题。
当服务运行后，很多错误不是当场看到的，而是事后通过日志定位。
```

### 3.15 演示模型生成

如果当前目录没有 `model.json` 和 `weights.npz`，可以运行：

```bash
python examples/create_serving_demo_model.py --model_json model.json --model_npz weights.npz
```

该脚本会生成：

```text
model.json
weights.npz
```

生成的是一个简单 MLP：

```text
输入维度 4
Linear(4 -> 5)
ReLU
Linear(5 -> 3)
```

### 3.16 INT8 权重量化

为了覆盖“模型推理中的量化”教学点，新增了教学型 INT8 权重量化工具：

```text
hytorch/quantization.py
examples/create_int8_quantized_weights.py
```

当前 v1 采用对称 per-tensor INT8 量化：

```text
scale = max(abs(weight)) / 127
int8_weight = round(weight / scale)
restored_weight = int8_weight * scale
```

量化对象是 `.npz` 权重文件中的浮点数组。量化后会保存：

```text
原权重 key       -> int8 数组
原权重 key.scale -> float32 scale
原权重 key.dtype  -> 原始 dtype
```

生成 INT8 权重：

```bash
python examples/create_int8_quantized_weights.py --input weights.npz --output weights_int8.npz
```

用 INT8 权重启动 Serving：

```bash
python serving/server.py --model_json model.json --model_npz weights_int8.npz --quantized --host 127.0.0.1 --port 8000
```

为了让 INT8 体积变化更明显，还提供了中等规模 MLP 演示：

```bash
python examples/create_medium_mlp_model.py --output_dir .
```

它会生成：

```text
medium_mlp.json
medium_mlp_weights.npz
medium_mlp_weights_int8.npz
medium_mlp_input.json
```

模型结构：

```text
Linear(128 -> 256)
ReLU
Linear(256 -> 128)
ReLU
Linear(128 -> 10)
```

使用中等 MLP 的 INT8 权重启动：

```bash
python serving/server.py --model_json medium_mlp.json --model_npz medium_mlp_weights_int8.npz --quantized --host 127.0.0.1 --port 8000
```

说明：

```text
当前实现的是 INT8 权重存储量化。
Serving 加载时会把 int8_weight * scale 反量化回 float32，再复用现有 HyTorch 算子推理。
这能展示从 FP32 权重到 INT8 权重文件的量化流程，但还不是原生 INT8 matmul/conv kernel。
```

### 3.17 Serving 演示步骤

第一步，生成 demo 模型文件：

```bash
python examples/create_serving_demo_model.py --model_json model.json --model_npz weights.npz
```

第二步，可选生成 INT8 量化权重：

```bash
python examples/create_int8_quantized_weights.py --input weights.npz --output weights_int8.npz
```

第三步，启动 FP32 服务：

```bash
python serving/server.py --model_json model.json --model_npz weights.npz --host 127.0.0.1 --port 8000
```

或启动 INT8 权重量化服务：

```bash
python serving/server.py --model_json model.json --model_npz weights_int8.npz --quantized --host 127.0.0.1 --port 8000
```

看到下面输出说明启动成功：

```text
Running on http://127.0.0.1:8000
```

第四步，浏览器打开可视化页面：

```text
http://127.0.0.1:8000/demo
```

推荐演示顺序：

```text
点击 Refresh，确认 /ping 和 /health 正常
点击“正确示例”，再点击 Predict，观察流程高亮、预测结果、请求/响应 JSON 和 metrics
点击“错误示例”，再点击 Predict，观察错误 code/message 和 failed_requests 增加
```

第五步，保留 curl 作为接口真实性证明。新开终端测试 `/ping`：

```bash
curl http://127.0.0.1:8000/ping
```

第六步，测试 `/health`：

```bash
curl http://127.0.0.1:8000/health
```

第七步，测试 `/predict`：

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"request_id":"demo001","input":[0.1,0.2,0.3,0.4]}'
```

第八步，查看 `/metrics`：

```bash
curl http://127.0.0.1:8000/metrics
```

第九步，演示错误输入：

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"input":[]}'
```

### 3.18 Serving 测试

运行 Serving 测试：

```bash
python -m pytest serving/tests -v
```

当前验证结果：

```text
14 passed
```

覆盖内容：

```text
Predictor 加载 model.json + weights.npz
Predictor 本地预测稳定
未加载模型时 predict 会报错
/ping 正常返回
/health 返回模型状态
/predict 正常预测
/metrics 统计请求数和延迟
/demo 可视化页面和静态资源可访问
非法输入返回错误码
Client SDK 会使用 timeout 发送请求
server.py 可以用 python serving/server.py 直接运行
```

---

## 4. ONNX 与 Serving 的关系

ONNX 和 Serving 是两个互补模块：

| 模块 | 解决的问题 | 典型产物 |
| --- | --- | --- |
| ONNX | 模型如何变成标准格式 | `.onnx` 文件 |
| Serving | 模型如何被远程调用 | HTTP 接口 |

可以这样理解：

```text
ONNX 是“模型文件层”的部署能力
Serving 是“网络服务层”的部署能力
```

本项目当前 Serving v1 加载的是：

```text
model.json + weights.npz
```

不是直接加载 `.onnx`。这是为了课堂上更容易展示：

```text
模型结构如何描述
权重如何保存
Predictor 如何重建模型
HTTP 服务如何调用本地 Predictor
```

未来可以扩展为：

```text
Serving 支持 ONNX Runtime Predictor
   ↓
直接加载 .onnx
   ↓
通过 /predict 提供 ONNX 模型推理服务
```

---

## 5. 课堂报告推荐讲法

### 5.1 开场

可以这样讲：

```text
前面我们已经实现了 HyTorch 的计算图、前向传播、反向传播、优化器、训练流程和模型保存。
这次我继续实现两个更偏部署和工程化的模块：ONNX 和 Serving。
```

### 5.2 讲 ONNX

推荐表达：

```text
ONNX 部分解决的是模型格式标准化问题。
HyTorch 本身是动态计算图框架，模型在前向传播时产生计算图。
因此导出 ONNX 时，我们先给模型一个示例输入，执行一次 forward，
然后从输出变量沿 creator 链反向收集 Function，
再把 Function 映射成 ONNX Node，把参数映射成 initializer，
最后生成 .onnx 文件，并用 ONNX Runtime 验证输出一致。
```

可以展示：

```bash
python -m pytest tests/test_onnx_export.py -v
```

重点说：

```text
MLP 和 CNN 都能导出
ONNX Runtime 输出和 HyTorch 输出一致
支持动态 batch
支持模型 load/save/check
支持打印节点
支持简单节点新增和删除
支持 PyTorch 转 ONNX
支持自定义算子导出演示
```

### 5.3 讲 Serving

推荐表达：

```text
ONNX 解决的是模型文件格式问题，但还没有解决别人如何调用模型的问题。
Serving 模块把本地 predictor.predict(input) 封装成 HTTP 接口。
这样客户端通过网络请求就可以调用模型。
```

可以展示：

```bash
python serving/server.py --model_json model.json --model_npz weights.npz --host 127.0.0.1 --port 8000
```

然后依次展示：

```bash
curl http://127.0.0.1:8000/ping
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"request_id":"demo001","input":[0.1,0.2,0.3,0.4]}'
curl http://127.0.0.1:8000/metrics
```

### 5.4 结尾总结

可以这样总结：

```text
ONNX 模块说明我们的框架不仅能训练模型，还能把内部计算图导出成标准模型格式。
Serving 模块说明我们的模型不仅能在本地 Python 里预测，还能变成一个可通过网络访问的服务。
两者结合起来，形成了从自研框架、模型导出、推理验证到服务化调用的完整实验链路。
```

---

## 6. 当前已验证结果

ONNX 测试：

```bash
python -m pytest tests/test_onnx_export.py -v
```

结果：

```text
9 passed, 4 warnings
```

Serving 测试：

```bash
python -m pytest serving/tests -v
```

结果：

```text
13 passed
```

综合回归测试：

```bash
python -m pytest serving/tests tests/test_onnx_export.py tests/test_conv2d_gemm_cpu.py tests/test_gemm_blocked_packed.py -v
```

结果：

```text
28 passed, 4 warnings
```

说明：

```text
Serving 新增模块没有破坏 ONNX、Conv2d GEMM、GEMM blocked/packed 等已有功能。
```

---

## 7. 当前限制与后续扩展

### 7.1 ONNX 当前限制

```text
只支持单输入单输出
只导出推理图
不导出训练图和反向传播图
不支持 Transformer / Attention / Embedding / BMM / Mask
节点编辑只做教学型简单操作，不做复杂图优化和自动重连
自定义算子只演示导出，不实现 ONNX Runtime custom kernel
```

### 7.2 Serving 当前限制

```text
v1 只支持 JSON 描述的 MLP
不支持 CNN / Transformer 的 JSON 重建
暂不支持批量预测
暂不支持 TCP server/client
暂不支持并发压测
暂不支持多模型版本管理
暂不支持直接加载 .onnx
```

### 7.3 后续扩展方向

可以作为报告中的展望：

```text
Serving 支持 ONNX Runtime Predictor，直接加载 .onnx 模型
增加 /batch_predict 批量预测接口
增加 TCP server/client，理解底层 socket 通信
增加 benchmark_client.py，统计 QPS、P95 latency
增加多模型版本管理
增加 Web 页面调用 Serving
支持 CNN/Transformer 的 model.json 结构描述
```
