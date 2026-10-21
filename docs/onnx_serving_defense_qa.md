# ONNX 与 Serving 答辩问答清单

## 1. 总体类问题

### Q1：你们这部分主要做了什么？

短答：

```text
我们做了两个模块：ONNX 导出和 Serving 服务化。
ONNX 负责把 HyTorch 模型导出成标准模型格式；
Serving 负责把本地模型预测封装成 HTTP 服务，让浏览器或另一台电脑可以调用。
```

展开：

```text
ONNX 部分证明 HyTorch 的计算图可以转换成标准静态图，并用 ONNX Runtime 验证推理一致性。
Serving 部分证明训练好的模型不只是在本地 Python 里调用，还能通过 /predict 接口远程访问。
```

### Q2：ONNX 和 Serving 是什么关系？

短答：

```text
ONNX 解决模型格式问题，Serving 解决模型调用问题。
```

展开：

```text
ONNX 是模型文件层的部署能力，产物是 .onnx 文件；
Serving 是服务接口层的部署能力，产物是 HTTP API。
二者互补，不是替代关系。
```

### Q3：为什么要做这两个模块？

短答：

```text
因为一个深度学习框架不能只停留在训练和本地推理，还需要考虑模型如何导出、如何部署、如何被其他程序调用。
```

展开：

```text
ONNX 让模型具备跨框架、跨推理引擎的可能；
Serving 让模型具备网络访问能力；
这两部分把 HyTorch 从“本地实验框架”推进到“可部署、可调用的模型系统”。
```

---

## 2. ONNX 原理类问题

### Q4：ONNX 是什么？

短答：

```text
ONNX 是一种开放的神经网络模型交换格式，用来描述模型的计算图、输入输出、节点和参数。
```

展开：

```text
不同框架有不同的内部模型表示。ONNX 提供一种中间格式，
使模型可以从一个框架导出，再交给 ONNX Runtime 或其他推理引擎执行。
```

### Q5：为什么 HyTorch 导出 ONNX 需要先跑一次 forward？

短答：

```text
因为 HyTorch 是动态计算图框架，计算图是在 forward 过程中生成的。
```

展开：

```text
只有给模型一个示例输入并执行一次前向传播，才能知道这次模型实际经过了哪些 Function。
导出器从输出 Variable 出发，沿 creator 链反向收集 Function，再转换成 ONNX 节点。
```

### Q6：什么是 creator 链？

短答：

```text
creator 链记录了一个 Variable 是由哪个 Function 生成的。
```

展开：

```text
例如 y = relu(linear(x))，输出 y 的 creator 是 ReLU，
ReLU 的输入又来自 Linear。
从最终输出一路往前追 creator，就能还原这次前向传播的计算图。
```

### Q7：动态图如何变成 ONNX 静态图？

短答：

```text
先通过 forward 得到动态图，再把 Function 按拓扑顺序转换成 ONNX Node。
```

展开流程：

```text
输入样例
   ↓
执行 forward
   ↓
得到输出 Variable
   ↓
从输出沿 creator 链收集 Function
   ↓
按 generation 排序
   ↓
Function -> ONNX Node
   ↓
Parameter -> initializer
   ↓
生成 ONNX graph
```

### Q8：Parameter 在 ONNX 里对应什么？

短答：

```text
Parameter 会被导出成 ONNX initializer。
```

展开：

```text
initializer 可以理解为 ONNX 图中的常量权重，比如 Linear 的 W、b，Conv2d 的卷积核和偏置。
这些不是运行时输入，而是模型文件里自带的参数。
```

### Q9：目前支持哪些 ONNX 算子？

短答：

```text
支持 MLP/CNN 推理常用算子，例如 Linear、MatMul、Conv2d、ReLU、Sigmoid、Tanh、Pooling、Reshape、Transpose 和基础四则运算。
```

展开：

```text
Linear 映射为 Gemm 或 MatMul；
Conv2d 映射为 Conv；
Pooling 映射为 MaxPool；
AveragePooling 映射为 AveragePool；
激活函数映射到对应 ONNX 激活节点。
```

### Q10：遇到不支持的算子怎么办？

短答：

```text
会抛出清晰的 UnsupportedONNXOpError，而不是静默失败。
```

展开：

```text
比如 SoftmaxCrossEntropy 这类训练 loss 不在 v1 推理导出范围内，
导出器会明确提示该 Function 暂不支持 ONNX export v1。
```

### Q11：动态 batch 是怎么实现的？

短答：

```text
导出时把输入和输出 shape 的第 0 维标记成 batch。
```

展开：

```text
例如用 batch=2 的样例导出模型，ONNX 里第 0 维不是固定的 2，而是动态维度 batch。
因此导出的模型可以用 batch=3 或其他 batch 进行推理。
```

### Q12：为什么要用 ONNX Runtime 校验？

短答：

```text
因为导出成功不代表结果正确，必须用 ONNX Runtime 跑一次推理，对比 HyTorch 原始输出。
```

展开：

```text
测试中会分别运行 HyTorch 和 ONNX Runtime，
然后比较两个输出是否在误差范围内一致。
这证明导出的 ONNX 图语义是正确的。
```

### Q13：ONNX 节点新增和删除有什么意义？

短答：

```text
这是为了课堂展示 ONNX 图可以被检查和简单编辑。
```

展开：

```text
当前只做教学型工具，例如添加 Identity 节点、删除一个不会破坏结构的节点。
它不是工业级图优化器，也不做复杂自动重连。
删除后会调用 onnx.checker 检查模型是否合法。
```

### Q14：PyTorch 转 ONNX 和 HyTorch 转 ONNX 有什么区别？

短答：

```text
PyTorch 转 ONNX 是调用 torch.onnx.export；
HyTorch 转 ONNX 是我们自己实现动态图追踪和节点映射。
```

展开：

```text
PyTorch 已经有成熟导出器，我们只是封装；
HyTorch 是自研框架，需要自己收集 Function 图、生成 ONNX Node 和 initializer。
```

### Q15：自定义算子实现了吗？

短答：

```text
实现的是自定义算子导出演示，不是 Runtime 执行内核。
```

展开：

```text
测试中可以把 PyTorch custom symbolic 导出成 ONNX 图里的自定义 domain 节点。
但如果要让 ONNX Runtime 真正执行这个自定义算子，还需要实现 custom kernel，这属于后续扩展。
```

---

## 3. Serving 原理类问题

### Q16：Serving 是什么？

短答：

```text
Serving 是把本地模型预测函数封装成网络服务。
```

展开：

```text
原来只能在 Python 里调用 predictor.predict(input)，
现在可以通过 HTTP POST /predict 调用模型。
浏览器、curl、Client SDK 或另一台电脑都可以访问。
```

### Q17：Serving 的整体架构是什么？

短答：

```text
model.json + weights.npz -> Predictor -> Flask Server -> HTTP API -> Client
```

展开：

```text
model.json 描述模型结构；
weights.npz 保存模型权重；
Predictor 负责加载模型并执行预测；
Flask Server 负责接收请求、校验输入、调用 Predictor、返回 JSON；
Client 或浏览器负责发起请求。
```

### Q18：为什么要先做 Predictor？

短答：

```text
因为 Predictor 是模型推理逻辑和网络服务逻辑之间的分界线。
```

展开：

```text
如果没有 Predictor，HTTP 路由里会混杂模型加载、预处理、推理和响应构造。
封装 Predictor 后，服务端只需要调用 predictor.predict(input)，代码更清晰，也更容易测试。
```

### Q19：Serving 现在加载的是什么模型？

短答：

```text
Serving v1 加载的是 model.json + weights.npz 描述的 MLP 模型。
```

展开：

```text
model.json 描述输入维度、Linear 层、激活函数；
weights.npz 保存每一层的 W 和 b。
Predictor 根据 JSON 重建 HyTorch MLP，再加载权重。
```

### Q20：Serving 现在直接加载 ONNX 吗？

短答：

```text
当前 v1 还不直接加载 ONNX。
```

展开：

```text
当前 Serving 主要展示 HyTorch 自己的模型结构和权重如何服务化。
后续可以扩展 ONNX Runtime Predictor，直接加载 .onnx 文件提供推理服务。
```

### Q21：为什么模型要在服务启动时加载，而不是每次请求加载？

短答：

```text
因为每次请求都加载模型会很慢，也浪费资源。
```

展开：

```text
服务启动时加载一次模型；
后续每个 /predict 请求只做输入校验和前向推理。
这是模型服务常见设计。
```

---

## 4. HTTP 接口类问题

### Q22：有哪些接口？

短答：

```text
/demo、/ping、/health、/predict、/metrics。
```

展开：

```text
/demo 是浏览器可视化页面；
/ping 检查服务是否连通；
/health 检查模型是否加载成功；
/predict 执行模型预测；
/metrics 查看请求数量和耗时统计。
```

### Q23：/ping 和 /health 有什么区别？

短答：

```text
/ping 证明服务能连通，/health 证明模型状态正常。
```

展开：

```text
服务端进程可能启动成功，但模型文件路径错误、权重加载失败。
/ping 只能说明端口可访问；
/health 会返回 model_loaded、model_name、model_version 等信息。
```

### Q24：/predict 请求格式是什么？

短答：

```json
{
  "request_id": "demo001",
  "input": [0.1, 0.2, 0.3, 0.4]
}
```

展开：

```text
request_id 用来追踪请求；
input 是模型输入特征；
当前 demo MLP 的 input_size 是 4，所以 input 长度必须是 4。
```

### Q25：/predict 返回什么？

短答：

```json
{
  "code": 0,
  "message": "ok",
  "prediction": [0.12, 0.75, 0.13],
  "label": 1,
  "time_ms": 1.62
}
```

展开：

```text
prediction 是模型输出向量；
label 是 argmax 后的类别；
time_ms 是本次预测耗时；
code/message 是统一响应状态。
```

### Q26：为什么要有 request_id？

短答：

```text
用于追踪一次请求，方便日志和排查问题。
```

展开：

```text
服务运行后可能同时处理很多请求。
request_id 可以把客户端请求、服务端日志和响应结果关联起来。
```

### Q27：/metrics 有什么用？

短答：

```text
展示服务运行统计，体现可观测性。
```

展开：

```text
包括 total_requests、success_requests、failed_requests、avg_latency_ms 和 max_latency_ms。
它说明服务不只是能预测，还能观察运行状态。
```

### Q28：/metrics 为什么一开始是 0？

短答：

```text
因为 metrics 只统计 /predict 请求。
```

展开：

```text
刚启动服务时还没有预测请求，所以 total_requests 是 0。
调用一次 /predict 后，success_requests 或 failed_requests 才会增加。
```

### Q28-1：INT8 量化做了吗？

短答：

```text
做了教学型 INT8 权重量化。
```

展开：

```text
我们可以把 FP32 的 weights.npz 转成 weights_int8.npz。
量化时对每个浮点权重数组计算 scale，然后保存 int8 权重和 scale。
Serving 启动时加 --quantized，就可以加载 INT8 权重文件。
```

演示命令：

```bash
python examples/create_int8_quantized_weights.py --input weights.npz --output weights_int8.npz
python serving/server.py --model_json model.json --model_npz weights_int8.npz --quantized --host 127.0.0.1 --port 8000
```

如果要展示更明显的体积变化，可以使用中等规模 MLP：

```bash
python examples/create_medium_mlp_model.py --output_dir .
python serving/server.py --model_json medium_mlp.json --model_npz medium_mlp_weights_int8.npz --quantized --host 127.0.0.1 --port 8000
```

它的结构是：

```text
128 -> 256 -> 128 -> 10
```

### Q28-2：这是真正的 INT8 推理吗？

短答：

```text
当前是 INT8 权重存储量化，不是原生 INT8 kernel 推理。
```

展开：

```text
Serving 加载 INT8 权重时，会用 int8_weight * scale 反量化回 float32，
然后复用现有 HyTorch 的 Linear 等算子推理。
这已经能展示 FP32 到 INT8 权重文件的量化流程；
如果要做真正的 INT8 加速，还需要实现 INT8 matmul / conv kernel。
```

### Q28-3：INT8 量化的 scale 是怎么来的？

短答：

```text
使用对称量化，scale = max(abs(weight)) / 127。
```

展开：

```text
int8 的有效表示范围大约是 -127 到 127。
我们用权重绝对值最大值计算 scale，再把浮点权重除以 scale 后四舍五入并裁剪到 int8 范围。
反量化时再乘回 scale。
```

---

## 5. 错误处理与工程保障类问题

### Q29：输入错误会怎样？

短答：

```text
服务不会崩溃，会返回错误码和错误信息。
```

展开：

```text
例如 input 为空、缺少 input 字段、输入不是数字、维度不对，都会返回 4001 或 4002。
```

### Q30：错误码有哪些？

短答：

```text
0 成功；
4001 输入格式错误；
4002 输入维度错误；
4003 非 JSON 请求；
5001 预测失败；
5002 模型未加载；
5003 服务内部错误。
```

### Q31：为什么要做输入校验？

短答：

```text
因为服务端不能相信外部输入。
```

展开：

```text
网络请求来自外部程序，可能缺字段、类型错误、维度错误。
如果不校验，模型推理可能报错，甚至导致服务不可用。
```

### Q32：日志记录了什么？

短答：

```text
记录 request_id、路径、状态码、输入维度、耗时和错误信息。
```

展开：

```text
日志用于事后排查问题。
如果某次预测失败，可以根据 request_id 找到对应请求。
```

### Q33：为什么要设置客户端 timeout？

短答：

```text
网络请求可能卡住，timeout 可以避免客户端无限等待。
```

展开：

```text
本地函数调用通常不会考虑网络失败；
远程调用必须考虑服务端卡住、网络断开、连接失败等情况。
```

---

## 6. 浏览器 Demo 类问题

### Q34：这个网页是在做什么任务？

短答：

```text
它在演示一个模型预测服务调用任务。
```

展开：

```text
浏览器作为客户端输入 JSON，发送 POST /predict 请求；
服务端调用 HyTorch 模型完成推理；
最后把 prediction、label、time_ms 返回给页面展示。
```

### Q35：为什么要做浏览器页面，不只用 curl？

短答：

```text
curl 能证明接口存在，但页面更直观，适合课堂展示。
```

展开：

```text
页面可以同时看到输入、请求、响应、流程、预测结果和 metrics。
这比终端里看 JSON 更容易让老师理解完整服务链路。
```

### Q36：页面里的“服务调用流程”是什么意思？

短答：

```text
它展示一次预测请求从客户端到模型再回到客户端的过程。
```

流程：

```text
客户端输入
   ↓
HTTP 请求
   ↓
Predictor 封装
   ↓
HyTorch 模型
   ↓
JSON 响应
```

### Q37：页面里为什么还显示 HTTP 请求和响应？

短答：

```text
为了说明它不是假页面，而是在真实调用后端 HTTP 接口。
```

展开：

```text
左边显示浏览器发出的请求 JSON；
右边显示服务端返回的响应 JSON；
这能体现 Client / Server 和 HTTP 请求响应模型。
```

### Q38：页面里哪些是前端做的，哪些是后端做的？

短答：

```text
前端负责展示和发送请求，后端负责模型加载、输入校验和预测。
```

展开：

```text
前端 demo.js 调用 /ping、/health、/predict、/metrics；
后端 server.py 处理请求；
predictor.py 调用 HyTorch 模型。
```

---

## 7. 两台电脑与网络类问题

### Q39：两台电脑可以演示吗？

短答：

```text
可以，在同一个局域网下即可。
```

启动：

```bash
python serving/server.py --model_json model.json --model_npz weights.npz --host 0.0.0.0 --port 8000
```

另一台电脑访问：

```text
http://服务端局域网IP:8000/demo
```

### Q40：为什么不能用 127.0.0.1 给另一台电脑访问？

短答：

```text
127.0.0.1 只代表当前电脑自己。
```

展开：

```text
另一台电脑访问 127.0.0.1，只会访问它自己，不会访问服务端电脑。
要跨电脑访问，需要使用服务端的局域网 IP，例如 192.168.124.10。
```

### Q41：为什么要用 --host 0.0.0.0？

短答：

```text
让 Flask 监听所有网卡地址，允许局域网其他设备访问。
```

展开：

```text
如果只监听 127.0.0.1，服务只对本机开放；
监听 0.0.0.0 后，同一局域网的其他电脑可以通过服务端 IP 访问。
```

### Q42：现在可以公网访问吗？

短答：

```text
默认不可以，目前主要支持局域网演示。
```

展开：

```text
公网访问需要云服务器、内网穿透、路由器端口映射等额外部署。
课堂展示用局域网最稳定。
```

---

## 8. 测试与验证类问题

### Q43：ONNX 怎么验证正确性？

短答：

```text
用 ONNX Runtime 推理结果对比 HyTorch 原始输出。
```

展开：

```text
测试里对 MLP 和 CNN 都做了导出；
再用 ONNX Runtime 运行导出的模型；
最后用 rtol/atol 比较输出误差。
```

### Q44：Serving 怎么验证正确性？

短答：

```text
通过 Predictor 测试、接口测试、输入校验测试和 Client 测试验证。
```

展开：

```text
测试覆盖模型加载、本地预测、/ping、/health、/predict、/metrics、错误输入、Client SDK 和 /demo 页面。
```

### Q45：目前测试结果是什么？

短答：

```text
ONNX 测试 9 passed；
Serving 测试 14 passed；
综合回归 30 passed，4 warnings。
```

展开：

```text
4 warnings 来自 PyTorch ONNX 导出接口的版本提示，不影响实验正确性。
```

---

## 9. 局限与扩展类问题

### Q46：当前 ONNX 模块有什么局限？

短答：

```text
只支持 v1 推理导出，暂不支持 Transformer、Attention、Embedding、BMM、Mask 等复杂结构。
```

展开：

```text
当前重点是 MLP/CNN 推理部署。
训练图、loss、反向传播图和复杂动态序列暂不导出。
```

### Q47：当前 Serving 模块有什么局限？

短答：

```text
Serving v1 只支持 JSON 描述的 MLP，暂不支持批量预测、TCP、多模型版本和直接加载 ONNX；INT8 当前是权重存储量化，不是原生 INT8 kernel。
```

展开：

```text
当前目标是课堂必展示闭环，而不是工业级 serving 系统。
```

### Q48：后续最值得扩展什么？

短答：

```text
最值得扩展的是让 Serving 直接加载 .onnx，用 ONNX Runtime 做 Predictor。
```

展开：

```text
这样 ONNX 和 Serving 就能完全串起来：
HyTorch 导出 .onnx；
Serving 加载 .onnx；
ONNX Runtime 在服务端执行推理；
客户端通过 /predict 调用。
```

### Q49：为什么不直接用 TorchServe、Triton 或 KServe？

短答：

```text
因为课程目标是理解模型服务化原理，不是直接使用工业级平台。
```

展开：

```text
TorchServe、Triton、KServe 功能很强，但会引入 Kubernetes、多后端调度、模型仓库、GPU 集群等复杂度。
当前项目更适合用 Flask 手写最小 Serving，让同学理解 Client/Server、HTTP、JSON、Predictor、错误处理和 metrics。
```

### Q50：这个项目的最大价值是什么？

短答：

```text
它把深度学习框架从“能训练模型”推进到“能导出模型、能部署服务、能被远程调用”。
```

展开：

```text
ONNX 展示模型格式标准化；
Serving 展示模型服务化；
浏览器 Demo 展示模型服务调用过程；
测试展示工程保障。
这些合起来构成了一个完整的教学型部署闭环。
```

---

## 10. 答辩最后总结话术

可以用这一段收尾：

> 本阶段我们实现了 HyTorch 的 ONNX 导出和 Serving 服务化。ONNX 部分把 HyTorch 动态计算图转换成标准 ONNX 静态图，并通过 ONNX Runtime 验证推理一致性；Serving 部分把本地 Predictor 封装成 HTTP 模型服务，支持健康检查、预测接口、输入校验、错误码、日志、metrics 和浏览器可视化演示。这样，HyTorch 不仅能训练和推理，还具备了模型导出、服务部署和远程调用的能力。
