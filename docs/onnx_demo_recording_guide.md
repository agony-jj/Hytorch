# ONNX 模块录屏演示说明

这份文档给负责录制 ONNX 演示视频的同学使用。录屏目标不是展示网页，而是展示：

> HyTorch 模型可以导出为标准 `.onnx` 文件，并通过 ONNX Runtime 验证推理结果与 HyTorch 原始输出一致。

建议视频长度控制在 1 分钟到 2 分钟。

## 1. 这部分要证明什么

ONNX 模块主要证明三件事：

1. **HyTorch 模型可以导出成 ONNX 标准模型文件**。
2. **导出的 ONNX 模型可以被 ONNX Runtime 执行**。
3. **ONNX Runtime 输出与 HyTorch 原始输出基本一致**。

不要把 ONNX 讲成训练模块，也不要讲成提升准确率的模块。ONNX 解决的是模型格式标准化和跨框架部署问题。

## 2. 当前项目相关文件

| 文件 | 作用 |
|---|---|
| `hytorch/onnx.py` | ONNX 导出、加载、校验、节点查看、节点编辑 |
| `tests/test_onnx_export.py` | ONNX 功能测试 |
| `examples/onnx_advanced_demo.py` | ONNX 课堂演示脚本 |
| `docs/onnx_serving_implementation.md` | ONNX 与 Serving 详细实现文档 |
| `docs/onnx_serving_defense_qa.md` | ONNX 答辩问答 |

## 3. 演示前准备

进入项目根目录：

```bash
cd /Users/MR/Downloads/hytorch_gpu_transformer/hytorch_gpu_transformer
```

建议打开三个文件备用：

```text
hytorch/onnx.py
tests/test_onnx_export.py
examples/onnx_advanced_demo.py
```

录屏时可以把终端字体调大一点，方便老师看清楚命令和结果。

## 4. 推荐录屏流程

### 第 1 段：展示 ONNX 导出 API

打开 `hytorch/onnx.py`，找到 `export` 函数，或者在 PPT/代码窗口展示下面这个调用形式：

```python
hytorch.onnx.export(
    model,
    inputs,
    "model.onnx",
    input_names=("input",),
    output_names=("output",),
    opset_version=13,
    dynamic_batch=True,
)
```

旁白建议：

> ONNX 模块提供 `hytorch.onnx.export` 接口，可以把 HyTorch 模型导出为标准 `.onnx` 文件。由于 HyTorch 是动态计算图框架，导出时需要先给模型一个示例输入，执行一次 forward，然后从输出 Variable 沿 creator 链收集计算节点。

### 第 2 段：运行 ONNX 测试

在终端运行：

```bash
python -m pytest tests/test_onnx_export.py -q
```

当前真实测试结果：

```text
9 passed, 4 warnings
```

录屏时让最后一行结果停留 2 到 3 秒。

旁白建议：

> 这里运行 ONNX 功能测试。测试覆盖 MLP 导出、CNN 导出、dynamic batch、ONNX Runtime 输出一致性、节点查看、节点编辑、PyTorch 转 ONNX 和自定义算子节点导出。测试通过说明导出的 ONNX 模型结构合法，并且推理结果与原始 HyTorch 模型一致。

说明：

> 4 个 warnings 来自 PyTorch ONNX 导出接口的弃用提示，不影响实验正确性。

### 第 3 段：运行课堂演示脚本

在终端运行：

```bash
python examples/onnx_advanced_demo.py
```

这个脚本会输出 5 个部分：

```text
1. HyTorch export, load, check, save
2. Print ONNX node information
3. Add and remove an ONNX Identity node
4. PyTorch to ONNX with dynamic batch
5. PyTorch custom symbolic operator export
```

录屏重点停在第 2 段和第 3 段，也就是节点信息输出。

旁白建议：

> 演示脚本首先把 HyTorch MLP 导出为 ONNX，然后调用 load、check 和 save 验证模型文件。接着打印 ONNX 图中的节点信息，可以看到模型中的计算被转换成 ONNX 节点。后面还演示了新增和删除 Identity 节点，说明我们不仅能导出 ONNX，也能对 ONNX 图做基础检查和编辑。

### 第 4 段：展示导出流程图

如果录 PPT 页面，可以展示下面的流程：

```text
示例输入 inputs
   ↓
执行 model(inputs)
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

旁白建议：

> HyTorch 的计算图是在运行时动态产生的。导出器通过一次前向传播获得输出 Variable，再沿着 creator 链找到参与计算的 Function，并按拓扑顺序转换成 ONNX 静态图。模型参数会被保存为 ONNX initializer，最终生成标准 ONNX 模型。

## 5. 视频推荐结构

建议视频按照下面顺序录：

| 时间 | 画面 | 讲什么 |
|---|---|---|
| 0-10 秒 | 展示 `hytorch.onnx.export` API | ONNX 模块用于导出标准模型格式 |
| 10-35 秒 | 运行 `pytest tests/test_onnx_export.py -q` | 测试验证 MLP/CNN 导出和 Runtime 一致性 |
| 35-70 秒 | 运行 `examples/onnx_advanced_demo.py` | 展示导出、检查、节点信息、节点编辑 |
| 70-90 秒 | 展示导出流程图或 PPT | 总结动态图到 ONNX 静态图的转换流程 |

## 6. PPT 推荐页

### 第 1 页：ONNX 模块作用

标题：

> ONNX 模块：HyTorch 模型导出为标准模型格式

内容：

```text
HyTorch Model
    ↓
Dynamic Computation Graph
    ↓
ONNX Static Graph
    ↓
ONNX Runtime Verification
```

页面结论：

> ONNX 模块使 HyTorch 模型具备跨框架、跨推理引擎部署的能力。

### 第 2 页：ONNX 导出流程

放流程图：

```text
forward 追踪动态图 -> 收集 Function -> 映射 ONNX Node -> 保存 .onnx -> Runtime 校验
```

可以配一句：

> HyTorch 是动态计算图，因此导出 ONNX 时需要先执行一次前向传播，再根据实际计算路径生成静态 ONNX 图。

### 第 3 页：实验验证结果

放表格：

| 验证项 | 结果 |
|---|---|
| MLP 导出 ONNX | ONNX Runtime 输出与 HyTorch 一致 |
| CNN 导出 ONNX | ONNX Runtime 输出与 HyTorch 一致 |
| Dynamic batch | 支持不同 batch size 推理 |
| ONNX load / save / check | 支持 |
| 节点信息打印 | 支持 |
| 新增 / 删除节点 | 支持 Identity 节点编辑 |
| PyTorch 转 ONNX | 支持 |
| 自定义算子导出 | 支持 custom domain 节点导出 |

页面结论：

> ONNX 测试结果为 9 passed，说明当前 ONNX 导出与校验链路可用。

## 7. 可直接使用的旁白稿

可以照着读：

> 本模块实现的是 HyTorch 模型到 ONNX 标准格式的导出。HyTorch 是动态计算图框架，模型只有在执行 forward 时才会生成具体计算路径。因此 ONNX 导出时，我们先输入一个示例张量执行前向传播，然后从输出 Variable 出发，沿 creator 链反向收集参与计算的 Function，再按照拓扑顺序转换成 ONNX 节点。
>
> 导出后，模型参数会作为 ONNX initializer 保存，最终生成 `.onnx` 文件。为了验证导出是否正确，我们使用 ONNX Runtime 执行导出的模型，并和 HyTorch 原始模型输出进行对比。测试中 MLP 和 CNN 的 ONNX Runtime 输出都与 HyTorch 输出保持一致。
>
> 另外，模块还支持 ONNX 模型 load、save、check、节点信息打印、简单节点新增和删除、PyTorch 模型转 ONNX，以及自定义算子节点导出演示。这说明 HyTorch 模型已经具备导出为通用模型格式的能力。

## 8. 答辩问答准备

### Q1：ONNX 模块是用来干什么的？

ONNX 模块用于把 HyTorch 内部模型导出为标准 `.onnx` 文件，使模型可以被 ONNX Runtime 等通用推理引擎读取和执行。

### Q2：为什么导出 ONNX 要先跑一次 forward？

因为 HyTorch 是动态计算图框架，只有执行 forward 后才知道这次模型实际经过了哪些 Function。导出器需要根据这次计算路径收集节点，再转换成 ONNX 静态图。

### Q3：怎么证明导出的 ONNX 是正确的？

通过 ONNX Runtime 运行导出的 `.onnx` 模型，然后把输出和 HyTorch 原始模型输出做数值对比。如果二者在误差范围内一致，说明导出图的语义是正确的。

### Q4：ONNX 和 Serving / gRPC 是什么关系？

ONNX 解决的是模型格式标准化问题，产物是 `.onnx` 文件；Serving 和 gRPC 解决的是模型如何被外部系统调用的问题。二者是互补关系。

### Q5：当前 Serving 是否直接加载 ONNX？

不要说已经直接加载 ONNX。更稳妥的说法是：

> 当前 ONNX 模块主要完成导出和 Runtime 校验；Serving/gRPC 是模型服务调用层。后续可以进一步扩展 ONNX Runtime Predictor，让服务端直接加载 `.onnx` 文件进行推理。

### Q6：自定义算子导出是什么意思？

当前演示的是把 PyTorch custom symbolic 导出成 ONNX 图里的自定义 domain 节点，说明 ONNX 图中能表达自定义算子。但这不等于已经实现 ONNX Runtime 自定义 kernel。

## 9. 不要这样说

不要说：

> ONNX 提高了模型准确率。

正确说法：

> ONNX 不改变模型准确率，它解决的是模型格式转换和跨推理引擎部署问题。

不要说：

> ONNX Runtime 一定比 HyTorch 快。

正确说法：

> 本演示重点是验证导出模型的结构和输出一致性，不以速度作为主要结论。

不要说：

> Serving 已经直接加载 ONNX。

正确说法：

> 当前 Serving/gRPC 和 ONNX 是两个模块，后续可以进一步结合。

## 10. 录制完成检查清单

录完前确认视频里出现了这些画面：

| 检查项 | 是否出现 |
|---|---|
| `hytorch.onnx.export` API |  |
| `python -m pytest tests/test_onnx_export.py -q` |  |
| `9 passed, 4 warnings` 测试结果 |  |
| `python examples/onnx_advanced_demo.py` |  |
| ONNX 节点信息输出 |  |
| 新增 / 删除 Identity 节点演示 |  |
| 说明 ONNX Runtime 与 HyTorch 输出一致 |  |
| 说明 ONNX 不负责提升准确率 |  |

## 11. 最终总结句

视频最后可以这样收尾：

> 通过 ONNX 模块，HyTorch 模型可以从框架内部动态计算图导出为标准 ONNX 静态图，并通过 ONNX Runtime 校验推理结果一致性。这说明 HyTorch 不仅能完成模型训练和推理，也具备了模型格式标准化和跨平台部署的基础能力。

