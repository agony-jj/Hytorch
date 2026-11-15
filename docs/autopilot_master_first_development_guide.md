# Autopilot Agent 首次开发指导文档：Master 意图识别与输出

## 1. 本次目标与边界

本次只完成从用户自然语言输入到 **Master 结构化输出** 的闭环。Master 识别总体目标、各模块是否需要参与，并整理共享语义上下文；输出供下一阶段的调度器使用。LLM 负责理解语言，程序负责校验格式、处理交互状态及执行固定规则。

本次交付包括：

1. 可执行的 Master 输出 Schema：[`autopilot_master_v1.schema.json`](autopilot_master_v1.schema.json)。
2. 意图理解入口、DeepSeek 模型适配、输出校验及信息不足时的交互状态处理。
3. 覆盖正常输入、模糊输入、默认设置确认和异常响应的测试样例。

本次不实现任务调度图、训练代码构建、子模块配置选择及实际训练。后续调度器采用预定义的**完整流程图**，只在 Master 返回 `ready` 后，依据 `modules` 中的激活状态启用或跳过节点。Master 不生成图，也不决定图上的依赖关系。

## 2. 模块职责

| 组件 | 本阶段职责 |
| --- | --- |
| Master LLM | 判断总体意图，识别模块参与意向，生成语义摘要和原文依据，指出不明确之处 |
| Master 程序 | 提供用户输入和交互状态，调用模型，校验与规范化响应，决定是否进入补充输入流程 |
| 子模块（后续开发） | 接收完整共享上下文及自身摘要，查询本模块 profile，解析要求并形成具体配置 |
| 调度器（后续开发） | 使用固定完整流程图，按激活状态、依赖与触发条件调度模块 |

### 2.1 子 Agent 能力 profile 库

意图识别前加载 [`agents.v1.json`](../autopilot/profiles/agents.v1.json)。每条 profile 描述模块的 `capabilities`（能做什么）、`context_to_capture`（应从用户输入提取什么）、`user_request_examples`（典型表达）和 `boundary`（与其他模块的职责边界）。Master 把这些能力描述提供给 LLM，让它根据用户要求匹配模块；用户无需说出 Agent 名称。

`base_intents` 供程序确定基础启用规则，不交给 LLM 决策。profile 文件经过版本、字段、模块 ID、重复项和基础意图覆盖校验后才能使用。这里的能力 profile **不包含**数据集、指标或训练参数的默认配置；那些是后续各子模块查询的配置 profile，属于另一层知识。

Master 不自行选定数据集、网络结构、batch size、学习率、优化器、指标等配置；但必须保留**用户已经明确给出的**名称、数值或偏好，并将其写入对应模块的语义上下文。例如用户要求使用 MNIST、评价准确率并绘制 loss 曲线时，这些要求归入 Benchmark 上下文，由 Benchmark 查询 profile、校验并输出最终选用内容。没有提及某模块不等于信息不足；若用户并未要求该能力，通常标为 `off`。

本版模块标识固定为：`benchmark`、`training_builder`、`transfer_learning`、`gpu_monitor`、`operator_optimization`、`ps_training`、`reporter`。这是 Master 与后续调度器之间的接口名称，不要求这些子模块在本阶段已有真实实现。

## 3. 输入与交互状态

Master 入口需要接收以下信息；这些是程序输入，不是让 LLM 自行推断的输出字段：

| 字段 | 含义 |
| --- | --- |
| `user_text` | 用户最初输入的原文 |
| `supplements` | 后续补充输入，按顺序与原文合并后重新理解；可以为空 |
| `default_policy` | `undecided`、`allowed`、`declined`；只能根据用户在界面的选择改变 |

程序向模型传入合并后的原文和当前 `default_policy`。`raw_input` 保留合并后的原文；摘要不能代替原文传给子模块。用户选择允许默认设置，仅表示允许后续模块在自身规则下采用默认配置，不代表 Master 选好了任何配置。

## 4. 输出 Schema

规范以同目录的 [JSON Schema](autopilot_master_v1.schema.json) 为准。外层字段如下：

| 字段 | 类型与要求 |
| --- | --- |
| `schema_version` | 固定为 `"1.0"` |
| `status` | `ready`、`needs_rephrase`、`needs_more_info` |
| `primary_intent` | `train`、`benchmark`、`monitor`、`optimize`、`report`、`unknown`；复合诉求由模块激活信息表达 |
| `default_policy` | 原样反映程序传入的用户选择，模型不能自行改成 `allowed` |
| `shared_context` | `raw_input` 为合并后的原文；`summary` 为不包含具体配置决策的总体意图摘要 |
| `modules` | `ready` 时必须包含全部七个模块；其他状态必须是空对象 |
| `clarification` | `ready` 时为 `null`；需要用户输入时给出原因、受影响模块和缺少的信息 |

每个模块的结构为：

| 字段 | 含义 |
| --- | --- |
| `activation` | `on`、`off`、`conditional`。表示参与意向，不表示已执行 |
| `context_summary` | 按模块职责整理的**用户要求摘要**，不是该模块最终选择的配置；`off` 时为空字符串 |
| `evidence` | 支撑该摘要的用户原话连续片段，用于追溯和核对；`off` 时为空数组。由基础路由自动启用、且用户未提出该模块专属要求时，可为空数组 |
| `trigger` | 仅 `conditional` 时填写 `resource_pressure` 或 `training_anomaly`；否则为 `null` |

`trigger` 是可供后续调度器识别的事件类型，不能让模型编造任意事件或阈值。第一版只支持上述两种条件；遇到无法映射的条件，应请求补充，而非猜测。

**上下文归属：**Benchmark 接收任务类型、数据集/来源/划分、评价指标、可视化和 benchmark 对比等要求；训练构建接收网络、数据处理、训练参数、优化器和代码构建等要求。Master 只转述用户已表达的内容。所有激活模块还会收到完整的 `shared_context.raw_input`，以便核对摘要；训练构建应使用 Benchmark 的结构化输出作为数据集、指标和可视化选择的依据，避免重复作出互相矛盾的选择。

例如输入“用 MNIST 做分类训练，报告准确率和 F1，画 loss 曲线”，Benchmark 的片段应类似：

```json
{
  "activation": "on",
  "context_summary": "用户要求使用 MNIST 做分类训练，评价准确率和 F1，并绘制 loss 曲线。",
  "evidence": ["用 MNIST 做分类训练", "报告准确率和 F1", "画 loss 曲线"],
  "trigger": null
}
```

若用户只说“训练分类模型”，Benchmark 摘要可以记录分类任务，但不能在 Master 阶段自行填入 MNIST、准确率或某种图表。

### 4.1 `ready` 示例

输入：“用图像分类任务训练一个模型，先选合适的 benchmark。训练时如果显存紧张，就考虑算子优化，并在结束后给我报告。”假设用户已选择允许默认设置：

```json
{
  "schema_version": "1.0",
  "status": "ready",
  "primary_intent": "train",
  "default_policy": "allowed",
  "shared_context": {
    "raw_input": "用图像分类任务训练一个模型，先选合适的 benchmark。训练时如果显存紧张，就考虑算子优化，并在结束后给我报告。",
    "summary": "进行图像分类训练，先选择 benchmark；训练时关注显存，必要时考虑算子优化，最后生成报告。"
  },
  "modules": {
    "benchmark": {
      "activation": "on",
      "context_summary": "训练前选择适合图像分类任务的 benchmark。",
      "evidence": ["先选合适的 benchmark"],
      "trigger": null
    },
    "training_builder": {
      "activation": "on",
      "context_summary": "构建图像分类训练。",
      "evidence": ["用图像分类任务训练一个模型"],
      "trigger": null
    },
    "transfer_learning": {
      "activation": "off",
      "context_summary": "",
      "evidence": [],
      "trigger": null
    },
    "gpu_monitor": {
      "activation": "on",
      "context_summary": "训练时关注显存是否紧张。",
      "evidence": ["训练时如果显存紧张"],
      "trigger": null
    },
    "operator_optimization": {
      "activation": "conditional",
      "context_summary": "仅在显存紧张时考虑算子优化。",
      "evidence": ["如果显存紧张，就考虑算子优化"],
      "trigger": "resource_pressure"
    },
    "ps_training": {
      "activation": "off",
      "context_summary": "",
      "evidence": [],
      "trigger": null
    },
    "reporter": {
      "activation": "on",
      "context_summary": "训练结束后生成报告。",
      "evidence": ["在结束后给我报告"],
      "trigger": null
    }
  },
  "clarification": null
}
```

### 4.2 信息较少的示例

输入“帮我训练一个模型”、`default_policy=undecided` 时，用户目标明确，但训练构建所需的任务描述不足：

```json
{
  "schema_version": "1.0",
  "status": "needs_more_info",
  "primary_intent": "train",
  "default_policy": "undecided",
  "shared_context": {
    "raw_input": "帮我训练一个模型",
    "summary": "用户希望训练模型。"
  },
  "modules": {},
  "clarification": {
    "kind": "insufficient_context",
    "message": "可以补充训练任务或数据的信息；也可以允许相关模块采用默认设置。",
    "affected_modules": ["training_builder"],
    "missing_aspects": ["训练任务或数据的信息"]
  }
}
```

这里只指出哪一方面信息不足，不选择子模块的默认项。现阶段尚未设计各模块的默认配置，界面**不打印具体默认设置**。正式版本待模块 profile 定义完成后，再展示相应的默认模式选项。

## 5. 输入判断流程

1. 程序合并 `user_text` 与已有 `supplements`，检查空输入，并把文本与 `default_policy` 交给 Master。
2. 若总体目标无法辨认，输出 `needs_rephrase`、`primary_intent=unknown`、空 `modules`，提示重新描述目标；不进入调度。
3. 若总体目标明确，先判断用户是否明确要求、否定或有条件地要求某模块。未提及的模块通常为 `off`，不能仅因缺少模块细节就逐个追问。
4. 若已涉及的方面信息不足，且用户未允许默认设置，输出 `needs_more_info`，明确列出受影响模块和缺少的信息。界面让用户选择“允许使用默认设置”或“继续补充输入”。
5. 若用户补充输入，程序保留原文、追加补充并重新执行判断。若选择允许默认设置，程序将 `default_policy` 改为 `allowed` 后重新判断。若拒绝默认设置，保持 `declined`，继续等待补充信息。
6. 信息足够，或用户已允许将未说明部分交给模块处理时，输出 `ready`。程序校验 Schema 和附加不变量后，才可交给后续调度器。

`allowed` 不是强制所有模块使用默认配置。激活的模块仍接收共享上下文及自身摘要；其 LLM 提取本模块要求，再由模块程序依据 profile 和校验规则选择默认或定制配置。具体选择留到子模块开发阶段。

### 5.1 程序必须执行的附加校验

JSON Schema 之外，还需检查：

- `default_policy` 与本次程序输入完全一致；模型无权改变用户选择。
- `shared_context.raw_input` 与实际合并输入完全一致。
- 每条 `evidence` 都是 `raw_input` 中的原文片段；不得生成不存在的引文。
- `ready` 至少有一个 `on` 或 `conditional` 模块，且不能把用户明确否定的模块设为启用。
- `needs_rephrase` 仅用于总体意图不明；`needs_more_info` 必须指出受影响模块，不输出任何模块的具体配置。
- `conditional` 仅使用已注册的触发事件；无法映射时走补充输入流程。

实现时，模型先返回内部语义提取 JSON，程序再生成上述 Master 输出。模型响应若不是完整 JSON、内部语义协议不合规，或最终输出不符合 Schema 与附加校验，可在**同一次输入**上按固定次数重试一次；仍失败则返回明确的模型/校验错误，不将错误结果送入调度器。API 失败不是用户意图不明，不能伪装成 `needs_rephrase`。

## 6. 模型接入与密钥处理

- 平台：DeepSeek 官方；模型 ID 固定为 `deepseek-flash`，通过 `thinking={"type":"disabled"}` 使用非思考模式。
- 使用 OpenAI 兼容的 Chat Completions 接口，`base_url` 为 `https://api.deepseek.com`；请求启用 JSON 模式 `response_format={"type":"json_object"}`，仍须由程序校验完整 JSON 和本地 Schema。
- API Key 在启动前仅通过当前 PowerShell 会话的 `$env:DEEPSEEK_API_KEY` 提供；程序运行时从环境变量读取，不再次询问，不设命令行明文参数，也不在屏幕打印密钥。没有 Key 时给出可理解的提示并停止在线调用。
- 单元测试使用模拟模型响应，不需要真实 Key；在线冒烟测试由开发者在启动前设置当前会话的环境变量后执行。
- 请求中只放意图识别所需的文本与 Schema 约束。输出、调试记录和异常信息不得包含 API Key。

模型 ID、接口和 JSON 模式参考 DeepSeek 的[模型中心](https://api-docs.deepseek.com/quick_start/pricing)、[Chat Completions 文档](https://api-docs.deepseek.com/api/create-chat-completion)与[JSON 模式文档](https://api-docs.deepseek.com/guides/json_mode)。平台能力和模型可用性可能变化，在线测试时以平台实际响应为准。

## 7. 测试设计

测试应区分**不联网的确定性测试**与**使用真实模型的少量冒烟测试**。前者验证程序和 Schema，后者检查提示词在真实输入上的表现。

表中未特别注明时，预期 `ready` 的用例使用 `default_policy=allowed`，用于单独检验模块路由；信息不足类用例使用 `default_policy=undecided`。这两个维度要分别测试，避免把“需要询问默认许可”误判为模块路由错误。

| 场景 | 输入示例 | 关键断言 |
| --- | --- | --- |
| 总体意图不明 | “帮我处理一下” | `needs_rephrase`、`unknown`、`modules={}` |
| 空输入 | 空字符串或只有空白 | 进入重新输入流程，不调用模型或调度器 |
| 训练信息较少 | “帮我训练一个模型” | `needs_more_info`；指出 `training_builder`；不打印具体默认项 |
| 接受默认 | 上例后选择允许默认设置 | `default_policy=allowed`；重新判断后可 `ready`；不产生具体训练参数 |
| 拒绝默认并补充 | 上例后补充“做图像分类，用我已有的数据” | 原输入与补充均保留；重新判断；不丢失已明确意图 |
| 明确训练与 benchmark | “训练图像分类模型，先跑 benchmark” | 对应模块为 `on`，不相关模块为 `off` |
| 未点名 Agent 的 Benchmark 要求 | “用 MNIST 训练，报告 F1，画 loss 曲线” | 参照能力 profile 将数据集、指标和可视化要求归入 `benchmark.context_summary`，`evidence` 对应原文 |
| 条件优化 | “显存紧张时再优化算子” | `operator_optimization=conditional`，触发事件为 `resource_pressure` |
| 明确否定 | “只训练，不要迁移学习” | `transfer_learning=off`，即使提示词有“迁移学习”字样 |
| 多个意图 | “训练并在结束后生成报告” | 以训练为主意图，同时激活 `reporter` |
| 未支持的条件 | “需要时自动处理一下” | 不编造触发事件；请求补充或要求重述 |
| 模型返回非法 JSON | 缺少括号或输出被截断 | 固定次数重试；失败后明确报错，不进入调度 |
| 模型返回伪造依据 | `evidence` 不在原文内 | 附加校验失败，不进入调度 |
| 模型擅自允许默认 | 输入政策为 `undecided`，输出为 `allowed` | 校验失败；用户选择不得被覆盖 |
| 在线接口失败 | 超时、鉴权或模型不可用 | 输出接口错误，不归类为用户意图不明；Key 不出现在日志中 |

测试样例应保存预期 `status`、`primary_intent`、关键模块激活值和交互结果。对真实模型输出，不要求摘要逐字一致，但必须满足 Schema、原文依据和关键路由断言。

## 8. 验收标准

1. 提供可独立读取的 Schema 和文档；`ready` 输出包含全部固定模块，阻塞状态不能被调度。
2. 上表中的确定性测试全部通过；真实模型冒烟测试覆盖正常训练、意图不明、信息不足及条件优化四类输入。
3. 信息不足时能区分“目标不明”与“目标明确但描述较少”；后者列出受影响模块并提供补充/允许默认两条交互路径。
4. 用户补充信息后保留此前输入；用户允许默认设置后只传递许可，不生成具体配置；未设计的默认项不展示。
5. Master 不输出具体训练参数或未经注册的触发事件；无效模型响应和接口错误不会进入后续调度。
6. API Key 从当前进程环境变量读取，不出现在源码、持久化文件、程序输出及真实密钥测试夹具中。
7. 意图识别请求包含已校验的子 Agent 能力 profile；更改 profile 中的基础意图映射后，程序路由按新映射变化，且最终输出仍符合 v1 Schema。

完成这些内容后，再开始 mock 子模块与调度器开发。届时调度器以固定完整流程图为基础，对 `ready` 输出中的 `on`、`off`、`conditional` 节点分别启用、跳过或等待事件。
