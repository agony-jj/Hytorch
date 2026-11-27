# Master Agent 接口说明

## 输入

Master 接收用户最初的自然语言任务描述，以及可选的后续补充和默认设置许可。模块能力 Profile 由系统加载，不属于用户任务输入。字段及结构约束见 [input.schema.json](input.schema.json)。

首次提交：

```json
{
  "user_text": "训练一个 CNN 模型，用于手写数字识别。",
  "supplements": null,
  "default_policy": "undecided"
}
```

用户允许后续模块使用默认设置：

```json
{
  "user_text": "帮我训练一个模型。",
  "supplements": null,
  "default_policy": "allowed"
}
```

用户拒绝默认设置并补充要求：

```json
{
  "user_text": "帮我训练一个模型。",
  "supplements": ["使用 CNN 进行手写数字识别。"],
  "default_policy": "declined"
}
```

示例表达输入数据的组织方式，是否需要补充由 Master 的实际判断决定。`supplements` 和 `default_policy` 可以省略；Schema 中的 `default` 不会自动填充值。相关程序处理建议见 [程序设计建议](../program_design_notes.md)。

## 输出

输出定义见 [output.schema.json](output.schema.json)。`ready` 结果交给 Scheduler；其他状态交给交互程序处理。相同的原文片段可以作为多个模块的依据；PS 在训练前启用，其状态为 `on` 或 `off`。以下为结构示例，具体摘要由实际识别结果决定。

启用的 `modules.benchmark` 可以提供 `requirements`，其中 `task` 和 `dataset` 为对象，`metrics` 和 `visualization` 为数组。Master 提取用户明确要求，数据路径须可在 `evidence` 中找到。未指定的字段可以省略，明确关闭图表使用 `visualization: []`。Scheduler 将字段和顶层 `default_policy` 交给 Benchmark，由 Benchmark 选择配置和校验兼容性。[Benchmark 交接说明](../benchmark/README.md#scheduler-联调)

可以执行：

```json
{
  "schema_version": "1.0", "status": "ready", "primary_intent": "train", "default_policy": "undecided",
  "shared_context": {"raw_input": "训练CNN用于手写数字识别", "summary": "训练手写数字识别模型"},
  "modules": {
    "benchmark": {"activation": "on", "context_summary": "手写数字识别", "evidence": ["手写数字识别"], "trigger": null, "requirements": {"task": {"type": "image_classification", "description": "手写数字识别"}}},
    "training_builder": {"activation": "on", "context_summary": "训练CNN用于手写数字识别", "evidence": ["训练CNN", "手写数字识别"], "trigger": null},
    "transfer_learning": {"activation": "off", "context_summary": "", "evidence": [], "trigger": null},
    "gpu_monitor": {"activation": "off", "context_summary": "", "evidence": [], "trigger": null},
    "operator_optimization": {"activation": "off", "context_summary": "", "evidence": [], "trigger": null},
    "ps_training": {"activation": "off", "context_summary": "", "evidence": [], "trigger": null},
    "reporter": {"activation": "on", "context_summary": "", "evidence": [], "trigger": null}
  },
  "clarification": null
}
```

任务意图不明，需要重新描述：

```json
{
  "schema_version": "1.0", "status": "needs_rephrase", "primary_intent": "unknown", "default_policy": "undecided",
  "shared_context": {"raw_input": "帮我处理一下", "summary": "无法判断任务"},
  "modules": {},
  "clarification": {"kind": "intent_unclear", "message": "请重新描述希望完成的任务。", "affected_modules": [], "missing_aspects": ["总体任务目标"]}
}
```

任务明确但信息不足：

```json
{
  "schema_version": "1.0", "status": "needs_more_info", "primary_intent": "train", "default_policy": "undecided",
  "shared_context": {"raw_input": "帮我训练一个模型", "summary": "训练模型"},
  "modules": {},
  "clarification": {"kind": "insufficient_context", "message": "请补充任务信息，或允许后续模块使用默认设置。", "affected_modules": ["training_builder"], "missing_aspects": ["任务、数据或网络线索"]}
}
```

原有 `docs/autopilot_master_v1.schema.json` 暂时保留以兼容现有文档；本目录为新接口说明的维护位置，后续应统一引用并移除重复维护。
