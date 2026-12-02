"""Master Agent: semantic extraction in the model, routing rules in Python."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from .contracts import ContractError, validate_benchmark_data_paths
from .profiles import PROFILE_PATH, catalog_for_prompt, load_agent_profiles


MODULES = (
    "benchmark",
    "training_builder",
    "transfer_learning",
    "gpu_monitor",
    "operator_optimization",
    "ps_training",
    "reporter",
)
INTENTS = {"train", "benchmark", "monitor", "optimize", "report", "unknown"}
POLICIES = {"undecided", "allowed", "declined"}
TRIGGERS = {"resource_pressure", "training_anomaly"}
STATUSES = {"ready", "needs_rephrase", "needs_more_info"}
_BENCHMARK_REQUIREMENT_TYPES = {"task": dict, "dataset": dict, "metrics": list, "visualization": list}


class MasterError(Exception):
    """Model, parsing, or validation failure. Never treat this as user ambiguity."""


class SemanticModel(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> str: ...


SYSTEM_PROMPT = """你是 Hytorch Autopilot 的语义提取器。只返回一个 JSON 对象，不加 Markdown。
只理解用户原话，不选择训练参数、默认配置或执行策略。
顶层必须且只包含 primary_intent、summary、modules、missing 四个键。
primary_intent 只能是 train、benchmark、monitor、optimize、report、unknown。
summary 是字符串；modules 是对象；missing 是数组。
modules 的每个值必须包含 request、context_summary、evidence、trigger 四个键。
只有 request 为 requested 的 benchmark 模块可另含 requirements，供 Scheduler 送给 Benchmark。
有明确任务或设置时，requirements 只提取原文中能确定的要求。可用字段与格式如下。
task 可含 type 和 description，小车转向回归用 steering_regression，图像分类用 image_classification。
dataset 可含 source {type,params}、validation_fraction、num_classes 和 split {type,path}。
用户指定 MNIST 或 Udacity 中心相机数据时，source.type 分别使用 MNIST 或 UdacityCenterFrames。
数据目录写入 source.params.data_dir，驾驶分段清单使用 split.type=driving_segment_manifest。
数据目录和清单路径须逐字取自 evidence，缺少路径时省略，不猜测文件位置。
metrics 为 [{type,params}]，例如 mae、rmse、accuracy、top_k_accuracy（参数 k）和
precision_recall_f1（参数 average）。visualization 为 [{type}]，例如 loss_epoch、accuracy_epoch、steering_trace。
用户明确不要图表或指标时，将对应字段写成 []。用户没有要求时省略该字段，不填默认值。
保留不兼容的明确要求，交给 Benchmark 校验。无法用这些字段完整表达时，省略 requirements，保留摘要和依据。
request 只能是 requested、negated、conditional。
非 conditional 请求的 trigger 必须是 JSON null（没有引号），conditional 的 trigger 只能是
resource_pressure 或 training_anomaly。evidence 是非空数组，其中每一项必须是原文的连续片段。
missing 的每项必须是 {"module":"模块名","aspect":"缺少的用户任务信息"}。
示例：{"primary_intent":"train","summary":"训练图像分类模型","modules":{},"missing":[]}
请阅读随本请求提供的子 Agent 能力 profile 库，依据 capabilities、context_to_capture 和 boundary
为用户要求匹配模块。即使用户没有说出 Agent 名称，也要按 profile 的职责归入对应模块。
同一段用户原文可以同时属于多个模块，应分别写入相关模块的 context_summary 和 evidence。
用户明确给出的任务目标或类型（例如手写数字识别）必须归入 benchmark；若也与训练构建有关，可同时归入 training_builder，不要据此猜测具体数据集。
modules 只列用户明确提出的能力或要求，不要自行选定用户未指定的选项。
训练/benchmark/报告的基础路由由程序完成，不需要为了基础路由编造 evidence。
模块名只能取自提供的 profile 库的 id。
条件仅能映射 resource_pressure 或 training_anomaly；无法映射时在 missing 中指出，不猜测。
总体目标不清楚时 primary_intent=unknown。
如果用户希望训练，却没有说明任务、数据或网络等任一任务线索，在 missing 中列出 training_builder。
如果用户明确要求使用默认设置，不要将缺少的可默认信息列入 missing。
"""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise MasterError(message)


def _validate_benchmark_requirements(value: Any, evidence: list[str]) -> None:
    _require(isinstance(value, dict) and bool(value), "benchmark.requirements 必须是非空对象")
    _require(value.keys() <= _BENCHMARK_REQUIREMENT_TYPES.keys(), "benchmark.requirements 含未知字段")
    _require(bool(evidence), "benchmark.requirements 缺少原文依据")
    for field, setting in value.items():
        _require(isinstance(setting, _BENCHMARK_REQUIREMENT_TYPES[field]),
                 f"benchmark.requirements.{field} 的格式不正确")
    if "dataset" in value:
        try:
            validate_benchmark_data_paths(value["dataset"], evidence)
        except ContractError as exc:
            raise MasterError(str(exc)) from exc


def _module_off() -> dict[str, Any]:
    return {"activation": "off", "context_summary": "", "evidence": [], "trigger": None}


def _clarification(kind: str, message: str, affected: list[str], missing: list[str]) -> dict[str, Any]:
    return {
        "kind": kind,
        "message": message,
        "affected_modules": affected,
        "missing_aspects": missing,
    }


def _validate_semantics(data: Any, raw_input: str) -> dict[str, Any]:
    _require(isinstance(data, dict), "模型输出必须是 JSON 对象")
    _require(set(data) == {"primary_intent", "summary", "modules", "missing"}, "语义提取字段不匹配")
    _require(data["primary_intent"] in INTENTS, "未知总体意图")
    _require(isinstance(data["summary"], str), "总体摘要必须是字符串")
    _require(isinstance(data["modules"], dict), "模块意图必须是对象")
    _require(isinstance(data["missing"], list), "缺失信息必须是列表")
    for name, item in data["modules"].items():
        _require(name in MODULES and isinstance(item, dict), "未知模块或模块信息无效")
        required = {"request", "context_summary", "evidence", "trigger"}
        if name == "benchmark" and item.get("request") == "requested" and "requirements" in item:
            required.add("requirements")
        _require(set(item) == required, "模块语义字段不匹配")
        _require(item["request"] in {"requested", "negated", "conditional"}, "未知模块请求类型")
        _require(isinstance(item["context_summary"], str), "模块摘要必须是字符串")
        _require(isinstance(item["evidence"], list) and bool(item["evidence"]), "显式模块意图必须有原文依据")
        _require(all(isinstance(x, str) and x and x in raw_input for x in item["evidence"]), "原文依据不在用户输入中")
        if "requirements" in item:
            _validate_benchmark_requirements(item["requirements"], item["evidence"])
        if item["request"] == "conditional":
            _require(item["trigger"] in TRIGGERS, "条件模块必须使用注册的触发事件")
        else:
            # For an unconditional request the trigger field has no routing meaning.
            # Models sometimes fill it despite the prompt; discard it deterministically.
            item["trigger"] = None
    for item in data["missing"]:
        _require(isinstance(item, dict) and set(item) == {"module", "aspect"}, "缺失信息格式错误")
        _require(item["module"] in MODULES, "缺失信息引用未知模块")
        _require(isinstance(item["aspect"], str) and item["aspect"].strip(), "缺失信息说明为空")
    return data


def validate_master_output(data: Any, raw_input: str, default_policy: str) -> None:
    """Dependency-free validation of the published v1 output contract."""
    _require(isinstance(data, dict), "Master 输出必须是对象")
    _require(set(data) == {"schema_version", "status", "primary_intent", "default_policy", "shared_context", "modules", "clarification"}, "Master 顶层字段不匹配")
    _require(data["schema_version"] == "1.0", "Schema 版本错误")
    _require(data["status"] in STATUSES and data["primary_intent"] in INTENTS, "状态或总体意图无效")
    _require(data["default_policy"] == default_policy and default_policy in POLICIES, "默认设置许可与用户选择不一致")
    context = data["shared_context"]
    _require(isinstance(context, dict) and set(context) == {"raw_input", "summary"}, "共享上下文字段不匹配")
    _require(context["raw_input"] == raw_input and isinstance(context["summary"], str), "共享上下文不匹配")
    _require(isinstance(data["modules"], dict), "模块列表必须是对象")
    if data["status"] == "ready":
        _require(data["primary_intent"] != "unknown" and data["clarification"] is None, "ready 状态无效")
        _require(set(data["modules"]) == set(MODULES), "ready 输出必须包含全部模块")
        _require(any(x["activation"] != "off" for x in data["modules"].values()), "ready 状态没有可执行模块")
        for name, item in data["modules"].items():
            _require(isinstance(item, dict), "模块输出必须是对象")
            required = {"activation", "context_summary", "evidence", "trigger"}
            if name == "benchmark" and item.get("activation") == "on" and "requirements" in item:
                required.add("requirements")
            _require(set(item) == required, "模块输出字段不匹配")
            _require(item["activation"] in {"on", "off", "conditional"}, "模块激活状态无效")
            _require(isinstance(item["context_summary"], str) and isinstance(item["evidence"], list), "模块上下文无效")
            _require(all(isinstance(x, str) and x and x in raw_input for x in item["evidence"]), "模块依据不在原文中")
            if "requirements" in item:
                _validate_benchmark_requirements(item["requirements"], item["evidence"])
            if item["activation"] == "off":
                _require(item["context_summary"] == "" and item["evidence"] == [] and item["trigger"] is None, "关闭模块不能有上下文")
            elif item["activation"] == "conditional":
                _require(item["trigger"] in TRIGGERS, "条件模块触发事件无效")
            else:
                _require(item["trigger"] is None, "常开模块不能有触发事件")
    else:
        _require(data["modules"] == {}, "等待用户输入时不能调度模块")
        info = data["clarification"]
        _require(isinstance(info, dict) and set(info) == {"kind", "message", "affected_modules", "missing_aspects"}, "补充信息结构无效")
        _require(isinstance(info["message"], str) and bool(info["message"]), "提示为空")
        _require(isinstance(info["affected_modules"], list) and all(x in MODULES for x in info["affected_modules"]), "受影响模块无效")
        _require(isinstance(info["missing_aspects"], list) and all(isinstance(x, str) and x for x in info["missing_aspects"]), "缺失内容无效")
        if data["status"] == "needs_rephrase":
            _require(data["primary_intent"] == "unknown" and info["kind"] == "intent_unclear" and not info["affected_modules"], "重述状态无效")
        else:
            _require(data["primary_intent"] != "unknown" and info["kind"] == "insufficient_context" and bool(info["affected_modules"]), "补充状态无效")


class Master:
    def __init__(self, model: SemanticModel, retries: int = 1, profiles_path: Path | str = PROFILE_PATH):
        self.model = model
        self.retries = retries
        self.profiles = load_agent_profiles(profiles_path)
        self.system_prompt = SYSTEM_PROMPT + "\n子 Agent 能力 profile 库：\n" + catalog_for_prompt(self.profiles)

    def analyze(self, user_text: str, supplements: list[str] | None = None, default_policy: str = "undecided") -> dict[str, Any]:
        _require(default_policy in POLICIES, "未知默认设置许可状态")
        _require(isinstance(user_text, str), "用户输入必须是字符串")
        _require(supplements is None or all(isinstance(x, str) for x in supplements), "补充输入必须是字符串列表")
        parts = [user_text] + list(supplements or [])
        raw_input = "\n".join(x for x in parts if x.strip())
        if not raw_input.strip():
            result = self._blocked("needs_rephrase", "unknown", default_policy, raw_input, "", _clarification("intent_unclear", "请重新描述希望完成的任务。", [], ["总体任务目标"]))
            validate_master_output(result, raw_input, default_policy)
            return result

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": json.dumps({"raw_input": raw_input, "default_policy": default_policy}, ensure_ascii=False)},
        ]
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            response_text = ""
            try:
                response_text = self.model.complete(messages)
                semantic = _validate_semantics(json.loads(response_text), raw_input)
                result = self._build(semantic, raw_input, default_policy)
                validate_master_output(result, raw_input, default_policy)
                return result
            except (ValueError, TypeError, MasterError) as exc:
                last_error = exc
                if attempt < self.retries:
                    if response_text:
                        messages.append({"role": "assistant", "content": response_text[:8000]})
                    messages.append({"role": "user", "content": f"上次输出无效：{exc}。请依据原始用户输入修正，只输出完整 JSON 对象。"})
        raise MasterError(f"模型响应无效：{last_error}") from last_error

    @staticmethod
    def _blocked(status: str, intent: str, policy: str, raw: str, summary: str, clarification: dict[str, Any]) -> dict[str, Any]:
        return {"schema_version": "1.0", "status": status, "primary_intent": intent, "default_policy": policy,
                "shared_context": {"raw_input": raw, "summary": summary}, "modules": {}, "clarification": clarification}

    def _build(self, semantic: dict[str, Any], raw: str, policy: str) -> dict[str, Any]:
        intent = semantic["primary_intent"]
        summary = semantic["summary"]
        if intent == "unknown":
            return self._blocked("needs_rephrase", intent, policy, raw, summary,
                                 _clarification("intent_unclear", "请重新描述希望完成的任务。", [], ["总体任务目标"]))

        modules = {name: _module_off() for name in MODULES}
        baseline = tuple(agent["id"] for agent in self.profiles if intent in agent["base_intents"])
        for name in baseline:
            modules[name] = {"activation": "on", "context_summary": "", "evidence": [], "trigger": None}
        for name, item in semantic["modules"].items():
            if item["request"] == "negated":
                modules[name] = _module_off()
            else:
                modules[name] = {"activation": "conditional" if item["request"] == "conditional" else "on",
                                 "context_summary": item["context_summary"], "evidence": item["evidence"],
                                 "trigger": item["trigger"]}
                if "requirements" in item:
                    modules[name]["requirements"] = item["requirements"]
        # A monitor supplies the event used by conditional optimization agents.
        if modules["operator_optimization"]["activation"] != "off":
            if "gpu_monitor" not in semantic["modules"]:
                modules["gpu_monitor"] = {"activation": "on", "context_summary": "", "evidence": [], "trigger": None}
        missing = list(semantic["missing"])
        hard_missing = False
        if intent == "train" and modules["training_builder"]["activation"] == "off":
            missing.append({"module": "training_builder", "aspect": "训练任务需要训练构建模块，请重新描述目标或限制"})
            hard_missing = True
        if intent == "optimize" and all(modules[x]["activation"] == "off" for x in ("operator_optimization", "ps_training")):
            missing.append({"module": "operator_optimization", "aspect": "需要说明希望优化的方面"})
            hard_missing = True
        if modules["operator_optimization"]["activation"] != "off" and modules["gpu_monitor"]["activation"] == "off":
            missing.append({"module": "gpu_monitor", "aspect": "优化需要监控事件，但当前要求关闭监控"})
            hard_missing = True
        if modules["ps_training"]["activation"] == "conditional":
            missing.append({"module": "ps_training", "aspect": "当前不支持训练中按条件调整 Worker 数量，请明确训练前是否启用 PS"})
            hard_missing = True
        if not any(item["activation"] != "off" for item in modules.values()):
            missing.append({"module": baseline[0], "aspect": "需要确认至少一项要执行的能力"})
            hard_missing = True
        if missing and (policy != "allowed" or hard_missing):
            affected = list(dict.fromkeys(item["module"] for item in missing))
            aspects = list(dict.fromkeys(item["aspect"] for item in missing))
            message = ("已允许使用默认设置，但以下执行冲突无法由默认配置解决，请修改对应要求。"
                       if policy == 'allowed' else "请补充以下信息。" if policy == "declined" else "请补充以下信息，或允许相关模块使用默认设置。")
            return self._blocked("needs_more_info", intent, policy, raw, summary,
                                 _clarification("insufficient_context", message, affected, aspects))
        return {"schema_version": "1.0", "status": "ready", "primary_intent": intent, "default_policy": policy,
                "shared_context": {"raw_input": raw, "summary": summary}, "modules": modules, "clarification": None}
