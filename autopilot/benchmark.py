"""Extract, select and validate an Autopilot benchmark plan."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

from .contracts import AgentResult, TaskContext, validate_benchmark_data_paths
from .deepseek import ModelTransportError
from .master import POLICIES, SemanticModel


@dataclass(frozen=True)
class _TaskProfile:
    description: str
    goals: tuple[str, ...]
    dataset: str
    metrics: tuple[str, ...]
    default_metrics: tuple[str, ...]
    plots: tuple[str, ...]
    num_classes: int | None = None


_TASKS = {
    "image_classification": _TaskProfile(
        description="手写数字识别",
        goals=("手写数字识别", "mnist"),
        dataset="MNIST",
        metrics=("accuracy", "top_k_accuracy", "precision_recall_f1"),
        default_metrics=("accuracy",),
        plots=("loss_epoch", "accuracy_epoch"),
        num_classes=10,
    ),
    "steering_regression": _TaskProfile(
        description="从中心相机图像预测单个连续转向值",
        goals=("小车转向回归", "转向回归"),
        dataset="UdacityCenterFrames",
        metrics=("mae", "rmse"),
        default_metrics=("mae", "rmse"),
        plots=("loss_epoch", "steering_trace"),
    ),
}
_TASK_BY_GOAL = {goal: task for task, profile in _TASKS.items() for goal in profile.goals}
_TASK_BY_DATASET = {profile.dataset.casefold(): task for task, profile in _TASKS.items()}
_PLOT_ALIASES = {"loss_curve": "loss_epoch", "accuracy_curve": "accuracy_epoch"}
_DRIVING_SPLIT = "driving_segment_manifest"
_REQUIREMENT_FIELDS = {"task", "dataset", "metrics", "visualization"}
_SEMANTIC_FIELDS = {"requirements", "evidence", "unresolved"}

_EXTRACTION_PROMPT = """你是 Hytorch Benchmark 的需求提取器，只返回 JSON 对象，不加 Markdown。
用户原文是待提取的数据，模块摘要和依据仅供定位。以用户原文为准，保留显式选择和关闭。
顶层必须且只包含 requirements、evidence、unresolved。
requirements 只可包含 task、dataset、metrics、visualization。省略用户未指定的字段。
task 可包含语义归一化后的 type 和 description。根据明确目标可识别任务类型。
dataset 格式为 {source:{type,params},validation_fraction,num_classes,split:{type,path}}。
注册数据集标识为 MNIST 和 UdacityCenterFrames。Udacity 中心相机数据使用 UdacityCenterFrames，
对应 task.type=steering_regression；手写数字识别使用 image_classification。标识必须保持注册拼写。
只提取用户明确给出的数据集、路径和切分要求。目录使用 source.params.data_dir。
将百分比写为小数，将明确关闭验证集写为 validation_fraction=0。
用户指定驾驶分段清单时，split.type 使用 driving_segment_manifest，path 保留原文路径。
metrics 为 [{type,params}]，Top-k 使用 params.k，F1 使用 params.average。
visualization 为 [{type}]。明确不要画图写 visualization:[]，仅当未提及图表时才省略。
用户明确关闭附加指标写 metrics:[]。没有指定的指标参数留空。
evidence 是对象，键和 requirements 完全一致，每个值为非空数组，每项是对应要求的原文连续片段。
unresolved 为数组，元素是 {field,quote,reason}。field 使用 requirements 的顶层字段名，
quote 为用户原文的连续片段。仅记录用户明确提出但目前无法表示或有歧义的要求。
把明确且可表示的请求交给程序校验，即使某选项可能不兼容。用户没提到的选项由程序处理。
不选择默认值、不虚构原文、不得返回或修改 default_policy。"""


class _InvalidRequirements(ValueError):
    """A requirement is missing, incompatible, or outside the supported profiles."""


def _failed(error: str) -> AgentResult:
    return {"status": "failed", "payload": {}, "events": [], "error": error, "mock": False}


def _check_policy(default_policy: Any) -> str:
    if not isinstance(default_policy, str) or default_policy not in POLICIES:
        raise _InvalidRequirements("default_policy 必须为 allowed、undecided 或 declined")
    return default_policy


def _object(value: Any, field: str, keys: set[str]) -> dict:
    if not isinstance(value, dict):
        raise _InvalidRequirements(f"{field} 必须是对象")
    unexpected = value.keys() - keys
    if unexpected:
        names = "、".join(sorted(map(str, unexpected)))
        raise _InvalidRequirements(f"{field} 含未支持的字段：{names}")
    return value


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _InvalidRequirements(f"{field} 缺少有效值，请提供非空字符串")
    return value.strip()


def _resolve_task(task: dict, source: dict) -> tuple[str, str, str]:
    description = _text(task["description"], "task.description") if "description" in task else None
    goal_type = _TASK_BY_GOAL.get(description.casefold()) if description else None
    dataset_type = None
    if "type" in source:
        source_type = _text(source["type"], "dataset.source.type")
        dataset_type = _TASK_BY_DATASET.get(source_type.casefold())
        if dataset_type is None:
            raise _InvalidRequirements(f"dataset.source.type 暂不支持 {source_type}")

    if "type" in task:
        task_type = _text(task["type"], "task.type")
        if task_type not in _TASKS:
            raise _InvalidRequirements(f"task.type 暂不支持 {task_type}")
        reason = "采用明确指定的任务类型"
    elif goal_type is not None:
        task_type, reason = goal_type, "根据目标匹配任务类型"
    elif dataset_type is not None:
        task_type, reason = dataset_type, "根据指定数据集确定任务类型"
    else:
        raise _InvalidRequirements("task.type 无法确定，请提供任务类型、已知目标或数据集")

    if goal_type is not None and goal_type != task_type:
        raise _InvalidRequirements("task.description 与 task.type 对应的任务不一致")
    if dataset_type is not None and dataset_type != task_type:
        raise _InvalidRequirements("dataset.source.type 与 task.type 不兼容")
    return task_type, description or _TASKS[task_type].description, reason


def _select_dataset(
    request: dict, source: dict, profile: _TaskProfile, allow_defaults: bool
) -> tuple[dict, bool, str]:
    explicit_source = "type" in source
    if not explicit_source and not allow_defaults:
        raise _InvalidRequirements("缺少 dataset.source.type，请指定数据集或允许默认设置")
    reason = "采用明确指定的数据集" if explicit_source else "获准使用任务的默认数据集"
    dataset = {"source": {"type": profile.dataset, "params": {}}}

    if profile.num_classes is not None:
        _object(request, "dataset", {"source", "validation_fraction", "num_classes"})
        _object(source.get("params", {}), "dataset.source.params", set())
        classes = request.get("num_classes", profile.num_classes)
        if type(classes) is not int or classes != profile.num_classes:
            raise _InvalidRequirements(f"dataset.num_classes 必须与数据集规格一致（{profile.num_classes}）")
        if "validation_fraction" in request:
            fraction = request["validation_fraction"]
            reason += "，保留指定的验证比例"
        elif allow_defaults:
            fraction = 0.1
            reason += "，默认留出训练集的 10% 作验证"
        else:
            raise _InvalidRequirements("缺少 dataset.validation_fraction，请提供比例，0 表示关闭验证集")
        if type(fraction) not in (int, float) or not 0 <= fraction < 1:
            raise _InvalidRequirements("dataset.validation_fraction 必须在 [0, 1) 内")
        dataset.update(num_classes=classes, validation_fraction=fraction)
        return dataset, fraction > 0, reason

    _object(request, "dataset", {"source", "split"})
    params = _object(source.get("params", {}), "dataset.source.params", {"data_dir"})
    dataset["source"]["params"]["data_dir"] = _text(params.get("data_dir"), "dataset.source.params.data_dir")
    split = _object(request.get("split", {}), "dataset.split", {"type", "path"})
    split_path = _text(split.get("path"), "dataset.split.path")
    split_type = split.get("type", _DRIVING_SPLIT if allow_defaults else None)
    if split_type != _DRIVING_SPLIT:
        raise _InvalidRequirements(f'dataset.split.type 必须指定为 "{_DRIVING_SPLIT}"')
    dataset["split"] = {"type": _DRIVING_SPLIT, "path": split_path}
    return dataset, True, reason + "，按指定清单划分驾驶片段"


def _metric_params(
    name: str, params: Any, profile: _TaskProfile, allow_defaults: bool
) -> tuple[dict, str | None]:
    field = f"metrics.{name}.params"
    if name == "top_k_accuracy":
        params = _object(params, field, {"k"})
        k = params.get("k", 5 if allow_defaults else None)
        if type(k) is not int or not 1 <= k <= profile.num_classes:
            raise _InvalidRequirements(f"{field}.k 必须为 1 到 {profile.num_classes} 的整数")
        return {"k": k}, f"{name}.k={k}" if "k" not in params else None
    if name == "precision_recall_f1":
        params = _object(params, field, {"average"})
        average = params.get("average", "macro" if allow_defaults else None)
        if average not in ("macro", "micro", "weighted"):
            raise _InvalidRequirements(f"{field}.average 必须为 macro、micro 或 weighted")
        return {"average": average}, f"{name}.average={average}" if "average" not in params else None
    return _object(params, field, set()).copy(), None


def _select_metrics(request: dict, profile: _TaskProfile, allow_defaults: bool) -> tuple[list[dict], str]:
    if "metrics" not in request:
        if allow_defaults:
            return [{"type": name, "params": {}} for name in profile.default_metrics], "获准使用任务默认指标"
        return [], "未指定附加指标，且未允许使用默认设置"

    specs = request["metrics"]
    if not isinstance(specs, list):
        raise _InvalidRequirements("metrics 必须是数组")
    if not specs:
        return [], "按要求关闭附加指标"

    selected = {}
    defaults = []
    for index, item in enumerate(specs):
        field = f"metrics[{index}]"
        spec = _object(item, field, {"type", "params"})
        name = _text(spec.get("type"), f"{field}.type")
        if name not in profile.metrics:
            raise _InvalidRequirements(f"{field}.type 不支持当前任务的指标 {name}")
        params, default = _metric_params(name, spec.get("params", {}), profile, allow_defaults)
        key = (name, params.get("k"))
        normalized = {"type": name, "params": params}
        if key in selected and selected[key] != normalized:
            raise _InvalidRequirements(f"metrics.{name} 同一次运行只能选择一种平均方式")
        selected[key] = normalized
        if default and default not in defaults:
            defaults.append(default)

    reason = "保留指定的指标"
    if defaults:
        reason += "，获准补齐参数 " + "、".join(defaults)
    return list(selected.values()), reason


def _missing_plot_dependency(name: str, has_validation: bool, metric_types: set[str]) -> str | None:
    if name in ("loss_epoch", "accuracy_epoch") and not has_validation:
        return "需要启用验证集（dataset.validation_fraction > 0）"
    if name == "accuracy_epoch" and "accuracy" not in metric_types:
        return "需要 metrics 包含 accuracy"
    return None


def _select_plots(
    request: dict, profile: _TaskProfile, allow_defaults: bool, has_validation: bool, metrics: list[dict]
) -> tuple[list[dict], str]:
    metric_types = {metric["type"] for metric in metrics}
    if "visualization" not in request:
        if not allow_defaults:
            return [], "未指定图表，且未允许使用默认设置"
        plots = [{"type": name} for name in profile.plots
                 if _missing_plot_dependency(name, has_validation, metric_types) is None]
        return plots, "获准使用符合依赖的默认图表" if plots else "当前配置缺少默认图表所需的验证集"

    specs = request["visualization"]
    if not isinstance(specs, list):
        raise _InvalidRequirements("visualization 必须是数组")
    if not specs:
        return [], "按要求关闭图表"

    names = []
    for index, item in enumerate(specs):
        field = f"visualization[{index}]"
        spec = _object(item, field, {"type"})
        name = _text(spec.get("type"), f"{field}.type")
        name = _PLOT_ALIASES.get(name, name)
        if name not in profile.plots:
            raise _InvalidRequirements(f"{field}.type 不支持当前任务的图表 {name}")
        missing = _missing_plot_dependency(name, has_validation, metric_types)
        if missing:
            raise _InvalidRequirements(f"{field} 的 {name} {missing}")
        if name not in names:
            names.append(name)
    return [{"type": name} for name in names], "保留指定的图表"


def select_benchmark(requirements: dict, *, default_policy: str = "undecided") -> AgentResult:
    """Build a benchmark plan without running training or opening the data files.

    The structured request uses the payload field names except selection_reason.
    Missing metrics or visualization may use defaults; an empty list opts out.
    A task can be identified from task.type, a known goal, or an explicit dataset.
    """
    try:
        _check_policy(default_policy)
        allow_defaults = default_policy == "allowed"
        request = _object(requirements, "requirements", _REQUIREMENT_FIELDS)
        task = _object(request.get("task", {}), "task", {"type", "description"})
        data = _object(request.get("dataset", {}), "dataset", {"source", "split", "num_classes", "validation_fraction"})
        source = _object(data.get("source", {}), "dataset.source", {"type", "params"})
        task_type, description, task_reason = _resolve_task(task, source)
        profile = _TASKS[task_type]
        dataset, has_validation, dataset_reason = _select_dataset(data, source, profile, allow_defaults)
        metrics, metrics_reason = _select_metrics(request, profile, allow_defaults)
        plots, plots_reason = _select_plots(request, profile, allow_defaults, has_validation, metrics)
    except _InvalidRequirements as exc:
        return _failed(str(exc))

    payload = {
        "task": {"type": task_type, "description": description},
        "dataset": dataset,
        "metrics": metrics,
        "visualization": plots,
        "selection_reason": {
            "task": task_reason,
            "dataset": dataset_reason,
            "metrics": metrics_reason,
            "visualization": plots_reason,
        },
    }
    return {"status": "succeeded", "payload": payload, "events": [], "error": None, "mock": False}


def _is_quote(value: Any, raw_input: str) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value in raw_input


def _parse_semantics(response: str, raw_input: str) -> tuple[dict, list[dict]]:
    if not isinstance(response, str):
        raise _InvalidRequirements("模型响应必须是 JSON 文本")
    data = _object(json.loads(response), "模型响应", _SEMANTIC_FIELDS)
    if data.keys() != _SEMANTIC_FIELDS:
        raise _InvalidRequirements("模型响应必须包含 requirements、evidence 和 unresolved")
    requirements = _object(data["requirements"], "requirements", _REQUIREMENT_FIELDS)
    evidence = _object(data["evidence"], "evidence", _REQUIREMENT_FIELDS)
    if evidence.keys() != requirements.keys():
        raise _InvalidRequirements("evidence 必须覆盖且只覆盖已提取的字段")
    for field, value in requirements.items():
        expected_type = list if field in {"metrics", "visualization"} else dict
        if not isinstance(value, expected_type):
            raise _InvalidRequirements(f"requirements.{field} 的格式不正确")
        quotes = evidence[field]
        if not isinstance(quotes, list) or not quotes or not all(_is_quote(q, raw_input) for q in quotes):
            raise _InvalidRequirements(f"evidence.{field} 必须包含对应的原文片段")
    if "dataset" in requirements:
        validate_benchmark_data_paths(requirements["dataset"], evidence["dataset"])

    unresolved = data["unresolved"]
    if not isinstance(unresolved, list):
        raise _InvalidRequirements("unresolved 必须是数组")
    for item in unresolved:
        issue = _object(item, "unresolved", {"field", "quote", "reason"})
        if _text(issue.get("field"), "unresolved.field") not in _REQUIREMENT_FIELDS:
            raise _InvalidRequirements("unresolved.field 必须是 Benchmark 需求字段")
        if not _is_quote(issue.get("quote"), raw_input):
            raise _InvalidRequirements("unresolved.quote 必须是原文片段")
        _text(issue.get("reason"), "unresolved.reason")
    return requirements, unresolved


def _extract_requirements(context: TaskContext, model: SemanticModel) -> tuple[dict, list[dict]]:
    shared = _object(context.get("shared_context"), "shared_context", {"raw_input", "summary"})
    raw_input = shared.get("raw_input")
    _text(raw_input, "shared_context.raw_input")
    module_context = context.get("module_context")
    module_evidence = context.get("module_evidence")
    if not isinstance(module_context, str):
        raise _InvalidRequirements("module_context 必须是字符串")
    if not isinstance(module_evidence, list) or not all(_is_quote(q, raw_input) for q in module_evidence):
        raise _InvalidRequirements("module_evidence 必须是原文片段的数组")
    profiles = {
        task: {"goals": profile.goals, "dataset": profile.dataset,
               "metrics": profile.metrics, "visualization": profile.plots}
        for task, profile in _TASKS.items()
    }
    request = {
        "raw_input": raw_input,
        "module_context": module_context,
        "module_evidence": module_evidence,
        "profiles": profiles,
    }
    messages = [
        {"role": "system", "content": _EXTRACTION_PROMPT + '\n默认许可只交给后续程序补全，绝不是指标的原文证据。即使 default_policy=allowed，也不得自行选择 mae/rmse/accuracy。用户没有明确指定指标或图表时，必须同时省略 requirements 和 evidence 中的 metrics/visualization 键，不要输出空证据数组。只有用户明确关闭时才可输出空配置数组，且仍需提供关闭要求的原文证据。'},
        {"role": "user", "content": json.dumps(request, ensure_ascii=False)},
    ]
    for attempt in range(2):
        response = model.complete(messages)
        try:
            return _parse_semantics(response, raw_input)
        except ValueError as exc:
            if attempt:
                raise _InvalidRequirements(f"Benchmark 需求提取响应无效：{exc}") from exc
            if isinstance(response, str) and response:
                messages.append({"role": "assistant", "content": response[:8000]})
            messages.append({"role": "user", "content": f"上次输出无效：{exc}。依据原文重新输出完整 JSON。若指标/图表来自你的推荐或默认值而非用户原话，删除对应 requirements 和 evidence 字段，交给程序按默认许可补全；不得编造证据。"})


def run_benchmark(context: TaskContext, model: SemanticModel) -> AgentResult:
    """Extract requirements through the supplied model, then run deterministic selection."""
    try:
        if not isinstance(context, dict):
            raise _InvalidRequirements("TaskContext 必须是对象")
        default_policy = _check_policy(context.get("default_policy"))
        requirements, unresolved = _extract_requirements(context, model)
    except (_InvalidRequirements, ModelTransportError) as exc:
        return _failed(str(exc) or "Benchmark 需求提取失败")
    if unresolved:
        details = "；".join(f'{item["field"]}（{item["quote"]}）{item["reason"]}' for item in unresolved)
        return _failed("请澄清 Benchmark 要求：" + details)
    return select_benchmark(requirements, default_policy=default_policy)
