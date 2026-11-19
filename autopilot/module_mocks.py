"""Offline contract mocks for the Runner-owned training workflow."""
from copy import deepcopy
from dataclasses import dataclass
from functools import wraps
import json
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError
from referencing import Registry, Resource

ROOT = Path(__file__).resolve().parents[1] / "contracts"
REGISTRY = Registry().with_resources(
    (p.as_uri(), Resource.from_contents(json.loads(p.read_text(encoding="utf8"))))
    for p in ROOT.rglob("*.schema.json")
)


def validate(path, value):
    Draft202012Validator({"$ref": (ROOT / path).as_uri()}, registry=REGISTRY).validate(value)


def result(payload, error=None):
    return dict(status="failed" if error else "succeeded", payload=payload,
                events=[], error=error, mock=True)


def agent(name, input_schema=None):
    def decorate(fn):
        @wraps(fn)
        def call(self, request):
            try:
                if input_schema:
                    validate(input_schema, request)
                response = result(fn(self, request))
                validate(f"{name}/output.schema.json", response)
                return response
            except (KeyError, TypeError, ValueError, OSError, ValidationError) as exc:
                return result({}, str(exc) or "无效输入")
        return call
    return decorate


CONTEXT = "common/task_context.schema.json"


@dataclass
class MockProgram:
    config: dict
    devices: tuple
    workload_key: str
    # Simulated throughput per epoch under kernel A and B.
    frames: tuple = ((100, 110), (100, 110), (100, 110), (100, 110))

    def __call__(self, epoch, kernel):
        return self.frames[epoch - 1][int(kernel == "B")]


class ModuleMocks:
    """One instance owns a simulated resource inventory and experiment history."""

    def __init__(self, gpu_ids=(0, 1), *, resource_pressure=True, fail_epoch=None, memory_file=None):
        self.gpu_ids = tuple(gpu_ids)
        self.resource_pressure = resource_pressure
        self.fail_epoch = fail_epoch
        self.memory_file = Path(memory_file) if memory_file else None
        self.records = {}

    @agent("benchmark", CONTEXT)
    def benchmark(self, ctx):
        return dict(task=dict(type="image_classification", description=ctx["module_context"]),
                    dataset={"source": {"type": "MNIST", "params": {}},
                             "validation_fraction": 0.1, "num_classes": 10},
                    metrics=[{"name": "accuracy"}],
                    visualization=[{"name": "loss_curve"}, {"name": "accuracy_curve"}],
                    selection_reason={"dataset": "固定手写数字分类 mock 场景"})

    @agent("training_builder", CONTEXT)
    def training_builder(self, ctx):
        benchmark = ctx["upstream"]["benchmark"]
        validate("benchmark/output.schema.json", result(benchmark))
        return dict(task=deepcopy(benchmark["task"]), model={"name": "CNN"},
                    data=dict(training_samples=60000, sample_shape=[1, 28, 28], sample_dtype="float32"),
                    training=dict(global_batch_size=32, precision="float32"))

    @agent("ps_training", CONTEXT)
    def ps_training(self, ctx):
        import re
        config = ctx["upstream"]["training_builder"]
        validate("training_builder/output.schema.json", result(config))
        batch = config["training"]["global_batch_size"]
        match = re.search(r"(\d+|两|二|一)\s*(?:张|个)?\s*(?:GPU|worker)", ctx["module_context"], re.I)
        counts = {"两": 2, "二": 2, "一": 1}
        legal = [n for n in range(1, len(self.gpu_ids)+1) if batch % n == 0]
        count = int(counts.get(match[1], match[1])) if match else max(legal, default=0)
        if count not in legal or len(set(self.gpu_ids)) != len(self.gpu_ids):
            raise ValueError("模拟设备不足或全局 batch 无法均分")
        return dict(distributed_config=dict(mode="ps", worker_count=count,
                    workers=[dict(worker_id=i, gpu_id=g) for i,g in enumerate(self.gpu_ids[:count])],
                    communication=dict(host="127.0.0.1", port=29500)),
                    selection_reason=f"模拟可见设备及全局 batch {batch} 支持 {count} 个 Worker")

    def training_build(self, ctx):
        """In-process handoff. Runtime objects do not enter JSON payloads."""
        validate(CONTEXT, ctx)
        config = ctx["upstream"]["training_builder"]
        validate("training_builder/output.schema.json", result(config))
        ps = ctx["upstream"].get("ps_training")
        devices = self.gpu_ids[:1]
        if ps is not None:
            validate("ps_training/output.schema.json", result(ps))
            dist = ps["distributed_config"]
            devices = tuple(w["gpu_id"] for w in dist["workers"])
            if len(devices) != dist["worker_count"] or len(set(devices)) != len(devices):
                raise ValueError("无效 Worker 映射")
        return MockProgram(deepcopy(config), devices, json.dumps([config, devices], sort_keys=True))

    @agent("gpu_monitor")
    def gpu_monitor(self, req):
        return dict(run_id=req["run_id"], epoch=req["epoch"],
                    devices=[dict(gpu_id=g, utilization_pct=63, memory_used_bytes=1073741824)
                             for g in req["gpu_ids"]], events=list(req.get("events", [])))

    @agent("operator_optimization")
    def operator_optimization(self, req):
        before = req["current"]["matmul"]
        rejected = {r["proposal"]["change"]["after"] for r in req["history"]
                    if r["outcome"] == "rolled_back"}
        for candidate in req["candidates"]:
            if candidate != before and candidate not in rejected:
                return dict(action="apply", strategy_id=f"matmul-{candidate}",
                            change=dict(operator="matmul", before=before, after=candidate))
        return dict(action="skip", reason="无兼容的新候选")

    @agent("evaluator")
    def evaluator(self, req):
        before, after = req["baseline"], req["observed"]
        if before == 0:
            raise ValueError("基线为零，无法计算相对奖励")
        reward = (after-before)/abs(before)
        if req["direction"] == "minimize":
            reward = -reward
        return dict(metric=req["metric"], before=before, after=after, direction=req["direction"],
                    reward=reward, decision="keep" if reward > 0 else "rollback")

    @agent("memory")
    def memory(self, req):
        if req["operation"] == "query":
            if self.memory_file and self.memory_file.exists():
                for line in self.memory_file.read_text(encoding="utf8").splitlines():
                    if line.strip():
                        item = json.loads(line)
                        if "proposal" in item:
                            key = (item["run_id"], item["epoch"], item["proposal"]["strategy_id"])
                            self.records[":".join(map(str, key))] = item
            return dict(operation="query", records=deepcopy([r for r in self.records.values()
                        if r["workload_key"] == req["workload_key"]]))
        if req["operation"] != "write":
            raise ValueError("未知 Memory 操作")
        record = req["record"]
        validate("memory/output.schema.json", result(dict(operation="query", records=[record])))
        key = f"{record['run_id']}:{record['epoch']}:{record['proposal']['strategy_id']}"
        if self.memory_file:
            self.memory_file.parent.mkdir(parents=True, exist_ok=True)
            with self.memory_file.open("a", encoding="utf8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.records[key] = deepcopy(record)
        return dict(operation="write", record_id=key)

    def run(self, program, controls):
        training = dict(status="failed", completed_epochs=0, metrics={})
        resource = dict(status="not_enabled", monitor_windows=[], strategy_records=[],
                        unevaluated=[], memory_incomplete=False)
        payload = dict(training=training, resource_optimization=resource, artifacts=[])
        def get(response):
            if response["status"] == "failed":
                raise ValueError(response["error"])
            return response["payload"]
        try:
            run_id = controls["run_id"]
            monitor = controls["gpu_monitor"]["activation"] == "on"
            policy = controls["operator_optimization"]
            if policy["activation"] != "off" and not monitor:
                raise ValueError("算子优化需要启用监控")
            kernel, pending = "A", None
            resource["status"] = "partial" if monitor else "not_enabled"
            for epoch in range(1, len(program.frames)+1):
                if epoch == self.fail_epoch:
                    raise RuntimeError(f"模拟训练在第 {epoch} 轮失败")
                speed = program(epoch, kernel)
                training.update(completed_epochs=epoch, metrics={"samples_per_second": speed})
                if not monitor:
                    continue
                window = get(self.gpu_monitor(dict(run_id=run_id, epoch=epoch, gpu_ids=program.devices,
                             events=["resource_pressure"] if self.resource_pressure and epoch == 2 else [])))
                resource["monitor_windows"].append(window)
                if pending:
                    proposal, baseline, applied = pending
                    evaluation = get(self.evaluator(dict(metric="samples_per_second", baseline=baseline,
                                     observed=speed, direction="maximize", proposal=proposal)))
                    keep = evaluation["decision"] == "keep"
                    if not keep:
                        kernel = proposal["change"]["before"]
                    record = dict(run_id=run_id, workload_key=program.workload_key, epoch=applied,
                                  proposal=proposal, evaluation=evaluation, outcome="kept" if keep else "rolled_back")
                    resource["strategy_records"].append(record)
                    resource["unevaluated"].clear()
                    if self.memory(dict(operation="write", record=record))["status"] == "failed":
                        resource["memory_incomplete"] = True
                    pending = None
                elif epoch % 2 == 0 and (policy["activation"] == "on" or
                     (policy["activation"] == "conditional" and policy["trigger"] in window["events"])):
                    query = self.memory(dict(operation="query", workload_key=program.workload_key))
                    if query["status"] == "failed":
                        resource["memory_incomplete"] = True
                    history = query["payload"] if query["status"] == "succeeded" else {"records":[]}
                    proposal = get(self.operator_optimization(dict(monitor=window, current={"matmul":kernel},
                                   candidates=["B"], history=history["records"])))
                    if proposal["action"] == "apply":
                        pending = proposal, speed, epoch
                        kernel = proposal["change"]["after"]
                        resource["unevaluated"].append(proposal["strategy_id"])
            training["status"] = "completed"
            if monitor:
                resource["status"] = "completed"
            return result(payload)
        except (KeyError, ValueError, TypeError, IndexError, RuntimeError) as exc:
            return result(payload, str(exc) or "模拟训练失败")

    @agent("reporter", "reporter/input.schema.json")
    def reporter(self, req):
        sections = [f"# 模拟实验报告 {req['task']['run_id']}"]
        for key, title in (("task","任务"),("execution","执行"),("configuration","配置"),
                           ("training","训练"),("resource_optimization","监控与优化"),("artifacts","产物")):
            sections.append(f"## {title}\n\n" + json.dumps(req[key], ensure_ascii=False, indent=2))
        return dict(run_id=req["task"]["run_id"], format="markdown", content="\n\n".join(sections))
