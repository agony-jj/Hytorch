"""Dispatch completed module results; the Runner owns the training loop."""
from uuid import uuid4

from .module_mocks import ModuleMocks, result
from .workflow import SchedulerError, build_graph


def execute(master, mocks: ModuleMocks, *, runner=None):
    build_graph(master)  # Validate the Master result and preparation dependencies.
    modules = master["modules"]
    run_id = uuid4().hex
    calls, outputs = [], {}
    failure = None

    def context(name, dependencies=()):
        entry = modules[name]
        return dict(run_id=run_id, shared_context=master["shared_context"],
                    module_context=entry["context_summary"], module_evidence=entry["evidence"],
                    default_policy=master["default_policy"], epoch=None, prior_trace=[], memory_summary=[],
                    upstream={d: outputs[d] for d in dependencies if d in outputs})

    def invoke(name, fn, *args):
        nonlocal failure
        try:
            response = fn(*args)
        except Exception as exc:
            response = result({}, str(exc) or type(exc).__name__)
        call = dict(node_id=name, status=response["status"])
        outputs[name] = response["payload"]
        if response["status"] == "failed":
            failure = call["error"] = response["error"]
        calls.append(call)

    for name, deps in (("benchmark", ()), ("training_builder", ("benchmark",)),
                       ("ps_training", ("training_builder",))):
        if modules[name]["activation"] == "on" and not failure:
            invoke(name, getattr(mocks, name), context(name, deps))

    if modules["training_builder"]["activation"] == "on" and not failure:
        ctx = context("training_builder", ("training_builder", "ps_training"))
        try:
            program = mocks.training_build(ctx)
            calls.append(dict(node_id="training_build", status="succeeded"))
        except Exception as exc:
            failure = str(exc) or type(exc).__name__
            calls.append(dict(node_id="training_build", status="failed", error=failure))
        if not failure:
            if modules["transfer_learning"]["activation"] == "on":
                calls.append(dict(node_id="transfer_learning", status="skipped"))
            controls = {name:modules[name] for name in ("gpu_monitor", "operator_optimization")}
            run = mocks.run if runner is None else runner.run
            invoke("training_runner", run, program, dict(run_id=run_id, **controls))
    elif not failure and any(modules[name]["activation"] != "off" for name in ("gpu_monitor","operator_optimization")):
        failure = "训练内监控或优化需要可执行训练程序"

    execution = dict(status="failed" if failure else "succeeded", calls=list(calls))
    if failure:
        execution["reason"] = failure
    ready = any(c["node_id"] == "training_build" and c["status"] == "succeeded" for c in calls)
    configuration = dict(status="complete" if ready else "incomplete")
    if "benchmark" in outputs:
        configuration["benchmark"] = outputs["benchmark"]
    if ready:
        configuration["training"] = outputs["training_builder"]
        configuration["distributed_config"] = outputs.get("ps_training", {}).get("distributed_config", {"mode":"single"})
        configuration["selection_reason"] = {"benchmark": outputs.get("benchmark", {}).get("selection_reason", {})}
        if "ps_training" in outputs:
            configuration["selection_reason"]["ps_training"] = outputs["ps_training"]["selection_reason"]
    materials = dict(task=dict(run_id=run_id, description=master["shared_context"]["raw_input"],
                     default_policy=master["default_policy"], mock=True,
                     report_requirements=modules["reporter"]["context_summary"]),
                     execution=execution, configuration=configuration,
                     training={"status":"not_started"}, resource_optimization={"status":"not_enabled"}, artifacts=[])
    materials.update(outputs.get("training_runner", {}))
    if modules["reporter"]["activation"] == "on":
        invoke("reporter", mocks.reporter, materials)
    return dict(run_id=run_id, status="failed" if failure else "succeeded", calls=calls,
                report_input=materials, report=outputs.get("reporter"))
