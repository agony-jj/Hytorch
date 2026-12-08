from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from autopilot import execution_plan


@pytest.mark.parametrize(
    ("allow_graph", "eager_estimate", "native_value", "expected", "native_status"),
    [
        (True, 75.0, 1.0, "native", "validated"),
        (True, 75.0, 2.0, "native-eager", "rejected"),
        (False, 95.0, 1.0, "cupy", "skipped"),
    ],
)
def test_selection_requires_correctness_and_recovers_search_cost(
    monkeypatch, allow_graph, eager_estimate, native_value, expected, native_status,
):
    program = SimpleNamespace(
        runtime=SimpleNamespace(gpu=True, seed=42),
        graph_eligible=True,
        dataloaders=SimpleNamespace(train=None),
    )
    fake_cupy = SimpleNamespace(cuda=SimpleNamespace(memory=SimpleNamespace(OutOfMemoryError=MemoryError)))
    monkeypatch.setattr(execution_plan.cuda, "cp", fake_cupy, raising=False)
    monkeypatch.setattr(execution_plan, "_probe_randomness", lambda _: nullcontext())
    batches = object()
    monkeypatch.setattr(execution_plan, "_sample_batches", lambda _: batches)
    clock = iter([10.0, 20.0])
    monkeypatch.setattr(execution_plan, "perf_counter", lambda: next(clock))

    def probe(_, __, plan, inputs):
        assert inputs is batches
        estimates = {"cupy": 100.0, "native-eager": eager_estimate, "native": 50.0}
        return {"estimated_training_seconds": estimates[plan]}, {
            "loss": np.array(1.0 if plan != "native" else native_value)
        }

    monkeypatch.setattr(execution_plan, "_probe_plan", probe)
    result = execution_plan.select_execution_plan(program, {}, allow_graph=allow_graph)
    assert result["selected_plan"] == expected
    assert result["search_seconds"] == 10.0
    assert result["candidates"]["native"]["status"] == native_status


def test_projected_training_includes_startup_each_epoch_and_the_tail():
    # Four sampled full batches (warmup, capture and two replays), plus tail.
    assert execution_plan._project_training([2, 3, 1, 1, 4], 10, True, 3) == 51
