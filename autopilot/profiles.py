"""Versioned capability profiles used to guide Master intent extraction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROFILE_PATH = Path(__file__).parent / "profiles" / "agents.v1.json"
EXPECTED_MODULES = frozenset({
    "benchmark", "training_builder", "transfer_learning", "gpu_monitor",
    "operator_optimization", "ps_training", "reporter",
})
VALID_INTENTS = frozenset({"train", "benchmark", "monitor", "optimize", "report"})


class ProfileError(ValueError):
    pass


def load_agent_profiles(path: Path | str = PROFILE_PATH) -> list[dict[str, Any]]:
    """Load and validate the v1 capability catalog before any model call."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProfileError(f"无法读取 Agent profile 库：{type(exc).__name__}") from exc
    if not isinstance(data, dict) or data.get("schema_version") != "1.0":
        raise ProfileError("Agent profile 库版本无效")
    agents = data.get("agents")
    if not isinstance(agents, list) or len(agents) != len(EXPECTED_MODULES):
        raise ProfileError("Agent profile 库模块数量不匹配")
    required = {"id", "name", "base_intents", "capabilities", "context_to_capture", "user_request_examples", "boundary"}
    seen: set[str] = set()
    for agent in agents:
        if not isinstance(agent, dict) or set(agent) != required:
            raise ProfileError("Agent profile 字段不匹配")
        agent_id = agent["id"]
        if not isinstance(agent_id, str) or agent_id not in EXPECTED_MODULES or agent_id in seen:
            raise ProfileError("Agent profile 模块标识无效或重复")
        seen.add(agent_id)
        for key in ("name", "boundary"):
            if not isinstance(agent[key], str) or not agent[key].strip():
                raise ProfileError(f"Agent profile 的 {key} 不能为空")
        for key in ("capabilities", "context_to_capture", "user_request_examples"):
            value = agent[key]
            if not isinstance(value, list) or not value or not all(isinstance(x, str) and x.strip() for x in value):
                raise ProfileError(f"Agent profile 的 {key} 无效")
        intents = agent["base_intents"]
        if (not isinstance(intents, list)
                or not all(isinstance(x, str) and x in VALID_INTENTS for x in intents)
                or len(intents) != len(set(intents))):
            raise ProfileError("Agent profile 的基础意图无效")
    if seen != EXPECTED_MODULES:
        raise ProfileError("Agent profile 库缺少模块")
    if {intent for agent in agents for intent in agent["base_intents"]} != VALID_INTENTS:
        raise ProfileError("Agent profile 库未覆盖全部基础意图")
    return agents


def catalog_for_prompt(agents: list[dict[str, Any]]) -> str:
    """Expose only semantic capability fields to the LLM, not routing internals."""
    visible = [
        {key: agent[key] for key in ("id", "name", "capabilities", "context_to_capture", "user_request_examples", "boundary")}
        for agent in agents
    ]
    return json.dumps(visible, ensure_ascii=False, separators=(",", ":"))
