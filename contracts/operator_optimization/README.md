# Operator Optimization 接口

真实单卡 Runner 启用算子优化后，默认通过 `autopilot/execution_plan.py` 在训练前试选整套执行方案。候选、产物与复现命令见 [训练前执行方案选择](../../README.md#7-训练前执行方案选择)。

`online` 模式通过 `OperatorLoop` 组织逐轮候选验证、选择、测量、评价、回退与历史记录。相关实现与实测见 [阶段二实现说明](stage2.md)、[初版决策设计](design.md) 和 [闭环验收](acceptance.md)。

下方为旧 Mock 接口示例。Runner 提供窗口、当前实现、已验证兼容的候选和可比历史。程序每次提议一项变更，各 Worker 统一采用。无可用候选时返回 skip。示例 A、B 代表候选实现标识。

## 输入示例

```json
{
  "monitor": {
    "run_id": "demo-01",
    "epoch": 2,
    "devices": [
      {
        "gpu_id": 0,
        "utilization_pct": 63,
        "memory_used_bytes": 1073741824
      }
    ],
    "events": []
  },
  "current": {
    "matmul": "A"
  },
  "candidates": [
    "A",
    "B"
  ],
  "history": []
}
```

## 输出示例

```json
{
  "status": "succeeded",
  "payload": {
    "action": "apply",
    "strategy_id": "matmul-B",
    "change": {
      "operator": "matmul",
      "before": "A",
      "after": "B"
    }
  },
  "events": [],
  "error": null,
  "mock": true
}
```

[输出 Schema](output.schema.json)。示例均为模拟数据。失败沿用 AgentResult，提供 error 及已取得的部分结果。
