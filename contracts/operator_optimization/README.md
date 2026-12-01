# Operator Optimization 接口

[初版决策设计](design.md) 定义按生效前提组织候选、统一选择空间、耗时奖励、价值更新及 softmax 探索机制。下列 A/B 接口示例将在实现真实策略时对齐。

Runner 提供窗口、当前实现、已验证兼容的候选和可比历史。程序每次只提议一项变更，各 Worker 统一采用；无可用候选时返回 skip。示例 A、B 代表候选实现标识。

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
