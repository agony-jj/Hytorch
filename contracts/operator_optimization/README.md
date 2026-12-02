# Operator Optimization 接口

阶段四、五已完成单卡真实训练接入，运行方式、边界及实测结果见 [闭环验收](acceptance.md)。真实实现通过 OperatorLoop 组织候选验证、选择、测量、评价、回退与历史记录。

候选过滤、softmax 探索选择与 SQLite Memory 的接口详见 [阶段二实现说明](stage2.md)。输出继续遵守本目录 Schema；下方 A/B 示例仅供旧 Mock 使用，真实选择器已通过 OperatorLoop 接入 Runner。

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
