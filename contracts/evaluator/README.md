# Strategy Evaluator 接口

真实效果评估器已实现，采用等工作量的训练耗时奖励，详见 [阶段三设计与调用约定](stage3.md)。窗口结构见 [window.schema.json](window.schema.json)，真实输出版本为 2.0。下方为保留兼容的旧 Mock 示例，不作为真实评估器的调用格式。

Runner 实际应用策略并完成观察窗口后再提交评估。示例以吞吐量相对提升计算奖励。窗口不完整时记录未评估，不生成奖励。Runner 执行保留或回退后反馈实际结果，供评估器组织 Memory 记录。

## 输入示例

```json
{
  "proposal": {
    "action": "apply",
    "strategy_id": "matmul-B",
    "change": {
      "operator": "matmul",
      "before": "A",
      "after": "B"
    }
  },
  "metric": "samples_per_second",
  "direction": "maximize",
  "baseline": 100,
  "observed": 110
}
```

## 输出示例

```json
{
  "status": "succeeded",
  "payload": {
    "metric": "samples_per_second",
    "before": 100,
    "after": 110,
    "direction": "maximize",
    "reward": 0.1,
    "decision": "keep"
  },
  "events": [],
  "error": null,
  "mock": true
}
```

[输出 Schema](output.schema.json)。示例均为模拟数据。失败沿用 AgentResult，提供 error 及已取得的部分结果。
