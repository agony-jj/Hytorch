# Memory 接口

真实算子选择的 Q/N 与审计记录新增 OperatorMemory（SQLite），详见 [阶段二说明](../operator_optimization/stage2.md)。下方为旧 Mock 协议示例；真实结算目前通过 record_feedback 调用，后续 Evaluator 接入时转换，不将两套记录格式直接混写。

Operator 按 workload_key 查询历史。Evaluator 在收到实际处置结果后提交写入，Memory 返回持久化确认。写入失败由 Runner 标记历史不完整。

## 输入示例

```json
{
  "operation": "write",
  "record": {
    "run_id": "demo-01",
    "workload_key": "cnn-demo",
    "epoch": 2,
    "proposal": {
      "action": "apply",
      "strategy_id": "matmul-B",
      "change": {
        "operator": "matmul",
        "before": "A",
        "after": "B"
      }
    },
    "evaluation": {
      "metric": "samples_per_second",
      "before": 100,
      "after": 110,
      "direction": "maximize",
      "reward": 0.1,
      "decision": "keep"
    },
    "outcome": "kept"
  }
}
```

## 输出示例

```json
{
  "status": "succeeded",
  "payload": {
    "operation": "write",
    "record_id": "demo-01:2:matmul-B"
  },
  "events": [],
  "error": null,
  "mock": true
}
```

[输出 Schema](output.schema.json)。示例均为模拟数据。失败沿用 AgentResult，提供 error 及已取得的部分结果。

## 首次查询示例

```json
{
  "operation": "query",
  "workload_key": "cnn-demo"
}
```

```json
{
  "status": "succeeded",
  "payload": {
    "operation": "query",
    "records": []
  },
  "events": [],
  "error": null,
  "mock": true
}
```
