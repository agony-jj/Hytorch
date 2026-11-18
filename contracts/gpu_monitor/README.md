# GPU Monitor 接口

Runner 在训练开始时按启用状态启动采集，持续运行至结束或失败，在内部读取窗口并负责停止采集。缺测不填零，采集失败须记录。窗口结果只交给 Runner。

## 输入示例

```json
{
  "run_id": "demo-01",
  "gpu_ids": [
    0
  ],
  "epoch": 2
}
```

## 输出示例

```json
{
  "status": "succeeded",
  "payload": {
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
  "events": [],
  "error": null,
  "mock": true
}
```

[输出 Schema](output.schema.json)。示例均为模拟数据。失败沿用 AgentResult，提供 error 及已取得的部分结果。
