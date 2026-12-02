# Reporter 接口

真实 Reporter 已实现，详见 [实现流程、运行指令与验收](implementation.md)。输入输出沿用本目录 Schema，以下示例仍可用于 Mock。统一 Scheduler 真实接入待下一阶段完成。

Scheduler 在训练完成或失败后提交六类材料。报告生成成功与实验成功分别记录。失败实验只总结已取得的结果、失败环节和原因。初版以 Markdown 返回正文，缺失指标不补写。输入定义见 [input.schema.json](input.schema.json)。

## 输入示例

```json
{
  "task": {
    "run_id": "demo-01",
    "description": "训练 CNN，监控 GPU 并尝试优化矩阵乘法。",
    "mock": true
  },
  "execution": {
    "status": "succeeded",
    "calls": [
      {
        "node_id": "training_runner",
        "status": "succeeded"
      }
    ]
  },
  "configuration": {
    "status": "complete",
    "training": {
      "model": "CNN"
    }
  },
  "training": {
    "status": "completed",
    "completed_epochs": 4,
    "metrics": {
      "loss": 0.4
    }
  },
  "resource_optimization": {
    "status": "completed",
    "monitor_windows": [
      {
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
      }
    ],
    "strategy_records": [
      {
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
    ],
    "memory_incomplete": false
  },
  "artifacts": []
}
```

## 输出示例

```json
{
  "status": "succeeded",
  "payload": {
    "run_id": "demo-01",
    "format": "markdown",
    "content": "模拟训练完成 4 轮，loss 为 0.4。矩阵乘法切换到 B 后，示例窗口吞吐量从 100 增至 110 样本/秒，保留该策略。"
  },
  "events": [],
  "error": null,
  "mock": true
}
```

[输出 Schema](output.schema.json)。示例均为模拟数据。失败沿用 AgentResult，提供 error 及已取得的部分结果。
