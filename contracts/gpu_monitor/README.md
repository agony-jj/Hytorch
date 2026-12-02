# GPU Monitor 接口

## 当前开发状态

真实采集适配器、Runner 接入和单卡 GPU 验收已完成，详见 [实现与验收记录](acceptance.md)。协议与统计口径见 [设计与验收规则](design.md)。多卡聚合已进行模拟测试，真实多卡验收仍需对应硬件环境。

输出在原字段基础上增加窗口时间范围、设备 UUID、采样数量、质量状态和错误信息。旧 Mock 仍可使用精简字段；真实适配器必须提供 window 以及每个设备的 sample_count、valid_samples、quality、errors，gpu_uuid 仅在身份解析成功时提供。

新增完整接口示例（均为说明性模拟数据）：

- [正常窗口](examples/window_ok.json)
- [指标不可用窗口](examples/window_unavailable.json)：成功组织窗口不等于成功取得所有指标，不能把缺测当成零。

Schema 检查字段类型和范围；时间先后、有效采样数不超过总数、设备去重、质量与指标一致性、事件一致性等由后续适配器程序校验。真实适配器还需校验上述扩展字段齐全。现有输入示例表示逻辑请求内容，不是已经实现的生命周期 API。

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
