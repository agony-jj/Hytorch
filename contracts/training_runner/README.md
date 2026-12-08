# Training Runner 交接约定

初版采用同进程调用。Builder 的构建阶段交付可执行训练程序对象，Scheduler 将对象原样交给 Runner。接口调用形式约定为 `run(program, controls)`。程序对象作为 Python 参数传递，不做 JSON 序列化。controls 从本次运行和 Master 对应模块条目提取，原样保留启用状态、条件、上下文和证据。

## 启动参数 controls 示例

```json
{
  "run_id": "demo-01",
  "gpu_monitor": {
    "activation": "on",
    "trigger": null,
    "context_summary": "监控 GPU",
    "evidence": [
      "监控 GPU"
    ]
  },
  "operator_optimization": {
    "activation": "on",
    "trigger": null,
    "context_summary": "优化矩阵乘法",
    "evidence": [
      "优化矩阵乘法"
    ]
  }
}
```

启用监控时，Runner 启动持续采样，并在正常或异常退出时停止。优化只在配置允许且条件满足时发起，Runner 每次应用一项建议，经过观察窗口后调用 Evaluator，并执行保留或回退。实际处置结果用于写入 Memory。内部窗口与历史操作由 Runner 管理。

## 结束返回

仅在完成或失败后返回一次公共 [AgentResult](../common/agent_result.schema.json)。payload 的三类数据按 [Reporter 输入](../reporter/input.schema.json) 中的同名字段组织，便于 Scheduler 原样转交。失败时设置 status=failed 和非空 error，保留已经观测到的指标、产物和未评估策略。

```json
{
  "status": "succeeded",
  "payload": {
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
  },
  "events": [],
  "error": null,
  "mock": true
}
```

默认 CLI 通过 module_scheduler 调用 Runner 一次。旧的阶段模拟入口保留检查点驱动流程。

## 单进程实现

`TrainingRunner.run` 接收 Builder 装配后的程序，调用 Hytorch Trainer 执行训练和验证。训练计划启用测试时，使用训练结束时的模型权重评价测试集，并记录 `test_*` 指标。Runner 汇总实际完成轮数、最后一轮指标及已保存产物。训练失败时仍返回已完成轮次的指标、产物和失败原因。早停属于正常完成。

Scheduler 可通过 `execute(master, modules, runner=TrainingRunner())` 接上真实 Runner，构建阶段应返回真实 `TrainingProgram`。真实 GPU Runner 支持独立启用 GPU Monitor。启用算子优化后，默认在正式训练前选择执行方案，产物为 `artifacts/execution_plan.json`，所选方案和试选耗时也会交给 Reporter。逐轮试选模式通过 `operator_optimization_mode=online` 启用，需要 GPU Monitor。 [训练前执行方案选择](../../README.md#7-训练前执行方案选择)

从仓库根目录运行如下命令，可执行 CPU 训练并查看返回的 AgentResult。

```powershell
python -m autopilot.training_builder.train --config contracts/training_builder/examples/spiral_mlp.json
```
