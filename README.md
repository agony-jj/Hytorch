# Hytorch 与 Autopilot Agent

自制深度学习框架，以及面向训练任务的意图理解和工作流调度系统。

当前 Autopilot 已实现 Master 意图理解、能力 profile 匹配、输出校验、调度图、训练检查点模拟、策略与 Memory 流程、Reporter 汇总。子模块与训练执行仍使用 mock；在线 Master 接入不代表真实模型训练已经实现。

## 目录

| 目录 | 内容 |
|---|---|
| `autopilot/` | Master、profile、接口、调度器、mock、Memory、Reporter |
| `hytorch/` | 框架、数据加载、网络、优化器与训练等组件 |
| `tests/` | 自动化测试，包含 Autopilot 验收测试 |
| `docs/` | 设计、输出 schema、阶段验收与流程图 |
| `examples/`、`benchmarks/` | 示例与框架性能测试；后者不是 Benchmark Agent |
| `serving/`、`deploy/`、`scripts/` | 服务、部署与运行脚本 |
| `test_cnn/`、`test_transformer/`、`contrast_exp/`、`donkeycar_hy/` | 历史实验、示例与测试脚本 |

## Autopilot 快速验证

在本 README 所在目录使用 Python 3.11。Autopilot 使用 Python 标准库，可以先独立验证：

```powershell
python -m unittest discover -s tests -p 'test_autopilot*.py'
python -m autopilot --demo --master-only
```

在线意图理解使用 DeepSeek 的 `deepseek-flash`。在启动前，在自己的 PowerShell 会话中设置 `DEEPSEEK_API_KEY` 环境变量，然后执行：

```powershell
$env:DEEPSEEK_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'DeepSeek API Key' -AsSecureString)).Password
python -m autopilot --master-only
```

密钥在启动前隐藏输入，仅保存在当前 PowerShell 进程的环境变量中，不写入代码或配置文件。离线完整 mock 流程：

```powershell
New-Item -ItemType Directory -Force autopilot_runs | Out-Null
$memoryFile = Join-Path 'autopilot_runs' ("memory-" + [guid]::NewGuid().ToString() + '.jsonl')
python -m autopilot --demo --simulate-full --mock-resource-pressure --memory-file $memoryFile
```

框架和部署相关功能另需安装依赖：`python -m pip install -r requirements.txt`。GPU 和部分历史实验还可能需要对应环境的 CuPy、PyTorch 或数据集；此依赖文件不保证覆盖所有历史实验。

仓库不提供预生成权重。需要运行 serving 示例时，安装依赖后先执行 `python examples/create_serving_demo_model.py`，在本地生成 `model.json` 与 `weights.npz`。数据集按对应示例获取，运行结果保存在本地。

## 协作入口

- [Master 与使用说明](docs/autopilot_implementation.md)
- [调度器开发计划](docs/autopilot_scheduler_development_plan.md)
- [GitHub 提交范围与协作说明](docs/github_repository_guide.md)

后续从共同基线分别开发 Benchmark 和 Training Builder；合并前先约定并验证两者的输入输出接口。

## 文档与迁移记录

参见 [文档导航](docs/README.md)；本次迁移的已知问题和验收边界见 [迁移问题记录](docs/migration/hytorch_migration_issues.md)。
