# HyTorch 第四阶段完善工作完成报告

本文档对应 `framework_gap_completion_execution_plan.md` 中“第四阶段：训练可视化系统升级”的代码落地结果，并承接前三阶段的统一训练、日志记录、模型保存、量化与 Serving 能力。

## 1. 阶段目标

第四阶段目标是把第一阶段 `MetricRecorder` 产生的 `metrics.jsonl` 转换为可浏览、可对比、可导出的 Web 训练可视化系统。

本阶段完成内容：

- 新增 run 数据解析与对比模块。
- 新增训练 Dashboard Flask 应用。
- 新增浏览器端训练曲线页面。
- 支持历史 run 列表、单 run 指标曲线、多 run 对比。
- 支持 Markdown 对比报告导出。
- 新增可离线生成示例 run 的 demo。
- 新增第四阶段自动化测试。

## 2. 已完成代码模块

### 2.1 Run 数据解析模块

新增文件：

```text
hytorch/run_inspector.py
```

核心接口：

- `read_json(path, default=None)`
- `read_jsonl(path)`
- `list_runs(root_dir="runs")`
- `load_run(run_dir)`
- `available_metrics(records)`
- `metric_series(records, metric, record_type=None)`
- `summarize_run(run)`
- `compare_runs(run_dirs, metrics=None)`
- `export_markdown_report(run_dirs, output_path, metrics=None)`

功能说明：

- 读取第一阶段 `MetricRecorder` 生成的 `config.json`、`metrics.jsonl`、`summary.json`。
- 自动识别可绘制的数值指标。
- 支持按 `epoch` 或 `batch` 记录抽取曲线。
- 支持多个 run 的同一指标对比。
- 可导出 Markdown 格式对比报告。

### 2.2 Web Dashboard 服务

新增文件：

```text
serving/train_dashboard.py
```

页面入口：

- `/`
- `/train`

API：

- `GET /api/runs`
- `GET /api/runs/<run_id>`
- `GET /api/runs/<run_id>/metrics?metrics=loss&type=epoch`
- `GET /api/compare?runs=run-a,run-b&metrics=loss`
- `POST /api/report`

运行方法：

```bash
python serving/train_dashboard.py --runs_dir runs --host 127.0.0.1 --port 8010
```

访问：

```text
http://127.0.0.1:8010/train
```

说明：

- Dashboard 使用 Flask。
- 当前文件支持轻量导入；如果未安装 Flask，`--help` 仍可正常显示，创建 app 时会提示安装依赖。
- API 对 `run_id` 做了简单路径安全检查，避免越权读取 runs 目录外文件。

### 2.3 Dashboard 前端页面

新增文件：

```text
serving/templates/train_dashboard.html
serving/static/train_dashboard.css
serving/static/train_dashboard.js
```

页面功能：

- 左侧展示历史 run 列表。
- 支持勾选多个 run。
- 支持选择指标，例如 `loss`、`accuracy`、`val_loss`、`val_accuracy`、`samples_per_sec`。
- 支持选择记录类型：`epoch` 或 `batch`。
- 中间显示当前 run 指标曲线。
- 右侧显示 run 摘要，包括配置、summary、最后一条记录。
- 底部显示多 run 对比曲线。
- 支持导出 Markdown 对比报告。

前端实现方式：

- 原生 HTML/CSS/JavaScript。
- 使用 Canvas 绘制曲线。
- 不依赖外部 CDN 或前端构建工具。

## 3. 验证程序

新增验证脚本：

```text
examples/phase4_dashboard_demo.py
```

功能：

- 生成两个模拟训练 run：
  - `demo-baseline`
  - `demo-mixup`
- 每个 run 包含：
  - `config.json`
  - `metrics.jsonl`
  - `summary.json`
- 输出 Dashboard 启动命令和访问地址。

运行：

```bash
cd hytorch_gpu_transformer
python examples/phase4_dashboard_demo.py --runs-dir runs/phase4_dashboard_demo
```

启动 Dashboard：

```bash
python serving/train_dashboard.py --runs_dir runs/phase4_dashboard_demo --host 127.0.0.1 --port 8010
```

浏览器访问：

```text
http://127.0.0.1:8010/train
```

验收标准：

- 页面左侧能看到 `demo-baseline` 和 `demo-mixup`。
- 选择 `loss` 后能看到训练曲线。
- 勾选两个 run 后点击“对比选中 run”，能看到多 run 对比曲线。
- 点击“导出报告”后，生成：

```text
runs/phase4_dashboard_demo/comparison_report.md
```

## 4. 自动化测试

新增测试文件：

```text
tests/test_phase4_dashboard.py
```

覆盖内容：

- `list_runs()` 可以发现 run。
- `load_run()` 可以读取配置、summary 和 metrics。
- `compare_runs()` 可以生成多 run 指标序列。
- `export_markdown_report()` 可以导出 Markdown 报告。
- Flask 已安装时验证 Dashboard API：
  - `/train`
  - `/api/runs`
  - `/api/runs/<run_id>/metrics`
  - `/api/compare`
  - `/api/report`
- 验证 demo 脚本命令行帮助。

运行：

```bash
python -m unittest discover -s tests -p test_phase4_dashboard.py -v
```

## 5. 当前环境验证结果

已完成语法编译检查：

```bash
python -m py_compile hytorch\run_inspector.py hytorch\__init__.py serving\train_dashboard.py examples\phase4_dashboard_demo.py tests\test_phase4_dashboard.py
```

结果：通过。

已运行第四阶段测试：

```bash
python -m unittest discover -s tests -p test_phase4_dashboard.py -v
```

结果：

```text
Ran 3 tests
OK (skipped=1)
```

其中 1 个 Flask API 测试因当前 Python 环境未安装 Flask 被跳过。当前环境已成功验证：

- run 数据解析。
- 多 run 对比。
- Markdown 报告导出。
- demo 脚本命令行。

已运行 demo：

```bash
python examples\phase4_dashboard_demo.py --runs-dir runs\phase4_dashboard_demo
```

结果：成功生成示例 run 数据。

已验证 Dashboard 命令行帮助：

```bash
python serving\train_dashboard.py --help
```

结果：通过。

## 6. 阶段结论

第四阶段已经形成训练过程可视化闭环：

```text
Trainer / MetricRecorder
  -> runs/<run_id>/metrics.jsonl
  -> run_inspector
  -> train_dashboard API
  -> Canvas 曲线 / 多 run 对比 / Markdown 报告
```

这条链路直接复用了第一阶段的统一日志格式，并为后续实验对比、Web 展示、报告生成和答辩材料提供了统一数据入口。后续第五、六阶段可以继续把 VGG/ResNet、DonkeyCar、HyTorch vs PyTorch 对比实验的结果写入同一套 run 目录，再用本阶段 Dashboard 进行展示和导出。
