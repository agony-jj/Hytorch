# GitHub 仓库整理与提交范围

## 仓库根目录

建议以内层 `hytorch_gpu_transformer/`（含 `autopilot/`、`hytorch/` 和本项目 README）作为仓库根目录。外层备份目录中的个人文档、`__MACOSX/` 等不属于项目。

此次整理只添加忽略规则和说明，不移动或删除现有文件，不创建提交，也不上传。检查时 Git 未将当前目录识别为有效仓库；外层虽然有 `.git` 目录，不能据此认为主分支已经建立。初始化前需要确认实际仓库位置，避免意外纳入外层文件。

## 推荐纳入版本管理

| 内容 | 原因 |
|---|---|
| `autopilot/` 全部源码与 `profiles/agents.v1.json` | 当前 Master 和 mock 调度基线；profile 是运行必需配置 |
| `hytorch/` 的 Python/C 源码 | Training Builder 后续需要调用；C 内核保留源码，忽略编译结果 |
| `tests/`、`serving/tests/` | 自动化验收与回归验证 |
| `docs/`，含 schema、drawio 及图像 | 共享接口、设计与验收约定；保留历史设计材料供查阅 |
| `examples/`、`benchmarks/` | 可复现示例及框架性能测试 |
| `serving/`、`deploy/`、`scripts/` | 框架既有服务与部署能力；保留 proto 及现有生成的 Python 文件 |
| `test_cnn/`、`test_transformer/`、`contrast_exp/`、`donkeycar_hy/` 中源码和说明 | 保留历史实现与实验入口，排除其中的数据和产物 |
| `requirements.txt`、Docker 文件、`.dockerignore`、`.gitignore`、`README.md` | 环境与项目入口 |

这里采用“完整项目源码”的范围，方便后续接入 Hytorch。历史实验脚本并不都属于自动化测试，不应把所有训练脚本当成单元测试一起运行。

## 保留本地、默认不提交

| 内容 | 处理 |
|---|---|
| 任意层级 `data/` | 下载的数据集，包括 MNIST、SVHN |
| `*.npz`、`*.npy`、`*.pt`、`*.pth`、`*.ckpt`、`*.onnx` | 权重、数组或导出模型；由脚本生成 |
| 根目录 `model.json` | 与演示权重配套生成；用 `examples/create_serving_demo_model.py` 重建 |
| `runs/`、`autopilot_runs/`、`outputs/`、`logs/` | 指标、Memory、报告、截图、TensorBoard 等运行产物 |
| Python/编译缓存、虚拟环境、IDE 与系统文件 | 本地环境信息 |
| `.env`、`.env.*`、私钥文件 | 本地凭据；仅允许无真实凭据的 `.env.example` 模板 |
| `reference/` | 外部参考工程及其缓存；需要纳入时单独确认来源、许可与必要范围 |
| `build_listening_review_doc.py` | 与 Hytorch 无关的听力文档生成脚本 |

没有全局忽略 JSON、JSONL 或图片：profile、schema、测试样例和文档图需要提交。新实验应把运行数据写到 `autopilot_runs/` 或 `outputs/` 等已忽略目录。未来如需提交小型固定权重测试样例，应明确添加例外规则，避免误把实际大模型纳入仓库。

忽略规则只影响未跟踪文件；如果文件之前已经提交，新增 `.gitignore` 不会移除已有跟踪或历史内容。

## 提交前验证

在内层项目目录运行：

```powershell
python -m unittest discover -s tests -p 'test_autopilot*.py'
```

建立有效 Git 仓库后，先检查候选文件，再暂存并检查：

```powershell
git status --short --untracked-files=all
git add --dry-run .
git add .
git diff --cached --stat
git diff --cached --check
```

应看到源码、配置、文档、测试；不应看到实际 Key、数据集、权重、Memory、缓存或个人文件。`.gitignore` 无法阻止硬编码在源码里的密钥，暂存内容仍需检查。此次只做常见 Key/私钥模式检查，不代表全面凭据审计。

Autopilot 测试通过只代表当前 mock 工作流基线通过验收，不能替代框架所有模块的测试或真实在线 API 验证。

## 下一轮协作

1. 把当前可运行版本确立为 `main`，标明子模块仍是 mock。
2. 共同确定 Benchmark 输出与 Training Builder 输入契约、错误格式、固定示例。
3. 从相同基线创建 `feature/benchmark` 和 `feature/training-builder`。
4. 各分支实现并测试；公共接口变更及时同步。
5. 分别通过 PR 合入，完成真实 Benchmark 到 Builder 的联调后再开始下一轮。

当前整理没有更改模块接口、依赖版本或训练行为，也没有添加未经团队确认的开源许可证。
