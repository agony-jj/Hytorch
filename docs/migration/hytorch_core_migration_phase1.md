# Hytorch 核心迁移：阶段一清单

检查日期：2026-11-15。目标仓库为 `hytorch_gpu_transformer/`；来源快照根目录为 `hytorch_framework/hytorch/`，其中 Python 包在其下的 `hytorch/`。

## 现状与范围

- 本地 `main` 有未提交的 DeepSeek 替换和 Master 意图观察记录；在建立集成基线前需先保存并验证。当前未获取远程最新状态。
- 来源 `SOURCE_INFO.json` 标识原分支 `experiment/full-native-cuda-20261108`、HEAD `1d1b40ff77fabff63007811df83f2e1bb9de8b83`，并明确包含未提交改动。它是工作区源码快照，不等同于该提交。
- 目标是迁入框架能力与必要配套文件，保留 Autopilot；不在本次迁移中接入 AutoPilot 策略决策或实现 Training Builder。

## 文件迁移清单

| 来源（相对于快照根） | 目标（相对于项目根） | 处理 |
| --- | --- | --- |
| `hytorch/core.py`、`functions.py`、`functions_conv.py`、`layers.py`、`optimizers.py` | 同名 `hytorch/` 文件 | 五个已有文件内容不同，逐个审查和合并；不可只复制新增文件 |
| `hytorch/distributed/` | `hytorch/distributed/` | 新增整个分布式组件，包含 PS、Ring、传输协议及 proto |
| `hytorch/backends/cuda/` | `hytorch/backends/cuda/` | 新增 Python/CUDA 源码与 Native 范围说明；动态库需目标环境重新构建 |
| `hytorch/model_zoo.py`、`monitor_loop.py`、`nsight.py`、`profiling.py`、`training_monitor.py` | `hytorch/` 下同名文件 | 新增，保留互相依赖的运行代码 |
| `tests/` | 项目 `tests/` | 来源 19 个测试文件中 17 个新增、2 个与目标同名且内容一致；保留两侧测试与 Autopilot 测试 |
| `scripts/` | 项目 `scripts/` | 5 个新增脚本；CUDA 构建与验证需要 `build_cuda.py`、`validate_cuda.py`，其余按验证及示例依赖保留或说明 |
| `benchmarks/` | 项目 `benchmarks/` | 5 个新增脚本；GPU 冒烟使用 `bench_cuda_training.py`，其它复现实验按需保留 |
| `quickstart_cpu.py`、`examples/` | 同名位置 | CPU 冒烟和必要监控示例可迁入；检查现有文件与依赖 |
| `requirements-cpu.txt`、`requirements-cuda.txt` | 项目根或统一依赖文档 | 先核对现有依赖与版本约束，明确 CPU、GPU、分布式可选依赖，不能直接覆盖现有配置 |
| `docs/` 的 CUDA、Nsight 与实验文档 | 项目 `docs/` | 保留必要指南并注明来源；来源文档引用的历史 runs 未随快照提供，不能照搬为可用链接 |
| `SOURCE_INFO.json`、`START_HERE.md`、`VALIDATION.md`、`SHA256SUMS.txt` | 迁移记录或参考材料 | 保留来源和验证说明；原文件清单、哈希针对原快照，不代表合并后的仓库 |
| `donkeycar_hy/model.py`、`tub_dataset.py` | 现有同名文件 | 比较结果一致，原则上不覆盖 |

核心包对齐比较：新增 26 个文件，修改上述 5 个文件；过滤 IDE 文件和缓存后，目标核心包没有只在旧版存在的源码。文件字节差异不等于接口兼容结论。

## 阻塞与待确认

1. 分布式 `TrainingConfig.task_factory` 默认指向 `donkeycar_hy.ps_task:DonkeyTask`，两份目录均未发现该文件。迁入源码不代表默认分布式训练可用；需向来源确认任务适配器，或在后续实现符合 `TrainingTask` 协议的测试任务，再做真实运行验证。
2. 来源包未发现专门的分布式测试文件。应补充可重复的 CPU 小规模单机、多进程冒烟测试；gRPC/protobuf 模式需 `grpcio`、`protobuf`，Ring 要求该传输方式，依赖版本和平台支持需核对。
3. GPU 需匹配的 NVIDIA 驱动、CUDA Toolkit/nvcc、CuPy，部分对照测试需 PyTorch；GPU 验收须确认真实执行，跳过不算通过。监控可选 `psutil` 和 NVML 等依赖需分别检查。
4. `requirements-cpu.txt` 固定 NumPy 2.2.6，而 CUDA 列表为 `numpy>=1.24`；与目标工程及 Python 版本的兼容性尚未确认。
5. 原包 `VALIDATION.md` 记录的是 Linux/Python 3.10 的打包验证，不是本次集成验证；历史 A100 报告不等于当前设备结果。
6. 示例默认数据路径和 GPU 编号不能视为本机可用，应避免引入硬编码机器路径作为默认操作。

## 下一阶段的顺序

先固定 DeepSeek 工作区基线并建立集成分支；审查五个核心差异及新增源码的调用关系；分批迁入源码、必要脚本和测试；调整依赖及文档，再进入 CPU、分布式、AutoPilot 与 GPU 回归。阶段一只做清单和风险梳理，未迁入或测试任何框架代码。
