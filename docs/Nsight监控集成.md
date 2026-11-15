# TrainingMonitor 与 Nsight 集成

本功能提供统一诊断启动入口：TrainingMonitor 采集训练阶段与资源状态，Nsight Systems 采集执行时间线，Nsight Compute 采集选定 kernel 的硬件指标。默认训练不启动 profiler，不改变计算后端或 CUDA kernel。

## 快速使用

在仓库根目录运行，Python 环境需要能导入 HyTorch。先检查安装、GPU 占用与进程：

```bash
python -m hytorch.nsight doctor
```

`doctor` 只读，不创建 CUDA context。NCU 已安装或驱动参数允许 profiling 都不等于实际计数器采集成功。使用者必须确认 GPU 空闲且有使用权限；本模块不会自动挑选 GPU，不会终止已有任务。未指定 `--gpu` 且未设置非空 `CUDA_VISIBLE_DEVICES` 时会拒绝启动，防止意外使用默认 GPU 0。

本机 PATH 中的 `nsys` 是 2022.4，另外安装了 2025.1.3，因此本机验证显式指定新版路径。工具查找顺序：`--executable` → `HYTORCH_NSYS` / `HYTORCH_NCU` → PATH → 常见安装目录。不会安装、升级工具或修改 PATH。

以下 GPU UUID 仅为本机 GPU 1 的示例，每次执行前仍须确认占用和权限：

```bash
python -m hytorch.nsight run \
  --tool nsys \
  --executable /opt/nvidia/nsight-systems/2025.1.3/bin/nsys \
  --gpu GPU-0bc09ee6-967a-b53d-bf80-38379585cf08 \
  --output runs/nsight --timeout 90 \
  -- python examples/training_monitor.py --device cuda --steps 2
```

```bash
python -m hytorch.nsight run \
  --tool ncu --executable /usr/local/cuda/bin/ncu \
  --gpu GPU-0bc09ee6-967a-b53d-bf80-38379585cf08 \
  --phase forward --launch-count 1 --timeout 60 \
  --output runs/nsight \
  -- python examples/training_monitor.py --device cuda --steps 2
```

NCU 默认 basic；`--phase backward` 选择 `hytorch_backward/` 的 NVTX push/pop 范围。`--kernel 'regex:.*gemm.*'` 可按 kernel 筛选；`--launch-skip` 和 `--launch-count` 遵循 NCU 对过滤后的 launch 的语义。未匹配到 kernel 会报告 `no_metrics_collected`，不会视为采集成功。

按本机 NCU 支持情况，可使用重复的 `--section` 参数选择 `SpeedOfLight`、`LaunchStats`、`Occupancy`，或后续选择 `SchedulerStats` / `WarpStateStats`。入口保存实际 `--list-sets` / `--list-sections` 结果；先检查这些文件。所选 section 不支持时保留工具错误，不自动替换为其他指标。

Systems 的预设是 CUDA/NVTX/OS runtime 时间线，关闭 CPU sampling/context-switch 采集。资源利用率、温度、功耗仍由 TrainingMonitor 采样；**这个预设没有打开 Systems GPU Metrics 硬件采样**。Systems 使用短目标程序控制采集范围，`--phase` / `--kernel` / `--section` 仅用于 NCU。

`--launch-count` 只限制 NCU 采集数，不限制训练本身的步数。目标程序应显式使用短配置；超时会终止本入口自己的进程组，不接触其他用户的进程。

## 接入已有训练代码

目标程序必须使用启用的 TrainingMonitor，并在训练循环中显式划分 step/phase；入口不会自动改写任意 Python 程序。

```python
from hytorch.profiling import TrainingMonitor

with TrainingMonitor(enabled=True, cuda_backend='cupy') as monitor:
    for step in range(2):
        with monitor.step(step, batch_size=4):
            with monitor.phase('forward'):
                prediction = model(x)
            with monitor.phase('loss'):
                loss = loss_fn(prediction, target)
            with monitor.phase('backward'):
                model.cleargrads()
                loss.backward()
            with monitor.phase('optimizer'):
                optimizer.update()
```

普通运行保持默认 `nvtx=None`（无诊断环境变量时关闭）。直接 `nvtx=True` 可以手动开启标记，`nvtx=False` 可以覆盖启动器设置。`timing=False` 不产生 step/phase 标记。CuPy / PyTorch 使用已有 CUDA NVTX 接口；CPU-only 模式显式开启 NVTX 时可使用可选 `nvtx` Python 包，缺失时记录 UNAVAILABLE，不影响训练。

启动器只给子进程设置：

- `HYTORCH_MONITOR_NVTX=1`：启用 NVTX 标记。
- `HYTORCH_MONITOR_OUTPUT`：将子进程所有 TrainingMonitor 输出统一重定向到本次诊断目录；优先于构造参数。
- `HYTORCH_PROFILER_TOOL` / `HYTORCH_PROFILER_RUN_ID`：关联实验身份，标记为诊断采集。
- 显式 `--gpu` 时设置子进程的 `CUDA_VISIBLE_DEVICES`。推荐物理 UUID；子进程使用逻辑设备 0。不会修改父进程环境。

Python 调用入口同样可用：

```python
from hytorch.nsight import run_profile
folder, session = run_profile(
    'nsys', ['python', 'examples/training_monitor.py', '--device', 'cuda', '--steps', '2'],
    executable='/opt/nvidia/nsight-systems/2025.1.3/bin/nsys',
    gpu='GPU-0bc09ee6-967a-b53d-bf80-38379585cf08', output_dir='runs/nsight')
```

## 输出与成功判定

每次创建独立 `nsys_*` / `ncu_*` 目录，不覆盖历史结果：

- `SESSION.json`：实际命令、工具版本、退出码、诊断状态、关联的监控摘要。
- `REPORT.md`：简要状态与故障处理建议。
- `capture.stdout` / `capture.stderr` / `capture.json`：原始日志和进程记录。
- `trace.nsys-rep` / `trace.ncu-rep`：工具实际生成的原始报告（失败可能不存在）。
- Systems：`cuda_gpu_kern_sum.csv`、`cuda_api_sum.csv`、`nvtx_sum.csv`、`nvtx_kern_sum.csv`，以及各自导出日志。最后一个表给出 NVTX 范围内提交的 kernel 名称、次数和累计 GPU 时间，可查看 backward 中实际出现的逐元素操作。
- Compute：`metrics.csv`，仅包含成功导出的有数值的指标，保留原始单位、kernel 名称和调用标识。不能把不同单位直接相加。
- `monitor/run_*/`：原有 STEP_TIMINGS、GPU_SAMPLES、CPU_SAMPLES、SUMMARY 文件。

真正成功需进程退出成功、生成报告且成功解析到 kernel 汇总或数值指标。Systems 有 kernel 但某项导出为空时为 `partial_success`。CLI 成功/部分成功返回 0，采集失败或无数据返回 2；详细原因以 SESSION 为准。目标不使用监控模块时，profiler 可独立成功，但明确标记 `no_monitor_output`。

NCU 的 `ERR_NVGPUCTRPERM`、`InterprocessLockFailed`、计数器忙、未知工具/目标程序错误分别分类。不会删除共享锁、改 TMPDIR、sudo/setcap 或更改驱动权限。未知错误保留原始日志，不笼统归因为权限不足。

## 数据解读边界

- 诊断训练会被 profiler、首次编译与初始化扰动，不能作为正式吞吐或训练加速证据。
- NVTX 是 CPU 范围。`nvtx_sum` 汇总嵌套 step 和 phase，不可直接相加；也不能冒充 GPU kernel 累计时间。
- CUDA Event 区间包含流上的空闲等待；CPU 区间、GPU 区间、kernel 累计时间不能相加或相减得到“纯 Python 开销”。
- 启动器通过本次 run ID、phase 标签关联结果，没有实现跨运行时间戳拼接或自动根因判定。
- `nvtx_kern_sum` 保留工具自身的范围归因，嵌套范围可能重复计数；跨线程启动不能假定自动归入父线程 phase。需结合时间线检查，不能据此自动认定某个 kernel 是冗余的。
- 当前不自动生成 occupancy/warp stall 结论。只有实际 NCU 采集成功的指标才能用于硬件瓶颈分析。
- 正式端到端性能评测仍应独立运行，关闭 profiler，并控制监控开销。

参考：NVIDIA [NCU CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)、[NCU Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)、[Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)。本机具体参数以安装版 `--help` 为准。
