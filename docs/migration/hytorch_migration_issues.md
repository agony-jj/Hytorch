# Hytorch 框架迁移问题记录

用于持续记录迁移过程中发现的问题、影响、处理进展和验证结果。

## ISSUE-001：分布式训练默认任务入口缺失

- **发现阶段**：阶段一，迁移范围梳理。
- **状态**：待确认。
- **问题**：新版框架的 `hytorch/distributed/config.py` 将 `TrainingConfig.task_factory` 默认设为 `donkeycar_hy.ps_task:DonkeyTask`，但在来源快照和当前目标项目的 `donkeycar_hy/` 中均未找到 `ps_task.py`。
- **影响**：按默认值运行相关分布式训练时，任务工厂无法导入对应模块。迁入分布式源码本身不足以证明默认训练入口可以运行。
- **待确认事项**：向代码提供方确认该适配器是否另有来源、默认入口是否已经更改，以及是否应由调用方显式提供任务工厂。
- **后续处理方向**：依据确认结果获取或调整适配器；也可在测试中提供符合 `TrainingTask` 协议的独立任务，用于验证分布式运行链路。具体方案尚未确定。
- **验证结果**：尚未进行实际运行验证，问题来源于静态代码与文件检查。

## ISSUE-002：CPU 运行环境缺少 NumPy

- **发现阶段**：阶段二，迁入后的基础检查。
- **状态**：待处理。
- **现象**：执行 `python quickstart_cpu.py` 时，当前 Python 环境报 `ModuleNotFoundError: No module named 'numpy'`。
- **影响**：尚不能验证真实 CPU 训练和依赖该环境的框架测试。
- **待确认配置**：Python 版本、CPU 依赖安装环境，以及来源 `requirements-cpu.txt` 中固定的 NumPy 版本与现有工程依赖的兼容性。未修改现有 `requirements.txt`。

## ISSUE-003：分布式默认运行配置需要适配

- **状态**：待确认。
- **现象**：除 ISSUE-001 的缺失任务工厂外，`TrainingConfig` 默认数据路径指向来源机器；默认设备为 GPU、编号 0。
- **影响**：不能直接把这些默认值作为当前项目的可用运行配置。
- **待确认配置**：实际任务工厂、数据来源与路径、设备和可见 GPU 编号，以及单机、PS、Ring 和通信方式的使用范围。迁入阶段保留原值，避免未经确认改变框架行为。

## ISSUE-004：可选基准脚本的来源信息依赖

- **状态**：待处理。
- **现象**：`benchmarks/bench_numpy_donkey_training.py` 读取项目根目录 `SOURCE_INFO.json`，本次没有将原快照元数据放到该位置；脚本还依赖 Linux 工具及特定 BLAS 环境。
- **影响**：当前不能保证该可选基准能在合并仓库直接运行。即使复制原文件，其 `git_head` 也是来源快照的提交，不是合并仓库版本。
- **待确认事项**：该基准是否需要保留，以及如何区分快照来源和当前仓库版本，不能将来源哈希冒充当前版本。

## ISSUE-005：历史实验文档链接不完整

- **状态**：已记录，待整理。
- **现象**：迁入的实验索引等文档指向来源环境的历史 `runs/`，快照未包含这些输出。
- **影响**：部分历史报告链接无法在当前仓库打开。原文的历史测试结果不代表迁移后的验证结果。
- **后续处理**：标注历史来源和不可用产物；在验证阶段记录本环境真实结果。

## ISSUE-006：迁移前基线尚未独立提交

- **状态**：待整理。
- **现象**：迁移前 DeepSeek 改动与观察记录仍未提交；本次迁移按用户要求在当前 `main` 工作区进行，尚未建立集成分支或提交。
- **影响**：工作区同时包含两类改动，后续提交时需要按文件分组，避免混淆迁移范围。未推送或修改远程仓库。

## ISSUE-007：Nsight 主机测试不兼容 Windows

- **状态**：已修复并复测。
- **原因**：测试替身依赖 POSIX shebang 启动；超时清理调用 Windows 不支持的 os.killpg。
- **处理**：Windows 测试替身通过当前 Python 启动，仍运行真实子进程；Windows 超时使用 terminate/kill，POSIX 保留进程组清理。
- **边界**：Windows 当前只保证终止直接子进程，不能视作已实现完整进程树清理；真实 Nsight 工具采集仍需单独验收。
- **结果**：Tpytorch 下六组 CPU/主机测试 60 passed、4 skipped（C backend unavailable）。

## ISSUE-008：Windows CUDA 编译环境及中文路径

- **状态**：已修复，GPU 基础验收通过。
- **原因**：PowerShell 未加载已安装的 VS 2022 x64 编译环境，导致找不到 cl.exe；加载后发现 nvcc 链接阶段中文绝对输出路径导致 LNK1104，日志解码异常还会掩盖原错误。
- **处理**：使用 Launch-VsDevShell.ps1 加载 x64 环境；编译脚本在输出目录内使用相对输出文件名，并容错处理编译日志编码。
- **结果**：CUDA DLL 编译成功；validate_cuda.py 45 passed；runs/gpu_check_windows_fix_01/environment.json 为 PASSED / EXECUTED。
- **范围**：以上不代表分布式真实训练、完整 Nsight 采集及全部性能收益已验收。

## ISSUE-009：CPU C backend DLL 位数不匹配导致 4 项测试跳过

- **状态**：已定位并修复。
- **根因**：Tpytorch 为 64 位 Python，但用户临时目录 `hytorch_gemm_build/hytorch_gemm_kernel_v2.dll` 的 PE Machine 为 `0x14c`（32 位 x86），因此加载报 WinError 193。本机 PATH 中的 GCC 为 `C:\Strawberry\c\bin\gcc.EXE`，目标为 `mingw32`。该工具链能产生不兼容的 32 位 DLL；旧加载器只判断编译退出码，且优先使用临时缓存，不检查架构，因而也不会继续寻找项目内的 64 位 DLL。
- **处理**：加载器增加 Windows PE 文件头及架构校验，跳过不兼容缓存，拒绝不兼容编译产物；使用已有 MSVC x64 环境重建缓存。同时容错处理编译日志编码，消除 GBK 解码线程警告。
- **验证**：重建缓存的 PE Machine 为 `0x8664`，普通终端 `c_backend_available()` 返回 True；原 4 项测试实际执行通过。新缓存目录下六组 CPU/主机侧测试结果见本次复测。
- **说明**：这不是 blocked_packed 算法数值错误，也与 GPU CUDA DLL 无关。其他库损坏或依赖缺失仍可能导致加载失败，本次仅解决已确认的架构不匹配问题。
- **最终复测**：使用全新缓存触发首次编译，64 passed，无 skipped、无 warning（11.80 秒）。
