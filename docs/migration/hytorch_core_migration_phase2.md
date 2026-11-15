# Hytorch 核心迁移：阶段二记录

日期：2026-11-15。

已将来源 `hytorch_framework/hytorch/` 中的框架更新迁入 `hytorch_gpu_transformer/` 工作区：覆盖与主线工作区无已跟踪修改冲突的五个核心文件，加入 26 个框架包新增文件，并迁入新测试、CUDA 脚本、示例、基准、相关文档、CPU/GPU 依赖清单和 CPU 冒烟脚本。共复制 70 个文件；复制后逐文件核对 SHA-256。未覆盖项目 README、现有需求文件、同名原有测试及 Autopilot 源码。

来源为 `experiment/full-native-cuda-20261108` 快照，记录 HEAD `1d1b40ff77fabff63007811df83f2e1bb9de8b83`；快照也包含未提交更改，不能把它视为该提交的精确内容。详细来源信息仍在来源目录 `SOURCE_INFO.json` 中。

基础检查：框架包 61 个 Python 文件通过语法解析；Autopilot 测试 75 项通过；`git diff --check` 未报告空白错误。CPU 冒烟因当前 Python 缺少 NumPy 未运行成功，分布式、CUDA 和框架完整测试留待阶段三。已在问题记录中登记。

执行时现有 DeepSeek 工作区变更尚未提交，迁移在当前 main 工作区进行；没有创建集成分支、提交或推送。后续整理提交时需分开两类改动。
