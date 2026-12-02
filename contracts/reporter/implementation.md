# Reporter 第一阶段实现与验收

## 实现流程

1. 校验 Scheduler 六类输入及有限数值，深拷贝材料并按敏感键名脱敏。
2. 程序提取任务状态、实际指标、调用结果、优化处置等事实，缺省信息明确说明。
3. 使用与 Master 相同的 DeepSeekModel；LLM 从事实 ID 中选择摘要重点及顺序，不能新增指标或建议。程序将选中事实原样组装为说明，附上完整配置、指标、优化记录和产物索引。
4. 模型异常、无效 JSON、未知事实 ID 或重复 ID 时生成确定性的基础报告；报告生成状态独立于实验状态。
5. 写入 report.md、materials.json、facts.json、generation.json、result.json。运行目录必须为空，避免覆盖既有报告。

实现入口：autopilot.reporter.generate_report(materials, model, output_dir=...)。输入输出复用本目录 Schema。旧 mock_reporter/validate_report 转移至 reporter_legacy.py 并重导出，保持旧工作流兼容。

generation.json 的 mode 为 llm_grounded 或 template，warning 说明回退原因，summary_fact_ids 对应 facts.json。结构化 result.json 遵守原 AgentResult，不向 payload 添加未经约定字段。

初版用 LLM 做摘要事实选择，而非自由生成未经核实的正文；完整正文由程序组织。模型材料最多 200 条事实、每条最多 1500 字符，配置和详细记录完整保存在本地报告；不读取产物路径指向的文件，防止报告程序擅自展开外部文件。按键名脱敏无法保证任意自然语言中的凭据被识别，输入材料不得包含凭据。

报告只总结已提供的信息；缺失指标不补值，不把未提供的结果推断为成功。优化收益注明局部窗口限制。文件保存失败按报告失败处理，调用方保留训练结果。

## 运行

在项目目录、Tpytorch 环境中：

```powershell
python -m autopilot.reporter --input runs/reporter-materials.json --output-dir runs/report-new
```

模型从预先设置的 DEEPSEEK_API_KEY 环境变量读取凭据，不写入配置。未提供 Key 时生成基础报告；可显式使用 --offline。

```powershell
python -m pytest -q tests/test_reporter.py
```

测试包括正常摘要、实验失败、缺省指标、模型连接异常、无效响应、虚构事实拒绝、脱敏、输入协议、输出协议及禁止覆盖。现阶段尚未替换 Scheduler 的 Mock 调用，统一入口接入属于下一阶段。

## 本轮验收结果

2026-12-02：Reporter 专项及相关旧工作流回归共 98 项通过。真实小车训练材料已生成基础报告：runs/reporter-real-offline/report.md；模型连接失败的调用亦生成基础报告：runs/reporter-real-online/report.md。

真实在线总结尚未验收成功：首次调用发生 ModelTransportError/URLError；后续请求由自动审批拒绝，原因是需要确认该具体实验事实发送至外部 DeepSeek 的授权。未绕过拒绝，未将模板回退结果标记为模型总结成功。模型成功路径已通过可控客户端测试。
