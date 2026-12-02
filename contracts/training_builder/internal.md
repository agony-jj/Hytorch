# Training Builder 内部训练配置 v1

## 小车回归扩展

内部配置现支持 Benchmark 的 `steering_regression`。数据源为 `UdacityCenterFrames`，数据集字段包含 `source` 和 `split`，采用驾驶片段清单指定三个集合。单份录制可使用平铺图像目录，多份录制分别位于 data_dir/recording_id。加载器检查帧是否存在、片段重叠和跨集合间隔，保存清单哈希。输入沿用 DonkeyDataset 预处理，输出为 CHW float32 [3,66,200]、范围 [-1,1]，标签为单个连续转向值。

模型可以使用新增的命名模型 DonkeyNet，或输出维度为 1 的 Sequential。回归采用 mean_square_error，MAE 与 RMSE 从整轮误差总量计算。几何增强需要同步修改转向标签，当前遇到此类配置会给出不兼容提示。

运行入口接收 TaskContext，真实调用 Benchmark、Builder 和 Runner。API Key 继续从运行时环境变量 DEEPSEEK_API_KEY 读取。以下命令在仓库根目录的 Tpytorch 环境运行，run-dir 使用新的空目录。

```powershell
python -m autopilot.training_pipeline --context contracts/training_builder/examples/steering_context.json --run-dir runs/steering_experiment_01
```

运行产生 benchmark.json、configuration_sources.json、config.json、metrics.jsonl、summary.json、result.json、最佳检查点、损失曲线、逐帧预测 CSV 和转向曲线。默认保存 val_loss 最佳的检查点并在最终测试前恢复。测试预测保留 recording_id、segment_id 和原始 frame_index，转向图展示起始帧最小的测试片段。

### 真实数据验收记录

使用文档指定的 Udacity 数据包，SHA-256 为 `7ca6aba7f72df475de32959b3b7a5a825b345c94307e715639dc2a13eb61dd0c`。首次验收抽取 64 张训练帧、16 张验证帧和 16 张测试帧，跨集合保留 32 帧间隔。原始数据包 CRC 全量检查通过。准备过程可运行 `python scripts/prepare_steering_acceptance.py --archive data/udacity/data.zip --output data/udacity` 复现，输出图像目录需为空。

DeepSeek 真实生成 Benchmark 和 DonkeyNet 配置，RTX 4060 Laptop GPU 上完成两轮训练。首次验收测试 MAE 为 0.11972319，RMSE 为 0.16711027，已从 16 行预测 CSV 独立重算核对。该规模用于验证执行链路，模型的驾驶泛化能力需更大规模训练与独立路段评价。

[完整 Schema](internal.schema.json) 使用 JSON Schema Draft 2020-12。它描述构建阶段消费的**解析后配置**。训练前，Builder 用同一份已知信息生成 [PS 所需子集](output.schema.json)；启用 PS 后，合并其返回的数据，再用本 Schema 校验完整配置。九个顶层字段均为必填。下列样例可作为后续加载器的首批配置夹具。

- [Spiral + MLP](examples/spiral_mlp.json)：三分类、CPU、同步加载，无需下载。适合先跑通整条加载链。
- [MNIST + CNN](examples/mnist_cnn.json)：十分类、CPU、卷积网络、训练集随机平移。可验证样本处理、组批、Sequential 组建及训练与验证曲线。

## 配置约定

每个组件以 `type` 和 `params` 表示，加载器只解析 Schema 白名单中的标识。构造参数可选时，省略表示使用对应 Hytorch 版本的默认值。JSON Schema 校验本身不会填充值。数组中组件的先后顺序具有执行意义。显式关闭单个可选功能用 `null`，空列表表示没有相应处理。v1 优先覆盖图像分类和离线 Spiral 分类，不接受任意 Python 类路径或表达式。

| 配置块 | 加载器的输入和产物 |
|---|---|
| dataset | 将 Benchmark 的数据集标识与位置解析成 source.type/params。按 [datasets.py](../../hytorch/datasets.py) 实例化训练、测试来源。Spiral 内置生成，MNIST 走框架缓存及下载逻辑，FashionMNIST、SVHN、EMNIST 在本协议中显式提供 data_dir。类别数用于检查分类头、损失和增强。 |
| transforms | 用 [transforms.Compose](../../hytorch/transforms.py) 依次装配 train 和 eval。增强仅允许在 train；batch_augmentation 单独生成 [MixUp 或 CutMix](../../hytorch/augmentations.py) 可调用对象传给 Trainer。 |
| dataloader | train/eval 分别传 batch_size、shuffle、num_workers、prefetch_factor 到 [DataLoader](../../hytorch/dataloaders.py)。从 runtime 派生 gpu。train.batch_size 为全局值，同步给 PS 请求。PS 均分后每个 Worker 的训练批量由全局值与 Worker 数派生。 |
| model | named 的 MLP 等类在 [models.py](../../hytorch/models.py) 中构造。小写 alexnet、vgg11、vgg16 走 [model_zoo.create_model](../../hytorch/model_zoo.py)。sequential 按 layers 顺序构建，具体模型仅从已声明的参数读取信息。 |
| loss | 封装 [functions.py](../../hytorch/functions.py) 的基础损失，将可微的 loss_fn(y, t) 交给 Trainer。分类头每个样本输出 num_classes 个分数。硬标签交叉熵直接读取类别编号；软标签交叉熵及逐元素损失将类别编号转换为 one-hot。binary_cross_entropy 要求模型输出概率。 |
| optimizer | algorithm 对应 [optimizers.py](../../hytorch/optimizers.py) 的构造器，Adam 学习率键为 alpha，AdamW 为 lr，AdaDelta 使用 rho/eps。按顺序 add_hook，再 setup(model)；Trainer 也会为未绑定的优化器调用 setup。 |
| runtime | 初版模型计算精度为 float32。单进程模式在设备上下文中构建模型、数据与随机源；CUDA 下对模型及 loader 选择相同设备。PS 模式直接引用 [PS 输出中的 distributed_config](../ps_training/output.schema.json)，Worker 数、可见设备编号及通信参数由 PS 提供。 |
| training | [Trainer.fit](../../hytorch/training.py) 接收训练、验证 loader 和 epochs，每轮验证。test_after_fit 控制 fit 后是否另用测试集 evaluate 当前权重。early_stopping 映射到 [EarlyStoppingCallback](../../hytorch/callbacks.py)。 |
| outputs | 配置 metrics、visualization 和 artifacts。记录器用 [MetricRecorder](../../hytorch/recorder.py) 的 root_dir、当前运行标识与完整配置，Trainer 接收 recorder 和 log_batches。可选 CheckpointCallback 保存权重。训练历史供 Runner 绘制曲线并登记产物。 |

## 组装时必须检查的关系

1. **划分与预处理。** 用独立的 seed 随机源打乱训练来源的索引，按 validation_fraction 留出验证样本，正比例须能产生非空的训练和验证两部分。验证与测试共用 eval 处理。官方测试集仅用于最终评价。Hytorch 图像数据集通常在构造器里创建自己的 transform，MNIST 默认含 Flatten；显式配置需要通过独立视图替换训练和验证处理，避免重复归一化或把 CNN 输入展平。Spiral 的 prepare 会重设 NumPy 随机种子，准备完数据后再按 runtime.seed 初始化训练随机源。
2. **格式转换。** JSON 的 size/stride/pad 等二元数组按相关构造器要求转成 tuple。dtype 字符串映射为 NumPy dtype。Resize/CenterCrop 使用 PIL，图像数组按 CHW 组织，ToArray 不会自动除以 255。Normalize(0,255) 只适用于原始 0–255 尺度；已有缩放的数据按来源选择变换。抽样检查通道数、裁剪大小和每一步输出形状。表格缺值填充、按主体分组和序列变长 padding 后续通过专门适配器扩展。
3. **模型与损失。** Linear 使用 out_size 等具名参数。数据侧 Flatten 展平单个样本；层列表中的 flatten 映射到 F.flatten，保留 batch 维。relu、pooling、average_pooling 是函数，用单输入可调用对象绑定参数。分类 logits 的类别维须等于 dataset.num_classes；模型库的输入分辨率、通道与分类头需实测检查。MLP activation 字符串映射为 F.relu 或 F.sigmoid_simple。
4. **软标签。** 训练时批次增强器必须从 dataset.num_classes 注入固定类别数，避免按当前 batch 最大标签推断时少列。当前增强实现使用 NumPy，因此本版只接受 CPU 批次增强。Trainer.evaluate 使用相同 loss_fn 且不执行 batch_augment；软标签损失包装器需将验证/测试的整数标签转成同宽 one-hot，已是概率矩阵则直接传入。训练时对混合标签计算的 accuracy 属于近似观测，应以干净验证集评价为准。
5. **正则项。** 如启用显式惩罚，约定对已初始化的模型权重矩阵和卷积核（参数名 W）求和：L1 为 coefficient × Σ|W|，L2 为 coefficient × ΣW²；保留自动微分链路，用评估阶段基础损失单独解释训练目标。加载器应避免显式惩罚、WeightDecay hook 和 AdamW 权重衰减意外叠加，无法支持可微包装时明确拒绝。当前模板的 Trainer 默认在训练和验证共用 loss_fn，若需单独记录基础损失要增加日志适配。
6. **指标与产物。** accuracy 映射为日志键 accuracy；top-k 参数不得超过类别数。Trainer 的 metrics 签名为 (y_pred,y_true)，[precision_recall_f1](../../hytorch/metrics.py) 的参数顺序相反。P/R/F1 的整轮结果应从整轮混淆矩阵或预测计算；逐批 F1 的加权平均不能当作整轮 F1。重复指标、记录键冲突或不存在的 monitor 应拒绝。没有验证集时不能监控 val_*；如要求训练/验证双曲线则需有验证集。绘图可从 history 的 loss、val_loss、accuracy、val_accuracy 读取；TrainVisualizer 使用 acc 命名和显式日志方法，直接传入 VisualizationCallback 不会自动完成该转换。保存图表路径由后续绘图适配器交给 Runner。
7. **设备与分布式。** 单进程训练直接装配 Trainer。真实 PS 后端需要把该配置转换为 [TrainingConfig](../../hytorch/distributed/config.py) 并调用 launcher；迁移版配置仍只有单个 gpu_id。构建前检查 Worker 映射唯一、可用设备、全局 batch 均分与通信元信息，完成真实多卡适配后才能启用对应执行路径。完整配置记录应保留 PS 实际返回值。

## 验收口径

JSON Schema 检查必填字段、组件名、参数类型、可用组合，例如 PS 要求 CUDA、批次增强要求软标签损失、accuracy 曲线需要 accuracy 指标。源文件存在性、离线缓存、划分后样本数量、模型前向形状、指标聚合和设备可用性需要后续加载工具检查。

## 加载器与训练入口

[loaders](../../autopilot/training_builder/loaders) 按九个顶层字段分文件维护。[train.py](../../autopilot/training_builder/train.py) 负责装配。Runner 接收 TrainingProgram 后可以按以下方式调用。示例中的 run_dir 应使用本次运行的独立目录。

```python
from pathlib import Path
from uuid import uuid4
from autopilot.training_builder.train import load_training_config, build_training_program

config = load_training_config(Path("contracts/training_builder/examples/spiral_mlp.json"))
run_dir = Path(config["outputs"]["artifacts"]["root_dir"]) / uuid4().hex
program = build_training_program(config, run_dir=run_dir)
trainer = program.create_trainer()
history = trainer.fit(program.dataloaders.train, program.dataloaders.validation, program.plan.epochs)
if program.plan.test_after_fit:
    test_metrics = trainer.evaluate(program.dataloaders.test)
```

记录器保存完整配置、指标和训练摘要。检查点、逐批日志和曲线由 outputs 控制。模型输出类别维度在计算损失时校验。当前可执行单进程 CPU 和 CUDA 路径。PS 的多 Worker 启动适配待实现。Hytorch 中 SqueezeNet 的构造与前向函数均为空，因此选择该名称会在构建时收到明确错误。

在仓库根目录运行 `python -m pytest -q tests/test_training_builder_loaders.py`。测试使用内置 Spiral 和离线图像夹具，覆盖命名模型、Sequential、软标签训练与硬标签验证、两种正则、指标聚合与产物保存。
