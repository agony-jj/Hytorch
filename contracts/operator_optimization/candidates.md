# 阶段一：算子候选与安全切换核查

本阶段完成源码核查和候选边界定义，不实现选择器或训练动态切换。以下属于可供后续验证的实现集合，进入某次训练的合法候选集前仍需检查设备、动态库、形状、正确性与实际调用。

## 1. 源码确认的候选

| 生效前提键 | 配置项与实现集合 | 实际入口 | 约束与生效证据 |
| --- | --- | --- | --- |
| linear_matmul | matmul: cupy/basic/blocked/shared | functions.MatMul.forward、Linear.forward → runtime.gemm | 二维 FP32 CuPy 矩阵、内维一致；输出和 grid 范围合法；gemm_basic/blocked/shared 计数增加。MatMul 反向显式 native=False，不受此开关控制 |
| conv2d_forward | conv: cupy/direct/im2col | functions_conv.Conv2d.forward → runtime.conv2d | NCHW 输入、OIHW 权重、通道一致、合法 stride/pad/kernel，偏置形状正确；conv_direct/im2col 增加 |
| max_pool_forward | pool: cupy/native | functions_conv.Pooling.forward → runtime.max_pool2d | 实际存在最大池化路径、输入 NCHW 和几何合法；pool_native 增加；不是所有池化都支持 |
| col2im_backward | col2im: cupy/native | functions_conv.col2im_array → runtime.col2im | 实际调用 col2im，图像与六维 col 几何匹配、步长可表示、ABI 范围合法；col2im_native 增加且检查 fallback |
| conv_weight_gradient | dweight: cupy/packed | functions_conv.Conv2DGradW.forward → runtime.packed_dweight | 实际计算卷积权重梯度；FP32、NCHW、x/gy 几何匹配；dweight_packed 增加。NotImplementedError 会退回旧路径并记录 dweight_fallback |
| relu_backward | relu_backward: original/fused | functions.ReLU.backward → runtime.relu_backward | 执行一阶反向，输入与梯度同形 FP32；relu_backward_fused 增加。高阶求导不走该 fused 路径 |

共同约束：数组属于当前 CUDA 设备，native 数组及工作区满足 runtime 的尺寸限制；多数入口会打包非连续输入，因此不能简单把所有非连续数组一律排除，打包成本应计入效果。动态库需可加载且 ABI=1，涉及的导出符号必须存在。relu_backward、col2im 等扩展符号在旧 DLL 中可能缺失，不能仅凭 load_library 成功放行。

普通候选不启用 full_native/native_profile(strict=True)。该模式会改变更多计算路径，破坏一次只改一项的实验边界。tile 固定为 16，metadata_cache 固定为 false；记录完整配置，后续如接收已有不同基线则保持原值，不在试验中隐式重置。

## 2. 暂不进入候选集

- SGD.backend 的 legacy/native：optimizers.SGD.update 存在调用入口，但 runtime.sgd_multi 当前直接返回 False，始终退回旧更新。源码说明其未通过次正规数语义验收；不把这个无效开关当作优化，也不擅自启用内部 _sgd_multi_candidate。
- CPU 算子、BatchMatMul、full_native 整体模式、tile 搜索、metadata_cache 搜索均不在本轮范围。
- 当前 DonkeyNet 使用 5 个 Conv2d、3 个 Linear 和 ReLU，没有最大池化。其候选前提是 matmul、conv、col2im、dweight、relu_backward；pool 应过滤。实际配置使用 Adam 时也不能产生 SGD 动作。

以默认配置开始，DonkeyNet 在通过运行资格检查后最多形成 8 个初始动作：matmul 三种、conv 两种、col2im 一种、dweight 一种、relu_backward 一种。不是无条件保证这 8 个均适用或更快。

## 3. 候选生成与生效验证

动作统一表示为 (配置项, before, after)，排除 before=after。只从已实现且已通过对应正确性测试的实现中生成。模型层类型用于初筛，实际计算图/函数调用用于确认；ReLU 等可能直接写在 forward 中，不能只遍历 Layer 子对象。

预热/探测时记录实际形状、dtype、设备、梯度路径及当前算子配置。优先在隔离的模型副本或可完整恢复的状态上验证；探测不能悄悄增加正式训练更新次数。需要恢复参数、优化器状态、随机状态及相关缓冲区。

runtime.dispatch_stats 返回进程级累计计数。单任务使用前后差值，不在并发执行期间调用 reset 清掉别人的记录。记录回退计数；没有目标调用，或全部调用回退时标记未生效，不更新正常 Q。

特别注意：conv=im2col 内部调用 gemm，默认使用 shared，不受 matmul 配置控制。因此 gemm_shared 增加不能单独证明 Linear 切换生效。第二阶段需要补充调用来源观测或隔离的针对性探测；不能把卷积内部调用误归给 matmul。返回 cupy/original 的动作也需确认对应调用恢复默认路径，仅仅没有 native 计数不足以证明发生了计算。

## 4. 安全切换与恢复

runtime.backend 是 ContextVar 上下文管理器，current_config 返回副本，没有持久 set 接口。backend(matmul='shared') 会把其他未指定项恢复默认，因此不可用于累积优化。

Runner 应保管完整 accepted_config。每轮在同一训练线程用 backend(**accepted_config) 包住完整前向、反向、optimizer.update；退出后上下文自动恢复。接受的配置由 Runner 保存并在后续训练轮次重新进入，不依赖上下文退出后残留。验证和测试使用当前已接受配置；试验窗口的验证安排需固定。

开始试验前完成当前设备/相关流工作，确保本轮反向和更新已经结束；复制完整 accepted_config 为 before_config，仅修改一个键得到 trial_config。不能在同一个计算图的前向和反向之间切换。

试验成功且收益合格时保存 trial_config 为新 accepted_config。性能不合格时恢复 before_config，其他已接受项不变；不自动回滚正常训练进度。发生错误计算、非有限 loss 或 CUDA 故障时，仅恢复算子配置不能修复参数污染，必须使用完整训练检查点或终止；严重 CUDA 错误后不在同一损坏上下文中盲目继续。

每次运行结束，无论成功、异常或中断，都退出 backend 上下文。ContextVar 不保证自动传播到新线程/子进程；初版仅在单进程单训练线程中应用，多 Worker 分发另行设计。

## 5. 第二阶段实施清单与验收入口

1. 把上述清单落为机器可读候选库，保存配置键、前提、实现、符号依赖、计数依据及排除原因。
2. 实现模型/实际路径初筛和运行资格检查，解决 GEMM 来源计数歧义。
3. 实现完整配置快照及单项变更校验，验证异常退出可恢复上下文。
4. 候选正确性参考 tests/test_cuda_device.py、test_col2im_cuda.py、test_final_optimization.py、test_gemm_dispatch.py；实际候选还需在当前设备与目标形状下验收。阶段一未重新执行这些测试，不能据源码存在宣称当前所有实现已通过 GPU 验收。
5. 测试 DonkeyNet 不产生 pool/SGD 候选，CPU/非支持 dtype/缺少符号不产生 native 候选，目标无调用不产生正常奖励。

完成上述资格和切换保护后，再实现 Memory、Q 值及 softmax/均匀探索选择。奖励与更新公式继续采用 design.md。
