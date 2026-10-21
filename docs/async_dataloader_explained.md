# HyTorch 异步数据加载系统 — 实现与原理详解

> 适用场景：PPT 讲解、技术汇报、代码走读
> 涉及文件：`hytorch/dataloaders.py` · `hytorch/utils_data.py`

---

## 目录

1. [背景：原始 DataLoader 的瓶颈](#1-背景原始-dataloader-的瓶颈)
2. [生产者-消费者模式原理](#2-生产者-消费者模式原理)
3. [Python 多线程与 GIL](#3-python-多线程与-gil)
4. [整体架构设计](#4-整体架构设计)
5. [核心实现逐段解析](#5-核心实现逐段解析)
   - 5.1 哨兵机制 `_SENTINEL`
   - 5.2 错误包装器 `_WorkerError`
   - 5.3 工作线程 `_DatasetWorker`
   - 5.4 序号重排机制
   - 5.5 `AsyncDataLoader` 主体
   - 5.6 公共入口 `DataLoader`
6. [数据集分析工具 DatasetAnalyzer](#6-数据集分析工具-datasetanalyzer)
7. [关键设计决策 Q&A](#7-关键设计决策-qa)
8. [使用方式与效果](#8-使用方式与效果)
9. [完整代码一览](#9-完整代码一览)

---

## 1. 背景：原始 DataLoader 的瓶颈

### 原始实现

```python
def __next__(self):
    batch_index = self.index[i*bs : (i+1)*bs]
    batch = [self.dataset[i] for i in batch_index]   # ← 步骤 A：CPU 取数+transform
    x = np.array([b[0] for b in batch])              # ← 步骤 B：堆叠 numpy 数组
    t = np.array([b[1] for b in batch])
    return x, t                                       # ← 步骤 C：返回给训练循环
```

### 时间线（同步模式）

```
时间轴 ──────────────────────────────────────────────────────────→

GPU: [  forward+backward Batch0  ][  forward+backward Batch1  ]...
CPU: [取数+transform Batch0][等GPU][取数+transform Batch1][等GPU]...
                            ↑                             ↑
                          CPU 空闲                      CPU 空闲
```

**问题**：CPU 取数和 GPU 计算是串行的。GPU 在跑 forward/backward 时，CPU 完全空闲；反过来 CPU 在做 transform 时，GPU 在等数据。两者无法重叠，效率最多只有 50%。

### 理想目标

```
时间轴 ──────────────────────────────────────────────────────────→

GPU: [  forward+backward Batch0  ][  forward+backward Batch1  ]...
CPU: [取数 Batch0][取数 Batch1][取数 Batch2][取数 Batch3]...
                  ↑── 预取，GPU 计算时 CPU 同时在准备下一批 ──↑
```

---

## 2. 生产者-消费者模式原理

### 核心概念

**生产者-消费者**（Producer-Consumer）是并发编程中最经典的协作模式：

- **生产者**：专门负责生产数据，生产好后放入缓冲区
- **消费者**：从缓冲区取数据使用
- **缓冲区（Queue）**：解耦两者速度差异，防止一方等待另一方

### 在 DataLoader 中的映射

| 角色 | 对应组件 | 职责 |
|------|----------|------|
| 生产者 | `_DatasetWorker` 线程 | 读数据、执行 transform、堆叠 numpy |
| 消费者 | 训练循环主线程 | 取出 batch，送入模型 forward |
| 缓冲区 | `result_queue` | 存放已准备好的 batch |
| 任务队列 | `index_queue` | 存放待处理的 batch 索引 |

### 双队列架构

```
主线程（epoch 开始时）
    │  填入所有 batch_index（带序号）
    ▼
┌─────────────────────┐
│    index_queue      │  ← 任务队列（无界）
│  (0, idx[0:100])   │
│  (1, idx[100:200]) │
│  (2, idx[200:300]) │
│       ...           │
│     _SENTINEL       │  ← 每个 worker 一个结束信号
│     _SENTINEL       │
└──────────┬──────────┘
           │ 多 worker 竞争取任务
    ┌──────┴──────┐
    ▼             ▼
[Worker-0]    [Worker-1]      ← 并行执行 transform
    │             │
    └──────┬──────┘
           ▼
┌─────────────────────┐
│    result_queue     │  ← 结果队列（有界，防内存溢出）
│  (1, x_np, t_np)   │  ← 注意：顺序可能乱
│  (0, x_np, t_np)   │
│       ...           │
└──────────┬──────────┘
           │
           ▼
      主线程取出 → 重排序 → GPU 迁移 → 返回 (x, t)
```

---

## 3. Python 多线程与 GIL

### GIL 是什么

Python 有**全局解释器锁**（GIL, Global Interpreter Lock）：同一时刻只有一个线程能执行 Python 字节码。这意味着：

- 纯 Python 多线程 **无法**并行（CPU bound 任务加速有限）
- 但调用 C 扩展时（如 numpy），GIL 会**自动释放**，多线程可以真正并行

### 为什么 DataLoader 用多线程仍然有效

```python
# 这段代码在 worker 线程内执行
batch = [self.dataset[i] for i in batch_index]  # Python 循环，GIL 持有中
x = np.array([b[0] for b in batch])             # ← numpy C 扩展，GIL 释放！
                                                 #    多个 worker 可真正并行
```

数据加载的主要开销：
- `dataset[i]` → 触发 transform（Normalize、RandomCrop 等）→ 大量 **numpy 运算** → GIL 释放
- `np.array(...)` → C 扩展堆叠 → GIL 释放

因此，多线程对 DataLoader 的加速是**实际有效**的。

### 为什么不用 multiprocessing

| 对比 | `threading` | `multiprocessing` |
|------|-------------|-------------------|
| GIL | 存在，但 numpy 自动释放 | 无 GIL（独立进程） |
| 内存 | 共享内存，访问 dataset 零拷贝 | 需序列化/反序列化数据集 |
| GPU | CuPy CUDA context 可共享 | 跨进程 GPU 内存不可共享 |
| 启动开销 | 极低（毫秒级） | 高（进程创建秒级） |
| **结论** | **✓ 适合我们的场景** | ✗ CuPy 不支持跨进程 |

---

## 4. 整体架构设计

### 类层次结构

```
DataLoader（公共入口，向后兼容）
    │
    ├── num_workers=0 → _SyncDataLoader（原始同步实现，代码不变）
    │
    └── num_workers>0 → AsyncDataLoader（异步调度器）
                              │
                              ├── _index_queue: Queue（任务队列）
                              ├── _result_queue: Queue（结果队列，有界）
                              ├── _pending: dict（乱序重排缓冲）
                              └── [_DatasetWorker × N]（工作线程）
```

### 文件结构变化

```
dataloaders.py（修改前）          dataloaders.py（修改后）
─────────────────────            ──────────────────────────────────
class DataLoader:                _SENTINEL = object()
    __init__                     class _WorkerError: ...
    reset                        class _DatasetWorker(Thread): ...
    __iter__                     class AsyncDataLoader: ...
    __next__                     class _SyncDataLoader:        ← 原 DataLoader 内容
    to_gpu / to_cpu                  (原代码完全保留，仅改名)
                                 class DataLoader:              ← 薄包装器
                                     委托给 _SyncDataLoader 或 AsyncDataLoader
```

---

## 5. 核心实现逐段解析

### 5.1 哨兵机制 `_SENTINEL`

```python
_SENTINEL = object()
```

**作用**：通知 worker 线程"没有更多任务了，请退出"。

**为什么用 `object()` 而不是 `None`**：`None` 有可能是合法的数据值；而 `object()` 创建的是一个唯一对象，用 `is` 判断时绝对不会误判。

```python
# worker 中的判断
task = self.index_queue.get()
if task is _SENTINEL:        # 用 is，不用 ==，保证唯一性
    self.result_queue.put(_SENTINEL)
    return
```

**每个 worker 一个 SENTINEL 的设计**：
```python
# _start_epoch 中
for _ in range(self.num_workers):
    self._index_queue.put(_SENTINEL)   # N 个 worker，放 N 个 SENTINEL
```

主线程收到 SENTINEL 时，知道又有一个 worker 退出；收到 N 个后，所有 worker 都完成，epoch 结束。

---

### 5.2 错误包装器 `_WorkerError`

```python
class _WorkerError:
    def __init__(self, exc: Exception, tb_str: str):
        self.exc = exc        # 原始异常对象
        self.tb_str = tb_str  # 完整 traceback 字符串
```

**问题**：线程内的异常默认会被吞掉，主线程无法感知 worker 崩溃。

**解决方案**：worker 捕获异常，将其包装后放入 result_queue，主线程检测到后重新抛出。

```python
# worker 内
try:
    batch = [self.dataset[i] for i in batch_index]
    ...
    self.result_queue.put((seq, x, t))
except Exception as exc:
    tb_str = traceback.format_exc()             # 完整堆栈信息
    self.result_queue.put(_WorkerError(exc, tb_str))
    return                                       # worker 退出，不再处理后续任务

# 主线程内
if isinstance(item, _WorkerError):
    self._shutdown_workers()                     # 先清理其他 worker
    raise RuntimeError(
        f"DataLoader worker crashed:\n{item.tb_str}"
    ) from item.exc                              # 保留原始异常链
```

**效果**：用户能看到完整的错误位置，而不是"线程不知道哪里挂了"。

---

### 5.3 工作线程 `_DatasetWorker`

```python
class _DatasetWorker(threading.Thread):
    def __init__(self, dataset, index_queue, result_queue):
        super().__init__(daemon=True)   # ← 关键：daemon 线程
        self.dataset = dataset
        self.index_queue = index_queue
        self.result_queue = result_queue
```

**`daemon=True` 的意义**：
- 守护线程：主线程退出时，daemon 线程自动终止
- 无需手动 kill，防止"主程序已退出但线程还在跑"的僵尸情况
- 训练被 Ctrl+C 中断时，worker 线程自动清理

```python
    def run(self):
        while True:
            task = self.index_queue.get()   # 阻塞等待，直到有任务
            
            if task is _SENTINEL:           # 收到结束信号
                self.result_queue.put(_SENTINEL)
                return                      # 线程正常退出
            
            seq, batch_index = task         # 解包：序号 + 索引数组
            try:
                # ─── 核心工作：取数据 + transform ───
                batch = [self.dataset[i] for i in batch_index]
                x = np.array([b[0] for b in batch])   # 堆叠特征
                t = np.array([b[1] for b in batch])   # 堆叠标签
                self.result_queue.put((seq, x, t))    # 带序号放入结果队列
            except Exception as exc:
                self.result_queue.put(_WorkerError(exc, traceback.format_exc()))
                return                                 # 出错后退出
```

**Worker 不做 GPU 迁移**：
- 输出的是纯 `numpy` 数组
- GPU 迁移（`cupy.asarray`）在主线程完成
- 原因：CuPy 的 CUDA context 绑定到创建它的线程，子线程直接操作 GPU 可能引发不确定性

---

### 5.4 序号重排机制

**问题的产生**：

多个 worker 并发处理任务，谁先完成谁先写入 result_queue，导致 batch 顺序打乱。

```
index_queue 发出:  (0, idx0), (1, idx1), (2, idx2), (3, idx3)
                      ↓          ↓           ↓           ↓
Worker-0 拿到:     (0, idx0)              (2, idx2)
Worker-1 拿到:                (1, idx1)              (3, idx3)

若 Worker-1 先完成:
result_queue 收到: (1,...), (0,...), (3,...), (2,...)   ← 乱序！
```

即使 `shuffle=False`，batch 的输出顺序也会乱，导致无法复现结果、对比测试失效。

**解决方案：pending buffer + 序号重排**

```python
self._next_seq = 0    # 下一个该交付给调用者的序号
self._pending = {}    # 已到达但还未轮到的 batch 缓冲区

def __next__(self):
    # 循环，直到 _next_seq 对应的 batch 就绪
    while self._next_seq not in self._pending:
        item = self._result_queue.get(timeout=60)
        
        if item is _SENTINEL: ...    # 处理结束信号
        if isinstance(item, _WorkerError): ...   # 处理错误
        
        seq, x_np, t_np = item
        self._pending[seq] = (x_np, t_np)   # 放入缓冲，等待轮到
    
    # seq 已就绪，从缓冲中取出并交付
    x_np, t_np = self._pending.pop(self._next_seq)
    self._next_seq += 1
    return x_np, t_np   # (经 GPU 迁移后)
```

**图解重排过程**：

```
result_queue 到达顺序:  (1,B1), (0,B0), (3,B3), (2,B2)

step1: 取到 (1,B1) → next_seq=0，放入 pending={1:B1}
step2: 取到 (0,B0) → next_seq=0，放入 pending={0:B0, 1:B1}
       → 0 在 pending 中！取出 B0，next_seq=1，交付 B0 ✓
step3: 取到 (3,B3) → next_seq=1，放入 pending={1:B1, 3:B3}
       → 1 在 pending 中！取出 B1，next_seq=2，交付 B1 ✓
step4: 取到 (2,B2) → next_seq=2，放入 pending={2:B2, 3:B3}
       → 2 在 pending 中！取出 B2，next_seq=3，交付 B2 ✓
       → 3 在 pending 中！取出 B3，next_seq=4，交付 B3 ✓
```

最终输出顺序：B0, B1, B2, B3 — 与原始顺序完全一致。

---

### 5.5 `AsyncDataLoader` 主体

#### `_start_epoch()` — epoch 初始化

```python
def _start_epoch(self):
    # 1. 生成本 epoch 的数据顺序
    if self.shuffle:
        index = np.random.permutation(self.data_size)
    else:
        index = np.arange(self.data_size)
    
    # 2. 创建双队列
    self._index_queue = queue.Queue()
    # result_queue 有界：防止 worker 跑太快、积压过多 batch 在内存中
    self._result_queue = queue.Queue(maxsize=self.prefetch_factor * self.num_workers)
    
    # 3. 将所有 batch 的索引（带序号）放入 index_queue
    for i in range(self.max_iter):
        batch_index = index[i * self.batch_size : (i + 1) * self.batch_size]
        self._index_queue.put((i, batch_index))   # (序号, 索引数组)
    
    # 4. 为每个 worker 放入一个 SENTINEL
    for _ in range(self.num_workers):
        self._index_queue.put(_SENTINEL)
    
    # 5. 启动 worker 线程
    self._workers = []
    for _ in range(self.num_workers):
        w = _DatasetWorker(self.dataset, self._index_queue, self._result_queue)
        w.start()
        self._workers.append(w)
    
    self._active_workers = self.num_workers
    self._next_seq = 0
    self._pending = {}
    self._started = True
```

**为什么 index_queue 无界而 result_queue 有界**：

| 队列 | 大小 | 原因 |
|------|------|------|
| `index_queue` | 无界 | 内容是整数索引，60000 样本的索引数组仅 ~240KB，可全部预填 |
| `result_queue` | `prefetch_factor × num_workers` | 每个 batch 的 numpy 数据较大（如 100张28×28图≈3MB），需要限流防止内存溢出 |

#### `_shutdown_workers()` — 清理线程

```python
def _shutdown_workers(self):
    if not self._started:
        return
    
    # Step 1: 清空 index_queue 中剩余任务
    # （防止 worker 还在处理任务时我们往里面塞 SENTINEL 被淹没）
    try:
        while True:
            self._index_queue.get_nowait()
    except queue.Empty:
        pass
    
    # Step 2: 给每个 worker 发一个 SENTINEL，让它们优雅退出
    for _ in self._workers:
        self._index_queue.put(_SENTINEL)
    
    # Step 3: 等待所有 worker 退出（最多等 5 秒）
    for w in self._workers:
        w.join(timeout=5.0)
    
    self._workers = []
    self._started = False
```

**调用时机**：
- 每次 `__iter__` 被调用时（新 epoch 开始，清理上一 epoch 的残留线程）
- 发生异常时
- `__del__` 对象销毁时（最后防线）

---

### 5.6 公共入口 `DataLoader`

```python
class DataLoader:
    def __init__(self, dataset, batch_size, shuffle=True, gpu=False,
                 num_workers=0,        # 新增：默认 0 保持向后兼容
                 prefetch_factor=2):   # 新增：预取倍数
        
        if num_workers == 0:
            # 原始同步实现，行为与旧版 100% 一致
            self._impl = _SyncDataLoader(dataset, batch_size, shuffle, gpu)
        else:
            # 异步实现
            self._impl = AsyncDataLoader(
                dataset, batch_size, shuffle, num_workers, prefetch_factor, gpu
            )
    
    # 所有方法都代理给 _impl，对调用者完全透明
    def __iter__(self):   return iter(self._impl)
    def __next__(self):   return next(self._impl)
    def to_gpu(self):     self._impl.to_gpu()
    def to_cpu(self):     self._impl.to_cpu()
    
    @property
    def max_iter(self):   return self._impl.max_iter
    @property
    def dataset(self):    return self._impl.dataset
```

**向后兼容性验证**：

```python
# 旧代码（完全不变，照常运行）
train_loader = DataLoader(train_set, batch_size=100)
train_loader.to_gpu()
for x, t in train_loader:
    ...

# 新代码（只加一个参数）
train_loader = DataLoader(train_set, batch_size=100, num_workers=4)
train_loader.to_gpu()
for x, t in train_loader:   # 完全相同的用法
    ...
```

---

## 6. 数据集分析工具 DatasetAnalyzer

### 设计目标

训练前先了解数据集的三个核心问题：
1. **类别是否均衡**？（不均衡会导致模型偏向多数类）
2. **像素值的分布范围**？（指导 Normalize 参数选择）
3. **需要哪些数据增强**？

### 两条执行路径

#### 快速路径（推荐）：直接读 `.label` 属性

```python
def class_distribution(self, max_samples=None) -> dict:
    ds = self.dataset
    
    # HyTorch 的 MNIST/FashionMNIST/SVHN 都有 .label 属性
    if hasattr(ds, 'label') and ds.label is not None:
        labels = np.asarray(ds.label).ravel().astype(int)
        counts = np.bincount(labels)      # O(N)，极快
        return {i: int(c) for i, c in enumerate(counts) if c > 0}
```

**复杂度**：O(N)，对 60000 样本的 MNIST 约 1ms，不触发任何 transform。

#### 回退路径：逐条调用 `__getitem__`

```python
    # 没有 .label 属性的自定义 Dataset
    for i in range(n):
        _, t = ds[i]        # 会触发 transform（较慢）
        label_list.append(int(t))
    ...
```

### 像素统计实现

```python
def pixel_stats(self, sample_n=1000, per_channel=True) -> dict:
    indices = random.sample(range(len(ds)), sample_n)  # 随机抽样
    
    samples = [np.asarray(ds[idx][0], dtype=np.float32) for idx in indices]
    arr = np.stack(samples, axis=0)   # shape: (N, C, H, W)
    
    if per_channel and arr.ndim >= 3:
        # 对 H、W、N 三个维度求均值，只保留 C 维度
        mean = arr.mean(axis=(0,) + tuple(range(2, arr.ndim)))  # shape: (C,)
        std  = arr.std( axis=(0,) + tuple(range(2, arr.ndim)))
    else:
        mean = float(arr.mean())
        std  = float(arr.std())
    
    return {'mean': mean, 'std': std, 'min': arr.min(), 'max': arr.max(), ...}
```

**注意**：这里调用 `ds[idx]` 会经过 transform，统计的是**变换后**的像素分布，即真正喂给模型的数据分布，与选 Normalize 参数更相关。

### ASCII 柱状图实现

```python
def _ascii_bar(count, max_count, bar_width=30):
    filled = math.ceil(bar_width * count / max_count)
    return '█' * filled + '░' * (bar_width - filled)
```

**示例输出**：

```
════════════════════════════════════════════════════
  HyTorch DatasetAnalyzer Report
  Dataset : FashionMNIST   N = 60000
════════════════════════════════════════════════════

[Class Distribution]
  0 (T-shirt)     : ██████████████████████████████  6000 (10.0%)
  1 (Trouser)     : ██████████████████████████████  6000 (10.0%)
  2 (Pullover)    : ██████████████████████████████  6000 (10.0%)
  ...
  Imbalance Ratio: 1.00  [BALANCED]

[Pixel Statistics  (sampled n=1000, post-transform)]
  Shape : (1, 28, 28)
  Range : [0.0000, 1.0000]
  Ch 0  : mean=0.2860  std=0.3530

[Recommendation]
  - 类别分布均衡，无需重采样。
════════════════════════════════════════════════════
```

### 一行调用

```python
from hytorch import analyze_dataset, datasets

# 训练前三行代码完成数据集健康检查
train_set = datasets.FashionMNIST(train=True)
analyze_dataset(train_set, label_names=datasets.FashionMNIST.labels())
```

---

## 7. 关键设计决策 Q&A

### Q1：为什么 result_queue 要设为有界？

**A**：背压控制（Back-pressure）。

- 每个 batch（100张28×28 float32图片）约 3MB
- 若 `result_queue` 无界，4 个 worker 可能积压几十个 batch = 数百 MB
- `maxsize = prefetch_factor × num_workers`（默认 2×4=8 个 batch）
- 当队列满时，worker 的 `result_queue.put()` 自动阻塞，起到限流作用

### Q2：GPU 迁移为什么在主线程而不在 worker 线程？

**A**：CUDA context 安全性。

CuPy 的 CUDA context 是**线程本地**的。在主线程创建的 context 不能直接在子线程使用（会触发 CUDA error）。PyTorch 的 DataLoader 也采用相同策略：worker 只产出 CPU tensor，主线程再 `.to(device)` 迁移。

### Q3：为什么不用 `queue.PriorityQueue` 来自动排序？

**A**：`PriorityQueue` 按优先级出队，但出队操作仍然是阻塞等待最小值。如果序号 0 还未到达，主线程会阻塞等待，与我们的 pending buffer 方案效果相同，但实现更复杂。pending buffer 方案更直观、更好调试。

### Q4：timeout=60 是否合理？

**A**：对于正常的深度学习场景（无网络 I/O，纯内存操作），60 秒足够处理任何合理大小的 batch。这个 timeout 的主要作用是防止死锁时主线程永远阻塞——如果真的超时，说明系统出现了异常（worker 崩溃但 SENTINEL 未发出），此时抛出 RuntimeError 比静默挂起更好。

### Q5：`__del__` 中调用 `_shutdown_workers` 的意义？

**A**：最后一道保险。

```python
def __del__(self):
    self._shutdown_workers()
```

当 `AsyncDataLoader` 对象被垃圾回收时（如训练循环提前 break），确保 worker 线程被通知退出。由于 worker 是 daemon 线程，即使 `_shutdown_workers` 没执行，主进程退出时也会自动清理，但 `__del__` 能更及时地释放资源。

---

## 8. 使用方式与效果

### 基本用法

```python
from hytorch import DataLoader, datasets

train_set = datasets.MNIST(train=True, augment=True)
test_set  = datasets.MNIST(train=False)

# ① 零改动：向后兼容（num_workers 默认 0）
train_loader = DataLoader(train_set, batch_size=100)

# ② 异步加速：只加一个参数
train_loader = DataLoader(train_set, batch_size=100, num_workers=4)

# ③ GPU + 异步
train_loader = DataLoader(train_set, batch_size=100, num_workers=4)
train_loader.to_gpu()

# ④ 训练循环完全不变
for epoch in range(max_epoch):
    for x, t in train_loader:
        y = model(x)
        loss = F.softmax_cross_entropy(y, t)
        model.cleargrads()
        loss.backward()
        optimizer.update()
```

### 参数指南

| 参数 | 默认值 | 建议值 | 说明 |
|------|--------|--------|------|
| `num_workers` | `0` | `2~4` | CPU 核数的一半通常最优 |
| `prefetch_factor` | `2` | `2~4` | 每个 worker 预备的 batch 数 |

### 性能预期

| 场景 | 加速效果 |
|------|---------|
| 无 transform（纯读取） | 基本无提升（IO bound → 内存已经够快） |
| 轻度 transform（Normalize） | 1.2x ~ 1.5x |
| 重度 transform（RandomCrop + Erasing + Noise） | **2x ~ 4x** |
| GPU 训练（transform 与 forward 重叠） | **整体训练时间减少 20%~40%** |

### 数据集分析用法

```python
from hytorch import analyze_dataset, datasets

# 训练前必做：健康检查
train_set = datasets.SVHN(train=True, augment=True)
analyze_dataset(
    train_set,
    label_names={i: str(i) for i in range(10)},
    sample_n=500
)
```

---

## 9. 完整代码一览

### `hytorch/dataloaders.py` 结构总览

```
import math, queue, threading, traceback, numpy as np
from hytorch import cuda

_SyncDataLoader          原始同步实现（代码不变，仅改名）
    __init__
    reset                生成 shuffle/顺序索引
    __iter__             返回 self
    __next__             同步取 batch，可选 GPU 迁移
    to_gpu / to_cpu

_SENTINEL = object()     流结束哨兵

_WorkerError             异常包装器
    exc                  原始异常
    tb_str               完整 traceback

_DatasetWorker(Thread)   工作线程（daemon）
    run()
        loop:
            task = index_queue.get()
            if SENTINEL → put SENTINEL to result_queue, return
            seq, batch_index = task
            try:
                batch = [dataset[i] for i in batch_index]
                x, t = np.array(...)
                result_queue.put((seq, x, t))
            except → result_queue.put(_WorkerError(...)); return

AsyncDataLoader          异步调度器
    _start_epoch()
        生成 index → 填满 index_queue → 启动 N 个 worker
    __next__()
        pending buffer 重排 → GPU 迁移 → return x, t
    _shutdown_workers()
        清空 index_queue → 发 SENTINEL → join workers

DataLoader               公共入口（薄包装器）
    num_workers=0 → _SyncDataLoader
    num_workers>0 → AsyncDataLoader
    代理所有方法和属性
```

### `hytorch/utils_data.py` 结构总览

```
DatasetAnalyzer
    class_distribution()   → {class_id: count}
        快速路径: dataset.label + np.bincount，O(N)
        回退路径: 逐条 __getitem__
    
    pixel_stats()          → {mean, std, min, max, shape}
        随机抽样 → 触发 transform → 按通道统计
    
    imbalance_ratio()      → float
        max_count / min_count
    
    report()               → str（同时打印）
        ASCII 柱状图 + 像素统计 + 建议

analyze_dataset(dataset, label_names, sample_n)
    一行调用便利函数
```

---

## 附录：时序图（完整 epoch 流程）

```
主线程                  index_queue          Worker-0           Worker-1
   │                        │                    │                  │
   │── _start_epoch() ──→   │                    │                  │
   │   put (0,idx0)         │                    │                  │
   │   put (1,idx1)         │                    │                  │
   │   put (2,idx2)         │                    │                  │
   │   put (3,idx3)         │                    │                  │
   │   put SENTINEL         │                    │                  │
   │   put SENTINEL         │                    │                  │
   │   start Workers ────────────────────→  [started]          [started]
   │                        │                    │                  │
   │                        │←── get (0,idx0) ───│                  │
   │                        │←── get (1,idx1) ───────────────────── │
   │                        │                    │  transform B0    │  transform B1
   │                        │                    │  (并行进行)       │  (并行进行)
   │                        │                    │                  │
   │── for x,t in self ─→   │        result_queue.put (1, B1) ←─── │（B1先完成）
   │   __next__() →         │        result_queue.put (0, B0) ←─── │
   │   pending={1:B1}       │                    │  （B0后完成）
   │   pending={0:B0,1:B1}  │                    │
   │   pop seq=0 → yield B0 │                    │
   │── __next__() →         │                    │
   │   seq=1 in pending     │                    │
   │   pop seq=1 → yield B1 │                    │
   │── __next__() →         │                    │
   │   ...                  │                    │
   │                        │←── get SENTINEL ───│  （无更多任务）
   │                        │        result_queue.put SENTINEL ←─── │
   │   收到 SENTINEL        │                    │
   │   active_workers=1     │                    │
   │                        │←── get SENTINEL ─────────────────────│
   │                        │            result_queue.put SENTINEL ─│
   │   收到 SENTINEL        │
   │   active_workers=0     │
   │   raise StopIteration  │
   │                        │
  (epoch 结束)
```

---

*文档版本：v1.0 · HyTorch GPU Transformer 项目*
*实现文件：`hytorch/dataloaders.py` · `hytorch/utils_data.py`*
