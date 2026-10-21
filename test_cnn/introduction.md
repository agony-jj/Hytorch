# HyTorch 实现文档

## 第一阶段：实现自动微分

- 创建核心数据类型Variable
- 创建运算的基类Function
- 实现反向传播的自动化（递归到循环）

## 第二阶段实现代码的自然表达

- 实现可变长参数运算
- 解决重复使用同一个变量问题
- 确保反向传播的正确顺序（generation）
- 优化内存管理（weakref）
- 优化变量使用（变量易用）
- 实现运算符重载
- 打包第一版hytorch

## 0.配置

- 第一阶段和第二阶段仅实现是否需要反向传播（默认需要）

## 一、Variable 类（核心数据类型）

### 初始化参数

- `self.data`: 数据（未实现 GPU 前为 ndarray）
- `self.grad`: 梯度
- `self.creator`: 记录创建此 Variable 的 Function
- `self.generation`: 记录辈分，确保反向传播从后代到先代的顺序

### 方法说明

#### `__init__`

初始化 Variable 实例

#### `__repr__`

规格化输出 Variable 的 data，使用 print 函数时格式标准化

#### `__len__`

返回 data 的长度

#### 属性访问

- `shape`, `ndim`, `size`, `dtype`: 使这些 data 自带属性可作为实例变量访问（用 `x.shape` 替代 `x.shape()`）

#### `set_creator`

构建 data 的 creator 和 generation

#### `cleargrad`

梯度清零

#### `backward1`（已弃用）

使用递归方法完成反向传播

#### `backward`

使用 while 循环实现反向传播：

1. 梯度为空时初始化，创建与 data 形状一致的矩阵
2. `add_func`: 在列表中添加 Function，按 generator 排序，使 pop 出 generator 最大的函数
3. while 循环：
    - 初次 pop 取出构建此 data 的 f，得到 f 的 input 和 output
    - 将 input 传入 f 的 backward，计算此 f 的 input 的梯度
    - 计算完成后将构造此 input 的函数加入列表，循环至列表为空
    - for 循环中的 if 完成梯度叠加
    - output 与 f 使用 weakref（减少内存消耗），使用时需加 `()`
    - 只保留最后权重和偏移的梯度，不保留中间变量的梯度

#### `__array_priority__`

解决左项为 ndarray 的问题，Variable 的优先级高于 ndarray，此时调用 `rmul` 或 `radd`

## 二、Function 类（所有运算的基类）

### `__call__` 方法

1. inputs 使用 `as_variable` 函数，解决 Variable 和 ndarray 混用问题
2. xs 作为输入，是 data，类型为 ndarray
3. outputs 列表记录输出，类型为 Variable，记录到 self.outputs 时使用弱连接
4. 输入和输出都是 Variable，但在 forward 过程中使用 data 的数据类型
5. 需要反向传播时才设置自己的辈分和 output 的辈分

## 三、基本运算

Add、Mul、Div、Neg、Sub、Pow 实现原理基本相同，分为两个部分：

1. `forward`: 运算的数据类型为 data 的数据类型（未实现 GPU 时为 ndarray）
2. `backward`: 运算的数据类型为 data 的数据类型（未实现 GPU 时为 ndarray）

### 实现细节

- 单变量函数定义时不加 `as_array`（只有一个输入，必为 Variable 类型）
- 双变量函数定义时加上 `as_array` 函数，实现 Variable 与 int、float 的兼容
  （实际上是 int→ndarray→Variable，解决与 ndarray 混用的问题）
- 默认对第二个变量使用 `as_array`

### 运算符重载问题

例如：`self.__mul__ = mul`

- 非 Variable 变量在右侧（第二个变量）时，直接调用 `__mul__`
- 变量在左侧（第一个变量），Variable 在右侧时，会调用 `__rmul__` 方法
  `__rmul__(self, other)`：右侧 Variable 传入左边 self，非 Variable 传入 other

1. 对称函数：目标变量在运算符左右不影响梯度计算，直接设置 `self.__rxx__ = xx`
2. 非对称函数 xx：需自己实现 `rxx` 函数
    - 例：`2.0 - x`，以 `x→self(x0)`, `2.0→other(x1)` 传入 `rsub(x, 2.0)`
    - `rsub` 内部实现 `sub(2.0, x)`

## 四、using_config, no_grad

与 with 语句一起使用，单次改变 Config，结束后恢复默认

## 五、as_array, as_variable

实现 int、float→array，array→variable 的转换

## 六、setup_variable

类外赋值实现运算符重载，`rmul` 解决 int 或 float 在运算符左边的问题