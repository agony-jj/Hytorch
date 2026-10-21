import numpy as np
import hytorch.functions as F
from hytorch import Variable


np.random.seed(0)
x = np.random.rand(100, 1)     # np.random.rand 是 NumPy 的简便接口，用来产生 [0, 1) 区间均匀分布的随机浮点数。
y = 5 + 2*x + np.random.rand(100, 1)

W = Variable(np.zeros((1, 1)))
b = Variable(np.zeros(1))


def predict(x):
    y = F.matmul(x, W) + b
    return y


def mean_square_error(x0, x1):
    diff = x0 - x1
    return F.sum(diff**2)/len(diff)


lr = 0.05
iters = 100

for i in range(iters):
    y_pred = predict(x)
    loss = mean_square_error(y, y_pred)
    W.cleargrad()
    b.cleargrad()
    loss.backward()
    W.data -= lr * W.grad.data   # attention
    b.data -= lr * b.grad.data   # 参数的更新只是简单地对数据进行更新，在实例变量data上进行，不需要创建计算图
    print(W, b, loss.data)

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("TkAgg")    # 设置后端
# 1. 散点
plt.scatter(x, y, s=10, label='Data')  # scatter散点图，s控制点的大小

# 2. 拟合直线
x_line = np.linspace(x.min(), x.max(), 100).reshape(-1, 1)  # 把区间平均切成 100 份
y_line = (W.data * x_line + b.data)          # 手动计算即可
plt.plot(x_line, y_line, 'r-', label=f'y={W.data[0, 0]:.2f}x+{b.data[0]:.2f}')

plt.legend()
plt.show()

