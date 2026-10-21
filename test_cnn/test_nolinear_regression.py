import numpy as np
import matplotlib.pyplot as plt
from hytorch import Variable
import hytorch
import hytorch.functions as F
import matplotlib
matplotlib.use("TkAgg")    # 设置后端

# dataset
np.random.seed(0)
x = np.random.rand(100, 1)    # x(100,1)
y = np.sin(2*np.pi * x) + np.random.rand(100, 1)   # 得到y(100,1)

# 权重初始化
I, H, O = 1, 10, 1
w1 = Variable(0.1*np.random.rand(I, H))    # w1(1,10)->xw1=(100,10) 升维度
b1 = Variable(np.zeros(H))    # b(10),自动广播
w2 = Variable(0.1*np.random.rand(H, O))   # w2(10,1) x'w2=(100,1)，恢复维度
b2 = Variable(np.zeros(O))    # b2(1)，自动广播


# 神经网络的搭建
def predict(x):
    y = F.linear_simple(x, w1, b1)
    y = F.sigmoid_simple(y)          # 激活函数
    y = F.linear_simple(y, w2, b2)
    return y


lr = 0.2    # 学习率太小了退化为直线了
iters = 10000

# 神经网络的训练
for i in range(iters):
    y_pred = predict(x)
    loss = F.mean_square_error(y, y_pred)
    w1.cleargrad()
    b1.cleargrad()
    w2.cleargrad()
    b2.cleargrad()
    loss.backward()
    w1.data -= lr * w1.grad.data
    b1.data -= lr * b1.grad.data
    w2.data -= lr * w2.grad.data
    b2.data -= lr * b2.grad.data
    if i % 1000 == 0:
        print(i, loss.data)

# 实现可视化
x_test = np.linspace(0, 1, 200).reshape(-1, 1)   # 更密的横坐标
with hytorch.no_grad():                           # 关闭反向图，节省内存
    y_test = predict(x_test).data
plt.scatter(x, y, s=20, color='k', label='train data')
plt.plot(x_test, y_test, 'r', lw=2, label='pred curve')
plt.legend()
plt.show()
