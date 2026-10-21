import numpy as np
from hytorch import Variable, Model
import hytorch.functions as F
import hytorch.layers as L
# 创建数据集
np.random.seed(0)
x = np.random.rand(100, 1)
y = np.sin(2*np.pi*x) + np.random.rand(100,1)

# 设置超参数
lr = 0.1
hidden_size = 10
max_iter = 5000


# 定义模型
class TwoLayerNet(Model):
    def __init__(self, hidden_size, output_size):
        super().__init__()
        self.l1 = L.Linear(hidden_size)
        self.l2 = L.Linear(output_size)

    def forward(self, x):
        y = F.tanh(self.l1(x))
        y = self.l2(y)
        return y


model = TwoLayerNet(hidden_size, 1)
# 训练模型
for i in range(max_iter):
    y_pred = model(x)
    loss = F.mean_square_error(y_pred, y)
    model.cleargrads()
    loss.backward()

    for p in model.params():
        p.data -= lr * p.grad.data

    if i % 100 == 0:
        print(i, loss.data)
