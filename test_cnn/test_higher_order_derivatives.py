import numpy as np
import matplotlib.pyplot as plt
from hytorch import Variable
import hytorch.functions as F
import matplotlib
matplotlib.use("TkAgg")

x = Variable(np.linspace(-7, 7, 200))
y = F.sin(x)
y.backward(create_graph=True)

logs = [y.data]

for i in range(3):
    logs.append(x.grad.data)
    gx = x.grad  # 当前梯度，是 Variable
    x.cleargrad()
    gx.backward(create_graph=True)  # 对 gx 求导，构建高阶导数图

# 画图
labels = ["y=sin(x)", "y'", "y''", "y'''"]
for i, v in enumerate(logs):
    plt.plot(x.data, logs[i], label=labels[i])
plt.legend(loc='lower right')
plt.show()
