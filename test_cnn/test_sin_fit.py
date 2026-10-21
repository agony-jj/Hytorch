import numpy as np
import matplotlib.pyplot as plt
from hytorch import Variable
import hytorch
import hytorch.functions as F
import matplotlib
matplotlib.use("TkAgg")    # 设置后端
import hytorch.layers as L


# dataset
np.random.seed(0)
x = np.random.rand(100, 1)    # x(100,1)
y = np.sin(2*np.pi * x) + np.random.rand(100, 1)   # 得到y(100,1)

l1 = L.Linear(20)
l2 = L.Linear(10)
l3 = L.Linear(1)

def predict(x):
    y = l1(x)
    y = F.sigmoid_simple(y)
    y = l2(y)
    y = F.tanh(y)
    y = l3(y)
    return y


lr = 0.2
iters = 1000

for i in range(iters):
    y_pred = predict(x)
    loss = F.mean_square_error(y, y_pred)
    l1.cleargrads()
    l2.cleargrads()
    l3.cleargrads()
    loss.backward()

    for l in [l1, l2, l3]:
        for p in l.params():
            p.data -= lr * p.grad.data
    if i % 100 == 0:
        print(i, loss.data)
