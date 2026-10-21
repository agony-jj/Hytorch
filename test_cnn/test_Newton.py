import numpy as np
import matplotlib.pyplot as plt
from hytorch import Variable
import matplotlib
matplotlib.use("TkAgg")


def f(x):
    y = x**4 - 2*x**2
    return y


def gx2(x):
    return 12*x**2 - 4


x = Variable(np.array(2.0))
iters = 10
x_list = [float(x.data)]   # 记录轨迹
grad_list = []
for i in range(iters):
    print(i, x)

    y = f(x)
    x.cleargrad()
    y.backward()
    x.data -= x.grad.data/gx2(x.data)             # x.grad变成了Variable
    grad_list.append(abs(float(x.grad.data)))
    # 牛顿步
    x_list.append(float(x.data))


x_plot = np.linspace(-2.5, 2.5, 400)
y_plot = f(x_plot)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

# 左图：函数 + 轨迹
ax1.plot(x_plot, y_plot, 'k-', label='$f(x)=x^4-2x^2$')
ax1.scatter(x_list, [f(np.array(xi)) for xi in x_list],
            c='red', s=40, zorder=3, label='Newton steps')
ax1.legend()
ax1.set_xlabel('x')
ax1.set_ylabel('f(x)')
ax1.grid(True)

# 右图：梯度范数下降
ax2.bar(range(iters), grad_list, color='C0')
ax2.set_xlabel('iteration')
ax2.set_ylabel('|grad|')
ax2.set_title('Gradient norm')

plt.tight_layout()
plt.show()
