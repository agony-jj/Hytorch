from hytorch import Variable
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("TkAgg")


def rosenbrock(x0, x1):
    y0 = 100*(x1-x0**2)**2 + (x0-1)**2
    return y0


lr = 0.001
iters = 1000  # 迭代
x0 = Variable(np.array(2.0))
x1 = Variable(np.array(2.0))

traj_x0, traj_x1 = [float(x0.data)], [float(x1.data)]
for i in range(iters):
    print(x0, x1)
    y = rosenbrock(x0, x1)

    x0.cleargrad()
    x1.cleargrad()
    y.backward()
    x0.data -= lr * x0.grad.data   # x.grad变成了Variable
    x1.data -= lr * x1.grad.data

    # 记录
    traj_x0.append(float(x0.data))
    traj_x1.append(float(x1.data))

x = np.linspace(-2, 2, 400)
y = np.linspace(-1, 3, 400)
X, Y = np.meshgrid(x, y)
Z = rosenbrock(X, Y)

plt.figure(figsize=(6, 5))
# 画等高线
cont = plt.contour(X, Y, Z, levels=np.logspace(-1, 3, 20), cmap='gray')
plt.clabel(cont, inline=1, fontsize=6)

# 2.2 画轨迹
plt.plot(traj_x0, traj_x1, 'r.-', markersize=4, label='GD trajectory')
plt.scatter([1], [1], c='blue', s=60, marker='*', label='global min (1,1)')

plt.xlabel('x0')
plt.ylabel('x1')
plt.title('Rosenbrock: Gradient Descent Trajectory')
plt.legend()
plt.grid(True)
plt.show()
