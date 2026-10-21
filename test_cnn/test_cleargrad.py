import numpy as np
from hytorch import Variable

x = Variable(np.array(2.0))
y = x**2
y.backward(create_graph=True)
gx = x.grad     # gx 存的是 y 对 x 的一阶导数，即 dy/dx = 2x，它是一个 Variable，可以参与后续计算并求导。
x.cleargrad()
z = gx**3 + y
z.backward()
print(x.grad)