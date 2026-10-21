import numpy as np
from hytorch import Variable

x = Variable(np.array([[1, 2, 3], [4, 5, 6]]))
y = Variable(np.array([[10, 20, 30], [40, 50, 60]]))

z = x + y
print(z)
z.backward(retain_grad=True)
print(x.grad)
print(y.grad)
print(z.grad)
