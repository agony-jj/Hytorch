from hytorch import Variable
import hytorch.functions as F
import numpy as np

x = Variable(np.random.randn(2, 3))
w = Variable(np.random.randn(3, 4))
y = F.matmul(x, w)
y.backward()

print(x.grad)
print(w.grad)
