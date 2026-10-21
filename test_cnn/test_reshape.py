import numpy as np
from hytorch import Variable
import hytorch.functions as F


x = Variable(np.array([[1, 2, 3], [4, 5, 6]]))
y = F.reshape(x, (6,))
print(y)
y.backward(retain_grad=True)
print(x.grad)
