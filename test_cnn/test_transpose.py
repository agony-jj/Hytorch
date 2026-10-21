import numpy as np
from hytorch import Variable
import hytorch.functions as F

x = Variable(np.random.randn(1, 2, 3))
y = x.reshape(3, 2)
y1 = x.reshape((2, 3))
y2 = F.transpose(y1)
y3 = y1.T
print(y1)
print(y2)
print(y3)
