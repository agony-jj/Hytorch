import numpy as np
from hytorch import Variable, Model
import hytorch.functions as F
import hytorch.layers as L


class TwoLayerNet(Model):
    def __init__(self, hidden_size, output_size):
        super().__init__()
        self.l1 = L.Linear(hidden_size)
        self.l2 = L.Linear(output_size)

    def forward(self, x):
        y = F.tanh(self.l1(x))
        y = self.l2(y)
        return y


x = Variable(np.random.randn(5, 10), name="x")
model = TwoLayerNet(100, 10)
model.plot(x)
print('finished')
