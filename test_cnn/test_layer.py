import hytorch.layers as L
import hytorch.functions as F
from hytorch import Layer


model = Layer()
model.l1 = L.Linear(5, in_size=1)
model.l2 = L.Linear(3, in_size=5)


def predict(x):
    y = model.l1(x)
    y = F.sigmoid_simple(y)
    y = model.l2(y)
    return y


for p in model.params():
    print(p, p.name)
'''
variable([0. 0. 0.])  b
variable(None)  w
variable([0. 0. 0. 0. 0.])  b
variable(None)  w
'''

model.cleargrads()
