from hytorch import optimizers
import numpy as np
from hytorch import Variable
import hytorch.functions as F
from hytorch.models import MLP


# get dataset
np.random.seed(0)
x = np.random.rand(100, 1)    # x(100,1)
y = np.sin(2*np.pi * x) + np.random.rand(100, 1)   # 得到y(100,1)

lr = 0.2
hidden_size = 10
max_iter = 10000

model = MLP((hidden_size, 5, 1), activation=F.tanh)
optimizer = optimizers.MomentumSGD(lr).setup(model)

for i in range(max_iter):
    y_pred = model(x)
    loss = F.mean_square_error(y_pred, y)
    model.cleargrads()
    loss.backward()

    optimizer.update()
    if i % 1000 == 0:
        print(i, loss)
