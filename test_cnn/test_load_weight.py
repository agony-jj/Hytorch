import os
import hytorch
import hytorch.functions as F
from hytorch import optimizers
from hytorch import DataLoader
from hytorch.models import MLP
from hytorch import datasets

max_epoch = 3
batch_size = 100

train_set = datasets.MNIST(train=True)
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
model = MLP((1000, 10))
optimizer = optimizers.SGD(lr=0.1).setup(model)

if os.path.exists('my_mlp.npz'):
    model.load_weights('my_mlp.npz')

for epoch in range(max_epoch):
    sum_loss = 0

    for x, t in train_loader:
        y = model(x)
        model.cleargrads()
        loss = F.softmax_cross_entropy_simple(y, t)
        loss.backward()
        optimizer.update()
        sum_loss += float(loss.data) * len(t)

    print('epoch:{},loss:{:.4f}'.format(
        epoch + 1, sum_loss / len(train_set)))

model.save_weights('my_mlp.npz')
