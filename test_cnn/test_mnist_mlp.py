import hytorch
from hytorch import datasets, optimizers
from hytorch import DataLoader
from hytorch.models import MLP
import hytorch.functions as F
import time

max_epoch = 10
batch_size = 100
hidden_size = 1000

train_set = hytorch.datasets.MNIST(train=True)
test_set = hytorch.datasets.MNIST(train=False)
train_loder = DataLoader(train_set, batch_size)
test_loder = DataLoader(test_set, batch_size, shuffle=False)

model = MLP((hidden_size, 10))
optimizer = optimizers.MomentumSGD(lr=0.1).setup(model)

for epoch in range(max_epoch):
    sum_loss = 0
    sum_acc = 0
    start = time.time()
    for x, t in train_loder:
        y = model(x)
        loss = F.softmax_cross_entropy_simple(y, t)
        acc = F.accuracy(y, t)
        model.cleargrads()
        loss.backward()
        optimizer.update()

        sum_loss += float(loss.data)*len(t)
        sum_acc += float(acc.data)*len(t)

    elapsed_time = time.time() - start
    print('epoch:{}'.format(epoch+1))
    print('train loss:{:.4f},accuracy:{:.4f},time:{:.4f}[sec]'.format(
        sum_loss/len(train_set), sum_acc/len(train_set), elapsed_time
    ))

    sum_loss = 0
    sum_acc = 0
    with hytorch.no_grad():
        for x, t in test_loder:
            y = model(x)
            loss = F.softmax_cross_entropy_simple(y, t)
            acc = F.accuracy(y, t)
            sum_loss += float(loss.data)*len(t)
            sum_acc += float(acc.data)*len(t)

    print('test loss:{:.4f},accuracy:{:.4f}'.format(
        sum_loss/len(test_set), sum_acc/len(test_set),
    ))
