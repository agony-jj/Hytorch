import math
import numpy as np
import hytorch
from hytorch import optimizers
import hytorch.functions as F
from hytorch.models import MLP
import hytorch.datasets
from hytorch import DataLoader

# 设置超参数
max_epoch = 300
batch_size = 30
hidden_size = 10
lr = 1.0

# 读入数据，创建模型和optimizer
train_set = hytorch.datasets.Spiral(train=True)
test_set = hytorch.datasets.Spiral(train=False)
train_loader = DataLoader(train_set, batch_size)
test_loader = DataLoader(test_set, batch_size)
model = MLP((hidden_size, 5, 3))
optimizer = optimizers.SGD(lr).setup(model)


for epoch in range(max_epoch):  # epoch[0, max_epoch-1]
    sum_loss = 0
    sum_acc = 0
    for x, t in train_loader:
        y = model(x)
        loss = F.softmax_cross_entropy_simple(y, t)
        acc = F.accuracy(y, t)
        model.cleargrads()
        loss.backward()
        optimizer.update()

        sum_loss += float(loss.data)*len(t)
        sum_acc += float(acc.data)*len(t)

    '''
    print('标签最大值', t.max())  # 应该 < 3
    print('模型输出形状', y.shape)  # 应该是 (batch_size, 3)
    '''

    print('epoch:{}'.format(epoch+1))
    print('train loss:{:.4f},accuracy:{:.4f}'.format(
        sum_loss/len(train_set), sum_acc/len(train_set)))

    sum_loss = 0
    sum_acc = 0
    with hytorch.no_grad():
        for x, t in test_loader:
            y = model(x)
            loss = F.softmax_cross_entropy_simple(y, t)
            acc = F.accuracy(y, t)
            sum_loss += float(loss.data)*len(t)
            sum_acc += float(acc.data)*len(t)

    print('test loss:{:.4f},accuracy:{:.4f}'.format(
        sum_loss/len(test_set), sum_acc/len(test_set)
    ))
