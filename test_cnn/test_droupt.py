import time
import hytorch
import hytorch.functions as F
from hytorch import datasets, optimizers, DataLoader

# ===== 导入你实现的模块 =====

from hytorch.layers import Layer,Linear,Dropout
from hytorch.models import Sequential


# ===== 定义模型 =====
hidden_size = 1000
model = Sequential(
    Linear(hidden_size),   # 输入 784 -> hidden_size
    F.relu,                # 激活函数
    Dropout(p=0.5),        # Dropout
    Linear(10)             # 输出层
)

# ===== 训练配置 =====
max_epoch = 10
batch_size = 100

train_set = datasets.MNIST(train=True)
test_set = datasets.MNIST(train=False)
train_loader = DataLoader(train_set, batch_size)
test_loader = DataLoader(test_set, batch_size, shuffle=False)

optimizer = optimizers.MomentumSGD(lr=0.1).setup(model)

# ===== 训练循环 =====
for epoch in range(max_epoch):
    sum_loss, sum_acc = 0, 0
    start = time.time()

    hytorch.Config.train = True   # 训练模式：Dropout 开启
    for x, t in train_loader:
        y = model(x)
        loss = F.softmax_cross_entropy_simple(y, t)
        acc = F.accuracy(y, t)

        model.cleargrads()
        loss.backward()
        optimizer.update()

        sum_loss += float(loss.data) * len(t)
        sum_acc += float(acc.data) * len(t)

    elapsed_time = time.time() - start
    print(f"epoch:{epoch+1}")
    print(f"train loss:{sum_loss/len(train_set):.4f}, "
          f"acc:{sum_acc/len(train_set):.4f}, "
          f"time:{elapsed_time:.2f}[sec]")

    # ===== 测试 =====
    sum_loss, sum_acc = 0, 0
    hytorch.Config.train = False  # 测试模式：Dropout 关闭
    with hytorch.no_grad():
        for x, t in test_loader:
            y = model(x)
            loss = F.softmax_cross_entropy_simple(y, t)
            acc = F.accuracy(y, t)
            sum_loss += float(loss.data) * len(t)
            sum_acc += float(acc.data) * len(t)

    print(f"test loss:{sum_loss/len(test_set):.4f}, "
          f"acc:{sum_acc/len(test_set):.4f}")
