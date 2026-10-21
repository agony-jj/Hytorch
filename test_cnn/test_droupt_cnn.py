import time
import hytorch
import hytorch.functions as F
from hytorch import datasets, optimizers, DataLoader

# ===== 导入你实现的模块 =====
from hytorch.layers import Layer, Linear, Dropout2d, Conv2d, Dropout
from hytorch.models import Sequential
from hytorch.functions_conv import pooling # 假设你的 Pooling 实现名为 pooling_simple

# ===== 定义 CNN 模型（不使用 Flatten/Lambda） =====
class CNN(Layer):
    def __init__(self):
        super().__init__()
        self.feat = Sequential(
            Conv2d(32, kernel_size=3, stride=1, pad=1),  # (N,1,28,28) -> (N,32,28,28)
            F.relu,
            Conv2d(64, kernel_size=3, stride=1, pad=1),  # (N,64,28,28)
            F.relu,
            Dropout2d(p=0.3)
        )
        self.fc = Sequential(
            Linear(64*14*14, 128),
            F.relu,
            Dropout(p=0.5),
            Linear(128, 10)
        )

    def forward(self, x):
        h = self.feat(x)
        # pooling
        h = pooling(h, kernel_size=2, stride=2, pad=0)  # -> (N,64,14,14)
        # reshape (batch, -1)
        h = F.reshape(h, (h.shape[0], -1))
        y = self.fc(h)
        return y


model = CNN()

# ===== 数据集 / 优化器 =====
max_epoch = 5
batch_size = 100

train_set = datasets.MNIST(train=True)
test_set = datasets.MNIST(train=False)
train_loader = DataLoader(train_set, batch_size)
test_loader = DataLoader(test_set, batch_size, shuffle=False)

optimizer = optimizers.MomentumSGD(lr=0.01).setup(model)

# ===== 训练循环 =====
for epoch in range(max_epoch):
    sum_loss, sum_acc = 0, 0
    start = time.time()

    hytorch.Config.train = True   # 训练模式：Dropout 开启
    for x, t in train_loader:
        x = x.reshape(-1, 1, 28, 28)  # MNIST: (N,1,28,28)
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
            x = x.reshape(-1, 1, 28, 28)
            y = model(x)
            loss = F.softmax_cross_entropy_simple(y, t)
            acc = F.accuracy(y, t)
            sum_loss += float(loss.data) * len(t)
            sum_acc += float(acc.data) * len(t)

    print(f"test loss:{sum_loss/len(test_set):.4f}, "
          f"acc:{sum_acc/len(test_set):.4f}")
