import hytorch
from hytorch import datasets, optimizers
from hytorch import DataLoader
from hytorch.models import MLP, Sequential
import hytorch.functions as F
import time
from hytorch import layers as L
import hytorch.cuda as cuda
from hytorch.functions_conv import Pooling
from hytorch.layers import Layer

train_set = hytorch.datasets.FashionMNIST(
    train=True,
    data_dir="/mnt/d/datasets/fashion_mnist"  # 对应Windows的 D:\datasets\fashion_mnist
)

# 后续使用，可以不指定data_dir
test_set = hytorch.datasets.FashionMNIST(train=False)

batch_size = 100
lr = 0.00005
max_epoch = 20


train_loader = DataLoader(dataset=train_set, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_set, batch_size=batch_size, shuffle=False)


class CNN(Layer):
    def __init__(self):
        super().__init__()
        self.feat = Sequential(
            # 第一层卷积块
            L.Conv2d(32, kernel_size=3, stride=1, pad=1),  # (N,1,28,28) -> (N,32,28,28)
            F.relu,
            L.Conv2d(32, kernel_size=3, stride=1, pad=1),  # (N,32,28,28)
            F.relu,
            Pooling(kernel_size=2, stride=2),  # (N,32,14,14)
            L.Dropout2d(p=0.2),

            # 第二层卷积块
            L.Conv2d(64, kernel_size=3, stride=1, pad=1),  # (N,32,14,14) -> (N,64,14,14)
            F.relu,
            L.Conv2d(64, kernel_size=3, stride=1, pad=1),  # (N,64,14,14)
            F.relu,
            Pooling(kernel_size=2, stride=2),  # (N,64,7,7)
            L.Dropout2d(p=0.3),
        )

        self.fc = Sequential(
            L.Linear(64 * 7 * 7, 256),
            F.relu,
            L.Dropout(p=0.5),

            L.Linear(256, 128),
            F.relu,
            L.Dropout(p=0.4),

            L.Linear(128, 10)
        )

    def forward(self, x):
        h = self.feat(x)
        # reshape (batch, -1)
        h = F.reshape(h, (h.shape[0], -1))
        y = self.fc(h)
        return y


model = CNN()

optimizer = optimizers.Adam(lr).setup(model)

if cuda.gpu_enable:
    train_loader.to_gpu()
    test_loader.to_gpu()
    model.to_gpu()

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
