import hytorch
from hytorch import datasets, optimizers
from hytorch import DataLoader
from hytorch.models import Sequential
import hytorch.functions as F
import time
from hytorch import layers as L
import hytorch.cuda as cuda
from hytorch.functions_conv import Pooling
from hytorch.layers import Layer

# ===== 1) 数据集：EFMNIST（47类），外部可指定 data_dir =====
# 如果你已经在 EFMNIST.set_default_data_dir 设置过，这里可以不填 data_dir
train_set = hytorch.datasets.EFMNIST(
    train=True,
    data_dir="/mnt/d/datasets/efmnist"   # 自行修改为你的数据目录
)
test_set = hytorch.datasets.EFMNIST(train=False)

# ===== 2) 训练参数 =====
batch_size = 64
lr = 0.00005
max_epoch = 20

# ===== 3) DataLoader =====
train_loader = DataLoader(dataset=train_set, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_set,  batch_size=batch_size, shuffle=False)


# ===== 4) 模型：与 FashionMNIST CNN 相同结构，但输出类别数改为 47 =====
class CNN(Layer):
    def __init__(self):
        super().__init__()
        self.feat = Sequential(
            # 第一层卷积块
            L.Conv2d(32, kernel_size=3, stride=1, pad=1),  # (N,1,28,28) -> (N,32,28,28)
            L.BatchNorm2d(32),
            F.relu,
            L.Conv2d(32, kernel_size=3, stride=1, pad=1),  # (N,32,28,28)
            L.BatchNorm2d(32),
            F.relu,
            Pooling(kernel_size=2, stride=2),              # (N,32,14,14)
            # L.Dropout2d(p=0.2),

            # 第二层卷积块
            L.Conv2d(64, kernel_size=3, stride=1, pad=1),  # (N,32,14,14) -> (N,64,14,14)
            L.BatchNorm2d(64),
            F.relu,
            L.Conv2d(64, kernel_size=3, stride=1, pad=1),  # (N,64,14,14)
            L.BatchNorm2d(64),
            F.relu,
            Pooling(kernel_size=2, stride=2),              # (N,64,7,7)
            # L.Dropout2d(p=0.3),
        )

        self.fc = Sequential(
            L.Linear(64 * 7 * 7, 256),
            F.relu,
            L.Dropout(p=0.5),
            L.Linear(256, 128),
            F.relu,
            L.Dropout(p=0.4),

            L.Linear(128, 47)  # ⚠️ 类别数改为 47
        )

    def forward(self, x):
        h = self.feat(x)
        h = F.reshape(h, (h.shape[0], -1))
        y = self.fc(h)
        return y


model = CNN()

# ===== 5) 优化器 =====
optimizer = optimizers.Adam(lr).setup(model)

# ===== 6) GPU（若可用）=====
if cuda.gpu_enable:
    train_loader.to_gpu()
    test_loader.to_gpu()
    model.to_gpu()

# ===== 7) 训练 + 测试循环（与FashionMNIST demo一致）=====
for epoch in range(max_epoch):
    sum_loss, sum_acc = 0, 0
    start = time.time()

    hytorch.Config.train = True   # 训练模式：Dropout 开启
    for x, t in train_loader:
        x = x.reshape(-1, 1, 28, 28)  # EFMNIST: (N,1,28,28)，保持与原demo一致风格
        y = model(x)
        loss = F.softmax_cross_entropy_simple(y, t)   # 若你已有稳定版CE，可替换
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

    print(f"test  loss:{sum_loss/len(test_set):.4f}, "
          f"acc:{sum_acc/len(test_set):.4f}")
