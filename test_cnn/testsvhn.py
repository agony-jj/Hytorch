from hytorch import datasets, optimizers
from hytorch import DataLoader
from hytorch import Config, no_grad
import hytorch.functions as F
import time
from hytorch import layers as L
import hytorch.cuda as cuda
from hytorch.models import Sequential
from hytorch.functions_conv import Pooling


# 数据加载
print("加载SVHN数据集...")
train_set = datasets.SVHN(
    train=True,
    data_dir="/mnt/d/datasets/Mnist"
)

test_set = datasets.SVHN(train=False)

# 显示一些样本
print("显示数据样本...")
train_set.show(row=4, col=6, save_path="svhn_samples.png")

# 训练参数
batch_size = 64
max_epoch = 10

# 创建数据加载器
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

print(f"训练集大小: {len(train_set)}")
print(f"测试集大小: {len(test_set)}")
print(f"图像形状: {train_set[0][0].shape}")


# 创建适合SVHN的CNN模型
class SVHN_CNN(L.Layer):
    def __init__(self):
        super().__init__()
        self.conv_layers = Sequential(
            # 第一层卷积块
            L.Conv2d(32, kernel_size=3, stride=1, pad=1),  # (N,3,32,32) -> (N,32,32,32)
            L.BatchNorm2d(32),
            F.relu,
            L.Conv2d(32, kernel_size=3, stride=1, pad=1),
            L.BatchNorm2d(32),
            F.relu,
            Pooling(kernel_size=2, stride=2),  # (N,32,16,16)
            # L.Dropout(p=0.1),

            # 第二层卷积块
            L.Conv2d(64, kernel_size=3, stride=1, pad=1),  # (N,32,16,16) -> (N,64,16,16)
            L.BatchNorm2d(64),
            F.relu,
            L.Conv2d(64, kernel_size=3, stride=1, pad=1),
            L.BatchNorm2d(64),
            F.relu,
            Pooling(kernel_size=2, stride=2),  # (N,64,8,8)
            # L.Dropout(p=0.2),

            # 第三层卷积块
            L.Conv2d(128, kernel_size=3, stride=1, pad=1),  # (N,64,8,8) -> (N,128,8,8)
            L.BatchNorm2d(128),
            F.relu,
            L.Conv2d(128, kernel_size=3, stride=1, pad=1),
            L.BatchNorm2d(128),
            F.relu,
            Pooling(kernel_size=2, stride=2),  # (N,128,4,4)
            # L.Dropout(p=0.3),
        )

        self.fc_layers = Sequential(
            L.Linear(128 * 4 * 4, 512),
            F.relu,
            # L.Dropout(p=0.2),
            L.Linear(512, 256),
            F.relu,
            # L.Dropout(p=0.3),
            L.Linear(256, 10)
        )

    def forward(self, x):
        h = self.conv_layers(x)
        h = F.reshape(h, (h.shape[0], -1))
        y = self.fc_layers(h)
        return y


# 创建模型
print("创建模型...")
model = SVHN_CNN()

# 创建优化器
optimizer = optimizers.Adam(alpha=0.0005).setup(model)

# 使用GPU（如果可用）
if cuda.gpu_enable:
    print("使用GPU加速")
    train_loader.to_gpu()
    test_loader.to_gpu()
    model.to_gpu()
else:
    print("使用CPU")

# 训练循环
print("开始训练...")

for epoch in range(max_epoch):
    sum_loss, sum_acc = 0, 0
    start = time.time()

    Config.train = True
    for x, t in train_loader:
        # SVHN数据已经是正确的形状 (N, 3, 32, 32)，不需要reshape
        y = model(x)
        loss = F.softmax_cross_entropy_simple(y, t)
        acc = F.accuracy(y, t)

        model.cleargrads()
        loss.backward()
        optimizer.update()

        sum_loss += float(loss.data) * len(t)
        sum_acc += float(acc.data) * len(t)

        # 每个 batch 后做梯度裁剪
        max_norm = 5.0
        total_norm = 0
        for p in model.params():
            if p.grad.data is not None:
                total_norm += (p.grad.data ** 2).sum()
        total_norm = total_norm**0.5
        if total_norm > max_norm:
            rate = max_norm / (total_norm + 1e-6)
            for p in model.params():
                if p.grad is not None:
                    p.grad.data *= rate

    elapsed_time = time.time() - start
    print(f"epoch:{epoch + 1}")
    print(f"train loss:{sum_loss / len(train_set):.4f}, "
          f"acc:{sum_acc / len(train_set):.4f}, "
          f"time:{elapsed_time:.2f}[sec]")

    # ===== 测试 =====
    sum_loss, sum_acc = 0, 0
    Config.train = False
    with no_grad():
        for x, t in test_loader:
            y = model(x)
            loss = F.softmax_cross_entropy_simple(y, t)
            acc = F.accuracy(y, t)
            sum_loss += float(loss.data) * len(t)
            sum_acc += float(acc.data) * len(t)

    print(f"test loss:{sum_loss / len(test_set):.4f}, "
          f"acc:{sum_acc / len(test_set):.4f}")

print("训练完成!")
