import time
import hytorch
import hytorch.cuda as cuda
from hytorch import datasets, optimizers, DataLoader, Config
import hytorch.layers as L
import hytorch.functions as F
from hytorch.models import Model
import numpy as np


# --- 改进版 MLP 模型 (加入 BatchNorm) ---
class RobustMLP(Model):
    def __init__(self, output_dim=10):
        super().__init__()
        # 结构: Linear -> BN -> ReLU -> Linear -> BN -> ReLU -> Linear
        self.fc1 = L.Linear(1024)
        self.bn1 = L.BatchNorm()

        self.fc2 = L.Linear(512)
        self.bn2 = L.BatchNorm()

        self.fc3 = L.Linear(output_dim)

    def forward(self, x):
        h = self.fc1(x)
        h = self.bn1(h)
        h = F.relu(h)

        h = self.fc2(h)
        h = self.bn2(h)
        h = F.relu(h)

        y = self.fc3(h)
        return y


# --- 配置 ---
max_epoch = 20  # [修改 1] 将训练轮数改为 20
batch_size = 100
lr = 0.0005  # 保持较低学习率防止 NaN

# --- 数据加载 ---
svhn_path = "/root/autodl-tmp/hytorch_gpu_transformer/data/SVHN"

print(f"Loading data from {svhn_path}...")
train_set = datasets.SVHN(train=True, augment=False, data_dir=svhn_path)
test_set = datasets.SVHN(train=False, augment=False, data_dir=svhn_path)

train_loader = DataLoader(train_set, batch_size)
test_loader = DataLoader(test_set, batch_size, shuffle=False)

# --- 模型初始化 ---
cuda.gpu_enable = True
model = RobustMLP(output_dim=10)

if cuda.gpu_enable:
    model.to_gpu()

# 优化器
optimizer = optimizers.AdamW(lr=lr, weight_decay=0.01).setup(model)

print(f"Hytorch SVHN Training ({max_epoch} epochs, log every 2)...")

try:
    for epoch in range(max_epoch):
        # 开启训练模式 (BN 需要)
        Config.train = True

        start_time = time.time()
        sum_loss, sum_acc = 0, 0

        for x, t in train_loader:
            if cuda.gpu_enable:
                x = cuda.as_cupy(x)
                t = cuda.as_cupy(t)

            # 打平 (N, 3, 32, 32) -> (N, 3072)
            b_size = x.shape[0]
            x = x.reshape(b_size, -1)

            y = model(x)
            loss = F.softmax_cross_entropy_simple(y, t)
            acc = F.accuracy(y, t)

            model.cleargrads()
            loss.backward()
            optimizer.update()

            # 检查 NaN
            if np.isnan(float(loss.data)):
                print(f"Error: Loss is NaN at Epoch {epoch + 1}")
                break

            sum_loss += float(loss.data) * len(t)
            sum_acc += float(acc.data) * len(t)

        avg_loss = sum_loss / len(train_set)
        avg_acc = sum_acc / len(train_set)
        epoch_time = time.time() - start_time

        # [修改 2] 每两轮输出一次结果
        if (epoch + 1) % 2 == 0:
            # --- 测试阶段 (可选：为了节省时间，也可以只在需要打印时才跑测试集) ---
            Config.train = False
            sum_acc_val = 0
            with hytorch.no_grad():
                for x, t in test_loader:
                    if cuda.gpu_enable:
                        x, t = cuda.as_cupy(x), cuda.as_cupy(t)
                    x = x.reshape(x.shape[0], -1)
                    y = model(x)
                    sum_acc_val += float(F.accuracy(y, t).data) * len(t)
            val_acc = sum_acc_val / len(test_set)

            print(
                f"Epoch {epoch + 1}/{max_epoch}: Loss={avg_loss:.4f}, Train Acc={avg_acc:.4f}, Test Acc={val_acc:.4f}, Time={epoch_time:.2f}s")
        else:
            # 不打印的轮次，简单显示进度条或 pass，这里为了清爽直接 pass
            pass

except KeyboardInterrupt:
    print("Training interrupted.")