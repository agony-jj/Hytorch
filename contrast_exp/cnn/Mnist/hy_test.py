import time
import hytorch
import hytorch.cuda as cuda
from hytorch import datasets, optimizers, DataLoader, Config
import hytorch.layers as L
import hytorch.functions as F
import hytorch.functions_conv as F_conv
from hytorch.models import Model
from visualizer import RealtimeVisualizer
import matplotlib
matplotlib.use("TkAgg")

# --- 模型定义 ---
class SimpleCNN(Model):
    def __init__(self, output_dim=10):
        super().__init__()
        # Conv2d(in_channels, out_channels, kernel_size, stride, pad)
        # 显式指定输入通道为 1
        self.conv1 = L.Conv2d(32, kernel_size=3, stride=1, pad=1)
        self.conv2 = L.Conv2d(64, kernel_size=3, stride=1, pad=1)
        self.fc1 = L.Linear(256)
        self.fc2 = L.Linear(output_dim)

    def forward(self, x):
        h = F.relu(self.conv1(x))
        h = F_conv.pooling(h, 2, 2)
        h = F.relu(self.conv2(h))
        h = F_conv.pooling(h, 2, 2)
        h = F.flatten(h)
        h = F.relu(self.fc1(h))
        return self.fc2(h)


# --- 配置 ---
max_epoch = 5
batch_size = 100
lr = 0.001

# 数据加载
train_set = datasets.MNIST(train=True, augment=False)
test_set = datasets.MNIST(train=False, augment=False)
train_loader = DataLoader(train_set, batch_size)
test_loader = DataLoader(test_set, batch_size, shuffle=False)

# 初始化
cuda.gpu_enable = True
model = SimpleCNN(10)

if cuda.gpu_enable:
    train_loader.to_gpu()
    test_loader.to_gpu()
    model.to_gpu()

optimizer = optimizers.AdamW(lr=lr).setup(model)
viz = RealtimeVisualizer(max_epoch=max_epoch, update_interval=1)

print(f"Hytorch CNN (MNIST) Start... GPU={cuda.gpu_enable}")

try:
    for epoch in range(max_epoch):
        # --- 训练阶段 ---
        Config.train = True
        start = time.time()
        sum_loss, sum_acc = 0, 0

        for x, t in train_loader:
            # 【修复点 1】训练数据 reshape
            # MNIST 默认是 (100, 784)，CNN 需要 (100, 1, 28, 28)
            x = x.reshape(x.shape[0], 1, 28, 28)

            y = model(x)
            loss = F.softmax_cross_entropy_simple(y, t)
            acc = F.accuracy(y, t)

            model.cleargrads()
            loss.backward()
            optimizer.update()

            sum_loss += float(loss.data) * len(t)
            sum_acc += float(acc.data) * len(t)

        train_time = time.time() - start
        avg_loss = sum_loss / len(train_set)
        avg_acc = sum_acc / len(train_set)

        # --- 测试阶段 ---
        Config.train = False
        sum_acc_val = 0
        with hytorch.no_grad():
            for x, t in test_loader:
                # 【修复点 2】测试数据也要 reshape
                x = x.reshape(x.shape[0], 1, 28, 28)

                y = model(x)
                sum_acc_val += float(F.accuracy(y, t).data) * len(t)
        val_acc = sum_acc_val / len(test_set)

        print(
            f"Epoch {epoch + 1}: Train Loss={avg_loss:.4f}, Train Acc={avg_acc:.4f}, Test Acc={val_acc:.4f}, Time={train_time:.2f}s")

        # 更新可视化
        viz.update(epoch + 1, avg_loss, avg_acc, val_acc, model)

except KeyboardInterrupt:
    print("\n训练被手动中断")

finally:
    viz.close()