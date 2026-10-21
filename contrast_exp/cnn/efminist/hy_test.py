import time
import hytorch
import hytorch.cuda as cuda
from hytorch import datasets, optimizers, DataLoader, Config
import hytorch.layers as L
import hytorch.functions as F
import hytorch.functions_conv as F_conv
from hytorch.models import Model

# 指向包含 4 个 .gz 文件的最底层目录
local_path = "/root/autodl-tmp/hytorch_gpu_transformer/data/EMNIST/raw"


class SimpleCNN_EFMNIST(Model):
    def __init__(self):
        super().__init__()
        self.conv1 = L.Conv2d(32, kernel_size=3, stride=1, pad=1)
        self.conv2 = L.Conv2d(64, kernel_size=3, stride=1, pad=1)
        self.fc1 = L.Linear(256)
        self.fc2 = L.Linear(47)

    def forward(self, x):
        h = F.relu(self.conv1(x))
        h = F_conv.pooling(h, 2, 2)
        h = F.relu(self.conv2(h))
        h = F_conv.pooling(h, 2, 2)
        h = F.flatten(h)
        h = F.relu(self.fc1(h))
        return self.fc2(h)


max_epoch = 5
batch_size = 100
lr = 0.001

train_set = datasets.EMNIST(train=True, augment=False, data_dir=local_path)
test_set = datasets.EMNIST(train=False, augment=False, data_dir=local_path)
train_loader = DataLoader(train_set, batch_size)
test_loader = DataLoader(test_set, batch_size, shuffle=False)

cuda.gpu_enable = True
model = SimpleCNN_EFMNIST()
if cuda.gpu_enable:
    train_loader.to_gpu()
    test_loader.to_gpu()
    model.to_gpu()

optimizer = optimizers.AdamW(lr=lr).setup(model)

print(f"Hytorch EFMNIST Training Start... GPU={cuda.gpu_enable}")

for epoch in range(max_epoch):
    # Train Mode
    Config.train = True
    start = time.time()
    sum_loss, sum_acc = 0, 0

    for x, t in train_loader:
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

    # Test Mode
    Config.train = False
    sum_acc_val = 0
    with hytorch.no_grad():
        for x, t in test_loader:
            y = model(x)
            sum_acc_val += float(F.accuracy(y, t).data) * len(t)
    val_acc = sum_acc_val / len(test_set)

    print(
        f"Epoch {epoch + 1}: Train Loss={avg_loss:.4f}, Train Acc={avg_acc:.4f}, Test Acc={val_acc:.4f}, Time={train_time:.2f}s")