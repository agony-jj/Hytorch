import time
import hytorch
import hytorch.cuda as cuda
from hytorch import datasets, optimizers, DataLoader
from hytorch.models import MLP
import hytorch.functions as F

# 1. 配置
max_epoch = 10
batch_size = 100
hidden_size = 1000
lr = 0.001

# 2. 数据准备
# datasets.MNIST 默认带了 Flatten()，所以出来就是 (N, 784)
train_set = datasets.MNIST(train=True, augment=False)
test_set = datasets.MNIST(train=False, augment=False)
train_loader = DataLoader(train_set, batch_size)
test_loader = DataLoader(test_set, batch_size, shuffle=False)

# 3. 模型与优化器
model = MLP((hidden_size, 10), activation=F.sigmoid)  # 显式指定 Sigmoid 以对齐
if cuda.gpu_enable:
    train_loader.to_gpu()
    test_loader.to_gpu()
    model.to_gpu()

# 使用 AdamW
optimizer = optimizers.AdamW(lr=lr, weight_decay=0.01).setup(model)

print(f"Hytorch MNIST Training (AdamW)... GPU={cuda.gpu_enable}")
for epoch in range(max_epoch):
    start_time = time.time()
    sum_loss, sum_acc = 0, 0

    # Train
    for x, t in train_loader:
        y = model(x)
        loss = F.softmax_cross_entropy_simple(y, t)
        acc = F.accuracy(y, t)

        model.cleargrads()
        loss.backward()
        optimizer.update()

        sum_loss += float(loss.data) * len(t)
        sum_acc += float(acc.data) * len(t)

    avg_loss = sum_loss / len(train_set)
    avg_acc = sum_acc / len(train_set)
    elapsed = time.time() - start_time
    print(f"Epoch {epoch + 1}: Loss={avg_loss:.4f}, Acc={avg_acc:.4f}, Time={elapsed:.2f}s")