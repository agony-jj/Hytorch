import time
import hytorch
import hytorch.cuda as cuda
from hytorch import datasets, optimizers, DataLoader
from hytorch.models import MLP
import hytorch.functions as F

# 配置
max_epoch = 10
batch_size = 100
hidden_size = 1000
lr = 0.001
num_classes = 47

# 数据
train_set = datasets.EFMNIST(train=True, augment=False)
test_set = datasets.EFMNIST(train=False, augment=False)
train_loader = DataLoader(train_set, batch_size)
test_loader = DataLoader(test_set, batch_size, shuffle=False)

# 模型 (注意 output size = 47)
model = MLP((hidden_size, num_classes), activation=F.sigmoid)
if cuda.gpu_enable:
    train_loader.to_gpu()
    test_loader.to_gpu()
    model.to_gpu()

optimizer = optimizers.AdamW(lr=lr, weight_decay=0.01).setup(model)

print("Hytorch EFMNIST Training (AdamW)...")
for epoch in range(max_epoch):
    start_time = time.time()
    sum_loss, sum_acc = 0, 0

    for x, t in train_loader:
        # 手动打平 (N, 1, 28, 28) -> (N, 784)
        x = x.reshape(x.shape[0], -1)

        y = model(x)
        loss = F.softmax_cross_entropy_simple(y, t)
        acc = F.accuracy(y, t)

        model.cleargrads()
        loss.backward()
        optimizer.update()

        sum_loss += float(loss.data) * len(t)
        sum_acc += float(acc.data) * len(t)

    print(
        f"Epoch {epoch + 1}: Loss={sum_loss / len(train_set):.4f}, Acc={sum_acc / len(train_set):.4f}, Time={time.time() - start_time:.2f}s")