import hytorch
import hytorch.cuda as cuda
from hytorch import datasets, optimizers
from hytorch import DataLoader
from hytorch.models import MLP
import hytorch.functions as F
import time
import matplotlib.pyplot as plt

# ---------------- 参数 ----------------
max_epoch = 10
batch_size = 100
hidden_size = 1000
lr = 0.1

def run_experiment(augment=False):
    # 数据集
    train_set = datasets.MNIST(train=True,  augment=augment)
    test_set  = datasets.MNIST(train=False, augment=False)  # 测试集固定
    train_loader = DataLoader(train_set, batch_size)
    test_loader  = DataLoader(test_set, batch_size, shuffle=False)

    # 🔥 如果有 GPU，就把 loader 和 model 都迁过去
    model = MLP((hidden_size, 10))
    if cuda.gpu_enable:
        train_loader.to_gpu()
        test_loader.to_gpu()
        model.to_gpu()

    optimizer = optimizers.MomentumSGD(lr=lr).setup(model)

    train_losses, train_accs, test_losses, test_accs = [], [], [], []

    for epoch in range(max_epoch):
        sum_loss, sum_acc = 0, 0
        start = time.time()

        # ---- Train ----
        for x, t in train_loader:
            y = model(x)
            loss = F.softmax_cross_entropy_simple(y, t)
            acc  = F.accuracy(y, t)

            model.cleargrads()
            loss.backward()
            optimizer.update()

            sum_loss += float(loss.data) * len(t)
            sum_acc  += float(acc.data) * len(t)

        train_loss = sum_loss / len(train_set)
        train_acc  = sum_acc  / len(train_set)
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # ---- Test ----
        sum_loss, sum_acc = 0, 0
        with hytorch.no_grad():
            for x, t in test_loader:
                y = model(x)
                loss = F.softmax_cross_entropy_simple(y, t)
                acc  = F.accuracy(y, t)
                sum_loss += float(loss.data) * len(t)
                sum_acc  += float(acc.data) * len(t)

        test_loss = sum_loss / len(test_set)
        test_acc  = sum_acc  / len(test_set)
        test_losses.append(test_loss)
        test_accs.append(test_acc)

        elapsed = time.time() - start
        print(f"[augment={augment}] epoch:{epoch+1}, "
              f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
              f"test_loss={test_loss:.4f}, test_acc={test_acc:.4f}, "
              f"time={elapsed:.2f}s")

    return train_losses, train_accs, test_losses, test_accs

# ---------------- 跑两组实验 ----------------
print("Running without augmentation...")
loss_noaug, acc_noaug, val_loss_noaug, val_acc_noaug = run_experiment(augment=False)

print("\nRunning with augmentation...")
loss_aug, acc_aug, val_loss_aug, val_acc_aug = run_experiment(augment=True)

# ---------------- 可视化对比 ----------------
epochs = range(1, max_epoch+1)
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(epochs, loss_noaug, "r-", label="train no-aug")
plt.plot(epochs, val_loss_noaug, "r--", label="test no-aug")
plt.plot(epochs, loss_aug, "b-", label="train aug")
plt.plot(epochs, val_loss_aug, "b--", label="test aug")
plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.title("Loss curve")

plt.subplot(1,2,2)
plt.plot(epochs, acc_noaug, "r-", label="train no-aug")
plt.plot(epochs, val_acc_noaug, "r--", label="test no-aug")
plt.plot(epochs, acc_aug, "b-", label="train aug")
plt.plot(epochs, val_acc_aug, "b--", label="test aug")
plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.legend(); plt.title("Accuracy curve")

plt.tight_layout()
plt.show()
