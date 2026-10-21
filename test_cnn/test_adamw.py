import time
import hytorch
from hytorch import datasets, optimizers, DataLoader
import hytorch.functions as F
import hytorch.layers as L
from hytorch import Layer
from hytorch.models import Sequential


# =========================
# 模型：Sequential + LayerNorm
# =========================
class MLP_LN(Layer):
    def __init__(self, hidden_size=1000, out_size=10):
        super().__init__()
        self.net = Sequential(
            L.Linear(in_size=784, out_size=hidden_size),
            L.LayerNorm(hidden_size),
            F.ReLU(),
            L.Linear(in_size=hidden_size, out_size=out_size),
        )

    def forward(self, x):
        return self.net(x)


# =========================
# 训练配置
# =========================
max_epoch = 10
batch_size = 100
hidden_size = 1000

# MomentumSGD 用较大学习率
lr_sgd = 0.1

# AdamW 用较小学习率（经验标准）
lr_adamw = 1e-3
weight_decay = 1e-2


# =========================
# 数据
# =========================
train_set = datasets.MNIST(train=True)
test_set  = datasets.MNIST(train=False)

train_loader = DataLoader(train_set, batch_size, shuffle=True)
test_loader  = DataLoader(test_set, batch_size, shuffle=False)


# =========================
# 选择优化器（只改这里）
# =========================
model = MLP_LN(hidden_size, 10)

optimizer = optimizers.AdamW(          # <<< 改为 AdamW
    lr=lr_adamw,
    weight_decay=weight_decay
).setup(model)


# =========================
# 训练 & 测试
# =========================
for epoch in range(max_epoch):

    sum_loss, sum_acc = 0.0, 0.0
    start = time.time()

    # -------- train --------
    for x, t in train_loader:
        y = model(x)
        loss = F.softmax_cross_entropy_simple(y, t)
        acc = F.accuracy(y, t)

        model.cleargrads()
        loss.backward()
        optimizer.update()

        sum_loss += float(loss.data) * len(t)
        sum_acc  += float(acc.data)  * len(t)

    print(
        f"[Epoch {epoch+1}] "
        f"train loss={sum_loss/len(train_set):.4f}, "
        f"acc={sum_acc/len(train_set):.4f}, "
        f"time={time.time()-start:.2f}s"
    )

    # -------- test --------
    sum_loss, sum_acc = 0.0, 0.0
    with hytorch.no_grad():
        for x, t in test_loader:
            y = model(x)
            loss = F.softmax_cross_entropy_simple(y, t)
            acc = F.accuracy(y, t)

            sum_loss += float(loss.data) * len(t)
            sum_acc  += float(acc.data)  * len(t)

    print(
        f"           "
        f"test  loss={sum_loss/len(test_set):.4f}, "
        f"acc={sum_acc/len(test_set):.4f}"
    )
