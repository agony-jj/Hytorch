import time
import os, sys
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

import hytorch
import hytorch.cuda as cuda
import hytorch.functions as F
from hytorch import datasets
from hytorch import optimizers
from hytorch import DataLoader
from hytorch.models import MLP

# 确保能 import 到 visualizer.py
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.append(HERE)
# ✅ 改：引入 RealtimeVisualizer；后面画混淆矩阵时临时用下 TrainVisualizer 的工具函数
from hytorch.visualizer import RealtimeVisualizer, TrainVisualizer



# ----------------- 配置 ----------------- #
max_epoch = 10
batch_size = 100
hidden = (1000, 10)
cuda.gpu_enable = True
use_gpu = cuda.gpu_enable
lr = 0.1

# ----------------- 数据 ----------------- #
train_set = datasets.MNIST(train=True)
test_set  = datasets.MNIST(train=False)
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False)

# ----------------- 模型/优化器 ----------------- #
model = MLP(hidden)
optimizer = optimizers.MomentumSGD(lr=lr).setup(model)

if use_gpu:
    train_loader.to_gpu()
    test_loader.to_gpu()
    model.to_gpu()


def to_cpu(ndarray):
    return cuda.as_numpy(ndarray) if use_gpu else ndarray


# ----------------- 可视化（实时仪表盘） ----------------- #
# update_interval=1 表示每个 epoch 都刷新一页（想更平滑可改成 2/5/10）
viz = RealtimeVisualizer(max_epoch=max_epoch, update_interval=1)

# ----------------- 训练（每个 epoch 刷新仪表盘） ----------------- #
for epoch in range(1, max_epoch + 1):
    start = time.time()

    # ---- Train ----
    sum_loss, sum_acc, cnt = 0.0, 0.0, 0
    for x, t in train_loader:
        y = model(x)                                     # logits
        loss = F.softmax_cross_entropy_simple(y, t)
        acc = F.accuracy(y, t)

        model.cleargrads()
        loss.backward()
        optimizer.update()

        bs = len(t)
        sum_loss += float(loss.data) * bs
        sum_acc += float(acc.data) * bs
        cnt += bs

    train_loss = sum_loss / cnt
    train_acc = sum_acc / cnt

    # ---- Validation ----
    val_correct, val_total = 0, 0
    with hytorch.no_grad():
        for x, t in test_loader:
            logits = model(x)
            pred = to_cpu(logits.data).argmax(axis=1)
            val_correct += int((pred == to_cpu(t)).sum())
            val_total += len(t)
    val_acc = val_correct / val_total

    elapsed_time = time.time() - start
    print(f"epoch:{epoch:02d}, loss:{train_loss:.4f}, acc:{train_acc:.4f}, "
          f"val_acc:{val_acc:.4f}, time:{elapsed_time:.2f}s")

    # ✅ 关键：实时刷新一页上的曲线/分布
    viz.update(epoch, train_loss, train_acc, val_acc, model)

# 训练结束保留画面
viz.close()

# -----------------（可选）训练结束后：混淆矩阵 ----------------- #
# 这里借用 TrainVisualizer 的工具函数来计算&绘制混淆矩阵
_helper = TrainVisualizer()
y_true_all, y_pred_all = [], []
with hytorch.no_grad():
    for x, t in test_loader:
        logits = model(x)
        logits_np = to_cpu(logits.data)
        pred = np.argmax(logits_np, axis=1)
        y_pred_all.append(pred)
        y_true_all.append(to_cpu(t))
y_true_all = np.concatenate(y_true_all, axis=0)
y_pred_all = np.concatenate(y_pred_all, axis=0)
cm = _helper.confusion_matrix(y_true_all, y_pred_all, num_classes=10)
_helper.plot_confusion_matrix(cm, class_names=[str(i) for i in range(10)])
