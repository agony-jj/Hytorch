# iris_cnn_viz.py
import numpy as np
import hytorch
import hytorch.functions as F
import hytorch.layers as L
from hytorch import DataLoader, Model
from hytorch.models import Sequential
from hytorch.optimizers import MomentumSGD
from hytorch.datasets import Dataset
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib
from hytorch import cuda
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

# ---------- 数据集 ----------
class IrisDataset(Dataset):
    def __init__(self, train=True, transform=None, target_transform=None,
                 test_ratio=0.2, random_state=42):
        self.test_ratio = test_ratio
        self.random_state = random_state
        super().__init__(train, transform, target_transform)

    def prepare(self):
        iris = load_iris()
        X, y = iris.data.astype(np.float32), iris.target.astype(np.int32)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_ratio, random_state=self.random_state, stratify=y)
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train).astype(np.float32)
        X_test  = scaler.transform(X_test).astype(np.float32)
        X_train = X_train.reshape(-1, 1, 2, 2)
        X_test  = X_test.reshape(-1, 1, 2, 2)
        self.data, self.label = (X_train, y_train) if self.train else (X_test, y_test)

# ---------- 模型 ----------
class IrisCNNSequential(Model):
    def __init__(self):
        super().__init__()
        self.layers = Sequential(
            L.Conv2d(8,  kernel_size=(1, 1), stride=1, pad=0), F.relu,
            L.Conv2d(16, kernel_size=(1, 1), stride=1, pad=0), F.relu,
            lambda x: F.reshape(x, (x.shape[0], -1)),
            L.Linear(32), F.relu,
            L.Linear(3)
        )

    def forward(self, x):
        return self.layers(x)

# ---------- 评估 ----------
def evaluate(model, loader):
    model.train = False
    correct = total = 0
    with hytorch.no_grad():
        for x, t in loader:
            y = model(x)
            pred = y.data.argmax(axis=1)
            correct += (pred == t.data).sum()
            total += len(t)
    model.train = True
    return correct / total

# ---------- 采集权重 & 梯度 ----------
def collect_params(model):
    weights, grads = [], []
    for p in model.params():
        weights.append(cuda.as_numpy(p.data).flatten())
        grads.append(cuda.as_numpy(p.grad.data).flatten() if p.grad is not None else np.zeros_like(p.data).flatten())
    return np.concatenate(weights), np.concatenate(grads)

# ---------- 训练 + 可视化 ----------
def train_iris_cnn():
    max_epoch = 1000
    batch_size = 16
    lr = 0.01

    train_set = IrisDataset(train=True)
    test_set  = IrisDataset(train=False)
    train_loader = DataLoader(train_set, batch_size, shuffle=True)
    test_loader  = DataLoader(test_set,  batch_size, shuffle=False)

    model = IrisCNNSequential()
    optimizer = MomentumSGD(lr=lr).setup(model)

    # ---- 画布布局 ----
    plt.ion()
    fig = plt.figure(figsize=(12, 8))
    ax_curves = plt.subplot(2, 3, (1, 2))
    ax_whist  = plt.subplot(2, 3, 3)
    ax_ghist  = plt.subplot(2, 3, 6)
    ax_kernel = plt.subplot(2, 3, 4)
    fig.tight_layout()

    # 曲线初始化
    ax_curves.set_title('Loss / Accuracy'); ax_curves.grid(True)
    lines_loss, = ax_curves.plot([], [], label='train loss', color='red')
    lines_acc,  = ax_curves.plot([], [], label='train acc', color='blue')
    lines_test, = ax_curves.plot([], [], label='test acc',  color='green', marker='o')
    ax_curves.legend()
    epochs, losses, accs, test_accs = [], [], [], []

    for epoch in range(max_epoch):
        sum_loss = sum_acc = 0
        for x, t in train_loader:
            y = model(x)
            loss = F.softmax_cross_entropy_simple(y, t)
            acc  = F.accuracy(y, t)
            model.cleargrads()
            loss.backward()
            optimizer.update()
            sum_loss += float(loss.data) * len(t)
            sum_acc  += float(acc.data)  * len(t)

        avg_loss = sum_loss / len(train_set)
        avg_acc  = sum_acc  / len(train_set)

        # 每 10 epoch 更新可视化
        if epoch % 10 == 0:
            test_acc = evaluate(model, test_loader)
            epochs.append(epoch); losses.append(avg_loss); accs.append(avg_acc); test_accs.append(test_acc)
            print(f'epoch {epoch:03d}  loss {avg_loss:.4f}  '
                  f'train acc {avg_acc:.4f}  test acc {test_acc:.4f}')

            # 1. 曲线
            lines_loss.set_data(epochs, losses)
            lines_acc.set_data(epochs, accs)
            lines_test.set_data(epochs, test_accs)
            ax_curves.relim(); ax_curves.autoscale_view()

            # 2. 权重 & 梯度分布
            w_all, g_all = collect_params(model)
            ax_whist.cla(); ax_ghist.cla()
            ax_whist.hist(w_all, bins=50, color='tab:blue', alpha=0.7)
            ax_whist.set_title('Weight distrib')
            ax_ghist.hist(g_all, bins=50, color='tab:red', alpha=0.7)
            ax_ghist.set_title('Gradient distrib')

            # 3. 第一层卷积核热图 (8 个 1×1 核 → 2×4 网格)
            # ... (在训练循环的 if epoch % 10 == 0: 块内部) ...

            # 3. 第一层卷积核可视化优化
            conv1_w = cuda.as_numpy(model.layers[0].W.data)  # Shape: (8,1,1,1)
            conv1_w = conv1_w.flatten()  # Shape: (8,)

            # 排列成 2行4列 的网格
            grid_h, grid_w = 2, 4
            kernel_img = conv1_w.reshape(grid_h, grid_w)

            ax_kernel.cla()

            # 修改1: aspect='equal' 保证显示为正方形，而不是长条
            im = ax_kernel.imshow(kernel_img, cmap='viridis', aspect='equal')

            # 修改2: 在方块中心添加具体的数值文本
            for i in range(grid_h):
                for j in range(grid_w):
                    val = kernel_img[i, j]
                    # 根据数值深浅自动调整文字颜色（深色背景用白字，浅色背景用黑字）
                    text_color = "white" if abs(val) > np.max(np.abs(kernel_img)) * 0.5 else "black"
                    ax_kernel.text(j, i, f"{val:.2f}", ha="center", va="center",
                                   color=text_color, fontsize=10, fontweight='bold')

            ax_kernel.set_title(f'Conv1 Weights (8x 1x1 kernels)')
            # 隐藏坐标轴刻度，看起来更整洁
            ax_kernel.set_xticks([])
            ax_kernel.set_yticks([])

            plt.pause(0.01)

    plt.ioff()
    plt.show()

# ---------- 入口 ----------
if __name__ == '__main__':
    print("开始训练鸢尾花 CNN（带权重/梯度/热图可视化）…")
    train_iris_cnn()
    print("训练完成！")