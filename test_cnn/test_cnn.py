# [file name]: iris_cnn.py
# [file content begin]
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


class IrisDataset(Dataset):
    def __init__(self, train=True, transform=None, target_transform=None, test_ratio=0.2, random_state=42):
        self.test_ratio = test_ratio
        self.random_state = random_state
        super().__init__(train, transform, target_transform)

    def prepare(self):
        # 加载鸢尾花数据集
        iris = load_iris()
        X = iris.data.astype(np.float32)  # 4个特征
        y = iris.target.astype(np.int32)  # 3个类别

        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_ratio, random_state=self.random_state, stratify=y
        )

        # 标准化特征
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train).astype(np.float32)
        X_test = scaler.transform(X_test).astype(np.float32)

        # 将1D特征转换为2D格式，适应CNN输入 (batch_size, channels, height, width)
        # 将4个特征reshape为(1, 2, 2)，模拟图像通道
        X_train = X_train.reshape(-1, 1, 2, 2)
        X_test = X_test.reshape(-1, 1, 2, 2)

        if self.train:
            self.data, self.label = X_train, y_train
        else:
            self.data, self.label = X_test, y_test


class IrisCNN(Model):
    def __init__(self):
        super().__init__()
        # 由于输入很小(1x2x2)，我们使用简单的CNN结构
        self.conv1 = L.Conv2d(8, kernel_size=(1, 1), stride=1, pad=0)  # 输出: (8, 2, 2)
        self.conv2 = L.Conv2d(16, kernel_size=(1, 1), stride=1, pad=0)  # 输出: (16, 2, 2)
        self.fc1 = L.Linear(32)
        self.fc2 = L.Linear(3)  # 3个输出类别

    def forward(self, x):
        # 卷积层 + 激活函数
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))

        # 展平
        x = F.reshape(x, (x.shape[0], -1))

        # 全连接层
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# 或者使用Sequential模型定义更简洁的结构
class IrisCNNSequential(Model):
    def __init__(self):
        super().__init__()
        self.layers = Sequential(
            L.Conv2d(8, kernel_size=(1, 1), stride=1, pad=0),
            F.relu,
            L.Conv2d(16, kernel_size=(1, 1), stride=1, pad=0),
            F.relu,
            # 展平层
            lambda x: F.reshape(x, (x.shape[0], -1)),
            L.Linear(32),
            F.relu,
            L.Linear(3)
        )

    def forward(self, x):
        return self.layers(x)


def train_iris_cnn():
    # 设置超参数
    max_epoch = 100
    batch_size = 16
    learning_rate = 0.01

    # 加载数据
    train_dataset = IrisDataset(train=True)
    test_dataset = IrisDataset(train=False)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 创建模型
    model = IrisCNNSequential()
    optimizer = MomentumSGD(lr=learning_rate).setup(model)

    # 训练循环
    for epoch in range(max_epoch):
        sum_loss = 0
        sum_acc = 0

        # 训练阶段
        for x, t in train_dataloader:
            y = model(x)
            loss = F.softmax_cross_entropy_simple(y, t)
            acc = F.accuracy(y, t)

            model.cleargrads()
            loss.backward()
            optimizer.update()

            sum_loss += float(loss.data) * len(t)
            sum_acc += float(acc.data) * len(t)

        # 计算平均损失和准确率
        avg_loss = sum_loss / len(train_dataset)
        avg_acc = sum_acc / len(train_dataset)

        # 每10个epoch打印一次结果
        if epoch % 10 == 0:
            print(f'epoch: {epoch}')
            print(f'train loss: {avg_loss:.4f}, accuracy: {avg_acc:.4f}')

            # 测试阶段
            test_acc = evaluate(model, test_dataloader)
            print(f'test accuracy: {test_acc:.4f}')
            print('---')


def evaluate(model, dataloader):
    """评估模型在给定数据加载器上的准确率"""
    model.train = False  # 设置为测试模式（影响dropout等）

    correct = 0
    total = 0

    with hytorch.no_grad():
        for x, t in dataloader:
            y = model(x)
            pred = y.data.argmax(axis=1)
            correct += (pred == t.data).sum()
            total += len(t)

    model.train = True  # 恢复训练模式
    return correct / total


if __name__ == '__main__':
    print("开始训练鸢尾花CNN分类器...")
    train_iris_cnn()
    print("训练完成!")
# [file content end]