import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np
import gzip
import os
import time


# 自定义 Dataset (无需下载)
class LocalEMNIST(Dataset):
    def __init__(self, root, train=True, transform=None):
        self.root = root
        self.train = train
        self.transform = transform

        if self.train:
            img_file = 'emnist-balanced-train-images-idx3-ubyte.gz'
            lbl_file = 'emnist-balanced-train-labels-idx1-ubyte.gz'
        else:
            img_file = 'emnist-balanced-test-images-idx3-ubyte.gz'
            lbl_file = 'emnist-balanced-test-labels-idx1-ubyte.gz'

        self.img_path = os.path.join(root, 'EMNIST', 'raw', img_file)
        self.lbl_path = os.path.join(root, 'EMNIST', 'raw', lbl_file)

        self.data = self._load_data(self.img_path)
        self.targets = self._load_label(self.lbl_path)

    def _load_data(self, filepath):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"找不到文件: {filepath}")
        with gzip.open(filepath, 'rb') as f:
            data = np.frombuffer(f.read(), np.uint8, offset=16)
        data = data.reshape(-1, 28, 28)
        data = np.transpose(data, (0, 2, 1))
        return data

    def _load_label(self, filepath):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"找不到文件: {filepath}")
        with gzip.open(filepath, 'rb') as f:
            labels = np.frombuffer(f.read(), np.uint8, offset=8)
        return torch.from_numpy(labels.copy()).long()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        img, target = self.data[index], self.targets[index]
        img = torch.from_numpy(img.copy()).float() / 255.0
        img = img.unsqueeze(0)
        if self.transform is not None:
            img = self.transform(img)
        return img, target


# 指向包含 EMNIST 文件夹的目录
path_for_pytorch = "/root/autodl-tmp/hytorch_gpu_transformer/data"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
transform = transforms.Normalize((0.286,), (0.353,))

train_set = LocalEMNIST(root=path_for_pytorch, train=True, transform=transform)
test_set = LocalEMNIST(root=path_for_pytorch, train=False, transform=transform)
train_loader = DataLoader(train_set, batch_size=100, shuffle=True)
test_loader = DataLoader(test_set, batch_size=100, shuffle=False)


class TorchCNN_EFMNIST(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1, 1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 256)
        self.fc2 = nn.Linear(256, 47)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


model = TorchCNN_EFMNIST().to(device)
optimizer = optim.AdamW(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

print(f"PyTorch EFMNIST Training Start... Device={device}")

for epoch in range(5):
    # ✅ Train Mode
    model.train()
    start = time.time()
    correct = 0
    total_loss = 0

    for x, t in train_loader:
        x, t = x.to(device), t.to(device)
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, t)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        correct += (output.argmax(1) == t).sum().item()

    train_time = time.time() - start

    # ✅ Eval Mode
    model.eval()
    val_correct = 0
    with torch.no_grad():
        for x, t in test_loader:
            x, t = x.to(device), t.to(device)
            val_correct += (model(x).argmax(1) == t).sum().item()

    print(
        f"Epoch {epoch + 1}: Train Loss={total_loss / len(train_set):.4f}, Train Acc={correct / len(train_set):.4f}, Test Acc={val_correct / len(test_set):.4f}, Time={train_time:.2f}s")