import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import time

# --- 1. 配置与设备 ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f" PyTorch is running on: {device}")

max_epoch = 20
batch_size = 100
lr = 0.0005

# --- 2. 数据准备 (对齐 Hytorch) ---
# Hytorch 的 SVHN 默认使用了这些均值和方差进行标准化
stats = ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970))
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(*stats)
])

# 路径指向同一位置
data_path = '/root/autodl-tmp/hytorch_gpu_transformer/data/SVHN'

# download=True: 如果文件已存在会自动校验，不会重复下载
train_set = datasets.SVHN(root=data_path, split='train', download=True, transform=transform)
test_set = datasets.SVHN(root=data_path, split='test', download=True, transform=transform)

train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_set, batch_size=batch_size, shuffle=False)


# --- 3. 模型定义 (RobustMLP) ---
class RobustTorchMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()

        # Layer 1: 3072 -> 1024
        self.fc1 = nn.Linear(3072, 1024)
        self.bn1 = nn.BatchNorm1d(1024)  # 对应 L.BatchNorm()

        # Layer 2: 1024 -> 512
        self.fc2 = nn.Linear(1024, 512)
        self.bn2 = nn.BatchNorm1d(512)  # 对应 L.BatchNorm()

        # Layer 3: 512 -> 10
        self.fc3 = nn.Linear(512, 10)

        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.flatten(x)

        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)

        x = self.fc3(x)
        return x


# --- 4. 初始化 ---
model = RobustTorchMLP().to(device)
# 使用 AdamW 对齐 hytorch
optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
criterion = nn.CrossEntropyLoss()

print(f"PyTorch SVHN Training ({max_epoch} epochs, log every 2)...")

# --- 5. 训练循环 ---
try:
    for epoch in range(max_epoch):
        # 开启训练模式 (启用 BN / Dropout)
        model.train()
        start_time = time.time()

        total_loss = 0
        correct = 0

        for x, t in train_loader:
            x, t = x.to(device), t.to(device)

            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, t)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x.size(0)
            correct += (output.argmax(1) == t).sum().item()

        avg_loss = total_loss / len(train_set)
        avg_acc = correct / len(train_set)
        epoch_time = time.time() - start_time

        # 每两轮输出一次
        if (epoch + 1) % 2 == 0:
            # 测试阶段 (Eval mode)
            model.eval()
            val_correct = 0
            with torch.no_grad():
                for x, t in test_loader:
                    x, t = x.to(device), t.to(device)
                    val_correct += (model(x).argmax(1) == t).sum().item()
            val_acc = val_correct / len(test_set)

            print(
                f"Epoch {epoch + 1}/{max_epoch}: Loss={avg_loss:.4f}, Train Acc={avg_acc:.4f}, Test Acc={val_acc:.4f}, Time={epoch_time:.2f}s")
        else:
            pass

except KeyboardInterrupt:
    print("Training interrupted.")