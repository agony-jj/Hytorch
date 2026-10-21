import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import time

# 1. 配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 100
hidden_size = 1000
lr = 0.001

# 2. 数据准备 (对齐 hytorch 的预处理)
transform = transforms.Compose([
    transforms.ToTensor(),
    # hytorch Normalize(0, 255) 实际上就是除以255，ToTensor已经做了
    # 这里不做额外 normalize 保持一致，或者做 (0.5,) 取决于你 hytorch 具体实现，通常 ToTensor 足够
])
train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
test_dataset = datasets.MNIST(root='./data', train=False, transform=transform, download=True)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


# 3. 模型 (MLP + Sigmoid)
class TorchMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(784, hidden_size)
        self.act = nn.Sigmoid()
        self.fc2 = nn.Linear(hidden_size, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.act(self.fc1(x))
        return self.fc2(x)


model = TorchMLP().to(device)
optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
criterion = nn.CrossEntropyLoss()

print(f"PyTorch MNIST Training (AdamW)... Device={device}")
for epoch in range(10):
    model.train()
    start_time = time.time()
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

    avg_loss = total_loss / len(train_dataset)
    avg_acc = correct / len(train_dataset)
    elapsed = time.time() - start_time
    print(f"Epoch {epoch + 1}: Loss={avg_loss:.4f}, Acc={avg_acc:.4f}, Time={elapsed:.2f}s")