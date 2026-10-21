import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 对齐 hytorch EFMNIST 的预处理 (Mean=0.286, Std=0.353)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.286,), (0.353,))
])

# 必须指定 split='balanced' 以获得 47 类
train_set = datasets.EMNIST(root='./data', split='balanced', train=True, download=True, transform=transform)
train_loader = torch.utils.data.DataLoader(train_set, batch_size=100, shuffle=True)


class TorchMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(784, 1000)
        self.act = nn.Sigmoid()
        self.fc2 = nn.Linear(1000, 47)  # 47 Classes

    def forward(self, x):
        x = self.flatten(x)
        x = self.act(self.fc1(x))
        return self.fc2(x)


model = TorchMLP().to(device)
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
criterion = nn.CrossEntropyLoss()

print("PyTorch EMNIST(Balanced) Training (AdamW)...")
for epoch in range(10):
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
    print(
        f"Epoch {epoch + 1}: Loss={total_loss / len(train_set):.4f}, Acc={correct / len(train_set):.4f}, Time={time.time() - start:.2f}s")