import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([transforms.ToTensor()])
train_loader = torch.utils.data.DataLoader(datasets.MNIST('./data', train=True, download=True, transform=transform),
                                           batch_size=100, shuffle=True)
test_loader = torch.utils.data.DataLoader(datasets.MNIST('./data', train=False, transform=transform), batch_size=100)


class TorchCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1, 1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 256)
        self.fc2 = nn.Linear(256, 10)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


model = TorchCNN().to(device)
optimizer = optim.AdamW(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

print(f"PyTorch CNN (MNIST) Start... Device={device}")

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
        f"Epoch {epoch + 1}: Train Loss={total_loss / 60000:.4f}, Train Acc={correct / 60000:.4f}, Test Acc={val_correct / 10000:.4f}, Time={train_time:.2f}s")