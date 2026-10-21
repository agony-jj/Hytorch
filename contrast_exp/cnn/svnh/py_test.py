import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import time

svhn_path = "/root/autodl-tmp/hytorch_gpu_transformer/data/SVHN"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970))
])

train_set = datasets.SVHN(root=svhn_path, split='train', download=True, transform=transform)
test_set = datasets.SVHN(root=svhn_path, split='test', download=True, transform=transform)
train_loader = torch.utils.data.DataLoader(train_set, batch_size=100, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_set, batch_size=100, shuffle=False)


class TorchCNN_SVHN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, 1, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1, 1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, 10)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


model = TorchCNN_SVHN().to(device)
optimizer = optim.AdamW(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

print(f"PyTorch SVHN Training Start... Device={device}")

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