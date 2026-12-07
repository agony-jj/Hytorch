"""PyTorch mirror of the repository's ResNet-50, including its pooling and stride placement."""
import cupy as cp
import torch
from torch import nn
import torch.nn.functional as F

from hytorch import Variable


class Block(nn.Module):
    def __init__(self, source):
        super().__init__()
        for name in sorted(source._params):
            layer = getattr(source, name)
            if name.startswith("conv"):
                out_ch, in_ch, kh, kw = layer.W.data.shape
                self.add_module(name, nn.Conv2d(in_ch, out_ch, (kh, kw), layer.stride,
                                                 layer.pad, bias=layer.b is not None))
            else:
                self.add_module(name, nn.BatchNorm2d(layer.gamma.data.size, eps=2e-5, momentum=0.1))

    def forward(self, x):
        residual = self.bn4(self.conv4(x)) if hasattr(self, "conv4") else x
        y = F.relu(self.bn1(self.conv1(x)))
        y = F.relu(self.bn2(self.conv2(y)))
        return F.relu(self.bn3(self.conv3(y)) + residual)


class Mirror(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64, eps=2e-5, momentum=0.1)
        for name in ("res2", "res3", "res4", "res5"):
            stage = getattr(source, name)
            blocks = nn.Sequential()
            for key in stage._forward:
                blocks.add_module(key, Block(getattr(stage, key)))
            self.add_module(name, blocks)
        self.fc6 = nn.Linear(2048, 1)
        dtype = torch.float64 if source.fc6.W.data.dtype == cp.float64 else torch.float32
        self.to(device="cuda", dtype=dtype)
        state = {}
        source._flatten_params(state)
        self.pairs = []
        fields = {"W": "weight", "b": "bias", "gamma": "weight", "beta": "bias",
                  "avg_mean": "running_mean", "avg_var": "running_var"}
        for key, param in sorted(state.items()):
            path, field = key.rsplit("/", 1)
            target = getattr(self.get_submodule(path.replace("/", ".")), fields[field])
            view = target.T if key == "fc6/W" else target
            with torch.no_grad():
                view.copy_(torch.from_dlpack(param.data))
            self.pairs.append((key, param, target))

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 3, 2)
        x = self.res5(self.res4(self.res3(self.res2(x))))
        return self.fc6(x.mean(dim=(2, 3)))


def setup():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TorchSteering:
    def __init__(self, model, lr):
        setup()
        self.net = Mirror(model)
        self.optimizer = torch.optim.SGD(self.net.parameters(), lr=lr, foreach=False)

    def params(self):
        for _, _, p in self.net.pairs:
            v = Variable(cp.from_dlpack(p.detach()))
            if p.grad is not None:
                v.grad = Variable(cp.from_dlpack(p.grad))
            yield v

    @torch.no_grad()
    def __call__(self, x):
        self.net.eval()
        return Variable(cp.from_dlpack(self.net(torch.from_dlpack(x.data))))

    def step(self, x, t, events=None):
        self.net.train()
        self.optimizer.zero_grad(set_to_none=True)
        x = torch.from_dlpack(x)
        target = torch.from_dlpack(t).requires_grad_()
        y = self.net(x)
        loss = F.mse_loss(y, target)
        if events:
            events[1].record()
        loss.backward()
        if events:
            events[2].record()
        self.optimizer.step()
        if events:
            events[3].record()
        return Variable(cp.from_dlpack(y.detach())), Variable(cp.from_dlpack(loss.detach()))
