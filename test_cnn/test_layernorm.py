import numpy as np
import hytorch
import hytorch.functions as F
from hytorch import layers as L

x = hytorch.Variable(np.random.randn(4, 10).astype(np.float32))
ln = L.LayerNorm(10)
y = ln(x)
loss = F.sum(y)
loss.backward()

print("y.shape:", y.shape)
print("gamma.grad shape:", ln.gamma.grad.shape)
print("beta.grad shape:", ln.beta.grad.shape)
