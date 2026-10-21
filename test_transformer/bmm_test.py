import numpy as np
import hytorch.functions as F
from hytorch import Variable

def test_bmm_shape():
    B, M, K, N = 8, 5, 4, 7
    x = Variable(np.random.randn(B, M, K).astype(np.float32))
    w = Variable(np.random.randn(B, K, N).astype(np.float32))
    y = F.bmm(x, w)
    assert y.shape == (B, M, N)

if __name__ == "__main__":
    test_bmm_shape()
    print("✓ bmm shape ok")
