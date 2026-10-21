import numpy as np
from project_hytorch_gpu.transformer_test.hytorch.transformer.attention import MultiHeadAttention
from hytorch import Variable

def test_mha_forward_shape():
    N, T, D = 2, 5, 32
    x = Variable(np.random.randn(N, T, D).astype(np.float32))
    mha = MultiHeadAttention(d_model=D, num_heads=4, dropout=0.0)
    y = mha(x)
    assert y.shape == (N, T, D)

if __name__ == "__main__":
    test_mha_forward_shape()
    print("✓ mha forward shape ok")
