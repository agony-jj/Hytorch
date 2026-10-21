# transformer_test/ffn_test.py
import numpy as np
from hytorch import Variable
from project_hytorch_gpu.transformer_test.hytorch.transformer.feedforward import PositionwiseFeedForward


def test_ffn_forward_shape():
    np.random.seed(0)
    N, T, D = 2, 5, 32
    Dff = 64

    x = Variable(np.random.randn(N, T, D).astype(np.float32))
    ffn = PositionwiseFeedForward(d_model=D, d_ff=Dff, dropout=0.0)

    y = ffn(x)
    assert y.shape == (N, T, D), f"Expected {(N,T,D)}, got {y.shape}"
    print("✓ ffn forward shape ok")


if __name__ == "__main__":
    test_ffn_forward_shape()
