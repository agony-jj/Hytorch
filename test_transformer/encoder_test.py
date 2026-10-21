import numpy as np
from hytorch import Variable
from project_hytorch_gpu.transformer_test.hytorch.transformer.encoder import TransformerEncoder


def test_encoder_forward_shape():
    np.random.seed(0)
    N, T, D = 2, 6, 32
    H = 4
    Dff = 64
    L = 3

    x = Variable(np.random.randn(N, T, D).astype(np.float32))
    enc = TransformerEncoder(num_layers=L, d_model=D, num_heads=H, d_ff=Dff, dropout=0.0, final_norm=True)

    y = enc(x)
    assert y.shape == (N, T, D), f"Expected {(N,T,D)} got {y.shape}"
    print("✓ encoder forward shape ok")


if __name__ == "__main__":
    test_encoder_forward_shape()
