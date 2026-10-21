# transformer_test/encoder_block_test.py
import numpy as np
from hytorch import Variable
from project_hytorch_gpu.transformer_test.hytorch.transformer.encoder_block import TransformerEncoderBlock

def test_encoder_block_forward_shape():
    np.random.seed(0)
    N, T, D = 2, 5, 32
    H = 4
    Dff = 64

    x = Variable(np.random.randn(N, T, D).astype(np.float32))
    block = TransformerEncoderBlock(d_model=D, num_heads=H, d_ff=Dff, dropout=0.0)

    y = block(x)
    assert y.shape == (N, T, D), f"Expected {(N,T,D)} got {y.shape}"
    print("✓ encoder block forward shape ok")

if __name__ == "__main__":
    test_encoder_block_forward_shape()
