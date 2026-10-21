import numpy as np
from hytorch import Variable
from project_hytorch_gpu.transformer_test.hytorch.transformer.encoder_block import TransformerEncoderBlock


def test_encoder_block_mask_forward():
    np.random.seed(0)

    N, T, D = 2, 5, 32
    H = 4
    Dff = 64

    x = Variable(np.random.randn(N, T, D).astype(np.float32))
    block = TransformerEncoderBlock(d_model=D, num_heads=H, d_ff=Dff, dropout=0.0)

    # causal mask: (1,1,T,T)
    mask = np.triu(np.ones((T, T), dtype=np.float32), k=1) * (-1e9)
    mask = mask[None, None, :, :]

    y = block(x, mask=mask)
    assert y.shape == (N, T, D)
    print("✓ encoder block mask forward ok")


if __name__ == "__main__":
    test_encoder_block_mask_forward()
