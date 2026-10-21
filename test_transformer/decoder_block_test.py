import numpy as np
from hytorch import Variable
from project_hytorch_gpu.transformer_test.hytorch.transformer.decoder_block import TransformerDecoderBlock
from project_hytorch_gpu.transformer_test.hytorch.transformer.masks import causal_mask

def test_decoder_block_forward_shape():
    np.random.seed(0)
    N, Tq, Tk, D = 2, 4, 5, 32
    H, Dff = 4, 64

    x = Variable(np.random.randn(N, Tq, D).astype(np.float32))
    enc = Variable(np.random.randn(N, Tk, D).astype(np.float32))

    blk = TransformerDecoderBlock(d_model=D, num_heads=H, d_ff=Dff, dropout=0.0)

    self_mask = causal_mask(Tq).astype(np.float32)          # (1,1,Tq,Tq)
    cross_mask = np.zeros((N, 1, 1, Tk), dtype=np.float32)  # broadcast to (N,H,Tq,Tk)

    y = blk(x, enc, self_mask=self_mask, cross_mask=cross_mask)
    assert y.shape == (N, Tq, D)
    print("✓ decoder block forward shape ok")

if __name__ == "__main__":
    test_decoder_block_forward_shape()
