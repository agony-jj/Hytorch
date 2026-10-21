import numpy as np
from hytorch import Variable
import hytorch.functions as F
from project_hytorch_gpu.transformer_test.hytorch.transformer.decoder_block import TransformerDecoderBlock
from project_hytorch_gpu.transformer_test.hytorch.transformer.masks import causal_mask

def test_decoder_block_backward():
    np.random.seed(0)
    N, Tq, Tk, D = 2, 3, 4, 16
    H, Dff = 4, 32

    x = Variable(np.random.randn(N, Tq, D).astype(np.float32))
    enc = Variable(np.random.randn(N, Tk, D).astype(np.float32))

    blk = TransformerDecoderBlock(d_model=D, num_heads=H, d_ff=Dff, dropout=0.0)

    self_mask = causal_mask(Tq).astype(np.float32)
    cross_mask = np.zeros((N, 1, 1, Tk), dtype=np.float32)

    y = blk(x, enc, self_mask=self_mask, cross_mask=cross_mask)
    loss = F.sum(y)

    blk.cleargrads()
    x.cleargrad()
    enc.cleargrad()
    loss.backward()

    assert x.grad is not None, "x.grad is None"
    assert enc.grad is not None, "enc.grad is None"

    has_grad = False
    for p in blk.params():
        if p.grad is not None:
            has_grad = True
            break
    assert has_grad, "No parameter has grad"

    print("✓ decoder block backward ok")

if __name__ == "__main__":
    test_decoder_block_backward()
