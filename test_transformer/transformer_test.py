import numpy as np
from hytorch import Variable
import hytorch.functions as F
from project_hytorch_gpu.transformer_test.hytorch.transformer.transformer import Transformer
from project_hytorch_gpu.transformer_test.hytorch.transformer.masks import causal_mask

def test_transformer_forward_backward():
    np.random.seed(0)
    N, Ts, Tt, D = 2, 5, 4, 32
    H, Dff = 4, 64

    model = Transformer(num_enc_layers=2, num_dec_layers=2, d_model=D, num_heads=H, d_ff=Dff, dropout=0.0)

    src = Variable(np.random.randn(N, Ts, D).astype(np.float32))
    tgt = Variable(np.random.randn(N, Tt, D).astype(np.float32))

    tgt_mask = causal_mask(Tt).astype(np.float32)
    cross_mask = np.zeros((N, 1, 1, Ts), dtype=np.float32)

    out = model(src, tgt, src_mask=None, tgt_mask=tgt_mask, cross_mask=cross_mask)
    assert out.shape == (N, Tt, D)

    loss = F.sum(out)
    model.cleargrads()
    src.cleargrad()
    tgt.cleargrad()
    loss.backward()

    assert src.grad is not None and tgt.grad is not None
    print("✓ transformer forward/backward ok")

if __name__ == "__main__":
    test_transformer_forward_backward()
