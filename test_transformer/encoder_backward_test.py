import numpy as np
from hytorch import Variable
import hytorch.functions as F
from project_hytorch_gpu.transformer_test.hytorch.transformer.encoder import TransformerEncoder


def test_encoder_backward():
    np.random.seed(0)
    N, T, D = 2, 5, 16
    H = 4
    Dff = 32
    L = 2

    x = Variable(np.random.randn(N, T, D).astype(np.float32))
    enc = TransformerEncoder(num_layers=L, d_model=D, num_heads=H, d_ff=Dff, dropout=0.0, final_norm=True)

    y = enc(x)
    loss = F.sum(y)

    enc.cleargrads()
    x.cleargrad()
    loss.backward()

    assert x.grad is not None, "x.grad is None"

    has_grad = False
    for p in enc.params():
        if p.grad is not None:
            has_grad = True
            break
    assert has_grad, "No parameter has grad"

    print("✓ encoder backward ok")


if __name__ == "__main__":
    test_encoder_backward()
