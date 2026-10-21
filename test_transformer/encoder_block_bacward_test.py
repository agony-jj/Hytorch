# transformer_test/encoder_block_backward_test.py
import numpy as np
from hytorch import Variable
import hytorch.functions as F
from project_hytorch_gpu.transformer_test.hytorch.transformer.encoder_block import TransformerEncoderBlock

def test_encoder_block_backward():
    np.random.seed(0)
    N, T, D = 2, 4, 16
    H = 4
    Dff = 32

    x = Variable(np.random.randn(N, T, D).astype(np.float32))
    block = TransformerEncoderBlock(d_model=D, num_heads=H, d_ff=Dff, dropout=0.0)

    y = block(x)
    loss = F.sum(y)          # 标量 loss
    block.cleargrads()
    x.cleargrad()

    loss.backward()

    # 1) 输入应有梯度
    assert x.grad is not None, "x.grad is None"

    # 2) block 参数应有梯度
    has_any_grad = False
    for p in block.params():
        if p.grad is not None:
            has_any_grad = True
            break
    assert has_any_grad, "No parameter got grad"

    print("✓ encoder block backward ok")

if __name__ == "__main__":
    test_encoder_block_backward()
