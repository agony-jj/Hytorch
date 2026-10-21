import numpy as np
from hytorch import Variable
import hytorch.functions as F
from project_hytorch_gpu.transformer_test.hytorch.transformer.attention import MultiHeadAttention
from hytorch.utils import gradient_check


def test_mha_self_grad():
    np.random.seed(0)

    # 极小尺寸（数值梯度更稳）
    N, T, D, H = 1, 3, 8, 2

    # dropout 必须关
    mha = MultiHeadAttention(d_model=D, num_heads=H, dropout=0.0)

    # 建议 gradcheck 用 CPU + float64
    mha.to_cpu()
    x = Variable(np.random.randn(N, T, D).astype(np.float64))

    def f(x):
        y = mha(x)      # self-attn
        return F.sum(y) # 变标量

    ok = gradient_check(f, x, rtol=1e-3, atol=1e-4)
    assert ok, "MHA self-attention gradient_check failed"

    print("✓ mha self-attention gradient check ok")

if __name__ == "__main__":
    test_mha_self_grad()
