import numpy as np
from hytorch import Variable
import hytorch.functions as F
from project_hytorch_gpu.transformer_test.hytorch.transformer.attention import MultiHeadAttention
from hytorch.utils import gradient_check

def test_mha_cross_grad():
    np.random.seed(0)

    N, Tq, Tk, D, H = 1, 2, 3, 8, 2

    mha = MultiHeadAttention(d_model=D, num_heads=H, dropout=0.0)
    mha.to_cpu()

    q = Variable(np.random.randn(N, Tq, D).astype(np.float64))
    k = Variable(np.random.randn(N, Tk, D).astype(np.float64))
    v = Variable(np.random.randn(N, Tk, D).astype(np.float64))

    # 对 q 做 gradcheck
    def fq(q):
        y = mha(q, k, v)
        return F.sum(y)

    ok1 = gradient_check(fq, q, rtol=1e-3, atol=1e-4)
    assert ok1, "Cross-attn gradcheck failed w.r.t q"

    # 对 k 做 gradcheck
    def fk(k):
        y = mha(q, k, v)
        return F.sum(y)

    ok2 = gradient_check(fk, k, rtol=1e-3, atol=1e-4)
    assert ok2, "Cross-attn gradcheck failed w.r.t k"

    # 对 v 做 gradcheck
    def fv(v):
        y = mha(q, k, v)
        return F.sum(y)

    ok3 = gradient_check(fv, v, rtol=1e-3, atol=1e-4)
    assert ok3, "Cross-attn gradcheck failed w.r.t v"

    print("✓ mha cross-attention gradient check ok")

if __name__ == "__main__":
    test_mha_cross_grad()
