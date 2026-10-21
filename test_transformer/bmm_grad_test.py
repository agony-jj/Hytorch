import numpy as np
from hytorch import Variable
import hytorch.functions as F
from hytorch.utils import gradient_check

def test_bmm_grad():
    np.random.seed(0)

    # 小尺寸
    B, M, K, N = 2, 3, 4, 5

    x = Variable(np.random.randn(B, M, K).astype(np.float64))
    w = Variable(np.random.randn(B, K, N).astype(np.float64))

    # 对 x 做梯度检查
    def fx(x):
        y = F.bmm(x, w)
        return F.sum(y)

    ok1 = gradient_check(fx, x, rtol=1e-3, atol=1e-4)
    assert ok1, "bmm gradcheck failed w.r.t x"

    # 对 w 做梯度检查
    def fw(w):
        y = F.bmm(x, w)
        return F.sum(y)

    ok2 = gradient_check(fw, w, rtol=1e-3, atol=1e-4)
    assert ok2, "bmm gradcheck failed w.r.t w"

    print("✓ bmm gradient check ok")

if __name__ == "__main__":
    test_bmm_grad()
