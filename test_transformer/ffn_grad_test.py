# transformer_test/ffn_grad_test.py
import numpy as np
from hytorch import Variable
from hytorch.utils import gradient_check
from project_hytorch_gpu.transformer_test.hytorch.transformer.feedforward import PositionwiseFeedForward


def test_ffn_gradcheck():
    np.random.seed(0)

    # 小尺寸做数值梯度
    N, T, D = 1, 2, 6
    Dff = 10

    ffn = PositionwiseFeedForward(d_model=D, d_ff=Dff, dropout=0.0)
    x = Variable(np.random.randn(N, T, D).astype(np.float64))

    def f(x):
        return ffn(x)

    ok = gradient_check(f, x, rtol=1e-3, atol=1e-4)
    assert ok, "FFN gradient_check failed"
    print("✓ ffn gradient check ok")


if __name__ == "__main__":
    test_ffn_gradcheck()
