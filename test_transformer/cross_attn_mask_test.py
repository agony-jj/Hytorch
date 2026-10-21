import numpy as np
from hytorch import Variable
from project_hytorch_gpu.transformer_test.hytorch.transformer.attention import MultiHeadAttention

def test_cross_attn_mask_forward():
    np.random.seed(0)
    N, Tq, Tk, D, H = 2, 3, 5, 16, 4

    mha = MultiHeadAttention(d_model=D, num_heads=H, dropout=0.0)

    q = Variable(np.random.randn(N, Tq, D).astype(np.float32))
    k = Variable(np.random.randn(N, Tk, D).astype(np.float32))
    v = Variable(np.random.randn(N, Tk, D).astype(np.float32))

    # 例：padding mask（这里简单造一个全允许的 0 mask）
    mask = np.zeros((N, 1, 1, Tk), dtype=np.float32)  # broadcast 到 (N,H,Tq,Tk)

    y = mha(q, k, v, mask=mask)
    assert y.shape == (N, Tq, D)
    print("✓ cross-attn mask forward ok")

if __name__ == "__main__":
    test_cross_attn_mask_forward()
