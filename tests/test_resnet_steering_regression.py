import numpy as np

from hytorch import Variable, functions as F


def test_rectangular_average_pool_gradient_and_float32_batch_norm():
    x = Variable(np.arange(2 * 3 * 2 * 7, dtype=np.float32).reshape(2, 3, 2, 7))
    pooled = F.average_pooling(x, (2, 7))
    np.testing.assert_allclose(pooled.data[:, :, 0, 0], x.data.mean(axis=(2, 3)))
    pooled.sum().backward()
    np.testing.assert_allclose(x.grad.data, np.full(x.shape, 1/14, dtype=np.float32))
    assert x.grad.dtype == np.float32

    x.cleargrad()
    gamma = Variable(np.ones(3, dtype=np.float32))
    beta = Variable(np.zeros(3, dtype=np.float32))
    y = F.batch_norm(x, gamma, beta, beta.data.copy(), gamma.data.copy())
    upstream = np.sin(x.data)
    (y * upstream).sum().backward()
    axes = (0, 2, 3)
    centered = x.data - x.data.mean(axis=axes, keepdims=True)
    inv_std = 1 / np.sqrt(x.data.var(axis=axes, keepdims=True) + 2e-5)
    normalized = centered * inv_std
    expected = (upstream - upstream.mean(axis=axes, keepdims=True)
                - normalized * (upstream * normalized).mean(axis=axes, keepdims=True)) * inv_std
    np.testing.assert_allclose(x.grad.data, expected, atol=2e-7)
    assert all(v.grad.dtype == np.float32 for v in (x, gamma, beta))
