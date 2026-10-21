import numpy as np
from hytorch import Variable
import hytorch.functions as F
from project_hytorch_gpu.transformer_test.hytorch.transformer.embedding import TokenEmbedding, SinusoidalPositionalEncoding

def test_embedding_backward():
    np.random.seed(0)
    N,T,V,D = 2,3,20,16
    ids = Variable(np.random.randint(0, V, size=(N,T)).astype(np.int32))
    emb = TokenEmbedding(V, D)

    y = emb(ids)
    assert y.shape == (N,T,D)

    loss = F.sum(y)
    emb.cleargrads()
    loss.backward()
    assert emb.W.grad is not None
    print("✓ embedding backward ok")

def test_posenc_shape():
    np.random.seed(0)
    x = Variable(np.random.randn(2,5,16).astype(np.float32))
    pe = SinusoidalPositionalEncoding(16, max_len=64)
    y = pe(x)
    assert y.shape == (1,5,16)
    print("✓ posenc shape ok")

if __name__ == "__main__":
    test_embedding_backward()
    test_posenc_shape()
