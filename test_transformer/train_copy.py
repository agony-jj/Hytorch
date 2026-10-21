# train_copy.py  (GPU-ready full version)
import numpy as np
import hytorch
import hytorch.functions as F
from hytorch import as_variable, cuda

from project_hytorch_gpu.transformer_test.hytorch.transformer.seq2seq_wrapper import TransformerSeq2Seq
from hytorch.optimizers import Adam, ClipGrad


def get_xp_from_model(model):
    """根据模型参数所在设备返回 np 或 cupy 模块"""
    for p in model.params():
        if p.data is not None:
            return cuda.get_array_module(p.data)
    return np


def make_copy_batch(batch_size, src_len, vocab_size, bos_id=1, eos_id=2, xp=np):
    """
    直接用 xp 生成（xp=np -> CPU, xp=cupy -> GPU）
    """
    src = xp.random.randint(3, vocab_size, size=(batch_size, src_len), dtype=xp.int64)
    tgt_in = xp.concatenate([xp.full((batch_size, 1), bos_id, dtype=xp.int64), src], axis=1)
    tgt_out = xp.concatenate([src, xp.full((batch_size, 1), eos_id, dtype=xp.int64)], axis=1)
    return src, tgt_in, tgt_out


def greedy_decode(model, src_ids, bos_id=1, eos_id=2, max_len=32):
    """
    src_ids: np/cupy int64, shape (N,S)
    return: np/cupy int64, shape (N, <=max_len)
    """
    xp = cuda.get_array_module(src_ids)
    src_ids = xp.asarray(src_ids, dtype=xp.int64)
    N = src_ids.shape[0]

    tgt = xp.full((N, 1), bos_id, dtype=xp.int64)  # [BOS]

    for _ in range(max_len - 1):
        logits = model(src_ids, tgt)      # (N,T,V)
        last = logits.data[:, -1, :]      # (N,V) np/cupy array
        next_id = xp.argmax(last, axis=1).astype(xp.int64)  # (N,)

        tgt = xp.concatenate([tgt, next_id[:, None]], axis=1)

        # cupy 的 all() 会返回 cupy scalar，这里统一转 python bool
        done = bool(cuda.as_numpy((next_id == eos_id).all()))
        if done:
            break

    return tgt


def main():
    use_gpu = True  # ✅改成 False 就是 CPU 跑
    vocab_size = 200
    pad_id, bos_id, eos_id = 0, 1, 2

    model = TransformerSeq2Seq(
        vocab_size=vocab_size,
        d_model=64,
        num_enc_layers=2,
        num_dec_layers=2,
        num_heads=4,
        d_ff=128,
        max_len=256,
        pad_id=pad_id,
        dtype=np.float32,
        dropout=0.0
    )

    # ====== 关键：把模型参数搬到 GPU ======
    if use_gpu:
        model.to_gpu()

    xp = get_xp_from_model(model)
    print("backend xp =", xp.__name__)  # 看到 cupy 才说明真在 GPU

    # ====== optimizer（建议在 to_gpu 之后 setup）======
    opt = Adam(alpha=3e-4).setup(model)
    opt.add_hook(ClipGrad(1.0))

    # ====== train ======
    hytorch.Config.train = True
    steps = 1000
    batch_size = 64
    src_len = 6

    for step in range(1, steps + 1):
        # ✅batch 直接在 xp 上生成：GPU 时就是 cupy
        src, tgt_in, tgt_out = make_copy_batch(batch_size, src_len, vocab_size, bos_id, eos_id, xp=xp)

        logits = model(src, tgt_in)  # (N,T,V)
        N, T, V = logits.shape

        x = logits.reshape((N * T, V))
        y = as_variable(tgt_out.reshape(-1).astype(xp.int64, copy=False))

        if hasattr(F, "softmax_cross_entropy"):
            loss = F.softmax_cross_entropy(x, y)
        else:
            loss = F.softmax_cross_entropy_simple(x, y)

        model.cleargrads()
        loss.backward()
        opt.update()

        if step % 100 == 0:
            print(f"step={step:04d} loss={float(cuda.as_numpy(loss.data)):.4f}")

    # ====== decode check ======
    hytorch.Config.train = False

    src, _, tgt_out = make_copy_batch(2, src_len, vocab_size, bos_id, eos_id, xp=xp)
    pred = greedy_decode(model, src, bos_id=bos_id, eos_id=eos_id, max_len=src_len + 4)

    # 打印时转回 numpy
    print("SRC :", cuda.as_numpy(src[0]))
    print("GOLD:", cuda.as_numpy(tgt_out[0]))
    print("PRED:", cuda.as_numpy(pred[0]))


if __name__ == "__main__":
    main()
