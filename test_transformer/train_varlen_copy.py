# train_varlen_copy.py  (stable varlen + pad + GPU)
import numpy as np
import hytorch
import hytorch.functions as F
from hytorch import as_variable, cuda

from hytorch.transformer.seq2seq_wrapper import TransformerSeq2Seq
from hytorch.optimizers import Adam, ClipGrad


def get_xp_from_model(model):
    for p in model.params():
        if p.data is not None:
            return cuda.get_array_module(p.data)
    return np


def make_varlen_copy_batch(batch_size, max_src_len, vocab_size,
                           bos_id=1, eos_id=2, pad_id=0, xp=np):
    """
    生成变长 copy 数据，并 padding 到固定形状：
      src_ids : (N, Smax)
      tgt_in  : (N, Tmax)  = [BOS] + src + pad
      tgt_out : (N, Tmax)  = src + [EOS] + pad
      lens    : (N,)       = src 真实长度 L（不含 pad）
    """
    lens = xp.random.randint(1, max_src_len + 1, size=(batch_size,), dtype=xp.int64)

    Smax = int(max_src_len)
    Tmax = int(max_src_len + 1)

    src = xp.full((batch_size, Smax), pad_id, dtype=xp.int64)
    tgt_in = xp.full((batch_size, Tmax), pad_id, dtype=xp.int64)
    tgt_out = xp.full((batch_size, Tmax), pad_id, dtype=xp.int64)

    for i in range(batch_size):
        L = int(cuda.as_numpy(lens[i]))  # python int
        tokens = xp.random.randint(3, vocab_size, size=(L,), dtype=xp.int64)

        src[i, :L] = tokens

        tgt_in[i, 0] = bos_id
        tgt_in[i, 1:1 + L] = tokens

        tgt_out[i, :L] = tokens
        tgt_out[i, L] = eos_id

    return src, tgt_in, tgt_out, lens


def varlen_softmax_ce(logits, tgt_out, lens):
    """
    logits: Variable (N,T,V)
    tgt_out: xp int64 array (N,T)  (pad 已存在)
    lens: xp int64 array (N,)  每个样本 src 真实长度 L

    对第 i 个样本：只计算前 Ti=L+1 个位置的 CE（含 EOS），避开 pad。
    """
    logits = as_variable(logits)
    xp = cuda.get_array_module(logits.data)

    # tgt_out 如果是 Variable，就取 data；如果是 xp array，就直接用
    y_all = tgt_out.data if hasattr(tgt_out, "grad") else tgt_out
    y_all = xp.asarray(y_all, dtype=xp.int64)

    # ✅关键：lens 直接转成 numpy（很小，完全值得换稳定）
    lens_cpu = cuda.as_numpy(lens).astype(np.int64, copy=False)

    N, T, V = logits.shape
    total = None
    denom = 0

    for i in range(N):
        L = int(lens_cpu[i])
        Ti = L + 1

        x_i = logits[i, :Ti, :].reshape((Ti, V))  # (Ti,V) Variable
        y_i = as_variable(xp.asarray(y_all[i, :Ti].reshape(-1), dtype=xp.int64))

        if hasattr(F, "softmax_cross_entropy"):
            loss_i = F.softmax_cross_entropy(x_i, y_i)  # mean over Ti（通常）
        else:
            loss_i = F.softmax_cross_entropy_simple(x_i, y_i)

        loss_i = loss_i * Ti  # mean * Ti -> sum
        denom += Ti
        total = loss_i if total is None else (total + loss_i)

    return total / denom



def greedy_decode(model, src_ids, bos_id=1, eos_id=2, max_len=32):
    """
    src_ids: np/cupy int64 (N,S)
    return : np/cupy int64 (N, <=max_len)
    """
    xp = cuda.get_array_module(src_ids)
    src_ids = xp.asarray(src_ids, dtype=xp.int64)
    N = src_ids.shape[0]

    tgt = xp.full((N, 1), bos_id, dtype=xp.int64)

    for _ in range(max_len - 1):
        logits = model(src_ids, tgt)          # (N,T,V)
        last = logits.data[:, -1, :]          # (N,V)
        next_id = xp.argmax(last, axis=1).astype(xp.int64)
        tgt = xp.concatenate([tgt, next_id[:, None]], axis=1)

        done = bool(cuda.as_numpy((next_id == eos_id).all()))
        if done:
            break

    return tgt


def main():
    use_gpu = True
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

    if use_gpu:
        model.to_gpu()

    xp = get_xp_from_model(model)
    print("backend xp =", xp.__name__)  # cupy -> GPU

    opt = Adam(alpha=3e-4).setup(model)
    opt.add_hook(ClipGrad(1.0))

    # ===== train =====
    hytorch.Config.train = True
    steps = 200
    batch_size = 64
    max_src_len = 12

    for step in range(1, steps + 1):
        src, tgt_in, tgt_out, lens = make_varlen_copy_batch(
            batch_size, max_src_len, vocab_size,
            bos_id=bos_id, eos_id=eos_id, pad_id=pad_id, xp=xp
        )

        logits = model(src, tgt_in)                 # (N,T,V)
        loss = varlen_softmax_ce(logits, tgt_out, lens)

        model.cleargrads()
        loss.backward()
        opt.update()

        if step % 100 == 0:
            print(f"step={step:04d} loss={float(cuda.as_numpy(loss.data)):.4f}")

    # ===== decode check =====
    hytorch.Config.train = False
    src, _, tgt_out, lens = make_varlen_copy_batch(
        2, max_src_len, vocab_size,
        bos_id=bos_id, eos_id=eos_id, pad_id=pad_id, xp=xp
    )
    pred = greedy_decode(model, src, bos_id=bos_id, eos_id=eos_id, max_len=max_src_len + 4)

    L0 = int(cuda.as_numpy(lens[0]))
    print("SRC :", cuda.as_numpy(src[0]))
    print("LEN :", L0)
    print("GOLD:", cuda.as_numpy(tgt_out[0]))
    print("PRED:", cuda.as_numpy(pred[0]))

    # 更直观：只看有效部分（SRC 前 L0，GOLD 前 L0+1）
    print("SRC(valid) :", cuda.as_numpy(src[0])[:L0])
    print("GOLD(valid):", cuda.as_numpy(tgt_out[0])[:L0 + 1])


if __name__ == "__main__":
    main()
