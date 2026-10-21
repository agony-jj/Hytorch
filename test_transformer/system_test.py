# system_test.py
import numpy as np
import random
from hytorch import cuda

from project_hytorch_gpu.transformer_test.hytorch.transformer.seq2seq_wrapper import TransformerSeq2Seq

# =====================
# vocab（与训练完全一致）
# =====================
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2

DIGIT_BASE = 3
PLUS_ID = DIGIT_BASE + 10
EQUAL_ID = DIGIT_BASE + 11

VOCAB_SIZE = EQUAL_ID + 1  # 15


# =====================
# utils
# =====================
def int_to_ids(n: int):
    return [DIGIT_BASE + int(c) for c in str(n)]


def make_sample(max_digits=3):
    a = random.randint(0, 10 ** max_digits - 1)
    b = random.randint(0, 10 ** max_digits - 1)

    src = (
        [BOS_ID]
        + int_to_ids(a)
        + [PLUS_ID]
        + int_to_ids(b)
        + [EQUAL_ID]
        + [EOS_ID]
    )

    tgt = (
        [BOS_ID]
        + int_to_ids(a + b)
        + [EOS_ID]
    )
    return src, tgt, a, b


def has_carry(a: int, b: int):
    carry = 0
    any_carry = False
    multi_carry = False

    while a > 0 or b > 0:
        s = (a % 10) + (b % 10) + carry
        if s >= 10:
            if any_carry:
                multi_carry = True
            any_carry = True
            carry = 1
        else:
            carry = 0
        a //= 10
        b //= 10

    return any_carry, multi_carry


def strip_eos(seq):
    if EOS_ID in seq:
        return seq[: seq.index(EOS_ID) + 1]
    return seq


# =====================
# evaluation
# =====================
def evaluate(model, n_samples=2000, max_digits=3, device="cuda"):
    stats = {
        "total": 0,
        "exact": 0,
        "token_correct": 0,
        "token_total": 0,

        "len_short": [0, 0],
        "len_mid": [0, 0],
        "len_long": [0, 0],

        "no_carry": [0, 0],
        "single_carry": [0, 0],
        "multi_carry": [0, 0],
    }

    for _ in range(n_samples):
        src, tgt, a, b = make_sample(max_digits)
        src_len = len(src)

        src_np = np.array(src, dtype=np.int64)[None, :]
        if device == "cuda":
            src_np = cuda.to_gpu(src_np)

        pred = model.greedy_decode(src_np, max_len=32)[0]
        pred = strip_eos(list(map(int, pred)))

        # 去 BOS
        if pred and pred[0] == BOS_ID:
            pred = pred[1:]
        tgt = tgt[1:]  # drop BOS

        # token acc
        L = min(len(pred), len(tgt))
        stats["token_correct"] += sum(
            int(pred[i] == tgt[i]) for i in range(L)
        )
        stats["token_total"] += len(tgt)

        exact = (pred == tgt)
        stats["exact"] += int(exact)
        stats["total"] += 1

        # length bucket
        if src_len <= 10:
            key = "len_short"
        elif src_len <= 20:
            key = "len_mid"
        else:
            key = "len_long"
        stats[key][0] += int(exact)
        stats[key][1] += 1

        # carry bucket
        any_carry, multi = has_carry(a, b)
        if not any_carry:
            key = "no_carry"
        elif multi:
            key = "multi_carry"
        else:
            key = "single_carry"
        stats[key][0] += int(exact)
        stats[key][1] += 1

    return stats


def report(stats):
    print("\n========== Overall ==========")
    print(f"Exact Match : {stats['exact'] / stats['total']:.4f}")
    print(f"Token Acc   : {stats['token_correct'] / stats['token_total']:.4f}")

    print("\n========== By Length ==========")
    for k in ["len_short", "len_mid", "len_long"]:
        e, t = stats[k]
        if t > 0:
            print(f"{k:10s}: {e / t:.4f}")

    print("\n========== By Carry ==========")
    for k in ["no_carry", "single_carry", "multi_carry"]:
        e, t = stats[k]
        if t > 0:
            print(f"{k:13s}: {e / t:.4f}")


# =====================
# main
# =====================
def main():
    # ===== 构造模型（与训练严格一致）=====
    model = TransformerSeq2Seq(
        vocab_size=VOCAB_SIZE,
        d_model=96,
        num_enc_layers=2,
        num_dec_layers=2,
        num_heads=4,
        d_ff=192,
        max_len=256,
        pad_id=PAD_ID,
        dtype=np.float32,
        dropout=0.0
    )

    model.to_gpu()
    model.eval()

    # 🔴 改成你自己的 checkpoint 路径
    model.load_weights("your_checkpoint.pth")

    # ===== eval =====
    stats = evaluate(
        model,
        n_samples=2000,
        max_digits=3,
        device="cuda"
    )
    report(stats)


if __name__ == "__main__":
    main()
