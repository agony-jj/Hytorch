# train_and_eval_varlen_addition_beam.py
# Train + Save + Load + BeamSearch Eval (varlen char-level addition)

import os
import numpy as np
import hytorch
import hytorch.functions as F
from hytorch import as_variable, cuda

from project_hytorch_gpu.transformer_test.hytorch.transformer.seq2seq_wrapper import TransformerSeq2Seq
from project_hytorch_gpu.transformer_test.hytorch.transformer.BeamSearch import BeamSearchDecoder
from hytorch.optimizers import Adam, ClipGrad


# =====================
# vocab (与训练严格一致)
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
def get_xp_from_model(model):
    for p in model.params():
        if p.data is not None:
            return cuda.get_array_module(p.data)
    return np


def encode_expr(expr: str):
    return np.array(
        [(DIGIT_BASE + int(ch)) if ch.isdigit()
         else (PLUS_ID if ch == "+" else EQUAL_ID)
         for ch in expr],
        dtype=np.int64
    )


def encode_number_str(s: str):
    return np.array([DIGIT_BASE + int(ch) for ch in s], dtype=np.int64)


def sample_int_with_digits(rng, digits: int):
    if digits <= 1:
        return int(rng.integers(0, 10))
    lo = 10 ** (digits - 1)
    hi = 10 ** digits
    return int(rng.integers(lo, hi))


def make_varlen_addition_batch(batch_size, max_digits,
                               pad_id=PAD_ID, bos_id=BOS_ID, eos_id=EOS_ID,
                               xp=np, seed=None):
    rng = np.random.default_rng(seed)

    Smax = 2 * max_digits + 2          # "a+b=" 最长长度
    Tmax = max_digits + 2              # tgt_in/tgt_out 形状（训练用）

    src = xp.full((batch_size, Smax), pad_id, dtype=xp.int64)
    tgt_in = xp.full((batch_size, Tmax), pad_id, dtype=xp.int64)
    tgt_out = xp.full((batch_size, Tmax), pad_id, dtype=xp.int64)
    y_lens = xp.zeros((batch_size,), dtype=xp.int64)

    for i in range(batch_size):
        da = int(rng.integers(1, max_digits + 1))
        db = int(rng.integers(1, max_digits + 1))
        a = sample_int_with_digits(rng, da)
        b = sample_int_with_digits(rng, db)
        ans = a + b

        src_ids = encode_expr(f"{a}+{b}=")          # ✅ src 无 BOS
        y_ids = encode_number_str(str(ans))

        src_ids = xp.asarray(src_ids, dtype=xp.int64)
        y_ids = xp.asarray(y_ids, dtype=xp.int64)

        src[i, :len(src_ids)] = src_ids
        y_lens[i] = len(y_ids)

        # 训练格式：tgt_in = BOS + digits ; tgt_out = digits + EOS
        tgt_in[i, 0] = bos_id
        tgt_in[i, 1:1 + len(y_ids)] = y_ids

        tgt_out[i, :len(y_ids)] = y_ids
        tgt_out[i, len(y_ids)] = eos_id

    return src, tgt_in, tgt_out, y_lens


def varlen_softmax_ce(logits, tgt_out, y_lens):
    """
    logits: (N,T,V)
    tgt_out: (N,Tmax)
    y_lens: (N,) digits length (不含 EOS)
    """
    logits = as_variable(logits)
    xp = cuda.get_array_module(logits.data)

    y_all = xp.asarray(tgt_out, dtype=xp.int64)
    y_lens_cpu = cuda.as_numpy(y_lens)

    total = None
    denom = 0

    for i in range(logits.shape[0]):
        Ti = int(y_lens_cpu[i]) + 1          # digits + EOS
        x_i = logits[i, :Ti, :]
        y_i = as_variable(y_all[i, :Ti])

        loss_i = F.softmax_cross_entropy(x_i, y_i)
        loss_i = loss_i * Ti                # 还原到 token sum

        total = loss_i if total is None else total + loss_i
        denom += Ti

    return total / denom


def cut_after_eos(seq, eos_id=EOS_ID, pad_id=PAD_ID):
    out = []
    for t in seq:
        t = int(t)
        if t == pad_id:
            break
        out.append(t)
        if t == eos_id:
            break
    return out


def seq_to_number_str(seq):
    """seq: token list containing BOS ... digits ... EOS"""
    out = []
    for t in seq:
        t = int(t)
        if t == BOS_ID:
            continue
        if t == EOS_ID:
            break
        if DIGIT_BASE <= t <= DIGIT_BASE + 9:
            out.append(str(t - DIGIT_BASE))
    return "".join(out)


def evaluate_beams(results, tgt_out, y_lens):
    tgt_np = cuda.as_numpy(tgt_out)
    ylen_np = cuda.as_numpy(y_lens)

    N = len(results)
    exact = 0
    tok_correct = 0
    tok_total = 0

    for i in range(N):
        pred_seq = results[i][0][0][1:]  # drop BOS
        pred_seq = cut_after_eos(pred_seq, eos_id=EOS_ID, pad_id=PAD_ID)

        Ti = int(ylen_np[i]) + 1
        tgt_seq = tgt_np[i, :Ti].tolist()

        if len(pred_seq) == len(tgt_seq) and pred_seq == tgt_seq:
            exact += 1

        for j in range(Ti):
            tok_total += 1
            pj = pred_seq[j] if j < len(pred_seq) else PAD_ID
            if int(pj) == int(tgt_seq[j]):
                tok_correct += 1

    return exact / N, tok_correct / tok_total


# =====================
# main
# =====================
def main():
    # ------- train config -------
    use_gpu = True
    max_digits = 3
    steps = 15000          # ✅ 训练步数：改这里
    batch_size = 128
    lr = 3e-4
    clip = 1.0
    save_path = "addition_3digit_d96_beam.npz"

    # ------- eval config -------
    eval_N = 2000
    eval_batch = 256

    # ------- model config (训练评估必须一致) -------
    d_model = 96
    num_enc_layers = 2
    num_dec_layers = 2
    num_heads = 4
    d_ff = 192
    max_len_model = 256
    dropout = 0.0

    model = TransformerSeq2Seq(
        vocab_size=VOCAB_SIZE,
        d_model=d_model,
        num_enc_layers=num_enc_layers,
        num_dec_layers=num_dec_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        max_len=max_len_model,
        pad_id=PAD_ID,
        dtype=np.float32,
        dropout=dropout
    )
    if use_gpu:
        model.to_gpu()

    xp = get_xp_from_model(model)
    print("backend xp =", xp.__name__)

    opt = Adam(alpha=lr).setup(model)
    opt.add_hook(ClipGrad(clip))

    # =====================
    # train
    # =====================
    hytorch.Config.train = True
    for step in range(1, steps + 1):
        src, tgt_in, tgt_out, y_lens = make_varlen_addition_batch(
            batch_size=batch_size,
            max_digits=max_digits,
            xp=xp
        )

        logits = model(src, tgt_in)
        loss = varlen_softmax_ce(logits, tgt_out, y_lens)

        model.cleargrads()
        loss.backward()
        opt.update()

        if step % 200 == 0:
            print(f"step={step:05d} loss={float(cuda.as_numpy(loss.data)):.4f}")

    # save
    hytorch.Config.train = False
    model.save_weights(save_path)
    print("[OK] saved weights:", save_path)

    # =====================
    # load again (防止维度/文件混用)
    # =====================
    assert os.path.exists(save_path), f"weights not found: {save_path}"
    model.load_weights(save_path)
    print("[OK] re-loaded weights:", save_path)

    # =====================
    # beam eval
    # =====================
    max_ans_digits = max_digits + 1
    beam_max_len = max_ans_digits + 1   # digits + EOS（不含 BOS）

    beam_decoder = BeamSearchDecoder(
        model,
        beam_size=5,
        max_len=beam_max_len,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        pad_id=PAD_ID,
        min_len=1,
        length_penalty_alpha=0.6,
        repeat_penalty=1.0,
    )
    print(f"[Beam] beam_size=5 max_len={beam_max_len}")

    total_exact = 0.0
    total_tok_correct = 0
    total_tok_total = 0
    seen = 0

    num_batches = (eval_N + eval_batch - 1) // eval_batch
    for bi in range(num_batches):
        cur_bs = min(eval_batch, eval_N - seen)
        src, tgt_in, tgt_out, y_lens = make_varlen_addition_batch(
            batch_size=cur_bs,
            max_digits=max_digits,
            xp=xp,
            seed=2026 + bi
        )

        results = beam_decoder.decode(src)

        exact, tokacc = evaluate_beams(results, tgt_out, y_lens)
        total_exact += exact * cur_bs
        seen += cur_bs

        tgt_np = cuda.as_numpy(tgt_out)
        ylen_np = cuda.as_numpy(y_lens)
        for i in range(cur_bs):
            Ti = int(ylen_np[i]) + 1
            total_tok_total += Ti

            pred_seq = results[i][0][0][1:]
            pred_seq = cut_after_eos(pred_seq)
            tgt_seq = tgt_np[i, :Ti].tolist()

            for j in range(Ti):
                pj = pred_seq[j] if j < len(pred_seq) else PAD_ID
                if int(pj) == int(tgt_seq[j]):
                    total_tok_correct += 1

        if (bi + 1) % 2 == 0:
            print(f"[Eval] seen={seen}/{eval_N}")

    exact_match = total_exact / eval_N
    token_acc = total_tok_correct / total_tok_total
    print(f"\n[FINAL] N={eval_N} exact_match={exact_match:.4f} token_acc={token_acc:.4f}")

    # samples (last batch)
    print("\n[Samples]")
    src_cpu = cuda.as_numpy(src)
    for i in range(min(8, len(results))):
        pred = seq_to_number_str(results[i][0][0])
        expr = []
        for t in src_cpu[i].tolist():
            if t == PAD_ID:
                break
            if DIGIT_BASE <= t <= DIGIT_BASE + 9:
                expr.append(str(t - DIGIT_BASE))
            elif t == PLUS_ID:
                expr.append("+")
            elif t == EQUAL_ID:
                expr.append("=")
        print(f"  src: {''.join(expr):10s}  pred: {pred}  score={results[i][0][1]:.3f}")


if __name__ == "__main__":
    main()