# test_beam_search.py
import os
import numpy as np
import hytorch

from project_hytorch_gpu.transformer_test.hytorch.transformer.seq2seq_wrapper import TransformerSeq2Seq
from project_hytorch_gpu.transformer_test.hytorch.transformer.BeamSearch import BeamSearchDecoder

# =====================
# vocab (必须和训练一致)
# =====================
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2

DIGIT_BASE = 3
PLUS_ID = DIGIT_BASE + 10
EQUAL_ID = DIGIT_BASE + 11

VOCAB_SIZE = EQUAL_ID + 1  # 15

# =====================
# init model (与训练一致)
# =====================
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

# ✅ 评估模式
hytorch.Config.train = False

# =====================
# ✅ load weights (关键：就在这里加)
# =====================
ckpt = "addition_3digit.npz"  # 改成你的实际路径
assert os.path.exists(ckpt), f"ckpt not found: {ckpt}"
model.load_weights(ckpt)
print("[OK] loaded weights:", ckpt)

# =====================
# src input
# 重要：你的训练 src 没有 BOS！训练是 "a+b=" 直接作为 src
# 所以这里不要在 src 前面加 BOS
# =====================
src_data = [
    [DIGIT_BASE+8, PLUS_ID, DIGIT_BASE+7, EQUAL_ID],  # 8+7=
    [DIGIT_BASE+3, PLUS_ID, DIGIT_BASE+4, EQUAL_ID],  # 3+4=
]
src_ids = np.array(src_data, dtype=np.int64)

# =====================
# beam search (建议 max_len 别设 32，3位加法答案最多4位)
# =====================
beam_decoder = BeamSearchDecoder(
    model,
    beam_size=5,
    max_len=6,      # ✅ 强烈建议：别用 32
    bos_id=BOS_ID,
    eos_id=EOS_ID,
    pad_id=PAD_ID,
    min_len=1,
    length_penalty_alpha=0.6,
    repeat_penalty=1.0,
)

results = beam_decoder.decode(src_ids)

# =====================
# print
# =====================
for i, beams in enumerate(results):
    print(f"\n[Sample {i}] Beam Results:")
    for seq, score in beams:
        print(f"  seq: {seq}  score: {score:.3f}")