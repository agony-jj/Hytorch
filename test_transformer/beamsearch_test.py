# test_beam_search.py
import numpy as np
from project_hytorch_gpu.transformer_test.hytorch.transformer.seq2seq_wrapper import TransformerSeq2Seq
from project_hytorch_gpu.transformer_test.hytorch.transformer import BeamSearch
import inspect

print("[DEBUG] BeamSearch module file =", BeamSearch.__file__)
print("[DEBUG] decode source:\n", inspect.getsource(BeamSearch.BeamSearchDecoder.decode))
# vocab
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
# 初始化模型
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

# 模拟输入（比如 8+7=）
src_data = [
    [BOS_ID, DIGIT_BASE+8, PLUS_ID, DIGIT_BASE+7, EQUAL_ID],
    [BOS_ID, DIGIT_BASE+3, PLUS_ID, DIGIT_BASE+4, EQUAL_ID],
]
src_ids = np.array(src_data, dtype=np.int32)

# Beam Search
from project_hytorch_gpu.transformer_test.hytorch.transformer.BeamSearch import BeamSearchDecoder

beam_decoder = BeamSearchDecoder(
    model,
    beam_size=5,
    max_len=32,
    bos_id=BOS_ID,
    eos_id=EOS_ID,
    pad_id=PAD_ID,
)

results = beam_decoder.decode(src_ids)
# 打印结果
for i, beams in enumerate(results):
    print(f"\n[Sample {i}] Beam Results:")
    for seq, score in beams:
        print(f"  seq: {seq}  score: {score:.3f}")