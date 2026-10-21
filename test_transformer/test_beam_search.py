# test_beam_search.py

import numpy as np

from seq2seq_wrapper2 import TransformerSeq2Seq


# 测试 Beam Search
def test_beam_search():
    # 假设你已经训练过一个 TransformerSeq2Seq 模型
    model = TransformerSeq2Seq(vocab_size=15, d_model=96, num_enc_layers=2, num_dec_layers=2,
                               num_heads=4, d_ff=192, max_len=256, pad_id=0, dropout=0.0)

    # 测试数据
    src_ids = np.array([[1, 3, 4, 2]])  # 假设是一个简单的输入序列（以 token 编码）
    tgt_ids = np.array([[1, 6, 7, 8]])  # 假设是目标序列，带有 BOS 和 EOS token（这里仅为例子）

    # 传入模型并使用 Beam Search
    beam_sequences, beam_probs = model(src_ids, tgt_ids, use_beam_search=True)

    # 打印结果
    print("Generated Beam Sequences:")
    for seq, prob in zip(beam_sequences, beam_probs):
        print(f"Sequence: {seq}, Probability: {prob}")

# 运行测试
if __name__ == "__main__":
    test_beam_search()
