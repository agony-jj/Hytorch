import numpy as np
import hytorch
from hytorch.layers import LinearND
from hytorch.core import  as_variable
from hytorch import  cuda
from project_hytorch_gpu.transformer_test.hytorch.transformer.embedding import TokenEmbedding, SinusoidalPositionalEncoding
from project_hytorch_gpu.transformer_test.hytorch.transformer.decoder_only import TransformerDecoderOnly  # 只引入解码器
from project_hytorch_gpu.transformer_test.hytorch.transformer.masks import causal_mask, padding_mask


class TransformerSeq2SeqDecoderOnly(hytorch.Layer):
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, max_len=2048, pad_id=0, dtype=np.float32, dropout=0.0):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.pad_id = pad_id

        self.tgt_emb = TokenEmbedding(vocab_size, d_model, dtype=dtype)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len=max_len, dtype=dtype)

        self.transformer = TransformerDecoderOnly(
            num_layers=num_layers,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout
        )

        self.lm_head = LinearND(d_model, vocab_size, dtype=dtype)

    def _emb_plus_pos(self, ids, start_pos=0):
        ids = as_variable(ids)
        x = self.tgt_emb(ids)
        pe = self.pos(x, start_pos=start_pos)
        return x + pe

    def forward(self, tgt_ids):
        tgt_ids = as_variable(tgt_ids)
        xp = cuda.get_array_module(tgt_ids.data)

        tgt = self._emb_plus_pos(tgt_ids, start_pos=0)

        tgt_pad = padding_mask(tgt_ids, pad_id=self.pad_id)
        causal = causal_mask(tgt.shape[1])
        tgt_mask = tgt_pad + causal

        out = self.transformer(tgt, self_mask=tgt_mask)
        logits = self.lm_head(out)
        return logits


# 测试代码：初始化模型并进行测试
if __name__ == "__main__":
    # 定义超参数
    vocab_size = 10000
    d_model = 512
    num_layers = 6
    num_heads = 8
    d_ff = 2048
    max_len = 512
    pad_id = 0
    dropout = 0.1

    # 创建模型
    model = TransformerSeq2SeqDecoderOnly(
        vocab_size=vocab_size,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        max_len=max_len,
        pad_id=pad_id,
        dropout=dropout
    )

    # 模拟输入：一个batch的目标序列（BOS后接一系列token）
    tgt_ids = np.random.randint(1, vocab_size, (32, 50))  # batch_size = 32, seq_length = 50

    # 运行模型
    logits = model(tgt_ids)

    print("Logits shape:", logits.shape)  # (32, 50, vocab_size)
