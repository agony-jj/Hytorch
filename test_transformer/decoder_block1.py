# decoder_block.py
from hytorch import Layer
import hytorch.layers as L
from project_hytorch_gpu.transformer_test.hytorch.transformer.attention import MultiHeadAttention
from project_hytorch_gpu.transformer_test.hytorch.transformer.feedforward import PositionwiseFeedForward


class TransformerDecoderBlock(Layer):
    """
    Pre-LN decoder block:
      x -> LN -> self-attn -> +res
        -> (optional) LN -> cross-attn -> +res
        -> LN -> FFN -> +res

    KV cache per-layer:
      cache = (self_kv, cross_kv)
      self_kv  = (k, v) raw arrays (N,H,T,Dh)
      cross_kv = (k, v) raw arrays (N,H,S,Dh) (static)
    """
    def __init__(self, d_model, num_heads, d_ff, dropout=0.0):
        super().__init__()
        self.ln1 = L.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.drop1 = L.Dropout(dropout)

        self.ln2 = L.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.drop2 = L.Dropout(dropout)

        self.ln3 = L.LayerNorm(d_model)
        self.ff = PositionwiseFeedForward(d_model, d_ff, dropout=dropout)
        self.drop3 = L.Dropout(dropout)

    def forward(self, x, enc_out=None, self_mask=None, cross_mask=None, kv_cache=None, use_cache=False):
        self_kv = None
        cross_kv = None
        if kv_cache is not None:
            self_kv, cross_kv = kv_cache

        # ---- self-attn ----
        h = self.ln1(x)
        if use_cache:
            attn_out, new_self_kv = self.self_attn(
                h, mask=self_mask,
                kv_cache=self_kv, use_cache=True, append_kv=True
            )
        else:
            attn_out = self.self_attn(h, mask=self_mask)
            new_self_kv = None
        x = x + self.drop1(attn_out)

        # ---- cross-attn (decoder-only: cross_mask=None -> skip) ----
        new_cross_kv = cross_kv
        if (enc_out is not None) and (cross_mask is not None):
            h = self.ln2(x)
            if use_cache:
                attn_out, new_cross_kv = self.cross_attn(
                    h, k=enc_out, v=enc_out, mask=cross_mask,
                    kv_cache=cross_kv, use_cache=True, append_kv=False
                )
            else:
                attn_out = self.cross_attn(h, k=enc_out, v=enc_out, mask=cross_mask)
            x = x + self.drop2(attn_out)

        # ---- FFN ----
        h = self.ln3(x)
        x = x + self.drop3(self.ff(h))

        if use_cache:
            return x, (new_self_kv, new_cross_kv)
        return x