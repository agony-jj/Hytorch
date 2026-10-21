# hytorch/transformer/decoder.py
from hytorch import Layer
import hytorch.layers as L
from project_hytorch_gpu.transformer_test.hytorch.transformer.decoder_block import TransformerDecoderBlock


class TransformerDecoder(Layer):
    def __init__(self, num_layers, d_model, num_heads, d_ff, dropout=0.0, final_norm=True):
        super().__init__()
        self.layers = []
        for i in range(num_layers):
            blk = TransformerDecoderBlock(d_model, num_heads, d_ff, dropout=dropout)
            self.layers.append(blk)
            setattr(self, f"layer{i}", blk)

        self.final_norm = final_norm
        self.ln = L.LayerNorm(d_model) if final_norm else None

    def forward(self, x, enc_out, self_mask=None, cross_mask=None, kv_cache=None, use_cache=False):
        """
        kv_cache:
          - None or list length=num_layers
          - each entry: (self_kv, cross_kv)
        """
        new_cache_list = [] if use_cache else None

        for i, blk in enumerate(self.layers):
            layer_cache = kv_cache[i] if (use_cache and kv_cache is not None) else None

            if use_cache:
                x, new_layer_cache = blk(
                    x, enc_out,
                    self_mask=self_mask, cross_mask=cross_mask,
                    kv_cache=layer_cache, use_cache=True
                )
                new_cache_list.append(new_layer_cache)
            else:
                x = blk(x, enc_out, self_mask=self_mask, cross_mask=cross_mask)

        if self.final_norm:
            x = self.ln(x)

        if use_cache:
            return x, new_cache_list
        return x