# hytorch/transformer/attention.py
import math
from hytorch import Layer, cuda, as_variable
import hytorch.layers as L
import hytorch.functions as F


class MultiHeadAttention(Layer):
    def __init__(self, d_model, num_heads, dropout=0.0):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.W_q = L.LinearND(d_model, d_model)
        self.W_k = L.LinearND(d_model, d_model)
        self.W_v = L.LinearND(d_model, d_model)
        self.W_o = L.LinearND(d_model, d_model)

        self.dropout = L.Dropout(dropout)

    def _split_heads(self, x):
        # (N,T,D) -> (N,H,T,Dh)
        N, T, D = x.shape
        x = F.reshape(x, (N, T, self.num_heads, self.d_head))
        return F.transpose(x, (0, 2, 1, 3))

    def _merge_heads(self, x):
        # (N,H,T,Dh) -> (N,T,D)
        N, H, T, Dh = x.shape
        x = F.transpose(x, (0, 2, 1, 3))
        return F.reshape(x, (N, T, H * Dh))

    def forward(self, q, k=None, v=None, mask=None, kv_cache=None, use_cache=False, append_kv=True):
        """
        q: (N,Tq,D)
        k,v: (N,Tk,D) or None -> self-attn default
        mask: additive mask broadcastable to (N,H,Tq,Tk)
        kv_cache: (k_cache, v_cache), raw ndarray (numpy/cupy), shape (N,H,Tk,Dh)
        use_cache:
          - False(train): return out
          - True(infer):  return (out, new_cache)
        append_kv:
          - True : self-attn cache grows (concat)
          - False: cross-attn cache static (do not concat; reuse)
        """
        if k is None:
            k = q
        if v is None:
            v = k

        q = self._split_heads(self.W_q(q))  # (N,H,Tq,Dh)

        # ---- K/V with cache ----
        if use_cache and (kv_cache is not None) and (not append_kv):
            # static cache (cross-attn): directly reuse cached projected K/V
            k_cat, v_cat = kv_cache
            k_var = as_variable(k_cat)
            v_var = as_variable(v_cat)
            new_cache = kv_cache
        else:
            k_new = self._split_heads(self.W_k(k))
            v_new = self._split_heads(self.W_v(v))

            if use_cache and (kv_cache is not None) and append_kv:
                k_prev, v_prev = kv_cache
                xp = cuda.get_array_module(k_new.data)
                k_cat = xp.concatenate((k_prev, k_new.data), axis=2)
                v_cat = xp.concatenate((v_prev, v_new.data), axis=2)
                new_cache = (k_cat, v_cat)
                k_var = as_variable(k_cat)
                v_var = as_variable(v_cat)
            else:
                k_var = k_new
                v_var = v_new
                new_cache = (k_new.data, v_new.data) if use_cache else None

        N, H, Tq, Dh = q.shape
        Tk = k_var.shape[2]

        # ---- score: (N,H,Tq,Tk) ----
        q2 = F.reshape(q, (N * H, Tq, Dh))
        k2 = F.reshape(k_var, (N * H, Tk, Dh))
        k2T = F.transpose(k2, (0, 2, 1))  # (N*H, Dh, Tk)

        score = F.bmm(q2, k2T)
        score = score / math.sqrt(self.d_head)
        score = F.reshape(score, (N, H, Tq, Tk))

        # ---- mask (CPU/GPU safe) ----
        if mask is not None:
            s = score.data if hasattr(score, "data") else score
            m = mask.data if hasattr(mask, "data") else mask
            xp = cuda.get_array_module(s)
            mxp = cuda.get_array_module(m)
            if mxp != xp:
                if xp.__name__ == "cupy":
                    m = xp.asarray(m)
                else:
                    m = cuda.as_numpy(m)
            try:
                m = m.astype(s.dtype, copy=False)
            except Exception:
                pass
            score = score + m

        attn = F.softmax(score, axis=-1)
        attn = self.dropout(attn)

        # ---- out ----
        attn2 = F.reshape(attn, (N * H, Tq, Tk))
        v2 = F.reshape(v_var, (N * H, Tk, Dh))
        out2 = F.bmm(attn2, v2)
        out = F.reshape(out2, (N, H, Tq, Dh))

        out = self._merge_heads(out)
        out = self.W_o(out)

        if use_cache:
            return out, new_cache
        return out