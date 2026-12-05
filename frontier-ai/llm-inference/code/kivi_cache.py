"""KIVI-style KV cache quantization in pure PyTorch (no nvcc, no extra packages).

Keys:   quantized PER CHANNEL  (min/scale shared by G consecutive tokens of one channel)
Values: quantized PER TOKEN    (min/scale shared by G consecutive channels of one token)
The newest tokens (< R) stay in fp16 as a "residual" window; every time R tokens pile up
they are quantized once and appended (old blocks are never re-quantized).
Storage is real: b-bit integers packed into uint8, plus fp16 min/scale.
"""
import torch
from transformers.cache_utils import DynamicLayer, Cache


def pack(q, bits):                      # q: uint8 in [0, 2^bits), last dim divisible by 8/bits
    per = 8 // bits
    q = q.view(*q.shape[:-1], q.shape[-1] // per, per)
    out = torch.zeros(q.shape[:-1], dtype=torch.uint8, device=q.device)
    for i in range(per):
        out |= q[..., i] << (bits * i)
    return out


def unpack(p, bits):
    per = 8 // bits
    mask = (1 << bits) - 1
    parts = [(p >> (bits * i)) & mask for i in range(per)]
    return torch.stack(parts, -1).flatten(-2)


def quant(x, bits, dim):                # asymmetric min/max quantization along `dim` (already grouped)
    mn = x.amin(dim, keepdim=True)
    mx = x.amax(dim, keepdim=True)
    scale = ((mx - mn) / (2**bits - 1)).clamp(min=1e-6)
    q = ((x - mn) / scale).round().clamp(0, 2**bits - 1).to(torch.uint8)
    return q, mn, scale


class KIVILayer(DynamicLayer):
    def __init__(self, bits=4, group=32, residual=128, key_per_token=False, **kw):
        super().__init__(**kw)
        self.key_per_token = key_per_token   # ablation: naive per-token keys (what KIVI says NOT to do)
        assert residual % group == 0
        self.bits, self.G, self.R = bits, group, residual
        self.qk = self.qv = None        # list of quantized blocks
        self.n_quant = 0

    def lazy_initialization(self, k, v):
        super().lazy_initialization(k, v)
        self.qk, self.qv = [], []

    # ---- one block of T tokens (T multiple of G) ----
    def _q_keys(self, k):               # k: [B,H,T,D] -> group tokens: [B,H,T/G,G,D], stats over the G tokens
        if self.key_per_token: return self._q_vals(k)
        B, H, T, D = k.shape
        x = k.float().view(B, H, T // self.G, self.G, D)
        q, mn, sc = quant(x, self.bits, dim=3)
        return pack(q.view(B, H, T, D), self.bits), mn.half(), sc.half()

    def _dq_keys(self, blk):
        if self.key_per_token: return self._dq_vals(blk)
        p, mn, sc = blk
        B, H, T, _ = p.shape
        q = unpack(p, self.bits).view(B, H, T // self.G, self.G, -1).float()
        return (q * sc.float() + mn.float()).view(B, H, T, -1)

    def _q_vals(self, v):               # v: [B,H,T,D] -> group channels: [B,H,T,D/G,G], stats over G channels
        B, H, T, D = v.shape
        x = v.float().view(B, H, T, D // self.G, self.G)
        q, mn, sc = quant(x, self.bits, dim=4)
        return pack(q.view(B, H, T, D), self.bits), mn.half(), sc.half()

    def _dq_vals(self, blk):
        p, mn, sc = blk
        B, H, T, _ = p.shape
        q = unpack(p, self.bits).view(B, H, T, -1, self.G).float()
        return (q * sc.float() + mn.float()).view(B, H, T, -1)

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        self.keys = torch.cat([self.keys, key_states], dim=-2)       # fp16 residual window
        self.values = torch.cat([self.values, value_states], dim=-2)
        dt = key_states.dtype
        # attention for THIS step sees: dequantized old blocks + full-precision residual (incl. new tokens)
        K = torch.cat([self._dq_keys(b).to(dt) for b in self.qk] + [self.keys], dim=-2)
        V = torch.cat([self._dq_vals(b).to(dt) for b in self.qv] + [self.values], dim=-2)
        n = (self.keys.shape[-2] // self.R) * self.R                  # then flush whole R-blocks
        if n > 0:
            self.qk.append(self._q_keys(self.keys[..., :n, :]))
            self.qv.append(self._q_vals(self.values[..., :n, :]))
            self.keys = self.keys[..., n:, :].contiguous()
            self.values = self.values[..., n:, :].contiguous()
            self.n_quant += n
        return K, V

    def get_seq_length(self):
        if not self.is_initialized:
            return 0
        return self.n_quant + self.keys.shape[-2]

    def nbytes(self):
        t = [self.keys, self.values] + [x for b in self.qk + self.qv for x in b]
        return sum(x.numel() * x.element_size() for x in t)


def kivi_cache(model, bits=4, group=32, residual=128, key_per_token=False):
    n = model.config.get_text_config().num_hidden_layers
    return Cache(layers=[KIVILayer(bits, group, residual, key_per_token) for _ in range(n)])
