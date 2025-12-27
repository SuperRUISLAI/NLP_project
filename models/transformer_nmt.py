# -*- coding: utf-8 -*-
"""
Transformer NMT（from scratch）
满足作业要求：
- pos: absolute vs relative（用 relative bias）
- norm: LayerNorm vs RMSNorm
"""

import math
import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return x / rms * self.scale

def build_norm(norm_type: str, d_model: int):
    return nn.LayerNorm(d_model) if norm_type == "LayerNorm" else RMSNorm(d_model)

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        L = x.size(1)
        return x + self.pe[:L].unsqueeze(0)

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1, use_rel_bias=False, max_rel=128):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.h = num_heads
        self.dk = d_model // num_heads
        self.use_rel_bias = use_rel_bias
        self.max_rel = max_rel

        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        if use_rel_bias:
            self.rel_bias = nn.Parameter(torch.zeros(num_heads, 2 * max_rel + 1))

    def _shape(self, x):
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.dk).transpose(1, 2)  # (B,H,L,dk)

    def _rel_bias(self, Lq, Lk, device):
        i = torch.arange(Lq, device=device).unsqueeze(1)
        j = torch.arange(Lk, device=device).unsqueeze(0)
        rel = (j - i).clamp(-self.max_rel, self.max_rel) + self.max_rel
        return self.rel_bias[:, rel]  # (H,Lq,Lk)

    def forward(self, q, k, v, attn_mask=None):
        B, Lq, _ = q.shape
        _, Lk, _ = k.shape

        Q = self._shape(self.q(q))
        K = self._shape(self.k(k))
        V = self._shape(self.v(v))

        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.dk)  # (B,H,Lq,Lk)

        if self.use_rel_bias:
            scores = scores + self._rel_bias(Lq, Lk, q.device).unsqueeze(0)

        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, float("-inf"))

        attn = scores.softmax(dim=-1)
        attn = self.drop(attn)

        out = attn @ V
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        return self.o(out)

class FFN(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
    def forward(self, x):
        return self.net(x)

class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout, norm_type, use_rel_bias=False, max_rel=128):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads, dropout, use_rel_bias, max_rel)
        self.ffn = FFN(d_model, d_ff, dropout)
        self.n1 = build_norm(norm_type, d_model)
        self.n2 = build_norm(norm_type, d_model)
        self.d = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        x = x + self.d(self.attn(self.n1(x), self.n1(x), self.n1(x), attn_mask=src_mask))
        x = x + self.d(self.ffn(self.n2(x)))
        return x

class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout, norm_type, use_rel_bias=False, max_rel=128):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout, use_rel_bias, max_rel)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout, False, max_rel)
        self.ffn = FFN(d_model, d_ff, dropout)
        self.n1 = build_norm(norm_type, d_model)
        self.n2 = build_norm(norm_type, d_model)
        self.n3 = build_norm(norm_type, d_model)
        self.d = nn.Dropout(dropout)

    def forward(self, y, enc, tgt_mask, src_mask):
        y = y + self.d(self.self_attn(self.n1(y), self.n1(y), self.n1(y), attn_mask=tgt_mask))
        y = y + self.d(self.cross_attn(self.n2(y), enc, enc, attn_mask=src_mask))
        y = y + self.d(self.ffn(self.n3(y)))
        return y

def make_src_mask(src_ids, pad_id):
    return (src_ids != pad_id).unsqueeze(1).unsqueeze(2)  # (B,1,1,S)

def make_tgt_mask(tgt_ids, pad_id):
    pad = (tgt_ids != pad_id).unsqueeze(1).unsqueeze(2)  # (B,1,1,T)
    T = tgt_ids.size(1)
    causal = torch.tril(torch.ones(T, T, device=tgt_ids.device)).bool()
    causal = causal.unsqueeze(0).unsqueeze(1)
    return pad & causal

class TransformerNMT(nn.Module):
    def __init__(self,
                 src_vocab_size, tgt_vocab_size,
                 d_model=256, num_heads=8, num_layers=4, d_ff=1024,
                 dropout=0.1, max_len=256,
                 pad_id_src=0, pad_id_tgt=0,
                 pos_type="absolute", norm_type="LayerNorm"):
        super().__init__()
        self.pad_id_src = pad_id_src
        self.pad_id_tgt = pad_id_tgt
        self.d_model = d_model
        use_rel = (pos_type == "relative")

        self.src_emb = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_id_src)
        self.tgt_emb = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_id_tgt)
        self.drop = nn.Dropout(dropout)

        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len) if pos_type == "absolute" else None

        self.enc_layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout, norm_type, use_rel_bias=use_rel, max_rel=min(128, max_len-1))
            for _ in range(num_layers)
        ])
        self.dec_layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout, norm_type, use_rel_bias=use_rel, max_rel=min(128, max_len-1))
            for _ in range(num_layers)
        ])

        self.out = nn.Linear(d_model, tgt_vocab_size)

    def encode(self, src_ids):
        x = self.src_emb(src_ids) * math.sqrt(self.d_model)
        if self.pos_enc is not None:
            x = self.pos_enc(x)
        x = self.drop(x)
        src_mask = make_src_mask(src_ids, self.pad_id_src)
        for layer in self.enc_layers:
            x = layer(x, src_mask)
        return x, src_mask

    def decode(self, enc, src_mask, tgt_ids):
        y = self.tgt_emb(tgt_ids) * math.sqrt(self.d_model)
        if self.pos_enc is not None:
            y = self.pos_enc(y)
        y = self.drop(y)
        tgt_mask = make_tgt_mask(tgt_ids, self.pad_id_tgt)
        for layer in self.dec_layers:
            y = layer(y, enc, tgt_mask, src_mask)
        return self.out(y)

    def forward(self, src_ids, tgt_in_ids):
        enc, src_mask = self.encode(src_ids)
        return self.decode(enc, src_mask, tgt_in_ids)

    @torch.no_grad()
    def make_step_fn(self, src_ids, bos_id: int):
        """给 step-wise 解码使用：输入 prev_tokens -> 输出下一步 logits"""
        enc, src_mask = self.encode(src_ids)

        def step_fn(prev_tokens):
            logits = self.decode(enc, src_mask, prev_tokens)
            return logits[:, -1, :]

        return step_fn
