"""Pure encoder-decoder Transformer for online handwriting synthesis.

Text encoder (self-attention) -> causal stroke decoder (ALiBi self-attention +
cross-attention to text) -> 20-component bivariate MDN + pen + stop.
Raw MDN outputs follow the `efficient_graves.log_likelihood` contract:
(pi_logits, means[2K], log_sigma[2K], rho_raw[K], pen_logit[1]).
"""
import math
import sys

import torch
from torch import nn
from torch.nn import functional as F

from .graves import log_likelihood


def alibi_slopes(heads: int) -> torch.Tensor:
    start = 2 ** (-8 / heads)
    return torch.tensor([start ** (i + 1) for i in range(heads)])


def sinusoid(length: int, dim: int, device) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class Attention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)
        self.drop = dropout

    def forward(self, x, mem, bias=None, return_weights=False):
        """bias: additive float mask broadcastable to (B, H, Tq, Tk); -inf blocks."""
        b, tq, _ = x.shape
        tk = mem.size(1)
        q = self.q(x).view(b, tq, self.h, self.dk).transpose(1, 2)
        k, v = self.kv(mem).view(b, tk, 2, self.h, self.dk).permute(2, 0, 3, 1, 4)
        scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(self.dk)
        if bias is not None:
            scores = scores + bias
        weights = scores.softmax(-1)
        weights = torch.nan_to_num(weights)  # fully masked rows (padding queries) -> 0
        attn = F.dropout(weights, self.drop, self.training)
        out = (attn.to(v.dtype) @ v).transpose(1, 2).reshape(b, tq, -1)
        return self.o(out), (weights if return_weights else None)


class FFN(nn.Module):
    def __init__(self, d, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d))

    def forward(self, x):
        return self.net(x)


class EncoderBlock(nn.Module):
    def __init__(self, d, heads, ffn, dropout):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att, self.ff = Attention(d, heads, dropout), FFN(d, ffn, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_bias):
        h = self.n1(x)
        x = x + self.drop(self.att(h, h, key_bias)[0])
        return x + self.drop(self.ff(self.n2(x)))


class DecoderBlock(nn.Module):
    def __init__(self, d, heads, ffn, dropout):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_att = Attention(d, heads, dropout)
        self.cross = Attention(d, heads, dropout)
        self.ff = FFN(d, ffn, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem, self_bias, cross_bias, want_cross=False):
        h = self.n1(x)
        x = x + self.drop(self.self_att(h, h, self_bias)[0])
        c, w = self.cross(self.n2(x), mem, cross_bias, return_weights=want_cross)
        x = x + self.drop(c)
        return x + self.drop(self.ff(self.n3(x))), w


class HandwritingTransformer(nn.Module):
    def __init__(self, vocab_size, d=256, heads=4, enc_layers=2, dec_layers=4, ffn=1024,
                 dropout=0.1, components=20, align_layer=1, prenet_dropout=0.0,
                 char_readout=False, gauss=False, gauss_components=5):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, d=d, heads=heads, enc_layers=enc_layers,
                           dec_layers=dec_layers, ffn=ffn, dropout=dropout,
                           components=components, align_layer=align_layer, prenet_dropout=prenet_dropout,
                           char_readout=char_readout, gauss=gauss, gauss_components=gauss_components)
        self.components, self.align_layer, self.heads, self.d = components, align_layer, heads, d
        self.embed = nn.Embedding(vocab_size, d, padding_idx=0)
        self.encoder = nn.ModuleList(EncoderBlock(d, heads, ffn, dropout) for _ in range(enc_layers))
        self.enc_norm = nn.LayerNorm(d)
        # Tacotron-style prenet: dropout ALWAYS on (train and inference) on the previous-point
        # embedding, so the decoder cannot rely on stroke history alone and must read the text.
        self.prenet_dropout = prenet_dropout
        self.stroke_in = nn.Linear(3, d)
        self.prenet2 = nn.Linear(d, d) if prenet_dropout > 0 else None
        self.decoder = nn.ModuleList(DecoderBlock(d, heads, ffn, dropout) for _ in range(dec_layers))
        self.dec_norm = nn.LayerNorm(d)
        k = components
        self.head = nn.Linear(d, k + 2 * k + 2 * k + k + 1 + 1)  # MDN + pen + stop
        self.register_buffer("slopes", alibi_slopes(heads), persistent=False)
        # Graves-style window readout: the alignment layer's attention reads raw character
        # identities (not learned values), injected directly into later blocks and the head.
        # gauss: Graves-style monotone Gaussian window (kappa = cumsum of per-step advances computed
        # from the decoder state, so it stays parallel in training) replaces the softmax-attention
        # context; implies the character readout. Crisp, monotone, local text access.
        self.gauss = gauss
        self.char_readout = char_readout or gauss
        if self.char_readout:
            self.char_table = nn.Embedding(vocab_size, d, padding_idx=0)
            self.ctx_mid = nn.Linear(d, d)
            self.ctx_head = nn.Linear(d, d)
        if gauss:
            self.gk = gauss_components
            self.win = nn.Linear(d, 3 * gauss_components)
            with torch.no_grad():
                self.win.weight.mul_(0.1)
                self.win.bias[:self.gk].fill_(-math.log(gauss_components))  # sum of alpha ~ 1
                self.win.bias[self.gk:2 * self.gk].fill_(math.log(0.5))   # beta ~ 0.5 (sigma ~ 1 char)
                self.win.bias[2 * self.gk:] = torch.log(torch.linspace(0.03, 0.08, gauss_components))  # chars/step

    def window(self, h, kappa0, pad):
        """h: (B,T,d) decoder state. kappa0: (B,K) running position before this chunk. Returns
        phi (B,T,U), normalised phi, last kappa."""
        p = self.win(h).float().clamp(-8.0, 6.0)
        a, b, step = p[..., :self.gk].exp(), p[..., self.gk:2 * self.gk].exp(), p[..., 2 * self.gk:].exp()
        kappa = kappa0[:, None] + torch.cumsum(step, 1)  # (B,T,K) monotone
        u = torch.arange(pad.size(1), device=h.device, dtype=torch.float32)
        phi = (a[..., None] * torch.exp(-b[..., None] * (kappa[..., None] - u) ** 2)).sum(2)  # (B,T,U)
        phi = phi.masked_fill(pad[:, None, :], 0.0)
        return phi, phi / (phi.sum(-1, keepdim=True) + 1e-3), kappa[:, -1]

    def embed_strokes(self, x):
        h = self.stroke_in(x)
        if self.prenet2 is not None:
            h = F.dropout(F.relu(h), self.prenet_dropout, training=True)
            h = F.dropout(F.relu(self.prenet2(h)), self.prenet_dropout, training=True)
        return h

    @staticmethod
    def tokens_from_onehot(text):
        ids = text.argmax(-1)
        return ids.masked_fill(text.sum(-1) == 0, 0)

    def encode(self, tokens):
        pad = tokens.eq(0)
        x = self.embed(tokens) * math.sqrt(self.d) + sinusoid(tokens.size(1), self.d, tokens.device)
        key_bias = pad[:, None, None, :].float().masked_fill(pad[:, None, None, :], -math.inf)
        for blk in self.encoder:
            x = blk(x, key_bias)
        return self.enc_norm(x), pad

    def self_bias(self, t, device, offset=0):
        q = torch.arange(offset, offset + t, device=device)[:, None]
        k = torch.arange(0, offset + t, device=device)[None, :]
        dist = (q - k).float()
        bias = -self.slopes[:, None, None].to(device) * dist  # (H, Tq, Tk)
        return bias.masked_fill(dist < 0, -math.inf)[None]

    def decode(self, x, mem, pad, cross_mask=None, tokens=None):
        """x: (B,T,3) shifted strokes. cross_mask: optional (B,T,U) bool, True = allowed."""
        chars = self.char_table(tokens) if self.char_readout else None
        b, t, _ = x.shape
        h = self.embed_strokes(x)
        sbias = self.self_bias(t, x.device)
        cbias = torch.zeros((b, 1, t, mem.size(1)), device=x.device)
        blocked = pad[:, None, None, :].expand(b, 1, t, mem.size(1))
        if cross_mask is not None:
            blocked = blocked | ~cross_mask[:, None]
        cbias = cbias.masked_fill(blocked, -math.inf)
        align, layers = None, []
        for i, blk in enumerate(self.decoder):
            h, w = blk(h, mem, sbias, cbias, want_cross=True)
            w = w.mean(1)  # head average (B, T, U); the guided loss is linear, so this equals per-head
            layers.append(w)
            if i == self.align_layer:
                align = w
                if self.gauss:
                    phi, phin, _ = self.window(h, torch.zeros(b, self.gk, device=x.device), pad)
                    layers.append(phin)  # guided loss also shapes the window
                    align = phin
                    ctx = phi @ chars
                    h = h + self.ctx_mid(ctx)
                elif chars is not None:
                    ctx = w @ chars  # (B, T, d)
                    h = h + self.ctx_mid(ctx)
        self.last_cross = torch.stack(layers, 0)  # (L, B, T, U) for the guided-attention loss
        hn = self.dec_norm(h)
        if chars is not None:
            hn = hn + self.ctx_head(ctx)
        out = self.head(hn).float()
        k = self.components
        pi, mu, sd, ro, pen, stop = out.split([k, 2 * k, 2 * k, k, 1, 1], -1)
        return (pi, mu, sd, ro, pen), stop.squeeze(-1), align

    def forward(self, x, text_onehot, cross_mask=None):
        tokens = self.tokens_from_onehot(text_onehot)
        mem, pad = self.encode(tokens)
        return self.decode(x, mem, pad, cross_mask, tokens=tokens)

    # ---- Incremental decoding with a KV cache (inference only) ----
    @torch.no_grad()
    def init_state(self, mem, pad, tokens=None):
        cross = []
        for blk in self.decoder:
            b, u, _ = mem.shape
            att = blk.cross
            k, v = att.kv(mem).view(b, u, 2, att.h, att.dk).permute(2, 0, 3, 1, 4)
            cross.append((k, v))
        return dict(pos=0, cross=cross, self_k=[None] * len(self.decoder),
                    self_v=[None] * len(self.decoder), pad=pad,
                    chars=self.char_table(tokens) if self.char_readout else None,
                    kappa=torch.zeros(b, self.gk, device=mem.device) if self.gauss else None)

    @torch.no_grad()
    def step(self, x_t, state, allowed=None):
        """x_t: (B,1,3). allowed: optional (B,U) bool for cross-attention. Returns raw5, stop, align (B,U)."""
        h = self.embed_strokes(x_t)
        pos = state["pos"]
        blocked = state["pad"][:, None, None, :]
        if allowed is not None:
            blocked = blocked | ~allowed[:, None, None, :]
        cbias = torch.zeros(blocked.shape, device=x_t.device).masked_fill(blocked, -math.inf)
        align = None
        for i, blk in enumerate(self.decoder):
            att = blk.self_att
            hn = blk.n1(h)
            b = hn.size(0)
            q = att.q(hn).view(b, 1, att.h, att.dk).transpose(1, 2)
            k, v = att.kv(hn).view(b, 1, 2, att.h, att.dk).permute(2, 0, 3, 1, 4)
            if state["self_k"][i] is not None:
                k = torch.cat([state["self_k"][i], k], 2)
                v = torch.cat([state["self_v"][i], v], 2)
            state["self_k"][i], state["self_v"][i] = k, v
            dist = (pos - torch.arange(pos + 1, device=x_t.device)).float()
            sbias = (-self.slopes.to(x_t.device)[:, None] * dist)[None, :, None, :]
            scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(att.dk) + sbias
            out = (scores.softmax(-1).to(v.dtype) @ v).transpose(1, 2).reshape(b, 1, -1)
            h = h + att.o(out)
            ca = blk.cross
            qn = ca.q(blk.n2(h)).view(b, 1, ca.h, ca.dk).transpose(1, 2)
            ck, cv = state["cross"][i]
            cs = (qn.float() @ ck.float().transpose(-1, -2)) / math.sqrt(ca.dk) + cbias
            w = torch.nan_to_num(cs.softmax(-1))
            if i == self.align_layer:
                align = w.mean(1)[:, 0]
            h = h + ca.o((w.to(cv.dtype) @ cv).transpose(1, 2).reshape(b, 1, -1))
            h = h + blk.ff(blk.n3(h))
            if i == self.align_layer and state["chars"] is not None:
                if self.gauss:
                    phi, phin, state["kappa"] = self.window(h, state["kappa"], state["pad"])
                    align = phin[:, 0]
                    ctx = phi @ state["chars"]  # (B, 1, d)
                else:
                    ctx = (align[:, None] @ state["chars"])  # (B, 1, d)
                h = h + self.ctx_mid(ctx)
        state["pos"] = pos + 1
        hn = self.dec_norm(h)
        if state["chars"] is not None:
            hn = hn + self.ctx_head(ctx)
        out = self.head(hn).float()
        kc = self.components
        pi, mu, sd, ro, pen, stop = out.split([kc, 2 * kc, 2 * kc, kc, 1, 1], -1)
        return (pi, mu, sd, ro, pen), stop.squeeze(-1), align


def guided_attention_weights(lengths, text_lengths, t, u, g=0.2):
    tt = torch.arange(t, device=lengths.device)[None, :, None] / lengths[:, None, None].clamp_min(1)
    uu = torch.arange(u, device=lengths.device)[None, None, :] / text_lengths[:, None, None].clamp_min(1)
    return 1.0 - torch.exp(-((uu - tt) ** 2) / (2 * g * g))


def shuffled_text_like(text):
    """Length-matched permutation of each row's characters (same multiset), on text.device."""
    shuf = text.clone()
    for r in range(text.size(0)):
        n_u = int(text[r].sum())
        perm = torch.randperm(n_u, device=text.device)
        shuf[r, :n_u] = text[r, :n_u][perm]
    return shuf


def transformer_loss(model, x, text, y, mask, complete, ga_weight=1.0, g=0.2, noise_std=0.0,
                     hinge_weight=0.0, hinge_margin=0.1):
    """complete: (B,) bool — confirmed-complete line (len < cache cap); cap-length rows are
    treated as truncated: their final point carries a synthetic lift and is excluded from
    the MDN/pen loss, and they get no stop or guided-attention loss.

    Stop head: trained only on real pen-lift points of complete lines (positive = final
    point). Guided attention: per query, sum over valid text positions of A*W, averaged
    over valid queries of complete lines. Masked terms stay graph-connected.
    noise_std: Gaussian noise on input (dx, dy) of real previous points (not the zero start).
    """
    if noise_std > 0 and model.training:
        noise = torch.randn_like(x[..., :2]) * noise_std
        prev_valid = F.pad(mask[:, :-1], (1, 0), value=False)  # x[t] = y[t-1]; x[0] is the start token
        x = torch.cat([x[..., :2] + noise * prev_valid[..., None], x[..., 2:]], -1)
    raw, stop_logit, align = model(x, text)
    b = x.size(0)
    rows = torch.arange(b, device=x.device)
    lengths = mask.sum(1)
    last = (lengths - 1).clamp_min(0)
    synthetic_end = torch.zeros_like(mask)
    synthetic_end[rows, last] = ~complete
    nll_mask = mask & ~synthetic_end
    sums, count = log_likelihood(raw, y, nll_mask)
    nll = sums.sum() / count.clamp_min(1)
    tokens = model.tokens_from_onehot(text)
    text_lengths = tokens.ne(0).sum(1)
    stop_target = torch.zeros_like(stop_logit)
    stop_target[rows, last] = 1.0
    stop_mask = mask & complete[:, None] & (y[..., 2] > 0.5)
    stop_bce = F.binary_cross_entropy_with_logits(stop_logit, stop_target, reduction="none")
    stop_loss = (stop_bce * stop_mask).sum() / stop_mask.sum().clamp_min(1)
    ga_mask = (mask & complete[:, None])[..., None] & tokens.ne(0)[:, None, :]
    W = guided_attention_weights(lengths.float(), text_lengths.float(), x.size(1), tokens.size(1), g)
    cross = model.last_cross.mean(0)  # guide every cross-attention layer (mean over layers)
    ga = (cross * W * ga_mask).sum() / ga_mask.any(-1).sum().clamp_min(1)
    total = nll + stop_loss + ga_weight * ga
    gap_term = torch.zeros((), device=x.device)
    if hinge_weight > 0 and model.training:
        # Direct pressure to use the text: real text must beat length-matched shuffled text by a margin.
        raw_s, _, _ = model(x, shuffled_text_like(text))
        sums_s, count_s = log_likelihood(raw_s, y, nll_mask)
        nll_s = sums_s.sum() / count_s.clamp_min(1)
        gap_term = F.relu(hinge_margin - (nll_s - nll))
        total = total + hinge_weight * gap_term
    return dict(total=total, gap_term=gap_term, nll=nll, xy=sums[0] / count, pen=sums[1] / count, stop=stop_loss, ga=ga,
                align=align.detach(), stop_logit=stop_logit.detach(), stop_mask=stop_mask, stop_target=stop_target)
