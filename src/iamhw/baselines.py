"""Graves' monotonic attention, a causal Transformer, and a latent denoiser."""


import math
import torch
from torch import nn
from torch.nn import functional as F


class Conditions(nn.Module):
    def __init__(self, vocab, width=96):
        super().__init__()
        self.text = nn.Embedding(vocab, width, padding_idx=0)
        self.positions = nn.Embedding(512, width)
        self.style = nn.Sequential(nn.Conv1d(3, width, 5, padding=2), nn.GELU(),
                                   nn.Conv1d(width, width, 5, padding=2), nn.GELU(),
                                   nn.AdaptiveAvgPool1d(1), nn.Flatten())

    def forward(self, text, reference):
        pos = torch.arange(text.size(1), device=text.device)
        return self.text(text) + self.positions(pos), self.style(reference.transpose(1, 2))


class Graves(nn.Module):
    """Two recurrent layers and the forward Gaussian window of Graves (2013)."""
    def __init__(self, vocab, width=96, windows=5):
        super().__init__()
        self.conditions = Conditions(vocab, width)
        self.recurrent = nn.LSTM(4 + width, width, batch_first=True)
        self.window = nn.Linear(width, windows * 3)
        self.decode = nn.LSTM(width * 3, width, batch_first=True)
        self.head = nn.Linear(width, 6 * 10 + 2)

    def forward(self, strokes, text, reference, *_):
        chars, style = self.conditions(text, reference)
        style = style[:, None].expand(-1, strokes.size(1), -1)
        h, _ = self.recurrent(torch.cat((strokes, style), dim=-1))
        amplitude, precision, step = self.window(h).chunk(3, dim=-1)
        centers = (F.softplus(step) * 0.065).cumsum(dim=1)
        positions = torch.arange(text.size(1), device=text.device)
        logits = amplitude[..., None] - F.softplus(precision)[..., None] * (centers[..., None] - positions).square()
        attention = logits.logsumexp(dim=2).masked_fill(text[:, None] == 0, -torch.inf).softmax(-1)
        decoded, _ = self.decode(torch.cat((h, attention @ chars, style), dim=-1))
        return self.head(decoded)


class AttentionModel(nn.Module):
    def __init__(self, vocab, diffusion=False, width=96):
        super().__init__()
        self.conditions = Conditions(vocab, width)
        self.diffusion = diffusion
        self.position = nn.Embedding(2048, width)
        if diffusion:
            self.time = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.input = nn.Linear(128 if diffusion else 4, width)
        layer = nn.TransformerDecoderLayer(width, 4, width * 3, 0.05, batch_first=True, norm_first=True)
        self.layers = nn.TransformerDecoder(layer, 3, norm=nn.LayerNorm(width))
        self.head = nn.Linear(width, 128 if diffusion else 62)

    def forward(self, strokes, text, reference, padding=None, timestep=None):
        chars, style = self.conditions(text, reference)
        positions = torch.arange(strokes.size(1), device=strokes.device)
        x = self.input(strokes) + self.position(positions)
        causal = None
        if self.diffusion:
            frequencies = torch.exp(-math.log(10000) * torch.arange(x.shape[-1] // 2, device=x.device) / (x.shape[-1] // 2))
            angles = timestep[:, None] * frequencies
            x = x + self.time(torch.cat((angles.cos(), angles.sin()), dim=-1))[:, None]
        else:
            causal = torch.ones((len(positions), len(positions)), device=x.device, dtype=torch.bool).triu(1)
        memory = torch.cat((chars, style[:, None]), dim=1)
        mask = F.pad(text == 0, (0, 1), value=False)
        h = self.layers(x, memory, tgt_mask=causal, tgt_key_padding_mask=padding,
                        memory_key_padding_mask=mask)
        return self.head(h)


def mixture(raw):
    weights, dx, dy, sx, sy, corr = raw[..., :-2].chunk(6, dim=-1)
    centers = torch.stack((dx, dy), dim=-1)
    sigma = F.softplus(torch.stack((sx, sy), dim=-1)) + 0.003
    return weights, centers, sigma, corr.tanh() * 0.99, raw[..., -2:]


def stroke_loss(raw, target, mask):
    weights, centers, sigma, rho, events = mixture(raw.float())
    dx, dy = ((target[..., None, :2] - centers) / sigma).unbind(-1)
    remaining = 1 - rho.square()
    log_density = (-math.log(2 * math.pi) - sigma.log().sum(-1) - 0.5 * remaining.log()
                   - (dx.square() + dy.square() - 2 * rho * dx * dy) / (2 * remaining))
    nll = -(weights.log_softmax(-1) + log_density).logsumexp(-1)
    event_loss = F.binary_cross_entropy_with_logits(events, target[..., 2:],
                 pos_weight=events.new_tensor([8.0, 20.0]), reduction="none")
    values = torch.cat((nll[..., None], event_loss), dim=-1)[mask].mean(0)
    return values.sum(), values
