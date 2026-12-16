"""Text-aligned next-stroke models with a common Gaussian mixture output."""


import torch
from torch import nn
from torch.nn import functional as F

from .baselines import Conditions, mixture


class GravesWindow(nn.Module):
    def __init__(self, width, components=10):
        super().__init__()
        self.project = nn.Linear(width, 3 * components)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, hidden, tokens, previous=None):
        amplitude, precision, pace = self.project(hidden).float().chunk(3, dim=-1)
        progress = (F.softplus(pace) * 0.08).cumsum(dim=1)
        if previous is not None:
            progress = progress + previous
        position = torch.arange(tokens.shape[1], device=tokens.device)
        log_window = amplitude[..., None] - F.softplus(precision)[..., None] * (progress[..., None] - position).square()
        attention = log_window.logsumexp(dim=-2).masked_fill(tokens[:, None] == 0, -torch.inf).softmax(-1)
        return attention, progress


class AlignedGraves(nn.Module):
    """Graves' recurrent character window, input skips, and three LSTM layers."""
    def __init__(self, vocab, width=128):
        super().__init__()
        self.condition = Conditions(vocab, width)
        self.first = nn.LSTMCell(4 + 2 * width, width)
        self.window = GravesWindow(width)
        self.second = nn.LSTM(4 + 3 * width, width, batch_first=True)
        self.third = nn.LSTM(4 + 3 * width, width, batch_first=True)
        self.head = nn.Linear(3 * width, 122)

    def predict(self, points, text, ref, state=None):
        chars, style = self.condition(text, ref)
        if state is None:
            h1 = torch.zeros_like(style)
            c1 = torch.zeros_like(h1)
            context, progress, h2, h3 = chars[:, 0], None, None, None
        else:
            h1, c1, context, progress, h2, h3 = state
        first, attended, attention = [], [], []
        for point in points.unbind(1):
            h1, c1 = self.first(torch.cat((point, context, style), dim=-1), (h1, c1))
            weights, progress = self.window(h1[:, None], text, progress)
            context = (weights.to(chars.dtype) @ chars)[:, 0]
            first.append(h1)
            attended.append(context)
            attention.append(weights)
        h = torch.stack(first, dim=1)
        common = (points, torch.stack(attended, dim=1), style[:, None].expand_as(h))
        two, h2 = self.second(torch.cat((*common, h), dim=-1), h2)
        three, h3 = self.third(torch.cat((*common, two), dim=-1), h3)
        raw = self.head(torch.cat((h, two, three), dim=-1))
        state = (h1, c1, context, progress, h2, h3)
        return raw, torch.cat(attention, dim=1), state

    def forward(self, points, text, ref, padding=None):
        return self.predict(points, text, ref)[0]


class AlignedTransformer(nn.Module):
    """Causal stroke attention with a forward-only character window."""
    def __init__(self, vocab, width=128):
        super().__init__()
        self.condition = Conditions(vocab, width)
        self.position = nn.Embedding(2048, width)
        self.input = nn.Linear(4, width)
        self.window = GravesWindow(width)
        layer = nn.TransformerEncoderLayer(width, 4, 3 * width, batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 122))

    def predict(self, points, text, ref, padding=None):
        chars, style = self.condition(text, ref)
        positions = torch.arange(points.size(1), device=points.device)
        h = self.input(points) + self.position(positions) + style[:, None]
        # Per-position window increments depend only on the current/past inputs.
        attention, _ = self.window(h, text)
        h = h + attention.to(chars.dtype) @ chars
        mask = torch.ones((len(positions), len(positions)), device=points.device, dtype=torch.bool).triu(1)
        return self.head(self.layers(h, mask=mask, src_key_padding_mask=padding)), attention

    def forward(self, points, text, ref, padding=None):
        return self.predict(points, text, ref, padding)[0]


def draw_stroke(raw, rng, bias=None):
    """Use the mode or a seedable Graves-biased bivariate sample."""
    weights, centers, sigma, rho, events = mixture(raw.float())
    if bias is None:
        idx = weights.argmax(-1)
    else:
        idx = torch.multinomial((weights * (1 + bias)).softmax(-1), 1, generator=rng).squeeze(-1)
    rows = torch.arange(len(weights), device=weights.device)
    xy = centers[rows, idx]
    probabilities = events.sigmoid()
    if bias is None:
        pen = probabilities[:, :1] > 0.5
    else:
        noise = torch.randn(xy.shape, device=xy.device, generator=rng)
        corr = rho[rows, idx]
        related = torch.stack((noise[:, 0], corr * noise[:, 0] + (1 - corr.square()).sqrt() * noise[:, 1]), dim=-1)
        xy = xy + sigma[rows, idx] * related * torch.exp(xy.new_tensor(-bias))
        pen = torch.rand(probabilities[:, :1].shape, generator=rng, device=xy.device) < probabilities[:, :1]
    return torch.cat((xy, pen, probabilities[:, 1:] > 0.5), dim=-1)


@torch.no_grad()
def decode(model, text, ref, length, rng, bias=None):
    """Collect raw strokes and character attention for any rollout mode."""
    trace = ref.new_zeros((1, length + 1, 4))
    state = None
    attention = []
    for t in range(length):
        if isinstance(model, AlignedGraves):
            logits, align, state = model.predict(trace[:, t:t+1], text, ref, state)
        else:
            logits, align = model.predict(trace[:, :t+1], text, ref)
        attention.append(align[0, -1])
        trace[:, t + 1] = draw_stroke(logits[:, -1], rng, bias)
    return trace[0, 1:], torch.stack(attention)
