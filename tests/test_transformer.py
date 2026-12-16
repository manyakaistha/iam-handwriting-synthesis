import pytest
import torch

from iamhw.transformer import HandwritingTransformer, transformer_loss

V = 12  # vocab incl. padding index 0


def tiny(gauss=False, char_readout=False):
    torch.manual_seed(1)
    m = HandwritingTransformer(V, d=32, heads=4, enc_layers=1, dec_layers=1, ffn=64, dropout=0.0,
                               components=3, align_layer=0, prenet_dropout=0.0,
                               char_readout=char_readout, gauss=gauss, gauss_components=2)
    return m.eval()


def onehot(ids):
    """ids: list of lists of token ids in 1..V-1; right-padded with all-zero rows."""
    u = max(len(r) for r in ids)
    out = torch.zeros(len(ids), u, V)
    for i, r in enumerate(ids):
        for j, c in enumerate(r):
            out[i, j, c] = 1.0
    return out


def strokes(b, t):
    x = torch.randn(b, t, 3)
    x[..., 2] = (x[..., 2] > 0).float()
    return x


def flat(raw, stop):
    return torch.cat([*raw, stop[..., None]], -1)


CONFIGS = [dict(gauss=True), dict(gauss=False), dict(gauss=False, char_readout=True)]


@pytest.mark.parametrize("cfg", CONFIGS)
def test_causality(cfg):
    m, text, t = tiny(**cfg), onehot([[1, 2, 3, 4, 5]]), 30
    x = strokes(1, t)
    with torch.no_grad():
        a = flat(*m(x, text)[:2])
        x2 = x.clone()
        x2[:, 20:] = torch.randn(1, t - 20, 3)  # perturb the future only
        b = flat(*m(x2, text)[:2])
    torch.testing.assert_close(a[:, :20], b[:, :20], atol=1e-6, rtol=1e-5)
    assert not torch.allclose(a[:, 20:], b[:, 20:])


@pytest.mark.parametrize("cfg", CONFIGS)
def test_padded_batch_equals_single(cfg):
    m = tiny(**cfg)
    short, long_ = [1, 2, 3], [4, 5, 6, 7, 8, 9]
    t_short, t_long = 18, 30
    x_s, x_l = strokes(1, t_short), strokes(1, t_long)
    with torch.no_grad():
        ref = flat(*m(x_s, onehot([short]))[:2])
        xb = torch.zeros(2, t_long, 3)
        xb[0, :t_short], xb[1] = x_s[0], x_l[0]
        batch = flat(*m(xb, onehot([short, long_]))[:2])  # short line: padded text AND padded strokes
        ref_long = flat(*m(x_l, onehot([long_]))[:2])
    torch.testing.assert_close(batch[0, :t_short], ref[0], atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(batch[1], ref_long[0], atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("cfg", CONFIGS)
def test_kv_step_equals_forward(cfg):
    m, text, t = tiny(**cfg), onehot([[1, 2, 3, 4, 5, 6]]), 24
    x = strokes(1, t)
    with torch.no_grad():
        full = flat(*m(x, text)[:2])
        tokens = m.tokens_from_onehot(text)
        mem, pad = m.encode(tokens)
        state = m.init_state(mem, pad, tokens)
        steps = []
        for i in range(t):
            raw, stop, _ = m.step(x[:, i:i + 1], state)
            steps.append(flat(raw, stop))
    torch.testing.assert_close(torch.cat(steps, 1), full, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("cfg", CONFIGS)
def test_loss_finite_with_gradients(cfg):
    m = tiny(**cfg)
    m.train()
    b, t = 2, 25
    text = onehot([[1, 2, 3, 4], [5, 6, 7, 8, 9, 10]])
    x, y = strokes(b, t), strokes(b, t)
    mask = torch.ones(b, t, dtype=torch.bool)
    mask[0, 18:] = False
    complete = torch.tensor([True, False])
    out = transformer_loss(m, x, text, y, mask, complete, hinge_weight=0.5, noise_std=0.01)
    assert torch.isfinite(out["total"])
    out["total"].backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0
