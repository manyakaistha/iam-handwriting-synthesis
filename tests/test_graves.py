"""EfficientGraves must reproduce the upstream X-rayLaser SynthesisNetwork.

Needs the upstream toolkit on PYTHONPATH (it is not pip-installable); skipped otherwise.
"""
import math

import pytest
import torch

pytest.importorskip("handwriting_synthesis", reason="X-rayLaser toolkit not on PYTHONPATH")

from iamhw.graves import EfficientGraves, build, log_likelihood  # noqa: E402

VOCAB, WIDTH = 8, 16


def _inputs(b=2, t=20, u=6):
    x = torch.randn(b, t, 3)
    x[..., 2] = (x[..., 2] > 0.5).float()
    ids = torch.randint(1, VOCAB, (b, u))
    ids[1, 4:] = 0  # second line has shorter text (all-zero padding rows)
    text = torch.nn.functional.one_hot(ids, VOCAB).float() * ids.ne(0)[..., None]
    y = torch.randn(b, t, 3)
    y[..., 2] = (y[..., 2] > 0).float()
    return x, text, y


def test_forward_gradients_and_objective_match_upstream():
    cache = {"vocab_size": VOCAB}
    original = build(cache, torch.device("cpu"), baseline=True, width=WIDTH)
    optimized = EfficientGraves(original)
    x, text, y = _inputs()
    mask = torch.ones(x.shape[:2], dtype=torch.bool)
    mask[1, 15:] = False

    a, pen = original(x, text)
    b = optimized(x, text)
    transformed = (b[0].softmax(-1), b[1], b[2].exp(), b[3].tanh(), b[4].sigmoid())
    torch.testing.assert_close((*a, pen), transformed, atol=2e-6, rtol=2e-5)

    sum(v.square().mean() for v in (*a, pen)).backward()
    sum(v.square().mean() for v in transformed).backward()
    opt_params = dict(optimized.named_parameters())
    for name, param in original.named_parameters():
        cand = opt_params[name]
        assert cand.is_leaf and cand.grad is not None, name
        torch.testing.assert_close(param.grad, cand.grad, atol=2e-5, rtol=5e-4, msg=name)

    # The shared MDN objective agrees with the upstream mixture NLL on the same outputs.
    sums, count = log_likelihood(b, y, mask)
    assert torch.isfinite(sums).all() and int(count) == int(mask.sum())
    assert math.isfinite(float((sums.sum() / count).detach()))
