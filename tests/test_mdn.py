import math

import numpy as np
import torch

from iamhw.graves import log_likelihood


def _raw(b, t, k, scale=0.5):
    return (torch.randn(b, t, k), torch.randn(b, t, 2 * k) * scale, torch.randn(b, t, 2 * k) * scale,
            torch.randn(b, t, k) * scale, torch.randn(b, t, 1))


def _targets(b, t):
    y = torch.randn(b, t, 3)
    y[..., 2] = (torch.rand(b, t) > 0.7).float()
    return y


def test_log_likelihood_finite_multi_component():
    raw, y = _raw(2, 12, 5), _targets(2, 12)
    mask = torch.ones(2, 12, dtype=torch.bool)
    mask[1, 8:] = False
    sums, count = log_likelihood(raw, y, mask)
    assert sums.shape == (2,) and torch.isfinite(sums).all()
    assert int(count) == int(mask.sum())


def test_log_likelihood_ignores_masked_points():
    raw, y = _raw(1, 10, 3), _targets(1, 10)
    mask = torch.zeros(1, 10, dtype=torch.bool)
    mask[0, :6] = True
    full, _ = log_likelihood(raw, y, mask)
    y2 = y.clone()
    y2[0, 6:] = 1e6  # garbage in masked region must not matter
    again, _ = log_likelihood(raw, y2, mask)
    torch.testing.assert_close(full, again)


def test_log_likelihood_matches_direct_gaussian_one_component():
    b, t, k = 2, 7, 1
    raw, y = _raw(b, t, k), _targets(b, t)
    mask = torch.ones(b, t, dtype=torch.bool)
    sums, count = log_likelihood(raw, y, mask)

    pi, means, log_sigma, rho_raw, pen = (v.double().numpy() for v in raw)
    yy = y.double().numpy()
    mx, my = means[..., 0], means[..., 1]
    sx, sy = np.exp(log_sigma[..., 0]), np.exp(log_sigma[..., 1])
    rho = np.clip(np.tanh(rho_raw[..., 0]), -0.995, 0.995)
    zx, zy = (yy[..., 0] - mx) / sx, (yy[..., 1] - my) / sy
    z = zx ** 2 + zy ** 2 - 2 * rho * zx * zy
    pdf = np.exp(-z / (2 * (1 - rho ** 2))) / (2 * math.pi * sx * sy * np.sqrt(1 - rho ** 2))
    expected_xy = -np.log(pdf).sum()  # single component: mixture weight is exactly 1
    logit, target = pen[..., 0], yy[..., 2]
    bce = np.log1p(np.exp(-np.abs(logit))) + np.maximum(logit, 0) - logit * target
    assert math.isclose(float(sums[0]), expected_xy, rel_tol=1e-4)
    assert math.isclose(float(sums[1]), float(bce.sum()), rel_tol=1e-4)
    assert int(count) == b * t


def test_log_likelihood_has_gradients():
    raw = tuple(v.requires_grad_() for v in _raw(1, 6, 4))
    sums, count = log_likelihood(raw, _targets(1, 6), torch.ones(1, 6, dtype=torch.bool))
    (sums.sum() / count).backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in raw)
