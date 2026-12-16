"""Forward passes of the diffusion-side models at tiny sizes.

The notebook classes (InkVAE, LatentDiT) are exercised at reduced width and depth only: the
published config (d_model 384, 12 layers) is too heavy for a CI-sized synthetic test, and the
parameter shapes that matter are determined by the config values passed in.
"""
import pytest
import torch

from iamhw.baselines import AttentionModel
from iamhw.diffusion import inkvae as inkvae_mod
from iamhw.diffusion import latent_dit as dit_mod

TINY_DIT = dict(d_model=32, nhead=4, num_dit_layers=1, num_local_style_tokens=3, latent_dim=128)


def test_attention_model_diffusion_forward():
    vocab, b, t, u = 10, 2, 12, 5
    m = AttentionModel(vocab, diffusion=True, width=32).eval()
    text = torch.randint(1, vocab, (b, u))
    text[1, 4:] = 0
    noisy = torch.randn(b, t, 128)
    ref = torch.randn(b, 16, 3)
    with torch.no_grad():
        out = m(noisy, text, ref, timestep=torch.tensor([3.0, 500.0]))
    assert out.shape == (b, t, 128) and torch.isfinite(out).all()


def test_attention_model_diffusion_timestep_conditioning():
    m = AttentionModel(10, diffusion=True, width=32).eval()
    text, noisy, ref = torch.randint(1, 10, (1, 4)), torch.randn(1, 8, 128), torch.randn(1, 8, 3)
    with torch.no_grad():
        a = m(noisy, text, ref, timestep=torch.tensor([1.0]))
        b = m(noisy, text, ref, timestep=torch.tensor([900.0]))
    assert not torch.allclose(a, b)


@pytest.mark.parametrize("mod", [inkvae_mod, dit_mod])
def test_inkvae_roundtrip_shapes(mod):
    vae = mod.InkVAE().eval()
    x = torch.randn(2, 16, 4)  # length divisible by the 4x downsample factor
    with torch.no_grad():
        mu, logvar = vae.encode(x)
        pi, m, sig, rho, pen, eos = vae.decode(mu)
    assert mu.shape == logvar.shape == (2, 4, 128)
    assert pi.shape == (2, 16, 20) and m.shape == sig.shape == (2, 16, 20, 2)
    assert rho.shape == (2, 16, 20) and pen.shape == eos.shape == (2, 16, 1)
    assert all(torch.isfinite(v).all() for v in (pi, m, sig, rho, pen, eos))


def test_inkvae_loss_and_reparameterize():
    vae = inkvae_mod.InkVAE().eval()
    cfg = inkvae_mod.CONFIG
    x = torch.randn(2, 16, 4)
    x[..., 2:] = x[..., 2:].gt(0).float()
    with torch.no_grad():
        mu, logvar = vae.encode(x)
        z = vae.reparameterize(mu, logvar)
        pi, m, sig, rho, pen, eos = vae.decode(z)
        mask = torch.ones(2, 16)
        total, nll, _, _ = inkvae_mod.mdn_loss(pi, m, sig, rho, x[..., :2], pen, x[..., 2:3], eos, x[..., 3:4],
                                               mask, torch.device("cpu"), cfg)
    assert z.shape == mu.shape and torch.isfinite(total) and torch.isfinite(nll)


def test_latent_dit_forward_and_masks():
    vocab, b = 10, 2
    dit = dit_mod.LatentDiT(vocab, TINY_DIT).eval()
    zt = torch.randn(b, 6, 128)
    t = torch.tensor([10, 900])
    text = torch.randint(1, vocab, (b, 5))
    text[1, 3:] = 0
    ref = torch.randn(b, 14, 3)
    with torch.no_grad():
        out = dit(zt, t, text, ref, text.eq(0), torch.zeros(b, 6, dtype=torch.bool))
    assert out.shape == zt.shape and torch.isfinite(out).all()


def test_latent_dit_trains_one_step():
    dit = dit_mod.LatentDiT(10, TINY_DIT)
    zt, text, ref = torch.randn(1, 4, 128), torch.randint(1, 10, (1, 3)), torch.randn(1, 8, 3)
    out = dit(zt, torch.tensor([5]), text, ref, text.eq(0))
    out.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in dit.parameters() if p.grad is not None)
