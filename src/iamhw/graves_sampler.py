"""Unified Graves autoregressive sampler, stop rule, primer, and canonical renderer."""


import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from .data import ARCHIVE_MEAN, ARCHIVE_STD, to_raw_strokes


def _ensure_xray_on_path(upstream_dir: Path | None):
    if upstream_dir is not None:
        s = str(Path(upstream_dir).resolve())
        if s not in sys.path:
            sys.path.insert(0, s)


def encode_prompt(text: str, charset: str, append_space: bool = True) -> tuple[torch.Tensor, str]:
    """One-hot encode text matching cached_iam.py (index 0 = all-zeros OOV/pad)."""
    vocab = {ch: idx + 1 for idx, ch in enumerate(charset)}
    encoded_str = text + " " if append_space else text
    ids = torch.tensor([vocab.get(ch, 0) for ch in encoded_str], dtype=torch.long)
    one_hot = F.one_hot(ids, len(charset) + 1).float() * ids.ne(0)[..., None]
    return one_hot.unsqueeze(0), encoded_str


def map_to_charset(text: str, charset: str) -> tuple[str, list[dict]]:
    """Map characters outside charset cleanly and record every substitution."""
    allowed = set(charset)
    replacements = {
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-", "\u2026": "...", "\t": " ", "\n": " ",
    }
    out = []
    mapped = []
    for pos, ch in enumerate(text):
        if ch in allowed:
            out.append(ch)
        elif ch in replacements and all(c in allowed for c in replacements[ch]):
            rep = replacements[ch]
            out.append(rep)
            mapped.append({"pos": pos, "orig": ch, "mapped": rep})
        elif ch.lower() in allowed:
            rep = ch.lower()
            out.append(rep)
            mapped.append({"pos": pos, "orig": ch, "mapped": rep})
        elif ch.upper() in allowed:
            rep = ch.upper()
            out.append(rep)
            mapped.append({"pos": pos, "orig": ch, "mapped": rep})
        else:
            rep = " " if " " in allowed else ""
            out.append(rep)
            mapped.append({"pos": pos, "orig": ch, "mapped": rep})
    return "".join(out), mapped


class GravesSampler:
    """Sampling wrapper supporting upstream Epoch_46 and our trained checkpoints."""

    def __init__(self, model, charset: str, raw_from_norm, norm_from_raw, device: torch.device, source_kind: str):
        self.model = model
        self.charset = charset
        self.raw_from_norm = raw_from_norm
        self.norm_from_raw = norm_from_raw
        self.device = device
        self.source_kind = source_kind

    @classmethod
    def from_epoch46(cls, upstream_dir: Path, device: str | torch.device = "cpu"):
        upstream_dir = Path(upstream_dir)
        _ensure_xray_on_path(upstream_dir)
        from handwriting_synthesis.models import SynthesisNetwork

        dev = torch.device(device)
        ckpt_dir = upstream_dir / "checkpoints" / "Epoch_46"
        meta = json.loads((ckpt_dir / "meta.json").read_text())
        charset = meta["charset"]
        mu = np.asarray(meta["mu"][:2], dtype=np.float64)
        sd = np.asarray(meta["std"][:2], dtype=np.float64)
        model = SynthesisNetwork(3, 400, len(charset) + 1, dev, bias=None).to(dev)
        state = torch.load(ckpt_dir / "model.pt", map_location=dev, weights_only=True)
        model.load_state_dict(state)
        model.eval()

        def raw_from_norm(arr: np.ndarray) -> np.ndarray:
            out = np.asarray(arr, dtype=np.float64).copy()
            out[:, :2] = out[:, :2] * sd + mu
            return out

        def norm_from_raw(arr: np.ndarray) -> np.ndarray:
            out = np.asarray(arr, dtype=np.float64).copy()
            out[:, :2] = (out[:, :2] - mu) / sd
            return out

        return cls(model, charset, raw_from_norm, norm_from_raw, dev, "epoch46")

    @classmethod
    def from_checkpoint(cls, ckpt_path: Path, upstream_dir: Path | None = None,
                        device: str | torch.device = "cpu"):
        _ensure_xray_on_path(upstream_dir)
        from handwriting_synthesis.models import SynthesisNetwork

        dev = torch.device(device)
        state = torch.load(ckpt_path, map_location=dev, weights_only=False)
        charset = state["charset"]
        mean = np.asarray(state["mean"], dtype=np.float64)
        std = np.asarray(state["std"], dtype=np.float64)
        width = int(state.get("config", {}).get("width", 400))
        model = SynthesisNetwork(3, width, len(charset) + 1, dev, bias=None).to(dev)
        model.load_state_dict(state["model"])
        model.eval()

        def raw_from_norm(arr: np.ndarray) -> np.ndarray:
            return to_raw_strokes(np.asarray(arr, dtype=np.float64), mean, std)

        def norm_from_raw(arr: np.ndarray) -> np.ndarray:
            out = np.asarray(arr, dtype=np.float64).copy()
            archive_norm = (out[:, :2] - ARCHIVE_MEAN) / ARCHIVE_STD
            out[:, :2] = (archive_norm - mean) / std
            return out

        return cls(model, charset, raw_from_norm, norm_from_raw, dev, "trained")

    def _window_step(self, h1_flat: torch.Tensor, c: torch.Tensor, prev_k: torch.Tensor):
        w_mod = self.model.window
        alpha = torch.exp(w_mod.alpha(h1_flat))
        beta = torch.exp(w_mod.beta(h1_flat))
        k_new = prev_k + torch.exp(w_mod.k(h1_flat))
        u = c.size(1)
        pos = torch.arange(u, device=alpha.device, dtype=alpha.dtype)
        densities = alpha[..., None] * torch.exp(-beta[..., None] * (k_new[..., None] - pos).square())
        phi = densities.sum(dim=1).unsqueeze(1)  # (1, 1, U)
        w = torch.bmm(phi, c)  # (1, 1, vocab)
        return phi, w, alpha, beta, k_new

    def _sample_mdn(self, h_cat: torch.Tensor, bias: float | None, pen_mode: str,
                    stochastic: bool, gen: torch.Generator) -> tuple[torch.Tensor, float]:
        mix = self.model.mixture
        pi_hat = mix.pi(h_cat).float()
        mu = mix.mu(h_cat).float()
        sd_hat = mix.sd(h_cat).float()
        ro_hat = mix.ro(h_cat).float()
        eos_hat = mix.eos(h_cat).float()

        b = 0.0 if bias is None else float(bias)
        pi = F.softmax(pi_hat * (1.0 + b), dim=-1)[0, 0]
        sd = torch.exp((sd_hat - b).clamp(min=math.log(1e-4), max=12.0))[0, 0]
        mu = mu[0, 0]
        ro = torch.tanh(ro_hat).clamp(-0.995, 0.995)[0, 0]
        eos_p = float(torch.sigmoid(eos_hat)[0, 0, 0].item())

        k_comp = pi.numel()
        if stochastic:
            comp = int(torch.multinomial(pi, 1, generator=gen).item())
            z1 = float(torch.randn((), generator=gen, device=pi.device).item())
            z2 = float(torch.randn((), generator=gen, device=pi.device).item())
            r = float(ro[comp].item())
            sx = float(sd[comp].item())
            sy = float(sd[comp + k_comp].item())
            dx = float(mu[comp].item()) + sx * z1
            dy = float(mu[comp + k_comp].item()) + sy * (r * z1 + math.sqrt(max(1e-8, 1.0 - r * r)) * z2)
        else:
            comp = int(pi.argmax().item())
            dx = float(mu[comp].item())
            dy = float(mu[comp + k_comp].item())

        if pen_mode == "bernoulli" and stochastic:
            eos_flag = 1.0 if float(torch.rand((), generator=gen, device=pi.device).item()) < eos_p else 0.0
        else:
            eos_flag = 1.0 if eos_p > 0.5 else 0.0
        return torch.tensor([dx, dy, eos_flag], dtype=torch.float32, device=self.device), eos_p

    @torch.no_grad()
    def sample(
        self,
        prompt: str,
        bias: float | None = 1.0,
        seed: int = 17,
        pen_mode: str = "bernoulli",
        stochastic: bool = True,
        max_steps: int | None = None,
        primer_raw: np.ndarray | None = None,
        primer_text: str | None = None,
    ) -> dict:
        """Autoregressively sample a handwriting line using the Graves bias and stop rule."""
        assert len(prompt) > 0
        if primer_raw is not None:
            assert primer_text is not None and len(primer_raw) > 0
            full_prompt = f"{primer_text} {prompt}"
        else:
            full_prompt = prompt

        clean_prompt, char_mappings = map_to_charset(full_prompt, self.charset)
        c_tensor, encoded_str = encode_prompt(clean_prompt, self.charset, append_space=True)
        c = c_tensor.to(self.device)
        u = c.size(1)
        last_idx = u - 1
        cap = max_steps if max_steps is not None else max(40, 40 * len(prompt))

        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(seed))

        h1_state = self.model.get_initial_states(1)
        h2_state = self.model.get_initial_states(1)
        h3_state = self.model.get_initial_states(1)
        w = self.model.get_initial_window(1)
        k = torch.zeros(1, self.model.gaussian_components, device=self.device, dtype=torch.float32)

        def step_once(x_in: torch.Tensor):
            nonlocal h1_state, h2_state, h3_state, w, k
            x_with_w = torch.cat([x_in, w], dim=-1)
            h1, h1_state = self.model.lstm1(x_with_w, h1_state)
            phi, w, alpha, beta, k = self._window_step(h1[:, 0], c, k)
            h2, h2_state = self.model.lstm2(torch.cat([x_in, h1, w], dim=-1), h2_state)
            h3, h3_state = self.model.lstm3(torch.cat([x_in, h2, w], dim=-1), h3_state)
            h_cat = torch.cat([h1, h2, h3], dim=-1)
            return h_cat, phi, alpha, beta, k

        x = torch.zeros(1, 1, 3, dtype=torch.float32, device=self.device)
        primer_len = 0
        if primer_raw is not None:
            primer_norm = torch.tensor(self.norm_from_raw(primer_raw), dtype=torch.float32, device=self.device)
            primer_len = len(primer_norm)
            # Feed (0,0,0) then primer[0..P-2], leaving x = primer[P-1] for the first free step.
            for t in range(primer_len):
                step_once(x)
                x = primer_norm[t].view(1, 1, 3)

        strokes, phis, kappas, alphas, betas, eos_probs = [], [], [], [], [], []
        stopped_cleanly = False
        first_end_phi_step = None
        for t in range(cap):
            h_cat, phi, alpha, beta, k_cur = step_once(x)
            phi_1d = phi[0, 0]
            argmax_pos = int(phi_1d.argmax().item())
            if first_end_phi_step is None and argmax_pos == last_idx:
                first_end_phi_step = t + 1
            x_next, eos_p = self._sample_mdn(h_cat, bias=bias, pen_mode=pen_mode, stochastic=stochastic, gen=gen)
            strokes.append(x_next)
            phis.append(phi_1d)
            kappas.append(k_cur[0])
            alphas.append(alpha[0])
            betas.append(beta[0])
            eos_probs.append(eos_p)
            if argmax_pos == last_idx and float(x_next[2].item()) > 0.5:
                stopped_cleanly = True
                break
            x = x_next.view(1, 1, 3)

        norm_arr = torch.stack(strokes, dim=0).cpu().numpy()
        raw_arr = self.raw_from_norm(norm_arr)
        raw_arr[:, 2] = norm_arr[:, 2]
        assert np.isfinite(raw_arr).all(), "Non-finite strokes generated"
        attn_arr = torch.stack(phis, dim=0).cpu().numpy()
        kappa_arr = torch.stack(kappas, dim=0).cpu().numpy()
        alpha_arr = torch.stack(alphas, dim=0).cpu().numpy()
        beta_arr = torch.stack(betas, dim=0).cpu().numpy()

        metrics = compute_stroke_metrics(raw_arr, prompt)
        a_end = alpha_arr[-1]
        k_end = kappa_arr[-1]
        b_end = beta_arr[-1]
        pos_u = np.arange(u, dtype=np.float64)
        dens_end = a_end[:, None] * np.exp(-b_end[:, None] * (k_end[:, None] - pos_u[None, :]) ** 2)
        mass_end = dens_end.sum(axis=1)
        phi_end = attn_arr[-1]
        phi_exp = float((phi_end * pos_u).sum() / max(1e-12, float(phi_end.sum()))) / max(1, u - 1)
        if float(mass_end.sum()) >= 1e-12:
            k_active = float((mass_end * k_end).sum() / float(mass_end.sum())) / u
        else:
            k_active = phi_exp
        k_alpha = float((a_end * k_end).sum() / max(1e-12, float(a_end.sum())))
        metrics.update(
            steps=len(raw_arr),
            cap=cap,
            stopped_cleanly=stopped_cleanly,
            hit_cap=not stopped_cleanly,
            first_end_phi_step=first_end_phi_step,
            encoded_prompt=encoded_str,
            char_mappings=char_mappings,
            primer_len=primer_len,
            eos_prob_mean=float(np.mean(eos_probs)),
            kappa_final_active_over_len=float(k_active),
            kappa_final_alpha_over_len=float(k_alpha / u),
            kappa_final_mean_over_len=float(k_end.mean() / u),
            phi_final_expected_over_len=phi_exp,
            phi_final_argmax_over_len=float(attn_arr[-1].argmax() / max(1, u - 1)),
        )
        return dict(
            strokes_raw=raw_arr,
            strokes_norm=norm_arr,
            attention=attn_arr,
            kappa=kappa_arr,
            beta=beta_arr,
            metrics=metrics,
        )


def compute_stroke_metrics(strokes_raw: np.ndarray, prompt: str) -> dict:
    """Compute points/char, lift rate, and baseline drift angle (positive = upward)."""
    n_pts = len(strokes_raw)
    n_chars = max(1, len(prompt))
    lifts = int((strokes_raw[:, 2] > 0.5).sum())
    xy = strokes_raw[:, :2].cumsum(0)
    # In IAM-OnDB raw deltas, +y is downward; flip y when computing geometric slope.
    y_up = -xy[:, 1]
    x_coord = xy[:, 0]
    x_var = float(np.var(x_coord))
    if n_pts >= 4 and x_var > 1e-6:
        slope = float(np.polyfit(x_coord, y_up, 1)[0])
        drift_deg = float(math.degrees(math.atan(slope)))
    else:
        drift_deg = 0.0
    width = float(x_coord.max() - x_coord.min()) if n_pts else 0.0
    height = float(xy[:, 1].max() - xy[:, 1].min()) if n_pts else 0.0
    return dict(
        points_per_char=float(n_pts / n_chars),
        lift_rate=float(lifts / max(1, n_pts)),
        lifts=lifts,
        ends_with_lift=bool(n_pts > 0 and strokes_raw[-1, 2] > 0.5),
        baseline_drift_deg=drift_deg,
        width_raw=width,
        height_raw=height,
    )


def render_strokes_image(
    strokes_raw: np.ndarray,
    target_height: int = 128,
    pad: int = 16,
    stroke_width: int = 3,
    supersample: int = 2,
    max_width: int = 2400,
) -> Image.Image:
    """Canonical anti-aliased line renderer used identically for real IAM, Epoch_46, and models."""
    xy = strokes_raw[:, :2].cumsum(0)
    if len(xy) == 0:
        return Image.new("RGB", (256, target_height), "white")
    # Prepend origin (0,0) only if first point isn't isolated, or draw directly from cumulative positions
    xmin, ymin = xy[:, 0].min(), xy[:, 1].min()
    xmax, ymax = xy[:, 0].max(), xy[:, 1].max()
    span_x = max(1e-3, float(xmax - xmin))
    span_y = max(40.0, float(ymax - ymin))

    inner_h = target_height - 2 * pad
    scale = inner_h / span_y
    if span_x * scale + 2 * pad > max_width:
        scale = (max_width - 2 * pad) / span_x

    img_w = max(64, int(math.ceil(span_x * scale + 2 * pad)))
    img_h = target_height

    ss = max(1, int(supersample))
    canvas_img = Image.new("L", (img_w * ss, img_h * ss), 255)
    draw = ImageDraw.Draw(canvas_img)

    # Center vertically inside [pad, target_height - pad]
    actual_h = (ymax - ymin) * scale
    y_off = pad + max(0.0, (inner_h - actual_h) / 2.0)
    px = (xy[:, 0] - xmin) * scale + pad
    py = (xy[:, 1] - ymin) * scale + y_off

    pts = np.stack([px, py], axis=-1) * ss
    lw = max(1, int(round(stroke_width * ss)))
    r = max(1, lw // 2)

    split_idx = np.flatnonzero(strokes_raw[:, 2] > 0.5) + 1
    for seg in np.split(pts, split_idx):
        if len(seg) == 0:
            continue
        if len(seg) == 1:
            cx, cy = float(seg[0, 0]), float(seg[0, 1])
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=0)
        else:
            coords = [(float(x), float(y)) for x, y in seg]
            draw.line(coords, fill=0, width=lw, joint="curve")
            for cx, cy in (coords[0], coords[-1]):
                draw.ellipse([cx - r * 0.6, cy - r * 0.6, cx + r * 0.6, cy + r * 0.6], fill=0)

    if ss > 1:
        canvas_img = canvas_img.resize((img_w, img_h), Image.Resampling.LANCZOS)
    return canvas_img.convert("RGB")
