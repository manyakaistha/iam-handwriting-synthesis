"""Graves peephole LSTM with batched input projections and stable mixture loss."""


import math
from typing import Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@torch.jit.script
def cell_step(z: Tensor, cell: Tensor, ci: Tensor, cf: Tensor, co: Tensor,
              bi: Tensor, bf: Tensor, bc: Tensor, bo: Tensor) -> Tuple[Tensor, Tensor]:
    i, f, candidate, o = z.float().chunk(4, -1)
    cell = torch.sigmoid(f + cell * cf + bf) * cell + torch.sigmoid(i + cell * ci + bi) * torch.tanh(candidate + bc)
    hidden = torch.sigmoid(o + cell * co + bo) * torch.tanh(cell)
    return hidden, cell


@torch.jit.script
def recurrent_scan(projected: Tensor, recurrent: Tensor, ci: Tensor, cf: Tensor, co: Tensor,
                   bi: Tensor, bf: Tensor, bc: Tensor, bo: Tensor) -> Tensor:
    width = ci.numel()
    hidden = torch.zeros((projected.size(0), width), device=projected.device)
    cell = torch.zeros_like(hidden)
    outputs = torch.jit.annotate(list[Tensor], [])
    for step_projection in projected.unbind(1):
        z = step_projection + hidden.to(projected.dtype) @ recurrent
        hidden, cell = cell_step(z, cell, ci, cf, co, bi, bf, bc, bo)
        outputs.append(hidden)
    return torch.stack(outputs, 1)


@torch.jit.script
def window_scan(projected: Tensor, recurrent: Tensor, context_weight: Tensor,
                ci: Tensor, cf: Tensor, co: Tensor, bi: Tensor, bf: Tensor, bc: Tensor, bo: Tensor,
                text: Tensor, aw: Tensor, ab: Tensor, bw: Tensor, bb: Tensor, kw: Tensor, kb: Tensor
                ) -> Tuple[Tensor, Tensor]:
    batch = projected.size(0)
    hidden = torch.zeros((batch, ci.numel()), device=projected.device)
    cell = torch.zeros_like(hidden)
    window = torch.zeros((batch, text.size(-1)), device=projected.device)
    centers = torch.zeros((batch, kb.numel()), device=projected.device)
    positions = torch.arange(text.size(1), device=projected.device)
    outputs = torch.jit.annotate(list[Tensor], [])
    contexts = torch.jit.annotate(list[Tensor], [])
    for step_projection in projected.unbind(1):
        z = step_projection + window.to(projected.dtype) @ context_weight + hidden.to(projected.dtype) @ recurrent
        hidden, cell = cell_step(z, cell, ci, cf, co, bi, bf, bc, bo)
        # Alignment stays FP32, including under AMP.
        amplitude = F.linear(hidden, aw, ab).exp()
        precision = F.linear(hidden, bw, bb).exp()
        centers = centers + F.linear(hidden, kw, kb).exp()
        density = amplitude[..., None] * torch.exp(-precision[..., None] * (centers[..., None] - positions).square())
        phi = density.sum(1)
        window = (phi[:, None] @ text).squeeze(1)
        outputs.append(hidden)
        contexts.append(window)
    return torch.stack(outputs, 1), torch.stack(contexts, 1)


class EfficientGraves(nn.Module):
    """Keep upstream parameter names so saved weights load in its sampler."""
    def __init__(self, original):
        super().__init__()
        from handwriting_synthesis.models import SynthesisNetwork
        fresh = SynthesisNetwork(3, original.hidden_size, original.alphabet_size, original.device,
                                 gaussian_components=original.gaussian_components)
        fresh = fresh.to(next(original.parameters()).device)
        fresh.load_state_dict(original.state_dict())
        self.lstm1 = fresh.lstm1
        self.lstm2 = fresh.lstm2
        self.lstm3 = fresh.lstm3
        self.window = fresh.window
        self.mixture = fresh.mixture

    @staticmethod
    def recurrence(layer, projected):
        n = layer.input_size
        dtype = projected.dtype
        return recurrent_scan(projected, layer.W_xh[n:].to(dtype), layer.W_ci, layer.W_cf, layer.W_co,
                              layer.b_i, layer.b_f, layer.b_c, layer.b_o)

    def features(self, x, text, optimized=True):
        if not optimized:
            raise ValueError("Use the upstream model for the baseline.")
        first = self.lstm1
        # Compute all stroke projections with one matrix multiplication.
        projected = x @ first.W_xh[:3]
        dtype = projected.dtype
        # Disable autocast in alignment and recurrence arithmetic. Matrix products
        # explicitly use the projection dtype, with FP32 recurrent states.
        with torch.autocast(x.device.type, enabled=False):
            one, window = window_scan(
                projected, first.W_xh[first.input_size:].to(dtype),
                first.W_xh[3:first.input_size].to(dtype),
                first.W_ci, first.W_cf, first.W_co,
                first.b_i, first.b_f, first.b_c, first.b_o, text.float(),
                self.window.alpha.weight, self.window.alpha.bias,
                self.window.beta.weight, self.window.beta.bias,
                self.window.k.weight, self.window.k.bias)
        with torch.autocast(x.device.type, enabled=torch.is_autocast_enabled(x.device.type),
                            dtype=torch.float16 if x.device.type == "cuda" else torch.bfloat16):
            two_input = torch.cat((x, one, window), -1)
            second = two_input @ self.lstm2.W_xh[:self.lstm2.input_size]
        with torch.autocast(x.device.type, enabled=False):
            two = self.recurrence(self.lstm2, second)
        third_input = torch.cat((x, two, window), -1)
        with torch.autocast(x.device.type, enabled=torch.is_autocast_enabled(x.device.type),
                            dtype=torch.float16 if x.device.type == "cuda" else torch.bfloat16):
            third = third_input @ self.lstm3.W_xh[:self.lstm3.input_size]
        with torch.autocast(x.device.type, enabled=False):
            three = self.recurrence(self.lstm3, third)
        return torch.cat((one, two, three), -1)

    def forward(self, x, text):
        h = self.features(x, text)
        head = self.mixture
        with torch.autocast(x.device.type, enabled=False):
            h32 = h.float()
            return head.pi(h32), head.mu(h32), head.sd(h32), head.ro(h32), head.eos(h32)

    @torch.no_grad()
    def inspect_attention(self, x, text, mask):
        """Compute FP32 alignment reach kappa_T/len and beta quantiles over valid steps."""
        first = self.lstm1
        with torch.autocast(x.device.type, enabled=False):
            x32 = x.float()
            text32 = text.float()
            projected = x32 @ first.W_xh[:3].float()
            rec_w = first.W_xh[first.input_size:].float()
            ctx_w = first.W_xh[3:first.input_size].float()
            b_sz, t_sz, _ = projected.shape
            hidden = torch.zeros((b_sz, first.W_ci.numel()), device=x.device, dtype=torch.float32)
            cell = torch.zeros_like(hidden)
            window = torch.zeros((b_sz, text32.size(-1)), device=x.device, dtype=torch.float32)
            centers = torch.zeros((b_sz, self.window.k.bias.numel()), device=x.device, dtype=torch.float32)
            positions = torch.arange(text32.size(1), device=x.device, dtype=torch.float32)

            kappas, alphas, betas, phis = [], [], [], []
            for step_projection in projected.unbind(1):
                z = step_projection + window @ ctx_w + hidden @ rec_w
                hidden, cell = cell_step(
                    z, cell, first.W_ci.float(), first.W_cf.float(), first.W_co.float(),
                    first.b_i.float(), first.b_f.float(), first.b_c.float(), first.b_o.float(),
                )
                amp = F.linear(hidden, self.window.alpha.weight.float(), self.window.alpha.bias.float()).exp()
                prec = F.linear(hidden, self.window.beta.weight.float(), self.window.beta.bias.float()).exp()
                centers = centers + F.linear(hidden, self.window.k.weight.float(), self.window.k.bias.float()).exp()
                phi = (amp[..., None] * torch.exp(-prec[..., None] * (centers[..., None] - positions).square())).sum(1)
                window = (phi[:, None] @ text32).squeeze(1)
                kappas.append(centers)
                alphas.append(amp)
                betas.append(prec)
                phis.append(phi)

            kappas_t = torch.stack(kappas, 1)
            alphas_t = torch.stack(alphas, 1)
            betas_t = torch.stack(betas, 1)
            phis_t = torch.stack(phis, 1)

            seq_lens = mask.sum(dim=1).long().clamp_min(1)
            text_lens = text32.sum(dim=-1).ne(0).sum(dim=1).long().clamp_min(1)
            active_reach, alpha_reach, mean_reach, phi_exp_reach, phi_reach = [], [], [], [], []
            for idx in range(b_sz):
                t_last = int(seq_lens[idx].item()) - 1
                u_len = int(text_lens[idx].item())
                k_end = kappas_t[idx, t_last]
                a_end = alphas_t[idx, t_last]
                b_end = betas_t[idx, t_last]
                pos_u = torch.arange(u_len, device=x.device, dtype=torch.float32)
                dens_end = a_end[:, None] * torch.exp(-b_end[:, None] * (k_end[:, None] - pos_u[None, :]).square())
                mass_end = dens_end.sum(dim=-1)
                phi_end = phis_t[idx, t_last, :u_len]
                phi_exp = float(((phi_end * pos_u).sum() / phi_end.sum().clamp_min(1e-12)).item()) / max(1, u_len - 1)
                if float(mass_end.sum().item()) >= 1e-12:
                    active_k = float(((mass_end * k_end).sum() / mass_end.sum()).item()) / u_len
                else:
                    active_k = phi_exp
                active_reach.append(active_k)
                alpha_reach.append(float(((a_end * k_end).sum() / a_end.sum().clamp_min(1e-12)).item()) / u_len)
                mean_reach.append(float(k_end.mean().item()) / u_len)
                phi_exp_reach.append(phi_exp)
                phi_reach.append(float(phi_end.argmax().item()) / max(1, u_len - 1))

            valid_betas = betas_t[mask].reshape(-1)
            q = torch.quantile(valid_betas, torch.tensor([0.1, 0.5, 0.9], device=valid_betas.device))
            return {
                "kappa_T_active_over_len": float(sum(active_reach) / len(active_reach)),
                "kappa_T_alpha_over_len": float(sum(alpha_reach) / len(alpha_reach)),
                "kappa_T_mean_over_len": float(sum(mean_reach) / len(mean_reach)),
                "phi_expected_T_over_len": float(sum(phi_exp_reach) / len(phi_exp_reach)),
                "phi_argmax_T_over_len": float(sum(phi_reach) / len(phi_reach)),
                "beta_p10": float(q[0].item()),
                "beta_p50": float(q[1].item()),
                "beta_p90": float(q[2].item()),
            }


def log_likelihood(raw, targets, mask):
    """Return component sums and valid-point count for global DDP reduction (always FP32)."""
    with torch.autocast(targets.device.type, enabled=False):
        pi, means, log_sigma, correlation, pen = (value.float() for value in raw)
        targets32 = targets.float()
        components = pi.size(-1)
        mx, my = means.split(components, -1)
        sx, sy = log_sigma.clamp(math.log(1e-4), 12.0).exp().split(components, -1)
        rho = correlation.tanh().clamp(-0.995, 0.995)
        dx = (targets32[..., 0, None] - mx) / sx
        dy = (targets32[..., 1, None] - my) / sy
        residual = 1.0 - rho.square()
        log_pdf = (-1.8378770664093453 - sx.log() - sy.log() - 0.5 * residual.log()
                   - (dx.square() + dy.square() - 2.0 * rho * dx * dy) / (2.0 * residual))
        xy = -torch.logsumexp(pi.log_softmax(-1) + log_pdf, -1)
        bce = F.binary_cross_entropy_with_logits(pen.squeeze(-1), targets32[..., 2], reduction="none")
        return torch.stack((xy[mask].sum(), bce[mask].sum())), mask.sum()


def compute_step_shrink(model, optimizer, eps=1e-4):
    """Compute per-module mean RMSprop step shrink sqrt(v)/sqrt(v+eps) (or AdamW equivalent)."""
    out = {}
    for name, p in model.named_parameters():
        s = optimizer.state.get(p)
        if not s:
            continue
        if "square_avg" in s:
            if "grad_avg" in s:
                var = (s["square_avg"] - s["grad_avg"].square()).clamp_min(0)
            else:
                var = s["square_avg"].clamp_min(0)
            ratio = var.sqrt() / (var + eps).sqrt()
        elif "exp_avg_sq" in s:
            v = s["exp_avg_sq"].clamp_min(0)
            ratio = v.sqrt() / (v.sqrt() + eps)
        else:
            continue
        parts = name.split(".")
        group = parts[1] if parts[0] in ("original", "module") and len(parts) > 1 else parts[0]
        tot, n = out.get(group, (0.0, 0))
        out[group] = (tot + float(ratio.sum().item()), n + ratio.numel())
    return {k: t / n for k, (t, n) in out.items() if n > 0}


def _grad_l2_norm(model) -> float:
    sq = None
    for p in model.parameters():
        if p.grad is not None:
            term = p.grad.detach().double().square().sum()
            sq = term if sq is None else sq + term
    return 0.0 if sq is None else float(sq.sqrt().item())


def synchronized_step(
    model,
    optimizer,
    scaler,
    scaled_loss,
    distributed=False,
    clip_norm=10.0,
    element_clip=None,
    return_metrics=False,
):
    """All ranks either update or skip together when AMP overflows."""
    from torch import distributed as dist

    optimizer.zero_grad(set_to_none=True)
    scaler.scale(scaled_loss).backward()
    scaler.unscale_(optimizer)
    # DDP has averaged gradients already. An overflow propagates to every rank.
    finite = torch.stack([p.grad.isfinite().all() for p in model.parameters() if p.grad is not None]).all().int()
    if distributed:
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not finite.item():
        if not scaler.is_enabled():
            raise FloatingPointError("Non-finite gradients in FP32")
        scaler.update(new_scale=scaler.get_scale() / 2)
        optimizer.zero_grad(set_to_none=True)
        if return_metrics:
            return {"applied": False, "pre_clip_norm": float("nan"), "clipped": False}
        return False

    pre_clip_norm = _grad_l2_norm(model)
    clipped = False
    if element_clip is not None:
        out_clip, lstm_clip = element_clip
        mix_params = [p for n, p in model.named_parameters() if n.startswith("mixture.") and p.grad is not None]
        lstm_params = [p for n, p in model.named_parameters()
                       if n.startswith(("lstm1.", "lstm2.", "lstm3.")) and p.grad is not None]
        if mix_params and out_clip > 0:
            torch.nn.utils.clip_grad_value_(mix_params, float(out_clip))
        if lstm_params and lstm_clip > 0:
            torch.nn.utils.clip_grad_value_(lstm_params, float(lstm_clip))
        clipped = True
    if clip_norm is not None and math.isfinite(clip_norm) and clip_norm > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip_norm), error_if_nonfinite=True)
        clipped = clipped or (pre_clip_norm > float(clip_norm))

    scaler.step(optimizer)
    scaler.update()
    if return_metrics:
        return {"applied": True, "pre_clip_norm": pre_clip_norm, "clipped": clipped}
    return True


def build(cache, device, baseline=False, width=400):
    """Seeded upstream SynthesisNetwork; wrapped in EfficientGraves unless baseline is set."""
    from handwriting_synthesis.models import SynthesisNetwork
    torch.manual_seed(17)
    model = SynthesisNetwork(3, width, cache["vocab_size"], device).to(device)
    with torch.no_grad():
        model.window.k.bias.fill_(math.log(.05))
    return model if baseline else EfficientGraves(model).to(device)
