"""Autoregressive sampler for HandwritingTransformer (KV-cached, monotonic cross-attention).

`sample()` returns the same dict shape as `GravesSampler.sample` so that
`eval_phase2_graves.evaluate_batch` and the renderers work unchanged.
`attention` is the head-averaged cross-attention of the alignment layer (T, U).
"""
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import ARCHIVE_MEAN, ARCHIVE_STD, to_raw_strokes
from .graves_sampler import compute_stroke_metrics, encode_prompt, map_to_charset
from .transformer import HandwritingTransformer


class TransformerSampler:
    def __init__(self, model, charset, mean, std, device="cpu", window=None, stop_threshold=0.5, stop_near_end=2,
                 reject_retries=0, prompt_stop=False, points_per_char=32, repetition_guard=False):
        if not 0 <= reject_retries <= 8 or not 1 <= points_per_char <= 40:
            raise ValueError("retries must be 0..8 and points_per_char 1..40")
        self.reject_retries = int(reject_retries)
        self.prompt_stop = bool(prompt_stop)
        self.points_per_char = int(points_per_char)
        self.repetition_guard = bool(repetition_guard)
        self.model = model.eval()
        self.charset = charset
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        self.device = torch.device(device)
        self.window = window  # (back, ahead) characters around the previous focus; None disables
        self.stop_threshold = stop_threshold
        self.stop_near_end = stop_near_end  # stop only when focus is within this many chars of the end

    @classmethod
    def from_checkpoint(cls, path, device="cpu", **kw):
        state = torch.load(path, map_location=device, weights_only=False)
        model = HandwritingTransformer(**state["model_config"]).to(device)
        model.load_state_dict(state["model"])
        return cls(model, state["charset"], state["mean"], state["std"], device, **kw)

    def raw_from_norm(self, arr):
        return to_raw_strokes(np.asarray(arr, dtype=np.float64), self.mean, self.std)

    def norm_from_raw(self, arr):
        out = np.asarray(arr, dtype=np.float64).copy()
        out[:, :2] = ((out[:, :2] - ARCHIVE_MEAN) / ARCHIVE_STD - self.mean) / self.std
        return out

    def _draw(self, raw, bias, pen_mode, gen):
        pi_hat, mu, sd_hat, ro_hat, pen_hat = (v[0, 0].float() for v in raw)
        b = 0.0 if bias is None else float(bias)
        pi = F.softmax(pi_hat * (1.0 + b), -1)
        sd = torch.exp((sd_hat - b).clamp(math.log(1e-4), 12.0))
        ro = torch.tanh(ro_hat).clamp(-0.995, 0.995)
        k = pi.numel()
        comp = int(torch.multinomial(pi, 1, generator=gen).item())
        z1, z2 = torch.randn(2, generator=gen).tolist()
        r, sx, sy = float(ro[comp]), float(sd[comp]), float(sd[comp + k])
        dx = float(mu[comp]) + sx * z1
        dy = float(mu[comp + k]) + sy * (r * z1 + math.sqrt(max(1e-8, 1 - r * r)) * z2)
        eos_p = float(torch.sigmoid(pen_hat[0]))
        if pen_mode == "bernoulli":
            pen = 1.0 if float(torch.rand((), generator=gen)) < eos_p else 0.0
        else:
            pen = 1.0 if eos_p > 0.5 else 0.0
        return torch.tensor([dx, dy, pen], dtype=torch.float32, device=self.device), eos_p

    def sample(self, prompt, bias=0.5, seed=17, pen_mode="bernoulli", stochastic=True,
               max_steps=None, primer_raw=None, primer_text=None):
        attempts = []
        for attempt in range(self.reject_retries + 1):
            follow_seed = int(seed) if attempt == 0 else (int(seed) + attempt * 1000003) % (2**63 - 1)
            result = self._seeded_sample(prompt, bias, follow_seed, pen_mode, stochastic,
                                         max_steps, primer_raw, primer_text)
            m = result['metrics']
            arg = result['attention'].argmax(1)
            stall = longest = 1
            for i in range(1, len(arg)):
                stall = stall + 1 if arg[i] == arg[i-1] else 1
                longest = max(longest, stall)
            rejected = not m['stopped_cleanly'] or longest > 85 or bool(m.get('guard_reason'))
            attempts.append(dict(seed=follow_seed, rejected=rejected, steps=m['steps'],
                                 stopped_cleanly=m['stopped_cleanly'], max_stall_run=longest,
                                 guard_reason=m.get('guard_reason')))
            if not rejected:
                break
        if self.reject_retries or self.prompt_stop or self.repetition_guard:
            m.update(sampling_seed=follow_seed, sampling_attempts=attempts,
                     retry_exhausted=bool(rejected), retry_count=len(attempts)-1,
                     sampler_options=dict(reject_retries=self.reject_retries,
                         prompt_stop=self.prompt_stop, points_per_char=self.points_per_char,
                         repetition_guard=self.repetition_guard))
        return result

    def _seeded_sample(self, prompt, bias, seed, pen_mode, stochastic,
                       max_steps, primer_raw, primer_text):
        # The prenet intentionally keeps dropout active in eval mode. Its RNG must
        # belong to this sample too, rather than depend on prompt order or OCR setup.
        devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(int(seed))
            if devices:
                torch.cuda.default_generators[devices[0]].manual_seed(int(seed))
            return self._sample(prompt, bias, seed, pen_mode, stochastic,
                                max_steps, primer_raw, primer_text)

    @torch.no_grad()
    def _sample(self, prompt, bias=0.5, seed=17, pen_mode="bernoulli", stochastic=True,
                max_steps=None, primer_raw=None, primer_text=None):
        assert len(prompt) > 0
        full = f"{primer_text} {prompt}" if primer_raw is not None else prompt
        clean, mappings = map_to_charset(full, self.charset)
        onehot, encoded = encode_prompt(clean, self.charset, append_space=True)
        onehot = onehot.to(self.device)
        u = onehot.size(1)
        last_idx = u - 1
        cap = max_steps if max_steps is not None else max(40, 40 * len(prompt))
        if self.prompt_stop:
            target_chars = max(1, len(map_to_charset(prompt, self.charset)[0]))
            target_offset = u - target_chars - 1  # mapped primer prefix, excluding trailing space
            cap = min(cap, max(40, self.points_per_char * target_chars))
        gen = torch.Generator().manual_seed(int(seed))
        model = self.model
        tokens = model.tokens_from_onehot(onehot)
        mem, pad = model.encode(tokens)
        state = model.init_state(mem, pad, tokens)
        focus = 0

        def allowed_mask():
            if self.window is None:
                return None
            lo, hi = max(0, focus - self.window[0]), min(last_idx, focus + self.window[1])
            m = torch.zeros(1, u, dtype=torch.bool, device=self.device)
            m[0, lo:hi + 1] = True
            return m

        x = torch.zeros(1, 1, 3, device=self.device)
        primer_len = 0
        if primer_raw is not None:
            primer = torch.tensor(self.norm_from_raw(primer_raw), dtype=torch.float32, device=self.device)
            primer_len = len(primer)
            for t in range(primer_len):
                _, _, align = model.step(x, state, allowed_mask())
                focus = max(focus, int(align[0].argmax()))
                x = primer[t].view(1, 1, 3)

        strokes, attns, eos_probs, stop_probs = [], [], [], []
        stopped, first_end = False, None
        guard_reason = None
        last_focus, stall_steps = focus, 0
        for t in range(cap):
            raw, stop_logit, align = model.step(x, state, allowed_mask())
            a = align[0]
            focus = max(focus, int(a.argmax()))  # never move backwards
            if first_end is None and focus == last_idx:
                first_end = t + 1
            x_next, eos_p = self._draw(raw, bias, pen_mode, gen)
            p_stop = float(torch.sigmoid(stop_logit[0, 0]))
            strokes.append(x_next)
            attns.append(a)
            eos_probs.append(eos_p)
            stop_probs.append(p_stop)
            threshold = self.stop_threshold
            if self.prompt_stop:
                coverage = max(0, focus - target_offset) / target_chars
                threshold = 0.9 if coverage < 0.9 else (self.stop_threshold if coverage < 0.98 else min(0.3, self.stop_threshold))
            if p_stop > threshold and x_next[2] > 0.5 and focus >= last_idx - self.stop_near_end:
                stopped = True
                break
            if self.repetition_guard:
                stall_steps = stall_steps + 1 if focus == last_focus else 1
                last_focus = focus
                if stall_steps > 85:
                    guard_reason = 'attention_stall'
                elif stall_steps > 40 and len(strokes) >= 64:
                    # Detect repeated displacement cycles while alignment makes no progress.
                    recent = torch.stack(strokes[-64:])
                    for lag in (8, 16, 32):
                        if bool(torch.max(torch.abs(recent[-24:] - recent[-24-lag:-lag])) < 0.02):
                            guard_reason = 'stroke_repetition'
                            break
                if guard_reason:
                    break
            x = x_next.view(1, 1, 3)

        norm = torch.stack(strokes).cpu().numpy()
        raw_arr = self.raw_from_norm(norm)
        raw_arr[:, 2] = norm[:, 2]
        assert np.isfinite(raw_arr).all(), "Non-finite strokes generated"
        attn = torch.stack(attns).cpu().numpy()
        metrics = compute_stroke_metrics(raw_arr, prompt)
        # Ordered coverage: fraction of characters reached by the running-max argmax focus
        # while each intermediate character was also the argmax at some step (skips count against).
        arg = attn.argmax(1)
        visited = set(int(v) for v in arg)
        ordered_coverage = len(visited & set(range(u))) / u
        pos = np.arange(u, dtype=np.float64)
        phi_end = attn[-1]
        phi_exp = float((phi_end * pos).sum() / max(1e-12, phi_end.sum())) / max(1, u - 1)
        metrics.update(
            steps=len(raw_arr), cap=cap, stopped_cleanly=stopped, hit_cap=not stopped,
            first_end_phi_step=first_end, encoded_prompt=encoded, char_mappings=mappings,
            primer_len=primer_len, eos_prob_mean=float(np.mean(eos_probs)),
            stop_prob_max=float(np.max(stop_probs)), ordered_coverage=ordered_coverage,
            kappa_final_active_over_len=phi_exp, kappa_final_alpha_over_len=phi_exp,
            kappa_final_mean_over_len=phi_exp, phi_final_expected_over_len=phi_exp,
            phi_final_argmax_over_len=float(phi_end.argmax() / max(1, u - 1)),
        )
        if self.prompt_stop or self.repetition_guard:
            metrics.update(guard_reason=guard_reason, hit_cap=len(raw_arr) == cap and not stopped,
                           stop_reason='learned_stop' if stopped else (guard_reason or 'length_cap'))
        return dict(strokes_raw=raw_arr, strokes_norm=norm, attention=attn,
                    kappa=np.zeros((len(attn), 1)), beta=np.zeros((len(attn), 1)), metrics=metrics)
