"""Tiny-set diffusion diagnosis given a verified diagnostic InkVAE checkpoint."""


import os
from pathlib import Path
import random
import traceback

os.environ["WANDB_MODE"] = "offline"
os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
import wandb

from iamhw.diffusion import latent_dit as generator
from iamhw.diffusion import inkvae as legacy
from vae_audit import save_json, sha


def main(config, data_path, checkpoint, output):
    output.mkdir(parents=True, exist_ok=True)
    os.environ["WANDB_DIR"] = str(output)
    seed = config["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(config.get("device", "cuda"))
    cfg = {**generator.CONFIG, **config, "d_model": 96, "nhead": 4,
           "num_dit_layers": 3, "num_local_style_tokens": 4, "cfg_scale": 1.0}
    assert sha(checkpoint) == cfg["vae_sha256"]
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    data = generator.HandwritingDataset(data_path)
    train_writers = set(state["config"]["train_writer_ids"])
    by_writer = {w: [s for s in data.writer_data[w] if
                    15 <= len(s["text"]) <= 28 and 144 <= len(s["trajectory"]) <= 600]
                 for w in sorted(train_writers)}
    writers = [w for w, samples in by_writer.items() if len(samples) >= 2]
    pairs = [random.Random(seed + i).sample(by_writer[w], 2)
             for i, w in enumerate(random.Random(seed).sample(writers, 4))]
    panel = [{"target_id": a["line_id"], "ref_id": b["line_id"], "prompt": a["text"]}
             for a, b in pairs]
    cfg.update(panel=panel, dataset_sha256=sha(data_path),
               train_writer_ids=sorted(train_writers), val_writer_ids=state["config"]["val_writer_ids"],
               torch=str(torch.__version__), cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu")
    save_json(output / "config.json", cfg)
    run = wandb.init(project="iam-handwriting-audit", name=cfg["experiment_id"], job_type="train", config=cfg)
    result = {"state": "failed"}
    try:
        vae = legacy.InkVAE().to(device).eval()
        vae.load_state_dict(state["vae_state_dict"])
        vae.requires_grad_(False)

        def as_input(sample):
            a = torch.tensor(sample["trajectory"], dtype=torch.float32, device=device)
            x = F.pad(a, (0, 1, 0, -len(a) % 4))
            x[len(a) - 1, 3] = 1
            return x

        targets, refs, prompts, latents = [], [], [], []
        for target, ref in pairs:
            x = as_input(target)
            targets.append(x)
            refs.append(as_input(ref)[None, ::4, :3])
            prompts.append(torch.tensor([[data.char2idx[c] for c in target["text"]]], device=device))
            with torch.no_grad():
                latents.append(vae.encode(x[None])[0])
        scale = cfg["latent_scale_factor"]
        empirical_scale = float(torch.cat([x.flatten() for x in latents]).std().reciprocal())
        z0 = [x * scale for x in latents]
        alpha = generator.get_diffusion_schedules(cfg["diffusion_timesteps"], device)
        model = generator.LatentDiT(data.vocab_size, cfg).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
        kind = cfg["prediction"]
        metrics = {"frozen_scale": scale, "panel_inverse_latent_std": empirical_scale,
                   "panel_inverse_std_is_diagnostic_only": True, "oracle": [], "recovery": []}

        def pair_at(i, zt, timestep):
            text = prompts[i]
            t = torch.tensor([timestep], device=device)
            return model(zt, t, text, refs[i], text == 0)

        def predicted_pair(pred, z, t):
            a, b = alpha[t].sqrt(), (1 - alpha[t]).sqrt()
            if kind == "epsilon":
                return (z - b * pred) / a, pred
            return pred, (z - a * pred) / b

        @torch.no_grad()
        def sample_latent(i, start, count, oracle=False, from_noise=False):
            latent = z0[i]
            eps = torch.randn(latent.shape, device=device, generator=torch.Generator(device=device).manual_seed(seed + i))
            z = eps if from_noise else alpha[start].sqrt() * latent + (1 - alpha[start]).sqrt() * eps
            if oracle:
                assert not from_noise
            timesteps = torch.linspace(start, 0, count).long().unique_consecutive().tolist()
            for j, t in enumerate(timesteps):
                if oracle:
                    residual = (z - alpha[t].sqrt() * latent) / (1 - alpha[t]).sqrt()
                    pred_x = (z - (1 - alpha[t]).sqrt() * residual) / alpha[t].sqrt()
                else:
                    pred_x, residual = predicted_pair(pair_at(i, z, t), z, t)
                if j + 1 == len(timesteps):
                    z = pred_x
                else:
                    a_next = alpha[timesteps[j + 1]]
                    z = a_next.sqrt() * pred_x + (1 - a_next).sqrt() * residual
            return z / scale

        @torch.no_grad()
        def decode(z, length):
            pi, means, _, _, pen, eos = vae.decode(z)
            ids = torch.arange(length, device=device)
            components = pi[0, :length].argmax(-1)
            stroke = torch.cat((means[0, ids, components], pen[0, :length].gt(0)), dim=-1)
            assert stroke.isfinite().all()
            return stroke.cpu().numpy(), eos[0, :length, 0].cpu().numpy()

        # Prove the forward/reverse equations and scaling round trip before training.
        for i, latent in enumerate(latents):
            for t in (100, 500, 999):
                recovered = sample_latent(i, t, cfg["sampling_steps"], oracle=True)
                torch.testing.assert_close(recovered, latent, atol=0.0001, rtol=0.0001)
                metrics["oracle"].append({"sample": i, "timestep": t, "passed": True})

        # Run the recovered DDPM sampler itself with an oracle supplying epsilon.
        # Capture its input to the decoder before stochastic coordinate sampling.
        class Oracle:
            def eval(self):
                return self

            def __call__(self, z, t, *_):
                a = alpha[t].reshape(-1, 1, 1)
                return (z - a.sqrt() * z0[0]) / (1 - a).sqrt()

        class DecoderCapture:
            def decode(self, z):
                self.latent = z
                return vae.decode(z)

        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(seed)
            capture = DecoderCapture()
            generator.generate_sample_diffusion(capture, Oracle(), prompts[0], refs[0],
                                                 device, cfg, seq_len=targets[0].size(0))
        torch.testing.assert_close(capture.latent, latents[0], atol=0.0001, rtol=0.0001)
        metrics["original_ddpm_oracle"] = "passed"
        print("Recovered DDPM sampler and latent scaling passed with oracle epsilon.", flush=True)

        train_steps = cfg["optimizer_steps"]
        for step in range(train_steps):
            optimizer.zero_grad()
            i = step % len(pairs)
            t = torch.randint(0, len(alpha), ()).item()
            noise = torch.randn_like(z0[i])
            noisy = alpha[t].sqrt() * z0[i] + (1 - alpha[t]).sqrt() * noise
            expected = noise if kind == "epsilon" else z0[i]
            value = F.mse_loss(pair_at(i, noisy, t), expected)
            assert value.isfinite()
            value.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            run.log({"train/objective": value.item(), "train/grad_norm": grad.item(), "train/timestep": t})
            if step % 100 == 99:
                print(f"finished {step + 1} optimizer steps", flush=True)

        path = output / "diagnostic-dit.pth"
        torch.save({"dit_state_dict": model.state_dict(), "config": cfg}, path)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["dit_state_dict"])
        model.eval()

        def render(ax, strokes, label):
            points = strokes[:, :2] * [cfg["std_dx"], cfg["std_dy"]] + [cfg["mean_dx"], cfg["mean_dy"]]
            xy = points.cumsum(0)
            for ids in np.split(np.arange(len(xy)), np.flatnonzero(strokes[:, 2] > 0.5) + 1):
                ax.plot(xy[ids, 0], -xy[ids, 1], color="black", marker="." if len(ids) == 1 else None)
            ax.set_title(label)
            ax.set_aspect("equal")
            ax.axis("off")

        for i, ((item, _), reference) in enumerate(zip(pairs, latents)):
            raw = item["trajectory"]
            length = len(raw)
            samples = {"truth": raw, "vae": decode(reference, length)[0]}
            for t in (100, 500, 999):
                candidate = sample_latent(i, t, cfg["sampling_steps"])
                mse = (candidate - reference).square().mean().item()
                metrics["recovery"].append({"sample": i, "timestep": t, "latent_mse": mse})
                run.log({f"recovery/t{t}_latent_mse": mse, "sample": i})
                samples[f"noise_t{t}"] = decode(candidate, length)[0]
            pure = sample_latent(i, len(alpha) - 1, cfg["sampling_steps"], from_noise=True)
            samples["pure_noise"], eos = decode(pure, length)
            sample_id = item["line_id"]
            fig, axes = plt.subplots(len(samples), 1, figsize=(12, 10))
            for ax, (name, points) in zip(axes, samples.items()):
                render(ax, points, name.replace("_", " "))
            fig.suptitle(item["text"])
            fig.tight_layout()
            p = output / f"{sample_id}.png"
            fig.savefig(p)
            plt.close(fig)
            np.savez_compressed(output / f"{sample_id}.npz", **samples, eos=eos)
            run.log({"sample/panel": wandb.Image(str(p), caption=item["text"])})
        save_json(output / "diagnostics.json", metrics)
        result = {"state": "complete", "checkpoint_sha256": sha(path),
                  "quality": "requires visual verification",
                  "scope": "four training lines, oracle target length"}
    except BaseException:
        result["traceback"] = traceback.format_exc()
        raise
    finally:
        run.summary["state"] = result["state"]
        wandb.finish()
        save_json(output / "status.json", result)
        save_json(output / "manifest.json", {str(p.relative_to(output)): sha(p)
                  for p in sorted(output.rglob("*")) if p.is_file() and not p.is_symlink()
                  and p.name != "manifest.json"})
