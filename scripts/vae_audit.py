"""Audit the recovered InkVAE with a writer-disjoint, fixed IAM panel."""


import hashlib
import json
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


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main(config, dataset_path, output):
    output.mkdir(parents=True, exist_ok=True)
    os.environ["WANDB_DIR"] = str(output)
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.set_num_threads(2)
    device = torch.device(config.get("device", "cuda"))
    records = generator.HandwritingDataset(dataset_path)
    writer_ids = sorted(records.writers)
    held_out = set(random.sample(writer_ids, 20))
    train = [sample for writer, sample in records.all_samples if writer not in held_out]
    val = [(writer, sample) for writer, sample in records.all_samples if writer in held_out]
    assert {w for w, _ in val} == held_out
    assert held_out.isdisjoint({w for w, _ in records.all_samples if w not in held_out})
    selected = random.Random(config["seed"]).sample(val, 4)
    cfg = {**legacy.CONFIG, **config, "dataset_sha256": sha(dataset_path),
           "train_writer_ids": sorted(set(writer_ids) - held_out), "val_writer_ids": sorted(held_out),
           "panel": [(writer, sample["line_id"], sample["text"]) for writer, sample in selected],
           "torch": str(torch.__version__), "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
    save_json(output / "config.json", cfg)
    run = wandb.init(project="iam-handwriting-audit", name=cfg["experiment_id"],
                     job_type="smoke" if cfg["mode"] == "smoke" else "train", config=cfg)
    status = {"state": "failed"}
    try:
        model = legacy.InkVAE().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=1e-4)

        def prepare(sample):
            a = torch.as_tensor(sample["trajectory"], dtype=torch.float32).clone()
            assert torch.isfinite(a).all()
            a[:, 2] = (a[:, 2] > 0).float()
            eos = torch.zeros(len(a), 1)
            eos[-1] = 1
            return torch.cat((a, eos), dim=1)

        def batch(items):
            seqs = [prepare(s) for s in items]
            lengths = torch.tensor([len(x) for x in seqs], device=device)
            targets = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True).to(device)
            targets = F.pad(targets, (0, 0, 0, -targets.size(1) % 4))
            return targets, lengths

        def loss(items):
            targets, lengths = batch(items)
            mu, logvar = model.encode(targets)
            pi, means, sigma, rho, pen, eos = model.decode(model.reparameterize(mu, logvar))
            mask = torch.arange(targets.size(1), device=device)[None, :] < lengths[:, None]
            recon, nll, pen_loss, eos_loss = legacy.mdn_loss(
                pi, means, sigma, rho, targets[:, :, :2], pen, targets[:, :, 2:3],
                eos, targets[:, :, 3:4], mask, device, cfg)
            kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum() / len(items)
            return recon + cfg["kl_weight"] * kl, {"nll": nll, "pen": pen_loss, "eos": eos_loss, "kl": kl}

        for epoch in range(cfg["epochs"]):
            model.train()
            order = random.sample(train, len(train))
            if cfg["mode"] == "smoke":
                order = order[:8]
            for start in range(0, len(order), cfg["batch_size"]):
                optimizer.zero_grad()
                total, parts = loss(order[start:start + cfg["batch_size"]])
                assert torch.isfinite(total)
                total.backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
                optimizer.step()
                run.log({"train/loss": total.item(), "train/grad": grad.item(), "epoch": epoch,
                         **{f"train/{k}": v.item() for k, v in parts.items()}})
            model.eval()
            with torch.no_grad():
                total, parts = loss([sample for _, sample in selected])
                assert torch.isfinite(total)
                run.log({"val/loss": total.item(), **{f"val/{k}": v.item() for k, v in parts.items()}})
            print(f"completed epoch {epoch + 1}", flush=True)

        checkpoint = output / "diagnostic-vae.pth"
        torch.save({"vae_state_dict": model.state_dict(), "config": cfg}, checkpoint)
        restored = legacy.InkVAE().to(device).eval()
        restored.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["vae_state_dict"])
        results = []
        with torch.no_grad():
            for _, sample in selected:
                truth = prepare(sample).numpy()
                targets, _ = batch([sample])
                mu, _ = restored.encode(targets)
                pi, means, sigma_raw, rho_raw, pen, eos = restored.decode(mu)
                steps = torch.arange(len(truth), device=device)
                pick = pi[0, :len(truth)].argmax(-1)
                mode_xy = means[0, steps, pick].cpu().numpy()
                mode = np.column_stack((mode_xy, (pen[0, :len(truth), 0] > 0).cpu()))
                # Draw from the same per-step distributions as the notebook.
                # Keep the true length and separately report its EOS truncation.
                draw = torch.distributions.Categorical(logits=pi[0, :len(truth)]).sample()
                centers = means[0, steps, draw]
                sigmas = F.softplus(sigma_raw[0, steps, draw]) + cfg["sigma_min"]
                rho = cfg["rho_max"] * rho_raw[0, steps, draw].tanh()
                covariance = torch.diag_embed(sigmas.square() + 1e-5)
                covariance[:, 1, 0] = covariance[:, 0, 1] = rho * sigmas[:, 0] * sigmas[:, 1]
                sample_xy = torch.distributions.MultivariateNormal(centers, covariance).sample()
                sampled = torch.cat((sample_xy, pen[0, :len(truth)].gt(0)), dim=-1).cpu().numpy()
                panel_id = sample["line_id"]
                eos_positions = torch.where(eos[0, :, 0] > 0)[0].tolist()
                notebook_length = next((i + 1 for i in eos_positions if i > 50), targets.size(1))
                assert np.isfinite(mode).all() and np.isfinite(sampled).all()
                np.savez_compressed(output / f"{panel_id}.npz", truth=truth, mode=mode, sample=sampled,
                                    pen_logits=pen.cpu().numpy(), eos_logits=eos.cpu().numpy())
                metrics = {"line_id": panel_id, "transcript": sample["text"], "true_length": len(truth),
                           "notebook_length": notebook_length, "true_pen_lifts": int(truth[:, 2].sum()),
                           "predicted_pen_lifts": int(mode[:, 2].sum()),
                           "positive_eos_positions": eos_positions}
                results.append(metrics)
                fig, axes = plt.subplots(3, 1, figsize=(12, 6))
                scale = generator.CONFIG
                for ax, label, points in zip(axes, ("IAM", "Highest-weight component mean", "Notebook sampling at true length"),
                                             (truth, mode, sampled)):
                    points = np.array(points)
                    points[:, :2] = points[:, :2] * [scale["std_dx"], scale["std_dy"]] + [scale["mean_dx"], scale["mean_dy"]]
                    xy = points[:, :2].cumsum(0)
                    for ids in np.split(np.arange(len(points)), np.flatnonzero(points[:, 2] > 0.5) + 1):
                        ax.plot(xy[ids, 0], -xy[ids, 1], color="black", marker="." if len(ids) == 1 else None)
                    ax.set_title(label)
                    ax.set_aspect("equal")
                    ax.axis("off")
                fig.suptitle(sample["text"])
                fig.tight_layout()
                image = output / f"{panel_id}.png"
                fig.savefig(image)
                plt.close(fig)
                run.log({"val/reconstruction": wandb.Image(str(image), caption=sample["text"])})
        save_json(output / "panel.json", results)
        status = {"state": "complete", "checkpoint_sha256": sha(checkpoint)}
    except BaseException:
        status["traceback"] = traceback.format_exc()
        raise
    finally:
        run.summary["state"] = status["state"]
        wandb.finish()
        save_json(output / "status.json", status)
        save_json(output / "manifest.json", {str(p.relative_to(output)): sha(p)
                  for p in sorted(output.rglob("*")) if p.is_file() and not p.is_symlink()
                  and p.name != "manifest.json"})
