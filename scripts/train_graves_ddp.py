"""Resumable, writer-disjoint corpus training on the verified Graves execution path."""


import argparse
import hashlib
import json
import math
import os
import random
import resource
import sys
import time
import traceback
from datetime import timedelta
from pathlib import Path

os.environ["WANDB_MODE"] = "offline"
os.environ["MPLBACKEND"] = "Agg"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import wandb

HERE = Path(__file__).resolve().parent
for p in (str(HERE),):
    if p not in sys.path:
        sys.path.insert(0, p)

from iamhw.data import (  # noqa: E402
    ARCHIVE_MEAN,
    ARCHIVE_STD,
    TensorBatches,
    make_bucketed_batches,
    to_raw_strokes,
)
from iamhw.graves import build, compute_step_shrink, log_likelihood, synchronized_step  # noqa: E402
from iamhw.graves_sampler import GravesSampler, render_strokes_image  # noqa: E402

from handwriting_synthesis import models  # noqa: E402
from handwriting_synthesis.optimizers import CustomRMSprop  # noqa: E402


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def save_atomic(path: Path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def parse_element_clip(spec: str | None):
    if not spec:
        return None
    parts = [float(x.strip()) for x in spec.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected 'out_clip,lstm_clip', got {spec!r}")
    return (parts[0], parts[1])


def render_panel(model, cache, loader, ids, out: Path, label: str, run, device, cap_override: int | None):
    import matplotlib.pyplot as plt

    sampler_net = models.SynthesisNetwork(3, model.lstm1.hidden_size, cache["vocab_size"], device, bias=None).to(device)
    sampler_net.load_state_dict(model.state_dict())
    sampler_net.eval()

    mean = np.asarray(cache["mean"], dtype=np.float64)
    std = np.asarray(cache["std"], dtype=np.float64)

    def raw_from_norm(arr: np.ndarray) -> np.ndarray:
        return to_raw_strokes(np.asarray(arr, dtype=np.float64), mean, std)

    def norm_from_raw(arr: np.ndarray) -> np.ndarray:
        out_arr = np.asarray(arr, dtype=np.float64).copy()
        out_arr[:, :2] = ((out_arr[:, :2] - ARCHIVE_MEAN) / ARCHIVE_STD - mean) / std
        return out_arr

    sampler = GravesSampler(sampler_net, cache["charset"], raw_from_norm, norm_from_raw, device, "trained")
    destination = out / label
    destination.mkdir(parents=True, exist_ok=True)
    rendered_metrics = []
    with torch.no_grad():
        for i, index in enumerate(ids):
            record = cache["records"][index]
            prompt = record["prompt"]
            x, text, y, _ = loader.prepare([index])
            raw = model(x, text)
            means = raw[1].float()
            mx, my = means.chunk(2, -1)
            choice = raw[0].argmax(-1, keepdim=True)
            teacher = torch.cat([mx.gather(-1, choice), my.gather(-1, choice), raw[4].sigmoid().gt(0.5)], -1)[0]

            cap = cap_override if cap_override is not None else max(40, 40 * len(prompt))
            sampled = sampler.sample(prompt, bias=1.0, seed=1000 + i, pen_mode="bernoulli", max_steps=cap)

            truth_raw = to_raw_strokes(y[0].detach().float().cpu().numpy(), mean, std)
            teacher_raw = to_raw_strokes(teacher.detach().float().cpu().numpy(), mean, std)
            rollout_raw = sampled["strokes_raw"]
            for arr in (truth_raw, teacher_raw, rollout_raw):
                assert np.isfinite(arr).all()

            np.savez_compressed(
                destination / f"{i}.npz",
                truth=truth_raw,
                teacher=teacher_raw,
                rollout=rollout_raw,
                attention=sampled["attention"],
                prompt=prompt,
                line_id=record["line_id"],
            )

            # Save crisp canonical PIL render of rollout for visual / TrOCR inspection
            rollout_img = render_strokes_image(rollout_raw)
            rollout_png = destination / f"{i}-rollout.png"
            rollout_img.save(rollout_png)

            fig, axes = plt.subplots(3, 1, figsize=(12, 5))
            for ax, a, title in zip(
                axes,
                (truth_raw, teacher_raw, rollout_raw),
                ("IAM truth", "Teacher forced Gaussian means", "Autoregressive biased rollout (b=1.0, Bernoulli)"),
            ):
                xy = a[:, :2].cumsum(0)
                for piece in np.split(xy, np.flatnonzero(a[:, 2] > 0.5) + 1):
                    ax.plot(piece[:, 0], -piece[:, 1], color="black", linewidth=0.7)
                ax.set_aspect("equal", adjustable="datalim")
                ax.set_title(title, fontsize=9)
                ax.axis("off")
            fig.suptitle(prompt)
            fig.tight_layout()
            image = destination / f"{i}.png"
            fig.savefig(image)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(10, 3))
            ax.imshow(sampled["attention"].T, origin="lower", aspect="auto")
            ax.set_title(f"{prompt} (clean={sampled['metrics']['stopped_cleanly']}, steps={sampled['metrics']['steps']})")
            fig.tight_layout()
            att = destination / f"{i}-attention.png"
            fig.savefig(att)
            plt.close(fig)

            rendered_metrics.append({"line_id": record["line_id"], "prompt": prompt, **sampled["metrics"]})
            if run is not None:
                run.log({
                    f"eval/{label}/render_{i}": wandb.Image(str(image), caption=prompt),
                    f"eval/{label}/attention_{i}": wandb.Image(str(att)),
                })
    write_json(destination / "metrics.json", rendered_metrics)
    del sampler_net
    return rendered_metrics


def run_probe(model, loader, probe_ids, amp, device):
    model.eval()
    totals = torch.zeros(3, device=device)
    attn_stats = []
    with torch.no_grad():
        x, text, y, mask = loader.prepare(probe_ids)
        with torch.autocast(device.type, enabled=amp, dtype=torch.float16):
            sums, count = log_likelihood(model(x, text), y, mask)
        totals[:2] += sums
        totals[2] += count
        attn_stats.append(model.inspect_attention(x, text, mask))
    model.train()
    cnt = max(1.0, float(totals[2].item()))
    out = {
        "val_probe/xy_nll": float(totals[0].item() / cnt),
        "val_probe/pen_bce": float(totals[1].item() / cnt),
        "val_probe/nll": float(totals[:2].sum().item() / cnt),
    }
    for k in attn_stats[0]:
        out[f"val_probe/{k}"] = float(np.mean([s[k] for s in attn_stats]))
    return out


def run_full_validation(model, cache, loader, valid_ids, batch_size, rank, world, amp, device):
    model.eval()
    totals = torch.zeros(3, device=device)
    ordered_valid = sorted(valid_ids, key=lambda i: len(cache["records"][i]["points"]))
    per_line_local = []
    with torch.no_grad():
        for offset in range(0, len(ordered_valid), batch_size):
            batch_ids = ordered_valid[offset:offset + batch_size][rank::world]
            if not batch_ids:
                continue
            x, text, y, mask = loader.prepare(batch_ids)
            with torch.autocast(device.type, enabled=amp, dtype=torch.float16):
                raw = model(x, text)
                sums, count = log_likelihood(raw, y, mask)
            totals[:2] += sums
            totals[2] += count
            # Per-line breakdown for worst-lines table
            for b_i, rec_idx in enumerate(batch_ids):
                sub_raw = [t[b_i:b_i + 1] for t in raw]
                s_i, c_i = log_likelihood(sub_raw, y[b_i:b_i + 1], mask[b_i:b_i + 1])
                cnt_i = max(1.0, float(c_i.item()))
                rec = cache["records"][rec_idx]
                per_line_local.append({
                    "line_id": rec["line_id"],
                    "writer": rec["writer"],
                    "points": int(c_i.item()),
                    "prompt": rec["prompt"],
                    "xy_nll": float(s_i[0].item() / cnt_i),
                    "pen_bce": float(s_i[1].item() / cnt_i),
                    "nll": float(s_i.sum().item() / cnt_i),
                })
        if world > 1:
            dist.all_reduce(totals)
    gathered_lines = [None] * world if world > 1 else [per_line_local]
    if world > 1:
        dist.all_gather_object(gathered_lines, per_line_local)
    all_lines = [row for part in gathered_lines for row in part]

    attn_val = None
    if rank == 0 and len(ordered_valid) > 0:
        sample_ids = random.Random(43).sample(valid_ids, min(16, len(valid_ids)))
        x_a, text_a, _, mask_a = loader.prepare(sample_ids)
        attn_val = model.inspect_attention(x_a, text_a, mask_a)
    model.train()

    cnt = max(1.0, float(totals[2].item()))
    metrics = {
        "validation/nll": float(totals[:2].sum().item() / cnt),
        "validation/xy_nll": float(totals[0].item() / cnt),
        "validation/pen_bce": float(totals[1].item() / cnt),
    }
    if attn_val:
        for k, v in attn_val.items():
            metrics[f"validation/{k}"] = v
    return metrics, all_lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--budget", type=int, default=10800)
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--loss-reduction", choices=("line", "point"), default="line")
    p.add_argument("--clip-norm", type=float, default=10000.0)
    p.add_argument("--element-clip", type=str, default="")
    p.add_argument("--optimizer", choices=("rmsprop", "adamw"), default="rmsprop")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--eps", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--bucketed", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--num-buckets", type=int, default=16)
    p.add_argument("--probe-every-steps", type=int, default=25)
    p.add_argument("--eval-every-steps", type=int, default=500)
    p.add_argument("--render-every-steps", type=int, default=1500)
    p.add_argument("--skip-final-render", action="store_true")
    p.add_argument("--strip-checkpoints", action="store_true")
    p.add_argument("--keep-model-pth", action="store_true")
    p.add_argument("--init-from-epoch46", type=Path, default=None)
    p.add_argument("--gate-check", action="store_true")
    p.add_argument("--strict-gates", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--width", type=int, default=400)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--resume", type=Path)
    p.add_argument("--override-lr", action="store_true", help="Override resumed optimizer lr with --lr")
    p.add_argument("--input-noise-std", type=float, default=0.0, help="Std of Gaussian noise added to normalized (dx, dy) training inputs x[:, 1:, :2]")
    p.add_argument("--run-name", type=str, default=os.getenv("IAM_NOTEBOOK", "local-graves-run"))
    p.add_argument("--group", type=str, default="graves-efficient-corpus")
    p.add_argument("--hypothesis", type=str, default="Corrected sum/lines reduction, loose safety clip, FP32 MDN/window, and bucketed batches")
    p.add_argument("--kaggle-dataset-version", type=str, default="")
    args = p.parse_args()

    rank = int(os.getenv("LOCAL_RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    torch.set_num_threads(1)
    device = torch.device("cpu" if args.cpu else f"cuda:{rank}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("gloo" if args.cpu else "nccl", timeout=timedelta(minutes=15))

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    os.environ["WANDB_DIR"] = str(out)

    run = None
    state = {"state": "failed"}
    start = time.monotonic()
    train_elapsed = 0.0
    step = 0
    best = float("inf")
    parent_best = None
    epoch = 0
    cursor = 0
    skips = 0
    attempts = 0
    consec_skips = 0
    gates = {}
    val_history = []
    elem_clip = parse_element_clip(args.element_clip)
    clip_norm = args.clip_norm if args.clip_norm > 0 else None

    try:
        cache = torch.load(args.cache, weights_only=True)
        cache_sha = sha256_file(args.cache)
        train = list(cache["train"])
        valid = list(cache["validation"])
        if args.smoke:
            train = sorted(train, key=lambda i: len(cache["records"][i]["points"]))[:12]
            valid = sorted(valid, key=lambda i: len(cache["records"][i]["points"]))[:8]
        assert args.batch >= world and len(train) >= world

        loader = TensorBatches(cache, device)
        model = build(cache, device, width=args.width)
        if args.init_from_epoch46 is not None:
            meta = json.loads((args.init_from_epoch46 / "meta.json").read_text())
            assert meta["charset"] == cache["charset"], (
                f"Epoch_46 charset mismatch: len {len(meta['charset'])} vs cache {len(cache['charset'])}"
            )
            e46_state = torch.load(args.init_from_epoch46 / "model.pt", map_location=device, weights_only=True)
            model.load_state_dict(e46_state, strict=True)

        executor = DDP(
            model,
            device_ids=[rank] if device.type == "cuda" else None,
            static_graph=True,
            gradient_as_bucket_view=True,
        ) if world > 1 else model

        if args.optimizer == "rmsprop":
            optimizer = CustomRMSprop(
                model.parameters(),
                lr=args.lr,
                alpha=0.95,
                eps=args.eps,
                momentum=9000,
                weight_decay=args.weight_decay,
                centered=True,
            )
        else:
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=args.lr,
                eps=args.eps,
                weight_decay=args.weight_decay,
            )

        amp = (device.type == "cuda") and (not args.fp32)
        scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=128)

        if args.resume:
            saved = torch.load(args.resume, map_location=device, weights_only=False)
            assert saved["dataset_sha256"] == cache["dataset_sha256"]
            assert saved["world_size"] == world
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            if args.override_lr:
                for pg in optimizer.param_groups:
                    pg["lr"] = args.lr
            if amp and "scaler" in saved:
                scaler.load_state_dict(saved["scaler"])
            step = int(saved["step"])
            epoch = int(saved["epoch"])
            cursor = int(saved["cursor"])
            train_elapsed = float(saved.get("train_elapsed_seconds", 0.0))
            parent_best = float(saved["best"])
            best = float("inf")
            skips = int(saved.get("skips", 0))
            attempts = int(saved.get("attempts", step))
            val_history = list(saved.get("val_history", []))
            gates = dict(saved.get("gates", {}))
            if "rng" in saved and rank < len(saved["rng"]):
                torch.set_rng_state(saved["rng"][rank]["cpu"].cpu())
                if device.type == "cuda" and saved["rng"][rank].get("cuda") is not None:
                    torch.cuda.set_rng_state(saved["rng"][rank]["cuda"].cpu(), device)

        config = {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "cache_sha256": cache_sha,
            "dataset_sha256": cache["dataset_sha256"],
            "revision": os.getenv("IAM_REVISION"),
            "notebook": os.getenv("IAM_NOTEBOOK"),
            "parent": str(args.resume) if args.resume else ("Epoch_46_warm_start" if args.init_from_epoch46 else "fresh_init"),
            "parent_best_validation_nll": parent_best,
            "archive_mean": ARCHIVE_MEAN.tolist(),
            "archive_std": ARCHIVE_STD.tolist(),
            "train_mean": cache["mean"],
            "train_std": cache["std"],
            "vocab_size": cache["vocab_size"],
            "num_train": len(train),
            "num_validation": len(valid),
            "held_out_writers": cache["held_out_writers"],
            "world_size": world,
            "global_batch": args.batch,
            "precision": "fp32" if not amp else "FP16 projections; FP32 recurrence/alignment/MDN/NLL",
            "architecture": f"3x{args.width} Graves peephole LSTM",
            "torch": str(torch.__version__),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "split": "writer-disjoint; train-only vocabulary/scaling",
        }
        panel_train = random.Random(37).sample(train, min(2, len(train)))
        panel_val = random.Random(41).sample(valid, min(4, len(valid)))
        panelids = panel_val  # 4 fixed held-writer prompts for intermediate renders
        all_panelids = panel_train + panel_val
        probe_ids = random.Random(43).sample(valid, min(8, len(valid)))

        if rank == 0:
            write_json(out / "config.json", config)
            write_json(
                out / "panel.json",
                [
                    {
                        "index": i,
                        "line_id": cache["records"][i]["line_id"],
                        "prompt": cache["records"][i]["prompt"],
                        "writer": cache["records"][i]["writer"],
                        "split": "train" if i in set(train) else "held_writer",
                    }
                    for i in all_panelids
                ],
            )
            run = wandb.init(
                project="iam-handwriting-and-dev",
                name=args.run_name,
                group=args.group,
                job_type="smoke" if args.smoke else "train",
                config=config,
                dir=str(out),
                notes=args.hypothesis,
            )

        def snapshot(label: str, next_epoch: int, next_cursor: int):
            rng = {
                "cpu": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            }
            if world > 1:
                states = [None] * world
                dist.all_gather_object(states, rng)
            else:
                states = [rng]
            if rank == 0:
                save_atomic(
                    out / f"{label}.pt",
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                        "epoch": next_epoch,
                        "cursor": next_cursor,
                        "step": step,
                        "train_elapsed_seconds": train_elapsed,
                        "best": best,
                        "skips": skips,
                        "attempts": attempts,
                        "val_history": val_history,
                        "gates": gates,
                        "rng": states,
                        "world_size": world,
                        "dataset_sha256": cache["dataset_sha256"],
                        "mean": cache["mean"],
                        "std": cache["std"],
                        "charset": cache["charset"],
                        "config": config,
                    },
                )
                save_atomic(out / "model.pth", model.state_dict())

        # Initial validation before training step 1 (if fresh) or on resume
        if step == 0:
            val_m, _ = run_full_validation(model, cache, loader, valid, args.batch, rank, world, amp, device)
            val_history.append({"step": 0, "epoch": 0, "train_elapsed_seconds": train_elapsed, **val_m})
            if rank == 0:
                run.log({**val_m, "step": 0, "epoch": 0, "train_elapsed_seconds": train_elapsed})
                print(json.dumps({"event": "init_val", "step": 0, "train_elapsed_seconds": train_elapsed, **val_m}), flush=True)
        elif args.resume:
            val_m, _ = run_full_validation(model, cache, loader, valid, args.batch, rank, world, amp, device)
            val_history.append({"step": step, "epoch": epoch, "train_elapsed_seconds": train_elapsed, **val_m})
            if rank == 0:
                run.log({**val_m, "step": step, "epoch": epoch, "train_elapsed_seconds": train_elapsed})
                print(json.dumps({"event": "resume_val", "step": step, "train_elapsed_seconds": train_elapsed, **val_m}), flush=True)

        finished = False
        gate_failed = False
        window_norms, window_clipped, window_xy, window_pen, window_nll, window_secs = [], [], [], [], [], []
        last_25_train_nll = None
        last_ckpt_time = time.monotonic()

        while epoch < args.epochs and not finished:
            model.train()
            gen = random.Random(args.seed + epoch)
            batches = make_bucketed_batches(
                train,
                cache["records"],
                args.batch,
                gen,
                num_buckets=args.num_buckets,
                bucketed=args.bucketed,
                min_batch_size=world,
            )
            for batchindex in range(cursor, len(batches)):
                stop_flag = 0
                if rank == 0:
                    if time.monotonic() - start >= args.budget:
                        stop_flag = 1
                    elif args.max_steps > 0 and step >= args.max_steps:
                        stop_flag = 1
                if world > 1:
                    stop_t = torch.tensor(stop_flag, device=device)
                    dist.broadcast(stop_t, 0)
                    stop_flag = int(stop_t.item())
                if stop_flag:
                    finished = True
                    break

                ids = batches[batchindex]
                assert len(ids) >= world
                begin = time.monotonic()
                local = ids[rank::world]
                x, text, y, mask = loader.prepare(local)
                if args.input_noise_std > 0.0:
                    x = x.clone()
                    noise = torch.randn_like(x[:, 1:, :2]) * args.input_noise_std
                    x[:, 1:, :2] = x[:, 1:, :2] + noise * mask[:, 1:].unsqueeze(-1).to(x.dtype)

                if args.loss_reduction == "point":
                    count = mask.sum()
                    if world > 1:
                        dist.all_reduce(count)
                    denom = count.float()
                else:
                    denom = float(len(ids))

                with torch.autocast(device.type, enabled=amp, dtype=torch.float16):
                    sums, local_count = log_likelihood(executor(x, text), y, mask)
                    loss = sums.sum() * world / denom

                finite = loss.detach().isfinite().int()
                if world > 1:
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                assert finite.item(), "nonfinite loss"

                step_res = synchronized_step(
                    model,
                    optimizer,
                    scaler,
                    loss,
                    distributed=(world > 1),
                    clip_norm=clip_norm,
                    element_clip=elem_clip,
                    return_metrics=True,
                )
                attempts += 1
                applied = step_res["applied"]
                if applied:
                    step += 1
                    consec_skips = 0
                else:
                    skips += 1
                    consec_skips += 1
                skip_rate = skips / max(1, attempts)
                if consec_skips >= 12 or (attempts >= 50 and skip_rate >= 0.10):
                    raise FloatingPointError(f"Excessive AMP skips: skips={skips}, attempts={attempts}, consec={consec_skips}")

                cursor = batchindex + 1
                components = sums.detach().clone()
                total_pts = local_count.detach().clone()
                if world > 1:
                    dist.all_reduce(components)
                    dist.all_reduce(total_pts)
                pts_denom = max(1.0, float(total_pts.item()))
                xy_val = float(components[0].item() / pts_denom)
                pen_val = float(components[1].item() / pts_denom)
                nll_val = xy_val + pen_val
                step_s = time.monotonic() - begin
                train_elapsed += step_s

                row = {
                    "step": step,
                    "attempt": attempts,
                    "epoch": epoch,
                    "batch_cursor": cursor,
                    "applied": applied,
                    "xy_nll": xy_val,
                    "pen_bce": pen_val,
                    "nll": nll_val,
                    "loss_obj": float(components.sum().item() / (pts_denom if args.loss_reduction == "point" else len(ids))),
                    "pre_clip_norm": step_res["pre_clip_norm"],
                    "clipped": step_res["clipped"],
                    "valid_points": int(total_pts.item()),
                    "samples": len(ids),
                    "scale": scaler.get_scale(),
                    "skips": skips,
                    "skip_rate": skip_rate,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "seconds": step_s,
                    "elapsed_seconds": time.monotonic() - start,
                    "rank": rank,
                    "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "host_buffer_bytes": loader.host_bytes(),
                }
                if device.type == "cuda":
                    row.update(
                        allocated=torch.cuda.memory_allocated(),
                        reserved=torch.cuda.memory_reserved(),
                        peak_allocated=torch.cuda.max_memory_allocated(),
                    )
                with (out / f"rank-{rank}.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")

                if applied:
                    window_norms.append(step_res["pre_clip_norm"])
                    window_clipped.append(1.0 if step_res["clipped"] else 0.0)
                    window_xy.append(xy_val)
                    window_pen.append(pen_val)
                    window_nll.append(nll_val)
                    window_secs.append(step_s)

                # Periodic 25-update telemetry probe on rank 0
                if applied and args.probe_every_steps > 0 and (step % args.probe_every_steps == 0 or step == 1):
                    if rank == 0:
                        shrink = compute_step_shrink(model, optimizer, eps=args.eps)
                        probe_m = run_probe(model, loader, probe_ids, amp, device)
                        norms_arr = np.asarray(window_norms, dtype=np.float64)
                        probe_row = {
                            "step": step,
                            "epoch": epoch,
                            "train/xy_nll": float(np.mean(window_xy)),
                            "train/pen_bce": float(np.mean(window_pen)),
                            "train/nll": float(np.mean(window_nll)),
                            "train/grad_norm_p50": float(np.percentile(norms_arr, 50)),
                            "train/grad_norm_p99": float(np.percentile(norms_arr, 99)),
                            "train/grad_norm_max": float(np.max(norms_arr)),
                            "train/clip_frac": float(np.mean(window_clipped)),
                            "train/step_time_s": float(np.mean(window_secs)),
                            "train/amp_scale": float(scaler.get_scale()),
                            "train/amp_skips": skips,
                            "train/amp_skip_rate": float(skip_rate),
                            "sys/rss_mb": row["rss_kib"] / 1024.0,
                            **{f"train/shrink/{k}": v for k, v in shrink.items()},
                            **probe_m,
                        }
                        if device.type == "cuda":
                            probe_row["sys/gpu_mem_alloc_gb"] = torch.cuda.memory_allocated() / 2**30
                            probe_row["sys/gpu_mem_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
                        with (out / "probe-25.jsonl").open("a") as f:
                            f.write(json.dumps(probe_row) + "\n")
                        run.log(probe_row)

                        # Gate checks at step 50
                        if args.gate_check and step == 50 and "step_50" not in gates:
                            lstm_ok = all(shrink.get(m, 0.0) > 0.3 for m in ("lstm1", "lstm2", "lstm3"))
                            mix_ok = shrink.get("mixture", 0.0) > 0.3
                            skip_ok = skip_rate < 0.01
                            passed = lstm_ok and mix_ok and skip_ok
                            gates["step_50"] = {
                                "passed": passed,
                                "shrink": shrink,
                                "skip_rate": skip_rate,
                            }
                            write_json(out / "gates.json", gates)
                            print(json.dumps({"gate": "step_50", **gates["step_50"]}), flush=True)
                            if args.strict_gates and not passed:
                                gate_failed = True

                        last_25_train_nll = float(np.mean(window_nll))
                        window_norms.clear()
                        window_clipped.clear()
                        window_xy.clear()
                        window_pen.clear()
                        window_nll.clear()
                        window_secs.clear()

                # Step-based full validation + checkpoint
                if applied and args.eval_every_steps > 0 and step % args.eval_every_steps == 0:
                    val_m, val_lines = run_full_validation(model, cache, loader, valid, args.batch, rank, world, amp, device)
                    val_history.append({"step": step, "epoch": epoch, "train_elapsed_seconds": train_elapsed, **val_m})
                    val_cur = val_m["validation/nll"]
                    improved = val_cur < best
                    best = min(best, val_cur)
                    snapshot("last", epoch, cursor)
                    if improved:
                        snapshot("best", epoch, cursor)
                    last_ckpt_time = time.monotonic()
                    if rank == 0:
                        run.log({**val_m, "step": step, "epoch": epoch, "train_elapsed_seconds": train_elapsed})
                        print(json.dumps({"event": "val", "step": step, "epoch": epoch, "train_elapsed_seconds": train_elapsed, **val_m, "elapsed": time.monotonic() - start}), flush=True)
                        if args.gate_check and step == 500 and "step_500" not in gates:
                            recent_train = float(np.mean(window_nll)) if window_nll else (
                                last_25_train_nll if last_25_train_nll is not None else nll_val
                            )
                            init_val = val_history[0]["validation/nll"]
                            passed = (recent_train <= -0.7) and (val_cur < init_val)
                            gates["step_500"] = {
                                "passed": passed,
                                "train_nll": recent_train,
                                "val_nll": val_cur,
                                "init_val_nll": init_val,
                            }
                            write_json(out / "gates.json", gates)
                            print(json.dumps({"gate": "step_500", **gates["step_500"]}), flush=True)
                            if args.strict_gates and not passed:
                                gate_failed = True

                # Step-based intermediate renders every 1,500 updates
                if applied and args.render_every_steps > 0 and step % args.render_every_steps == 0:
                    if rank == 0:
                        render_panel(
                            model, cache, loader, panelids, out, f"step-{step}", run, device,
                            24 if args.smoke else None,
                        )
                        if args.gate_check and step >= 1500:
                            # Use most recent validation active attention reach or probe attention reach
                            reach_src = val_history[-1].get("validation/kappa_T_active_over_len") if val_history else None
                            if reach_src is None:
                                reach_src = run_probe(model, loader, probe_ids, amp, device)["val_probe/kappa_T_active_over_len"]
                            passed_reach = 0.9 <= float(reach_src) <= 1.2
                            gates[f"step_{step}_reach"] = {"passed": passed_reach, "kappa_T_active_over_len": float(reach_src)}
                            write_json(out / "gates.json", gates)
                            print(json.dumps({"gate": f"step_{step}_reach", **gates[f"step_{step}_reach"]}), flush=True)
                    if world > 1:
                        dist.barrier()

                # Time-based safety checkpoint every 15 minutes
                if time.monotonic() - last_ckpt_time >= 900:
                    snapshot("last", epoch, cursor)
                    last_ckpt_time = time.monotonic()

                if world > 1:
                    gf = torch.tensor(int(gate_failed) if rank == 0 else 0, device=device)
                    dist.broadcast(gf, 0)
                    gate_failed = bool(gf.item())
                if gate_failed:
                    finished = True
                    break

                del x, text, y, mask, sums, loss

                if args.max_steps > 0 and step >= args.max_steps:
                    finished = True
                    break

            if not finished:
                epoch += 1
                cursor = 0

        # Final validation, checkpoint, worst-lines table, and renders
        val_m, val_lines = run_full_validation(model, cache, loader, valid, args.batch, rank, world, amp, device)
        val_cur = val_m["validation/nll"]
        improved = val_cur < best
        best = min(best, val_cur)
        snapshot("last", epoch, cursor)
        if improved:
            snapshot("best", epoch, cursor)

        if rank == 0:
            run.log({**val_m, "step": step, "epoch": epoch, "train_elapsed_seconds": train_elapsed})
            worst = sorted(val_lines, key=lambda r: -r["nll"])[:20]
            write_json(out / "val_worst.json", worst)
            tbl = wandb.Table(columns=["line_id", "writer", "points", "xy_nll", "pen_bce", "nll", "prompt"])
            for w in worst:
                tbl.add_data(w["line_id"], w["writer"], w["points"], w["xy_nll"], w["pen_bce"], w["nll"], w["prompt"])
            run.log({"eval/worst_val_lines": tbl})

            # Reload portable weights through upstream code before final inference
            restored = models.SynthesisNetwork(3, args.width, cache["vocab_size"], device).to(device)
            restored.load_state_dict(torch.load(out / "model.pth", weights_only=True, map_location=device))
            del restored
            if not args.skip_final_render:
                render_panel(model, cache, loader, all_panelids, out, "final", run, device, 24 if args.smoke else None)
            if args.strip_checkpoints:
                strip_list = ["last.pt", "best.pt"]
                if not args.keep_model_pth:
                    strip_list.append("model.pth")
                for ckpt_name in strip_list:
                    ckpt_path = out / ckpt_name
                    if ckpt_path.exists():
                        ckpt_path.unlink()
            write_json(out / "gates.json", gates)
            write_json(out / "val_history.json", val_history + [{"step": step, "epoch": epoch, "train_elapsed_seconds": train_elapsed, **val_m}])

        if world > 1:
            dist.barrier()

        state = {
            "state": "gate_failed" if gate_failed else "complete",
            "step": step,
            "attempts": attempts,
            "completed_epochs": epoch,
            "cursor": cursor,
            "elapsed_seconds": time.monotonic() - start,
            "train_elapsed_seconds": train_elapsed,
            "best_validation_nll": best,
            "parent_best_validation_nll": parent_best,
            "final_validation_nll": val_cur,
            "final_validation_xy_nll": val_m["validation/xy_nll"],
            "final_validation_pen_bce": val_m["validation/pen_bce"],
            "skipped_updates": skips,
            "skip_rate": skips / max(1, attempts),
            "gates": gates,
        }
    except BaseException:
        state["traceback"] = traceback.format_exc()
        raise
    finally:
        if run is not None:
            run.summary.update(state)
            wandb.finish()
        write_json(out / f"status-rank-{rank}.json", state)
        if rank == 0:
            hashes = {}
            for f in out.rglob("*"):
                if f.is_file() and not f.is_symlink() and f.name != "manifest.json" and "wandb" not in f.parts:
                    hashes[str(f.relative_to(out))] = sha256_file(f)
            write_json(out / "manifest.json", hashes)
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
