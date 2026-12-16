"""Phase 0.1 / Phase 2 evaluator: Graves sampler, stop rule, canonical renderer, and TrOCR CER."""
import argparse
import hashlib
import html
import json
import os
import pickle
import random
import re
import sys
import time
from pathlib import Path

os.environ["WANDB_MODE"] = "offline"
os.environ["MPLBACKEND"] = "Agg"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import matplotlib.pyplot as plt

import numpy as np
from PIL import Image, ImageDraw
import torch
import wandb

HERE = Path(__file__).resolve().parent
for p in (str(HERE),):
    if p not in sys.path:
        sys.path.insert(0, p)

from iamhw.data import ARCHIVE_MEAN, ARCHIVE_STD  # noqa: E402
from iamhw.graves_sampler import (  # noqa: E402
    GravesSampler,
    compute_stroke_metrics,
    render_strokes_image,
)

TROCR_MODEL_ID = "microsoft/trocr-base-handwritten"


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


from text_scores import levenshtein, normalize_text, score_text


class TrOCRScorer:
    def __init__(self, model_id: str = TROCR_MODEL_ID, device: str = "cpu"):
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self.device = torch.device(device)
        if self.device.type == 'cpu' and model_id != TROCR_MODEL_ID:
            raise ValueError('Local CPU OCR is bounded to the canonical TrOCR base model; use an authorized GPU for other models')
        if self.device.type == 'cpu':
            torch.set_num_threads(1)
        self.processor = TrOCRProcessor.from_pretrained(model_id)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_id, low_cpu_mem_usage=True).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict_batch(self, images: list[Image.Image], batch_size: int = 1) -> list[str]:
        if self.device.type == 'cpu':
            batch_size = 1
        preds = []
        for i in range(0, len(images), batch_size):
            chunk = images[i:i + batch_size]
            pixel_values = self.processor(images=chunk, return_tensors="pt").pixel_values.to(self.device)
            generated_ids = self.model.generate(pixel_values, max_new_tokens=96)
            preds.extend(self.processor.batch_decode(generated_ids, skip_special_tokens=True))
        return preds


def select_held_lines(dataset_path: Path, charset: str, per_split: int = 40, max_points: int = 900) -> list[dict]:
    with dataset_path.open("rb") as f:
        corpus = pickle.load(f)
    held = set(random.Random(17).sample(sorted(corpus), 20))
    allowed = set(charset)
    pool = []
    for writer, lines in sorted(corpus.items()):
        if writer not in held:
            continue
        for line in lines:
            text = html.unescape(line["text"])
            if len(line["trajectory"]) <= max_points and len(text) >= 15 and all(c in allowed for c in text):
                pool.append(dict(writer=writer, line_id=line["line_id"], text=text, trajectory=line["trajectory"]))
    rng = random.Random(1)
    chosen = rng.sample(pool, min(per_split, len(pool)))
    return chosen


def save_contact_sheet(entries: list[dict], out_path: Path, title: str, max_items: int = 12):
    items = entries[:max_items]
    if not items:
        return
    fig, axes = plt.subplots(len(items), 1, figsize=(13, max(3.0, 1.55 * len(items))))
    if len(items) == 1:
        axes = [axes]
    for ax, item in zip(axes, items):
        img = Image.open(item["image_path"])
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        lbl = (
            f"REF: {item['prompt']}  |  TrOCR: {item['trocr_pred']}  "
            f"(CER={item['cer_norm']:.3f}, ppc={item['points_per_char']:.1f}, "
            f"lift={item['lift_rate']*100:.1f}%, stop={'ok' if item.get('stopped_cleanly', True) else 'CAP'})"
        )
        ax.set_title(lbl, fontsize=8.5, loc="left", pad=3)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_attention_grid(entries: list[dict], out_path: Path, title: str, max_items: int = 6):
    items = [e for e in entries if "attention" in e][:max_items]
    if not items:
        return
    fig, axes = plt.subplots(len(items), 2, figsize=(14, max(3.0, 2.2 * len(items))), gridspec_kw={"width_ratios": [1.3, 1.0]})
    if len(items) == 1:
        axes = np.array([axes])
    for row_axes, item in zip(axes, items):
        img = Image.open(item["image_path"])
        row_axes[0].imshow(img)
        row_axes[0].set_title(f"{item['prompt']} (seed={item.get('seed')}, b={item.get('bias')})", fontsize=9)
        row_axes[0].axis("off")
        row_axes[1].imshow(item["attention"].T, origin="lower", aspect="auto", cmap="viridis")
        row_axes[1].set_title(f"Attention (steps={item['steps']}, cap={item['cap']}, clean={item['stopped_cleanly']})", fontsize=9)
        row_axes[1].set_xlabel("Stroke step")
        row_axes[1].set_ylabel("Char index")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def summarize_group(rows: list[dict]) -> dict:
    cer_raw = np.array([r["cer_raw"] for r in rows])
    cer_norm = np.array([r["cer_norm"] for r in rows])
    wer_norm = np.array([r["wer_norm"] for r in rows])
    ppc = np.array([r["points_per_char"] for r in rows])
    lifts = np.array([r["lift_rate"] for r in rows])
    drift = np.array([abs(r["baseline_drift_deg"]) for r in rows])
    out = dict(
        count=len(rows),
        cer_raw_mean=float(cer_raw.mean()),
        cer_raw_p50=float(np.median(cer_raw)),
        cer_raw_p90=float(np.percentile(cer_raw, 90)),
        cer_norm_mean=float(cer_norm.mean()),
        cer_norm_p50=float(np.median(cer_norm)),
        cer_norm_p90=float(np.percentile(cer_norm, 90)),
        cer_norm_min=float(cer_norm.min()),
        cer_norm_max=float(cer_norm.max()),
        wer_norm_mean=float(wer_norm.mean()),
        points_per_char_mean=float(ppc.mean()),
        points_per_char_p50=float(np.median(ppc)),
        lift_rate_mean=float(lifts.mean()),
        abs_drift_deg_mean=float(drift.mean()),
    )
    if "hit_cap" in rows[0]:
        out["hit_cap_count"] = int(sum(1 for r in rows if r["hit_cap"]))
        out["hit_cap_rate"] = float(np.mean([r["hit_cap"] for r in rows]))
        out["stopped_cleanly_rate"] = float(np.mean([r["stopped_cleanly"] for r in rows]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("upstream", type=Path)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--checkpoint", type=Path, help="Optional trained checkpoint; defaults to Epoch_46")
    ap.add_argument("--mode", choices=("phase0", "bias_sweep", "full_20x3"), default="phase0")
    ap.add_argument("--bias", type=float, default=1.0)
    ap.add_argument("--n-held-real", type=int, default=40)
    ap.add_argument("--n-prompts", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[17, 18, 19])
    ap.add_argument("--trocr-device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    t0 = time.monotonic()

    if args.checkpoint:
        sampler = GravesSampler.from_checkpoint(args.checkpoint, args.upstream, device="cpu")
        ckpt_sha = sha256_file(args.checkpoint)
        model_label = f"ckpt:{args.checkpoint.name}"
    else:
        sampler = GravesSampler.from_epoch46(args.upstream, device="cpu")
        ckpt_sha = sha256_file(args.upstream / "checkpoints" / "Epoch_46" / "model.pt")
        model_label = "Epoch_46"

    held_lines = select_held_lines(args.dataset, sampler.charset, per_split=args.n_held_real)
    scorer = TrOCRScorer(TROCR_MODEL_ID, device=args.trocr_device)

    config = dict(
        mode=args.mode,
        model_label=model_label,
        checkpoint_sha256=ckpt_sha,
        dataset=str(args.dataset),
        dataset_sha256=sha256_file(args.dataset),
        trocr_model=TROCR_MODEL_ID,
        trocr_device=args.trocr_device,
        bias=args.bias,
        n_held_real=len(held_lines),
        n_prompts=args.n_prompts,
        seeds=args.seeds,
        pen_mode="bernoulli",
        stop_rule="argmax(phi) == len(text+' ')-1 and eos_flag==1, cap=40*len(text)",
    )
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    renders_dir = args.output / "renders"
    for sub in ("real", "redpen", "prompts", "bias_sweep"):
        (renders_dir / sub).mkdir(parents=True, exist_ok=True)

    all_rows = []

    with wandb.init(
        project="iam-handwriting-and-dev",
        name=args.output.name,
        group="phase0-sampler-trocr" if args.mode == "phase0" else "phase2-eval",
        job_type="eval",
        dir=str(args.output),
        config=config,
    ) as run:
        # 1. Real held-writer IAM lines
        real_rows, real_imgs = [], []
        for idx, item in enumerate(held_lines):
            raw = item["trajectory"].astype(np.float64).copy()
            raw[:, :2] = raw[:, :2] * ARCHIVE_STD + ARCHIVE_MEAN
            img = render_strokes_image(raw)
            img_path = renders_dir / "real" / f"real_{idx:02d}_{item['line_id']}.png"
            img.save(img_path)
            m = compute_stroke_metrics(raw, item["text"])
            real_rows.append(dict(
                split="real_iam_held",
                sample_id=item["line_id"],
                writer=item["writer"],
                prompt=item["text"],
                steps=len(raw),
                image_path=str(img_path),
                **m,
            ))
            real_imgs.append(img)
        real_preds = scorer.predict_batch(real_imgs)
        for row, pred in zip(real_rows, real_preds):
            row["trocr_pred"] = pred
            row.update(score_text(pred, row["prompt"]))
        all_rows.extend(real_rows)
        save_contact_sheet(real_rows, args.output / "real_samples.png",
                           f"Real IAM held-writer lines (n={len(real_rows)})", max_items=12)

        # 2. Positive control ("red pen", "pen red") when running phase0
        redpen_rows = []
        if args.mode == "phase0":
            red_imgs = []
            for p_idx, prompt in enumerate(("red pen", "pen red")):
                for seed in (101, 202, 303):
                    res = sampler.sample(prompt, bias=args.bias, seed=seed, pen_mode="bernoulli")
                    img = render_strokes_image(res["strokes_raw"])
                    img_path = renders_dir / "redpen" / f"{prompt.replace(' ', '_')}_s{seed}.png"
                    img.save(img_path)
                    row = dict(
                        split="epoch46_redpen",
                        sample_id=f"redpen_{p_idx}_s{seed}",
                        prompt=prompt,
                        seed=seed,
                        bias=args.bias,
                        image_path=str(img_path),
                        attention=res["attention"],
                        **res["metrics"],
                    )
                    redpen_rows.append(row)
                    red_imgs.append(img)
            for row, pred in zip(redpen_rows, scorer.predict_batch(red_imgs)):
                row["trocr_pred"] = pred
                row.update(score_text(pred, row["prompt"]))
            save_contact_sheet(redpen_rows, args.output / "epoch46_redpen.png",
                               f"{model_label} positive control: red pen / pen red (bias={args.bias})", max_items=6)
            save_attention_grid(redpen_rows, args.output / "epoch46_redpen_attention.png",
                                f"{model_label} red pen / pen red attention", max_items=6)
            for r in redpen_rows:
                r_clean = {k: v for k, v in r.items() if k != "attention"}
                all_rows.append(r_clean)

        # 3. Held-writer prompts x seeds
        prompt_items = held_lines[:args.n_prompts]
        prompt_rows, prompt_imgs = [], []
        for p_idx, item in enumerate(prompt_items):
            for seed in args.seeds:
                res = sampler.sample(item["text"], bias=args.bias, seed=seed, pen_mode="bernoulli")
                img = render_strokes_image(res["strokes_raw"])
                img_path = renders_dir / "prompts" / f"p{p_idx:02d}_{item['line_id']}_s{seed}.png"
                img.save(img_path)
                row = dict(
                    split=f"{model_label}_prompts",
                    sample_id=f"{item['line_id']}_s{seed}",
                    line_id=item["line_id"],
                    prompt=item["text"],
                    seed=seed,
                    bias=args.bias,
                    image_path=str(img_path),
                    attention=res["attention"],
                    **res["metrics"],
                )
                prompt_rows.append(row)
                prompt_imgs.append(img)
        for row, pred in zip(prompt_rows, scorer.predict_batch(prompt_imgs)):
            row["trocr_pred"] = pred
            row.update(score_text(pred, row["prompt"]))
        save_contact_sheet(prompt_rows, args.output / "epoch46_prompts.png",
                           f"{model_label} held-writer prompts (bias={args.bias}, n={len(prompt_rows)})", max_items=12)
        save_attention_grid(prompt_rows, args.output / "epoch46_prompts_attention.png",
                            f"{model_label} held-writer attention", max_items=6)

        # Shuffled-transcript CER sanity check on the generated prompt samples
        rng_shuf = random.Random(99)
        prompt_pool = [r["prompt"] for r in prompt_rows]
        shuf_targets = prompt_pool.copy()
        while any(a == b for a, b in zip(prompt_pool, shuf_targets)) and len(set(prompt_pool)) > 1:
            rng_shuf.shuffle(shuf_targets)
        shuffled_cer = [score_text(r["trocr_pred"], ref)["cer_norm"] for r, ref in zip(prompt_rows, shuf_targets)]

        for r in prompt_rows:
            all_rows.append({k: v for k, v in r.items() if k != "attention"})

        # 4. Bias sweep on 4 prompts
        bias_summary = {}
        if args.mode in ("phase0", "bias_sweep"):
            bias_rows_all = []
            for b in (0.5, 0.75, 1.0, 1.25):
                b_rows, b_imgs = [], []
                for p_idx, item in enumerate(prompt_items[:4]):
                    res = sampler.sample(item["text"], bias=b, seed=17 + p_idx, pen_mode="bernoulli")
                    img = render_strokes_image(res["strokes_raw"])
                    img_path = renders_dir / "bias_sweep" / f"b{b:.2f}_p{p_idx}.png"
                    img.save(img_path)
                    b_rows.append(dict(
                        split=f"bias_{b}",
                        sample_id=f"b{b}_p{p_idx}",
                        prompt=item["text"],
                        seed=17 + p_idx,
                        bias=b,
                        image_path=str(img_path),
                        **res["metrics"],
                    ))
                    b_imgs.append(img)
                for row, pred in zip(b_rows, scorer.predict_batch(b_imgs)):
                    row["trocr_pred"] = pred
                    row.update(score_text(pred, row["prompt"]))
                bias_summary[str(b)] = summarize_group(b_rows)
                bias_rows_all.extend(b_rows)
                all_rows.extend(b_rows)
            save_contact_sheet(bias_rows_all, args.output / "epoch46_bias.png",
                               f"{model_label} bias sweep b in {{0.5, 0.75, 1.0, 1.25}}", max_items=16)

        summary = {
            "elapsed_seconds": time.monotonic() - t0,
            "real_iam_held": summarize_group(real_rows),
            "generated_prompts": summarize_group(prompt_rows),
            "shuffled_prompt_cer_norm_mean": float(np.mean(shuffled_cer)),
            "bias_sweep": bias_summary,
        }
        if redpen_rows:
            summary["redpen_control"] = summarize_group(redpen_rows)

        # Log W&B metrics, contact sheets, and worst-errors table
        flat_log = {
            "real/cer_norm_mean": summary["real_iam_held"]["cer_norm_mean"],
            "real/cer_norm_p50": summary["real_iam_held"]["cer_norm_p50"],
            "gen/cer_norm_mean": summary["generated_prompts"]["cer_norm_mean"],
            "gen/cer_norm_p50": summary["generated_prompts"]["cer_norm_p50"],
            "gen/hit_cap_rate": summary["generated_prompts"]["hit_cap_rate"],
            "gen/stopped_cleanly_rate": summary["generated_prompts"]["stopped_cleanly_rate"],
            "gen/points_per_char_mean": summary["generated_prompts"]["points_per_char_mean"],
            "gen/lift_rate_mean": summary["generated_prompts"]["lift_rate_mean"],
            "gen/shuffled_cer_norm_mean": summary["shuffled_prompt_cer_norm_mean"],
        }
        for name in ("real_samples.png", "epoch46_redpen.png", "epoch46_prompts.png", "epoch46_bias.png"):
            p_img = args.output / name
            if p_img.exists():
                flat_log[f"media/{name}"] = wandb.Image(str(p_img))

        worst = sorted(prompt_rows, key=lambda r: -r["cer_norm"])[:15]
        table = wandb.Table(columns=["sample_id", "prompt", "trocr_pred", "cer_norm", "ppc", "lift_rate", "stopped_cleanly"])
        for r in worst:
            table.add_data(r["sample_id"], r["prompt"], r["trocr_pred"], r["cer_norm"],
                           r["points_per_char"], r["lift_rate"], r["stopped_cleanly"])
        flat_log["eval/worst_generated"] = table
        run.log(flat_log)
        run.summary.update(summary)

    (args.output / "rows.json").write_text(json.dumps(all_rows, indent=2) + "\n")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
