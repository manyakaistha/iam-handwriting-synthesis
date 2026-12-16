#!/usr/bin/env python3
"""Phase 2 full decoding & TrOCR evaluation harness for Graves handwriting checkpoints."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys

os.environ["WANDB_MODE"] = "offline"
os.environ["MPLBACKEND"] = "Agg"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import matplotlib.pyplot as plt

import numpy as np
from PIL import Image
import torch
import wandb

HERE = Path(__file__).resolve().parent
for p in (str(HERE),):
    if p not in sys.path:
        sys.path.insert(0, p)

from iamhw.data import to_raw_strokes  # noqa: E402
from eval_sampler_trocr import (  # noqa: E402
    TROCR_MODEL_ID,
    TrOCRScorer,
    save_attention_grid,
    save_contact_sheet,
    score_text,
    sha256_file,
)
from iamhw.graves_sampler import GravesSampler, render_strokes_image  # noqa: E402


def _finish_run():
    # W&B 0.28 offline stores config/summary in its binary log; preserve readable
    # copies too so interrupted experiments can be reviewed without a sync.
    run = wandb.run
    if run is not None:
        import yaml
        config = json.loads(json.dumps(dict(run.config), default=str))
        summary = json.loads(json.dumps(dict(run.summary), default=str))
        directory = Path(run.dir)
        (directory / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=True))
        (directory / "wandb-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    wandb.finish()


PHASE01_BASELINES = {
    "real_iam_held_n40_cer_norm_mean": 0.0625,
    "real_iam_held_n40_cer_norm_median": 0.0549,
    "epoch46_held_n30_cer_norm_mean": 0.0993,
    "epoch46_held_n30_cer_norm_median": 0.0610,
    "iam_reference_points_per_char": 21.0,
    "iam_reference_lift_rate": 0.041,
}


def detect_attention_failures(attention: np.ndarray, encoded_len: int, loop_threshold: int = 85) -> dict:
    """Detect attention stall loops and premature cutoffs from phi trajectory (T, U)."""
    if len(attention) == 0:
        return {"loop_detected": True, "max_stall_run": 0, "cutoff_detected": True, "max_phi_idx": 0}
    arg_seq = attention.argmax(axis=1)
    max_run = 1
    cur_run = 1
    for i in range(1, len(arg_seq)):
        if int(arg_seq[i]) == int(arg_seq[i - 1]):
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 1
    max_idx = int(arg_seq.max())
    return {
        "loop_detected": bool(max_run > loop_threshold),
        "max_stall_run": int(max_run),
        "cutoff_detected": bool(max_idx < max(0, encoded_len - 2)),
        "max_phi_idx": max_idx,
    }


def select_validation_prompts(cache: dict, num_prompts: int, seed: int = 41) -> list[dict]:
    """Select held-writer prompts deterministically from cache validation split."""
    valid_ids = list(cache["validation"])
    pool = []
    for idx in valid_ids:
        rec = cache["records"][idx]
        prompt = rec["prompt"]
        if len(prompt.strip()) >= 15:
            pool.append({"cache_index": idx, "line_id": rec["line_id"], "writer": rec["writer"], "prompt": prompt})
    assert pool, "No validation prompts >= 15 chars found in cache"
    rng = random.Random(seed)
    chosen = rng.sample(pool, min(num_prompts, len(pool)))
    return chosen


def _norm_prompt(text: str) -> str:
    return " ".join(text.strip().lower().split())


def select_fresh_confirmation_prompts(cache: dict, num_prompts: int, seed: int = 73) -> list[dict]:
    """Select held-writer confirmation prompts disjoint from canonical final80 (seed 41) and dev80 (seed 7)
    in both line_id and normalized prompt text."""
    train_writers = {cache["records"][i]["writer"] for i in cache["train"]}
    valid_writers = {cache["records"][i]["writer"] for i in cache["validation"]}
    assert train_writers.isdisjoint(valid_writers), "Train and validation writers must be disjoint"

    old_final = select_validation_prompts(cache, 80, seed=41)
    old_final_ids = {pr["line_id"] for pr in old_final}
    old_dev_cand = select_validation_prompts(cache, 80 + 80, seed=7)
    old_dev = [pr for pr in old_dev_cand if pr["line_id"] not in old_final_ids][:80]
    assert len(old_dev) == 80

    excluded_ids = old_final_ids | {pr["line_id"] for pr in old_dev}
    excluded_texts = {_norm_prompt(pr["prompt"]) for pr in old_final} | {_norm_prompt(pr["prompt"]) for pr in old_dev}

    pool = []
    for idx in cache["validation"]:
        rec = cache["records"][idx]
        prompt = rec["prompt"]
        if len(prompt.strip()) >= 15 and rec["line_id"] not in excluded_ids and _norm_prompt(prompt) not in excluded_texts:
            pool.append({"cache_index": idx, "line_id": rec["line_id"], "writer": rec["writer"], "prompt": prompt})
    assert len(pool) >= num_prompts, f"Fresh confirmation pool too small: {len(pool)} < {num_prompts}"
    chosen = random.Random(seed).sample(pool, num_prompts)
    assert len({pr["line_id"] for pr in chosen}) == num_prompts
    assert not excluded_ids.intersection(pr["line_id"] for pr in chosen)
    assert not excluded_texts.intersection(_norm_prompt(pr["prompt"]) for pr in chosen)
    return chosen


def save_blind_read_sheet(entries: list[dict], out_img: Path, out_key: Path, max_items: int = 12):
    """Render held-writer rollouts without transcript labels for blind human evaluation."""
    items = entries[:max_items]
    if not items:
        return
    fig, axes = plt.subplots(len(items), 1, figsize=(12, max(3.0, 1.4 * len(items))))
    if len(items) == 1:
        axes = [axes]
    key = []
    for idx, (ax, item) in enumerate(zip(axes, items), 1):
        img = Image.open(item["image_path"])
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"Sample #{idx:02d}", fontsize=9, loc="left", pad=2)
        key.append({
            "sample_num": idx,
            "line_id": item["line_id"],
            "writer": item["writer"],
            "seed": item["seed"],
            "bias": item["bias"],
            "prompt": item["prompt"],
            "trocr_pred": item["trocr_pred"],
            "cer_norm": item["cer_norm"],
        })
    fig.suptitle("Blind Human Reading Sheet (Labels in blind_read_key.json)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_img, dpi=150)
    plt.close(fig)
    out_key.write_text(json.dumps(key, indent=2) + "\n")


def evaluate_batch(
    sampler: GravesSampler,
    scorer: TrOCRScorer,
    prompts: list[dict],
    seeds: list[int],
    bias: float,
    render_dir: Path,
    tag: str,
) -> tuple[list[dict], list[dict]]:
    render_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for p_idx, p_info in enumerate(prompts):
        for seed in seeds:
            sampled = sampler.sample(p_info["prompt"], bias=bias, seed=seed, pen_mode="bernoulli")
            m = sampled["metrics"]
            fail = detect_attention_failures(sampled["attention"], len(m["encoded_prompt"]))
            img = render_strokes_image(sampled["strokes_raw"])
            img_path = render_dir / f"{tag}_{p_idx:02d}_s{seed}_b{bias}.png"
            img.save(img_path)
            predictions = scorer.predict_batch([img], batch_size=1)
            assert len(predictions) == 1, "TrOCR returned an incomplete prediction"
            item = {
                "tag": tag,
                "line_id": p_info["line_id"],
                "writer": p_info["writer"],
                "prompt": p_info["prompt"],
                "seed": seed,
                "bias": bias,
                "image_path": str(img_path),
                **m,
                **fail,
            }
            item["trocr_pred"] = predictions[0]
            item.update(score_text(predictions[0], item["prompt"]))
            if wandb.run is not None:
                wandb.log({"sample/cer_norm": item["cer_norm"], "sample/clean_stop": int(m["stopped_cleanly"]),
                           "sample/loop": int(fail["loop_detected"]), "sample/retries": m.get("retry_count", 0)})
            if len(items) < 6:
                item["attention"] = sampled["attention"]
            items.append(item)
            # Preserve completed readings if the external guard or platform stops a job.
            partial = [{k: v for k, v in row.items() if k != "attention"} for row in items]
            tmp = render_dir.parent / f"{tag}_partial.tmp"
            tmp.write_text(json.dumps(partial, indent=2) + "\n")
            tmp.replace(render_dir.parent / f"{tag}_partial.json")
            if len(items) % 20 == 0:
                print(json.dumps({"event": "progress", "tag": tag, "rows": len(items)}), flush=True)
            img.close()

    clean_rows = [{k: v for k, v in it.items() if k != "attention"} for it in items]
    return clean_rows, items


def summarize_rows(rows: list[dict]) -> dict:
    cers_norm = [r["cer_norm"] for r in rows]
    cers_raw = [r["cer_raw"] for r in rows]
    wers = [r["wer_norm"] for r in rows]
    ppcs = [r["points_per_char"] for r in rows]
    lifts = [r["lift_rate"] for r in rows]
    drifts = [r["baseline_drift_deg"] for r in rows]
    abs_drifts = [abs(r["baseline_drift_deg"]) for r in rows]
    reaches = [r["kappa_final_active_over_len"] for r in rows]

    sorted_cer = sorted(cers_norm)
    p90_idx = min(len(sorted_cer) - 1, round(0.9 * (len(sorted_cer) - 1)))
    return {
        "n_samples": len(rows),
        "cer_norm_mean": float(statistics.mean(cers_norm)),
        "cer_norm_median": float(statistics.median(cers_norm)),
        "cer_norm_p90": float(sorted_cer[p90_idx]),
        "cer_norm_min": float(min(cers_norm)),
        "cer_norm_max": float(max(cers_norm)),
        "cer_raw_mean": float(statistics.mean(cers_raw)),
        "cer_raw_median": float(statistics.median(cers_raw)),
        "wer_norm_mean": float(statistics.mean(wers)),
        "non_terminating_rate": float(statistics.mean(0.0 if r["stopped_cleanly"] else 1.0 for r in rows)),
        "hit_cap_rate": float(statistics.mean(1.0 if r["hit_cap"] else 0.0 for r in rows)),
        "retry_count_mean": float(statistics.mean(r.get("retry_count", 0) for r in rows)),
        "retry_exhaustion_rate": float(statistics.mean(r.get("retry_exhausted", False) for r in rows)),
        "stopped_cleanly_rate": float(statistics.mean(1.0 if r["stopped_cleanly"] else 0.0 for r in rows)),
        "loop_rate": float(statistics.mean(1.0 if r["loop_detected"] else 0.0 for r in rows)),
        "cutoff_rate": float(statistics.mean(1.0 if r["cutoff_detected"] else 0.0 for r in rows)),
        "points_per_char_mean": float(statistics.mean(ppcs)),
        "points_per_char_median": float(statistics.median(ppcs)),
        "lift_rate_mean": float(statistics.mean(lifts)),
        "baseline_drift_deg_mean": float(statistics.mean(drifts)),
        "baseline_drift_abs_deg_mean": float(statistics.mean(abs_drifts)),
        "kappa_final_active_over_len_mean": float(statistics.mean(reaches)),
    }


def main():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", type=Path, help="Trained Phase 1 checkpoint (best.pt / last.pt)")
    src.add_argument("--epoch46", type=Path, help="Upstream X-rayLaser repo dir containing checkpoints/Epoch_46")
    src.add_argument("--transformer-checkpoint", type=Path, help="Pure Transformer checkpoint (transformer_hw)")
    p.add_argument("--transformer-window", type=str, default="none", help="'none' or 'back,ahead' (Transformer only)")
    p.add_argument("--sweep-prompt-seed", type=int, default=None,
                   help="Draw bias-sweep prompts from a separate dev panel (disjoint from the final panel)")
    p.add_argument("--cache", type=Path, required=True, help="cache_trunc700*.pt")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bias-sweep", type=str, default="0.5,0.75,1.0,1.25")
    p.add_argument("--sweep-prompts", type=int, default=8)
    p.add_argument("--sweep-seeds", type=str, default=None,
                   help="Comma-separated dev sampling seeds; defaults to the first final sampling seed")
    p.add_argument("--bias", type=str, default="auto", help="Float bias for full eval or 'auto' to pick best from sweep")
    p.add_argument("--num-prompts", type=int, default=20)
    p.add_argument("--seeds", type=str, default="101,202,303")
    p.add_argument("--prompt-seed", type=int, default=41)
    p.add_argument("--trocr-model", type=str, default=TROCR_MODEL_ID)
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--dev-only", action="store_true", help="Sweep disjoint dev prompts without evaluating final prompts")
    p.add_argument("--fresh-confirmation", action="store_true",
                   help="Select held-writer confirmation prompts disjoint from canonical final80 (seed 41) and dev80 (seed 7) in both line_id and normalized text")
    p.add_argument("--transformer-stop-threshold", type=float, default=0.5)
    p.add_argument("--transformer-stop-near-end", type=int, default=2)
    p.add_argument("--transformer-prenet-dropout", type=float, default=None,
                   help="Decode-only dropout override; keeps the trained prenet layers and all weights")
    p.add_argument("--transformer-reject-retries", type=int, default=0)
    p.add_argument("--transformer-prompt-stop", action="store_true")
    p.add_argument("--transformer-points-per-char", type=int, default=32)
    p.add_argument("--transformer-repetition-guard", action="store_true")
    args = p.parse_args()

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    os.environ["WANDB_DIR"] = str(out)

    run = wandb.init(project="iam-handwriting-and-dev", name=args.run_name or out.name,
                     group="transformer-dev" if args.dev_only else "phase2-trocr-eval",
                     job_type="eval", dir=str(out), tags=["cpu", "held-out-writer", "sampler"],
                     config={"command": sys.argv, "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                             "cpu_threads": 1, "trocr_batch_size": 1, "pretrained_generator": False})
    run.summary["run_status"] = "running"
    torch.set_num_threads(1)
    if args.cache.stat().st_size > 256 * 1024**2:
        raise ValueError('Oversized local cache; use an authorized GPU')
    for checkpoint in [args.checkpoint, args.transformer_checkpoint]:
        if checkpoint is not None:
            if checkpoint.stat().st_size > 256 * 1024**2:
                raise ValueError('Oversized local checkpoint; use an authorized GPU')
    cache = torch.load(args.cache, weights_only=True)

    if args.checkpoint is not None:
        ckpt_state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        assert ckpt_state["charset"] == cache["charset"], "Checkpoint charset does not match cache charset!"
        sampler = GravesSampler.from_checkpoint(args.checkpoint, device="cpu")
        model_label = f"checkpoint:{args.checkpoint.name}"
        source_info = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint)}
    elif args.transformer_checkpoint is not None:
        from iamhw.transformer_sampler import TransformerSampler
        from iamhw import transformer as transformer_module, transformer_sampler as transformer_sampler_module
        ckpt_state = torch.load(args.transformer_checkpoint, map_location="cpu", weights_only=False)
        assert ckpt_state["charset"] == cache["charset"], "Checkpoint charset does not match cache charset!"
        window = None if args.transformer_window == "none" else tuple(int(v) for v in args.transformer_window.split(","))
        sampler = TransformerSampler.from_checkpoint(args.transformer_checkpoint, device="cpu", window=window,
                    stop_threshold=args.transformer_stop_threshold, stop_near_end=args.transformer_stop_near_end,
                    reject_retries=args.transformer_reject_retries, prompt_stop=args.transformer_prompt_stop,
                    points_per_char=args.transformer_points_per_char, repetition_guard=args.transformer_repetition_guard)
        if args.transformer_prenet_dropout is not None:
            assert 0 <= args.transformer_prenet_dropout < 1
            assert sampler.model.prenet2 is not None, "Cannot add an untrained prenet"
            sampler.model.prenet_dropout = args.transformer_prenet_dropout
        model_label = f"transformer:{args.transformer_checkpoint.name}"
        source_info = {"transformer_checkpoint": str(args.transformer_checkpoint),
                       "checkpoint_sha256": sha256_file(args.transformer_checkpoint), "window": args.transformer_window,
                       "stop_threshold": args.transformer_stop_threshold, "stop_near_end": args.transformer_stop_near_end,
                       "reject_retries": args.transformer_reject_retries,
                       "prompt_stop": args.transformer_prompt_stop,
                       "points_per_char": args.transformer_points_per_char,
                       "repetition_guard": args.transformer_repetition_guard,
                       "retry_seed_stride": 1000003,
                       "sampler_sha256": sha256_file(Path(transformer_sampler_module.__file__)),
                       "model_code_sha256": sha256_file(Path(transformer_module.__file__)),
                       "scorer_code_sha256": sha256_file(HERE / "eval_sampler_trocr.py"),
                       "text_scores_sha256": sha256_file(HERE / "text_scores.py"),
                       "trained_prenet_dropout": ckpt_state["model_config"]["prenet_dropout"],
                       "decode_prenet_dropout": sampler.model.prenet_dropout,
                       "rng_policy": "sample seed controls MDN noise and always-on prenet dropout"}
    else:
        sampler = GravesSampler.from_epoch46(args.epoch46, device="cpu")
        model_label = "epoch46"
        source_info = {"epoch46_dir": str(args.epoch46)}

    run.config.update({"source": source_info, "cache_sha256": sha256_file(args.cache),
                       "torch": str(torch.__version__), "architecture": model_label})
    scorer = TrOCRScorer(model_id=args.trocr_model, device="cpu")
    if args.fresh_confirmation:
        assert not args.dev_only, "--fresh-confirmation cannot be combined with --dev-only"
        prompts = select_fresh_confirmation_prompts(cache, args.num_prompts, seed=args.prompt_seed)
    else:
        prompts = select_validation_prompts(cache, args.num_prompts, seed=args.prompt_seed)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    sweep_seeds = [int(s.strip()) for s in args.sweep_seeds.split(",") if s.strip()] if args.sweep_seeds else seeds[:1]
    assert seeds and sweep_seeds
    sweep_biases = [float(b.strip()) for b in args.bias_sweep.split(",") if b.strip()] if args.bias_sweep else []

    sweep_summary = []
    if sweep_biases and args.sweep_prompts > 0:
        if args.sweep_prompt_seed is not None:
            final_ids = {pr["line_id"] for pr in prompts}
            dev = select_validation_prompts(cache, args.sweep_prompts + len(prompts), seed=args.sweep_prompt_seed)
            sweep_prompts = [pr for pr in dev if pr["line_id"] not in final_ids][:args.sweep_prompts]
            assert len(sweep_prompts) == args.sweep_prompts
            assert not final_ids.intersection(pr["line_id"] for pr in sweep_prompts)
        else:
            sweep_prompts = prompts[:args.sweep_prompts]
        for b in sweep_biases:
            sw_rows, _ = evaluate_batch(
                sampler, scorer, sweep_prompts, sweep_seeds, b, out / "renders_sweep", f"sweep_b{b}"
            )
            st = summarize_rows(sw_rows)
            (out / f"sweep_rows_b{b}.json").write_text(json.dumps(sw_rows, indent=2) + "\n")
            sweep_summary.append({"bias": b, **st})
            print(json.dumps({"event": "bias_sweep", "bias": b, "cer_norm_mean": round(st["cer_norm_mean"], 4), "stopped_cleanly": st["stopped_cleanly_rate"], "loop_rate": st["loop_rate"]}), flush=True)
        (out / "bias_sweep.json").write_text(json.dumps(sweep_summary, indent=2) + "\n")

    if args.bias.strip().lower() == "auto":
        assert sweep_summary, "Cannot use --bias auto without a non-empty --bias-sweep"
        eligible = [r for r in sweep_summary if r["stopped_cleanly_rate"] >= 0.75]
        if eligible:
            best_sw = min(
                eligible,
                key=lambda r: (r["cer_norm_mean"], 1.0 - r["stopped_cleanly_rate"], r["loop_rate"]),
            )
        else:
            best_sw = min(
                sweep_summary,
                key=lambda r: (r["cer_norm_mean"] + 0.5 * r["non_terminating_rate"], r["loop_rate"]),
            )
        chosen_bias = float(best_sw["bias"])
    else:
        chosen_bias = float(args.bias)

    (out / "provenance.json").write_text(json.dumps({
        "command": sys.argv, "source": source_info, "cache_sha256": sha256_file(args.cache),
        "final_panel": prompts, "dev_only": args.dev_only, "fresh_confirmation": args.fresh_confirmation, "chosen_bias": chosen_bias,
        "seeds": seeds, "sweep_seeds": sweep_seeds, "trocr_model": args.trocr_model,
        "cpu_threads": 1, "trocr_batch_size": 1, "streaming_evaluation": True,
    }, indent=2) + "\n")
    if args.dev_only:
        assert args.sweep_prompt_seed is not None, "Dev-only requires a disjoint dev panel"
        import gc
        del scorer, sampler, ckpt_state
        gc.collect()
        try:
            run.log({"bias_sweep": wandb.Table(dataframe=__import__("pandas").DataFrame(sweep_summary))})
            best_stats = next(row for row in sweep_summary if row["bias"] == chosen_bias)
            run.summary.update({**best_stats, "chosen_bias": chosen_bias, "run_status": "completed"})
            worst = sorted(sw_rows, key=lambda row: row["cer_norm"], reverse=True)[:20]
            run.log({"worst_errors_last_bias": wandb.Table(columns=["line_id", "writer", "prompt", "prediction", "cer"],
                     data=[[r["line_id"], r["writer"], r["prompt"], r["trocr_pred"], r["cer_norm"]] for r in worst])})
        finally:
            _finish_run()
        print(json.dumps({"event": "dev_complete", "chosen_bias": chosen_bias}), flush=True)
        return

    eval_rows, full_items = evaluate_batch(
        sampler, scorer, prompts, seeds, chosen_bias, out / "renders", f"eval_b{chosen_bias}"
    )
    eval_summary = summarize_rows(eval_rows)
    import gc
    del scorer, sampler, ckpt_state
    gc.collect()

    (out / "rows.json").write_text(json.dumps(eval_rows, indent=2) + "\n")
    save_blind_read_sheet(eval_rows, out / "blind_read_sheet.png", out / "blind_read_key.json", max_items=12)
    save_contact_sheet(eval_rows, out / "samples_with_prompts.png", f"Phase 2 Held-Writer Samples ({model_label}, bias={chosen_bias})", max_items=12)
    save_attention_grid(full_items, out / "attention_grid.png", f"Phase 2 Attention Grids ({model_label}, bias={chosen_bias})", max_items=6)

    summary = {
        "model": model_label,
        "source": source_info,
        "cache": str(args.cache),
        "cache_sha256": sha256_file(args.cache),
        "trocr_model": args.trocr_model,
        "chosen_bias": chosen_bias,
        "num_prompts": len(prompts),
        "seeds": seeds,
        "bias_sweep": sweep_summary,
        "eval_summary": eval_summary,
        "phase01_baselines": PHASE01_BASELINES,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    run.log({
        "phase2/cer_norm_mean": eval_summary["cer_norm_mean"],
        "phase2/cer_norm_median": eval_summary["cer_norm_median"],
        "phase2/non_terminating_rate": eval_summary["non_terminating_rate"],
        "phase2/loop_rate": eval_summary["loop_rate"],
        "phase2/cutoff_rate": eval_summary["cutoff_rate"],
        "phase2/points_per_char_mean": eval_summary["points_per_char_mean"],
        "phase2/lift_rate_mean": eval_summary["lift_rate_mean"],
        "phase2/samples_with_prompts": wandb.Image(str(out / "samples_with_prompts.png")),
        "phase2/attention_grid": wandb.Image(str(out / "attention_grid.png")),
    })
    run.summary.update({**eval_summary, "chosen_bias": chosen_bias, "run_status": "completed"})
    worst = sorted(eval_rows, key=lambda row: row["cer_norm"], reverse=True)[:20]
    run.log({"worst_errors": wandb.Table(columns=["line_id", "writer", "prompt", "prediction", "cer"],
             data=[[r["line_id"], r["writer"], r["prompt"], r["trocr_pred"], r["cer_norm"]] for r in worst])})
    _finish_run()

    hashes = {}
    for f in sorted(out.rglob("*")):
        if f.is_file() and not f.is_symlink() and f.name != "manifest.json" and "wandb" not in f.parts:
            hashes[str(f.relative_to(out))] = sha256_file(f)
    (out / "manifest.json").write_text(json.dumps(hashes, indent=2) + "\n")

    print(json.dumps({"event": "phase2_complete", "chosen_bias": chosen_bias, **eval_summary}, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        if wandb.run is not None:
            wandb.run.summary["run_status"] = "failed"
        raise
    finally:
        _finish_run()
