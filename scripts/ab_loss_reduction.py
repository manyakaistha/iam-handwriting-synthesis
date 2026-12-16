"""CPU A/B: compare loss reduction, clipping, batch size, and optimizer on identical subset."""


import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

os.environ["WANDB_MODE"] = "offline"

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for p in (str(HERE),):
    if p not in sys.path:
        sys.path.insert(0, p)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("upstream", type=Path)
    a.add_argument("cache", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("--arm", choices=("point", "line"), default=None)
    a.add_argument("--loss-reduction", choices=("point", "line"), default=None)
    a.add_argument("--optimizer", choices=("rmsprop", "adamw"), default="rmsprop")
    a.add_argument("--lr", type=float, default=1e-4)
    a.add_argument("--eps", type=float, default=1e-4)
    a.add_argument("--weight-decay", type=float, default=0.0)
    a.add_argument("--clip-norm", type=float, default=None, help="<=0 disables clipping")
    a.add_argument("--lines", type=int, default=256)
    a.add_argument("--max-points", type=int, default=450)
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--steps", type=int, default=400)
    a.add_argument("--max-seen-lines", type=int, default=0)
    a.add_argument("--bucketed", action="store_true")
    a.add_argument("--budget", type=float, default=3000, help="wall-clock seconds")
    a.add_argument("--eval-every", type=int, default=100)
    a.add_argument("--threads", type=int, default=2)
    a.add_argument("--run-name", type=str, default=None)
    args = a.parse_args()

    loss_reduction = args.loss_reduction or args.arm or "line"
    if args.clip_norm is None:
        clip_norm = 10.0 if (args.arm == "point") else None
    else:
        clip_norm = args.clip_norm if args.clip_norm > 0 else None
    steps = (args.max_seen_lines // args.batch) if args.max_seen_lines > 0 else args.steps

    sys.path.insert(0, str(args.upstream))
    import wandb
    from iamhw.data import TensorBatches, make_bucketed_batches
    from iamhw.graves import build
    from iamhw.graves import compute_step_shrink, log_likelihood
    from handwriting_synthesis.optimizers import CustomRMSprop

    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    cache = torch.load(args.cache, weights_only=True)
    with args.cache.open("rb") as f:
        cache_sha = hashlib.file_digest(f, "sha256").hexdigest()
    short = lambda ids: [i for i in ids if len(cache["records"][i]["points"]) <= args.max_points]
    train = random.Random(5).sample(short(cache["train"]), args.lines)
    valid = random.Random(6).sample(short(cache["validation"]), 32)
    loader = TensorBatches(cache, "cpu")
    model = build(cache, torch.device("cpu"))  # seed 17: identical init across all arms
    if args.optimizer == "rmsprop":
        optimizer = CustomRMSprop(
            model.parameters(), lr=args.lr, alpha=0.95, eps=args.eps,
            momentum=9000, weight_decay=args.weight_decay, centered=True,
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, eps=args.eps, weight_decay=args.weight_decay,
        )
    gen = random.Random(17)

    def batches():
        while True:
            for b in make_bucketed_batches(
                train, cache["records"], args.batch, gen,
                num_buckets=8, bucketed=args.bucketed, min_batch_size=args.batch,
            ):
                if len(b) == args.batch:
                    yield b

    def evaluate():
        model.eval()
        tot, cnt = torch.zeros(2), 0
        attn_list = []
        with torch.no_grad():
            for i in range(0, len(valid), 8):
                x, text, y, mask = loader.prepare(valid[i:i + 8])
                sums, count = log_likelihood(model(x, text), y, mask)
                tot += sums
                cnt += int(count)
                attn_list.append(model.inspect_attention(x, text, mask))
        model.train()
        out = dict(val_xy=float(tot[0] / cnt), val_pen=float(tot[1] / cnt), val_nll=float(tot.sum() / cnt))
        for k in attn_list[0]:
            out[f"val_{k}"] = float(np.mean([a_m[k] for a_m in attn_list]))
        return out

    rows = []
    start = time.monotonic()
    run_name = args.run_name or args.output.name
    config = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "loss_reduction": loss_reduction,
        "effective_clip_norm": clip_norm,
        "effective_steps": steps,
        "cache_sha256": cache_sha,
        "train_ids": [cache["records"][i]["line_id"] for i in train],
        "valid_ids": [cache["records"][i]["line_id"] for i in valid],
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    all_norms = []
    with wandb.init(
        project="iam-handwriting-and-dev",
        name=run_name,
        group="phase0-ab-optimizer-batch",
        job_type="diagnostic",
        dir=str(args.output),
        config=config,
    ) as run:
        row = dict(step=0, seen_lines=0, **evaluate())
        rows.append(row)
        run.log(row)
        stream = batches()
        for step in range(1, steps + 1):
            if time.monotonic() - start > args.budget:
                break
            ids = next(stream)
            step_t0 = time.monotonic()
            x, text, y, mask = loader.prepare(ids)
            sums, count = log_likelihood(model(x, text), y, mask)
            loss = sums.sum() / (count if loss_reduction == "point" else len(ids))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), clip_norm if clip_norm is not None else math.inf,
            ))
            assert math.isfinite(norm), f"Non-finite grad norm at step {step}"
            optimizer.step()
            step_s = time.monotonic() - step_t0
            all_norms.append(norm)
            row = dict(
                step=step,
                seen_lines=step * len(ids),
                train_nll=float(sums.sum() / count),
                train_xy=float(sums[0] / count),
                train_pen=float(sums[1] / count),
                grad_norm=norm,
                step_seconds=step_s,
                seconds=time.monotonic() - start,
            )
            if step % 25 == 0 or step == steps:
                win = np.asarray(all_norms[-25:], dtype=np.float64)
                row.update({
                    "grad_norm_p50": float(np.percentile(win, 50)),
                    "grad_norm_p99": float(np.percentile(win, 99)),
                    "grad_norm_max": float(np.max(win)),
                })
                row.update({f"shrink/{k}": v for k, v in compute_step_shrink(model, optimizer, eps=args.eps).items()})
            if step % args.eval_every == 0 or step == steps:
                row.update(evaluate())
                print(json.dumps(row), flush=True)
            rows.append(row)
            run.log(row)

        if "val_nll" not in rows[-1]:
            rows[-1].update(evaluate())
        norms_arr = np.asarray(all_norms, dtype=np.float64) if all_norms else np.zeros(1)
        summary = dict(
            **rows[-1],
            init_val_nll=rows[0]["val_nll"],
            val_nll_gain=float(rows[0]["val_nll"] - rows[-1]["val_nll"]),
            all_grad_norm_p50=float(np.percentile(norms_arr, 50)),
            all_grad_norm_p99=float(np.percentile(norms_arr, 99)),
            all_grad_norm_max=float(np.max(norms_arr)),
            step_time_median_s=float(np.median([r["step_seconds"] for r in rows[1:]])) if len(rows) > 1 else 0.0,
        )
        run.summary.update(summary)

    (args.output / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
