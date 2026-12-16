"""Time-budgeted GPU trainer for one pure-Transformer arm (one process = one arm).

Full-data training of training/transformer_hw.py with the recorded G1 recipe knobs. The LR
schedule is a function of elapsed/budget (throughput is unknown ahead of time), so an arm
always finishes inside its budget. Writes to a fresh --output dir: config.json, log.jsonl,
evals.jsonl, ckpt.pt (model+optimizer, refreshed at every eval), summary.json.

Per eval it reports held-out and TRAIN-subset val NLL and the length-matched shuffled-text
gap (separates "never learned to use text" from "does not generalise"), plus teacher-forced
attention coverage / end_within2 / back.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

import numpy as np
import torch

from iamhw.data import TensorBatches  # noqa: E402
from iamhw.transformer import HandwritingTransformer, transformer_loss  # noqa: E402


def attention_stats(align, mask, tokens, complete):
    cov, end_ok, back = [], [], []
    for b in range(align.size(0)):
        if not complete[b]:
            continue
        t, u = int(mask[b].sum()), int(tokens[b].ne(0).sum())
        arg = align[b, :t, :u].argmax(-1)
        cov.append(len(set(arg.tolist())) / u)
        end_ok.append(abs(int(arg[-1]) - (u - 1)) <= 2)
        back.append(float((arg[1:] < arg[:-1]).float().mean()))
    return cov, end_ok, back


def shuffled_text(text):
    shuf = text.clone()
    for r in range(text.size(0)):
        n_u = int(text[r].sum())
        perm = torch.randperm(n_u, generator=torch.Generator().manual_seed(1000 + r))
        shuf[r, :n_u] = text[r, :n_u][perm.to(text.device)]
    return shuf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--arm", default="arm")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--budget-seconds", type=float, default=4800)
    p.add_argument("--eval-every-seconds", type=float, default=600)
    p.add_argument("--max-steps", type=int, default=0, help="0 = budget only (use >0 for smoke runs)")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-floor", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--ga-weight", type=float, default=10.0)
    p.add_argument("--ga-g", type=float, default=0.2)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--noise-std", type=float, default=0.0)
    p.add_argument("--prenet-dropout", type=float, default=0.5)
    p.add_argument("--char-readout", action="store_true")
    p.add_argument("--gauss", action="store_true")
    p.add_argument("--gauss-components", type=int, default=5)
    p.add_argument("--hinge-weight", type=float, default=0.0)
    p.add_argument("--hinge-margin", type=float, default=0.1)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ffn", type=int, default=1024)
    p.add_argument("--enc-layers", type=int, default=2)
    p.add_argument("--dec-layers", type=int, default=4)
    p.add_argument("--val-lines", type=int, default=512)
    p.add_argument("--train-eval-lines", type=int, default=256)
    p.add_argument("--final-lines", type=int, default=0, help="0 = all validation lines")
    p.add_argument("--amp", action="store_true", help="fp16 autocast + GradScaler (cuda); bf16 autocast on cpu")
    p.add_argument("--resume", default="")
    p.add_argument("--resume-weights-only", action="store_true", help="Explicitly restart optimizer when only model weights are available")
    p.add_argument("--keep-eval-checkpoints", action="store_true", help="Keep a full optimizer checkpoint for each periodic evaluation")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    recs, cap = cache["records"], cache["max_points"]
    train_ids = list(cache["train"])
    vpool = list(cache["validation"])
    random.Random(1).shuffle(vpool)
    val_ids = sorted(vpool[:args.val_lines])
    full_val = sorted(cache["validation"])[:args.final_lines or None]
    tpool = list(train_ids)
    random.Random(2).shuffle(tpool)
    treval_ids = sorted(tpool[:args.train_eval_lines])
    assert not set(train_ids) & set(cache["validation"]), "train/val overlap"

    kw = dict(d=args.d, heads=args.heads, ffn=args.ffn, enc_layers=args.enc_layers, dec_layers=args.dec_layers,
              dropout=args.dropout, prenet_dropout=args.prenet_dropout, char_readout=args.char_readout,
              gauss=args.gauss, gauss_components=args.gauss_components)
    model = HandwritingTransformer(cache["vocab_size"], **kw).to(device)
    decay = [q for n, q in model.named_parameters() if q.dim() >= 2 and "embed" not in n]
    no_decay = [q for n, q in model.named_parameters() if not (q.dim() >= 2 and "embed" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.98), eps=1e-8)
    start_step = 0
    resume_state = None
    resume_sha256 = None
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        assert state["charset"] == cache["charset"], "Resume/cache charset mismatch"
        for field in ("mean", "std"):
            assert np.allclose(state[field], cache[field], rtol=0, atol=1e-7), f"Resume/cache {field} mismatch"
        model.load_state_dict(state["model"])
        if not args.resume_weights_only:
            opt.load_state_dict(state["opt"])
        start_step = int(state.get("step", 0))
        resume_state = state
        with open(args.resume, "rb") as stream:
            resume_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    loader = TensorBatches(cache, device)
    use_scaler = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    if resume_state is not None and use_scaler and resume_state.get("scaler") and not args.resume_weights_only:
        scaler.load_state_dict(resume_state["scaler"])

    def autocast():
        return torch.autocast(device.type, dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                              enabled=args.amp)
    params = sum(q.numel() for q in model.parameters())
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    config = dict(vars(args), model_config=model.config, params=params, torch=torch.__version__, gpu=gpu,
                  n_train=len(train_ids), n_val_eval=len(val_ids), n_train_eval=len(treval_ids),
                  dataset_sha256=cache["dataset_sha256"], start_step=start_step,
                  resume_sha256=resume_sha256,
                  rng_resume=("restored" if resume_state is not None and "rng" in resume_state else
                              f"legacy-derived-seed:{args.seed + start_step}" if resume_state is not None else "fresh"),
                  amp="fp16-autocast+GradScaler" if args.amp else "fp32", schedule="warmup(steps) then cosine over elapsed/budget to lr_floor")
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps({"arm": args.arm, "params": params, "gpu": gpu, "batch": args.batch}), flush=True)

    wb = None
    try:
        os.environ.setdefault("WANDB_MODE", "offline")
        import wandb
        wb = wandb.init(project="iam-transformer", name=args.arm, group="tf-gpu", job_type="train",
                        config={k: v for k, v in config.items() if k != "model_config"},
                        dir=str(out), mode="offline", notes="pure Transformer G1 recipe at full data")
    except Exception as exc:
        raise RuntimeError("Required offline W&B initialization failed") from exc

    # Restore after setup, so logging/model initialization cannot consume the saved stream.
    if resume_state is not None:
        if "rng" in resume_state:
            saved_rng = resume_state["rng"]
            torch.set_rng_state(saved_rng["torch"].cpu())
            rng.setstate(saved_rng["data"])
            if device.type == "cuda" and saved_rng.get("cuda") is not None:
                torch.cuda.set_rng_state(saved_rng["cuda"].cpu(), device)
        else:
            torch.manual_seed(args.seed + start_step)
            rng.seed(args.seed + start_step)
        del resume_state

    @torch.no_grad()
    def evaluate(ids, tag):
        was = model.training
        model.eval()
        agg = dict(nll=0.0, gap=0.0, stop=0.0, n=0)
        cov, end_ok, back = [], [], []
        for s in range(0, len(ids), args.batch):
            chunk = ids[s:s + args.batch]
            x, text, y, mask = loader.prepare(chunk)
            comp = mask.sum(1) < cap
            with autocast():
                o = transformer_loss(model, x, text, y, mask, comp, ga_weight=0.0)
                o_s = transformer_loss(model, x, shuffled_text(text), y, mask, comp, ga_weight=0.0)
            agg["nll"] += float(o["nll"]) * len(chunk)
            agg["gap"] += (float(o_s["nll"]) - float(o["nll"])) * len(chunk)
            agg["stop"] += float(o["stop"]) * len(chunk)
            agg["n"] += len(chunk)
            c, e, b = attention_stats(o["align"], mask, model.tokens_from_onehot(text), comp)
            cov += c; end_ok += e; back += b
        model.train(was)
        f = lambda v: float(np.mean(v)) if v else float("nan")  # noqa: E731
        n = agg["n"]
        return {f"{tag}_nll": agg["nll"] / n, f"{tag}_text_gap": agg["gap"] / n, f"{tag}_stop": agg["stop"] / n,
                f"{tag}_coverage": f(cov), f"{tag}_end_within2": f(end_ok), f"{tag}_back": f(back)}

    def save_ckpt(step, elapsed, name="ckpt.pt"):
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        tmp = out / (name + ".tmp")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), model_config=model.config,
                        charset=cache["charset"], mean=cache["mean"], std=cache["std"], step=step,
                        elapsed=elapsed, config=config, scaler=scaler.state_dict(),
                        rng=dict(torch=torch.get_rng_state(), data=rng.getstate(),
                                 cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)), tmp)
        os.replace(tmp, out / name)

    log = (out / "log.jsonl").open("a")
    evlog = (out / "evals.jsonl").open("a")
    model.train()
    t0 = time.time()
    last_eval = t0
    step = start_step
    local = 0
    bad = oom = 0
    status = "completed"
    try:
        while True:
            elapsed = time.time() - t0
            if elapsed >= args.budget_seconds or (args.max_steps and local >= args.max_steps):
                break
            frac = min(1.0, elapsed / args.budget_seconds)
            sched = args.lr_floor + (1 - args.lr_floor) * 0.5 * (1 + math.cos(math.pi * frac))
            lr = args.lr * min(1.0, (local + 1) / max(1, args.warmup)) * sched
            for g in opt.param_groups:
                g["lr"] = lr
            ids = rng.sample(train_ids, args.batch)
            if local == 0:
                first_batch = dict(batch_indices=ids,
                                   torch_rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())
            try:
                x, text, y, mask = loader.prepare(ids)
                comp = mask.sum(1) < cap
                with autocast():
                    o = transformer_loss(model, x, text, y, mask, comp, ga_weight=args.ga_weight, g=args.ga_g,
                                         noise_std=args.noise_std,
                                         hinge_weight=args.hinge_weight, hinge_margin=args.hinge_margin)
                opt.zero_grad(set_to_none=True)
                scaler.scale(o["total"]).backward()
                scaler.unscale_(opt)
            except torch.cuda.OutOfMemoryError:
                oom += 1
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                args.batch = max(4, args.batch * 3 // 4)  # shrink and retry (GPU is shared by other arms)
                print(f"[{args.arm}] OOM #{oom} at step {step}; batch -> {args.batch}", flush=True)
                if oom > 8:
                    status = "failed_oom"
                    break
                continue
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip))
            if not math.isfinite(gn) or not math.isfinite(float(o["total"].detach())):
                bad += 1
                opt.zero_grad(set_to_none=True)
                if use_scaler:
                    scaler.update()  # lowers the loss scale; skipped steps are normal early in AMP
                if bad <= 30 or bad % 100 == 0:
                    print(f"[{args.arm}] non-finite step {step} (#{bad}) scale={scaler.get_scale() if use_scaler else 1}", flush=True)
                if bad > (400 if use_scaler else 30):
                    status = "failed_nonfinite"
                    break
                continue
            scaler.step(opt)
            scaler.update()
            step += 1
            local += 1
            if local == 1 or local % 25 == 0:
                row = dict(step=step, sec=round(time.time() - t0, 1), lr=lr, grad_norm=gn,
                           **{k: float(v.detach()) for k, v in o.items() if k in ("total", "nll", "xy", "pen", "stop", "ga", "gap_term")})
                if local == 1:
                    (out / "first_step.json").write_text(json.dumps(dict(row, **first_batch), indent=2) + "\n")
                log.write(json.dumps(row) + "\n"); log.flush()
                if wb is not None:
                    wb.log({f"train/{k}": v for k, v in row.items() if k not in ("step",)}, step=step)
            if time.time() - last_eval >= args.eval_every_seconds:
                te = time.time()
                row = dict(step=step, sec=round(te - t0, 1), **evaluate(val_ids, "val"), **evaluate(treval_ids, "tr"),
                           oom=oom, nonfinite=bad)
                save_ckpt(step, te - t0)
                if args.keep_eval_checkpoints:
                    save_ckpt(step, te - t0, f"snapshots/step-{step:09d}.pt")
                evlog.write(json.dumps(row) + "\n"); evlog.flush()
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
                if wb is not None:
                    wb.log({f"eval/{k}": v for k, v in row.items() if k != "step"}, step=step)
                last_eval = time.time()
    except Exception as exc:  # keep whatever trained
        status = f"failed:{type(exc).__name__}:{exc}"
        print(f"[{args.arm}] {status}", flush=True)
    finally:
        wall = time.time() - t0
        try:
            save_ckpt(step, wall)
            final = dict(step=step, sec=round(wall, 1), **evaluate(full_val, "val_full"), **evaluate(treval_ids, "tr"))
            evlog.write(json.dumps(final) + "\n"); evlog.flush()
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in final.items()}), flush=True)
        except Exception as exc:
            final = dict(error=str(exc))
            print(f"[{args.arm}] final eval failed: {exc}", flush=True)
        peak = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
        summary = dict(arm=args.arm, status=status, steps=step - start_step, wall_seconds=round(wall, 1),
                       steps_per_sec=round((step - start_step) / max(wall, 1e-9), 3), peak_vram_gb=round(peak, 2),
                       oom=oom, nonfinite=bad, final=final, params=params, final_batch=args.batch)
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        if wb is not None:
            try:
                wb.summary.update({k: v for k, v in summary.items() if not isinstance(v, dict)})
                wb.summary.update({f"final/{k}": v for k, v in final.items()})
                wb.finish()
            except Exception:
                pass
        print(json.dumps(summary), flush=True)
    if status != "completed" or "error" in final:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
