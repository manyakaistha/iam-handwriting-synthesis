"""Audit the recovered IAM archive with the known-good upstream Epoch_46 Graves model.

CPU only, no training. Teacher-forces real archive lines through the pretrained
checkpoint (its own scaler and charset) and records per-point NLL under controlled
perturbations, so data representation and transcript alignment can be judged
against a model that is known to write legibly:

  matched       archive trajectory with its own transcript
  shuffled      same trajectory, transcript of a different selected line
  pen_next/prev pen flag moved one point later/earlier
  flip_y        y offsets negated
  pen_zero      all pen flags removed

Also writes dataset statistics (points, points per character, pen-lift rate)
for every line in the archive. Logs to W&B offline.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import sys

os.environ["WANDB_MODE"] = "offline"


import numpy as np
import torch

ARCHIVE_MEAN = np.array([8.1534, .1262])
ARCHIVE_STD = np.array([41.9146, 36.9429])


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def nll_parts(model, x_norm, text_onehot):
    """Per-point xy NLL and pen BCE (nats) for one line under teacher forcing."""
    target = torch.tensor(x_norm, dtype=torch.float32)[None]
    inp = torch.cat([torch.zeros(1, 1, 3), target[:, :-1]], 1)
    with torch.no_grad():
        (pi, mu, sd, ro), eos = model(inp, text_onehot)
    k = pi.shape[-1]
    x1, x2, e = target[..., 0:1], target[..., 1:2], target[..., 2]
    mu1, mu2, s1, s2 = mu[..., :k], mu[..., k:], sd[..., :k], sd[..., k:]
    z1, z2 = (x1 - mu1) / s1, (x2 - mu2) / s2
    one = 1 - ro.square()
    log_n = (-(z1.square() + z2.square() - 2 * ro * z1 * z2) / (2 * one)
             - torch.log(2 * np.pi * s1 * s2 * one.sqrt()))
    xy = -torch.logsumexp(torch.log(pi + 1e-12) + log_n, -1)[0]
    p = eos[0, :, 0].clamp(1e-7, 1 - 1e-7)
    pen = -(e[0] * p.log() + (1 - e[0]) * (1 - p).log())
    lift = e[0] > .5
    return dict(xy=float(xy.mean()), pen=float(pen.mean()),
                p_lift=float(p[lift].mean()) if lift.any() else float("nan"),
                p_nonlift=float(p[~lift].mean()))


def main():
    if "--transformer-checkpoint" in sys.argv:
        from audit_transformer_reference import main as transformer_audit
        return transformer_audit()
    a = argparse.ArgumentParser()
    a.add_argument("upstream", type=Path, help="pinned X-rayLaser checkout")
    a.add_argument("dataset", type=Path, help="iam_episodic_dataset.pkl")
    a.add_argument("output", type=Path)
    a.add_argument("--per-split", type=int, default=40)
    a.add_argument("--max-points", type=int, default=900)
    a.add_argument("--checkpoint", type=Path, help="our training checkpoint (last.pt) instead of upstream Epoch_46")
    args = a.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.upstream))
    from handwriting_synthesis.sampling import HandwritingSynthesizer
    from handwriting_synthesis.data import transcriptions_to_tensor
    import wandb

    torch.manual_seed(0)
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    if args.checkpoint:
        from handwriting_synthesis.models import SynthesisNetwork
        from handwriting_synthesis.data import Tokenizer
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        tok = Tokenizer(state["charset"])
        model = SynthesisNetwork(3, 400, len(state["charset"]) + 1, torch.device("cpu"))
        model.load_state_dict(state["model"])
        model.eval()
        # model units: z-score (train mean/std) of archive-normalized deltas
        mu = ARCHIVE_MEAN + ARCHIVE_STD * np.asarray(state["mean"])
        sd = ARCHIVE_STD * np.asarray(state["std"])
        ckpt_file = args.checkpoint
    else:
        ckpt = args.upstream / "checkpoints" / "Epoch_46"
        sampler = HandwritingSynthesizer.load(str(ckpt), torch.device("cpu"), bias=None)
        model, tok = sampler.model.eval(), sampler.tokenizer
        mu, sd = sampler.mu.numpy()[:2], sampler.sd.numpy()[:2]
        ckpt_file = ckpt / "model.pt"
    # add to per-point xy NLL to express it in raw archive units, comparable across scalers
    raw_offset = float(np.log(sd[0] * sd[1]))
    # select lines by the Epoch_46 charset (and this model's) so every model sees identical lines
    ref_charset = json.loads((args.upstream / "checkpoints" / "Epoch_46" / "meta.json").read_text())["charset"]
    charset = set(ref_charset) & set(tok.charset)
    assert set(ref_charset) <= set(tok.charset) or args.checkpoint, "reference charset mismatch"

    corpus = pickle.load(args.dataset.open("rb"))
    held = set(random.Random(17).sample(sorted(corpus), 20))  # same rule as training/cached_iam.py

    stats = []
    for writer, lines in corpus.items():
        for line in lines:
            t = line["trajectory"]
            stats.append(dict(writer=writer, held=writer in held, line_id=line["line_id"],
                              points=len(t), chars=len(line["text"]),
                              lifts=int((t[:, 2] > .5).sum()),
                              first_pen=float(t[0, 2]), last_pen=float(t[-1, 2]),
                              in_charset=all(c in charset for c in line["text"])))
    pts = np.array([s["points"] for s in stats])
    ppc = np.array([s["points"] / max(1, s["chars"]) for s in stats])
    lift_rate = np.array([s["lifts"] / s["points"] for s in stats])
    raw = np.concatenate([line["trajectory"][:, :2] for ls in corpus.values() for line in ls])
    raw = raw * ARCHIVE_STD + ARCHIVE_MEAN
    summary = dict(
        lines=len(stats), writers=len(corpus), held_writers=len(held),
        held_lines=int(sum(s["held"] for s in stats)),
        points_p5_p50_p95=np.percentile(pts, [5, 50, 95]).tolist(),
        points_per_char_p5_p50_p95=np.percentile(ppc, [5, 50, 95]).tolist(),
        lift_rate_p5_p50_p95=np.percentile(lift_rate, [5, 50, 95]).tolist(),
        last_point_is_lift=float(np.mean([s["last_pen"] > .5 for s in stats])),
        first_point_is_lift=float(np.mean([s["first_pen"] > .5 for s in stats])),
        in_charset=float(np.mean([s["in_charset"] for s in stats])),
        raw_delta_mean=raw.mean(0).tolist(), raw_delta_std=raw.std(0).tolist(),
        model_mu=mu.tolist(), model_std=sd.tolist(), raw_nll_offset=raw_offset,
    )

    rng = random.Random(1)
    pool = {False: [], True: []}
    for writer, lines in sorted(corpus.items()):
        for line in lines:
            if (len(line["trajectory"]) <= args.max_points and len(line["text"]) >= 15
                    and all(c in charset for c in line["text"])):
                pool[writer in held].append(line)
    chosen = []
    for split in (False, True):
        chosen += [(split, l) for l in rng.sample(pool[split], args.per_split)]
    texts = [l["text"] for _, l in chosen]
    order = list(range(len(chosen)))
    while any(i == j or texts[i] == texts[j] for i, j in enumerate(order)):
        rng.shuffle(order)  # derangement with distinct transcripts

    def encode(text):
        return transcriptions_to_tensor(tok, [text + " "])

    def to_model(traj):
        r = traj.astype(np.float64).copy()
        r[:, :2] = (r[:, :2] * ARCHIVE_STD + ARCHIVE_MEAN - mu) / sd
        return r

    rows = []
    with wandb.init(project="iam-handwriting-and-dev", name="reference-fit-audit", dir=str(args.output),
                    job_type="audit", config=dict(checkpoint_file=str(ckpt_file), checkpoint_sha256=sha(ckpt_file), raw_offset=raw_offset,
                                                  dataset_sha256=sha(args.dataset), **{k: str(v) for k, v in vars(args).items()})) as run:
        for n, (is_held, line) in enumerate(chosen):
            base = to_model(line["trajectory"])
            pen_next, pen_prev, flip, nopen = base.copy(), base.copy(), base.copy(), base.copy()
            pen_next[1:, 2], pen_next[0, 2] = base[:-1, 2], 0
            pen_prev[:-1, 2], pen_prev[-1, 2] = base[1:, 2], 1
            flip[:, 1] = (-(line["trajectory"][:, 1] * ARCHIVE_STD[1] + ARCHIVE_MEAN[1]) - mu[1]) / sd[1]
            nopen[:, 2] = 0
            c = encode(line["text"])
            row = dict(line_id=line["line_id"], held=is_held, points=len(base), text=line["text"],
                       matched=nll_parts(model, base, c),
                       no_sentinel=nll_parts(model, base, transcriptions_to_tensor(tok, [line["text"]])),
                       shuffled=nll_parts(model, base, encode(texts[order[n]])),
                       pen_next=nll_parts(model, pen_next, c),
                       pen_prev=nll_parts(model, pen_prev, c),
                       flip_y=nll_parts(model, flip, c),
                       pen_zero=nll_parts(model, nopen, c))
            rows.append(row)
            run.log({f"{k}/{m}": row[k][m] for k in ("matched", "shuffled", "pen_next", "pen_prev", "flip_y")
                     for m in ("xy", "pen")} | {"line": n})
            print(n, line["line_id"], {k: round(row[k]["xy"] + row[k]["pen"], 3)
                                       for k in ("matched", "shuffled", "pen_next", "flip_y")}, flush=True)

        def agg(split):
            sel = [r for r in rows if split is None or r["held"] == split]
            out = {}
            for cond in ("matched", "no_sentinel", "shuffled", "pen_next", "pen_prev", "flip_y", "pen_zero"):
                tot = np.array([r[cond]["xy"] + r[cond]["pen"] for r in sel])
                out[cond] = dict(total_mean=float(tot.mean()),
                                 xy_mean=float(np.mean([r[cond]["xy"] for r in sel])),
                                 pen_mean=float(np.mean([r[cond]["pen"] for r in sel])))
            gap = np.array([(r["shuffled"]["xy"] + r["shuffled"]["pen"]) - (r["matched"]["xy"] + r["matched"]["pen"])
                            for r in sel])
            out["shuffled_minus_matched"] = dict(mean=float(gap.mean()), min=float(gap.min()),
                                                 frac_matched_wins=float((gap > 0).mean()))
            out["p_lift_at_lifts"] = float(np.nanmean([r["matched"]["p_lift"] for r in sel]))
            out["p_lift_at_nonlifts"] = float(np.mean([r["matched"]["p_nonlift"] for r in sel]))
            out["lines"] = len(sel)
            out["matched_total_raw_units"] = out["matched"]["total_mean"] + raw_offset
            return out

        summary["fit"] = {"train_writers": agg(False), "held_writers": agg(True), "all": agg(None)}
        suspects = sorted(rows, key=lambda r: (r["shuffled"]["xy"] + r["shuffled"]["pen"])
                          - (r["matched"]["xy"] + r["matched"]["pen"]))[:8]
        summary["weakest_text_match"] = [dict(line_id=r["line_id"], text=r["text"],
                                              gap=(r["shuffled"]["xy"] + r["shuffled"]["pen"])
                                              - (r["matched"]["xy"] + r["matched"]["pen"])) for r in suspects]
        run.summary.update({"summary": summary})
    (args.output / "rows.json").write_text(json.dumps(rows, indent=1))
    (args.output / "line_stats.json").write_text(json.dumps(stats))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
