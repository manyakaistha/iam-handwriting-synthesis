"""Render the result figures from results/results.json.

Usage (from the repository root):
    uv run --no-project --with matplotlib python scripts/make_figures.py

Reads only results/results.json and writes 200-DPI PNGs to docs/figures/.
Colors (Okabe-Ito, colorblind safe) are fixed per model across all figures:
    real IAM = gray, LSTM = blue, Transformer = vermillion.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = json.loads((ROOT / "results" / "results.json").read_text())
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

C_REAL, C_LSTM, C_TF = "#7A7A7A", "#0072B2", "#D55E00"
C_LSTM_LIGHT = "#56B4E9"
DPI = 200

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E4E4E4", "grid.linewidth": 0.7, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "figure.dpi": 100,
})


def save(fig, name):
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- (a) transformer progression
def fig_transformer():
    T = RES["transformer"]
    a4 = next(r for r in T["wave_a_dev"]["rows"] if r["label"] == "A4")
    n_h = next(r for r in T["waves"] if r["label"] == "tf-w2m-n_h_cont")
    b2dev = next(r for r in T["sampler_dev_sweep"]["rows"] if r["label"] == "B2 off b0.75")
    f_off = T["final80"]["b2_off_s2"]
    f_s4 = T["final80"]["b2_sampler_s4"]
    f_s4_off = T["final80"]["b2_off_s4"]
    fr = T["fresh80"]["b2_sampler_s2"]
    fr_off = T["fresh80"]["b2_off_s2"]

    def ci(r):
        return r["mean_ci95_prompt"] if r else None

    stages = [
        ("Wave 2\nn_h_cont", n_h["cer_mean"], None, "final panel", n_h["n"], "s", None),
        ("Wave A\nA4", a4["cer_mean"], None, "dev", a4["n"], "o", None),
        ("Stretch B\nB2", b2dev["cer_mean"], ci(b2dev), "dev", b2dev["n"], "o", None),
        ("B2\nsampler off", f_off["cer_mean"], ci(f_off), "final panel", f_off["n"], "s", None),
        ("B2 + sampler\nrepair (s4)", f_s4["cer_mean"], ci(f_s4), "final panel", f_s4["n"], "s", f_s4_off),
        ("B2 + sampler\nrepair, fresh", fr["cer_mean"], ci(fr), "fresh panel", fr["n"], "^", fr_off),
    ]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    xs = list(range(len(stages)))
    ax.plot(xs, [s[1] for s in stages], color=C_TF, lw=1.2, alpha=0.5, zorder=1)
    def hollow(x, r, mk, label_dx):
        oc = r["cer_mean"]
        lo, hi = r["mean_ci95_prompt"]
        ax.errorbar(x + 0.13, oc, yerr=[[oc - lo], [hi - oc]], fmt="none", ecolor=C_TF, alpha=0.55, capsize=3, lw=1)
        ax.plot(x + 0.13, oc, mk, mfc="white", mec=C_TF, ms=9, mew=1.5, zorder=3)
        ax.annotate(f"sampler off {oc:.3f}", (x + 0.13, oc), textcoords="offset points", xytext=(label_dx, 6), fontsize=8, color="#555555")

    for x, (lab, y, c, panel, n, mk, off) in zip(xs, stages):
        xx = x - 0.07 if off else x
        if c:
            ax.errorbar(xx, y, yerr=[[y - c[0]], [c[1] - y]], fmt="none", ecolor=C_TF, capsize=4, lw=1.4, zorder=2)
        ax.plot(xx, y, mk, color=C_TF, ms=9, zorder=3)
        ax.annotate(f"{y:.3f}", (xx, y), textcoords="offset points", xytext=(-40 if off else 14, -4 if off else 4), fontsize=9, color=C_TF)
        ax.annotate(f"{panel}\nn={n}", (x, 0.02), ha="center", va="bottom", fontsize=8, color="#444444")
        if off:
            hollow(x, off, mk, 10)
    ax.set_xticks(xs)
    ax.set_xticklabels([s[0] for s in stages])
    ax.set_xlim(-0.5, len(stages) - 0.1)
    ax.set_ylim(0, 0.34)
    ax.set_xlabel("Transformer stage (left to right = later)")
    ax.set_ylabel("TrOCR character error rate, mean (lower is better)")
    ax.set_title("Transformer progression: TrOCR CER by stage and panel type")
    ax.grid(axis="x", visible=False)
    ax.text(0.01, 0.97,
            "Error bars: 95% bootstrap CI over prompts (10,000 resamples), where computed. Hollow markers: sampler repair off.\n"
            "Dev panels select checkpoint, bias and sampler options. The final panel was inspected during earlier waves (Wave 2 selected on it); the fresh panel is disjoint from both.\n"
            "The first two points have no CI in the source files. Stages use different n and TrOCR hosts, so the line is a trajectory, not a paired comparison.",
            transform=ax.transAxes, va="top", fontsize=8, color="#444444")
    save(fig, "transformer_progression.png")


# ---------------------------------------------------------------- (b) LSTM loss fix
def fig_loss_fix():
    cl = RES["lstm"]["loss_reduction_ab_clean"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    pts = ["0", "100", "200", "300", "end"]
    for key, lab, ls, mk, col in (
        ("line", "line: sum NLL / lines, no clip", "-", "o", C_LSTM),
        ("point", "point: sum NLL / points, clip 10", "--", "s", C_LSTM_LIGHT),
    ):
        arm = cl["arms"][key]
        xs = [0, 100, 200, 300, arm["updates_total"]]
        ys = [arm["val_nll"][k] for k in pts]
        ax.plot(xs, ys, ls, marker=mk, color=col, lw=1.8, ms=6, label=lab)
        ax.annotate(f"{ys[-1]:+.3f}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(10, 6 if key == "point" else 8), fontsize=8.5, color=col, ha="left")
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xlim(-15, 450)
    ax.set_ylim(-1.0, 4.0)
    ax.set_xlabel("optimizer update")
    ax.set_ylabel("held-writer validation NLL (lower is better)")
    ax.set_title("LSTM loss reduction A/B: only the loss reduction changed")
    ax.legend(frameon=False, fontsize=9)
    ax.text(0.5, -0.24,
            "RMSprop 1e-4 (eps 1e-4), batch 16, same seed-17 init, batch order, 256 train lines and 32 held-writer validation lines. Point-arm clip inert until update 297.\n"
            "Step shrink at update 100 (realized/nominal): point LSTM 0.007-0.011, line LSTM 0.78-0.84.\n"
            "Raw logs not retained; values from the research log.",
            transform=ax.transAxes, ha="center", va="top", fontsize=8, color="#444444")
    save(fig, "lstm_loss_fix.png")


# ---------------------------------------------------------------- (c) LSTM training
def fig_lstm_training():
    Lr = RES["lstm"]
    tr = Lr["training"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    for key, lab, col, ls in (("block1", "Block 1 (from scratch, lr 1e-4)", C_LSTM, "-"), ("block2", "Block 2 (resume, lr 3e-5, input noise 0.03)", C_LSTM_LIGHT, "-")):
        h = [p for p in tr[key]["val_history"] if p["step"] >= 500]
        if key == "block2":
            h = [p for p in h if p["step"] >= tr["block2"]["resume_step"]]
        ax.plot([p["step"] for p in h], [p["val_nll"] for p in h], ls, marker="o", ms=4, color=col, lw=1.8, label=lab)
    b1 = [p for p in tr["block1"]["val_history"]]
    b1best = min(b1, key=lambda p: p["val_nll"])
    b2 = [p for p in tr["block2"]["val_history"] if p["step"] > tr["block2"]["resume_step"]]
    b2best = min(b2, key=lambda p: p["val_nll"])
    ax.annotate(f"Block 1 best\nstep {b1best['step']}, {b1best['val_nll']:.3f}", (b1best["step"], b1best["val_nll"]), xytext=(-150, 60), textcoords="offset points",
                fontsize=8, arrowprops=dict(arrowstyle="-", color="#666666"), color=C_LSTM)
    ax.annotate(f"Block 2 best (checkpoint used)\nstep {b2best['step']}, {b2best['val_nll']:.3f}", (b2best["step"], b2best["val_nll"]), xytext=(30, 55), textcoords="offset points",
                fontsize=8, arrowprops=dict(arrowstyle="-", color="#666666"), color="#2A7FB0")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("held-out-writer validation NLL (nats per point)")
    ax.set_title("Validation NLL, Blocks 1 and 2")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    a = Lr["audit80"]
    models = [("Epoch_46\nreference", a["epoch46_reference"]), ("Epoch_46\nwarm-start", a["epoch46_warmstart"]), ("Block 1\nbest", a["block1_best"]), ("Block 2\nbest", a["block2_best"])]
    import numpy as np
    x = np.arange(len(models))
    w = 0.36
    gap = [m[1]["text_gap"] for m in models]
    pl = [m[1]["p_lift_at_lifts"] for m in models]
    bars1 = bx.bar(x - w / 2, gap, w, color=C_LSTM, label="text gap (shuffled minus matched NLL)")
    bars2 = bx.bar(x + w / 2, pl, w, color=C_LSTM_LIGHT, label="p_lift at true pen lifts")
    for bars in (bars1, bars2):
        for r in bars:
            bx.annotate(f"{r.get_height():.2f}", (r.get_x() + r.get_width() / 2, r.get_height()), ha="center", va="bottom", fontsize=7.5, xytext=(0, 2), textcoords="offset points")
    bx.set_xticks(x)
    bx.set_xticklabels([m[0] for m in models], fontsize=8.5)
    bx.set_ylim(0, 0.85)
    bx.set_ylabel("audit value (dimensionless; nats for text gap)")
    bx.set_title("80-line teacher-forced audit")
    bx.legend(frameon=False, fontsize=8, loc="upper right")
    bx.grid(axis="x", visible=False)
    fig.suptitle("LSTM (Graves) training: validation NLL trajectory and text-conditioning audit", fontweight="bold", y=1.03)
    fig.text(0.5, -0.09, "Left: step 0 (NLL 3.364) omitted; Block 2 resumes from the Block 1 best (step 6119) and its validation NLL rises after step 6500, where best.pt was taken.\nRight: 40 train-writer plus 40 held-writer lines, teacher forced; a larger text gap means the model uses the text.", ha="center", fontsize=8, color="#444444")
    save(fig, "lstm_training.png")


# ---------------------------------------------------------------- (d) final comparison
def fig_final():
    import numpy as np
    real = RES["lstm"]["trocr_baselines"]["real_iam_held"]
    lstm = next(r for r in RES["lstm"]["phase2_held_writer_eval"] if "winner" in r["label"])
    tf = RES["transformer"]["final80"]["b2_sampler_s4"]
    fr = RES["transformer"]["fresh80"]["b2_sampler_s2"]
    groups = [
        ("Real IAM lines", C_REAL, real["cer_mean"], real["cer_median"], None,
         f"n = {real['n']} real held-out lines\nMac CPU TrOCR\nno generation"),
        ("LSTM (Graves)\nBlock 2 best, bias 0.5", C_LSTM, lstm["cer_mean"], lstm["cer_median"], None,
         f"n = {lstm['n']} samples\n20 prompts x 3 seeds\nbias chosen on same panel\nMac CPU TrOCR"),
        ("Transformer\nfinal panel", C_TF, tf["cer_mean"], tf["cer_median"], tf["mean_ci95_prompt"],
         f"n = {tf['n']} samples\n80 prompts x 4 seeds\nbias from separate dev panel\nKaggle CPU TrOCR"),
        ("Transformer\nfresh panel", C_TF, fr["cer_mean"], fr["cer_median"], fr["mean_ci95_prompt"],
         f"n = {fr['n']} samples\n80 prompts x 2 seeds\ndisjoint confirmation\nKaggle CPU TrOCR"),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    x = np.arange(len(groups))
    w = 0.34
    for i, (lab, col, mean, med, c, note) in enumerate(groups):
        b1 = ax.bar(i - w / 2, mean, w, color=col, label="mean" if i == 0 else None)
        b2 = ax.bar(i + w / 2, med, w, color="white", edgecolor=col, hatch="///", linewidth=1.3, label="median" if i == 0 else None)
        if c:
            ax.errorbar(i - w / 2 + 0.09, mean, yerr=[[mean - c[0]], [c[1] - mean]], fmt="none", ecolor="black", capsize=4, lw=1.2)
        ax.annotate(f"{mean:.3f}", (i - w / 2 - (0.07 if c else 0), mean), ha="center", va="top", fontsize=8.5, color="white", fontweight="bold", xytext=(0, -4), textcoords="offset points")
        ax.annotate(f"{med:.3f}", (i + w / 2, med), ha="center", va="bottom", fontsize=8.5, xytext=(0, 3), textcoords="offset points")
        ax.text(i, -0.17, note, ha="center", va="top", fontsize=7.8, color="#333333", transform=ax.get_xaxis_transform())
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=9.5)
    ax.tick_params(axis="x", pad=2)
    ax.set_ylim(0, 0.24)
    ax.set_ylabel("TrOCR character error rate (lower is better)")
    ax.set_title("Final comparison: real IAM, LSTM winner, Transformer final")
    ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#999999", label="mean (bars with whiskers: 95% prompt-bootstrap CI)"),
                       Patch(facecolor="white", edgecolor="#999999", hatch="///", label="median")], frameon=False, loc="upper left", fontsize=8.5)
    fig.subplots_adjust(bottom=0.40)
    fig.text(0.5, 0.03,
             "Protocols differ and the groups should not be ranked as one table. LSTM: 60 samples, bias selected on the evaluation panel, no CI computed.\n"
             "Transformer: bias and sampler selected on a separate dev panel; CER differences also reflect different TrOCR hosts (Mac versus Kaggle CPU; same TrOCR model name, revision pinned only on Kaggle).\n"
             "Real IAM is a different n and set of lines. Medians sit below means, so the error distributions are right-skewed.",
             ha="center", va="bottom", fontsize=8, color="#444444")
    save(fig, "final_comparison.png")


if __name__ == "__main__":
    fig_transformer()
    fig_loss_fix()
    fig_lstm_training()
    fig_final()
