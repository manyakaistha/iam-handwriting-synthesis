# Reproducing the results

This page lists the commands behind each result, the hardware they ran on, and the parts that cannot be rerun from this repository. Weights are not distributed in this release, so every result below starts from training.

Argument names come from each script's `argparse` definition. Paths such as `data/`, `cache/` and `runs/` are examples. Output directories must not exist yet, because the scripts refuse to overwrite.

## Hardware used

| Work | Hardware |
| --- | --- |
| LSTM training (2 blocks) | free Kaggle tier, 2 NVIDIA T4 GPUs, `torchrun` with DDP |
| Transformer training (all arms) | free Kaggle tier, NVIDIA T4, fp16 autocast, one process per arm |
| Diffusion gate and held-out run | Kaggle, Tesla T4. The four-line gate recorded `torch 2.11.0+cu130` |
| LSTM evaluation | local arm64 CPU, TrOCR at batch size 1, one thread |
| Transformer dev evaluation (wave A) | local arm64 CPU |
| Transformer dev, final and fresh evaluation (stretch B, sampler repair) | Kaggle CPU kernels (x86), TrOCR revision `eaacaf45` |

TrOCR scores from the local arm64 CPU and from Kaggle CPU are close but not identical. On the A4 checkpoint, 154 of 160 dev samples were identical across hosts and the rest differed by floating-point drift. The mean CER was 0.1752 on the Mac and 0.1759 on Kaggle. Compare only results from the same host.

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[eval]'          # torch, numpy, pillow, matplotlib, transformers, svgwrite, wandb
pip install -e '.[test]'          # pytest
pip install pandas              # only for eval_phase2_graves.py --dev-only
```

The LSTM scripts need the upstream toolkit at a pinned commit (MIT license, not pip-installable):

```bash
mkdir -p external
git clone https://github.com/X-rayLaser/pytorch-handwriting-synthesis-toolkit.git \
    external/pytorch-handwriting-synthesis-toolkit
git -C external/pytorch-handwriting-synthesis-toolkit checkout 899e943
export PYTHONPATH="$PWD/external/pytorch-handwriting-synthesis-toolkit"
```

The scripts run W&B in offline mode (`WANDB_MODE=offline` is set inside them). No account is needed.

## 2. Data

IAM-OnDB is not distributed here. Request it from the IAM database authors and accept its license. This repository has no converter from the raw IAM-OnDB files. The code expects a pickle, `data/iam_episodic_dataset.pkl`, that holds a dict from writer ID to a list of lines. Each line is a dict with `line_id`, `text` and `trajectory`. `text` may contain HTML entities. `trajectory` is an array of shape (points, 3) with columns dx, dy and pen-up (1.0 on the last point of a stroke).

Build the training cache. It holds out 20 writers (`random.Random(17).sample`), truncates lines at 700 points, decodes HTML entities in transcripts, and normalizes with training-writer statistics:

```bash
mkdir -p cache
python - <<'PY'
from iamhw.data import build_cache
build_cache("data/iam_episodic_dataset.pkl", "cache/cache_trunc700.pt", max_points=700, truncate=True)
PY
```

Expected split: 9,730 training lines from 177 writers and 1,081 validation lines from 20 writers. `cache/cache_trunc700.json` lists the held-out writer and line IDs.

## 3. Tests

```bash
pytest
```

`tests/test_graves.py` is skipped unless the upstream toolkit is on `PYTHONPATH`. `tests/test_transformer.py` checks causality, padded-batch equivalence and KV-cache equivalence. `tests/test_sampler.py` checks seed determinism.

## 4. Transformer (final solution)

Results: `transformer.*` in `results/results.json`. Details: [models/transformer.md](models/transformer.md).

### 4.1 Training

One arm per process. The base arm uses hinge 3, margin 0.2, the Gaussian window, prenet dropout 0.5 and batch 16:

```bash
python scripts/train_transformer_gpu.py \
    --cache cache/cache_trunc700.pt --output runs/tf-base --arm base \
    --device cuda:0 --amp --gauss --gauss-components 5 \
    --hinge-weight 3 --hinge-margin 0.2 --prenet-dropout 0.5 --dropout 0.0 \
    --d 256 --heads 4 --ffn 1024 --enc-layers 2 --dec-layers 4 \
    --ga-weight 10 --batch 16 --lr 1e-3 --budget-seconds 4800
```

Continue the lineage with `--resume runs/<previous>/ckpt.pt` and the same architecture flags. The arms differ by these flags:

| Arm | Flags added to the base command |
| --- | --- |
| `n_h_cont` | `--resume <base ckpt>`, continued training. Learning rate and batch are not recorded in `results.json` |
| A4 | `--resume <n_h_cont ckpt> --batch 32 --lr 8e-4` |
| B1 (control) | `--resume <A4 ckpt> --batch 32 --lr 8e-4` |
| B2 (final) | `--resume <A4 ckpt> --batch 32 --lr 4e-4` |
| B3 | B1 with `--hinge-weight 5` |
| B4 | B1 with `--hinge-margin 0.4` |

The original run commands were not preserved. The table is rebuilt from the recorded recipe (`transformer.wave_a_dev.config_note`, `transformer.stretch_b_dev`) and the argparse names. The learning rate of B1, B3 and B4 is assumed equal to A4's. Training is wall-clock budgeted (`--budget-seconds`, cosine schedule on elapsed time), so a rerun will not match the original step counts, and its checkpoint will not match the reported numbers exactly.

### 4.2 Evaluation

Dev panel (prompt seed 7, final prompts excluded), used to pick bias and sampler options:

```bash
python scripts/eval_phase2_graves.py \
    --transformer-checkpoint runs/tf-B2/ckpt.pt --cache cache/cache_trunc700.pt \
    --output runs/eval-dev --dev-only \
    --bias-sweep 0.25,0.5,0.75,1.0 --sweep-prompts 80 --sweep-prompt-seed 7 --sweep-seeds 101,202 \
    --num-prompts 80 --prompt-seed 41 --seeds 101,202
```

Final panel (prompt seed 41), sampler off (`transformer.final80.b2_off_s2`):

```bash
python scripts/eval_phase2_graves.py \
    --transformer-checkpoint runs/tf-B2/ckpt.pt --cache cache/cache_trunc700.pt \
    --output runs/eval-final80-off --bias 0.75 --bias-sweep '' --sweep-prompts 0 \
    --num-prompts 80 --prompt-seed 41 --seeds 101,202
```

Final result, repetition guard and 2 retries, 4 seeds (`transformer.final80.b2_sampler_s4`):

```bash
python scripts/eval_phase2_graves.py \
    --transformer-checkpoint runs/tf-B2/ckpt.pt --cache cache/cache_trunc700.pt \
    --output runs/eval-final80-guard-retry2 --bias 0.75 --bias-sweep '' --sweep-prompts 0 \
    --num-prompts 80 --prompt-seed 41 --seeds 101,202,303,404 \
    --transformer-repetition-guard --transformer-reject-retries 2
```

Fresh disjoint panel (prompt seed 73) with the selected sampler (`transformer.fresh80.b2_sampler_s2`). Drop the last two flags for the sampler-off row (`transformer.fresh80.b2_off_s2`):

```bash
python scripts/eval_phase2_graves.py \
    --transformer-checkpoint runs/tf-B2/ckpt.pt --cache cache/cache_trunc700.pt \
    --output runs/eval-fresh80-guard-retry2 --fresh-confirmation \
    --bias 0.75 --bias-sweep '' --sweep-prompts 0 \
    --num-prompts 80 --prompt-seed 73 --seeds 101,202 \
    --transformer-repetition-guard --transformer-reject-retries 2
```

Each run writes `rows.json` (one row per sample, with the TrOCR reading and CER), `summary.json`, `provenance.json` (the exact prompt list and checkpoint hashes), renders, and a `manifest.json` of file hashes. The prompt-seed rules are in `select_validation_prompts` and `select_fresh_confirmation_prompts`.

Not included: the script that computed the bootstrap confidence intervals and paired differences in `results.json`. It resampled prompts (and, separately, writers) 10,000 times from `rows.json`. It reported the 2.5th and 97.5th percentiles of the mean and the median, and the paired mean difference against the sampler-off run on the same prompts and seeds. You can rebuild it from `rows.json`. `scripts/text_scores.py` recomputes CER from the stored readings.

## 5. LSTM

Results: `lstm.*`. Details: [models/lstm.md](models/lstm.md).

Block 1 trains from scratch. Block 2 resumes at a lower learning rate with input noise. The default `--budget` is 10,800 seconds.

```bash
torchrun --nproc_per_node=2 scripts/train_graves_ddp.py \
    cache/cache_trunc700.pt runs/lstm-block1 \
    --batch 64 --loss-reduction line --clip-norm 10000 \
    --optimizer rmsprop --lr 1e-4 --eps 1e-4 --fp32 --epochs 80 --width 400 --seed 17

torchrun --nproc_per_node=2 scripts/train_graves_ddp.py \
    cache/cache_trunc700.pt runs/lstm-block2 \
    --resume runs/lstm-block1/best.pt --override-lr --lr 3e-5 --input-noise-std 0.03 \
    --batch 64 --loss-reduction line --clip-norm 10000 \
    --optimizer rmsprop --eps 1e-4 --fp32 --epochs 100 --width 400 --seed 17
```

Each run writes `val_history.json`. The reported checkpoint is the best checkpoint of Block 2 (step 6,500).

Held-writer evaluation, 20 prompts x 3 seeds, bias 0.5 (`lstm.phase2_held_writer_eval`, winner row):

```bash
python scripts/eval_phase2_graves.py \
    --checkpoint runs/lstm-block2/best.pt --cache cache/cache_trunc700.pt \
    --output runs/eval-lstm-b2-bias0.5 --bias 0.5 --bias-sweep '' --sweep-prompts 0 \
    --num-prompts 20 --prompt-seed 41 --seeds 101,202,303
```

The other rows use the same command with the checkpoint and bias of that row. The Epoch_46 rows use `--epoch46 external/pytorch-handwriting-synthesis-toolkit` in place of `--checkpoint`, if your clone contains `checkpoints/Epoch_46`.

80-line teacher-forced audit (`lstm.audit80`):

```bash
python scripts/audit_reference_fit.py external/pytorch-handwriting-synthesis-toolkit \
    data/iam_episodic_dataset.pkl runs/audit-b2 --checkpoint runs/lstm-block2/best.pt
```

Omit `--checkpoint` to audit the upstream Epoch_46 reference.

Real-line and Epoch_46 CER baselines (`lstm.trocr_baselines`). The original command was not recorded; this is the closest shipped one:

```bash
python scripts/eval_sampler_trocr.py external/pytorch-handwriting-synthesis-toolkit \
    data/iam_episodic_dataset.pkl runs/trocr-baselines --mode phase0 --bias 1.0 \
    --n-held-real 40 --n-prompts 10
```

A page of text (`docs/figures/samples/lstm-page-*.png`):

```bash
python scripts/generate_handwriting.py --checkpoint runs/lstm-block2/best.pt \
    --text-file prompt.txt --output-dir runs/page --bias 0.5 --seed 17
```

Add `--primer-cache cache/cache_trunc700.pt --primer-line-id <line_id>` to start from a primer line.

### Loss-reduction A/B

```bash
python scripts/ab_loss_reduction.py external/pytorch-handwriting-synthesis-toolkit \
    cache/cache_trunc700.pt runs/ab-point --arm point
python scripts/ab_loss_reduction.py external/pytorch-handwriting-synthesis-toolkit \
    cache/cache_trunc700.pt runs/ab-line --arm line
```

`--arm point` sets the point-mean loss with clip 10. `--arm line` sets the line loss with no clip. Defaults are 256 lines, batch 16, and RMSprop at 1e-4 with eps 1e-4.

Known gap: as shipped, this script imports `build` from a module named `profile_graves`, which is not in the repository. The same function is `iamhw.graves.build`. Change that import before running. The raw logs of the original A/B were not retained, so `lstm.loss_reduction_ab_clean` is transcribed from the research log, and a rerun will not reproduce it digit for digit.

## 6. Diffusion

Results: `diffusion.*`, `notebook.*`. Details: [models/diffusion.md](models/diffusion.md).

`scripts/vae_audit.py` and `scripts/diffusion_audit.py` define a `main(...)` function and have no command-line entry point. The Kaggle driver notebooks that called them are not included. To rerun the four-line gate:

1. Train and save an InkVAE with `vae_audit.main(config, dataset_path, output)`. It stores `vae_state_dict` and the writer lists that the gate reads.
2. Call the gate with a config based on `results/diffusion/four-line-gate/config.json`, with `vae_sha256` set to the hash of your checkpoint:

```python
import json, sys
from pathlib import Path
sys.path.insert(0, "scripts")
import diffusion_audit

cfg = json.load(open("results/diffusion/four-line-gate/config.json"))
cfg["vae_sha256"] = "<sha256 of your InkVAE checkpoint>"
diffusion_audit.main(cfg, Path("data/iam_episodic_dataset.pkl"), Path("runs/vae/vae.pth"),
                     Path("runs/diffusion-gate"))
```

The original InkVAE checkpoint is not distributed, so a rerun uses a new VAE, and its latent errors will differ from the stored 2.4e-4 to 6.1e-4. The held-out diffusion job (`results/diffusion/holdout/config.json`) is stored as evidence only. Its launch script was not recorded in the output files.

## 7. Figures

```bash
python scripts/make_figures.py
```

This regenerates the PNG files in `docs/figures/` from `results/results.json` and nothing else.
