# iam-handwriting-synthesis

Online handwriting synthesis on IAM-OnDB: LSTM, Transformer and latent diffusion, compared under a writer-disjoint split.

**Problem.** Given a line of text, generate online handwriting, meaning a pen trajectory of (dx, dy, pen-up) points that reads as that text when rendered. The data is IAM-OnDB (10,811 lines, 197 writers). 20 writers are held out of training, and every reported number uses lines from those writers only. Legibility is scored with TrOCR character error rate (CER) on CPU. Training used free Kaggle GPUs (2 x T4).

**Final solution.** A pure Transformer with a Gaussian-window text context, trained with a text-gap hinge, and decoded with a repetition guard and 2 deterministic retries. Weights are not distributed in this release (see [Quickstart](#quickstart)).

## Headline results

TrOCR CER (lower is better). The rows come from different protocols. **Do not rank the LSTM and the Transformer from this table.**

| Model | Protocol | Samples | CER mean (95% CI over prompts) | CER median |
| --- | --- | --- | --- | --- |
| Real IAM lines (reference) | 40 held-out real lines, local arm64 CPU TrOCR, no generation | 40 | 0.0625 | 0.0549 |
| LSTM (Graves, upstream model class, trained from scratch) | 20 prompts x 3 seeds. Bias chosen on this same panel. local arm64 CPU TrOCR. No CI | 60 | 0.0974 | 0.0446 |
| Transformer (final), final80 panel | 80 prompts x 4 seeds. Bias chosen on a separate dev panel. Kaggle CPU TrOCR | 320 | 0.1586 (0.1337 to 0.1847) | 0.1111 |
| Transformer (final), fresh80 panel | 80 prompts x 2 seeds. Disjoint from dev and final prompts. Kaggle CPU TrOCR | 160 | 0.1363 (0.1122 to 0.1614) | 0.1111 |
| Transformer, sampler repair off, final80 | same as the final80 row | 320 | 0.2110 (0.1806 to 0.2433) | 0.1379 |
| Diffusion | no CER computed | n/a | n/a | n/a |

Why the rows differ: the LSTM figure is the best of 6 checkpoint-and-bias settings tried on its own small panel, with no interval. The Transformer figures use a separate dev panel for choices, 10,000-resample bootstrap intervals, and a different TrOCR host. The final80 panel was inspected during earlier development, so fresh80 is the cleaner confirmation. Full protocol table: [technical report, section 7.3](docs/technical_report.md).

![Final comparison](docs/figures/final_comparison.png)

## Approaches at a glance

| Approach | What it is | Status | Details |
| --- | --- | --- | --- |
| Diffusion | InkVAE latents plus a latent diffusion transformer, from the original notebook | Tested. The authors consider the architecture promising: it memorized four training lines and produced each legibly from pure noise. Scope: four lines, oracle length. A separate, simpler denoiser failed on held-out writers (output followed the style reference, not the text). The notebook model was never evaluated on held-out writers | [docs/models/diffusion.md](docs/models/diffusion.md) |
| LSTM | Graves (2013) three-layer LSTM with a Gaussian window, using the upstream toolkit's model class, trained from scratch | Works. Used as the reference point and for the evaluation tooling | [docs/models/lstm.md](docs/models/lstm.md) |
| Transformer | Pure encoder-decoder, Gaussian-window context, text-gap hinge | Final solution | [docs/models/transformer.md](docs/models/transformer.md) |
| Reimplementation | (a) writer-disjoint rebuild of the notebook, (b) paper-faithful Graves in `aligned.py`, (c) `EfficientGraves`, a faster path for upstream's LSTM | (a) and (b) failed their gates. (c) is numerically equivalent to upstream and trained the LSTM | [docs/models/reimplementation.md](docs/models/reimplementation.md) |

## How the final solution works

The model is `HandwritingTransformer` in [`src/iamhw/transformer.py`](src/iamhw/transformer.py): width 256, 4 heads, 2 text-encoder layers, 4 stroke-decoder layers, no recurrence.

1. **Gaussian-window context.** Softmax cross-attention to the text collapsed: the decoder reached a good likelihood without reading the text. We replaced it, as the text context, with a Graves-style window. Each step predicts window centres that only move forward. The weight on character `u` is a sum of Gaussians around those centres, and the context is that weighting of raw character embeddings. Training stays parallel because the centres are a cumulative sum over per-step advances.
2. **Text-gap hinge.** A second forward pass uses a length-matched shuffled text. The loss adds a penalty unless the real text beats the shuffled text by a margin (weight 3, margin 0.2). The model has to use the text.
3. **Mixture output.** A 20-component bivariate Gaussian mixture over (dx, dy), a pen-up flag and a stop head.
4. **Sampler with a repetition guard and 2 deterministic retries.** The Graves bias (0.75) sharpens sampling. A sample is rejected if it does not stop cleanly, if the window stalls for more than 85 steps, or if the stroke pattern repeats while the window stands still. A rejected sample is redrawn with a derived seed, up to 2 times. Rejection never looks at the reference text or the OCR output. This cut the final80 loop rate from 13.13% to 0.94% and the mean CER from 0.2110 to 0.1586.

## Samples

Two of the first four final-panel renders (seed 101, bias 0.75, no filtering). Writers are held out. Each image shows the reference text and what TrOCR read. All four, including the weakest (CER 0.435), are in [docs/models/transformer.md](docs/models/transformer.md).

![Transformer sample 2](docs/figures/samples/transformer-final-02.png)
![Transformer sample 4](docs/figures/samples/transformer-final-04.png)

An LSTM page, generated line by line with a primer line to keep the hand consistent:

![LSTM page, primed](docs/figures/samples/lstm-page-primed.png)

Progression of the Transformer, from the first working checkpoint to the final sampler. The stages use different panels and hosts, so read it as a trajectory:

![Transformer progression](docs/figures/transformer_progression.png)

## Quickstart

Install:

```bash
pip install -e '.[eval]'
```

Get the data. IAM-OnDB is not included. Request it from the IAM database authors, accept its license, and build `data/iam_episodic_dataset.pkl` (a dict from writer ID to a list of lines with `line_id`, `text`, `trajectory`). This repository has no converter from the raw files. Then build the cache:

```bash
python - <<'PY'
from iamhw.data import build_cache
build_cache("data/iam_episodic_dataset.pkl", "cache/cache_trunc700.pt", max_points=700, truncate=True)
PY
```

LSTM scripts also need the upstream toolkit (MIT license) at a pinned commit:

```bash
git clone https://github.com/X-rayLaser/pytorch-handwriting-synthesis-toolkit.git external/pytorch-handwriting-synthesis-toolkit
git -C external/pytorch-handwriting-synthesis-toolkit checkout 899e943
export PYTHONPATH="$PWD/external/pytorch-handwriting-synthesis-toolkit"
```

Train the Transformer (one arm; the full arm sequence is in [docs/reproduce.md](docs/reproduce.md)):

```bash
python scripts/train_transformer_gpu.py --cache cache/cache_trunc700.pt --output runs/tf-base --arm base \
    --device cuda:0 --amp --gauss --hinge-weight 3 --hinge-margin 0.2 --prenet-dropout 0.5 --batch 16
```

Evaluate with the final sampler (80 held-out prompts, 4 seeds, TrOCR on CPU):

```bash
python scripts/eval_phase2_graves.py --transformer-checkpoint runs/tf-base/ckpt.pt \
    --cache cache/cache_trunc700.pt --output runs/eval-final80 \
    --bias 0.75 --bias-sweep '' --sweep-prompts 0 --num-prompts 80 --prompt-seed 41 --seeds 101,202,303,404 \
    --transformer-repetition-guard --transformer-reject-retries 2
```

Train and evaluate the LSTM (2 GPUs):

```bash
torchrun --nproc_per_node=2 scripts/train_graves_ddp.py cache/cache_trunc700.pt runs/lstm-block1 \
    --batch 64 --loss-reduction line --clip-norm 10000 --fp32 --epochs 80
python scripts/eval_phase2_graves.py --checkpoint runs/lstm-block1/best.pt --cache cache/cache_trunc700.pt \
    --output runs/eval-lstm --bias 0.5 --bias-sweep '' --sweep-prompts 0 --num-prompts 20 --seeds 101,202,303
```

Run the tests:

```bash
pip install -e '.[test]' && pytest
```

**Weights are not distributed in this release.** To use the models you must train them. Training is wall-clock budgeted, so a rerun will not reproduce the exact checkpoints behind the reported numbers. [docs/reproduce.md](docs/reproduce.md) lists every command, the hardware, and the parts that cannot be rerun from this repository.

## Documentation

- [Technical report](docs/technical_report.md): problem, data, protocol, every model line, the engineering fixes, results, limits.
- Models: [Transformer](docs/models/transformer.md), [LSTM](docs/models/lstm.md), [Reimplementation](docs/models/reimplementation.md), [Diffusion](docs/models/diffusion.md).
- [Reproduction guide](docs/reproduce.md).
- Numbers: [`results/results.json`](results/results.json) and [`results/SOURCES.md`](results/SOURCES.md). Reported results come from these files. Model dimensions come from the code.

## Licensing and credit

The code here is MIT licensed ([LICENSE](LICENSE)). The LSTM uses the model class of the MIT-licensed [pytorch-handwriting-synthesis-toolkit](https://github.com/X-rayLaser/pytorch-handwriting-synthesis-toolkit) by Evgenii Dolotov, commit `899e943`. Its code is not copied here. IAM-OnDB is not redistributed. It is available from its authors under their license for research use. Obtain it yourself and follow its terms. TrOCR (`microsoft/trocr-base-handwritten`) is used only as a scorer.
