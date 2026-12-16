# LSTM (Graves-style, upstream model class)

This is the recurrent baseline. It is a three-layer peephole LSTM with a Gaussian attention window, the architecture of Graves (2013) as implemented in the MIT-licensed X-rayLaser `pytorch-handwriting-synthesis-toolkit` (commit `899e943`). We trained it from scratch on our writer-disjoint split. It writes legible held-out lines, and it gave the project its first working reference point.

## Purpose

Graves (2013) is the standard design for online handwriting synthesis. We used it for three things:

1. As the first model that worked end to end, once the training defect described below was fixed.
2. As a reference point for the Transformer line ([transformer.md](transformer.md)).
3. As the source of the evaluation tooling: bias sampling, the stop rule, the renderer and the TrOCR scoring were first built on this model.

## Architecture

The model class is upstream's `handwriting_synthesis.models.SynthesisNetwork`, created with `SynthesisNetwork(3, 400, vocab_size, device)`. This repository does not redefine it. See [reimplementation.md](reimplementation.md), part (c), for the faster execution path we added.

| Part | Setting |
| --- | --- |
| Input | (dx, dy, pen-up) per point, plus the window vector |
| Layers | 3 peephole LSTM layers, width 400 |
| Layer 1 input | stroke point and window vector from the previous step |
| Layer 2 and 3 input | stroke point, previous layer output, window vector (skip connections) |
| Window | 10 Gaussian components, `alpha`, `beta`, `k` each `Linear(400, 10)` on layer 1 output. The centre `k` accumulates `exp(k_hat)` each step, so it moves forward only |
| Output head | on the concatenated 3 x 400 hidden states: 20 mixture weights, 40 means, 40 log standard deviations, 20 correlations, 1 pen-up logit |
| Initial window pace | `window.k.bias` set to `log(0.05)` (`iamhw.graves.build`) |

Upstream constants are read from the upstream source, not set in this repository: 10 window components and 20 output mixtures are its defaults.

## Training recipe

Code: `scripts/train_graves_ddp.py`, run on 2 GPUs with `torchrun` (DDP). It imports `handwriting_synthesis` from the upstream clone, so that clone must be on `PYTHONPATH`.

| Item | Block 1 | Block 2 |
| --- | --- | --- |
| Start | random init, seed 17 | resume from Block 1 best checkpoint (step 6,119) |
| Optimizer | upstream `CustomRMSprop`: centered, alpha 0.95, eps 1e-4 | same |
| Learning rate | 1e-4 | 3e-5 (`--override-lr`) |
| Global batch | 64 lines, length-bucketed (16 buckets) | 64 |
| Loss reduction | `line`: sum of per-point NLL over the global batch, divided by the number of lines | same |
| Gradient clip | global norm 10,000 (safety only) | same |
| Input noise | none | 0.03 standard deviation on normalized (dx, dy) inputs |
| Precision | fp32 | fp32 |
| Epoch limit | 80 | 100 |

Both blocks use the config values recorded in `lstm.training.block1.config` and `lstm.training.block2.config` in `results/results.json`. Validation is the 1,081 lines of the 20 held-out writers, every 500 steps. The training set is 9,730 lines.

### The training defect and its fix

The earlier training loop averaged the loss per pen point and used a global gradient clip of 10. Upstream sums the loss over points and divides by the number of lines, and it does not clip. Under upstream's centered RMSprop, the epsilon sits inside the square root. A loss smaller by the mean number of points per line put most gradients below the epsilon floor. The measured step size was 2 to 5% of the nominal step size (`prose_only_numbers` in `results.json`; this figure comes from the research log, not from a result file). The clip then removed the effect of any simple fix, because a corrected loss produces larger gradient norms than a clip of 10 allows.

The fix is `--loss-reduction line` with a loose safety clip (10,000). A controlled CPU comparison changed only the loss reduction (`lstm.loss_reduction_ab_clean`; the raw logs were not kept, and the values were transcribed from the research log):

![Loss reduction A/B](../figures/lstm_loss_fix.png)

| Arm | Validation NLL at update 0 / 100 / 200 / 300 / end (nats per point) | Step size relative to nominal at update 100, LSTM layers |
| --- | --- | --- |
| point mean, clip 10 | 3.725 / 1.839 / 1.650 / 0.681 / 0.119 | 0.007 to 0.011 |
| sum over points / lines, no clip | 3.725 / -0.306 / -0.625 / -0.702 / -0.692 | 0.78 to 0.84 |

Setup: 256 training lines (at most 450 points), 32 held-writer validation lines, batch 16, RMSprop lr 1e-4 and eps 1e-4, same seed-17 initialization and batch order. The point arm's clip did not act before update 297. This shows the optimization defect. It does not by itself show legible handwriting, and the plateau of the line arm near -0.7 reflects the small training subset.

A second, separate comparison (`lstm.optimizer_batch_ab_4arm`) crossed loss reduction and optimizer, so it is not a clean loss-reduction test. AdamW (lr 1e-3, eps 1e-8, clip 10) with the point-mean loss ended at -0.617 (batch 16, 400 updates) and -0.179 (batch 64, 100 updates). RMSprop with the line loss ended at -0.594 and -0.239 on the same data. AdamW did not shrink steps (realized-to-nominal ratio 0.98 for the LSTM layers), which fits the explanation that the failure was the RMSprop epsilon interacting with the loss scale.

### Validation curve

![LSTM training](../figures/lstm_training.png)

Block 1 reached validation NLL -1.734 nats per point at step 6,119 (epoch 39). Block 2 started from that checkpoint at a lower learning rate with input noise. Its best checkpoint was taken at step 6,500 (validation NLL -1.716). Validation NLL rose after that. The checkpoint used for the result below is Block 2 best.

The right panel is the 80-line teacher-forced audit (`lstm.audit80`): 40 train-writer and 40 held-writer lines. "Text gap" is the NLL on shuffled text minus the NLL on matched text. A larger gap means the model uses the text.

| Model | Raw NLL (nats per point plus offset) | Text gap | p(lift) at true lifts | p(lift) at non-lifts |
| --- | --- | --- | --- | --- |
| Upstream Epoch_46 | 5.565 | 0.372 | 0.602 | 0.018 |
| Epoch_46 warm start | 5.506 | 0.390 | 0.611 | 0.016 |
| Block 1 best | 5.650 | 0.424 | 0.575 | 0.018 |
| Block 2 best | 5.654 | 0.440 | 0.590 | 0.018 |

All four models prefer the matched transcript on 80 of 80 lines (`frac_matched_wins` is 1.0). The audit is a teacher-forced diagnostic and does not measure free-running generation quality.

## How it was used and evaluated

### Generation

`GravesSampler` (`src/iamhw/graves_sampler.py`) loads either the upstream Epoch_46 checkpoint or one of our `best.pt` files into the upstream class and runs it step by step.

- Bias `b` as in Graves (2013): mixture weights from `softmax(logits * (1 + b))`, standard deviations from `exp(sigma_hat - b)`.
- Pen-up is a Bernoulli draw from the predicted probability.
- Stop rule: append a trailing space to the prompt, and stop when the window's argmax reaches the final character and the sampled pen is up. Cap of `max(40, 40 * len(prompt))` steps.

For multi-line pages, `scripts/generate_handwriting.py` wraps the text, samples each line (up to 3 retries when a line does not stop or the window stalls for more than 85 steps), normalizes baseline and slant, and writes a PNG and an SVG. Without a primer cache, the first generated line is used as the primer for the later lines. With `--primer-cache` (and optionally `--primer-line-id`), a real line from the cache is the primer instead. Either way, later lines continue in the same hand.

| Unprimed page | Primed page |
| --- | --- |
| ![Unprimed page](../figures/samples/lstm-page-unprimed.png) | ![Primed page](../figures/samples/lstm-page-primed.png) |

Both pages come from `generate_handwriting.py`. The prompts are free text and were not part of the held-out panel, so no CER is reported for them.

### Evaluation panel

`scripts/eval_phase2_graves.py` with `--checkpoint`. The panel is 20 held-out-writer prompts at prompt seed 41, 3 sampling seeds (101, 202, 303), 60 samples. TrOCR (`microsoft/trocr-base-handwritten`) runs on a local arm64 CPU. The bias was chosen on this same panel. There is no separate dev panel and no confidence interval.

![Attention](../figures/samples/lstm-attention.png)

The attention panel shows the window moving left to right through the characters for three seeds on two prompts. All six samples stopped cleanly.

## Results

Source: `lstm.phase2_held_writer_eval` in `results/results.json`. Mean and median are TrOCR CER (normalized: lower-cased, whitespace collapsed).

| Checkpoint | Bias | CER mean | CER median | Clean stop | Loop |
| --- | --- | --- | --- | --- | --- |
| Epoch_46 warm start (upstream weights, 153 fine-tuning steps) | 0.75 | 0.2044 | 0.1366 | 68.3% | 33.3% |
| Block 1 best | 0.75 | 0.1087 | 0.0976 | 90.0% | 6.7% |
| Block 2 best | 0.75 | 0.1346 | 0.0482 | 81.7% | 18.3% |
| Block 2 last | 1.25 | 0.1086 | 0.0482 | 81.7% | 20.0% |
| Block 2 best | 1.0 | 0.1153 | 0.0572 | 86.7% | 15.0% |
| **Block 2 best (winner)** | **0.5** | **0.0974** | **0.0446** | 91.7% | 11.7% |

Winner detail: 90th-percentile CER 0.2927, loop rate 11.7%, cutoff rate 8.3%, mean 28.8 points per character. Six checkpoint-and-bias combinations were tried on the same 60 samples and the best was reported, so 0.0974 is optimistic. Without a confidence interval, differences of about 0.01 between rows should not be read as real.

Reference points from the same scorer (`lstm.trocr_baselines`):

| Source | n | CER mean | CER median |
| --- | --- | --- | --- |
| Real IAM held-out lines | 40 | 0.0625 | 0.0549 |
| Upstream Epoch_46, bias 1.0 | 30 | 0.0993 | 0.0610 |
| Upstream Epoch_46 with shuffled prompts | 30 | 0.8845 | not stored |

The shuffled-prompt row shows that the CER responds to the text: scoring a good sample against the wrong text gives a CER near 0.88. The real-line row is a floor for what the recognizer gives on this rendering.

The LSTM figure uses a different protocol from the Transformer figures (60 samples, bias chosen on the evaluation panel, local arm64 CPU TrOCR, no CI). See [technical_report.md](../technical_report.md), section 7, before comparing the two.

## What failed and why

- **The earlier corpus run.** An earlier 2-GPU corpus run with the point-mean loss produced teacher-forced output with recognizable words, but free-running output drifted into waves with no pen lifts at the 0.5 threshold (research log, no result file). The cause was the loss scale and the clip (above), not the data.
- **Epoch_46 warm start.** Fine-tuning the upstream checkpoint on our split gave a lower held-writer validation NLL than our from-scratch runs (-1.886 at step 153, against -1.734 at best), but the worst free-running CER of the six rows above, with 33.3% loops. The upstream training split is unknown, so held-writer lines may have been seen upstream. Validation NLL and free-running CER ranked the checkpoints differently.
- **Block 2.** The lower learning rate with input noise did not improve validation NLL. Its best CER depended strongly on the bias (0.0974 at bias 0.5, 0.1346 at 0.75).
- **No sampler repair.** The Transformer's repetition guard and retries were not applied to the LSTM, and the LSTM was not evaluated on the dev, final and fresh panels.

## Files

- `scripts/train_graves_ddp.py`: training (DDP, resumable, bucketed).
- `scripts/ab_loss_reduction.py`: the CPU A/B harness.
- `scripts/audit_reference_fit.py`: the 80-line teacher-forced audit.
- `scripts/eval_phase2_graves.py`, `scripts/eval_sampler_trocr.py`: evaluation.
- `scripts/generate_handwriting.py`: pages.
- `src/iamhw/graves.py`: `EfficientGraves`, `log_likelihood`, `synchronized_step`, `compute_step_shrink`.
- `src/iamhw/graves_sampler.py`: sampler, charset mapping, renderer.
- `tests/test_graves.py`, `tests/test_mdn.py`: equivalence to upstream, mixture likelihood.
