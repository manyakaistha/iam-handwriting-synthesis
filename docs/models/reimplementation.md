# Reimplementation

"Reimplementation" covers three separate pieces of code. They have different goals and different outcomes, so each part is labeled. Part (a) rebuilt the original notebook into writer-disjoint pipelines. Part (b) is a paper-faithful Graves (2013) model that failed its gate. Part (c) is a faster execution path for upstream's LSTM and is what the winning LSTM was trained through.

**The winning LSTM uses upstream's model class (`SynthesisNetwork`), trained from scratch by us.** Parts (a) and (b) did not produce a working generator. See [lstm.md](lstm.md) for the LSTM result.

## Context: the original notebook

The September 2026 Kaggle notebook trained a Transformer with a mixture density head (`HandwritingCloner`), then InkVAE and a latent diffusion transformer ([diffusion.md](diffusion.md)). The recovered source records these settings for the first model: width 256, 8 heads, 4 encoder and 4 decoder layers, a 2-layer style encoder over a reference line from the same writer, 20 mixture components, learning rate 3e-4, batch 32, pen-lift loss weight 20, clip 2.0. It had no writer-disjoint split and no held-out evaluation. Its epoch-20 sample plot is blocky and not legible:

![Notebook Transformer, epoch 20 sample](../figures/samples/notebook-transformer-epoch20.png)

## (a) Writer-disjoint rebuild of the notebook: `baselines.py`

Goal: put the notebook's ideas into a pipeline where training and evaluation writers do not overlap, so the first honest held-out numbers could be measured.

Code: `src/iamhw/baselines.py`. The split holds out 20 whole writers (seed 17) and the models condition on a style reference line.

| Class | What it is | Settings |
| --- | --- | --- |
| `Conditions` | Shared conditioning: character embedding plus learned positions (512), and a style encoder over a reference stroke sequence (two `Conv1d` layers of kernel 5, GELU, average pooling) | width 96 |
| `Graves` | Small Graves-style model: one LSTM, a forward Gaussian window (5 components, pace `softplus(step) * 0.065` accumulated), a second LSTM, mixture head | width 96, 10 mixture components, 62 outputs |
| `AttentionModel` (autoregressive) | Causal Transformer decoder attending to character and style memory | 3 layers, 4 heads, width 96, FFN 288, dropout 0.05 |
| `AttentionModel(diffusion=True)` | Non-causal denoiser over 128-dimensional latents with a timestep embedding | same body, 128-dimensional input and output |
| `stroke_loss` | Mixture negative log-likelihood plus event cross-entropy with positive weights 8 (pen) and 20 (end) | |

Outcome: the held-out jobs for the small Graves model, the causal Transformer and the diffusion denoiser gave no legible line. The autoregressive models looped or drifted. The diffusion denoiser copied the style reference (see [diffusion.md](diffusion.md)). The four-line overfit gate also failed for the autoregressive models in this period. We did not isolate whether the cause was the architecture, the window, or the training loop. The loss-reduction defect found later ([lstm.md](lstm.md)) was not known then, and this repository contains no rerun of these jobs after the fix.

## (b) Paper-faithful Graves reimplementation: `aligned.py`

Goal: reproduce the architecture of Graves (2013) closely, add the same text alignment to a Transformer, and test both on a four-line overfit gate (can the model reproduce four training lines?).

Code: `src/iamhw/aligned.py`.

`AlignedGraves`:

- Width 128. Character embeddings from `Conditions`.
- Layer 1 is an `LSTMCell` whose input is the stroke point (4 values), the previous window context and the style vector. The window (`GravesWindow`, 10 components, zero-initialized projection) reads the layer 1 output, and its position carries forward across steps.
- Layers 2 and 3 are `nn.LSTM` layers with input skip connections: the stroke point, the window context, the style vector and the previous layer output.
- The head reads the concatenation of all three layers (`Linear(3 * 128, 122)`, which is 20 mixture components, 2 pen events).
- `draw_stroke` samples with the Graves bias, or takes the mode when no bias is given.

`AlignedTransformer`: input projection and learned positions, a 3-layer causal `TransformerEncoder` (4 heads, FFN 384, pre-norm), and a forward-only Graves window whose per-position advances depend on the current and earlier inputs only.

Outcome: both failed the four-line gate. They produced fragments, not the training lines. A geometry-penalty variant and the upstream toolkit under our training loop (with and without a pace initialization) failed the same gate in this period. In hindsight, the upstream toolkit failing under our training loop is consistent with a training-recipe cause. This repository holds no rerun of the gates after the fix, so `aligned.py` has not been tested under the corrected recipe.

## (c) Efficient reimplementation of the upstream LSTM recurrence: `EfficientGraves`

Goal: train upstream's Graves model faster on a T4 without changing its parameters or its outputs.

Code: `src/iamhw/graves.py`.

`EfficientGraves` wraps an upstream `SynthesisNetwork`. It keeps the upstream parameter names, so a trained checkpoint loads straight back into upstream's sampler (`GravesSampler` does this). What it changes is the execution path:

- All stroke-input projections for layer 1 are computed in one matrix product over time.
- Layer 1 and its window must stay sequential, because the window output feeds the next step. `window_scan` runs that loop in TorchScript.
- Layers 2 and 3 take inputs that are known once layer 1 has finished, so their input projections are batched over time and only the recurrent part (`recurrent_scan`) loops.
- Alignment, the recurrent state and the mixture head stay in fp32 under mixed precision (`torch.autocast` disabled in those regions).
- `log_likelihood` computes the mixture loss in fp32 with the standard deviation clamped to at least 1e-4 and the correlation clamped to 0.995.

Equivalence test: `tests/test_graves.py` builds the upstream network and its `EfficientGraves` wrapper with the same weights and compares them on a small case (width 16, vocabulary 8, batch of 2 with different text lengths and a masked tail). It asserts that the outputs match within absolute tolerance 2e-6 (relative 2e-5) and that every parameter gradient matches within absolute 2e-5 (relative 5e-4). The test needs the upstream toolkit on `PYTHONPATH` and is skipped otherwise. This shows numerical equivalence at those tolerances on one toy configuration. It is not a bitwise guarantee and does not cover width 400 or fp16.

No speed number is reported here because none is stored in `results/results.json`.

## How the three parts connect to the final solution

| Part | Used in the final solution? |
| --- | --- |
| (a) `baselines.py` | No. Its `AttentionModel(diffusion=True)` is the denoiser of the held-out diffusion run. Its lessons (writer-disjoint split, style-reference shortcut) shaped the later split and the dev, final and fresh panels. |
| (b) `aligned.py` | No. |
| (c) `EfficientGraves` | Yes, for training the LSTM. The final Transformer does not use it. |

The final Transformer reuses two pieces from this line: `iamhw.graves.log_likelihood` for the mixture loss and the data cache and batching in `iamhw.data`.

## Files

- `src/iamhw/baselines.py`, `src/iamhw/aligned.py`, `src/iamhw/graves.py`.
- `tests/test_graves.py`, `tests/test_mdn.py`, `tests/test_diffusion.py`.
