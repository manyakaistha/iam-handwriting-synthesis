# Latent diffusion

The diffusion model was tested, and the authors consider the architecture promising. In a four-line memorization gate it overfit the handwriting of its training lines and produced each target line legibly from pure noise. That is a memorization result with an oracle length. It is not evidence that the model generalizes to new writers or new text, and the notebook model was never evaluated on held-out writers.

## Purpose

The original Kaggle notebook (September 2026) paired a variational autoencoder for pen trajectories (InkVAE) with a latent diffusion transformer (LatentDiT). The notebook only logged training curves. Our question was whether this architecture can fit handwriting at all, and then whether it generalizes to held-out writers. We answered the first question with a small gate and ran a second, weaker experiment for the second.

## Architecture

Code: `src/iamhw/diffusion/inkvae.py` and `src/iamhw/diffusion/latent_dit.py`. Both are the notebook code with the training loops, Kaggle paths and tracking constants removed.

### InkVAE

| Part | Setting |
| --- | --- |
| Input | 4 channels per point: dx, dy, pen-up, end-of-line |
| Encoder | `Conv1d(4, 64, k=4, s=2)`, GELU, `Conv1d(64, 256, k=4, s=2)`; the 256 channels split into mean and log-variance of a 128-dimensional latent |
| Downsampling | 4 points per latent step |
| Decoder | `ConvTranspose1d(128, 64)`, GELU, `ConvTranspose1d(64, 128)`, GELU, then mixture heads |
| Output heads | 20-component bivariate Gaussian mixture, pen-up logit, end-of-line logit |
| Latent scale | multiplier 5.7861 for the retrained VAE (empirical latent standard deviation 0.1728); 5.8312 for the first VAE (0.1715). Source: `notebook.latent_scale` |

### LatentDiT

| Part | Notebook setting (cell 14) | Four-line gate setting |
| --- | --- | --- |
| Width `d_model` | 384 | 96 |
| Blocks | 12 | 3 |
| Heads | 8 | 4 |
| Local style tokens | 16 | 4 |
| Classifier-free guidance | drop rate 0.1, scale 3.0 | scale 1.0 (no guidance effect) |
| Prediction target | noise (epsilon) in the notebook sampler | clean latent (x0) |
| Optimizer | learning rate 2e-4, 200 epochs, batch 24 | AdamW 5e-4, 2,400 steps |

Shared design: 1,000 diffusion steps with a linear beta schedule from 1e-4 to 0.02. The text goes through an embedding and a depthwise convolution. A style encoder reads a reference line from the same writer: a linear projection, sinusoidal positions, a 2-layer Transformer encoder, then attention pooling with one global query and the local style queries. Each block is an adaptive-LayerNorm block conditioned on the time embedding plus the global style, with latent self-attention, cross-attention to the text and local style tokens, and a 4x FFN. The adaLN modulation is zero-initialized.

The notebook trained four DiT variants (cells 08, 09, 11, 12 and 14; `notebook.dit_runs`): d256 with 6 blocks, a no-variance variant, d384 with 12 blocks and a dual style path, and d384 with 12 blocks and guidance. The notebook had no held-out writers and logged no held-out evaluation.

## Training recipe

Four-line gate, `scripts/diffusion_audit.py`: the frozen InkVAE encodes 4 training lines. Each line is 15 to 28 characters and 144 to 600 points, and comes from a training writer. Its style reference is a different line by the same writer. Each optimizer step draws one line in rotation and one random timestep, then takes an MSE step on the clean latent with gradient-norm clip 1.0. The run had 2,400 steps, so each line was seen 600 times. Seed 17. The run used `torch 2.11.0+cu130` on a Tesla T4.

Config note: the saved `config.json` lists learning rate 2e-4, which is the inherited notebook default. The optimizer in the script uses 5e-4. The value 5e-4 is the one used.

Held-out run (`results/diffusion/holdout/config.json`): a different, simpler model, `baselines.AttentionModel(diffusion=True)` with width 96 (see [reimplementation.md](reimplementation.md), part (a)). It is a 3-layer Transformer decoder with 4 heads, a 128-dimensional input and output, and a timestep embedding. It trained on 9,673 lines from 177 writers and validated on 1,072 lines from 20 held-out writers. AdamW, learning rate 3e-4, batch 8, 15 epochs (18,150 steps), fp32, seed 17, Tesla T4.

## How it was used and evaluated

### Four-line gate

Sampling uses 64 deterministic steps (a DDIM-style update from the predicted clean latent and noise). The script checks the sampler before training:

1. Forward and reverse equations with an oracle noise term recover the true latent at timesteps 100, 500 and 999 for all 4 lines (12 checks, all passed, tolerance 1e-4).
2. The notebook's original DDPM sampler, driven by an oracle, recovers the latent (passed).

After training it does two things per line. It starts from the noised true latent at timestep 100, 500 or 999 and records the latent mean squared error against the true latent. It also samples from pure noise and decodes with the frozen VAE, using the true line length (the oracle length).

### Held-out run

A panel of 18 items: 6 panels of 3 scenarios each, drawn from 6 distinct held-out prompts, with one seed per panel (17 to 22). In `matched`, the style reference is another line by the target's writer. In `swap_writer`, the same prompt gets a reference from a different held-out writer. In `swap_prompt`, a different prompt gets the matched reference. The renders were inspected by eye. No CER was computed.

## Results

Sources: `diffusion.four_line_gate` and `diffusion.holdout` in `results/results.json`, plus the evidence files in `results/diffusion/`.

### Four-line gate: passed as a memorization test

- Latent recovery mean squared error from timesteps 100, 500 and 999: 2.4e-4 to 6.1e-4 (12 values: 4 lines, 3 timesteps).
- Samples from pure noise reproduce the target line legibly. The decoded VAE reconstruction of the true latent is the upper bound on what a latent sample can show, and the output matches that reconstruction closely.

Each image shows, from top: the true trajectory, the VAE reconstruction, samples started from timesteps 100, 500 and 999, and the pure-noise sample.

![Gate sample: The writing instrument was a](../../results/diffusion/four-line-gate/d01-044z-01.png)
![Gate sample: I shall be dead.](../../results/diffusion/four-line-gate/n08-073z-05.png)

All five generated rows look alike. That is what memorization looks like: the network returns the stored latent for a given text and style reference, whatever the noisy input.

### Held-out run: failed

All 6 panel images (18 items) are illegible. The output depends on the style reference and not on the prompt. In the first panel, two different prompts with the same reference line give nearly the same scribble, and the same prompt with two references gives two different ones.

![Held-out panel 1](../../results/diffusion/holdout/panel-0.png)
![Held-out panel 4](../../results/diffusion/holdout/panel-3.png)

## Reading the evidence

What the evidence supports:

- The conditioning, the latent representation and the decoder can represent IAM handwriting: four lines were reproduced from pure noise.
- The authors regard this as a promising sign for the architecture. It is an assessment based on the memorization gate, not a measured generalization result.

What it does not support:

- The gate used 4 training lines, an oracle length, and a style reference from the same writer as the target. Free-length generation needs a length model, which the diffusion pipeline does not have. The autoregressive models learn to stop.
- The held-out failure used a different, simpler denoiser. It says that a small decoder on the style-conditioned task learned to copy the style reference. It does not show how the notebook LatentDiT behaves on held-out writers, because that model was never trained or evaluated on a writer-disjoint split.
- No CER, no confidence interval and no human reading exist for any diffusion output.

A fair test of the architecture would train LatentDiT at notebook scale on the writer-disjoint split, handle the line length, and score the output on the dev, final and fresh panels with TrOCR CER. That was not done.

## Files

- `src/iamhw/diffusion/inkvae.py`, `src/iamhw/diffusion/latent_dit.py`: models.
- `scripts/vae_audit.py`: InkVAE audit on a writer-disjoint panel.
- `scripts/diffusion_audit.py`: the four-line gate.
- `src/iamhw/baselines.py`: the simpler denoiser used in the held-out run.
- `tests/test_diffusion.py`: shape, mask and one-step training checks.
- `results/diffusion/four-line-gate/`, `results/diffusion/holdout/`: configs, status files, diagnostics and renders.
