# Transformer (final solution)

This is the model the repository ships as its final solution: a pure encoder-decoder Transformer with a Gaussian-window text context, trained with a text-gap hinge and decoded with a repetition guard and deterministic retries. It has no recurrent layer and no weights copied from another model.

## Purpose

The goal of this line was to test whether an attention-only model can write held-out writers' lines from text, without the recurrent monotone window of the Graves LSTM ([lstm.md](lstm.md)). A first softmax cross-attention version did not learn to use the text. A Graves-style Gaussian window and a text-gap hinge fixed that. The sampler repair then removed most looping and non-terminating samples.

## Architecture

Code: `src/iamhw/transformer.py`, class `HandwritingTransformer`. Final settings are the `train_transformer_gpu.py` flags `--gauss --d 256 --heads 4 --ffn 1024 --enc-layers 2 --dec-layers 4 --prenet-dropout 0.5 --dropout 0.0`.

| Part | Setting |
| --- | --- |
| Model width `d` | 256 |
| Attention heads | 4 (head size 64) |
| FFN width | 1024 (GELU) |
| Text encoder | 2 pre-LayerNorm self-attention blocks; token embedding times sqrt(d) plus sinusoidal positions; final LayerNorm |
| Stroke decoder | 4 pre-LayerNorm blocks: causal self-attention, cross-attention to the encoder memory, FFN |
| Decoder positions | ALiBi bias on self-attention (slope for head `i` is `r^i` with `r = 2^(-8/heads)`, `i` from 1); no learned or sinusoidal positions on strokes |
| Stroke input | previous point (dx, dy, pen-up) through `Linear(3, 256)`, then a prenet `Linear(256, 256)`; ReLU and dropout 0.5 after each, dropout kept on at inference |
| Output head | `Linear(256, 122)`: 20 mixture weights, 40 means, 40 log standard deviations, 20 correlations, 1 pen-up logit, 1 stop logit |
| Gaussian window | 5 components, `Linear(256, 15)` on the decoder state after decoder block index 1 |
| Character readout | separate `Embedding(vocab, 256)` table read by the window; `ctx_mid` adds it after block 1 and `ctx_head` adds it before the output head |

The output is a 20-component bivariate Gaussian mixture over (dx, dy). The pen-up flag is a Bernoulli logit. The mixture log-likelihood is `iamhw.graves.log_likelihood`, shared with the LSTM.

### Why a Gaussian window

The window is defined in `HandwritingTransformer.window`. For each decoder step `t` and component `j`, the network predicts an amplitude `a`, a precision `b`, and a positive advance `s` from the decoder state. The window centre is the running sum of advances, `kappa[t, j] = sum over t' <= t of s[t', j]`. The weight on character `u` is

`phi[t, u] = sum over j of a[t, j] * exp(-b[t, j] * (kappa[t, j] - u)^2)`.

The context vector is `phi @ char_table`. Three properties matter:

- Monotone: `kappa` only grows, so the model cannot jump backward in the text.
- Local: the window is a few characters wide, so each step sees a sharp view of the text.
- Parallel in training: `kappa` is a cumulative sum of per-step values computed from the causal decoder state, so training does not need a step-by-step loop. Inference uses the same computation with a running `kappa` and a KV cache (`HandwritingTransformer.step`).

Initial biases set the amplitudes to sum to about 1, `b` to 0.5, and the advances to an evenly spaced range from 0.03 to 0.08 characters per step. The softmax cross-attention stays in every decoder block as an additional path. The guided-attention loss also acts on the window.

Softmax cross-attention alone did not work. In the wave-1 runs the softmax variants kept a text gap near zero, so the decoder ignored the text. See "What failed" below. The wave-1 text-gap values for those arms are not in `results/results.json`, so this document gives no numbers for them.

## Training recipe

Code: `scripts/train_transformer_gpu.py` (one process trains one arm).

| Item | Value |
| --- | --- |
| Optimizer | AdamW, betas (0.9, 0.98), eps 1e-8, weight decay 0.01 on matrices (not embeddings or biases) |
| Learning rate | default peak 1e-3. The A-arms and B-arms used 4e-4 to 8e-4 (below). Linear warm-up for 300 steps, then cosine on elapsed/budget down to 0.1 times peak |
| Gradient clip | global norm 1.0 |
| Precision | fp16 autocast with GradScaler (`--amp`) on T4. Non-finite steps are skipped |
| Batch | 16 for the base lineage, 32 for A4 and the B arms |
| Budget | wall-clock `--budget-seconds` (default 4800). The schedule follows elapsed time, so step counts differ between runs |
| Data | all 9,730 training lines of the writer-disjoint split, truncated at 700 points ([technical report](../technical_report.md), section 3) |

Loss terms, from `transformer_loss`:

1. Mixture negative log-likelihood of (dx, dy) plus pen-up binary cross-entropy, averaged per point. Lines that reached the 700-point cap are treated as truncated: their last point is a synthetic lift that is excluded from the loss.
2. Stop-head binary cross-entropy. The positive target is the final point of a complete line.
3. Guided-attention loss, weight 10 (`--ga-weight`), width `g = 0.2`. It penalizes attention mass far from the diagonal `u/U = t/T`, averaged over all decoder cross-attention layers and the window.
4. Text-gap hinge, `--hinge-weight` times `relu(margin - (NLL_shuffled - NLL_matched))`. The second forward pass uses a length-matched permutation of the line's characters. Final arms used weight 3 and margin 0.2.

The hinge trains the text gap directly. After it was added, the text gap of those arms no longer shows that the model uses the text. Free-running samples and TrOCR CER are the evidence for them.

### Arms, in order

Settings come from `transformer.wave_a_dev.config_note` and `transformer.stretch_b_dev` in `results/results.json`.

| Arm | Change | Parent |
| --- | --- | --- |
| `n_h_cont` | Gaussian window, hinge 3, prenet dropout 0.5, batch 16, continued training | wave 1 arm `h` |
| A1 | continue with hinge 3, margin 0.2, lr 4e-4, batch 16 | `n_h_cont` at step 22,895 |
| A2 | hinge 5 | `n_h_cont` |
| A3 | margin 0.4 | `n_h_cont` |
| A4 | batch 32 and lr 8e-4 (two changes at once) | `n_h_cont` |
| B1 | continue A4 unchanged (control) | A4 |
| B2 | half peak lr (4e-4), batch 32. **Final checkpoint** | A4 |
| B3 | hinge 5 | A4 |
| B4 | margin 0.4 | A4 |

## How it was used and evaluated

Sampler: `src/iamhw/transformer_sampler.py`, class `TransformerSampler`.

1. The prompt gets a trailing space as an end token. The sampler maps characters outside the charset to the nearest allowed character and records each substitution.
2. At each step the model emits mixture parameters. The sampler applies the Graves bias `b`: mixture weights use `softmax(logits * (1 + b))` and standard deviations use `exp(sigma_hat - b)`. It draws one component, a correlated Gaussian offset, and a Bernoulli pen-up.
3. Stop rule: stop when the learned stop probability exceeds 0.5, the sampled point is a pen-up, and the window focus is within 2 characters of the end. Hard cap of `max(40, 40 * len(prompt))` steps.
4. Focus never moves backward: it is the running maximum of the argmax of the window weights.
5. Repetition guard (`--transformer-repetition-guard`): count consecutive steps in which the focus does not advance. More than 85 steps rejects the sample as `attention_stall`. More than 40 steps with at least 64 points, and a displacement cycle of lag 8, 16 or 32 that repeats within 0.02 over the last 24 points, rejects it as `stroke_repetition`.
6. Deterministic retries (`--transformer-reject-retries 2`): a rejected sample is redrawn with seed `seed + attempt * 1000003`, up to 2 more times. A sample is rejected when it did not stop cleanly, its longest focus stall exceeds 85 steps, or the guard fired. Rejection uses only model-side signals. It does not use OCR output or the reference text.
7. The prenet dropout is active at inference by design. Its random stream is seeded from the sample seed (`torch.random.fork_rng`), so a sample is a pure function of prompt, seed, bias and options.

Evaluation uses `scripts/eval_phase2_graves.py` with `--transformer-checkpoint`. Panels:

| Panel | Prompt seed | Role |
| --- | --- | --- |
| dev80 | 7 (final prompts excluded) | choose checkpoint, bias and sampler options |
| final80 | 41 | reported result. It was inspected in earlier waves, so it is not a clean holdout |
| fresh80 | 73 | disjoint confirmation after the sampler was frozen. No line ID or normalized text overlaps dev80 or final80 |

All three panels draw from the same 20 held-out writers. They are disjoint by line and text, not by writer. dev80 covers 19 of the 20 writers.

## Results

Source: `results/results.json`, keys named per row. TrOCR is `microsoft/trocr-base-handwritten` on a Kaggle CPU kernel. CIs are 95% bootstrap intervals over prompts (10,000 resamples). One checkpoint, fixed prompts and fixed seeds, so the CIs do not include retraining variance.

### Final solution (B2 plus sampler repair, bias 0.75)

| Panel | Samples | Sampler | TrOCR CER mean (95% CI over prompts) | CER median | Clean stop | Loop | Cap hit | `results.json` key |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| final80, 4 seeds | 320 | guard + 2 retries | 0.1586 (0.1337 to 0.1847) | 0.1111 | 99.06% | 0.94% | 0.00% | `transformer.final80.b2_sampler_s4` |
| final80, 4 seeds | 320 | off | 0.2110 (0.1806 to 0.2433) | 0.1379 | 89.38% | 13.13% | 10.63% | `transformer.final80.b2_off_s4` |
| fresh80, 2 seeds | 160 | guard + 2 retries | 0.1363 (0.1122 to 0.1614) | 0.1111 | 99.38% | 0.63% | 0.00% | `transformer.fresh80.b2_sampler_s2` |
| fresh80, 2 seeds | 160 | off | 0.1637 (0.1342 to 0.1943) | 0.1176 | 93.75% | 8.75% | 6.25% | `transformer.fresh80.b2_off_s2` |

Paired change in mean CER from turning the sampler repair on: final80, 4 seeds, -0.0524 (95% CI over prompts -0.0691 to -0.0370). fresh80, 2 seeds, -0.0274 (95% CI over prompts -0.0515 to -0.0064). Mean retries per sample were 0.2125 (final80) and 0.1688 (fresh80). A sample that exhausts its retries is returned as is; that happened in 0.94% (final80) and 0.63% (fresh80) of samples.

### Progression

![Transformer progression](../figures/transformer_progression.png)

The stages use different sample counts and TrOCR hosts, so the line is a trajectory and not a paired comparison.

| Stage | Panel | Bias | TrOCR CER mean | Key |
| --- | --- | --- | --- | --- |
| Wave 2 `n_h_cont` | final80, 1 seed (80 samples) | 0.75 | 0.2715 | `transformer.waves` |
| Wave A, A4 | dev80, 2 seeds (160) | 0.5 | 0.1752 (local arm64 CPU) | `transformer.wave_a_dev` |
| Stretch B, B2 | dev80, 2 seeds (160) | 0.75 | 0.1621 (Kaggle CPU) | `transformer.stretch_b_dev` |
| B2, sampler off | final80, 2 seeds (160) | 0.75 | 0.1928 (0.1600 to 0.2283) | `transformer.final80.b2_off_s2` |
| B2 plus repair | final80, 4 seeds (320) | 0.75 | 0.1586 | `transformer.final80.b2_sampler_s4` |
| B2 plus repair | fresh80, 2 seeds (160) | 0.75 | 0.1363 | `transformer.fresh80.b2_sampler_s2` |

Wave A on dev80 (local arm64 CPU, best bias per arm, 160 samples): `n_h_cont` 0.3175, A1 0.2294, A2 0.2133, A3 0.1932, A4 0.1752. Wave A A4 scored 0.1759 on Kaggle CPU; 154 of 160 samples were identical and the rest differ by float drift.

Stretch B on dev80 (Kaggle CPU, best bias per arm, 160 samples): A4 0.1759, B1 0.1858 (bias 0.5), B2 0.1621 (bias 0.75), B3 0.1759 (bias 0.75), B4 0.1835 (bias 0.75). B2 was the best of 16 arm-by-bias cells, so its dev value is optimistic. The sampler-off final80 result for B2 (0.1928) is higher than its dev value. On final80 with the sampler off, A4 scored 0.2232 at bias 0.5. B2 minus A4 is -0.0304 in mean CER (95% CI over prompts -0.0655 to 0.0041, which includes zero).

### Sampler options on dev80 (B2, 160 samples, `transformer.sampler_dev_sweep`)

| Options | Bias 0.5 CER | Bias 0.75 CER | Clean stop at 0.75 |
| --- | --- | --- | --- |
| off | 0.1763 | 0.1621 | 96.88% |
| retries 2 | 0.1440 | 0.1372 | 100.00% |
| prompt-length stop | 0.1789 | 0.1630 | 88.75% |
| guard + retries 2 | 0.1448 | 0.1305 | 100.00% |
| prompt-length stop + guard + retries 2 | 0.1435 | 0.1303 | 98.75% |

Ten combinations were tried, so the best dev value is optimistically biased. The selected combination, guard plus 2 retries at bias 0.75, tied the last row within 0.0002 CER and was chosen for using fewer controls. The selection was written to a file before the final-panel runs (`transformer.sampler_dev_sweep.selection`).

### Samples

These are the first four renders of the final-panel prompts at seed 101, bias 0.75, with no quality filtering. They include the weakest one (CER 0.435).

![Transformer sample 1](../figures/samples/transformer-final-01.png)
![Transformer sample 2](../figures/samples/transformer-final-02.png)
![Transformer sample 3](../figures/samples/transformer-final-03.png)
![Transformer sample 4](../figures/samples/transformer-final-04.png)

## What failed and why

- **Softmax cross-attention.** The first Transformer arms, with softmax cross-attention to the text, trained to a low negative log-likelihood but did not use the text on held-out writers. The decoder behaved like a text-blind stroke model. The gate that tested this failed.
- **Gaussian window alone.** The window without a hinge stalled in a short CPU screen, with no learned stops. Without prenet dropout, or with a larger model, the window collapsed to low coverage. Prenet dropout 0.5 matters.
- **Lower NLL did not give lower CER.** In wave 2, `tf-w2k-j_cont_amp` reached validation NLL -1.551 and CER 0.4130, while `n_h_cont` had validation NLL -1.484 and CER 0.2715. The lower-NLL arm also looped more (26.25% against 6.25%). Rows are in `transformer.waves`.
- **Stronger hinge or margin on top of A4** (B3, B4) did not beat the half-learning-rate arm.
- **Prompt-length stop** did not improve CER and raised the cap-hit rate (table above).
- **Held-out text gap is not a quality metric** for these arms, because the hinge trains it.

Limits: no human reading of the Transformer output was completed. TrOCR errors include recognizer errors, not only generation errors. The reference for real IAM lines scored 0.0625 mean CER (40 lines, local arm64 CPU), which is a floor for this recognizer on this rendering.

## Files

- `src/iamhw/transformer.py`: model, window, loss.
- `src/iamhw/transformer_sampler.py`: sampler, guard, retries.
- `src/iamhw/data.py`: cache, batching, HTML-entity decoding of transcripts.
- `scripts/train_transformer_gpu.py`: training.
- `scripts/eval_phase2_graves.py`, `scripts/eval_sampler_trocr.py`, `scripts/text_scores.py`: panels, TrOCR scoring, CER.
- `tests/test_transformer.py`, `tests/test_sampler.py`: causality, padding, KV-cache equivalence, seed determinism.
- Exact commands: [reproduce.md](../reproduce.md).
