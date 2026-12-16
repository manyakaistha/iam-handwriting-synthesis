# Online Handwriting Synthesis on IAM-OnDB: LSTM, Transformer and Latent Diffusion Compared Under a Writer-Disjoint Split

## Abstract

We generate online handwriting (pen trajectories) from text on IAM-OnDB and test three model families: a Graves-style LSTM, a pure Transformer, and a latent diffusion transformer. All evaluation uses writers that never appear in training. The final solution is a pure Transformer with a Gaussian-window text context, a text-gap hinge loss, and a sampler that rejects looping samples and retries deterministically. On a disjoint confirmation panel it reaches a TrOCR character error rate (CER) of 0.1363 (95% bootstrap CI over prompts 0.1122 to 0.1614, 160 samples). The LSTM, trained from scratch with a corrected loss, reaches 0.0974 on a smaller panel that was also used to pick its sampling bias. The two protocols differ, so we do not rank them. The diffusion model memorized four training lines and reproduced them from pure noise, but its held-out test used a different, simpler denoiser and failed. The report also documents the engineering defects that decided the outcomes, most of all a loss scale that interacted with the RMSprop epsilon.

## 1. Problem and constraints

**Task.** Given a text line, produce a pen trajectory: a sequence of (dx, dy, pen-up) points that, rendered, reads as that text. The data is IAM-OnDB, which records pen positions, not images.

**Split.** Training and evaluation use disjoint writers (section 3).

**Compute.** Everything ran on free tiers.

- GPU training: Kaggle free tier, 2 NVIDIA T4 GPUs (LSTM, with DDP) or one T4 per Transformer arm.
- Evaluation: CPU only. The recognizer (TrOCR) runs at batch size 1 on one CPU thread, and generation is autoregressive, so a panel of 160 samples takes hours of wall-clock time.
- Quota was limited and expired during the project, so Transformer arms were time-budgeted and the number of arms is small.

**Consequences.** Panels are small (60 to 320 samples), each lineage has one checkpoint, and confidence intervals describe prompt sampling only.

## 2. Approaches at a glance

| Approach | What it is | Status | Document |
| --- | --- | --- | --- |
| Diffusion | InkVAE plus latent DiT from the original notebook | Tested. Memorized four training lines with an oracle length. A simpler denoiser failed on held-out writers. The notebook model was never evaluated on held-out writers. | [models/diffusion.md](models/diffusion.md) |
| LSTM | Upstream Graves three-layer LSTM with Gaussian window, trained from scratch | Works. TrOCR CER 0.0974 on a 60-sample panel (bias chosen on the same panel). | [models/lstm.md](models/lstm.md) |
| Transformer | Pure encoder-decoder with Gaussian-window context and text-gap hinge | Final solution. TrOCR CER 0.1363 on the fresh panel. | [models/transformer.md](models/transformer.md) |
| Reimplementation | `baselines.py` rebuild, `aligned.py` Graves, `EfficientGraves` | (a) and (b) failed their gates. (c) is numerically equivalent to upstream and was used to train the LSTM. | [models/reimplementation.md](models/reimplementation.md) |

## 3. Data and split

**Corpus.** IAM-OnDB text lines: 10,811 lines from 197 writers. We do not redistribute it. Each line has a transcript and a trajectory with columns dx, dy and pen-up.

**Split.** 20 whole writers are held out, chosen by `random.Random(17).sample` over the sorted writer IDs. The remaining 177 writers give 9,730 training lines. The 20 held-out writers give 1,081 validation lines. `build_cache` asserts that no writer appears on both sides.

**Truncation.** Lines longer than 700 points are cut to their first 700 points, and the last point is set to a pen-up. This keeps all 10,811 lines. A line that hit the cap is marked incomplete. Incomplete lines get no stop-head loss and no guided-attention loss, and their synthetic final lift is excluded from the likelihood.

**Normalization.** The archive stores deltas after a corpus normalization. We apply a second z-score using training-writer statistics only. Rendering inverts both transforms.

**Transcripts.** Transcripts are HTML-unescaped when the cache is built (section 6.3). The charset is the set of characters seen in training transcripts plus space, with index 0 reserved for padding and unknown characters.

**Evaluation panels and leakage controls.** All panels use held-out-writer lines only. Lines under 15 characters are not used as prompts.

| Panel | Prompt seed | Prompts | Role | Disjointness |
| --- | --- | --- | --- | --- |
| dev80 | 7 | 80 | Choose checkpoint, bias and sampler options | Excludes every final80 line ID |
| final80 | 41 | 80 | Reported result | Inspected in earlier Transformer waves, so not a clean holdout |
| fresh80 | 73 | 80 | Confirmation after the sampler was frozen | No line ID and no normalized prompt text in common with dev80 or final80 (checked by assertion in `select_fresh_confirmation_prompts`) |
| LSTM panel | 41 | 20 | LSTM result | The same panel picked the bias. No separate dev panel |

All panels draw from the same 20 held-out writers, so they are disjoint by line and text, not by writer. dev80 covers 19 of the 20 writers. This design controls leakage from training to evaluation and from selection to confirmation. It does not make the panels independent samples of writers.

## 4. Evaluation protocol

**Recognizer.** `microsoft/trocr-base-handwritten`, decoding with at most 96 new tokens, batch size 1, CPU. The Kaggle runs pin model revision `eaacaf45`. The Mac runs used the same model name without a recorded revision.

**Rendering.** A fixed renderer turns each trajectory into a line image (`render_strokes_image`). The same renderer scores generated lines and real IAM lines.

**TrOCR character error rate (CER).** In `scripts/text_scores.py`, both strings are lower-cased and whitespace is collapsed. CER is the character Levenshtein distance divided by the reference length. We report the mean and the median over samples. The mean is sensitive to a few failed samples. The median is not.

**Clean stop rate.** The share of samples that ended through the stop rule (the window reached the final character and the pen lifted for the LSTM; the learned stop head near the last character for the Transformer) before the step cap.

**Loop rate.** The share of samples in which the window's argmax stayed on one character for more than 85 consecutive steps (`detect_attention_failures`).

**Cap rate.** The share of samples that hit the step cap of `max(40, 40 * len(prompt))`.

**Bootstrap confidence intervals.** For the Transformer final and fresh panels: 95% percentile intervals from 10,000 resamples of prompts. Intervals over writers are also stored in `results.json`. Paired differences between a sampler-on and a sampler-off run use the same prompts and seeds. The CIs condition on one trained checkpoint and fixed prompts and seeds. The LSTM result has no CI.

**Diagnostics that are not quality metrics.** Held-writer validation NLL (nats per point), and the 80-line teacher-forced audit with its text gap (shuffled-text NLL minus matched-text NLL) and the pen-lift probability at true lifts. The text gap is trained directly by the Transformer hinge, so it is not evidence about those arms.

**Real-line floor.** TrOCR on 40 real held-out IAM lines gives a mean CER of 0.0625 and a median of 0.0549. Generated lines cannot be expected to score below this.

## 5. Model lines, in chronological order

### 5.1 Original notebook (September 2026)

The notebook trained a Transformer with a mixture density head (`HandwritingCloner`), then an InkVAE and a latent DiT. It had no writer-disjoint split and logged only training curves. The Transformer's epoch-20 sample plot is blocky and not legible (see [models/reimplementation.md](models/reimplementation.md)). The DiT variants and their configs are in `notebook.dit_runs`.

### 5.2 Writer-disjoint reimplementation (late November 2026)

The notebook was rebuilt into writer-disjoint pipelines (`baselines.py`: a small Graves model, a causal Transformer and a diffusion denoiser). A paper-faithful Graves model and an aligned Transformer followed (`aligned.py`). Held-out jobs gave no legible line, and the four-line overfit gates for the autoregressive models failed. Details and the three-part split of the word "reimplementation" are in [models/reimplementation.md](models/reimplementation.md).

### 5.3 Diffusion tests (late November 2026)

Two tests, described fully in [models/diffusion.md](models/diffusion.md).

- **Four-line gate.** The notebook LatentDiT at width 96 with 3 blocks, on a frozen InkVAE, trained on 4 lines for 2,400 steps. Samples from pure noise reproduce the target lines legibly, using the true line length. Latent recovery mean squared error was 2.4e-4 to 6.1e-4. This is a memorization pass.
- **Held-out run.** A different, simpler denoiser (`baselines.AttentionModel(diffusion=True)`, width 96) trained for 18,150 steps on the writer-disjoint split. All 18 panel items are illegible and follow the style reference, not the text.

The authors' assessment is that the architecture shows promise, because it can memorize and reproduce handwriting from noise. That is an assessment from the memorization gate. Held-out generalization of the notebook LatentDiT was not tested.

### 5.4 Graves LSTM (late November to early December 2026)

Upstream's `SynthesisNetwork` (three peephole LSTM layers, width 400, 10-component Gaussian window, 20-component mixture), trained from scratch through `EfficientGraves`. An early corpus run failed because of the loss scale (section 6.1). After the fix, Block 1 reached held-writer validation NLL -1.734 nats per point. Block 2 resumed at a lower learning rate with input noise. The winner is the Block 2 best checkpoint at bias 0.5. See [models/lstm.md](models/lstm.md).

### 5.5 Pure Transformer (December 2026)

A pure encoder-decoder Transformer: no LSTM and no copied weights. It started because the goal was an attention-only model, and because the LSTM checkpoint was a reference to beat or match, not a component to reuse. See [models/transformer.md](models/transformer.md) for the architecture and training recipe.

Chronology:

1. **Softmax cross-attention.** The first arms trained to a low NLL but did not use the text on held-out writers. A gate designed to detect this failed.
2. **Wave 1: Gaussian window and hinge.** A Graves-style Gaussian window replaced softmax cross-attention as the text context, and a hinge loss required the real text to beat a length-matched shuffled text by a margin. Arms with the window and hinge wrote held-out lines at a CER between 0.42 and 0.79 (40 prompts, 1 seed, `transformer.waves`).
3. **Wave 2.** Continued training gave `n_h_cont` (hinge 3): mean CER 0.2715 on final80 with one seed.
4. **Wave A.** Four continuations changed the hinge, the margin, or the batch size and learning rate. A4 (batch 32, learning rate 8e-4) reached mean CER 0.1752 on dev80.
5. **Stretch B.** Four continuations of A4. B2 (half the peak learning rate) reached 0.1621 on dev80 and became the checkpoint.
6. **Sampler repair.** With the checkpoint frozen, a repetition guard and two deterministic retries lowered the mean CER on final80 from 0.2110 to 0.1586 (4 seeds) and on fresh80 from 0.1637 to 0.1363 (2 seeds).

## 6. Key engineering fixes

These defects, not architecture choices, decided most results.

### 6.1 Loss reduction against the RMSprop epsilon

The first LSTM training loop averaged the negative log-likelihood per pen point. Upstream sums it over points and divides by the number of lines. Upstream's centered RMSprop puts epsilon (1e-4) inside the square root. A loss smaller by the mean number of points per line put most gradients below the epsilon floor, and the measured step size was 2 to 5% of the nominal step size (`prose_only_numbers`; the figure is from the research log). The model learned slowly and, when run freely, produced waves with no pen lifts.

With only the loss reduction changed, held-writer validation NLL after 100 updates was -0.306 (sum over points divided by lines) against 1.839 (mean per point) on a 256-line subset (`lstm.loss_reduction_ab_clean`). The corrected recipe is `--loss-reduction line`. A separate four-arm run showed that AdamW with the point-mean loss also avoids the trap, because its epsilon is 1e-8 (`lstm.optimizer_batch_ab_4arm`).

### 6.2 The gradient clip

The same loop had a global gradient-norm clip of 10. Upstream does not clip. The corrected loss produces gradient norms far above 10, so the clip would have cancelled the fix. The final recipe keeps a loose safety clip of 10,000. In the controlled A/B, the clip of the point arm was inactive until update 297, so up to that point the two arms differ only in the loss reduction.

### 6.3 HTML entity decoding in transcripts

Transcripts in the source data contain HTML-escaped characters. Left as they are, the model is trained on, prompted with, and scored against escape sequences instead of the characters they stand for. `build_cache` and the held-line selector now call `html.unescape` on every transcript. The effect on CER was not measured separately.

### 6.4 Unseeded prenet dropout in the sampler

The Transformer prenet keeps dropout on at inference by design, so the decoder cannot rely on stroke history alone. The sampler seeded the mixture noise but not this dropout. A sample therefore depended on the global random state, which depended on prompt order and on OCR setup. Runs were not repeatable, and paired comparisons between arms were confounded. The sampler now runs each sample inside `torch.random.fork_rng`, seeded from the sample seed, so both noise streams follow the seed and the caller's random state is preserved. Controlled baseline rows from before the fix are marked inconclusive and excluded from `results.json`. `tests/test_sampler.py` tests seed determinism on a small model whose prenet dropout is off. The real-checkpoint regression test that exposed the bug is not shipped.

### 6.5 Stall and repetition guard, and deterministic retries

Most bad Transformer samples were not slightly wrong text. They were loops: the window stopped advancing and the decoder repeated a stroke pattern until the cap. Without the guard, final80 (4 seeds) had loop rate 13.13% and cap rate 10.63%. The guard stops a sample when the window focus does not advance for more than 85 steps, or when it is stuck for more than 40 steps while the last 24 points repeat a displacement cycle of lag 8, 16 or 32. A rejected sample is redrawn with a derived seed, up to 2 times. Rejection uses only model-side signals (no clean stop, a long stall, the guard) and never the reference text or the OCR output. With both on, loop rate was 0.94% and cap rate 0.00%. A prompt-length stop rule did not help (section 8).

### 6.6 Why the text context is a Gaussian window

Softmax cross-attention to the text collapsed: the decoder reached a good likelihood without using the text for held-out writers. The wave-1 comparison of softmax variants (with a character readout, a larger model, and a regularized readout) against the Gaussian-window arms is the evidence. The window is monotone, local and sharp, as in Graves (2013), and it stays parallel in training because the window centre is a cumulative sum over per-step advances. The hinge adds direct pressure to use the text. Prenet dropout 0.5 was also needed: without it, or with a larger model, the window collapsed in the screening runs. The wave-1 text-gap numbers for the softmax arms are not part of `results.json`, so this report gives no value for them.

### 6.7 Numerical safeguards

Under mixed precision, the window, the recurrent state and the mixture loss run in fp32. The mixture clamps the standard deviation to at least 1e-4 and the correlation to at most 0.995. fp16 training on T4 skips non-finite steps through a GradScaler.

## 7. Results

All numbers come from `results/results.json`. Key names are given so each can be traced (`results/SOURCES.md` lists the files they were built from).

### 7.1 LSTM

![LSTM training](figures/lstm_training.png)

The checkpoint used is Block 2 best (step 6,500, validation NLL -1.716). Block 1 best (step 6,119) had a lower validation NLL (-1.734).

| Checkpoint | Bias | CER mean | CER median | Clean stop | Loop |
| --- | --- | --- | --- | --- | --- |
| Epoch_46 warm start | 0.75 | 0.2044 | 0.1366 | 68.3% | 33.3% |
| Block 1 best | 0.75 | 0.1087 | 0.0976 | 90.0% | 6.7% |
| Block 2 best | 0.75 | 0.1346 | 0.0482 | 81.7% | 18.3% |
| Block 2 last | 1.25 | 0.1086 | 0.0482 | 81.7% | 20.0% |
| Block 2 best | 1.0 | 0.1153 | 0.0572 | 86.7% | 15.0% |
| **Block 2 best (winner)** | **0.5** | **0.0974** | **0.0446** | 91.7% | 11.7% |

Panel: 20 held-out-writer prompts x 3 seeds = 60 samples, local arm64 CPU TrOCR. The bias was chosen on this panel and six checkpoint-bias combinations were tried. No CI. Key: `lstm.phase2_held_writer_eval`.

### 7.2 Transformer

![Transformer progression](figures/transformer_progression.png)

| Panel | Samples | Sampler | CER mean (95% CI over prompts) | CER median | Clean stop | Loop | Cap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| final80, 4 seeds | 320 | guard + 2 retries | 0.1586 (0.1337 to 0.1847) | 0.1111 | 99.06% | 0.94% | 0.00% |
| final80, 4 seeds | 320 | off | 0.2110 (0.1806 to 0.2433) | 0.1379 | 89.38% | 13.13% | 10.63% |
| fresh80, 2 seeds | 160 | guard + 2 retries | 0.1363 (0.1122 to 0.1614) | 0.1111 | 99.38% | 0.63% | 0.00% |
| fresh80, 2 seeds | 160 | off | 0.1637 (0.1342 to 0.1943) | 0.1176 | 93.75% | 8.75% | 6.25% |

Paired change in mean CER from the sampler repair: -0.0524 on final80 (95% CI over prompts -0.0691 to -0.0370) and -0.0274 on fresh80 (-0.0515 to -0.0064). Bias 0.75 on all rows. Keys: `transformer.final80.*`, `transformer.fresh80.*`. Hosts: Kaggle CPU.

Dev-panel arm results and the sampler sweep are in [models/transformer.md](models/transformer.md).

![Transformer sample](figures/samples/transformer-final-04.png)

Sample 04 of the first four final-panel renders (seed 101, bias 0.75). It has the lowest CER of the four (0.031). The others are in [models/transformer.md](models/transformer.md).

### 7.3 Reading the two results side by side

The final-comparison figure shows both. It is a summary of rows from different protocols, not a ranking.

![Final comparison](figures/final_comparison.png)

| | LSTM winner | Transformer final |
| --- | --- | --- |
| Samples | 60 (20 prompts x 3 seeds) | 320 (final80, 80 x 4) and 160 (fresh80, 80 x 2) |
| Bias and options chosen on | the evaluation panel itself | a separate dev panel (dev80) |
| Combinations tried before reporting | 6 checkpoint-bias rows | 10 sampler-bias rows on dev, 16 arm-bias cells for the checkpoint |
| Confirmation panel | none | fresh80 |
| TrOCR host | local arm64 CPU | Kaggle CPU |
| Confidence interval | none | 95% bootstrap over prompts |
| Prompts | prompt seed 41, 20 prompts | prompt seed 41, 80 prompts (final80) and seed 73 (fresh80). The LSTM and final80 panels share a seed and probably overlap |
| Sampler repair | none | guard and 2 retries |

On the numbers alone, the LSTM winner (0.0974) is lower than the Transformer's (0.1363 and 0.1586). Because the LSTM figure is selected on its own small panel, comes from a different host, has no interval, and covers a smaller prompt set, it does not support the claim that the LSTM is better. Likewise, the Transformer's interval does not support the claim that it matches the LSTM. A same-panel, same-host evaluation of the LSTM was not run.

### 7.4 Diffusion

Four-line gate: 12 of 12 oracle checks passed, and latent recovery mean squared error was 2.4e-4 to 6.1e-4. Held-out run: 18 of 18 panel items illegible. Keys: `diffusion.four_line_gate`, `diffusion.holdout`. No CER was computed.

## 8. Negative findings

- **Aligned Graves and aligned Transformer (`aligned.py`)** failed the four-line overfit gate. So did the small models in `baselines.py` on held-out writers.
- **Softmax cross-attention** did not use the text. The Gaussian window and hinge were needed.
- **Lower validation NLL did not predict lower CER** in the Transformer lineage (validation NLL -1.551 and CER 0.4130 against -1.484 and 0.2715, `transformer.waves`). The Epoch_46 warm start had the lowest LSTM validation NLL and the worst free-running CER of the six LSTM rows.
- **Stretch-B variants (B1, B3, B4)** did not beat the half-learning-rate arm. B2's gain over A4 is within noise on dev (B2 minus A4 on final80 is -0.0304 with a 95% CI over prompts of -0.0655 to 0.0041).
- **Prompt-length stop** did not lower CER (0.1630 against 0.1621 without it, bias 0.75, dev80) and raised the cap rate from 3.12% to 11.25%.
- **The text gap** became uninformative for Transformer arms after the hinge, because the hinge trains it.
- **Held-out diffusion** with the simpler denoiser copied the style reference. A 4-line memorization pass did not transfer.
- **Early LSTM corpus run** with the point-mean loss and clip 10 produced waves (section 6.1).

## 9. Limitations

- **One checkpoint per lineage.** All CIs ignore retraining variance.
- **The same 20 writers** serve every panel. Generalization to writers is estimated on 20 people.
- **final80 is not a clean holdout.** Earlier waves selected arm and bias on those prompts (wave-2 prompts equal the final80 panel). fresh80 is the clean confirmation, after the sampler was frozen.
- **Selection effects.** The best dev value in each sweep is optimistic. The LSTM figure carries the largest effect, because its bias was chosen on its evaluation panel.
- **A recognizer is a proxy.** TrOCR CER measures legibility to one recognizer. It does not measure naturalness or style fidelity, and every CER includes the recognizer's own errors. The recognizer's floor on real lines is 0.0625.
- **No completed human evaluation.** No human reading was finished for either model.
- **No style control was evaluated.** The final models are conditioned on text only. The LSTM page generator and the Transformer sampler accept a primer line, but no primed output was scored.
- **Hosts differ.** LSTM numbers come from a local arm64 CPU. Later Transformer numbers come from Kaggle CPU, and the Transformer's early dev numbers from a Mac. Float drift moves a few samples.
- **Diffusion.** The gate used 4 lines and the true line length. No length model exists for diffusion. The notebook DiT was never trained or evaluated on a writer-disjoint split.
- **Missing pieces.** Weights are not distributed. The bootstrap-CI script, the diffusion driver notebooks and the held-out diffusion launch script are not in the repository (see [reproduce.md](reproduce.md)). `scripts/ab_loss_reduction.py` imports a module that is not shipped. Some figures (the clean loss-reduction A/B) are transcribed from a research log because the raw logs were not kept.
- **The LSTM was not given the sampler repair** and was not run on dev80, final80 or fresh80.

## 10. Licensing and credit

- **IAM-OnDB.** The data is distributed by the IAM research group under its own license, for research use after registration. It is not included here, and neither are caches derived from it. Obtain it yourself and follow its current terms. Cite the IAM-OnDB paper (Liwicki and Bunke, 2005) when you use it.
- **Upstream LSTM toolkit.** `pytorch-handwriting-synthesis-toolkit` by Evgenii Dolotov (X-rayLaser), MIT license, copyright 2021, commit `899e943`. The LSTM model class, the custom RMSprop optimizer, and the pretrained `Epoch_46` checkpoint used as a control come from it. This repository does not vendor its code. `EfficientGraves` wraps it, and the winning LSTM was trained from scratch by us.
- **Graves (2013).** "Generating Sequences With Recurrent Neural Networks" is the source of the architecture, the Gaussian window, and the bias sampling.
- **TrOCR.** `microsoft/trocr-base-handwritten` is used as a scorer. See its model card for its license.
- **This repository.** MIT license (`LICENSE`).

## 11. Reproduction

See [reproduce.md](reproduce.md) for the commands per result, the hardware, and the gaps. The short version: build the cache from your own IAM-OnDB copy, train the Transformer with `scripts/train_transformer_gpu.py`, and evaluate with `scripts/eval_phase2_graves.py --transformer-checkpoint ... --transformer-repetition-guard --transformer-reject-retries 2`. Weights are not distributed.
