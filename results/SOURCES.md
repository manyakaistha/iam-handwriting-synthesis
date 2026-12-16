# Result sources

`results.json` is assembled from machine-written JSON, TSV and notebook output files. Each entry carries a `source` field relative to one of these roots:

| Root | Meaning |
| --- | --- |
| `PRIV` | Private results tree for the Dec 1-5 2026 runs (`experiments.tsv`, `diagnostics/`, `runs/`). |
| `SAMPLER` | Private results tree for the Dec 6 2026 sampler repair (`runs/tf-sampler-20261206/`). |
| `DEV` | Development code tree; used only for one prose claim. |
| `NB` | Original Sep 2026 notebook (`cells/NN/outputs.json`, `source.py`). |
| `DIFFUSION_AUDIT` | Downloaded output directories of the two diffusion gate runs. |
| `REPO` | This repository. |

Entries with `"source_kind": "prose"` come from markdown prose, not from a result file. There is one (the 2-5% step-size claim).

TrOCR is `microsoft/trocr-base-handwritten`. CER is the normalized character error rate (`cer_norm`). All CIs are 95% bootstrap intervals with 10,000 resamples over prompts (writer-level intervals are also stored).

| results key | Source file | Producing command | n | Limiter |
| --- | --- | --- | --- | --- |
| `lstm.audit80.*` | `PRIV:diagnostics/phase01-reference-fit-80-*`, `phase1b-warmstart-audit-80-*`, `phase1b-b1-best-audit-80-*`, `phase1b-b2-best-audit-80-*` (`summary.json`, key `fit.all`) | `scripts/audit_reference_fit.py` (command line not recorded in the JSON) | 80 lines (40 train-writer, 40 held-writer) | Teacher-forced NLL, not generation quality. `held_writers_only` is stored alongside. |
| `lstm.training.block1/block2/warmstart_epoch46` | `PRIV:runs/job-phase1b-block*/output/*/val_history.json` | `train_graves_ddp.py` (2 GPUs, from `config.json`) | 1,081 held-writer validation lines (20 writers) | Validation every 500 steps. Block 2 history repeats the Block 1 prefix. |
| `lstm.phase2_held_writer_eval` | `PRIV:diagnostics/phase2-*/summary.json` (`eval_summary`) | `scripts/eval_phase2_graves.py` | 60 samples (20 prompts x 3 seeds) | Bias picked on the same panel; no CI; local arm64 CPU TrOCR. |
| `lstm.trocr_baselines` | `PRIV:diagnostics/phase01-epoch46-trocr-20261201201237/summary.json` | `scripts/eval_phase2_graves.py` precursor (not recorded) | 40 real lines, 30 Epoch_46 samples | Epoch_46 bias 1.0 comes from `experiments.tsv`, not the JSON. |
| `lstm.loss_reduction_ab_clean` | `DEV:research/autoregressive-handwriting-plan.md` (section 4, CPU A/B) | `scripts/ab_loss_reduction.py --arm point` / `--arm line` | 256 train lines, 32 validation lines, 1 seed per arm | Only the loss reduction differs (RMSprop, batch 16, seed 17). Raw logs not retained; values from the research log. |
| `lstm.optimizer_batch_ab_4arm` | `PRIV:diagnostics/phase04-ab-*/rows.json`, `summary.json`, `config.json` | `scripts/ab_loss_reduction.py` | 256 train lines, 32 validation lines, 1 seed per arm | Arms differ in loss reduction and optimizer. 6,400 seen lines. Eval every 50 (batch 16) or 25 (batch 64) updates. |
| `transformer.waves` | `PRIV:diagnostics/eval-w1*`, `eval-w2k-*`, `eval-w2m-*` (`summary.json`); NLL and text gap from `PRIV:experiments.tsv` | `scripts/eval_phase2_graves.py` | 40 prompts x 1 seed (wave 1), 80 prompts x 1 seed (wave 2) | Wave 2 prompts equal the final80 panel (checked line by line), so arm and bias were selected on it. No CI. |
| `transformer.wave_a_dev` | `PRIV:runs/tf-waveA-20261205T010907Z/dev-comparison-full.json` | `eval_phase2_graves.py ... --dev-only` (stored in the file) | 160 samples per row (80 dev prompts x 2 seeds) | local arm64 CPU TrOCR; bias grid 0.25-1.0; no CI. |
| `transformer.stretch_b_dev` | `PRIV:runs/tf-stretchB-20261205T040146Z/kaggle-eval/dev-{k,m}-collected/output/evals/*/bias_sweep.json` | Kaggle eval kernels (`eval_main.py`) | 160 samples per row | Kaggle CPU; arms split across two accounts, A4 run on both (identical values). No CI. |
| `transformer.sampler_dev_sweep` | `SAMPLER:runs/tf-sampler-20261206/dev-stats.json`, `selection.json` | `experiments/eval_phase2_graves.py` flags in each entry's `evidence.command`, scored by `score_sampler_rows.py` | 160 samples per row | Dev panel (seed 7); 10 sampler/bias combinations tried, so the best dev value is optimistically biased. |
| `transformer.final80` | `SAMPLER:runs/tf-sampler-20261206/final-stats.json`, `confirm-final80-s4-stats.json`, `confirm-final80-s4-off-stats.json` | `score_sampler_rows.py <rows.json> <out> --baseline <off rows.json>` | 160 (s2) or 320 (s4) samples; 80 prompts, 20 writers | Final panel was inspected in earlier waves. CIs condition on one checkpoint and fixed prompts and seeds. |
| `transformer.fresh80` | `SAMPLER:runs/tf-sampler-20261206/confirm-fresh80-s2-stats.json`, `confirm-fresh80-s2-off-stats.json` | same scorer | 160 samples; 80 prompts, 20 writers | Disjoint from dev80 and final80; no retraining or selection uncertainty in the CI. |
| `diffusion.four_line_gate` | `DIFFUSION_AUDIT:four/audit/diagnostics.json`, `config.json`, `status.json` | `scripts/diffusion_audit.py` | 4 training lines, 12 oracle checks, 12 recovery MSEs | Memorization gate with oracle length; not a held-out result. The optimizer learning rate (5e-4) is from code; the `config.json` value (2e-4) is stale. |
| `diffusion.holdout` | `DIFFUSION_AUDIT:hold/audit/config.json`, `status.json`, `panel.json` | held-out diffusion job (command not recorded in the output files) | 18 panel items, 20 validation writers | Quality is a visual judgment (all panels illegible); no CER computed. |
| `notebook.latent_scale` | `NB:cells/07/outputs.json`, `cells/10/outputs.json` | notebook cells 07 and 10 | full training set encode | Printed output; single run. |
| `notebook.dit_runs` | `NB:cells/{08,09,11,12,14}/source.py` (`CONFIG` block) | n/a | n/a | Config read from source; the notebook logs no held-out evaluation. |

## Known mismatches between sources

- `PRIV:experiments.tsv` (row `tf-stretchB-B2-final80-s2-b075-kaggle-CER`) quotes the B2 final80 sampler-off CI as 0.159-0.227. The scorer JSON gives 0.1600-0.2283 (`transformer.prose_check`). The JSON value is used.
- `experiments.tsv` describes the `tf-w1m-h` bias-sweep re-eval as 80 prompts at bias 0.75. Its `summary.json` records 40 prompts. The JSON value is used.
- Wave A A4 dev CER is 0.1752 on a local arm64 CPU and 0.1759 on Kaggle CPU (154 of 160 samples identical; the rest differ by float drift).
- The earlier controlled-baseline rows in `experiments.tsv` that predate the prenet-seed fix are marked INCONCLUSIVE there and are not included.
