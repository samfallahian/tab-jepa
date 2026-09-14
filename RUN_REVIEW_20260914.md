# Two-run review and flow stability changes

Sources: `artifacts/runs/20260913-203024` and `20260914-012658`.

| Dataset | Overall, run 1 / run 2 | Retention, run 1 / run 2 | Main concern |
|---|---|---|---|
| Adult | .9439 / .9114 | 76.1% / 70.4% | Detection and training/selection instability |
| Housing | .9318 / .9390 | 71.5% / 70.9% | Coupled count columns remain weak |
| Bank Marketing | .9535 / .9310 | 44.1% / 42.2% | Joint structure despite good marginals |
| Heart Disease | .8300 / .8913 | 34.4% / 34.5% | Weak structure; only 45 held-out rows |
| Online Shoppers | .9290 / .9485 | 41.1% / 43.5% | Weak joint structure in both runs |
| MAGIC | .9437 / .9470 | 84.8% / 82.9% | Lost the earlier .9764 overall result |
| Credit Card Fraud | .9095 / .9108 | 8.6% / 18.8% | Minority-class undergeneration and poor structure |

Whole-matrix association scores obscure weak meaningful pairs, particularly Fraud's
.974/.978 score alongside 8.6%/18.8% retention. Fraud generated only 30 and 8 positive
rows out of 50,000 (0.060% and 0.016%), against roughly 0.172% in the full source
dataset. A nearly perfect Class marginal score does not establish minority fidelity.
Relative utility fell .969 -> .692; its real-trained comparator also changes when
the evaluation seed changes. The new per-class counts/recalls will make this visible.

Heart Disease's unchanged ~34% retention is consistently poor, while its detection
AUC .692 -> .569 swings on a 45-row holdout. The apparent overall improvement is not
strong evidence of a better generator. Bank and Shoppers also repeatedly fail to
preserve associations even though their marginals score well.

## These are not a controlled training-seed comparison

The run manifests record sampling/evaluation seeds 17 and 123. The previous runner's
`--seed` did not reach training. Housing, Heart Disease, and MAGIC have identical
representation and flow selection-score histories across both runs. Their output
metric differences therefore cannot be treated as evidence from distinct controlled
training seeds. Histories differ for the other datasets, but the old artifacts lack
complete training-seed/config provenance, so their cause is not established here.

The earlier MAGIC .9764 result used fresh flow-only initialization. These new runs
train representation and flow end to end in stages. Those execution paths consume
randomness differently even with the same numeric seed; the earlier gain has not
been established as robust across flow initializations.

## Implemented changes

1. **Explicit training seeds.** `--training-seed` now reaches the training CLI and
   overrides `training.seed`. The top-level config `seed` continues to control the
   train/validation/test split and fixed validation draws. `--seed` on the runner
   remains sampling/evaluation only for compatibility. Training logs print both
   seeds, `run.env` records the override, and each run saves its source YAML files
   in `configs/`. Command-line overrides remain visible in run logs.
2. **Raw-versus-averaged flow selection.** All standard and smoke configs set
   `training.flow_ema_decay: 0.99`. A separate, non-trainable copy exponentially
   averages flow weights after optimizer steps. Calibration buffers are copied,
   not averaged. At each existing quality-check interval, both raw and averaged
   flows use the same validation reference and sampling seed. The best candidate
   across epochs and variants is restored. The raw optimizer and its loss-based
   stopping rule remain unchanged. Final logs include `variant=raw` or `variant=ema`.
   A saved checkpoint contains ordinary selected flow weights; sampling needs no
   new architecture. Set decay to 0 to disable the averaging comparison.
3. **Minority-class visibility.** Classification utility reports now include real
   and generated target counts, test support per class, synthetic-trained precision,
   recall/F1, and real-trained recall. Existing aggregate scores are unchanged.

Averaging is a targeted stability experiment, not an established fix for all seven
datasets. Keeping the raw candidate prevents blindly replacing it, but validation
selection is not a guarantee of a held-out win. Comparing two candidates adds a
second sampling diagnostic at quality-check epochs and one copy of the flow on the
device; it does not double optimizer training. The fraud representation's oracle
retention was only ~50%/~46%, so flow stabilization alone will not address all its
minority-class problems. A later class-conditional/rare-row training experiment
should be isolated and judged using these new diagnostics. No class balancing or
synthetic class-prior correction was silently added.

## Next controlled run

Keep the split and evaluation seeds fixed while changing training randomness:

```bash
scripts/run_benchmarks.sh --training-seed 123 --seed 17 --fail-fast
```

For the second training replicate, use `--training-seed 456 --seed 17` with the same
config split seed. Run directories preserve synthetic data/reports separately;
model checkpoints still use each config's output directory. Copy a checkpoint or
use distinct output directories if retaining every replicate's model is required.
Do not use `--skip-existing` for a fresh training-seed experiment.

All seven datasets remain selected by default; no config suffix is needed. For a
short preflight use `--smoke --training-seed 123 --seed 17 --fail-fast`.

## Verification

124 tests pass, including exact averaging math/buffer preservation, raw and EMA
winner restoration, optimizer attachment to raw parameters, training-seed CLI
routing, saved config provenance, and per-class diagnostics. All seven smoke configs
completed training, reload, and generation. A second MAGIC smoke training seed
produced different weights with identical saved split indices. Both raw and EMA
variants won in smoke checks. Shell syntax, changed-file Ruff and diff checks pass.
No full-size improvement is claimed from these smoke runs; the new full experiment
must still establish the effect on held-out metrics and minority-class utility.
