# Training seeds 123 and 42: preserve the recipe, isolate the remaining gap

Sources: `artifacts/runs/20260914-184741` (training seed 123) and
`artifacts/runs/20260915-013138` (training seed 42). Both use sampling/evaluation
seed 17 and split/validation seed 17. The seven saved YAML files are byte-identical
between runs, and all seven evaluation reference association matrices match exactly.
This is a training-randomness comparison on one fixed data split, not a test across
independent splits. Two seeds do not establish statistical significance.

## Held-out results

Values are seed 123 / seed 42. Retention is the existing strong-pair metric.

| Dataset | Overall | Strong-pair retention | Relative utility |
|---|---:|---:|---:|
| Adult | .9539 / .9693 | 71.6% / 70.5% | .9694 / .9655 |
| California Housing | .9624 / .9555 | 70.9% / 69.7% | .8953 / .8862 |
| Bank Marketing | .9441 / .9563 | 41.5% / 39.5% | .9808 / .9936 |
| Heart Disease | .9066 / .8556 | 26.1% / 38.2% | 1.1000 / 1.1000 |
| Online Shoppers | .9462 / .9631 | 40.8% / 42.9% | 1.0235 / 1.0221 |
| MAGIC | .9710 / .9581 | 87.4% / 85.2% | .9937 / 1.0025 |
| Credit Card Fraud | .9453 / .9439 | 19.4% / 22.2% | 1.0907 / 1.0189 |

All constraint-validity scores are 1.0. These establish success on the configured
checks, not every possible domain constraint. Overall averages marginal fidelity,
whole-matrix associations, detection, and constraints; utility is separate. Neither
overall nor whole-matrix associations adequately describes rare-class fidelity.

Compared with the preceding two runs, MAGIC and Fraud's overall and retention
ranges both improve; Adult/Housing/Bank/Shoppers retain roughly the same structural
limitations. Several overall gains track detection improvements. The earlier runs
were not a controlled training-seed ablation, so do not attribute the full change
causally to EMA.

## Learning and checkpoint selection

| Dataset | Representation best epoch 123 / 42 | Flow quality winner 123 / 42 | Flow loss best epoch 123 / 42 |
|---|---|---|---|
| Adult | 34 / 10 | 210 EMA / 190 EMA | 240 / 238 |
| Housing | 58 / 40 | 232 EMA / 162 EMA | 224 / 154 |
| Bank | 37 / 57 | 180 EMA / 180 EMA | 239 / 237 |
| Heart | 59 / 59 | 130 raw / 230 raw | 202 / 230 |
| Shoppers | 28 / 31 | 236 EMA / 190 EMA | 228 / 240 |
| MAGIC | 57 / 58 | 240 raw / 220 EMA | 240 / 240 |
| Fraud | 57 / 55 | 220 EMA / 100 EMA | 238 / 107 |

The model is learning. The first flow selection loss is 3.95–4.63; the final loss
is .748–.946 on six datasets and 1.905–2.012 on Heart. Quality-selected epochs differ
from loss-selected epochs in 12/14 cases. Simply training longer or always taking
the last/minimum-MSE checkpoint is not supported by these results. Fraud seed 42
stops at epoch 115 while seed 123 reaches 240; keep validation selection rather
than hard-coding one winner's epoch.

EMA wins 11/14 validation comparisons. Preserve `flow_ema_decay: 0.99` and the raw
fallback: both Heart runs and one MAGIC run select raw. This is evidence that the
selection mechanism is useful, not a paired held-out demonstration of EMA's gain;
there are no full raw-counterpart evaluation reports for those same trained models.

## Where improvement is needed

The logged oracle diagnostic decodes real target-encoder embeddings on validation
rows. It is a reconstruction diagnostic, not a generation score or a proven upper
bound. Its reference differs from the final held-out table, so gaps are directional.

| Dataset | Oracle retention 123 / 42 | Repeated weakness in held-out generation |
|---|---:|---|
| Adult | 96.1% / 93.5% | education-num/occupation; race/native-country |
| Housing | 95.3% / 90.5% | total_rooms/population: .875 real, .366/.368 generated |
| Bank | 90.4% / 92.3% | age/job: .601 real, .165/.191 generated; day/month also weak |
| Heart | 81.9% / 83.2% | oldpeak/target: .719 real, .089/.187 generated |
| Shoppers | 84.0% / 84.4% | ProductRelated/duration: .769 real, .287/.299 generated |
| MAGIC | 95.7% / 93.3% | width/size: .736 real, .580/.597 generated |
| Fraud | 58.5% / 41.6% | V7/Amount: .429 real, .049/.094 generated |

**Bank and Shoppers are the clearest next targets.** Good marginal distributions
coexist with weak dependencies under both seeds. Their oracle scores suggest
considerable information survives the encoder/decoder on real embeddings. First
isolate whether the loss occurs in generated latent structure, stochastic decoding,
or refinement. These results alone do not justify replacing the encoder everywhere.
Housing has the same flow-to-joint-structure problem, especially coupled count columns.

**Fraud still has two problems.** It generates 45/48 positives in 50,000 rows
(.090%/.096%), versus 55 in 28,480 held-out rows (.1931%). The generated-to-reference
prevalence ratio is .466/.497. Its low and seed-sensitive oracle retention also
implicates representation/reconstruction, not only flow sampling. Balanced utility
can conceal this: minority precision is .084/.355, recall .929/.786, and F1 .154/.489.
Only 14 positive utility test examples support these scores. The higher balanced
accuracy of seed 123 does not mean it is the better fraud detector.

**Heart needs a better uncertainty estimate before tuning.** Its holdout has only
45 rows, and utility tests on 12 rows. Detection AUC changes .461 to .663 while
retention moves in the opposite direction. Generating 20,000 rows also gives its
synthetic-trained utility model a large sample-size advantage. Do not select global
hyperparameters from this dataset's overall or utility score.

## Preserve and improve

Keep the seven standard configs as the baseline: normalized residual flow, Heun
128 steps, two refinement rounds, clean reconstruction .25, shared decoder heads,
independent transformer initialization, representation/flow budgets 60/240, no joint
stage, quality checks every 10 epochs, and EMA .99 with raw fallback. No architecture,
training objective, or hyperparameter has been changed in this review. The exact
source configs are already preserved under each run's `configs/`; CLI training seeds
are recorded separately in the manifests/logs. Do not pick a different seed per
dataset using these held-out results and call the resulting table a controlled run.

The evaluator now exposes `utility.target_prevalence` with real/generated rates and
their ratio per classification target label. This makes a rare-class shortfall
visible despite a near-perfect absolute marginal score. Diagnostics survive a
one-class generated table; a class absent from the real reference has a null ratio.
These are descriptive metrics, not a new checkpoint-selection objective. Historical
JSON reports and existing aggregate/utility scores are unchanged.

Next experiment, on the training machine with these exact selected checkpoints:

1. Freeze the model and compare refinement rounds 0, 1, and 2, holding the sampling
   seed and row count fixed, first on Bank and Shoppers. Use validation data to choose
   the setting; retain the existing test split for reporting. This tests whether
   iterative resampling loses dependencies without another training run.
2. If that does not recover structure, compare oracle and generated-latent decoding
   under matched decoder settings. A deterministic numeric-decoding diagnostic can
   identify added decoder noise, but should not be promoted simply because it raises
   correlations: variance, tails and marginal fidelity must also survive.
3. Only then trial a joint decoder or a class-conditional/rare-row training change
   on the affected datasets. For Fraud, preserve the natural class prior in evaluation
   and judge prevalence, precision/recall/F1, and meaningful associations together.

Do not retune using the held-out table repeatedly. Keep seeds 123 and 42 as paired
replicates for the next validation ablation, and verify an accepted change on an
additional untouched training seed/split before claiming broad improvement.

## Checkpoint preservation limitation

The seven `artifacts/<dataset>/checkpoint.pt` files currently in this workspace are
older configurations, all seed 17 and without flow EMA; they are not these runs'
selected models. The new run directories contain configs, logs, samples and reports,
but no checkpoints. Running postprocess locally would therefore evaluate a different
model. Preserve the selected weights on the training machine before starting another
training run; the runner currently overwrites each config's shared output directory.
Copy the checkpoint and its holdout together into a dataset-specific directory under
the appropriate run. Seed 123 weights cannot be recovered from synthetic CSVs if
seed 42 has already overwritten them. This review does not claim to have archived
weights that are unavailable here.

## Verification

All 125 tests pass, including the new unequal-size prevalence calculation and
collapsed/absent-class cases. Changed-file Ruff and `git diff --check` pass. All seven
current standard configs match the reviewed run snapshots after YAML parsing. No
full training or generation experiment was run against the older local checkpoints.
