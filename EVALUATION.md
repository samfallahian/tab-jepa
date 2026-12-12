# Synthetic and Imputed Data Evaluation

`tabjepa-evaluate` compares a candidate CSV with real reference data using the
dataset metadata schema. The candidate may be fully synthetic data or the output
of `tabjepa-impute`.

Evaluation is intentionally multi-dimensional. A high marginal-distribution score
does not imply that relationships, predictive usefulness, constraints, or privacy
are acceptable, so the JSON report preserves each result separately.

## Choosing the reference file

Use held-out rows. `tabjepa-train` writes `holdout.csv` alongside the checkpoint
containing exactly the **test** split — rows that training never saw and that model
selection never steered toward — and records all three index sets in the checkpoint
under `split`. Passing the full source CSV as `--real` scores the candidate against
rows the generator was trained on, which inflates univariate and association
fidelity, distorts the real-vs-generated detector, and measures target utility on
memorized data. None of the numbers below are comparable with published baselines
unless the reference is held out.

The command enforces this. It looks for `checkpoint.pt` beside the reference file,
or takes one from `--checkpoint`, and reconstructs the training rows from the
recorded indices. If more than 1% of the reference rows are training rows it exits
with an error naming the correct file; `--allow-training-overlap` overrides. The
tolerance exists because real datasets contain duplicate records — 47 of Adult's
32,561 rows repeat another row exactly, so a clean holdout collides with training on
roughly 0.15% of its rows. An actual training-split reference collides on 100%.

Evaluating against an unrelated real dataset is unaffected: the check looks for rows
that *are* training rows, not for rows that are missing from the holdout.

Where that file is depends on how the model was trained. `tabjepa-train --config
configs/adult.yaml` writes it to the config's `output.directory`
(`artifacts/adult/holdout.csv`, used in the examples here). `scripts/run_benchmarks.sh
--isolate-checkpoints` writes it to
`artifacts/runs/<timestamp>/checkpoints/<dataset>/holdout.csv` alongside that run's
checkpoint, so a benchmark run's reference lives with the run rather than in a shared
directory.

## Synthetic data

```bash
tabjepa-evaluate \
  --real artifacts/adult/holdout.csv \
  --generated outputs/adult-synthetic.csv \
  --metadata metadata/adult.yaml \
  --output outputs/adult-evaluation.json
```

When the metadata declares a `role: target` column, the command automatically runs
a train-on-synthetic/test-on-real utility experiment. Override it or request a
different modeled column with `--target COLUMN`.

## Imputed data

Distribution and utility evaluation only require the real and completed files. To
measure reconstruction specifically at imputed cells, also provide the incomplete
input whose null cells were filled:

```bash
tabjepa-evaluate \
  --real inputs/adult-ground-truth.csv \
  --generated outputs/adult-imputed.csv \
  --incomplete inputs/adult-with-null-cells.csv \
  --metadata metadata/adult.yaml \
  --output outputs/adult-imputation-evaluation.json
```

The three files must contain the same rows in the same order. The imputation section
reports numeric RMSE/MAE, categorical accuracy, and whether any originally observed
cells were altered. Ground truth that is itself null is not scored.

## Report dimensions

### Univariate fidelity

Each numeric column reports:

- the two-sample Kolmogorov-Smirnov statistic;
- Wasserstein-style quantile distance normalized by the real data scale;
- real and candidate mean, standard deviation, median, zero rate, p99, and missing rate;
- `std_ratio` (candidate over real standard deviation) and `outer_bin_mass_ratio`, the
  share of candidate values beyond the real 1/256 and 255/256 quantiles relative to the
  real share. Both read 1.0 when faithful. They exist because the KS statistic lives in
  quantile space and cannot see a tail that is ten times too long: on run 20260917 the
  credit-card table scored 0.964 univariate fidelity with a 12.8x std ratio on V28 and
  2-5x the real mass in the outer bins on almost every numeric column. The benchmark
  summary carries the worst `std_ratio` per dataset for the same reason.

Each categorical, boolean, or ordinal column reports:

- total variation distance;
- Jensen-Shannon distance;
- distinct values, unknown-category rate, and missing rate.

The per-column quality score is 80% distribution similarity and 20% missing-rate
similarity. `univariate_fidelity` is the unweighted mean across modeled columns.

### Multivariate fidelity

The evaluator builds mixed-type association matrices for both datasets:

- absolute Pearson correlation for numeric/numeric pairs;
- bias-corrected Cramér's V for categorical/categorical pairs;
- correlation ratio for categorical/numeric pairs.

`association_fidelity` is one minus the mean absolute difference between the two
matrices. The matrices and their column order are included in the JSON for diagnosis.

**Read association retention instead of `association_fidelity`.** Most cells of the
matrix carry no association in either dataset, so their mean is dominated by cells that
are correctly near zero and cannot move: `association_fidelity` read 0.919 on two Adult
runs whose individual pairs differed substantially. Retention is the mean share of each
pair's real association that the candidate reproduces, over the pairs whose *real*
association exceeds `0.2`, capped at one per pair so overshooting is not rewarded:

```bash
python3 scripts/association_retention.py --real artifacts/<run>/holdout.csv \
  --generated outputs/adult-synthetic.csv --metadata metadata/adult.yaml --bootstrap 60
```

The script shares its measures with the evaluator (they agree to 3e-16) and bootstraps a
band. At 20,000 generated rows, sampling noise is sd 0.5-0.6% and the 95% band is ±1.1%,
so run-to-run retention differences above about 1.1 points are real *sampling* effects —
but see the reproducibility caveat below before attributing them to a change.
`scripts/run_benchmarks.sh` reports retention per dataset in `summary.md`.

Because the threshold and the denominator both come from the real reference, retention is
**biased downward by a small reference**, and the bias is large. Measured on Heart
Disease, whose holdout is 45 rows: that reference declares 48 of 91 column pairs
structured where the full 302-row dataset has 33, so 19 are spurious and nothing can
reproduce them. A *perfect* generator — 20,000 rows resampled from the dataset's own
training split — scores **0.724** retention against it, against 0.954 with a
well-estimated reference. Compare retention only between datasets with comparable
reference sizes; `summary.md` prints a `Ref rows` column for exactly this reason.

### Detection

A cross-validated, regularized logistic classifier attempts to distinguish real rows
from candidate rows after median imputation, scaling, and one-hot encoding. The data
is balanced by sampling the same row count from each source.

- ROC AUC near `0.5` means this detector cannot distinguish the datasets.
- `detection_quality` maps chance performance to `1.0` and perfect separability to
  `0.0`, and is the term that enters `overall_quality`.
- `roc_auc_boosted` is a gradient-boosted classifier fitted on the same folds and
  features. It enters no aggregate and no selection score; it is reported because the
  logistic detector is *linear* and therefore nearly blind to a lost interaction between
  two columns or to an over-long tail. On run 20260918 california_housing read 0.5045 on
  the logistic detector while its strongest correlations retained about 40%; the boosted
  detector read 0.867. Treat the logistic number as the comparable one across model
  versions and the boosted number as the honest one.

This is a useful comparison between model versions, not proof that the distributions
are identical. Use `--max-detection-rows` to control its runtime.

Like retention, detection is biased by a small reference: the classifier is balanced to
`min(real_rows, candidate_rows)` per class, and at 45 rows per class a perfect generator
already scores about 0.53 with a spread of ±0.08 across subsamples. A single detection
AUC on a small holdout carries an error bar wide enough to swamp most model differences.

**`roc_auc` is one draw.** With 20,000 generated rows and a holdout of 1,100-3,300, the
detector sees 6-16% of the generated file, sampled once. Scoring 30 draws per file (runs
`20260923-171525` to `20261212-154708` and the TabSyn outputs) gave a standard deviation
of 0.006-0.016 in AUC on the five benchmark datasets, which is the same amount again in
`overall_quality` at two standard deviations. `--detection-repeats N` (20 in
`scripts/run_benchmarks.sh`) repeats the logistic detector on N draws and writes
`detection.resampled`: `roc_auc_mean`, `roc_auc_sd`, `roc_auc_min`, `roc_auc_max` and a
`quality_score` taken from the mean. The first draw is the headline one, so `roc_auc` is
unchanged. The real rows are the same in every draw, so a difference between two
candidates scored against one holdout is a difference between candidates.

A mean below 0.5 is not a better result than 0.5. A cross-validated detector on two
samples it cannot separate tends to land slightly under 0.5 (the training rows resampled
to 20,000 score 0.489-0.503 on the five holdouts), and `detection_quality` folds the
distance from 0.5 in either direction into the same penalty.

### Downstream utility

The real data is split into train and held-out test partitions. A baseline model is
trained on real training data, a second model is trained on all candidate data, and
both are scored on the same held-out real rows.

- discrete targets use balanced accuracy and macro F1;
- numeric targets use RMSE and R²;
- `relative_score` compares candidate-trained performance with the real-trained
  baseline; values near `1.0` indicate similar utility for this model and split.

One target and one simple model are not enough for a final production decision. Add
domain-specific models and metrics when deployment utility is important.

### Constraints and privacy screening

All metadata bounds, category supports, nullability requirements, and declared row
constraints are checked without repair. The report includes counts and rates for
each violation.

The privacy section reports candidate duplicate rows and exact candidate-to-real
matches. These are screening signals only. A low exact-match rate does not establish
differential privacy or rule out membership inference.

### Aggregate score

`overall_quality` is the simple mean of univariate fidelity, association fidelity,
detection quality, and constraint validity. It is a convenient regression signal,
not a universal acceptance criterion. Review the component metrics and set thresholds
based on the intended use, important subgroups, and risk level.

With `--detection-repeats` above 1 the report also carries `overall_quality_resampled`:
the same four terms with the detection term taken from the mean AUC of the repeated
draws. Compare runs on that one. `overall_quality` stays as it was because every earlier
run and every baseline was reported with it.

## Python API

```python
import pandas as pd

from tabjepa import evaluate_data
from tabjepa.data.metadata import load_metadata

metadata = load_metadata("metadata/adult.yaml")
real = pd.read_csv("data/adults.csv")
synthetic = pd.read_csv("outputs/adult-synthetic.csv")

report = evaluate_data(real, synthetic, metadata.schema, seed=17)
payload = report.to_dict()
print(payload["aggregate"])
```

For stable comparisons between model versions, keep the real holdout, random seed,
row budget, and metadata fixed. Avoid evaluating against rows used to tune acceptance
thresholds, and inspect important subgroups separately when aggregate scores can hide
localized failures.

## How much of a difference is real

Evaluation noise and training noise are separate, and both matter:

- **Sampling noise**, from drawing a finite candidate set: sd 0.5-0.6% on retention at
  20,000 rows, bounded by `scripts/association_retention.py --bootstrap`.
- **Detector draw noise**, from scoring the detector on one subsample of that candidate
  set: sd 0.006-0.016 on `roc_auc`, bounded by `--detection-repeats` (see Detection).
  On Online Shoppers, runs `20261212-021114` and `20261212-154708` differ by 0.028 in
  `overall_quality` and by 0.010 in `overall_quality_resampled`.
- **Training noise**, from a training run that is not bit-reproducible: measured on two
  runs of identical source and configuration at the same seed, association retention
  differed by 0.0 points on `magic_gamma` and `california_housing` (one discrete column
  each, reproduced exactly epoch for epoch), 0.6 on `adult`, 5.6 on `online_shoppers`
  and **9.1** on `bank_marketing` (9-10 discrete columns). Overall quality moved up to
  0.023 and detection AUC up to 0.037 over the same pairs.

The second is the larger effect on categorical-heavy datasets and it is not reduced by
fixing the seed — see the reproducibility section of the README. Before attributing a
change on those datasets to a configuration difference, reproduce it with two or three
`--training-seed` replicates.
