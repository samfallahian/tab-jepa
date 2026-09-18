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

### Detection

A cross-validated, regularized logistic classifier attempts to distinguish real rows
from candidate rows after median imputation, scaling, and one-hot encoding. The data
is balanced by sampling the same row count from each source.

- ROC AUC near `0.5` means this detector cannot distinguish the datasets.
- `detection_quality` maps chance performance to `1.0` and perfect separability to
  `0.0`.

This is a useful comparison between model versions, not proof that the distributions
are identical. Use `--max-detection-rows` to control its runtime.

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
