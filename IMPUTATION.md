# Imputation and conditional requests

Use `tabjepa-sample` for fixed conditions. Use `tabjepa-impute` when the blanks in a request are values to fill. Both commands accept a matching checkpoint and the same optional `--source-csv` and `--metadata` overrides for relocated inputs.

## Complete a CSV

Use a completed run that includes Adult.

```bash
RUN=$(cd artifacts/runs/latest && pwd -P)
mkdir -p artifacts/requests
printf 'age,workclass,hours-per-week\n39,Private,\n,Private,40\n' > artifacts/requests/partial-adult.csv
.venv/bin/tabjepa-impute --checkpoint "$RUN/adult/checkpoint.pt" \
  --input artifacts/requests/partial-adult.csv --output artifacts/requests/adult-imputed.csv \
  --completions-per-row 20 --uncertainty-output artifacts/requests/adult-uncertainty.csv
```

All omitted columns and null cells are targets by default. Input CSVs use modeled column names. Use `--na-value` for additional missing tokens. `--observed-null-columns occupation` preserves an absence in that nullable column. Supply `--source-id-column source_position` when the rows come from the original data and that extra column contains their zero-based positions in the loaded CSV. A matching training donor is then excluded for each row. Holdout row numbers and arbitrary DataFrame indices do not identify original donors.

Single completion preserves input order. Multiple completions include `source_row` and `completion`. Each draw fills a whole row sequentially so later draws within that row can use earlier filled fields. The uncertainty CSV reports missing rate and distinct values. For observed draws it includes mean, standard deviation and quantiles for numeric values, or mode and estimated probabilities for categorical values. Dates use days since 1970-01-01 in summaries. With few neighbors or draws the apparent uncertainty can be too small.

## Keep selected nulls and hide known values

```python
import pandas as pd
from tabjepa import load_matcher, complete_rows

matcher = load_matcher("artifacts/runs/latest/adult/checkpoint.pt")
partial = pd.DataFrame(
    {"workclass": ["Never-worked", "Private"], "occupation": [None, "Sales"]},
    index=[41, 73],
)
targets = pd.DataFrame({"occupation": [False, True]}, index=partial.index)
draws = complete_rows(matcher, partial, targets=targets, completions_per_row=20, seed=17)
print(draws.samples.loc[41])
print(draws.uncertainty)
```

With an explicit Boolean mask, `True` hides a cell before encoding. `False` preserves it, even if it is a natural null. Keep mask rows in input order. Omitted input columns are always filled. Omitted mask columns for supplied fields stay fixed. `impute` returns a single completed DataFrame with the original index and a generation report.

The matcher prefers eligible observed values. A structural absence may be the only feasible result. Contradictions, unsupported companion values and an exhausted retry budget produce errors. For imputation, exact matches to training rows are counted and retained. Rejecting them could systematically remove correct answers.

## Check recovery on held-out rows

```bash
.venv/bin/python scripts/evaluate_imputation.py --run "$RUN" --datasets adult
.venv/bin/python scripts/evaluate_imputation.py --run "$RUN" --datasets adult \
  --column hours-per-week --max-rows 100 --completions 50
```

The default hides the outcome on up to 100 randomly selected test rows with known labels and makes 20 draws per row. The script verifies the test split and locks existing nulls in other columns. It writes truth, incomplete rows, mask, samples, generation report, uncertainty and `metrics.json` under `artifacts/imputation/<timestamp>/<dataset>/`. The saved `source_row` is the row number in the test CSV.

Numeric scores include mean absolute error of the draw mean, empirical coverage and width of the 5th to 95th percentile interval. Categorical scores include mode accuracy, mean probability assigned to the true class and multiclass Brier score. Check `scored` and `missing_draw_rate` alongside them. Rows with no observed draws have no point score. This measures recovery under one specified mask. Real missingness can follow a different process, and deterministic companions can make a hidden field trivial to recover.
