# Imputation test datasets

`scripts/make_imputation_datasets.py` builds partially observed ("fraction") copies of
every benchmark dataset, for testing `tabjepa-impute`. It blanks a known fraction of
cells and keeps the ground truth, so imputation accuracy can be scored per cell.

```bash
python scripts/make_imputation_datasets.py                       # all datasets, rates 10/20/30/50%
python scripts/make_imputation_datasets.py --datasets heart_disease --rates 0.2
python scripts/make_imputation_datasets.py --datasets creditcard_fraud --max-rows 20000
```

Datasets are discovered from `configs/*.yaml` (skipping `-smoke`), so a new dataset is
picked up as soon as it has a config. Nothing is hardcoded per dataset.

## Output

Written to `data/imputation/<name>/`, one truth file per dataset and two files per rate:

| file | role |
|---|---|
| `<name>_complete.csv` | canonical complete frame — the ground truth |
| `<name>_mcar<NN>_masked.csv` | the input for `tabjepa-impute --input` |
| `<name>_mcar<NN>_mask.csv` | `1` where a cell was artificially removed |

`data/imputation/manifest.json` records seed, rates, cell counts, and column lists for
every run. Note that `data/` is gitignored, so these are regenerated rather than
committed.

## Null tags per dataset

The masked token is `__NA__` for every dataset, so **`--na-value '__NA__'` is always
required**. `--observed-null-columns` differs per dataset and matters more:

| dataset | rows | source | maskable | `--observed-null-columns` |
|---|---:|---|---:|---|
| `adult` | 3,256 | holdout | 12 of 15 | `workclass,occupation,native-country` |
| `bank_marketing` | 11,162 | full | 12 of 17 | `job,education,contact,pdays,poutcome` |
| `california_housing` | 20,640 | full | 9 of 10 | `total_bedrooms` |
| `creditcard_fraud` | 20,000 | subsampled | 30 of 30 | — omit the flag |
| `heart_disease` | 302 | full | 12 of 14 | `thal,ca` |
| `magic_gamma` | 19,020 | full | 11 of 11 | — omit the flag |
| `online_shoppers` | 12,330 | full | 18 of 18 | — omit the flag |

Full example:

```bash
tabjepa-impute --checkpoint artifacts/adult/checkpoint.pt \
  --input data/imputation/adult/adult_mcar20_masked.csv \
  --output outputs/adult-imputed.csv \
  --na-value '__NA__' \
  --observed-null-columns 'workclass,occupation,native-country'
```

Omitting `--observed-null-columns` is not a small mistake. Those columns carry nulls
that were already in the source, and a null there is a statement about the world, not a
gap. Without the flag the model is asked to invent a value for every one of them,
destroying the information instead of conditioning on it.

`--source auto` prefers `artifacts/<name>/holdout.csv` and falls back to the full CSV,
because imputing training rows measures memorisation rather than imputation. That default
path is the one plain `tabjepa-train` writes; the benchmark runner with
`--isolate-checkpoints` writes holdouts to
`artifacts/runs/<timestamp>/checkpoints/<name>/holdout.csv` instead, which `auto` will not
find. After a benchmark run, either point `--source` at the run's holdout or accept the
full-CSV fallback and read the results knowing training rows are included. The `rows` and
`source` columns above describe a generation made with `auto` when only `adult` had been
trained into its config's own directory.

## What the pre-existing nulls mean

These are the columns `--observed-null-columns` refers to — the nulls the *source* data
already had, before any masking:

| dataset | column | source sentinel | `missing_semantics` | nulls |
|---|---|---|---|---:|
| `adult` | `workclass` | `?` | `not_collected` | 167 |
| `adult` | `occupation` | `?` | `not_collected` | 168 |
| `adult` | `native-country` | `?` | `not_collected` | 54 |
| `bank_marketing` | `job` | `unknown` | `not_collected` | 70 |
| `bank_marketing` | `education` | `unknown` | `not_collected` | 497 |
| `bank_marketing` | `contact` | `unknown` | `not_collected` | 2,346 |
| `bank_marketing` | `pdays` | `-1` | `not_applicable` | 8,324 |
| `bank_marketing` | `poutcome` | `unknown` | `not_applicable` | 8,326 |
| `california_housing` | `total_bedrooms` | blank | `unknown` | 207 |
| `heart_disease` | `thal` | `0` | `not_collected` | 2 |
| `heart_disease` | `ca` | `4` | `not_collected` | 4 |

`creditcard_fraud`, `magic_gamma` and `online_shoppers` have no nullable columns at all,
which is why they take no flag.

## Masking policy

MCAR: an exact count of cells, drawn uniformly without replacement, is blanked. Eligible
cells are those in columns that are neither declared `nullable` nor observed to carry a
null — which is why the maskable counts above are below the column totals.

Keeping artificial masks out of nullable columns is what makes the two kinds of null
separable. If both lived in one column, `--observed-null-columns` would silence the
artificial targets along with the real absences, and the masked cells would have no
ground truth to score against. Every row is also guaranteed to keep at least
`--min-observed` real values (default 1), so no row degenerates into unconditional
generation.

The canonical frame is produced by the repo's own `load_metadata` + `load_csv_dataset`
rather than by slicing the raw CSV. That is what guarantees values are spelled the way
the fitted preprocessor spells them, and it drops `role: ignore` columns for free —
creditcard's `Time`, which `encode_imputation` would otherwise reject as unmodeled.

## Options

| flag | default | notes |
|---|---|---|
| `--rates` | `0.1 0.2 0.3 0.5` | distinguished to 0.01 percentage points; colliding rates are rejected |
| `--seed` | `17` | each rate draws from its own stream, so adding a rate does not perturb the others |
| `--na-token` | `__NA__` | pass `''` to write blank cells and need no `--na-value` at all |
| `--source` | `auto` | `auto` prefers `artifacts/<name>/holdout.csv`; also `holdout`, `full` |
| `--max-rows` | none | **use for `creditcard_fraud`** — at full 284,807 rows the sweep writes ~820 MB |
| `--min-observed` | `1` | rejected up front if it exceeds the maskable column count |
| `--output-dir` | `data/imputation` | absolute paths outside the repo are fine |

## Scoring

The supported path is `tabjepa-evaluate --incomplete`, which scores only the cells that
were filled and additionally verifies that observed cells were left alone:

```bash
tabjepa-evaluate \
  --real data/imputation/adult/adult_complete.csv \
  --generated outputs/adult-imputed.csv \
  --incomplete data/imputation/adult/adult_mcar20_masked.csv \
  --metadata metadata/adult.yaml \
  --output outputs/adult-imputation-evaluation.json
```

The `imputation` section of that report gives numeric RMSE/MAE, categorical accuracy,
the requested-cell count, and `altered_observed_cells` — which must be zero. Ground
truth that is itself null is not scored. See
[EVALUATION.md](EVALUATION.md#imputed-data) for the definitions.

To score by hand instead, join the three files on position: `imputed[mask]` against
`complete[mask]` is exactly the set of cells with known truth.

```python
truth  = pd.read_csv("data/imputation/adult/adult_complete.csv")
mask   = pd.read_csv("data/imputation/adult/adult_mcar20_mask.csv").astype(bool)
imputed = pd.read_csv("outputs/adult-imputed.csv")
accuracy = (imputed[mask] == truth[mask]).sum().sum() / mask.to_numpy().sum()
```

Compare categoricals with `canonical.values_equal` rather than `==` if the imputed CSV
has been through another `read_csv` round trip, since dtype inference can respell values.

## Verification

All 28 runs (7 datasets × 4 rates) are checked by encoding each masked CSV through a
real fitted preprocessor and asserting: no observed cell encodes as `UNKNOWN`,
categoricals survive the encode/decode round trip unchanged, the null pattern equals
mask ∪ natural nulls, no mask overlaps a natural null, and no row is fully unobserved.
