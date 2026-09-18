# TabJEPA-Flow

An experimental deep generative model for mixed-type tabular data. It combines a
Joint-Embedding Predictive Architecture (JEPA) with a joint conditional residual
rectified flow and heterogeneous probabilistic decoders.

The current vertical slice accepts a user-provided CSV plus a dataset metadata YAML and supports:

- continuous/count, ordinal, boolean, and categorical columns;
- metadata-controlled decimal precision independent of continuous/count modeling;
- natural missingness distinct from artificial JEPA masking;
- reversible, training-split-only preprocessing;
- learned column-relationship attention bias;
- deterministic column repair and domain constraints;
- automatic device selection in this order: CUDA, Apple MPS, CPU;
- representation training, residual-flow training, unconditional and partial-column
  conditional sampling, and checkpoints;
- schema-aware synthetic/imputed data evaluation covering statistical fidelity,
  relationships, distinguishability, downstream utility, constraints, and privacy signals.

The complete design is documented in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).
Every supported YAML setting is documented in
[CONFIG_INSTRUCTION.md](CONFIG_INSTRUCTION.md).
The dataset metadata contract is documented in
[METADATA_INSTRUCTION.md](METADATA_INSTRUCTION.md).

## Quick start

Python 3.10–3.13 is required because PyTorch wheels may not be available for newer
Python versions.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e '.[dev]'

tabjepa-train \
  --config configs/adult.yaml \
  --csv-path /path/to/adults.csv \
  --metadata-path metadata/adult.yaml
tabjepa-sample \
  --checkpoint artifacts/adult/checkpoint.pt \
  --rows 100 \
  --output outputs/adult-synthetic.csv
```

Class conditioning and arbitrary feature conditioning use the same generalized
interface. Supply any modeled columns as a JSON object; they are validated against
the checkpoint schema, broadcast to every requested row, and never overwritten:

```bash
tabjepa-sample \
  --checkpoint artifacts/adult/checkpoint.pt \
  --rows 100 \
  --conditions '{"income": ">50K", "sex": "Female", "age": 39}' \
  --output outputs/adult-conditional.csv
```

For different conditions per output row, provide a partial CSV. Every column present
in this file is treated as conditioned, including blank cells (explicit natural
missingness); omitted schema columns are generated. The output row count is inferred
from the CSV, so do not pass `--rows`.

```csv
income,sex,age
>50K,Female,39
<=50K,Male,52
```

```bash
tabjepa-sample \
  --checkpoint artifacts/adult/checkpoint.pt \
  --conditions-csv inputs/conditions.csv \
  --output outputs/adult-row-conditional.csv
```

The Python API accepts either a mapping or a partial `pandas.DataFrame`:

```python
from tabjepa import synthesize

synthetic, constraint_report = synthesize(
    model,
    preprocessor,
    flow_steps=32,
    conditions={"income": ">50K"},
    rows=100,
)
```

Condition names and values come entirely from the checkpoint schema; the synthesis
implementation contains no Adult-specific columns, categories, or rules. Mutually
inconsistent supplied conditions are rejected when the schema declares the relevant
relationship.

## Constrained generation

Declared hard constraints are enforced at three stages without changing checkpoint
weights or unconstrained datasets:

1. **Before decoder sampling**, observed context is converted into deterministic
   values, missingness requirements, and categorical support masks. For example,
   `workclass=Never-worked` forces `occupation` to structural missingness; an observed
   occupation removes `Never-worked` from the valid workclass choices.
2. **After inverse transformation**, numerical domains and remaining row rules are
   validated and explicitly repaired where the metadata permits repair. Supplied
   condition and observation cells remain immutable.
3. **Fail-closed validation** checks every hard rule again. If a rule remains invalid,
   the row batch is resampled up to `--max-rejection-attempts`; no invalid result is
   returned after the limit.

Deterministic mappings are also applied as support restrictions when their source is
known. Thus conditioning on `education=Bachelors` fixes `education-num=13` before
post-generation repair in the Adult example. The implementation is schema-driven;
these names and values come from `metadata/adult.yaml`, not synthesis code.

`ConstraintReport` exposes `violations_before_repair`, `violations_after_repair`,
`repairs`, `unresolved_hard_violations`, `rejection_attempts`, and `is_valid`.
Existing checkpoints remain loadable because enforcement adds no model parameters.

## Arbitrary-column imputation

Imputation uses the same learned arbitrary-mask distributions but interprets state
differently from conditional synthesis: every non-null cell is immutable context,
and every null cell is a target to fill. Missing cells may occur in any combination
of rows and modeled columns.

This also implements **completion of partially observed rows**. In this project,
completion and imputation share the same model operation: observed cells provide
context, while null or omitted cells are jointly sampled. “Imputation” requests one
completed version; “row completion” can request multiple alternatives to expose
uncertainty in what the unobserved values could be.

```bash
tabjepa-impute \
  --checkpoint artifacts/adult/checkpoint.pt \
  --input inputs/adult-with-null-cells.csv \
  --output outputs/adult-imputed.csv \
  --flow-steps 32 \
  --seed 17
```

The input CSV may contain all modeled columns or a subset. An omitted modeled column
is treated as null for every row and is imputed. The command rejects unknown columns,
unseen observed categories, invalid observed numerics, and contradictory observed
values. Add dataset-specific null tokens with repeatable `--na-value` arguments:

```bash
tabjepa-impute \
  --checkpoint artifacts/adult/checkpoint.pt \
  --input inputs/adult.csv \
  --na-value '?' \
  --output outputs/adult-imputed.csv
```

From Python:

```python
from tabjepa import impute

imputed, constraint_report = impute(
    model,
    preprocessor,
    incomplete_frame,
    flow_steps=32,
)
```

For multiple stochastic completions and a per-cell uncertainty table:

```python
from tabjepa import complete_rows

result = complete_rows(
    model,
    preprocessor,
    partially_observed_frame,
    flow_steps=32,
    completions_per_row=20,
)

completed_rows = result.samples
uncertainty = result.uncertainty
```

`result.samples` uses a `(source_row, completion)` index so every alternative can be
traced to its input row. `result.uncertainty` reports each unobserved cell's missing
rate and distinct-value count, plus mean, standard deviation, minimum, and maximum
for numeric columns or mode and mode probability for discrete columns.

The same workflow is available from the imputation command:

```bash
tabjepa-impute \
  --checkpoint artifacts/adult/checkpoint.pt \
  --input inputs/partially-observed.csv \
  --completions-per-row 20 \
  --output outputs/completions.csv \
  --uncertainty-output outputs/completion-uncertainty.csv
```

Observed values and the input index are preserved exactly after schema normalization.
Imputed cells are forced to observed values before inverse transformation. A cell may
remain null only when a declared hard constraint requires structural missingness.

## Evaluate generated or imputed data

Compare any generated CSV with real reference data using the same metadata contract:

```bash
tabjepa-evaluate \
  --real artifacts/adult/holdout.csv \
  --generated outputs/adult-synthetic.csv \
  --metadata metadata/adult.yaml \
  --output outputs/adult-evaluation.json
```

`tabjepa-train` splits three ways and writes `holdout.csv` next to the checkpoint:
it is the **test** split, which neither training nor early stopping nor
best-epoch selection ever touched. (Model selection uses a separate validation
split, so numbers measured on it are optimistically biased.) Evaluating against
`data/adults.csv` instead scores synthetic data against the training set, which
inflates fidelity and association scores, makes the real-vs-generated detector
easier than it should be, and tests target utility on memorized rows.

That mistake is now blocked rather than documented. The exact split is recorded in
the checkpoint under `split`, and `tabjepa-evaluate` reads it back: when a
checkpoint sits next to `--real` (or is passed with `--checkpoint`), a reference
file that overlaps the training rows is refused. `--allow-training-overlap`
proceeds anyway, knowing the metrics are inflated.

The JSON report keeps univariate fidelity, mixed-type associations, a cross-validated
real-vs-generated detector, target utility, constraint validity, and exact-match
privacy screening separate. If the candidate is imputed data, pass the original
incomplete file to score only the cells that were filled and verify that observed
cells were preserved:

```bash
tabjepa-evaluate \
  --real inputs/adult-ground-truth.csv \
  --generated outputs/adult-imputed.csv \
  --incomplete inputs/adult-with-null-cells.csv \
  --metadata metadata/adult.yaml \
  --output outputs/adult-imputation-evaluation.json
```

See [EVALUATION.md](EVALUATION.md) for metric definitions, interpretation, caveats,
and the Python API.

For a quick integration check:

```bash
tabjepa-train \
  --config configs/adult-smoke.yaml \
  --csv-path /path/to/adults.csv
```

For another dataset, copy the Adult metadata example, describe every CSV column,
and update `data.csv_path` plus `data.metadata_path` in the training configuration.
Identifier and ignored columns may remain in the input CSV but are excluded from
the modeled output.

## Benchmark datasets

Adult is the reference dataset, and six more are configured so that a change can be
judged on more than one table. Each has a metadata contract in `metadata/`, a full
configuration in `configs/`, and a `-smoke.yaml` alongside it for a fast ingestion
and execution check. They were chosen to vary along the axes that break tabular
generative models rather than to be numerous.

| Dataset | Rows | Modeled cols | Nullable cols | What it tests |
|---|---:|---:|---:|---|
| [`adult`](metadata/adult.yaml) | 32,561 | 15 | 3 | reference: mixed types, a functional dependency, a conditional-missing rule |
| [`california_housing`](metadata/california_housing.yaml) | 20,640 | 10 | 1 | numeric-heavy, two censored columns with hard mass at the bound |
| [`bank_marketing`](metadata/bank_marketing.yaml) | 11,162 | 17 | 5 | missingness: non-response and structural absence in one table, two hard rules |
| [`heart_disease`](metadata/heart_disease.yaml) | 302 | 14 | 2 | low-data regime, two orders of magnitude below Adult |
| [`online_shoppers`](metadata/online_shoppers.yaml) | 12,330 | 18 | 0 | zero inflation (seven columns) and anonymised codes that look numeric |
| [`magic_gamma`](metadata/magic_gamma.yaml) | 19,020 | 11 | 0 | all-continuous: the numeric decoder with nothing else in play |
| [`creditcard_fraud`](metadata/creditcard_fraud.yaml) | 284,807 | 30 | 0 | scale and a 0.172% minority class |

```bash
# Cheap correctness check first -- exercises representation, flow and sampling.
tabjepa-train --config configs/bank_marketing-smoke.yaml

# Then the real run.
tabjepa-train --config configs/bank_marketing.yaml
```

### Running the whole set unattended

[`scripts/run_benchmarks.sh`](scripts/run_benchmarks.sh) trains, samples from, and
evaluates every dataset in sequence, and is built to be started and left alone:

```bash
bash scripts/run_benchmarks.sh --smoke --isolate-checkpoints  # minutes -- proves the pipeline works
nohup bash scripts/run_benchmarks.sh --training-seed 42 --seed 17 --isolate-checkpoints > /dev/null 2>&1 &
tail -f artifacts/runs/latest/run.log
cat artifacts/runs/latest/summary.md
```

On a machine with more than one GPU, add `--gpus`:

```bash
# One dataset per GPU, from a shared queue. Put the longest dataset first.
nohup bash scripts/run_benchmarks.sh --gpus 0,1 --isolate-checkpoints \
  --datasets creditcard_fraud,adult,magic_gamma,california_housing,online_shoppers,bank_marketing,heart_disease \
  --training-seed 42 --seed 17 > /dev/null 2>&1 &
```

`--gpus auto` uses every visible CUDA device, and on a single-GPU machine it is the
same sequential path as before — so the flag is safe to leave in a shared command.
Each dataset runs in its own process with `CUDA_VISIBLE_DEVICES` pinned, so it sees
one device and produces exactly the numbers a sequential run would; only the wall
clock changes. This never splits a *single* dataset across GPUs: the model is small
enough that a training step is dominated by kernel-launch overhead, so data-parallel
training would add synchronisation to a step that is already overhead-bound, and it
would change the effective batch and the RNG stream. Datasets are handed out from a
queue rather than dealt out in advance, because credit-card fraud alone costs more
than the other six combined and a static split would idle a GPU for hours.

Each dataset is isolated, so one failure is recorded and the run continues rather
than costing you the other six. The summary is rewritten after every dataset, which
means a run still in progress — or one you killed — is already readable;
interrupting with `Ctrl-C` or `kill` stops the current step immediately and records
how far it got. Results land in one timestamped directory:

```text
artifacts/runs/<timestamp>/
  summary.md        # metrics table, failures, evaluator warnings
  summary.csv       # same plus privacy screening columns, machine readable
  eval/*.json       # full per-column and per-pair evaluation reports
  synthetic/*.csv   # the generated rows that were scored
  logs/*.log        # train + sample + evaluate output, one file per dataset
  checkpoints/*/   # isolated weights and holdouts with --isolate-checkpoints
  configs/*.yaml   # effective configs for isolated runs
  status.tsv        # per-stage status and wall clock
  run.env           # host, commit, torch version, device, seed
```

With `--isolate-checkpoints`, checkpoints belong to the run directory; preserve
that directory to retain its weights and holdouts. Without that flag, checkpoints
stay in the config's `output.directory`, and `--skip-existing` reuses those weights
without resuming optimizer state. Generation is
scored at 20,000 rows per dataset (50,000 for Credit Card Fraud, whose 0.172%
positive rate leaves too few frauds in a smaller sample); `--rows` overrides.
`--stage evaluate` re-scores existing synthetic CSVs, which is the cheap fix when
only evaluation failed. `scripts/run_benchmarks.sh --help` lists every option.

This covers unconditional generation only — imputation is not run.

Two of the seven point at a derived CSV rather than the file as downloaded, and both
reasons are recorded in the corresponding metadata `notes`:

- `heart_disease` reads `data/heart_disease_cleveland.csv`, the 302 distinct rows of
  the 1,025-row redistribution. In that file 723 rows are exact duplicates, so a
  random split puts identical patients on both sides of it and every held-out number
  is meaningless; `tabjepa-evaluate --real` refuses it at its 1% overlap guard.
- `creditcard_fraud` marks `Time` as `role: ignore`. It is seconds elapsed since the
  first transaction, so it encodes the file's row order rather than a property of the
  transaction, and one row is supposed to be one independently generated record.

All seven standard configs now contain the September 13 quality-run recipe:
60 representation epochs, 240 flow epochs, no joint training, normalized residuals,
clean reconstruction weight 0.25, independent transformer initialization, and
validation sample-quality checkpoint selection. Dataset-specific split fractions,
batch sizes and relationship neighborhoods are retained. This is a common starting
point for cross-dataset experiments, not a claim that every dataset is tuned.

The `-encoder`, `-flow`, and `-quality` experimental YAML files have been removed.
Use `bash scripts/run_benchmarks.sh --isolate-checkpoints` for all seven datasets, with no config
suffix. Use `--smoke` for the reduced versions. Standard configs train from scratch
and require no saved encoder. Omit `--skip-existing` on the first run with the new
settings so old checkpoints are not silently reused. Existing checkpoint artifacts
are not removed by the config cleanup.

The convention these metadata files follow for nulls and sentinel tokens is
documented in
[METADATA_INSTRUCTION.md](METADATA_INSTRUCTION.md#6-declaring-missing-values).

## Device selection

The default `device: auto` checks:

1. `torch.cuda.is_available()`;
2. `torch.backends.mps.is_available()`;
3. CPU fallback.

Set `device: cuda`, `device: mps`, or `device: cpu` to require a specific backend.
An unavailable explicitly requested backend produces an error instead of silently
changing the experiment.

## Dataset attribution

Adult, Bank Marketing, Heart Disease, Online Shoppers Purchasing Intention, and MAGIC
Gamma Telescope are provided by the UCI Machine Learning Repository under CC BY 4.0:

- Becker, B. & Kohavi, R. (1996), [Adult](https://doi.org/10.24432/C5XW20).
- Moro, S., Rita, P. & Cortez, P. (2014),
  [Bank Marketing](https://doi.org/10.24432/C5K306).
- Janosi, A., Steinbrunn, W., Pfisterer, M. & Detrano, R. (1989),
  [Heart Disease](https://doi.org/10.24432/C52P4X).
- Sakar, C. & Kastro, Y. (2018),
  [Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q).
- Bock, R. (2004), [MAGIC Gamma Telescope](https://doi.org/10.24432/C52C8B).

California Housing derives from the 1990 U.S. Census and is in the public domain:
Pace, R. K. & Barry, R. (1997), Sparse Spatial Autoregressions, *Statistics and
Probability Letters* 33(3), 291-297.

Credit Card Fraud Detection is released by the Université Libre de Bruxelles MLG
under the Open Database License (ODbL) v1.0: Dal Pozzolo, A., Caelen, O., Johnson,
R. A. & Bontempi, G. (2015), Calibrating Probability with Undersampling for
Unbalanced Classification, *IEEE Symposium Series on Computational Intelligence*.

The CSVs under `data/` are the redistributions the project was set up against, and
they are not always identical to the canonical UCI files — see the `dataset.notes`
field of each metadata file for the specific differences.

### Controlled training seeds and flow averaging

Use `scripts/run_benchmarks.sh --training-seed 123 --seed 17 --fail-fast` to change
training randomness while preserving the config's split/validation seed and using
sampling/evaluation seed 17. The runner's `--seed` alone does not change training.
Run logs record both seeds, and each run now includes copies of the input configs.

Current configs compare raw flow weights with an exponential weight average
(`training.flow_ema_decay: 0.99`) on validation fidelity; the better candidate is
saved. Set it to 0 for the raw-only control. No encoder/decoder averaging is added.
Classification evaluation JSON now reports class counts and per-class recall so
minority-class failures are visible alongside aggregate utility.

### Reviewed numeric decoder settings and full benchmark

The paired seed-42/123 review is in
[RUN_REVIEW_20260915_175648.md](RUN_REVIEW_20260915_175648.md).
Online Shoppers retains `zero_inflated_likelihood: output_mixture` and
`numeric_likelihood_bins: output_precision`. Bank retains `legacy` / `quantile`:
the correction lowered its utility at both seeds. The other five datasets keep
their established objectives. All seven datasets' full and smoke configs explicitly
use training seed 42; top-level split/validation seed remains 17.

The corrections distinguish exact continuous zeros from nearby positive values
and use actual rounding intervals for declared-precision outputs. They require
retraining; existing checkpoint sampling and parameter shapes are unchanged.
The temporary numeric-baseline configs and paired wrapper have been removed.
Completed experiments retain their configs, checkpoints, holdouts and reports.

From the repository root, run all seven datasets with one shared training seed:

```bash
bash scripts/run_benchmarks.sh --training-seed 42 --seed 17 --isolate-checkpoints
```

This trains, samples and evaluates every dataset. A failed dataset is recorded;
the others continue, and the script exits nonzero if any failed. Add `--fail-fast`
to stop on the first error, or `--smoke --bootstrap 0` for a reduced pipeline check.
Add `--dry-run` to inspect the commands without training or writing artifacts.

Each run stores its own `checkpoints/<dataset>/` (weights and holdout), resolved
`configs/`, `source.sha256`, logs, generated CSVs and evaluations. Earlier weights
are preserved. Follow `artifacts/runs/latest/run.log` for stage progress and
`artifacts/runs/latest/logs/<dataset>.log` for epochs; results accumulate in
`artifacts/runs/latest/summary.md`.

To regenerate and evaluate a saved run, use `--isolate-checkpoints --stage
postprocess --out <run-directory>` with its original dataset selection. Use
`--stage evaluate` to re-score existing samples. The runner uses archived configs
and preserves training status, durations, logs and the original `run.env`;
the new invocation is recorded in `last-invocation.env`.

Numeric reports include exact-zero rates (divided by all rows) and observed-value
99th percentiles. Aggregate scores are unchanged. Shoppers' quality gain is modest,
tails still vary by seed, and strong dependencies remain underfit. These reviewed
holdouts have now informed the recipe: use fresh seeds and an untouched split for
an independent confirmation rather than calling a repeat an unbiased final test.
