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

## Device selection

The default `device: auto` checks:

1. `torch.cuda.is_available()`;
2. `torch.backends.mps.is_available()`;
3. CPU fallback.

Set `device: cuda`, `device: mps`, or `device: cpu` to require a specific backend.
An unavailable explicitly requested backend produces an error instead of silently
changing the experiment.

## Dataset attribution

The Adult dataset is provided by the UCI Machine Learning Repository under CC BY
4.0: Becker, B. & Kohavi, R. (1996),
[Adult](https://doi.org/10.24432/C5XW20).
