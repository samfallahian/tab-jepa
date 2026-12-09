# TabJEPA-Flow

An experimental deep generative model for mixed-type tabular data. It combines a
Joint-Embedding Predictive Architecture (JEPA) with a joint conditional residual
rectified flow and heterogeneous probabilistic decoders.

The current vertical slice accepts a user-provided CSV plus a dataset metadata YAML and supports:

- continuous/count, ordinal, boolean, and categorical columns;
- metadata-controlled decimal precision independent of continuous/count modeling;
- natural missingness distinct from artificial JEPA masking;
- reversible, training-split-only preprocessing;
- column-relationship attention bias, estimated once from the training split (a fixed
  prior shared by all heads, not a trained parameter);
- deterministic column repair and domain constraints;
- automatic device selection in this order: CUDA, Apple MPS, CPU;
- representation training, residual-flow training, unconditional and partial-column
  conditional sampling, and checkpoints;
- schema-aware synthetic/imputed data evaluation covering statistical fidelity,
  relationships, distinguishability, downstream utility, constraints, and privacy signals.

## Where it stands

Latest full benchmark (`artifacts/runs/20260920-145945`, training seed 42, sampling and
evaluation seed 17, 20,000 generated rows). `Detect AUC` targets 0.5; `Retention` is the
share of association strength kept over column pairs whose real association exceeds 0.2:

| Dataset | Overall | Univariate | Detect AUC | Utility | Constraints | Retention | Ref rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| `magic_gamma` | 0.9772 | 0.9652 | 0.509 | 1.008 | 1.000 | 90.8% | 1,902 |
| `california_housing` | 0.9694 | 0.9755 | 0.520 | 0.932 | 1.000 | 82.0% | 2,064 |
| `adult` | 0.9599 | 0.9770 | 0.546 | 0.986 | 1.000 | 77.3% | 3,256 |
| `online_shoppers` | 0.9684 | 0.9722 | 0.511 | 1.022 | 1.000 | 52.2% | 1,233 |
| `bank_marketing` | 0.9656 | 0.9753 | 0.527 | 1.033 | 1.000 | 51.8% | 1,116 |
| `heart_disease` | 0.8839 | 0.9062 | 0.609 | 1.100 | 1.000 | 32.1% | 45 |

Constraint validity is 1.000 on every dataset — no generated row violates a declared
bound, category support, nullability rule or row constraint. `heart_disease` is a
deliberate low-data stress test and its metrics are dominated by a 45-row reference: a
*perfect* generator scores only 0.724 retention and ~0.53 detection AUC against it, so
read that row against those ceilings rather than against the other datasets. See
[EVALUATION.md](EVALUATION.md) for why, and read **Reproducibility** below before
attributing any difference between two runs to a change.

**How it works, in one paragraph.** Each cell becomes a token: a per-column type-aware
tokenizer embeds the value (radial basis features for numerics, a lookup for categories)
together with its column identity and its state — observed, naturally missing, or masked.
A pre-LN transformer set encoder reads the observed tokens, with a fixed attention bias
estimated from column relationships on the training split; a predictor cross-attends to that context to produce one
embedding per masked column. Those predictions are deterministic, so a rectified flow
models the *residual* between them and the EMA target encoder's embeddings — jointly,
over all masked columns in one integration, which is what lets it carry cross-column
structure. Heterogeneous probabilistic decoders turn embeddings back into values: a
discretized truncated mixture of logistics for numerics, a softmax for categories, and a
separate head for missingness. Training is two stages, representation then flow; the same
checkpoint then serves unconditional synthesis, arbitrary-column conditioning, imputation
and row completion, because all four are the same masked operation.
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
  --csv-path /path/to/adults.csv \
  --metadata-path metadata/adult.yaml
tabjepa-sample \
  --checkpoint artifacts/adult/checkpoint.pt \
  --rows 100 \
  --output outputs/adult-synthetic.csv
```

Without `--config`, training uses [`configs/default.yaml`](configs/default.yaml) and
writes to `artifacts/<dataset>/` under your working directory. The dataset name comes from
`dataset.name` in the metadata YAML, so the command above writes to `artifacts/adult/`.
Use `--output-directory` to choose a different location.

If your dataset already has a config, pass just its path. To create a reusable config for
a new dataset, give the generator its CSV and metadata YAML. The generated config includes
the paths and all default hyperparameters, which you can edit before training.

```bash
tabjepa-train --config configs/adult.yaml

tabjepa-generate-config \
  --csv-path data/my_dataset.csv \
  --metadata-path metadata/my_dataset.yaml \
  --output configs/my_dataset.yaml
tabjepa-train --config configs/my_dataset.yaml
```

Training prints one table per stage, with one row per epoch: a few headline training and
validation columns, the selection score, and a ★ on each new best epoch. Each stage ends
with a summary line, and the run ends with a block listing the artifacts. On a terminal a
live progress bar shows the current epoch's batches. Pass `--verbose` (`-v`) to also print
every metric under each row. Every metric is always written to
`<output directory>/metrics.jsonl`, one JSON object per epoch or event, with the same
metric names the old `key=value` lines used. When output is redirected to a file there is
no colour and no in-place redrawing. A plain progress line is written only when an epoch
runs longer than a minute. Set `NO_COLOR=1` to disable colour, or `TABJEPA_PLAIN=1` to get
the log-file rendering on a terminal. `tabjepa-sample` and `tabjepa-impute` show progress
through the flow-integration steps and refinement passes, then the constraint pass.
Pass `--quiet` to print only the final summary.

The benchmark runner with `--isolate-checkpoints` writes to
`artifacts/runs/<timestamp>/checkpoints/<dataset>/`, leaving earlier weights untouched;
after a benchmark run, substitute that path (or
`artifacts/runs/latest/checkpoints/adult/`) in any command below. Both directories hold
`checkpoint.pt` and the `holdout.csv` to evaluate against.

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

For browser-based inference with trained checkpoints, see the sibling checkout's
[TabJEPA Studio README](../ROI-playground/README.md).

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
and the Python API. Four report fields are worth knowing about specifically, because
the headline aggregates hide what they measure:

- `associations_over_threshold.retention` (also `scripts/association_retention.py`) —
  association strength kept over the pairs that carry real structure.
  `association_fidelity` averages over a mostly-empty matrix and moves very little.
- `columns[].std_ratio` and `columns[].outer_bin_mass_ratio` — spread and boundary mass
  against the real column. The Kolmogorov-Smirnov statistic is a quantile-space measure
  and cannot see a tail ten times too long; these can.
- `detection.roc_auc_boosted` — a gradient-boosted detector alongside the linear one,
  which is nearly blind to lost interactions.

`scripts/run_benchmarks.sh` surfaces the worst `std_ratio` and the reference row count
per dataset in `summary.md`.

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

The September 23 auxiliary-loss experiments are closed; the baseline is retained.
See [the final review](FINAL_MODEL_REVIEW.md) and [final server commands](configs/README.md).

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

## Device, precision and determinism

The default `device: auto` checks:

1. `torch.cuda.is_available()`;
2. `torch.backends.mps.is_available()`;
3. CPU fallback.

Set `device: cuda`, `device: mps`, or `device: cpu` to require a specific backend.
An unavailable explicitly requested backend produces an error instead of silently
changing the experiment. An explicit index (`device: cuda:1`) is accepted for placing
two runs on two GPUs by hand; the benchmark runner's `--gpus` does not need it, because
it pins each worker with `CUDA_VISIBLE_DEVICES`.

Two optional top-level keys, both off by default so that the numbers above stay
reproducible from the committed configs:

| key | default | effect |
|---|---|---|
| `float32_matmul_precision` | `highest` | `high` enables TF32 on Ampere and later. This model is small (11M parameters over ~30 tokens per row), so a step is dominated by kernel-launch overhead and the remaining arithmetic runs at fp32 rates — measured 46 ms per step at batch 256 on an H200 against ~3 ms of ideal TF32 work. The largest single speedup available, at the cost of changed numerics. |
| `deterministic` | `false` | Requests deterministic kernels (`warn_only`, so unsupported ops warn instead of failing). Slower, changes kernel selection, and does not make every op deterministic. |

### Reproducibility

Fixing the seed does **not** make a CUDA training run bit-reproducible, and the effect
is large enough to matter when comparing configurations. Two runs of identical source
and configuration at the same training seed:

| Dataset | Discrete columns | Retention | Overall | Detect AUC |
|---|---:|---:|---:|---:|
| `magic_gamma` | 1 | ±0.0 | ±0.0000 | ±0.000 |
| `california_housing` | 1 | ±0.0 | ±0.0000 | ±0.000 |
| `adult` | 9 | 0.6 pts | 0.0025 | 0.005 |
| `online_shoppers` | 9 | 5.6 pts | 0.0011 | 0.008 |
| `bank_marketing` | 10 | **9.1 pts** | 0.0227 | 0.037 |

The two near-numeric datasets reproduced every epoch exactly; the categorical-heavy ones
diverged from the first epoch. The pattern tracks the number of discrete columns, which
points at the categorical path — embedding gradients and the tie-break in the
rare-category mask branch, the latter now made deterministic. Practical consequences:

- On `bank_marketing` and `online_shoppers`, a difference of a few retention points
  between runs is **not** evidence about a configuration change. Use two or three
  `--training-seed` replicates before concluding anything.
- `magic_gamma` and `california_housing` are the reliable regression checks: they
  reproduce to four decimal places, so any movement there is real.
- Set `deterministic: true` if a comparison must be exactly repeatable, accepting the
  speed cost and that it changes the numbers relative to the table above.

Sampling and evaluation are separately reproducible from `--seed` alone: both draw from
explicit CPU generators rather than global state.

### The current recipe

Every full config shares one recipe; only data paths, batch size, split fractions,
`relationship_top_k` and a few documented per-dataset exceptions differ. Each setting is
defined in [CONFIG_INSTRUCTION.md](CONFIG_INSTRUCTION.md); the short version:

- **Two stages.** Representation training (JEPA encoder, predictor, decoders), then
  flow training against a frozen backbone. The joint stage exists but is off
  (`joint_epochs: 0`).
- **Budgets are maxima, not targets.** `lr_schedule: plateau_anneal` holds the learning
  rate at its peak while the stage's selection metric improves, then decays it over
  `*_anneal_epochs` and stops. Every run therefore ends with a decay phase — where most
  of the flow's sample quality is gained — and none pays for epochs after convergence.
  The alternative (`cosine`, the historical schedule) lays decay over the whole budget,
  so any early stop lands at a high learning rate.
- **Selection on sampled quality.** The flow stage scores marginal error, detection
  error and strong-pair association error on generated validation rows, rather than on
  the latent loss alone, because the two disagree. `heart_disease` selects on loss
  instead: a sampled score on its 45-row validation split is noise.
- **Weight averaging.** `flow_ema_decay: 0.999` keeps an exponential average of the flow
  weights and saves whichever of raw/averaged scores better; it won every comparison on
  Adult. Works under both selection rules. Set `0` for a raw-only control. Encoder and
  decoder weights are not averaged.
- **Numeric decoding.** A discretized, truncated mixture of logistics with
  `numeric_boundary: reflect`, which folds probability mass that falls outside the
  encoded range back inside instead of piling it on the boundary. Online Shoppers also
  uses `zero_inflated_likelihood: output_mixture` and
  `numeric_likelihood_bins: output_precision`; Bank keeps `legacy`/`quantile`, where the
  correction lowered utility at both seeds tested. Since December 8 every config also
  sets `data.numeric_atom_runs: true`, so a heavy tied value (40 or 50 hours, a zero,
  a top code) owns its whole encoded run instead of interpolating into its neighbours;
  see [CONFIG_INSTRUCTION.md](CONFIG_INSTRUCTION.md#datanumeric_atom_runs-december-8).
  The results under *Where it stands* predate it.
- **Sampling.** Heun integration, 128 steps, `refinement_rounds: 2` — two pseudo-Gibbs
  re-decoding passes, which is what lifted association retention out of a long plateau.

[MODEL_REVIEW.md](MODEL_REVIEW.md) records how each of these was arrived at, including
the changes that were tried and reverted, and ends with the open questions.

### Replicates and controlled comparisons

Use `scripts/run_benchmarks.sh --training-seed 123 --seed 17` to change training
randomness while preserving the config's split/validation seed and the sampling and
evaluation seed. The runner's `--seed` alone does not change training. Run logs record
both seeds, and every run stores copies of the configs it used plus a `source.sha256`
fingerprint of the executed code, so two runs can be compared for real.

Given the run-to-run spread documented under **Reproducibility**, a comparison on
`bank_marketing` or `online_shoppers` needs replicates; one run each is enough only on
`magic_gamma` and `california_housing`. Change one variable per run — most of the
regressions in this project's history came from bundles.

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

### Known limitations

- **Cross-column structure is the weakest dimension.** Retention is 78-91% on the
  numeric-heavy tables but 52-58% on `bank_marketing` and `online_shoppers`, where the
  losses are concentrated in categorical and mixed pairs. Decoding from real target
  embeddings retains 88-97%, so the structure is present in the learned representation
  and the flow's joint sample is what loses it.
- **Generated numeric columns are slightly under-dispersed.** Standard-deviation ratios
  run 0.60-0.93. The flow reproduces its target's per-dimension variance (~1.0) and the
  decoder is unbiased on real embeddings (~1.0), so the loss is in the covariance
  *between* those dimensions; a per-column principal-basis whitening was tried and made
  things much worse, for reasons documented in
  [MODEL_REVIEW.md](MODEL_REVIEW.md) §2g.
- **A linear detector flatters the model.** Logistic detection AUC is 0.51-0.55 while a
  gradient-boosted detector on the same features reads 0.70-0.85. Both are reported.
- **The holdouts have informed the recipe.** They are no longer untouched test data. An
  independent confirmation needs fresh splits and seeds, not a repeat of these runs.
- **`heart_disease` is a stress test, not a target.** At 212 training rows and a 45-row
  reference its metrics are mostly measurement noise. Its untested capacity
  candidate was archived; use the standard or smoke config.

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
