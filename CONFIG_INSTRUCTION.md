# TabJEPA-Flow Configuration Instructions

This document describes every configuration parameter currently supported by the training pipeline. The reference configuration is [`configs/adult.yaml`](configs/adult.yaml), while [`configs/adult-smoke.yaml`](configs/adult-smoke.yaml) is a small integration-test configuration.

Run a configuration with:

```bash
source .venv/bin/activate
tabjepa-train --config configs/adult.yaml
```

YAML paths are resolved relative to the directory from which the command is run, not relative to the YAML file. Run the documented commands from the repository root unless absolute paths are used.

## 1. Configuration scope

The training YAML controls:

- random seed and compute device;
- input CSV and dataset metadata paths plus train/validation sizing;
- model dimensions and depth;
- masking curriculum;
- representation, flow, and joint training;
- flow sampling steps;
- checkpoint and preview locations.

Column semantics, CSV parsing rules, types, transforms, missing-value conventions,
relationship groups, and logical constraints are defined in a separate dataset
metadata YAML. See [METADATA_INSTRUCTION.md](METADATA_INSTRUCTION.md) and
[`metadata/adult.yaml`](metadata/adult.yaml).

## 2. Fully annotated example

```yaml
# Global random seed used by Python, NumPy, PyTorch, and the data split.
seed: 17

# auto | cuda | mps | cpu
# auto chooses CUDA first, then Apple MPS, then CPU.
device: auto

data:
  # User-provided CSV and its metadata contract.
  csv_path: data/adults.csv
  metadata_path: metadata/adult.yaml

  # Fraction of the input CSV held out for validation.
  validation_fraction: 0.10

  # Rows per optimizer batch.
  batch_size: 256

  # PyTorch DataLoader worker processes. Use 0 for in-process loading.
  num_workers: 0

  # Maximum learned neighbors retained for each column relationship.
  relationship_top_k: 5

  # Optional development-only row limits. Omit for the complete split.
  # max_train_rows: 512
  # max_validation_rows: 128

model:
  # Width of every column token and transformer hidden representation.
  embedding_dim: 192

  # Transformer layers in the online and EMA target encoders.
  context_layers: 6

  # Cross-attention transformer layers in the JEPA predictor.
  predictor_layers: 3

  # Cross-attention transformer layers in the residual flow network.
  flow_layers: 6

  # Attention heads in all transformer components.
  attention_heads: 6

  # Transformer feed-forward width equals embedding_dim times this value.
  feedforward_multiplier: 4

  # Dropout used in transformer layers.
  dropout: 0.10

  # Number of radial basis functions used to embed each numerical value.
  numerical_rbf_bins: 32

  # Logistic mixture components in every numerical decoder.
  continuous_mixture_components: 5

  # Strength of learned/schema relationship scores added to attention logits.
  # Set to 0.0 to disable relationship-biased attention.
  relationship_bias_strength: 1.0

masking:
  # Probability that every column is masked. Trains unconditional generation.
  all_mask_probability: 0.10

  # Probability that exactly one column is selected as the JEPA target.
  single_target_probability: 0.15

  # Probability of masking a schema-defined relationship group.
  group_mask_probability: 0.15

  # Probability of targeting a categorical column using the current rare-value heuristic.
  rare_target_probability: 0.05

  # Lower and upper bounds for the mask rate in the remaining random-mask mode.
  minimum_random_mask_rate: 0.10
  maximum_random_mask_rate: 0.90

training:
  # Stage B: JEPA representation and heterogeneous decoder epochs.
  representation_epochs: 20

  # Stage C: residual rectified-flow-only epochs.
  flow_epochs: 30

  # Stage D: low-learning-rate end-to-end fine-tuning epochs.
  joint_epochs: 5

  # AdamW learning rate for representation and flow-only stages.
  learning_rate: 0.0003

  # AdamW learning rate for joint fine-tuning.
  joint_learning_rate: 0.00003

  # AdamW weight decay in every stage.
  weight_decay: 0.01

  # Global gradient norm clipping threshold.
  gradient_clip_norm: 1.0

  # Initial and final EMA momentum for the JEPA target tokenizer/encoder.
  ema_start: 0.996
  ema_end: 0.9999

  # Representation-stage and joint-stage loss weights.
  lambda_jepa: 1.0
  lambda_decode: 1.0
  lambda_missing: 0.5
  # Kept off by default for objective compatibility; enable only after baselining.
  lambda_constraint: 0.0

  # Flow loss weight during joint fine-tuning. The flow-only stage is unscaled.
  lambda_flow: 1.0

sampling:
  # Euler integration steps used by rectified-flow generation.
  flow_steps: 32

output:
  # Directory for the checkpoint and generated preview.
  directory: artifacts/adult

  # Checkpoint filename inside output.directory.
  checkpoint_name: checkpoint.pt
```

## 3. Global parameters

### `seed`

- Type: integer
- Required: no; defaults to `17`
- Recommended: any fixed nonnegative integer

The seed controls the train/validation split, Python randomness, NumPy randomness, PyTorch initialization, batch shuffling, masks, flow noise, and preview sampling. Keeping it fixed makes comparisons more meaningful. Exact results can still differ across CUDA, MPS, and CPU kernels.

### `device`

- Type: string
- Required: no; defaults to `auto`
- Values: `auto`, `cuda`, `mps`, `cpu`

`auto` uses this priority:

1. NVIDIA CUDA when `torch.cuda.is_available()` is true;
2. Apple Metal Performance Shaders when `torch.backends.mps.is_available()` is true;
3. CPU.

An explicit value such as `mps` or `cuda` is a requirement. Training raises an error if that backend is unavailable instead of silently falling back.

Use `cpu` when debugging backend-specific numerical behavior or when deterministic comparison with a CPU baseline is more important than speed.

## 4. `data` parameters

### `data.csv_path`

- Type: path string
- Required: yes
- Adult example: `data/adults.csv`

Path to the single input CSV. The loader never downloads data. It validates the file against `data.metadata_path`, then retains only columns whose metadata role is `feature`, `target`, or `derived`.

The command-line option `--csv-path` overrides this value, which is convenient for files outside the repository.

### `data.metadata_path`

- Type: path string
- Required: yes
- Adult example: `metadata/adult.yaml`

Path to the dataset metadata contract. It defines CSV parsing, modeled and excluded columns, types, missing values, transforms, categories, bounds, relationships, and logical constraints.

The command-line option `--metadata-path` overrides this value. See [METADATA_INSTRUCTION.md](METADATA_INSTRUCTION.md).

### `data.validation_fraction`

- Type: floating point
- Required: yes
- Valid range: strictly greater than `0` and less than `1`
- Recommended: `0.10`–`0.20`

This fraction is removed from the input CSV before fitting preprocessing. Vocabularies, quantile knots, and the relationship graph are fitted only on the remaining training rows.

### `data.batch_size`

- Type: positive integer
- Required: yes
- Typical values: `64`, `128`, `256`, `512`

Larger batches improve throughput but increase accelerator memory use. Reduce this first if CUDA or MPS reports an out-of-memory error. The last partial batch is retained.

Approximate starting points:

| Device | Suggested starting batch |
|---|---:|
| CPU development | 32–128 |
| Apple MPS | 128–256 |
| 8–16 GB CUDA | 128–256 |
| 24+ GB CUDA | 256–512 |

Actual capacity depends heavily on `embedding_dim`, layer counts, and optimizer state.

### `data.num_workers`

- Type: nonnegative integer
- Required: no; defaults to `0`

Controls PyTorch DataLoader worker processes. CSV rows are already held in memory, so `0` is often sufficient and avoids multiprocessing issues. Increase only after profiling shows data loading is a bottleneck.

### `data.relationship_top_k`

- Type: nonnegative integer
- Required: yes
- Valid range: `0` through one less than the number of modeled columns
- Recommended: `3`–`7`

For every column, retain up to this many strongest learned relationships, plus symmetry and metadata-group effects. The Adult example has 15 modeled columns, so values above 14 have no additional effect.

- `0`: identity-only learned graph; schema group scores are not retained in the sparse result.
- Small values: stronger sparsity and a more selective prior.
- Large values: relationship bias approaches a dense graph.

Unrestricted transformer attention remains available; this graph changes attention logits but does not prohibit other relationships.

### `data.max_train_rows`

- Type: positive integer
- Required: no
- Default: omitted, meaning all available training rows

Limits training rows after the deterministic split. Use only for smoke tests, profiling, and debugging. The first rows of the seeded shuffled index are retained.

### `data.max_validation_rows`

- Type: positive integer
- Required: no
- Default: omitted, meaning the complete validation split

Limits validation rows after the deterministic split. Small values make smoke tests faster but produce noisy validation estimates.

## 5. `model` parameters

### `model.embedding_dim`

- Type: positive integer
- Required: yes
- Constraint: must be divisible by `attention_heads`
- Typical values: `64` for smoke tests, `128`–`256` for real experiments

This is the width of:

- value, column, type, and state embeddings;
- online and EMA encoder representations;
- JEPA prediction tokens;
- residual flow states;
- decoder inputs.

Increasing it raises both model capacity and the dimension of the generative flow. Memory and compute grow substantially with width.

### `model.context_layers`

- Type: positive integer
- Required: yes
- Recommended: `2` for smoke tests, `4`–`8` for full training

Number of transformer layers in both the online context encoder and EMA target encoder. These two encoders have separate parameters, although the target parameters are updated only by EMA.

### `model.predictor_layers`

- Type: positive integer
- Required: yes
- Recommended: `1`–`4`

Number of transformer decoder layers used to predict target-column embeddings from visible context. A predictor much larger than the encoder can weaken pressure on the encoder to learn useful representations.

### `model.flow_layers`

- Type: positive integer
- Required: yes
- Recommended: `2` for smoke tests, `4`–`8` for full training

Number of transformer decoder layers in the conditional residual velocity network. Increase this when flow loss or conditional multimodal fidelity remains underfit after representation quality has stabilized.

### `model.attention_heads`

- Type: positive integer
- Required: yes
- Constraint: must exactly divide `embedding_dim`
- Typical values: `4`, `6`, `8`

Used by the context encoder, JEPA predictor, and residual flow. More heads do not automatically improve quality; each head becomes narrower when `embedding_dim` stays fixed.

Valid examples:

- `embedding_dim: 64`, `attention_heads: 4`
- `embedding_dim: 128`, `attention_heads: 8`
- `embedding_dim: 192`, `attention_heads: 6`

### `model.feedforward_multiplier`

- Type: positive integer
- Required: yes
- Recommended: `2`–`4`

Each transformer's feed-forward hidden width is:

```text
embedding_dim × feedforward_multiplier
```

For example, `192 × 4 = 768` hidden units. Reduce this before reducing attention width if feed-forward memory is the main limitation.

### `model.dropout`

- Type: floating point
- Required: yes
- Valid range: `0.0 <= dropout < 1.0`
- Recommended: `0.05`–`0.15`

Applied in transformer layers. Small datasets may benefit from more dropout. Very large dropout can damage JEPA target prediction and flow learning.

The EMA target tokenizer and encoder are always kept in evaluation mode, so their targets are deterministic even while the online path uses dropout.

### `model.numerical_rbf_bins`

- Type: integer
- Required: yes
- Valid range: at least `2`
- Recommended: `16`–`64`

Number of radial basis functions used to embed every quantile-transformed numerical value. More bins give finer local resolution but increase tokenizer parameters and computation.

This is separate from the empirical quantile knots used by the preprocessor.

### `model.continuous_mixture_components`

- Type: positive integer
- Required: yes
- Recommended: `3`–`10`

Number of logistic components used by every continuous and count decoder. Columns whose metadata decoder is `zero_inflated_mixture_logistic` additionally use a learned zero-inflation probability.

- Too few components can merge distinct modes.
- Too many components can be poorly identified on small datasets and increase decoder cost.

Start with `5`; tune using held-out likelihood, distributional fidelity, mode coverage, and tail metrics.

### `model.relationship_bias_strength`

- Type: floating point
- Required: no; defaults to `0.0` in model construction
- Recommended: `0.0`–`1.0`

Multiplies the relationship matrix before adding it to context self-attention logits.

- `0.0`: disables relationship-biased attention.
- `0.5`: weak prior.
- `1.0`: reference full-training value.

Very large values can make a noisy learned graph dominate content-based attention. Treat this as an ablation parameter rather than assuming larger is better.

## 6. `masking` parameters

Each row chooses one masking mode. The first four probabilities are cumulative, and the remaining probability uses random-subset masking.

Required constraint:

```text
all_mask_probability
+ single_target_probability
+ group_mask_probability
+ rare_target_probability
<= 1.0
```

The random-subset probability is:

```text
1.0 - sum(the four explicit mode probabilities)
```

Every mode guarantees at least one target column.

### `masking.all_mask_probability`

- Type: floating point
- Valid range: `0.0`–`1.0`
- Reference value: `0.10`

Masks all columns, leaving only the learned row token as context. This trains the empty-context path required by unconditional generation. Do not set it to zero if unconditional sampling is an objective.

### `masking.single_target_probability`

- Type: floating point
- Valid range: `0.0`–`1.0`
- Reference value: `0.15`

Masks exactly one randomly selected column. This provides strong column-conditional learning and makes JEPA prediction comparable across individual features.

### `masking.group_mask_probability`

- Type: floating point
- Valid range: `0.0`–`1.0`
- Reference value: `0.15`

Masks one relationship group declared in dataset metadata. It trains difficult multi-column completion rather than only independent missing cells.

### `masking.rare_target_probability`

- Type: floating point
- Valid range: `0.0`–`1.0`
- Reference value: `0.05`

Selects a discrete target using the current encoded-ID heuristic. This is an initial implementation hook, not yet a true frequency-weighted rare-category sampler. Keep the value modest until category-frequency statistics are wired directly into mask sampling.

### `masking.minimum_random_mask_rate`

- Type: floating point
- Valid range: `0.0`–`1.0`
- Constraint: must not exceed `maximum_random_mask_rate`
- Reference value: `0.10`

Lower bound of the per-row mask rate used in random-subset mode.

### `masking.maximum_random_mask_rate`

- Type: floating point
- Valid range: `0.0`–`1.0`
- Constraint: must be at least `minimum_random_mask_rate`
- Reference value: `0.90`

Upper bound of the per-row mask rate used in random-subset mode. A broad range trains the same model for dense-context imputation and sparse-context generation.

## 7. `training` parameters

Training proceeds in this order:

1. representation and decoder training;
2. residual flow training with the JEPA backbone held fixed;
3. optional low-rate joint fine-tuning.

### `training.representation_epochs`

- Type: nonnegative integer
- Required: yes
- Reference value: `20`

Number of epochs for the JEPA, online tokenizer/encoder, predictor, missingness heads, and heterogeneous value decoders.

Setting this to `0` is supported operationally, but a new model would then train its flow against random, untrained representations. Use `0` only when extending the code to resume an already trained checkpoint.

### `training.flow_epochs`

- Type: nonnegative integer
- Required: yes
- Reference value: `30`

Number of flow-only epochs. The online/EMA JEPA components and heterogeneous decoder remain fixed during this stage.

Set to `0` only for representation-only experiments; unconditional generation will not be meaningful without a trained flow.

### `training.joint_epochs`

- Type: nonnegative integer
- Required: no; defaults to `0`
- Reference value: `5`

Number of end-to-end fine-tuning epochs after flow training. All trainable online modules, the flow, and decoders are optimized together; the target path remains EMA-only.

Use a much smaller `joint_learning_rate` than the earlier stage learning rate to avoid destroying the learned target space.

### `training.learning_rate`

- Type: positive floating point
- Required: yes
- Reference value: `3e-4`

AdamW learning rate used independently by:

- representation training;
- flow-only training.

Each stage creates a fresh optimizer. The current implementation does not use a learning-rate scheduler.

### `training.joint_learning_rate`

- Type: positive floating point
- Required when `joint_epochs > 0`
- Reference value: `3e-5`

AdamW learning rate for joint fine-tuning. A useful starting rule is one-tenth of `learning_rate`.

### `training.weight_decay`

- Type: nonnegative floating point
- Required: yes
- Reference value: `0.01`

AdamW weight decay used in all stages. It is applied using PyTorch's default parameter grouping, including biases and normalization parameters in the current implementation.

### `training.gradient_clip_norm`

- Type: positive floating point
- Required: yes
- Reference value: `1.0`

Clips the global gradient norm after backpropagation and before each optimizer step. This is especially useful for mixture likelihoods and flow training.

### `training.ema_start`

- Type: floating point
- Valid range: `0.0 <= ema_start < 1.0`
- Recommended: `0.99`–`0.999`
- Reference value: `0.996`

Initial momentum for the target tokenizer and encoder. Lower values make the target follow online parameters faster.

### `training.ema_end`

- Type: floating point
- Valid range: `ema_start <= ema_end < 1.0`
- Recommended: `0.999`–`0.99999`
- Reference value: `0.9999`

Final EMA momentum. Representation training moves from `ema_start` to `ema_end` using a cosine schedule. Joint fine-tuning uses `ema_end` directly.

### `training.lambda_jepa`

- Type: nonnegative floating point
- Required: yes
- Reference value: `1.0`

Weight of masked target-embedding cosine loss during representation and joint training.

### `training.lambda_decode`

- Type: nonnegative floating point
- Required: yes
- Reference value: `1.0`

Weight of the average heterogeneous observed-value negative log-likelihood. Numerical and categorical column losses are averaged by column so one column does not dominate solely due to its raw scale.

### `training.lambda_missing`

- Type: nonnegative floating point
- Required: yes
- Reference value: `0.5`

Weight of missing-state binary cross-entropy. Increase it when generated conditional missingness is poor; decrease it if missingness overwhelms value reconstruction.

### `training.lambda_constraint`

- Type: nonnegative floating point
- Required: no; defaults to `0.0`
- Compatibility reference: `0.0`
- Suggested experimental range: `0.01`–`0.1`

Weight of differentiable invalid-probability penalties for supported logical rules.
`conditional_missing` penalizes mass assigned jointly to its trigger category and a
non-missing target. A `derived_mapping` penalty is also available when both columns
are discrete. The default is zero so constrained inference does not silently change
an existing training objective. Compare fidelity as well as violations when tuning it.

### `training.lambda_flow`

- Type: nonnegative floating point
- Required: yes
- Reference value: `1.0`

Weight of residual rectified-flow loss during joint fine-tuning only. Flow-only training optimizes the unscaled flow loss.

## 8. `sampling` parameters

### `sampling.flow_steps`

- Type: positive integer
- Required: yes
- Smoke value: `4`
- Full-training reference: `32`
- Typical evaluation range: `16`–`64`

Number of fixed Euler steps used to integrate the learned residual velocity field from Gaussian noise to target residuals.

- Fewer steps: faster sampling, larger integration error.
- More steps: slower sampling, usually better approximation until quality saturates.

The value is used for the preview generated after training and as the default for `tabjepa-sample`. Sampling can override it with `--flow-steps` without retraining.

## 9. `output` parameters

### `output.directory`

- Type: path string
- Required: yes
- Reference value: `artifacts/adult`

The training command creates this directory and writes:

- the model checkpoint;
- `preview.csv`, containing eight unconditional sample rows after constraint repair.

Artifact directories are ignored by Git.

### `output.checkpoint_name`

- Type: filename string
- Required: yes
- Reference value: `checkpoint.pt`

The checkpoint contains:

- all online, EMA, predictor, flow, and decoder weights;
- fitted reversible preprocessing state;
- schema metadata;
- learned relationship matrix;
- training configuration.

Do not reuse the same output filename for simultaneous experiments.

## 10. Sampling command overrides

The generation CLI reads model and preprocessing settings from the checkpoint:

```bash
tabjepa-sample \
  --checkpoint artifacts/adult/checkpoint.pt \
  --rows 1000 \
  --output outputs/adult-synthetic.csv \
  --device auto \
  --flow-steps 32 \
  --seed 17
```

To condition every generated row on the same class or feature values, pass a JSON
object. Any subset of modeled columns may be supplied:

```bash
tabjepa-sample \
  --checkpoint artifacts/adult/checkpoint.pt \
  --rows 1000 \
  --conditions '{"income": ">50K", "hours-per-week": 40}' \
  --output outputs/adult-conditional.csv
```

To supply different conditions per row, use a partial CSV whose headers are modeled
schema columns. Its number of rows determines the output size, and `--rows` must be
omitted. A blank CSV cell is an explicit missing-value condition, while a column
omitted from the CSV is synthesized.

| CLI argument | Meaning |
|---|---|
| `--checkpoint` | Required trained checkpoint path |
| `--rows` | Positive number of synthetic rows; default `100`, or inferred from `--conditions-csv` |
| `--output` | Output CSV path; default `outputs/synthetic.csv` |
| `--device` | `auto`, `cuda`, `mps`, or `cpu`; default `auto` |
| `--flow-steps` | Optional override of `sampling.flow_steps` |
| `--seed` | Sampling seed; default `17` |
| `--max-rejection-attempts` | Resampling attempts after an unresolved hard violation; default `10` |
| `--conditions` | JSON object of column/value conditions, broadcast to all requested rows |
| `--conditions-csv` | Partial condition CSV with one row per generated row; mutually exclusive with `--conditions` |

Changing architectural parameters in a YAML file does not change an existing checkpoint. Sampling reconstructs the architecture using the configuration embedded in that checkpoint.
Condition columns and values are checked against that embedded schema. Unknown
columns, unseen categories, invalid numeric values, non-nullable missing values, and
out-of-domain or mutually inconsistent conditions fail before sampling. Supplied
conditions are immutable during decoding and constraint repair.

Hard rules implied by supplied context are applied before decoder sampling when
possible: deterministic values and structural missingness are forced, while invalid
categorical choices are masked. Residual violations are explicitly repaired where
allowed, validated again, and then handled by bounded rejection sampling. Exhausting
the attempt limit raises an error instead of returning unresolved hard violations.

### Arbitrary-column imputation

Use `tabjepa-impute` when null cells in an existing table should be completed:

```bash
tabjepa-impute \
  --checkpoint artifacts/adult/checkpoint.pt \
  --input inputs/incomplete.csv \
  --output outputs/imputed.csv \
  --device auto \
  --flow-steps 32 \
  --seed 17
```

| CLI argument | Meaning |
|---|---|
| `--checkpoint` | Required trained checkpoint path |
| `--input` | Required CSV containing incomplete modeled rows |
| `--output` | Output CSV path; default `outputs/imputed.csv` |
| `--device` | `auto`, `cuda`, `mps`, or `cpu`; default `auto` |
| `--flow-steps` | Optional override of `sampling.flow_steps` |
| `--seed` | Imputation seed; default `17` |
| `--max-rejection-attempts` | Resampling attempts after an unresolved hard violation; default `10` |
| `--na-value` | Additional token interpreted as null; repeat for multiple tokens |
| `--completions-per-row` | Number of independent joint completions per input row; default `1` |
| `--uncertainty-output` | Optional CSV path for per-unobserved-cell uncertainty statistics |

Every non-null input cell becomes immutable model context. Every null cell—and every
cell in an omitted modeled column—becomes an artificial target and receives a sampled
value. This is a per-cell mask: different rows may have different missing columns.
Observed values and row order are preserved. Schema constraints can intentionally
leave a structurally inapplicable nullable cell missing.

Partially observed row completion is the multi-sample form of this same operation.
For example:

```bash
tabjepa-impute \
  --checkpoint artifacts/adult/checkpoint.pt \
  --input inputs/partial-rows.csv \
  --completions-per-row 20 \
  --output outputs/completed-rows.csv \
  --uncertainty-output outputs/completion-uncertainty.csv
```

When `--completions-per-row` is greater than one, the output includes `source_row`
and `completion` index columns. All originally observed cells repeat unchanged across
alternatives. The uncertainty CSV contains one record per originally unobserved cell:
missing rate, distinct count, numeric moments/range, or discrete mode probability as
appropriate. Multiple completions are sampled jointly across missing columns, so
each alternative represents a coherent row rather than independently filled cells.

## 11. Recommended configurations

### Fast correctness check

Use [`configs/adult-smoke.yaml`](configs/adult-smoke.yaml):

- 512 training rows;
- 128 validation rows;
- 64-dimensional model;
- two context and flow layers;
- one epoch per main stage;
- four sampling steps.

This validates code execution, not model quality.

### First full Adult run

Use [`configs/adult.yaml`](configs/adult.yaml) unchanged as the baseline. Record:

- selected device;
- parameter count;
- wall-clock time per stage;
- validation JEPA, decoder, missingness, and flow losses;
- final synthetic-data fidelity, utility, privacy, and constraint metrics.

### Lower-memory run

Start from the full configuration and change:

```yaml
data:
  batch_size: 64

model:
  embedding_dim: 128
  context_layers: 4
  predictor_layers: 2
  flow_layers: 4
  attention_heads: 4
  feedforward_multiplier: 2
```

Reduce `batch_size` first when memory is the only problem. Reducing model width changes capacity and should be treated as a separate experiment.

## 12. Cross-parameter validation checklist

Before starting a long run, verify:

- `embedding_dim % attention_heads == 0`;
- every layer count and `flow_steps` is positive, unless intentionally skipping a training stage with zero epochs;
- `0 < validation_fraction < 1`;
- `batch_size > 0`;
- `num_workers >= 0`;
- `0 <= dropout < 1`;
- `numerical_rbf_bins >= 2`;
- `continuous_mixture_components >= 1`;
- the four explicit masking probabilities sum to at most `1.0`;
- `0 <= minimum_random_mask_rate <= maximum_random_mask_rate <= 1`;
- `0 <= ema_start <= ema_end < 1`;
- all learning rates and `gradient_clip_norm` are positive;
- all loss weights and `weight_decay` are nonnegative;
- development row limits are removed for a full experiment;
- each experiment uses a distinct `output.directory` or checkpoint name.

The current loader converts values with `int(...)` and `float(...)` but does not yet perform a complete configuration-schema validation before model construction. Invalid combinations may therefore fail inside PyTorch. Follow this checklist when creating a new YAML file.


Follow-up model settings (2026-09-09):

- `model.clean_reconstruction_weight` weights an auxiliary online reconstruction loss. It defaults to 0 and is now 0 in the supplied configs after the September 9 regression.
- `model.flow_dropout` optionally overrides `model.dropout`. The override has been removed from supplied configs to restore the earlier setting.
- `model.flow_solver` accepts `euler` (default) or `heun`. Heun uses two velocity evaluations per step.
- `model.flow_normalize_residuals` defaults to false. Housing and MAGIC enable it: training calibrates residual location and per-coordinate scale on training rows after representation selection. These statistics are checkpointed and reused for generation.
- `model.flow_residual_scale_floor` defaults to 0.05 and must be finite and positive. It bounds amplification of nearly constant latent coordinates.

See [TRAINING_REVIEW_20260909.md](TRAINING_REVIEW_20260909.md) for measured learning curves, best epochs, regressions, and the new diagnostics. Absolute flow losses are not comparable across normalized and unnormalized runs.

Encoder candidates (2026-09-12): `configs/{california_housing,magic_gamma}-encoder.yaml`
provide an explicit alternative to the successful existing configs, with separate output
directories. `model.independent_transformer_init` (default false) independently initializes
transformer layers before copying the EMA encoder. `model.separate_decoder_heads` (default
false) allocates distinct predictor, generative-EMA, and auxiliary clean-reconstruction
heads; sampling uses only the generative head. The candidate leaves head separation false
because it did not win the short representation pilot. It enables clean reconstruction
at .25 and uses faster EMA, while disabling joint training for an initial fixed-latent
comparison. See [ENCODER_REVIEW_20260912.md](ENCODER_REVIEW_20260912.md) for results, costs,
configuration choices, and limitations. These architecture/config choices require training
new checkpoints; the logistic tail sampling fix also works with existing checkpoints.

Flow candidates (2026-09-12): `configs/{california_housing,magic_gamma}-flow.yaml`
raise `training.flow_epochs` from 120 to 240 while retaining the encoder config's
model, loss, learning rate, batch size, and sampling settings. Existing dataset
defaults remain unchanged. This is an experiment, not a demonstrated improvement.

Use `tabjepa-train --config configs/magic_gamma-flow.yaml --flow-from-checkpoint
artifacts/magic-gamma-encoder/checkpoint.pt` on the machine with the latest encoder
checkpoint. This trains a fresh flow, preserves the representation/preprocessor and
saved splits, and skips representation/joint training. `--output-directory` supplies
a distinct destination for control runs. Source and destination checkpoints must
differ. The source CSV must retain its original content and row order. The learning
rate schedule restarts over the new budget; this is not optimizer continuation.
See [FLOW_REVIEW_20260912.md](FLOW_REVIEW_20260912.md) for paired control/candidate
commands, rejected loss experiments, and evaluation criteria.

Generated-fidelity selection (2026-09-13): `configs/*-quality.yaml` use
`training.flow_selection: sample_quality` (default `loss`) and
`flow_quality_interval: 10` (positive integer). Loss controls early stopping;
validation-generated marginal, detection, and strong-pair association errors
select the saved flow checkpoint. These configs match diagnostic sampling to the
128-step/two-refinement production sampler. `association_rows` must be at least 2.

Top-level `flow_source_checkpoint` makes `tabjepa-train --config ...` invoke
flow-only training automatically; `--flow-from-checkpoint` overrides that source.
Use `scripts/run_benchmarks.sh --datasets california_housing,magic_gamma
--config-suffix quality --fail-fast` to run the complete candidate workflow.
The runner now supports `--stage postprocess` (sample + evaluate, never train),
`--config-suffix NAME` (select configs without editing its table), and
`--refinement-rounds N` (sampling override, including zero).
See [FLOW_REVIEW_20260913.md](FLOW_REVIEW_20260913.md) for the evidence and commands.

The benchmark runner passes configured `flow_source_checkpoint` explicitly to
training and checks required source files for every selected dataset before starting
training. It uses `output.checkpoint_name` for sampling and checkpoint-aware evaluation.
Dry runs only print commands and do not create, truncate, or delete run artifacts.
