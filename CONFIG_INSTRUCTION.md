# TabJEPA-Flow Configuration Instructions

This document describes every configuration parameter currently supported by the training pipeline. The reference configuration is [`configs/adult.yaml`](configs/adult.yaml), while [`configs/adult-smoke.yaml`](configs/adult-smoke.yaml) is a small integration-test configuration.

Run a configuration with:

```bash
source .venv/bin/activate
tabjepa-train --config configs/adult.yaml
```

Standard YAML paths are resolved against the project root containing `configs/`; absolute paths are also supported. Run the benchmark commands from the repository root.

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

## 2. Current reference configuration

All seven standard dataset configs share one recipe: up to 160 representation epochs and
800 flow epochs under a plateau-triggered anneal (see `training.lr_schedule`), no joint
stage, normalized residuals, reflected numeric boundaries, shared decoder heads,
independent transformer initialization, clean reconstruction weight 0.25, flow weight
averaging, and sample-quality checkpoint selection. Epoch counts are **maxima**: each
stage anneals and stops once its selection metric plateaus.

The latest benchmark results are summarised in the README; how each setting was arrived
at — including the changes that were tried and reverted — is recorded in the review
documents at the repository root, of which
[MODEL_REVIEW.md](MODEL_REVIEW.md) is the most complete.
All full and smoke configs explicitly set split/validation seed 17 and training
seed 42. Direct training therefore uses the same seeds as the latest benchmark.

Data paths, split fractions, relationship neighborhoods, batch sizes and output
folders remain dataset-specific. Heart Disease keeps batch 32 and 15% validation/test
splits; Credit Card Fraud keeps batch 512. The other full configs use batch 256.
Heart Disease also selects its flow on the latent loss (`flow_selection: loss`,
`association_rows: 0`): its validation split is 45 rows, so a sample-quality score on it is
noise. It keeps `flow_ema_decay: 0.999` as of September 20 — averaging is compared on the
validation loss there, so loss selection no longer means no averaging.
`configs/heart_disease-small.yaml` is an untested capacity candidate for it (~1.4M
parameters against the shared 11.1M, for 212 training rows); run it with
`--config-suffix small` and compare before adopting.

Every full config uses `flow_ema_decay: 0.999` (September 18) -- the averaged flow beat the
raw weights at all 25 quality evaluations of the Adult run, usually by about 2x on the score,
and 0.99 at ~102 steps per epoch averages over roughly one epoch where 0.999 averages over ten.
Smoke configs retain reduced capacity and row limits, one epoch per active stage,
and 4-step/one-round generation while exercising the same new model features.

Every YAML explicitly declares its numeric likelihood settings. Six datasets use
`legacy` / `quantile`; Online Shoppers uses `output_mixture` / `output_precision`
following the paired review. This is the only dataset-specific model-objective
exception. All declare `numeric_boundary: reflect` (September 18; see the numeric
objectives section). Each smoke config uses the same likelihood choices as its full config.
Keep data paths, batch sizes, split fractions, relationship neighborhoods and
smoke row limits dataset-specific. Existing output paths are retained; use
`--isolate-checkpoints` to preserve earlier weights when benchmarking.

```yaml
# Current benchmark recipe promoted from the September 13 quality experiments.
# Trains representation then frozen-backbone flow; no source checkpoint required.
# Dataset paths, split fractions, batch size and relationship_top_k stay dataset-specific.
seed: 17
device: auto
data:
  csv_path: data/adults.csv
  metadata_path: metadata/adult.yaml
  validation_fraction: 0.1
  test_fraction: 0.1
  batch_size: 256
  num_workers: 0
  relationship_top_k: 6
model:
  zero_inflated_likelihood: legacy
  numeric_likelihood_bins: quantile
  numeric_boundary: reflect
  flow_normalize_residuals: true
  flow_residual_scale_floor: 0.05
  clean_reconstruction_weight: 0.25
  flow_solver: heun
  embedding_dim: 192
  context_layers: 6
  predictor_layers: 3
  flow_layers: 6
  attention_heads: 6
  feedforward_multiplier: 4
  dropout: 0.1
  numerical_rbf_bins: 32
  continuous_mixture_components: 5
  relationship_bias_strength: 1.0
  separate_decoder_heads: false
  independent_transformer_init: true
masking:
  all_mask_probability: 0.3
  single_target_probability: 0.1
  group_mask_probability: 0.1
  rare_target_probability: 0.05
  minimum_random_mask_rate: 0.1
  maximum_random_mask_rate: 1.0
training:
  seed: 42
  flow_ema_decay: 0.999
  flow_selection: sample_quality
  flow_quality_interval: 10
  lr_schedule: plateau_anneal
  representation_epochs: 160
  representation_anneal_epochs: 30
  flow_epochs: 800
  flow_anneal_epochs: 120
  flow_quality_patience: 6
  joint_epochs: 0
  learning_rate: 0.0003
  joint_learning_rate: 3.0e-05
  weight_decay: 0.01
  gradient_clip_norm: 1.0
  warmup_fraction: 0.03
  min_lr_fraction: 0.05
  early_stopping_patience: 8
  ema_start: 0.99
  ema_end: 0.999
  lambda_jepa: 1.0
  lambda_decode: 1.0
  lambda_decode_numeric: 1.0
  lambda_decode_categorical: 1.0
  lambda_missing: 0.5
  lambda_constraint: 0.0
  lambda_flow: 1.0
  association_rows: 2000
  association_flow_steps: 128
  association_refinement_rounds: 2
  lambda_association: 0.0
sampling:
  flow_steps: 128
  refinement_rounds: 2
output:
  directory: artifacts/adult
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

Use `cpu` when debugging backend-specific numerical behavior or when deterministic comparison with a CPU baseline is more important than speed. An explicit CUDA index (`cuda:1`) is accepted for placing two runs on two GPUs by hand.

Two further optional top-level keys are documented in their own sections below:
`float32_matmul_precision` (TF32) and `deterministic` (deterministic kernels). Both
default to the behaviour that produced the committed benchmark numbers.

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

### Optional numeric likelihood corrections

These two independent model options affect training only. Their defaults preserve
the existing objective, checkpoint compatibility, and sampling behavior:

```yaml
model:
  zero_inflated_likelihood: legacy  # legacy | mixture | output_mixture
  numeric_likelihood_bins: quantile  # quantile | output_precision
  numeric_boundary: reflect          # truncate | reflect
```

- `zero_inflated_likelihood: output_mixture` fits the explicit zero atom plus
  logistic mass that actually decodes to the same output. Unrounded continuous
  zeros normally have zero logistic mass; nearby positive values cannot substitute
  for them. Rounding, clipping, and fitted endpoint plateaus are accounted for.
  Nonzero smoothing bins exclude any interval belonging to the atom.
- `mixture` preserves the first experiment's smoothing-bin treatment for
  reproducibility. It can underfit exact continuous zeros; use `output_mixture`
  for new corrected-objective experiments. `legacy` preserves the original
  gate-only zero objective. None of these options changes fixed-weight sampling.
- `numeric_likelihood_bins: output_precision` integrates over the encoded interval
  that inverse preprocessing rounds to the target output. It applies to counts
  and continuous features with declared `decimal_places`, including signed
  `log1p` transforms, ties, and clipped endpoints. Features without declared
  output precision keep quantile smoothing. The fitted grids are rebuilt from
  the saved preprocessor; no learned parameters or checkpoint format changes
  are introduced.
- `numeric_boundary` (September 18) decides what happens to logistic mass outside the
  encoded range `[-1, 1]`. `truncate` -- the historical behaviour and the code default,
  so checkpoints saved without the key decode as trained -- renormalizes inside the
  range. That is one-sided for a *shifted* component: when the flow's per-cell error
  pushes a sharp component's mean to 1.03, essentially all of its truncated mass lands
  within a scale of 1.0, while the shoulder value it came from sat at 0.97. Interior
  shifts cancel; edge shifts pile up. Run `20260917-193720` showed 2-6x the real mass
  in the outer 1/256 bins on essentially every numeric column, shoulders at 63-82% of
  real, and a gradient-boosted real-vs-synthetic detector at AUC 0.77-0.97 while the
  linear detector read ~0.53; a numpy replay of the mechanism reproduces those ratios
  from the measured per-cell error alone. `reflect` folds the mass back through the
  edge instead (draw on `[-3, 3]`, fold once), which is exact for a uniform marginal:
  fold(U ⊛ noise) = U for any symmetric noise narrower than the range, so the flow's
  error can move a value but cannot distort the encoded marginal. The likelihood sums
  over the bin's three preimages and divides by the mass on `[-3, 3]`, so training and
  sampling still agree exactly; an edge point mass (a top-coded maximum, a zero atom) is
  still representable by a sharp component centred on the edge. **All configs now set
  `reflect`**; `truncate` remains for the ablation.

To enable both corrections in an experimental config, set `output_mixture` and
`output_precision`. Start with separate ablations of each option against the
unchanged standard config, using a distinct output directory to preserve the
baseline checkpoint. Train representation and flow again; changing these options
does not improve samples from already-trained weights. Loss values across these
objectives are not directly comparable. Select using validation sample quality
and confirm marginals, zero rates, tails, associations, and utility before
promoting an experiment. The paired seed-42/123 review retains both corrections
for Shoppers and restores Bank's legacy likelihoods because its utility fell at
both seeds. All seven datasets' full/smoke configs explicitly use training seed
42 and split seed 17. The other five datasets retain their established objectives. The paired
wrapper and baseline YAML copies have been removed; completed run directories
retain their effective configs and checkpoints. See [MODEL_REVIEW.md](MODEL_REVIEW.md).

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

### `training.lr_schedule`, `*_anneal_epochs` (September 18)

- `lr_schedule`: `cosine` (code default, the historical behaviour) or `plateau_anneal`
  (all full configs).
- `representation_anneal_epochs`, `flow_anneal_epochs`, `joint_anneal_epochs`: positive
  integers, required for each stage that runs under `plateau_anneal`, and smaller than
  that stage's epoch budget. Reference values: 30 / 120 / (joint is off) — raised from 20 / 60
  after run `20260918-195538` put the best flow epoch at the end of the 60-epoch anneal on all
  four datasets, the anneal alone removing 15-30% of the remaining quality score.

Under `cosine` the decay is laid out over the whole epoch budget, so the budget *is* the
schedule: any early stop lands at a high learning rate, and a budget generous enough to
be safe is spent in full on every dataset whether or not it converged. Run
`20260918-130942` hit both budgets -- representation best epoch 58-60 of 60 on four
datasets, flow quality still improving at 240 of 240 on four -- and the only remedy the
cosine schedule offers is a larger budget that costs hours where it is not needed.

`plateau_anneal` separates the two decisions. After a short warmup (15% of one anneal)
the learning rate holds at its peak for as long as the stage's *selection* metric keeps
improving. When that metric has stalled for its patience -- `early_stopping_patience`
epochs for the representation and joint stages and for a loss-selected flow,
`flow_quality_patience` quality evaluations for a sample-quality-selected flow -- the
rate follows one cosine down to `min_lr_fraction` over `*_anneal_epochs` and the stage
stops. If the remaining budget is exactly one anneal, the anneal starts regardless, so
every run ends with a decay phase (where most of the flow's sample quality has been
gained) and no run pays for epochs after convergence. Selection still restores the best
epoch it saw in either phase. The log records `<stage> anneal begins epoch=E epochs=N
reason=plateau|budget` and `<stage> stop epoch=E ... anneal_reason=...`. With
`flow_quality_interval: 10` and `flow_anneal_epochs: 60` the anneal ends on an
evaluation epoch, so the final annealed weights are scored.

### `training.representation_epochs`

- Type: nonnegative integer
- Required: yes
- Reference value: `160` (a maximum under `plateau_anneal`; was `60` under `cosine`). Run
  `20260918-195538` stalled at epochs 48-97 and annealed to 67-116.

Number of epochs for the JEPA, online tokenizer/encoder, predictor, missingness heads, and heterogeneous value decoders.

Setting this to `0` is supported operationally, but a new model would then train its flow against random, untrained representations. Use `0` only when extending the code to resume an already trained checkpoint.

### `training.flow_epochs`

- Type: nonnegative integer
- Required: yes
- Reference value: `800` (a maximum under `plateau_anneal`; was `240` under `cosine`). Run
  `20260918-195538` stalled at epochs 291-441 and annealed to 350-500.

Number of flow-only epochs. The online/EMA JEPA components and heterogeneous decoder remain fixed during this stage.

Set to `0` only for representation-only experiments; unconditional generation will not be meaningful without a trained flow.

### `training.joint_epochs`

- Type: nonnegative integer
- Required: no; defaults to `0`
- Reference value: `0`

Number of end-to-end fine-tuning epochs after flow training. All trainable online modules, the flow, and decoders are optimized together; the target path remains EMA-only.

Use a much smaller `joint_learning_rate` than the earlier stage learning rate to avoid destroying the learned target space.

### `training.learning_rate`

- Type: positive floating point
- Required: yes
- Reference value: `3e-4`

AdamW learning rate used independently by:

- representation training;
- flow-only training.

Each stage creates a fresh optimizer with linear warmup and, depending on `lr_schedule`, either a cosine decay laid over the whole budget or a plateau-triggered anneal to the configured floor.

### `training.joint_learning_rate`

- Type: positive floating point
- Required when `joint_epochs > 0`
- Reference value: `3e-5`

AdamW learning rate for joint fine-tuning. A useful starting rule is one-tenth of `learning_rate`.

### `training.weight_decay`

- Type: nonnegative floating point
- Required: yes
- Reference value: `0.01`

AdamW weight decay used in all stages. Biases, normalization gains and embedding/token parameters are excluded from weight decay.

### `training.gradient_clip_norm`

- Type: positive floating point
- Required: yes
- Reference value: `1.0`

Clips the global gradient norm after backpropagation and before each optimizer step. This is especially useful for mixture likelihoods and flow training.

### `training.ema_start`

- Type: floating point
- Valid range: `0.0 <= ema_start < 1.0`
- Recommended: `0.99`–`0.999`
- Reference value: `0.99`

Initial momentum for the target tokenizer and encoder. Lower values make the target follow online parameters faster.

### `training.ema_end`

- Type: floating point
- Valid range: `ema_start <= ema_end < 1.0`
- Recommended: `0.999`–`0.99999`
- Reference value: `0.999`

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


## Optional: determinism

`deterministic` is an optional top-level key, alongside `device`, default `false`. When
true, training requests deterministic kernels via
`torch.use_deterministic_algorithms(True, warn_only=True)` and disables cuDNN
benchmarking. `warn_only` is deliberate: several ops here have no deterministic CUDA
implementation, and a warning naming them is more useful than a crash mid-run.

It is off by default because the benchmark numbers in this repository were produced
without it and enabling it changes kernel selection. It is worth enabling when a
comparison must be exactly repeatable, and worth knowing about regardless: seeding alone
does **not** make a CUDA run bit-reproducible here. Two runs of identical source and
configuration at the same training seed reproduced `magic_gamma` and
`california_housing` (one discrete column each) exactly, but diverged from the first
epoch on `adult`, `online_shoppers` and `bank_marketing` (9-10 discrete columns), ending
0.6, 5.6 and 9.1 points apart in association retention. Sampling and evaluation are
separately reproducible from their `--seed` alone, because they draw from explicit CPU
generators.

## Optional: float32 matmul precision

`float32_matmul_precision` is an optional top-level key, alongside `device`. It takes
`highest` (the default, and PyTorch's: true fp32 matmuls), `high` (TF32 on Ampere and
later), or `medium`. `tabjepa-sample` and `tabjepa-impute` inherit whatever the
checkpoint was trained with, so generation matches training unless a config overrides it.

It is off by default deliberately. On an H200 the model is small — ~11M parameters over
~30 tokens per row — so a training step is dominated by kernel-launch and Python overhead
rather than arithmetic, and what arithmetic remains runs at fp32 rates: run 20260917
measured 46 ms per step at batch 256, against roughly 17 ms of ideal fp32 work and 3 ms of
ideal TF32 work. `high` is therefore the largest single per-step speedup available. It
also changes numerics, so a run using it is not bit-comparable with the existing chain —
which is a decision for whoever is comparing runs, not a default. Set it once, for a run
where the chain is already breaking for another reason.

## Current model and selection settings

- `model.clean_reconstruction_weight`: 0.25 in supplied configs; code default 0.
- `model.independent_transformer_init`: true in supplied configs; code default false.
- `model.separate_decoder_heads`: false; predictor and generative heads remain shared.
- `model.flow_normalize_residuals`: true. Statistics are calibrated on training rows.
- `model.flow_residual_whitening`: **false everywhere — tried on September 19 and reverted.**
  It rotates each column's residual into the principal basis of its training covariance before
  scaling. The motivation was sound (per-dimension scaling matches D marginal variances, not
  the covariance) but the premise was not: it assumed the residual had effective rank ~40-75 of
  192, a figure that belongs to *pooled, L2-normalized* target embeddings. The per-column
  residual covariance has effective rank **2.5-3.3**, because a column's target embedding is
  dominated by that column's own value. Whitening it produces ~3 unit-variance axes and ~189
  pinned at `flow_residual_scale_floor`, so the flow's objective is spent collapsing null
  directions: run `20260919-203732` lost 30-45 points of association retention on all four
  datasets while `oracle_assoc_retention` and `oracle_std_ratio` showed the representation and
  decoder untouched. Calibration now raises on a spectrum this degenerate rather than producing
  it. Per-dimension scaling keeps the normalized residual full-rank and well conditioned
  (fitted scales 0.039-2.19), which is why it works.
- `model.flow_layers`: 6 and `model.flow_dropout`: unset (the model dropout, 0.1). Depth 8 and
  dropout 0.0 were bundled with whitening in that same reverted run and were never evaluated
  on their own; if retried, change one at a time against the `20260919-010038` baseline.
- `model.flow_residual_scale_floor`: 0.05; finite and positive.
- `model.flow_solver`: `heun`; full configs use 128 integration steps.
- `model.flow_dropout`: optional override; omitted to use the model dropout.
- `training.flow_selection`: `sample_quality`; code default `loss` remains available.
- `training.flow_quality_interval`: 10 for full runs, 1 for smoke runs.
- `training.association_rows`: 2,000 for full runs, 64 for smoke; capped by validation size.
- Diagnostic integration steps and refinement match sampling: 128/2 full, 4/1 smoke.
- `training.lambda_association`: 0; sample-quality selection uses its separate score.
- `training.lambda_constraint`: 0 in this common recipe; synthesis still enforces schema constraints.

Sample-quality selection balances marginal error, detection error, and strong-pair
association error on validation data. Each quality evaluation also logs
`sample_std_ratio` (September 18): the geometric mean over numeric columns of the sampled
batch's standard deviation on the *encoded* axis divided by the validation split's. It
does not enter selection. It reads 1.0 for a generator that neither shrinks nor inflates
and is independent of the inverse transform and of tail shape; run `20260918-130942`
showed raw-space std ratios of 0.6-0.95 on every dataset once the boundary pile was
gone, and this is the number that says during training whether that is happening. On run
`20260918-195538` it climbed to 0.93 by epoch ~120 and then held there for 200+ epochs at
peak rate, rising only during the anneal (to 0.95-0.96) -- a ceiling of the trained flow,
not undertraining, and not the weight average (raw weights scatter around the same mean).
Two companions partition it: `flow_residual_std` (the flow's own normalized-residual
spread on its unconditional pass; calibration makes the real value 1.0) and
`oracle_std_ratio` (the decoder's spread when fed real target embeddings, computed once
per flow stage). Flow at 0.93 with oracle at 1.0 puts the shrinkage in the flow; the
converse puts it in the decoder or target encoder. The sample-quality winner is restored before
saving. The two trackers selected the same epoch in the latest run; their agreement
does not establish a selection-rule gain.

**Representation-stage selection (September 18).** `_generation_score` now adds the
decoder's loss on real *target* embeddings (`target_decode_numeric`,
`target_decode_categorical`, same weights as the unconditional terms). The
unconditional terms score the decoder on a constant predictor output, whose floor is the
binned marginal entropy; they reach it in a dozen epochs and are noise afterwards.
Across the twelve dataset-runs of September 17 the target-decode terms were still
falling at the end of the stage in ten, while the old score's plateau (sd 0.02-0.08)
let `early_stopping_patience: 8` cut the stage at epochs 16, 24, 26 and 30 -- with the
cosine schedule at ~85% of peak. The dataset cut shortest, california_housing at epoch
16 (47 the run before), was the one whose detection AUC and utility regressed. Replayed
on the logs, the new score selects later epochs in every such case and never triggered
patience within a logged window.

**Early stopping under sample-quality selection (September 17).** The latent-loss
patience (`early_stopping_patience`) no longer ends a flow stage whose selection is
`sample_quality`; a loss plateau is logged once as `flow loss plateau ... (not stopping)`.
It used to: on run 20260917 the creditcard flow stopped at epoch 73 of 240 with the
cosine schedule still at 2.5e-4, because the validation loss had reached its high-LR
noise floor, while Adult -- which ran its budget -- took its quality score from 0.075 at
epoch 60 to 0.038 at epoch 210, almost entirely during LR decay. Stopping under a
cosine schedule sized for the full budget always stops at a high learning rate. Use
`training.flow_quality_patience` (default 0 = run the budget) to stop -- or, under
`lr_schedule: plateau_anneal`, to start the anneal -- after that many consecutive
quality *evaluations* (raw and averaged variants counted as one) without a new best; the
full configs use 6, i.e. 60 epochs. Under `flow_selection: loss` nothing changes.

## Running the consolidated configurations

`configs/` contains one full YAML and one smoke YAML per dataset. The experimental
`-encoder`, `-flow`, and `-quality` files have been removed; historical run reviews
retain the experiment history. Use standard filenames and omit `--config-suffix`:

```bash
# All seven datasets, full training -> sampling -> evaluation.
bash scripts/run_benchmarks.sh --training-seed 42 --seed 17 --isolate-checkpoints

# All seven reduced pipeline checks.
bash scripts/run_benchmarks.sh --smoke --training-seed 42 --isolate-checkpoints --bootstrap 0

# Regenerate and evaluate an existing isolated run; replace <run-directory>.
bash scripts/run_benchmarks.sh --isolate-checkpoints --stage postprocess --out <run-directory>
```

Standard configs contain no `flow_source_checkpoint`: they fit preprocessing and
representation, then train the flow with the representation fixed. This supports
new datasets without any experimental checkpoints. It is not bitwise equivalent
to the former flow-only run because initialization/random-number order differs.

For an explicit flow-only experiment, pass `--flow-from-checkpoint` to
`tabjepa-train` and use a different output directory. Alternatively, a custom
config can set top-level `flow_source_checkpoint`; the runner passes it explicitly
and checks all required sources before training. `--config-suffix NAME` remains
available for user-created variants, but is unnecessary for the supplied configs.

`--skip-existing` reuses checkpoints at the configured destination regardless of
which recipe produced them; omit it for the first run with the promoted settings.
`--stage postprocess` never trains. `--refinement-rounds N` changes sampling only.
Dry runs print commands without creating or modifying artifacts. The runner uses
`output.checkpoint_name` for sampling and checkpoint-aware evaluation.

The measured results motivating this rollout, and every later change, are recorded in
[MODEL_REVIEW.md](MODEL_REVIEW.md). The September 14 section below adds a
raw-versus-averaged flow comparison; no new architecture changes are enabled.

## Flow stability and training replicates (September 14)

### Optional decoder moment objectives (September 21)

The frozen-backbone flow stage now supports two independent, **experimental**
sample-level losses. Both default to zero; existing configs and checkpoint sampling
are unchanged. See [FLOW_MOMENT_REVIEW.md](FLOW_MOMENT_REVIEW.md) for measurements,
the objective, limitations, and an ablation protocol.

| Training setting | Default | Meaning |
|---|---:|---|
| `flow_sample_joint_weight` | `0.0` | Match decoder probability marginals and cross-column contingency tables. |
| `flow_sample_readout_weight` | `0.0` | Match decoder readout means and full within-column second moments. |
| `flow_sample_interval` | `32` | Apply the auxiliary gradient every N optimizer steps, starting at step zero. |
| `flow_sample_steps` | `128` | Differentiable ODE steps; start with the same value used at inference. |
| `flow_sample_rows` | `128` | Maximum generated rows per auxiliary update, capped at the current batch size. |
| `flow_sample_reference_rows` | `2048` | Maximum training rows used once to fit the frozen oracle reference. |
| `flow_sample_bins` | `16` | Equal-width encoded numeric bins for joint probabilities. |
| `flow_sample_start_epoch` | `1` | First epoch eligible for auxiliary updates. |

Weights must be finite and nonnegative. Rows, reference rows and bins must be at
least two; other integer settings must be positive. A one-row final training batch
skips the auxiliary update. The reported `sample_joint` and `sample_readout` losses
are bias-corrected estimates and can be negative on individual batches.

The weights apply **per auxiliary update**, with no interval multiplier. Increasing
the interval reduces both cost and average auxiliary influence. The objectives run
only in `train_flow`, not in representation or joint training. They use a frozen
decoder copy and training-only reference latents; validation/test rows never define
the objective. Generation is unconditional with zero refinement rounds, uses the
configured Euler/Heun solver in eval mode, and checkpoints velocity activations.
This increases training cost substantially when enabled, but adds no sampling cost
or saved model parameters. A smaller integration budget should be validated against
the deployed budget to avoid learning a correction specific to a coarse solver.

For separate first ablations, try joint weight `1.0` with readout weight `0.0`, and
readout weight `0.1` with joint weight `0.0`. These are starting points, not validated
benchmark settings. Preserve the baseline model/normalization settings and select
on sample quality. Use `--flow-from-checkpoint` with a distinct output directory to
reuse the representation and split; that command initializes a **new flow**, so run
a matching zero-weight control too.

`training.flow_ema_decay` is 0.999 in the supplied full configs (0.99 in smoke). It must
be in `[0, 1)`; 0 disables averaging. Raw and averaged flow weights compete and the winning
ordinary flow weights are saved. This averages flow parameters, not encoder/decoder
parameters or residual calibration statistics. Logs identify the selected
`variant=raw|ema`; the optimizer budget is unchanged either way.

**Both selection rules support it (September 20).** Under `flow_selection: sample_quality`
the two variants are compared on the sampled quality score at the quality interval, which
adds sampling cost at those epochs. Under `flow_selection: loss` they are compared on the
same validation loss the stage already selects on, every epoch, which needs no sampling but
runs the validation pass twice. `best` is still updated exactly once per epoch, with the
winning variant installed, so `early_stopping_patience` — and therefore the plateau anneal
trigger — counts as before. It previously refused to run without `sample_quality`, which
denied averaging to `heart_disease`: the one dataset that selects on loss (a sampled score
on its 45-row validation split is noise) and the one with the noisiest gradients in the
suite, at seven optimizer steps per epoch.

`training.seed` optionally overrides training randomness while top-level `seed`
retains split and validation-draw control. Both `tabjepa-train` and the runner accept
`--training-seed`. Runner `--seed` continues to affect sampling/evaluation only.
For controlled training replicates, use `--training-seed 123 --seed 17`, then
`--training-seed 456 --seed 17`. Keep the config split seed fixed. Run folders now
save copies of the input YAMLs and record training seed overrides. They do not create
separate model-checkpoint directories per seed; preserve checkpoints separately if
needed. See [MODEL_REVIEW.md](MODEL_REVIEW.md), and the reproducibility section of the
README for how much two runs at one seed can differ.
