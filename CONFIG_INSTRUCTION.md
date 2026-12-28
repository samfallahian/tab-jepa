# Training and matching configuration

Each file in [configs](configs) describes one model and its ordered generation plan. A full recipe and its `-smoke` counterpart share the same metadata and matching settings. The [benchmark runner](scripts/run_benchmarks.sh) chooses the recipe and gives it an isolated output directory.

## Run one model

Place `adults.csv` in `data/` and run from the repository root.

```bash
.venv/bin/tabjepa-train --config configs/adult.yaml
.venv/bin/tabjepa-sample --checkpoint artifacts/models/adult/checkpoint.pt --rows 5000 --evaluate
```

Standalone commands reuse the configured directory. Use `--output-directory` on training or `--output` on sampling to keep separate attempts. The default sample, report and evaluation live beside the checkpoint.

## Add a table

Write [metadata](METADATA_INSTRUCTION.md) first. The generator reads [default.yaml](configs/default.yaml), resolves paths and creates a new file. It groups derived fields with their source and places targets last.

```bash
.venv/bin/tabjepa-generate-config --csv-path data/my_table.csv \
  --metadata-path metadata/my_table.yaml --output configs/my_table.yaml
.venv/bin/tabjepa-train --config configs/my_table.yaml
```

To include a table in the suite, add a row budget to [benchmarks.py](src/tabjepa/benchmarks.py), create the corresponding capped smoke recipe and regenerate baseline inputs with `.venv/bin/python -m baselines.make_inputs`.

## Choose a plan

```yaml
matching:
  minimum_group_size: 12
  neighbors: 12
  key_cache_mb: 256
  max_extra_batches: 10
  blocks:
    - [age]
    - [workclass]
    - [fnlwgt]
    - [education, education-num]
    - [marital-status]
    - [occupation]
    - [relationship]
    - [race]
    - [sex]
    - [capital-gain]
    - [capital-loss]
    - [hours-per-week]
    - [native-country]
    - [income]
```

- `blocks` must cover each modeled column exactly once. Each block starts with its prediction target. Additional fields must be determined by that first field on training rows, including missingness. Put dependencies before fields that need them. Order affects both prefix masking and generation.
- `minimum_group_size` controls how finely an unconditional assignment can split. Splitting stops below twice this size or when projections carry too little information. Larger groups allow more mixing. This is no guarantee of anonymity.
- `neighbors` sets the nearest eligible donor count for conditional generation and imputation. Ties can enlarge the pool. A smaller eligible set uses all available donors.
- `key_cache_mb` caps retained prediction arrays per matcher in MiB. Zero disables caching. Active tensors, distances, donor values and temporary arrays need separate memory.
- `max_extra_batches` bounds replenishment after rejected proposals for each mask. Increasing it cannot fix contradictory conditions.

The recipes start at group size 12 and 12 neighbors. Heart uses 5 and 5 for its small sample, Shoppers uses group size 8, and Fraud uses 32 neighbors. These are starting settings. Choose changes on validation data and freeze the plan before reporting test results.

## Fit and select

`seed` controls the data split. `training.seed` controls initialization and optimization. Sampling and evaluation have their own CLI seed. The runner exposes `--training-seed` and `--seed`. Changing the latter leaves the split intact.

`data` sets CSV and metadata paths, fractions, row caps, batching, quantile handling and relationship graph size. `model` defines tokenizer width, Transformer depth, attention heads, relationship bias and auxiliary likelihood heads. Embedding width must divide evenly across attention heads.

`masking` assigns probability to prefix, all-hidden, single-field, relationship-group and rare-category tasks. The remaining mass draws random masks. Their total cannot exceed one. Prefix masks hide whole blocks together.

`training.representation_epochs` limits the only training stage. `plateau_anneal` warms up, waits for validation to stall and decays over `representation_anneal_epochs`. `cosine` provides a fixed schedule. The EMA endpoints control teacher updates. Loss weights control representation prediction, numeric and categorical reconstruction, natural missingness and the optional constraint penalty. Generation enforces hard rules even with `lambda_constraint: 0`.

Review `metrics.jsonl` for training and validation terms, representation diagnostics and final validation. The saved weights come from the best validation selection score. Retrain after changing the schema, order, source or fitted parameters.
