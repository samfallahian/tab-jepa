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
- representation training, residual-flow training, unconditional sampling, and checkpoints.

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
