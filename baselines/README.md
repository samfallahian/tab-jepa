# Baseline runs

Use a completed full TabJEPA run as the source of training positions, metadata, test rows, sample sizes and detector settings. The driver fits each requested method in its own environment and scores all outputs with the main Python environment. It writes to `artifacts/baselines/<UTC timestamp>/<model>/`. Each job writes a CSV and an evaluation JSON. The root `run.json` records the source run.

## Fresh runs

From the repository root, pin the benchmark directory before starting other jobs.

```bash
RUN=$(cd artifacts/runs/latest && pwd -P)
.venv/bin/python -m baselines.make_inputs --check
.venv/bin/python scripts/run_baselines.py --run "$RUN" --datasets adult --models ctgan,tabularargn
.venv/bin/python scripts/run_baselines.py --run "$RUN" --datasets adult --models tabsyn \
  --tabsyn-root "$HOME/Sources/tabsyn"
```

Omit `--datasets` to run every dataset in the saved run. Use `--dry-run` to print commands. Errors are reported by job and the driver exits unsuccessfully if any job fails. The TabJEPA smoke recipes do not shorten third-party training schedules.

## When to fit again

Recompute scores under the [current evaluation protocol](../EVALUATION.md) because the sample budgets and validity checks affect the numbers. A fresh fit is the simplest way to establish provenance. Existing synthetic data can be reused when you know it came from the same source, training positions, modeled columns and data preparation, with no test or validation exposure.

```bash
.venv/bin/python scripts/run_baselines.py --run "$RUN" --models ctgan,tabularargn,tabsyn \
  --datasets adult,bank_marketing --reuse baselines/output
```

`--reuse` expects `<directory>/<model>/<dataset>.csv`. It takes a seeded sample without replacement when a file exceeds the budget, rejects short or missing files, and preserves the originals. It verifies the current evaluation split. A CSV alone cannot prove which rows trained the generator. Use these single-job commands to fill gaps in an archive.

```bash
.venv/bin/python scripts/run_baselines.py --run "$RUN" --models ctgan --datasets adult
.venv/bin/python scripts/run_baselines.py --run "$RUN" --models tabularargn --datasets online_shoppers
```

## Environment setup

Install the project in the main environment as described in the [README](../README.md). Create only the additional environments you need. Existing environments can be reused.

```bash
uv venv --python 3.11 .venv-ctgan
uv pip install --python .venv-ctgan/bin/python 'ctgan==0.12.1' -e .

uv venv --python 3.12 .venv-argn
uv pip install --python .venv-argn/bin/python 'mostlyai[local]==6.1.4' -e .
```

TabularARGN uses the local SDK. Its working directory and exported generators can contain sensitive information. CTGAN and TabSyn encode nullable numeric fields with indicators. Dates use epoch days and are restored to their declared CSV representation. The shared postprocessor aligns schemas without applying the matching model’s constraint repairs.

### TabSyn

Use a dedicated, private [TabSyn checkout](https://github.com/amazon-science/tabsyn). The driver overwrites prepared data and metadata for each selected dataset in that checkout and upstream training writes model files there.

```bash
git clone https://github.com/amazon-science/tabsyn.git "$HOME/Sources/tabsyn"
uv venv --python 3.10 .venv-tabsyn
uv pip install --python .venv-tabsyn/bin/python -e . torch torchvision torchaudio \
  icecream tomli tomli-w category_encoders scipy tqdm 'numpy<2' 'pynvml<12'
uv pip install --python .venv-tabsyn/bin/python --no-deps libzero==0.0.8
```

The `zero` import comes from `libzero`. If the checkout passes `verbose=True` to `ReduceLROnPlateau` and PyTorch rejects it, remove that keyword from the scheduler calls in `tabsyn/vae/main.py` and `tabsyn/main.py` inside the clone.

The driver prepares training data, runs `process_dataset.py`, trains the VAE and diffusion model, then samples the requested count. TabSyn draws its own validation subset from the shared training rows. Its preprocessing may retry many splits for rare categories. The driver stops preprocessing after ten minutes and reports the job as failed. Check that the checkout supports the training device before a full run.

## Maintain the recipes

Change the metadata, shared budgets in [benchmarks.py](../src/tabjepa/benchmarks.py) or per-model overrides in [make_inputs.py](make_inputs.py). Regenerate with `.venv/bin/python -m baselines.make_inputs` and run `--check` before training. Use the same revision of these files that produced the benchmark.
