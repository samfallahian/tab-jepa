# Baseline comparisons

Third-party synthesisers run on the same seven datasets, trained on the same rows,
generating the same row counts, and scored with the same evaluator as TabJEPA-Flow.

Nothing here is part of the main pipeline. The dependency runs one way only: this
package imports `tabjepa` for the schema, the split and the evaluator, and nothing in
`src/tabjepa` imports anything from `baselines/`.

| Baseline | Model family | Upstream | Verified against |
|---|---|---|---|
| [CTGAN](ctgan/README.md) | conditional GAN | [sdv-dev/CTGAN](https://github.com/sdv-dev/CTGAN) | v0.12.1 |
| [TabularARGN](tabularargn/README.md) | auto-regressive | [mostly-ai/mostlyai](https://github.com/mostly-ai/mostlyai) | 6.1.4 / engine 2.7.0 |
| [TabSyn](tabsyn/README.md) | latent diffusion | [amazon-science/tabsyn](https://github.com/amazon-science/tabsyn) | `main` |

Every API claim in those three files was read from the pinned source, not from prose
documentation. None of this code has been executed — see *Status* at the bottom.

## The comparison protocol

Four things are held fixed so the numbers mean something:

**1. The same training rows.** Every baseline trains on the TabJEPA *training* split —
not the full CSV, and not including the validation rows, which TabJEPA uses only for
early stopping and best-epoch restore. `baselines/common/datasets.py` recomputes that
split rather than reading it out of a checkpoint, so baseline inputs can be prepared
before TabJEPA has been trained. It is a line-for-line reimplementation of
`tabjepa.train._split_indices`, and `verify_against_holdout()` proves it by comparing
the recomputed test split against the `holdout.csv` a real run wrote. Every runner
calls it on startup and prints the result. It currently matches on all seven datasets:

```
split parity OK for adult (3,256 test rows match holdout.csv)
split parity OK for california_housing (2,064 test rows match holdout.csv)
...
```

**2. The same row counts.** 20,000 generated rows, 50,000 for `creditcard_fraud`
whose 0.172% positive rate leaves too few frauds in a smaller sample. Identical to
`scripts/run_benchmarks.sh`.

**3. The same evaluator.** `baselines/common/evaluate.py` calls
`tabjepa.evaluation.evaluate_data` against `artifacts/<dataset>/holdout.csv` at seed
17 — the same reference rows, metric code and seed as a TabJEPA run, so results drop
straight into a table next to `artifacts/runs/latest/summary.md`. It also reports
association retention over the pairs with real association above 0.2, which this
project treats as the headline for joint structure.

**4. Generated output is aligned, not repaired.** `baselines/common/postprocess.py`
fixes harness artefacts (column order, integer dtypes, matching the reference's string
form for float-coded categoricals) but does **not** clip out-of-range values or drop
invented categories by default. Those are real model behaviours and
`constraint_validity` in the evaluation report is where they belong.
`finalize(clip_to_bounds=True)` exists for the opposite framing; say which one you used.

## Missing values: the one place the baselines differ

The three libraries have genuinely different capabilities here, so each gets the
minimum deviation it needs and no more. Handicapping the one that can model nulls, to
match the two that cannot, would measure the harness rather than the models.

| | numeric nulls | discrete nulls |
|---|---|---|
| **TabJEPA-Flow** | native | native |
| **TabularARGN** | native (`has_nan` + null token per encoder) | native |
| **CTGAN** | **hard error** — `InvalidDataError` from `_validate_null_data` | native (null is another one-hot category) |
| **TabSyn** | **silently mean-imputed** — `num_nan_policy='mean'` | native, but only via the literal token `?` |

Where a model would error or destroy the data, `baselines/common/nulls.py` adds a
reversible indicator column:

```
pdays  ->  pdays          (nulls filled with the training median)
           pdays__isnull  (a discrete "0"/"1" column the model treats normally)
```

decoded back to nulls after sampling and dropped. Affected columns:

| Dataset | encoded for CTGAN + TabSyn | native everywhere |
|---|---|---|
| `california_housing` | `total_bedrooms` | — |
| `bank_marketing` | `pdays` | `job`, `education`, `contact`, `poutcome` |
| `heart_disease` | `ca` | `thal` |
| `adult` | — | `workclass`, `occupation`, `native-country` |
| others | — | — |

Report this. It is a real methodological difference: CTGAN and TabSyn are being given
help with missingness that TabJEPA-Flow and TabularARGN do not need.

## Layout

```
baselines/
  make_inputs.py            regenerate every config from metadata/*.yaml
  common/
    datasets.py             registry + the exact TabJEPA split (+ parity check)
    columns.py              schema -> per-baseline column vocabulary
    nulls.py                reversible missingness encoding
    postprocess.py          schema alignment of generated output
    evaluate.py             scoring via tabjepa.evaluation.evaluate_data
  ctgan/        run_ctgan.py         + README.md + configs/<dataset>.json
  tabularargn/  run_tabularargn.py   + README.md + configs/<dataset>.json
  tabsyn/       prepare_tabsyn.py    + sample_tabsyn.py + README.md
                configs/<dataset>.json  (our prep settings)
                info/<dataset>.json     (TabSyn's own data/Info/<name>.json)
  output/       <model>/<dataset>.{csv,run.json,eval.json}      (created at run time)
```

All 28 config files are **generated**, never hand-written:

```bash
python -m baselines.make_inputs           # rewrite them from metadata/
python -m baselines.make_inputs --check   # non-zero exit if any is stale
```

They derive column types, nullability, bounds, the target and TabSyn's index lists
from `metadata/<dataset>.yaml`, so a baseline config cannot disagree with what
TabJEPA-Flow was trained on. Edit the metadata or the override table in
`make_inputs.py` and regenerate; hand edits get overwritten.

## Environments

The three baselines **cannot share a virtualenv** — TabularARGN requires Python
3.11–3.13, TabSyn wants 3.10, and CTGAN pins `rdt`/`scikit-learn` in ways you do not
want resolving against the pipeline under test. Use three, each with an editable
install of this repo so `tabjepa` is importable for the schema, the split and the
evaluator.

`uv` fetches the interpreters too, so none of the three has to be on `PATH` first:

```bash
cd /path/to/tab-jepa
uv python install 3.10 3.11 3.12

# 1. TabularARGN — py3.12
uv venv --python 3.12 .venv-argn
uv pip install --python .venv-argn/bin/python -U 'mostlyai[local]==6.1.4' -e '.[dev]'

# 2. CTGAN — py3.11, torch first so the resolver cannot pick a stale wheel
uv venv --python 3.11 .venv-ctgan
uv pip install --python .venv-ctgan/bin/python torch
uv pip install --python .venv-ctgan/bin/python 'ctgan==0.12.1' -e '.[dev]'

# 3. TabSyn — py3.10 plus the upstream clone, which is a research repo, not a package
git clone https://github.com/amazon-science/tabsyn.git ~/src/tabsyn
uv venv --python 3.10 .venv-tabsyn
uv pip install --python .venv-tabsyn/bin/python torch torchvision torchaudio
uv pip install --python .venv-tabsyn/bin/python -r ~/src/tabsyn/requirements.txt -e '.[dev]'
```

If you already have the three interpreters, `python3.N -m venv .venv-x` plus
`.venv-x/bin/pip install ...` is equivalent — the pins are what matter, not the tool.

**Torch wheels.** The per-baseline READMEs install torch from a CUDA index. On Apple
Silicon there is no CUDA build, so plain PyPI torch (CPU + MPS) is the only option, and
the `torch==2.13.0+cpu` in `tabularargn/README.md` has no macOS wheel at all — use
`torch==2.13.0`. Without a CUDA device everything runs on CPU; budget accordingly,
especially TabSyn's fixed 4000-epoch VAE stage, which has no early stopping.

**`scikit-learn` is the one genuine conflict.** `tabsyn/README.md` asks for
`scikit-learn<1.4` because TabSyn's `src/data.py:308` calls
`OneHotEncoder(..., sparse=False)`, and `sparse` was removed in 1.4. This repo's
`pyproject.toml` pins `scikit-learn>=1.4,<2`, so the two cannot resolve together in one
environment. Either side of the pin is functionally fine here — only TabSyn's SMOTE path
reaches that call and this harness never takes it, and `tabjepa.evaluation` passes
`OneHotEncoder(handle_unknown="ignore")` only. Two ways to settle it:

- **Two environments (preferred).** Leave `.venv-tabsyn` on modern scikit-learn for the
  two wrapper scripts, and give the clone its own 3.10 environment with
  `scikit-learn<1.4` for `process_dataset.py` and `main.py`. The `cd ~/src/tabsyn` in
  *Typical run* is already an interpreter boundary, so this costs nothing.
- **One environment.** Follow the install above with
  `uv pip install --python .venv-tabsyn/bin/python --no-deps 'scikit-learn==1.3.2'`.
  It runs, but leaves `uv pip check` reporting an inconsistent environment.

`.gitignore` matches the literal `.venv`, not `.venv-*`; widen it to `.venv*` before
creating these or all three show up as untracked.

To confirm an environment resolved, without training anything:

```bash
.venv-argn/bin/python -m baselines.make_inputs --check
.venv-argn/bin/python -c 'from baselines.common.datasets import DATASETS, load_dataset, verify_against_holdout
for n in DATASETS: print(verify_against_holdout(load_dataset(n)))'
```

The first exits non-zero if any of the 28 configs has drifted from `metadata/`; the
second prints one `split parity OK` line per dataset, which is the same check every
runner does on startup.

## Typical run

```bash
# CTGAN and TabularARGN are self-contained
python -m baselines.ctgan.run_ctgan               --dataset bank_marketing
python -m baselines.tabularargn.run_tabularargn   --dataset bank_marketing

# TabSyn needs its clone driven in between
python -m baselines.tabsyn.prepare_tabsyn --dataset bank_marketing --tabsyn-root ~/src/tabsyn
( cd ~/src/tabsyn \
  && python process_dataset.py --dataname bank_marketing \
  && python main.py --dataname bank_marketing --method vae    --mode train \
  && python main.py --dataname bank_marketing --method tabsyn --mode train )
python -m baselines.tabsyn.sample_tabsyn --dataset bank_marketing --tabsyn-root ~/src/tabsyn
```

Each runner takes `--stage {all,train,sample,evaluate}`, so a failed evaluation can be
retried without retraining.

## Status

**Not executed.** These files were written from the pinned upstream sources listed
above; none of the three libraries is installed here, so nothing has been run
end to end. What *has* been verified locally:

- every module byte-compiles, and `common/` imports cleanly;
- the split reproduction matches the real `holdout.csv` on all seven datasets;
- the null encode/decode round trip is lossless on `bank_marketing`;
- all 28 generated configs match the metadata, and TabSyn's three index lists form an
  exact partition of the CSV column order for every dataset.

Expect to fix small things on first contact — most likely candidates are the MOSTLY AI
config field names (the SDK ignores unknown keys with only a log warning, which the
runner watches for and reports) and TabSyn's `process_dataset.py` on the
high-cardinality datasets.
