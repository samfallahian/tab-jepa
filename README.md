# TabJEPA

TabJEPA learns how visible fields predict a hidden field, then matches rows in that prediction space to assemble synthetic tables. One fitted model supports unconditional generation, fixed conditions and imputation.

[Read the paper on arXiv](https://arxiv.org/abs/2612.44082) · [Citation](#citation)

**Keep the source CSV available and private.** Sampling reads verified training rows. Checkpoints contain learned information about those rows. Generated data can disclose unusual combinations even after the exact-copy screen.

## Train, generate and evaluate

Use Python 3.10–3.13 and install [uv](https://docs.astral.sh/uv/getting-started/installation/). From the repository root, check that `data/adults.csv` is present and run the following commands. See [Datasets](#datasets) if you need to prepare the file.

```bash
uv sync
scripts/run_benchmarks.sh --datasets adult --smoke --device cpu
scripts/run_benchmarks.sh --datasets adult
```

The smoke run uses capped splits, one epoch and 200 generated rows to check that the pipeline runs. The last command trains Adult from scratch, generates 5,000 rows and evaluates them against the holdout. See `artifacts/runs/latest/summary.md` for the full run results.

Use `--datasets adult,bank_marketing` to select multiple datasets. To run the full suite, provide every CSV listed below and omit `--datasets`. Use `--device cuda` or `--device mps` to select an accelerator, `--gpus 0,1` to schedule one dataset per CUDA device, or `--dry-run` to inspect commands. The wrapper uses the active environment or the local `.venv`. Set `PYTHON` to override it.

## Datasets

Use the CSVs already present in your checkout. For any missing dataset you want to run, use the source linked in the first column and save the prepared CSV in `data/` under the listed filename.

| Dataset | CSV filename in `data/` | Target | Full sample |
| --- | --- | --- | ---: |
| [adult](https://archive.ics.uci.edu/dataset/2/adult) | `adults.csv` | `income` | 5,000 |
| [california_housing](https://www.kaggle.com/datasets/camnugent/california-housing-prices) | `california_housing.csv` | `median_house_value` | 5,000 |
| [bank_marketing](https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset) | `bank.csv` | `deposit` | 5,000 |
| [online_shoppers](https://archive.ics.uci.edu/dataset/468/online%2Bshoppers%2Bpurchasing%2Bintention%2Bdataset) | `online_shoppers_intention.csv` | `Revenue` | 5,000 |
| [magic_gamma](https://archive.ics.uci.edu/dataset/159/magic%2Bgamma%2Btelescope) | `MAGIC_Gamma_Telescope.csv` | `Class` | 5,000 |
| [heart_disease](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) | `heart_disease_cleveland.csv` | `target` | 5,000 |
| [creditcard_fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | `creditcard_fraud_detection.csv` | `Class` | 50,000 |
| [vega_weather](https://vega.github.io/vega-datasets/datasets/weather/) | `vega_weather.csv` | `precipitation` | 5,000 |
| [forest_fires](https://archive.ics.uci.edu/dataset/162/forest%2Bfires) | `forest_fires.csv` | `area` | 5,000 |
| [palmer_penguins](https://allisonhorst.github.io/palmerpenguins/reference/penguins_raw.html) | `palmer_penguins.csv` | `body_mass_g` | 5,000 |

### Prepare missing CSVs

- For Adult, extract `adult.data` from the UCI download. Add `age,workclass,fnlwgt,education,education-num,marital-status,occupation,relationship,race,sex,capital-gain,capital-loss,hours-per-week,native-country,income` as the first line.
- For MAGIC Gamma Telescope, extract `magic04.data` from the UCI download. Add `Flength,Fwidth,Fsize,Fconc,Fconc1,Fasym,Fm3long,Fm3trans,Falpha,Fdist,Class` as the first line.
- For California Housing and Credit Card Fraud, rename `housing.csv` and `creditcard.csv` to the filenames in the table. Use the linked 11,162-row `bank.csv` with a `deposit` column for Bank Marketing. Save the UCI Online Shoppers CSV under its original name.
- For Heart Disease, remove duplicate rows from the linked `heart.csv`, keeping the first occurrence of each row in source order. The resulting CSV has 302 rows.

To regenerate all three weather, forest fires and penguin benchmark CSVs in `data/`, run the repository's [download script](scripts/download_public_benchmarks.py) after setup.

```bash
.venv/bin/python scripts/download_public_benchmarks.py
```

## Find and reuse a run

```text
artifacts/
  runs/<UTC timestamp>/
    run.json  run.log  summary.md  summary.csv
    <dataset>/
      config.yaml  metadata.yaml  metrics.jsonl  run.log
      checkpoint.pt  holdout.csv
      synthetic.csv  synthetic.generation.json  synthetic.eval.json
  smoke-runs/<UTC timestamp>/
  models/<dataset>/              standalone training
  smoke/<dataset>/               standalone smoke training
  baselines/<UTC timestamp>/
  imputation/<UTC timestamp>/
```

Each benchmark invocation gets a new directory. `runs/latest` and `smoke-runs/latest` point to the most recently started run of each kind, including partial runs. Check `summary.md` for failures. Save the resolved path before launching another job.

```bash
RUN=$(cd artifacts/runs/latest && pwd -P)
scripts/run_benchmarks.sh --stage postprocess --from-run "$RUN" --datasets adult --seed 27
scripts/run_benchmarks.sh --stage evaluate --from-run "$RUN" --datasets adult
```

`postprocess` samples and evaluates saved checkpoints. `evaluate` scores saved samples again. Omit `--datasets` to process every dataset in the saved run. `train` and `sample` run individual stages. Sampling only needs the checkpoint, source and metadata. Evaluation also needs the saved holdout.

The sampler and benchmark runner default to `--target-matching auto`. Unconditional samples use logistic matching when a single fully observed binary target occupies the final block by itself. Other tasks, conditional sampling and imputation keep vector matching. Use `--target-matching vector` or `synthesize(..., target_matching="vector")` to reproduce the original method. [Matching protocol](EVALUATION.md#compare-final-target-matching)

## Generate under conditions

The example uses a full run containing Adult. Supply either one JSON object or a partial CSV with a row per request. Every supplied field stays fixed, including an explicit null. Omit a column to generate it.

```bash
RUN=$(cd artifacts/runs/latest && pwd -P)
.venv/bin/tabjepa-sample --checkpoint "$RUN/adult/checkpoint.pt" \
  --conditions '{"education":"Bachelors"}' --rows 100 --output artifacts/requests/adult-bachelors.csv
```

```python
from tabjepa import load_matcher, synthesize

matcher = load_matcher("artifacts/runs/latest/adult/checkpoint.pt")
adults, report = synthesize(matcher, conditions={"education": "Bachelors"}, rows=100, seed=17)
assert adults["education"].eq("Bachelors").all()
```

For different conditions per row use `--conditions-csv requests.csv`. For cells you want filled, use [imputation](IMPUTATION.md). To generate an unconditional sample from one checkpoint, omit conditions and optionally add `--evaluate`. Choose a new `--output` to preserve earlier samples.

## Further reading

- [Architecture and innovation](MATCHING_ARCHITECTURE.md) explains prediction keys, assignment and limitations.
- [Training configuration](CONFIG_INSTRUCTION.md) and [metadata](METADATA_INSTRUCTION.md) cover new datasets.
- [Evaluation](EVALUATION.md) defines the metrics and scoring protocol.
- [Baseline runs](baselines/README.md) covers CTGAN, TabularARGN and TabSyn.
- [Contributing](CONTRIBUTING.md) covers the development setup and bug reports.

Run `uv sync --extra dev` to install the test dependencies, then run `.venv/bin/python -m pytest`.

## Citation

If you use TabJEPA in your research, please cite the paper.

```bibtex
@misc{fallahian2026tabjepa,
  author        = {Hesam Fallahian},
  title         = {{TabJEPA}: Learning Whom to Match for Synthetic Tabular Generation},
  year          = {2026},
  eprint        = {2612.44082},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.44082}
}
```
