# Evaluation protocol

Run `scripts/run_benchmarks.sh --datasets adult` for the complete protocol on Adult. The default uses 5,000 synthetic rows per dataset and 50,000 for Credit Card Fraud to include more rare events. `--rows` overrides every selected budget. The split comes from the training config. The benchmark generation and evaluation seed defaults to 17.

## Reference and provenance

Use one untouched test split for reporting. The default split seed is 17, with 80% training, 10% validation and 10% test. Heart Disease, Forest Fires and Palmer Penguins use 70%, 15% and 15%. The split is row-level, including for datasets with dates. Smoke runs cap these splits. Only training rows furnish donors. Validation chooses the checkpoint.

Before scoring, the runner verifies source and metadata digests, split positions and test contents. The generation report binds the synthetic CSV and checkpoint by SHA-256. It records the generation seed, plan, donor count, use per block, repair and rejection counts. The evaluator retains this information on a rescore and records its own seed. Files without a checkpoint cannot establish training overlap or a verified reference.

```bash
RUN=$(cd artifacts/runs/latest && pwd -P)
scripts/run_benchmarks.sh --from-run "$RUN" --stage evaluate --datasets adult --detection-repeats 20
```

This writes a separate run. Use `--stage postprocess` to generate new samples first. To score the saved Adult CSV directly, use the evaluator.

```bash
D="$RUN/adult"
.venv/bin/tabjepa-evaluate --checkpoint "$D/checkpoint.pt" --metadata "$D/metadata.yaml" \
  --real "$D/holdout.csv" --generated "$D/synthetic.csv" \
  --output artifacts/requests/adult.eval.json
```

## Compare final target matching

To repeat the Bank Marketing and Online Shoppers experiment on a CUDA server, use the original run containing both checkpoints. Run this from the checkout with the original source CSVs available.

```bash
bash scripts/compare_target_matching.sh artifacts/runs/20261218-171918-976554 --gpus auto
```

The script runs `--stage postprocess` for both matching modes with seeds 17, 18 and 19. Each pair uses the same frozen JEPA weights, training donors, sample budget and real holdout. Each seed also sets the evaluator's random draws. The script creates six new runs, advances `artifacts/runs/latest`, and prints the path to a combined 12-row `artifacts/target-matching-*/summary.csv`. It leaves the original runs intact. Use `--device cpu` in place of `--gpus auto` for a CPU run.

Compare `synthetic_train` (balanced accuracy) and `target_assoc_mae` within each dataset and seed. Check `overall`, `boosted_auc`, validity and training overlap as well. Three seeds measure generation variability for one checkpoint. They do not measure retraining variability. Keep this exploratory comparison separate from the original eleven-dataset ranking.

The default `--target-matching auto` uses logistic matching for unconditional sampling with exactly one discrete target, fully observed with two classes in the training rows, in its own final block after the predictors. All other cases use vector matching. Use `--target-matching vector` to reproduce the original method or `--target-matching logistic` to require eligibility. The run manifest records the requested mode. Each generation report and summary row records the method used. Rescoring preserves that choice, including vector matching for older reports without the field.

Logistic matching fits a balanced logistic regression on training donors' target-masked vectors and labels during sampling. It uses the decision score to pair the final block. Earlier blocks, donor permutation, repairs and screening are unchanged. It needs no JEPA retraining or baseline reruns. Rescoring an existing CSV alone cannot change the generated labels.

The Bank Marketing and Online Shoppers comparison above includes seed 17. Generate and evaluate the other four classification datasets with the same seed and their original row budgets.

```bash
scripts/run_benchmarks.sh --stage postprocess --from-run artifacts/runs/20261218-171918-976554 \
  --datasets adult,creditcard_fraud,heart_disease,magic_gamma --seed 17 --gpus auto
```

## Read the report

Start with `summary.md` or `summary.csv` and inspect each `synthetic.eval.json`. **Overall** averages the available values of four equally weighted components.

| Component | Calculation |
| --- | --- |
| Univariate fidelity | Average column quality. Each column combines 80% distribution similarity and 20% missing-rate similarity. Numeric similarity uses one minus KS distance. Categorical similarity uses one minus total variation. |
| Association fidelity | One minus mean absolute difference across pairwise association strengths. The measures are absolute Pearson correlation, Cramér’s V and correlation ratio according to column type. |
| Detection quality | `1 − abs(2 × AUC − 1)` using mean logistic detector AUC when repeated. |
| Constraint validity | Fraction of rows with no reported rule or domain violation, including soft rules. |

The default uses 20 draws for the cross-validated linear detector, with equal class counts and at most 20,000 combined rows per draw. The summary prefers `overall_quality_resampled`. `overall_quality` uses the first draw. AUC near 0.5 means little distinguishability for that detector. Inspect the boosted detector separately for nonlinear differences. The spread across detector draws describes sampling and fold variability within one saved table.

**Retention** averages the share of each real association retained for pairs above 0.2 on the reference. Each share is capped at one. Check the bias-corrected report for small tables, plus per-column tail statistics and class prevalence. A near-perfect aggregate can hide a missing rare class.

**Utility** fits the same predictor on real training rows and on generated rows, then tests each on the saved real holdout. Balanced logistic regression reports balanced accuracy for classification and ridge regression reports RMSE for regression. Skipped tasks include a reason in the JSON. Fraud smoke runs may lack a positive example.

Keep this train-on-synthetic, test-on-real comparison separate from overall quality. It measures how well a particular task transfers to real data. A single predictor cannot establish usefulness for other targets or learners. The real reference uses all labeled training rows, so its sample size can differ from the synthetic budget. Compare synthetic methods at the same budget. For imbalanced classes, check per-class precision and recall alongside balanced accuracy. For regression, compare RMSE within datasets and use R² to put errors in context. See [NeurIPS 2023 on synthetic data utility](https://proceedings.neurips.cc/paper_files/paper/2023/file/6aa9a05b929fb08ff46a58cab6cf860d-Paper-Datasets_and_Benchmarks.pdf).

Three additional diagnostics in the benchmark summary help explain a gap between overall quality and utility. None changes the composite.

| Field | Interpretation |
| --- | --- |
| `target_assoc_mae` ↓ | Mean absolute error in association strength between the selected target and each predictor. Uses the same sampled matrices as association fidelity, with no threshold or diagonal. Inspect `associations.target.largest_errors` for up to five predictors. Strengths can miss sign reversals and interactions. |
| `zero_rate_mae` ↓ | Mean absolute difference in exact-zero frequency across count and continuous fields. Rates use all rows, including missing rows in the denominator. Dates are excluded. Tables without zero values can score perfectly on this diagnostic. |
| `corrected_retention` ↑ | Retention after small-sample correction of numeric and mixed-type associations. The threshold is applied to the corrected real matrix, so the set of pairs can change. |

Missing comparisons are blank. A target with no predictors has no target association error. A table without count or continuous fields has no zero-rate error.

**Disclosure checks** include training matches across full rows and across predictors, with real test matches for context. Investigate unique records and donor reuse before any release. Neither utility nor disclosure is included in overall quality.

## Choose an appropriate test

- Use the unconditional protocol for the main benchmark and [baseline runs](baselines/README.md).
- For conditional generation, verify fixed fields and evaluate the remaining fields against a holdout cohort satisfying those same conditions. Report the cohort size and support. The CLI rejects automatic whole-holdout scoring with conditions.
- For [imputation](IMPUTATION.md), measure recovery only where deliberately hidden truth was observed.
- For variability across fitted models, repeat complete runs with distinct `--training-seed` values. For generation variability, change `--seed` on `postprocess`. Rows from a permutation batch are dependent, so independent-row bootstrap intervals can misstate uncertainty.
