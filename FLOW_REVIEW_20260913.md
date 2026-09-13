# September 13: select the flow by generated fidelity

Comparison: `artifacts/runs/20260912-224600` versus `20260913-002316`.

| Metric | Housing previous | Housing new | MAGIC previous | MAGIC new |
|---|---:|---:|---:|---:|
| Overall quality (higher better) | .9503 | .9167 | .9413 | .9311 |
| Univariate fidelity (higher better) | .9562 | .9440 | .9404 | .9222 |
| Detection AUC (target .5) | .5272 | .5935 | .5574 | .5743 |
| Strong-pair retention | 67.3% | 71.3% | 80.5% | 84.0% |
| Strong-pair absolute error (lower better) | .2080 | .1831 | .0810 | .0645 |
| Relative utility (higher better) | .8776 | .8900 | 1.0063 | .9927 |

The structure gains are real: strong-pair error falls, and neither run overshoots
any of the real strong-pair association magnitudes. But the marginal distributions
regress, and a classifier can distinguish real from synthetic rows more easily.
Housing's largest marginal regression is median_income (.9623 -> .9113 quality),
followed by median_house_value (.9450 -> .9216). MAGIC's largest regressions include
Fconc (.9368 -> .8932), Fwidth (.9394 -> .9010), and Flength (.9243 -> .8923).

The new selected flow epochs were Housing 196 (early stop 204), MAGIC 239/240.
Latent validation loss improved, but that did not reliably identify better
synthetic tables. More epochs alone are not a sufficient fix.

## Run provenance

The new logs show 60 representation epochs in both datasets. The benchmark runner
ran `tabjepa-train --config ...-flow.yaml`, without checkpoint reuse. The reported
representation selection scores match the previous run exactly at every epoch;
this is redundant encoder work rather than evidence of a different encoder.
However, it was not the intended frozen-checkpoint experiment.

The old `--skip-existing` behavior remains: it can train if the expected destination
checkpoint is missing. Use the new `--stage postprocess` for generation/evaluation
only. It fails on missing checkpoints and never trains.

## Implemented changes

The new `*-quality.yaml` configs reuse the September 12 encoder automatically via
`flow_source_checkpoint`. The CLI honors this config key; an explicit
`--flow-from-checkpoint` overrides it. No encoder/decoder parameters or preprocessing
are refitted. Outputs use separate `artifacts/*-quality` directories.

`training.flow_selection: sample_quality` maintains a second best-checkpoint tracker:

    score = (marginal_error + detection_error + strong_pair_association_error) / 3

Marginal and detection errors reuse the final evaluator's definitions: numeric KS,
categorical total variation, missing-rate fidelity, and cross-validated logistic
regression distinguishability `abs(2 * AUC - 1)`. Strong-pair association error
penalizes over- and undershooting. Retention is logged but is not the selection score.
All three components are bounded errors. Equal weighting is an explicit experiment,
not a guarantee of optimal downstream utility.

Only **validation** rows define this score. No test data or held-out utility models
are used to choose weights. These report comparisons are retrospective diagnostics.
The generated diagnostic rebuilds derived columns but omits final constraint repair,
so it is a proxy for shipped data quality, not an exact reproduction of the full CLI.

The new configs sample at epochs 1, 10, 20, ..., plus the terminal epoch, with fixed
random numbers, 2,000 rows (capped by validation size), Heun 128 steps and two
refinement rounds. This fixes the prior 32-step diagnostic versus 128-step delivery
mismatch. Detection fitting adds CPU cost, while sampling every tenth epoch bounds
GPU overhead. The 240-epoch budget, optimizer, architecture, and flow objective stay
unchanged. Loss still controls early stopping; the fidelity winner is restored for
saving. Logs distinguish `flow loss_best_epoch` from the final `flow best_epoch` and
print `flow_quality selection` plus all component errors.

Legacy configs default to `flow_selection: loss` and preserve prior behavior.

## Run the new candidate

On the training machine, with the original unchanged CSVs and September 12
`artifacts/{california-housing,magic-gamma}-encoder/checkpoint.pt` present:

```bash
scripts/run_benchmarks.sh \
  --datasets california_housing,magic_gamma \
  --config-suffix quality \
  --fail-fast
```

This performs flow-only training, generation, evaluation, and retention bootstraps
in a timestamped `artifacts/runs/` directory. No dataset-table edits are needed.
Verify the training log starts with `flow_only source=...`, and compare both selected
epochs and held-out scores with the September 13 run. The source checkpoint's exact
saved train/validation/test indices are retained.

After training, regenerate artifacts safely with:

```bash
scripts/run_benchmarks.sh \
  --datasets california_housing,magic_gamma \
  --config-suffix quality --stage postprocess --fail-fast
```

A cheap, separate sampling diagnostic on the existing longer-flow checkpoints is:

```bash
scripts/run_benchmarks.sh \
  --datasets california_housing,magic_gamma \
  --config-suffix flow --stage postprocess --refinement-rounds 0 --fail-fast
```

That tests whether repeated conditional refinement contributes to marginal drift.
It is a hypothesis, not a measured fix; keep its run separate from the quality
selection experiment. `--refinement-rounds 1` allows the intermediate comparison.
The output directory in the selected config must match the checkpoint location.

## Verification and limits

112 tests pass, including a deliberate case where latent MSE improves every epoch
but sampled fidelity degrades: the earlier fidelity winner is restored exactly.
Tests cover marginal-shift detection and rejection of missing selection references.
The real MAGIC smoke run selected quality epoch 2 while loss selected epoch 3,
reloaded the saved checkpoint, and retained all encoder/decoder state and splits.
Shell syntax, changed-file Ruff, and runner dry runs pass; postprocess emits no
training command and passes the requested refinement count through.

The latest full checkpoints are not present locally, so a full-size quality gain
has not been demonstrated. Finite validation samples and repeated checkpoint
selection can overfit these diagnostics. Keep held-out evaluation and multiple-seed
confirmation before applying this setting to the remaining datasets.
