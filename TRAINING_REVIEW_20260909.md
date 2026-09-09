# Follow-up on run 20260909-182444

The losses are learning, but the generated joint distribution regressed. The previous
changes did not deliver the intended improvement. Increasing the epoch count alone is
not a sufficient response to these results.

## What the logs say

Both runs' logs are in their `logs/` subdirectories. These files are ignored by Git and
were missed by the default `rg --files` search during the first review. The earlier
statement that no training logs were available was incorrect.

| Dataset | Representation selected | Flow selected | Joint selected | Joint stopped |
|---|---:|---:|---:|---:|
| California Housing | 38 / 40 | 60 / 60 | **0** | 5 / 30 |
| MAGIC Gamma | 35 / 40 | 60 / 60 | **0** | 5 / 30 |

Epoch zero means the pre-joint checkpoint was restored, not that no training occurred.
The rollback safeguard worked. Both joint stages ran five epochs and all were worse
than their starting point on the selection objective.

- **Housing representation:** validation numeric loss decreased from 14.3628 to 10.2706
  at selected epoch 38. The model learns, then levels off late in the budget.
- **MAGIC representation:** the corresponding decrease was 15.5584 to 10.9940 at epoch
  35. It stopped after five later non-improving epochs. More representation epochs at
  these settings are not supported by this run.
- **Housing flow:** unconditional validation MSE decreased from 1.1524 to .2101.
  Validation association retention improved only from 13.32% to 21.41%.
- **MAGIC flow:** unconditional validation MSE decreased from 1.1371 to .2000, while
  validation retention went from 15.22% to 13.07%. A smaller latent MSE is demonstrably
  not sufficient to establish better generated associations.
- **Joint:** Housing's validation numeric loss rose from 10.2706 to 11.7449; MAGIC's
  rose from 10.9940 to 12.4697. Training numeric losses decreased over those joint
  epochs. This divergence is consistent with overfitting and/or online/EMA decoder
  mismatch; the existing combined losses cannot distinguish them. The new logs can.

Both flow stages selected their last epoch. They exhausted the optimization budget;
that does not establish convergence. With the configured cosine schedule the next LR
at that point is approximately .000015. The next two full configs allow 120 flow epochs
rather than stopping the experiment at 60, with early stopping retained.

## Generated-data comparison

| Dataset / metric | 20260907-150011 | 20260909-182444 |
|---|---:|---:|
| Housing strong-pair retention | 42.0% | 23.0% |
| Housing relative utility | .7492 | .6373 |
| Housing detection AUC (closer to .5 is better) | .6204 | .5604 |
| MAGIC strong-pair retention | 53.5% | 10.3% |
| MAGIC relative utility | 1.0096 | 1.0021 |
| MAGIC detection AUC | .5785 | .6794 |

Housing's aggregate score increased despite weaker associations and utility because its
detection score improved. MAGIC's nearly unchanged utility also hides severe association
loss. Neither aggregate alone is an adequate success criterion. These are bundled changes
at one seed, so the results cannot isolate clean reconstruction, dropout, masking, and
solver effects individually.

## Changes made

1. **Rollback of unproven defaults.** All configs now disable the auxiliary clean
   reconstruction objective (`clean_reconstruction_weight: 0`). The flow dropout override
   is removed, restoring the backbone's configured dropout, as in the earlier run.
   The clean objective remains available for controlled experiments. Corrected masking,
   Heun integration, and the joint rollback safeguard remain.
2. **Normalize latent residuals before flow matching.** Housing and MAGIC configs (full
   and smoke) enable `model.flow_normalize_residuals`. After selecting representation
   weights, a streaming pass over training rows measures the unconditional residual's
   mean and per-column, per-dimension standard deviation. The flow learns
   `z = (target - prediction - mean) / scale`, with the inverse applied after sampling.
   Context conditioning and the target mask are unchanged. Scale is floored at .05;
   statistics are saved in the checkpoint and remain fixed during flow/joint training.
   No validation or test rows fit these statistics.
3. **Separate validation loss components.** `predictor_decode_*`, `target_decode_*`,
   and (when enabled) `clean_decode_*` now expose which decoder path is improving.
   Existing aggregate loss weights retain their meaning; diagnostic terms are detached
   and do not add another optimization loss.
4. **True-target reconstruction diagnostic.** `oracle_assoc_retention` and
   `oracle_assoc_error` decode real validation EMA embeddings without running the flow.
   If these are poor, investigate encoder/decoder reconstruction. If they are good while
   generated retention is poor, investigate flow transport. These are reconstruction
   diagnostics, not synthetic quality scores or theoretical upper bounds. They never
   use the test split and are not added to checkpoint selection.
5. **Visible selection decisions.** Each epoch logs its selection score, best score,
   best epoch, next LR, and whether the configured epoch budget was reached.

The available local checkpoints in `artifacts/california-housing` and `artifacts/magic-gamma`
contain the older configs, not those of the supplied September 9 run. Diagnostics on these
older checkpoints decode true validation embeddings with approximately **81.2% Housing**
and **91.0% MAGIC** retention. That shows substantial loss occurs after true-target
reconstruction in the older models; it cannot establish the bottleneck in the new checkpoint.
The new per-epoch diagnostics will make that distinction directly on the next run.

For the older MAGIC checkpoint, a 2,048-training-row calibration measured latent standard
deviations from .113 to 1.899, with median .543. Unscaled squared error assigns very unequal
importance to these coordinates. Normalizing their units addresses this directly; it is
not equivalent to simply increasing the flow loss weight or the number of flow steps.

## Validation

- Full test suite: **101 passed**. Ruff passes for changed Python files.
- Tests cover normalized loss/sampling consistency, checkpoint restoration of fitted
  statistics, variance flooring, and streaming training-statistic calibration, in addition
  to the earlier masking and joint rollback tests.
- Housing and MAGIC smoke runs completed representation, calibrated flow, and two joint
  epochs, saved checkpoints, reloaded them, and sampled finite outputs successfully.
- A bounded controlled MAGIC pilot compares raw and normalized flow coordinates using the
  same frozen older encoder/decoder, 2,048 training rows, identical flow initialization
  within each pair, 180 unconditional optimization steps, and 512 generated rows at 32
  Heun steps, zero flow dropout, and no refinement. This isolates flow normalization;
  it is not a full benchmark or a test of the new September 9 checkpoint.

| Initialization seed | Raw retention | Normalized retention | Raw association error | Normalized error |
|---|---:|---:|---:|---:|
| 31 | 23.4% | 34.4% | 0.3642 | 0.3190 |
| 47 | 20.5% | 28.4% | 0.3703 | 0.3330 |
| 59 | 18.6% | 23.6% | 0.3826 | 0.3588 |

Only initialization varies across these paired repeats; training data, minibatch/noise
sequence, and sampling seed are shared. These are small early-training experiments,
not independent full dataset runs. No test rows enter fitting or scoring.


Pilot script, JSON results, and logs are under `artifacts/diagnostics/20260909-followup/`.
Run the pilot from the repository root with
`PYTHONPATH=src .venv/bin/python artifacts/diagnostics/20260909-followup/pilot.py 47`.
Smoke checkpoints are in `/tmp/tabjepa-followup-smoke/`.

The next full run should use Housing and MAGIC again, preserving the current splits and
sample counts. Compare true-target and generated retention alongside utility and marginals.
Normalization changes the units of flow MSE, so its absolute value must not be compared to
the old unnormalized loss. The pilot and smoke tests do not establish a full-quality win.
