# Joint structure and decoder-direction dispersion — September 21, 2026

Two sample-level flow objectives are implemented, disabled by default. They address
gaps in the existing latent velocity MSE without changing residual normalization,
representation training, the decoder likelihood, or checkpoint parameters. Their
mechanics are tested; improved end-to-end benchmark scores have **not** been established.

## Measurement on the saved Bank checkpoint

Checkpoint: `artifacts/runs/20260921-002922/checkpoints/bank_marketing/checkpoint.pt`.
CPU, seed 17, 256 training-reference rows and 256 validation rows, zero refinement.
The same initial sampling noise is used at both integration budgets.

| Measurement | Validation oracle | Generated, 32 steps | Generated, 128 steps |
|---|---:|---:|---:|
| Decoder readout std ratio | 1.0090 | 0.9146 | 0.9189 |
| Latent coordinate std ratio | reference | 0.9717 | 0.9760 |
| Decoder readout second-moment error | 0.00671 | 0.05275 | 0.05068 |
| Decoder joint probability error | 0.00558 | 0.01097 | 0.01078 |
| Joint normalized-residual effective rank | 27.32 | 50.96 | 50.46 |

The readout ratios compare to the training oracle; latent coordinate ratios compare
to validation residuals. These are different coordinates and references, not an
exact decomposition of the decoded variance deficit. Oracle readout spread close to
one and materially higher generated moment errors support a flow mismatch beyond
finite-reference differences on this checkpoint. Increasing 32 to 128 steps only
slightly changes it. This is one seed and a small diagnostic sample, not a confidence
interval or proof of the mechanism on every dataset.

The same 256-row, seed-17 check on **Online Shoppers** at 128 steps gives latent
coordinate spread **0.9919**, readout spread **0.9711** (validation oracle **1.0031**),
and joint residual rank **45.96** versus real **28.92**. Its joint probability error
is **0.00741** versus the oracle's **0.00445**, and readout second-moment error is
**0.02511** versus **0.00924**. The same pattern is present but the readout contraction
is smaller. The JSON is `artifacts/diagnostics/decoder-moments-shoppers.json`.

Effective rank is entropy rank of the centered covariance in **normalized residual
coordinates**. All columns are flattened together for joint rank; the real median
per-column rank here is 4.84. This is a different statistic from historical raw
per-column covariance ranks and pooled L2-normalized embedding ranks. The generated
joint rank is higher, consistent with excess variance in directions outside the
dominant real subspace. Diagonal scaling preserves algebraic rank; the old comment
claiming it makes the residual full-rank was corrected.

Reproduce, or repeat with larger samples/seeds and other checkpoints:

```bash
.venv/bin/python scripts/diagnose_flow_moments.py \
  --checkpoint artifacts/runs/20260921-002922/checkpoints/bank_marketing/checkpoint.pt \
  --csv data/bank.csv --metadata metadata/bank_marketing.yaml \
  --rows 256 --flow-steps 32 128 --seed 17 \
  --output artifacts/diagnostics/decoder-moments-bank.json
```

The script uses saved training and validation indices. It requires the unchanged
source CSV and matching metadata; old checkpoints have row counts but no source
content hash. It excludes test rows. Metadata paths may differ across machines.

## What changed

**Joint probability matching.** Each categorical column contributes its valid-category
probabilities; each numeric column contributes exact integrated probabilities over
16 equal-width encoded bins. Reflection/truncation and the zero atom follow the
sampler. Nullable columns append missingness and multiply value probabilities by
the observed probability. Reserved category codes and reconstructed derived columns
are excluded. Products of probability blocks across columns describe expected
contingency tables under the decoder's conditionally independent draws. The loss
matches these tables and marginal probabilities to those of real training latents.
It can detect broken categorical and mixed pairs with identical marginals.

**Readout moment matching.** This matches the mean and complete within-column second
moment of decoder readouts: centered valid-category logits, numeric mixture logits,
means, clamped log-scales, and applicable zero/missing logits. Common softmax logit
offsets are removed. One scalar normalizes the total readout variance per column;
there is no whitening or amplification of individual low-variance eigenvectors.
Second moments of the full readout vector can penalize covariance mismatch along
decoder directions even when coordinate-wise latent variance is unchanged.

Both use **actual noise-to-data ODE samples**, not single-time denoising endpoint
predictions. The latter are conditional means and generally have less variance than
the target distribution; forcing their moments to match would target the wrong
quantity. Sampling runs in eval mode with gradients enabled. Activation checkpointing
recomputes velocity evaluations during backward; the flow stays in eval mode through
that recomputation. Normal inference still uses `sample()` under `no_grad`.

**Finite-batch correction.** For any feature `f`, the squared difference between its
sample mean and a fixed reference mean contains an extra `Var(f) / n` term. Minimizing
it naively can reward variance reduction. `moment_errors` subtracts the unbiased
estimate of that term, also for outer-product features, yielding the distinct-row
U-statistic. This removes that bias with respect to the fixed empirical reference.
Negative individual estimates are expected and must not be clamped. Finite reference
error and optimizer noise remain.

## Controlled experiments

All options and defaults are listed in
[CONFIG_INSTRUCTION.md](CONFIG_INSTRUCTION.md#optional-decoder-moment-objectives-september-21).
Run a zero-weight control, a joint-only candidate, then a readout-only candidate with
the same representation, split, flow initialization seed, selection protocol and
budget. Enabling the extra sampling changes subsequent RNG consumption, so these
are matched-seed experiments, not identical minibatch/noise trajectories. Use more
than one training seed before promoting either setting. Combine them only after
measuring the individual effects.

Use validation for selection and the existing held-out test reports for final scores.
Read categorical/mixed retention, numeric std ratios and boosted detection AUC, along
with oracle and generated decoder diagnostics. Preserve the existing marginal and
utility checks. The reference is the **oracle decoder distribution**, so the objective
cannot correct information already lost by the representation/decoder.

These losses match only marginal and pairwise statistics. Numeric bins are before
inverse preprocessing, rounding, constraint repair and refinement. Raw-scale tail
variance and higher-order dependencies still require the existing evaluation suite.
The readout loss is a proxy in fixed head coordinates, not a direct decoded variance
loss; weakly used mixture components can also contribute. Reference statistics from
2048 rows may miss rare groups; increase that setting where needed. Dense joint
moment matrices have quadratic memory cost in the total probability-feature count.

No baseline config was enabled, and no long benchmark retraining was run. The two
new losses are experimentally motivated changes, not a measured quality win yet.

## Verification

All **24 targeted tests pass** (22 sample-moment tests and two flow-only round-trip
variants). Ruff passes for changed implementation files, the diagnostic script and
the new test module; `git diff --check` passes. The full suite reports the same 12
failures independently reproduced against the untouched code, described below.

Targeted tests cover integrated probabilities versus Monte Carlo samples for both
boundaries and zero inflation, missingness/reserved categories, exact U-statistic
equivalence, broken joints with unchanged marginals, directional contraction with
unchanged latent variances, Euler/Heun integration and checkpointed gradients, config
validation, and a flow-training/checkpoint round trip preserving non-flow parameters
and data splits. Existing checkpoints load without a format change.

An exact enumeration of a two-point generator also verifies that the expected
auxiliary gradient expands a contracted distribution and is zero at the true scale,
without the variance penalty introduced by naive squared sample means.

The pre-existing focused suite has 12 failures reproduced against untouched `HEAD`:
11 training-pipeline tests pass floating-point state indices into an embedding, and
one numeric-boundary test expects an edge-mass ratio above 2.5 but observes 1.72 in
this environment. These are separate from the new objective tests.
