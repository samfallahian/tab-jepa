# Model review — September 15, 2026

> Historical review. Final settings and current commands are in
> [RUN_REVIEW_20260915_175648.md](RUN_REVIEW_20260915_175648.md).
> The experimental configs and wrapper described below have been removed.

**Implementation update:** the first `mixture` experiment has been superseded by
`output_mixture`, which handles exact unrounded continuous zeros separately from
smoothing bins. Bank/Shoppers configs and the paired experiment script now use
that mode. See the follow-up in `RUN_REVIEW_20260915_153307.md` and the runnable
commands in `README.md`; the initial reproduction and implementation history
below remain as evidence for the earlier review.

## Decision

The models merit targeted decoder investigation. The run evidence does **not**
justify replacing the encoder, enlarging the transformers, removing EMA, or
changing the standard sampling recipe. Two reproducible numeric-likelihood
problems deserve isolated experiments before a broader architecture change.

The initial review changed no model implementation, training objective,
configuration, checkpoint, or sampling behavior. The subsequent implementation
is described below. Correcting a training likelihood can change
otherwise successful learned behavior, so correctness alone is not evidence of a
benchmark improvement.

Reviewed the three `RUN_REVIEW_*.md` notes, the earlier model/encoder/flow reviews,
all seven files in `src/tabjepa/models/`, and their training, preprocessing,
checkpoint, and sampling integration.

## Implementation follow-up

Both findings now have independent opt-in implementations:

```yaml
model:
  zero_inflated_likelihood: mixture
  numeric_likelihood_bins: output_precision
```

Omitted options retain `legacy` and `quantile`, respectively. Standard configs
are unchanged. The first option sums the zero gate and weighted logistic bin
mass in log space. The second maps raw rounding boundaries through the fitted
numeric transform, accounts for clipping and constant/tied endpoints, and keeps
quantile smoothing for features without declared precision. Under both options,
the zero atom is assigned to its actual decoded output bin.

The corrected count-10 example assigns approximately **5.41%** probability,
consistent with sampling, and the corrected three-bin zero-inflated example
normalizes to one. Tests cover empirical sampling agreement, extreme logits and
finite gradients, transformed/rounded/clipped outputs, constant columns, unchanged
initialization and sampling, and checkpoint round trips. These are correctness
checks, not evidence of improved full-run benchmark quality. See
`CONFIG_INSTRUCTION.md` for activation and ablation guidance.

Implementation verification: **144 tests pass**, including 19 new regression
cases; changed-file Ruff and `git diff --check` pass. Bank and Shoppers CPU smoke
runs completed representation training, normalized flow training with raw/EMA
selection, checkpoint save/reload, and generation with both corrections enabled.
Reloaded sampling also exercised two refinement passes. Bank used its existing
constraint repairs; Shoppers needed none. Smoke artifacts are under
`/tmp/tabjepa-numeric-likelihood-smoke/`. GPU execution and full benchmark gains
have not been verified. All seven standard configs still match the reviewed
September 15 snapshots.

The findings and reproductions below describe the legacy behavior, which remains
the default so existing runs can be reproduced.

## Findings

### 1. Zero-inflated likelihood omits logistic mass in the zero bin [P2]

Location: `src/tabjepa/models/decoders.py:177–185`, compared with `sample`.

For a zero target, `negative_log_likelihood` counts only the explicit zero gate.
The sampler draws a logistic value and then optionally replaces it with zero.
The logistic branch remains allowed to land inside the bin scored as zero.
Consequently, the zero gate and the numeric-bin probabilities do not together
define the distribution the loss claims to fit.

Let `p` be the zero-gate probability and `q0` the truncated logistic mixture's
probability in the zero bin. The current loss assigns that bin `p`, while the
sampler assigns it `p + (1-p) q0`. For bins that partition the axis, the current
likelihood probabilities sum to `1 - (1-p) q0`, not one.

**Reproduction:** one logistic component, zero projection weights/biases
(mean 0, scale 1, zero gate .5), knots `[-1, 0, 1]`, encoded zero `-1`.
Using the head's three bins:

| Quantity | Zero bin | Middle bin | Upper bin |
|---|---:|---:|---:|
| `exp(-NLL)` | .500000 | .264996 | .117502 |
| Sampler frequency, 200,000 draws, seed 17 | .617145 | .265085 | .117770 |

The loss probabilities sum to **.882498**. This is a mathematical mismatch,
independent of a trained checkpoint. It does not establish how much it affects
the latest runs. Zero-inflated heads occur in Adult, Bank, Shoppers, and Fraud;
it cannot explain Housing's gaps by itself or directly explain Fraud's categorical
Class prevalence shortfall.

**Candidate correction:** for a zero bin, combine the gate and weighted logistic
bin mass using `torch.logaddexp`. Keep the weighted logistic mass for nonzero
bins. Alternatively, a hurdle model would exclude the zero region from its
nonzero component in both likelihood and sampling; mixing those two definitions
is the present problem. Prefer the mixture correction as the smaller experiment,
after settling the output-bin definition below. Introduce it as an explicit
experimental objective with the legacy behavior retained for the baseline.
Test normalized probabilities, extreme logits, finite gradients, and empirical
sampling agreement. Retrain the candidate; do not reinterpret old loss values
as comparable to the corrected objective.

### 2. Numeric likelihood bins are not generally output decoding bins [P2]

Location: `src/tabjepa/models/decoders.py:99–115`, compared with
`src/tabjepa/data/preprocessing.py:496–512`.

`bin_edges` uses midpoints to neighboring quantile knots. Inverse preprocessing
instead interpolates along those knots, inverts the base transform, and rounds to
the feature's declared decimal precision. For a count, its actual output bin is
defined by half-integer boundaries in raw units. Those boundaries need not be
halfway between quantile knots.

**Reproduction:** fit one count feature to `[0, 10, 20]`. Count 10 encodes to 0.
The likelihood integrates over `[-.5, .5]`. The interval that actually rounds to
10 is approximately `[-.05, .05]`, corresponding to raw values 9.5 and 10.5.
With one mean-zero, unit-scale truncated logistic:

- Probability attributed to count 10 by `exp(-NLL)`: **.529993**.
- Frequency of decoded count 10 in 200,000 samples, seed 17: **.054545**.

The difference remains with zero inflation disabled. The existing bin-tiling test
checks adjacent knots and nonnegative loss; it does not check agreement with
actual inverse-transformed outputs. Quantile-width integration can be a deliberate
smoothing objective, but it is not an exact likelihood for these count outputs.
This distinction matters when interpreting low reconstruction losses on the
coupled count columns highlighted in the run reviews.

**Candidate correction:** for features with declared output precision, derive
encoded integration edges from raw rounding boundaries using the fitted forward
transform, including endpoint/clipping behavior. Test count outputs, decimal
precision, nonlinear transforms, ties, and bounded endpoints. Keep the current
smoothing treatment for continuous features without declared precision unless
an independently evaluated alternative is warranted. This changes training and
should be an isolated, opt-in comparison, not a sampler-only patch to old weights.

## What the run evidence supports

| Component | Assessment |
|---|---|
| Encoder / predictor | Preserve. Bank's oracle retention is about 90–92% and Shoppers' about 84%, while generated retention is about 40–43%. This directs investigation downstream without proving which stage loses the information. |
| Normalized residual flow | Preserve normalization, observed-token clamping, Heun 128 steps, and the current capacity. The previously reviewed leakage and solver fixes remain present. |
| EMA / checkpoint selection | Preserve `.99` with raw fallback and sample-quality selection. EMA wins 11/14 validation selections; raw still wins both Heart runs and one MAGIC run. |
| Shared decoder heads | Preserve as the baseline. Separate heads have not established a full-run advantage. Investigate the concrete likelihood mismatches before adding a joint decoder. |
| Refinement | Keep two passes as the baseline and compare on validation. Existing comments that identify decoding as the established cause and refinement as the fix are stronger than the latest evidence supports. |
| Fraud / Heart | Fraud also needs representation and rare-class diagnostics. Heart's 45-row holdout cannot support choosing global architecture changes. |

The two decoder reproductions are mechanism checks, not an attribution of the
observed association loss. The oracle diagnostic already uses stochastic decoding;
high oracle retention argues against assuming that independent output noise alone
explains the much weaker generated structure. Generated latent quality and decoder
uncertainty on those latents can differ from their real-latent counterparts.

## Next experiment that preserves the working baseline

1. Archive each selected checkpoint with its preprocessor/split metadata and
   holdout before training again. Keep the paired training seeds 123 and 42,
   fixed split/evaluation seed 17, and the saved baseline configs.
2. First compare refinement 0 versus 2 on **validation** for Bank and Shoppers,
   with fixed sampling seeds and row counts. In this implementation, `rounds`
   means the number of groups in a single sweep: `rounds=1` hides every generated
   cell and redraws them together. For unconditional synthesis, that is another
   unconditional draw, not an intermediate amount of conditional refinement.
   It can serve as a resampling control, but should not be interpreted as half
   of the current two-group refinement.
3. Decode fixed oracle and generated latents repeatedly with matched decoder
   settings, measuring the variation added by decoding separately from latent
   variation. Track marginals, tails, zero rates, strong-pair errors, and utility;
   increased correlation alone is insufficient. Keep any deterministic decoding
   diagnostic out of the default generation path.
4. Compare each corrected numeric objective separately against the same legacy
   recipe. Retrain representation and flow because a changed decoder objective
   also changes the learned latent space. A joint decoder remains a later
   candidate if these narrower comparisons leave the dependency gap unresolved.
5. Select on validation and report on the untouched test set. Confirm any accepted
   change on an additional untouched training seed/split before promoting it.

## Verification and limits

- All **125 tests pass**; pytest reports two existing warnings in tests.
- Both numeric-likelihood reproductions were run on CPU with the current code,
  using 200,000 samples and a dedicated generator seeded with 17.
- All seven standard YAML configs match the September 15 run snapshots after
  parsing.
- The seven local shared checkpoints are still older seed-17 configurations
  without flow EMA. Neither reviewed run directory contains a `.pt` checkpoint.
  These files cannot substantiate a sampling ablation of the selected seed-123
  and seed-42 models. No full retraining or quality-improvement claim is made.

### Reproduce the two mechanism checks

Run from the repository root:

```bash
.venv/bin/python - <<'PY'
import numpy as np
import pandas as pd
import torch
from tabjepa.data.preprocessing import EncodedTable, TabularPreprocessor
from tabjepa.models.decoders import MixtureLogisticHead
from tabjepa.schema import DatasetSchema, FeatureKind, FeatureSpec

torch.set_num_threads(1)
knots = torch.tensor([-1., 0., 1.])
for inflated in (True, False):
    head = MixtureLogisticHead(1, 1, inflated, knots)
    with torch.no_grad():
        head.projection.weight.zero_()
        head.projection.bias.zero_()
        probabilities = head.negative_log_likelihood(
            torch.zeros(3, 1), knots, -1.
        ).neg().exp()
        draws = head.sample(
            torch.zeros(200000, 1), -1., torch.Generator().manual_seed(17)
        )
    if inflated:
        frequencies = [
            (draws <= -.5).float().mean().item(),
            ((draws > -.5) & (draws <= .5)).float().mean().item(),
            (draws > .5).float().mean().item(),
        ]
        print('Zero-inflated likelihood:', probabilities.tolist())
        print('Sum:', probabilities.sum().item(), 'Sampler:', frequencies)
    else:
        schema = DatasetSchema('toy', (FeatureSpec('n', FeatureKind.COUNT),))
        prep = TabularPreprocessor(schema).fit(pd.DataFrame({'n': [0, 10, 20]}))
        table = EncodedTable(
            draws.numpy()[:, None], np.zeros((len(draws), 1), dtype=np.int64), ('n',)
        )
        print('Count 10 likelihood:', probabilities[1].item())
        print('Count 10 frequency:', (prep.inverse_transform(table)['n'] == 10).mean())
PY
```
