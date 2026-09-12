# Encoder and architecture review — 2026-09-12

The latest full run is a substantial improvement in association retention, but still
falls short of the strongest baselines. The next encoder experiment is available in
`configs/california_housing-encoder.yaml` and `configs/magic_gamma-encoder.yaml`.
Existing dataset configs remain controls. The new configurations require retraining.

## Readout of run 20260909-191602

| Metric | Housing | MAGIC |
|---|---:|---:|
| Final strong-pair retention | 67.9% | 84.3% |
| Previous run retention | 23.0% | 10.3% |
| Original September 7 retention | 42.0% | 53.5% |
| Final relative utility | .8634 | 1.0079 |
| Best representation epoch | 40 / 40 | 40 / 40 |
| Best flow epoch | 120 / 120 | 106 / 120 |
| Best joint epoch | 0 | 28 |
| Validation true-target retention after representation | 80.49% | 90.44% |

Sources are the run's `summary.md` and `logs/{california_housing,magic_gamma}.log`.
Housing's joint stage stopped at epoch 5 and restored epoch zero. MAGIC's flow stage
stopped at 111 and restored 106. Thus another blanket doubling of flow epochs is not
supported. Both representation stages selected their last epoch; the candidate gives
that stage a larger maximum instead.

The supplied evaluation and validation diagnostics measure different rows and sampling
settings. In particular, the association diagnostic uses 32 flow steps versus the final
sampler's 128. Compare trends within a regime rather than subtracting these quantities
as an exact attribution of loss to a component.

## Encoder issues and implementation

**Weak direct value supervision.** Without clean reconstruction, the trainable encoder
learns values primarily by using observed cells to predict other cells. The complete
EMA encoder receives no gradient. In an all-mask batch the value embedding modules
receive no direct value-learning gradient. Information not useful for predicting other
columns can consequently be weakly represented, even though a generator must retain it.

The optional clean reconstruction objective supplies this missing gradient. The candidate
uses weight .25 rather than the unsuccessful .5 experiment and a faster EMA schedule
(.99 to .999 rather than .996 to .9999). At the final EMA rate this changes the half-life
from about 6,931 to 693 updates, reducing the lag between a directly supervised online
encoder and its teacher. These changes are a candidate, not established optimal values.

**Shared decoder objectives.** Added `model.separate_decoder_heads`, default false for
checkpoint compatibility. When enabled, the architecture has three heads:

- Masked predictions train the predictor head.
- All full-row EMA embeddings train the generative head, independently of the mask.
- Clean online embeddings train an auxiliary reconstruction head and the online encoder.

Only the generative head is used for sampling. Auxiliary reconstruction cannot update
its parameters. Both new heads are included in the representation optimizer and saved
with the model configuration. This separates the previously competing prediction and
reconstruction tasks without changing the flow's latent dimensionality. The experiment
below does not establish this option as superior, so the supplied encoder candidates
currently leave it **false**. Enable it for an otherwise identical ablation, not alongside
additional hyperparameter changes.

**Identical transformer layer initialization.** PyTorch constructs these stacks by copying
one layer. The existing layers therefore start with identical parameter values, although
training can subsequently differentiate them. Added `independent_transformer_init` to
initialize every layer separately in the context encoder, predictor, and flow transformer.
The EMA encoder is copied only after online initialization, so teacher and student still
start exactly equal. The option is enabled in the new encoder candidates; existing
configs retain their historical initialization. This removes the initialization concern,
not a demonstrated cause of the full benchmark gap.

**Target dropout immediately after construction.** Freezing parameters did not put the
EMA modules in evaluation mode until a later `train()`/`eval()` call. They now enter eval
mode during construction as well, keeping target encoding deterministic from the start.
The existing training loop already called `train()`, so this correctness fix is not an
explanation for the supplied training results.

**Misleading collapse diagnostics.** Pooling columns can report a healthy standard
deviation even if every row is represented solely by fixed column identities.
`target_within_std` now measures variation across rows within each column. A regression
test demonstrates the failure of the old pooled statistic on precisely this case.
No variance penalty is applied to unconditional predictions: identical all-mask inputs
should produce identical predictions, so such a penalty would demand an impossible task.

## Confirmed decoder sampler fix

The numeric sampler subtracted sigmoid CDFs that could both round to zero or one in a
truncated logistic tail. Its likelihood used stable log calculations, so fitting and
sampling disagreed numerically. A component with mean -2 and scale .05, truncated to
[-1, 1], should put approximately 36.8% of samples above -.95. The previous sampler put
all samples at -1. The symmetric problem occurred at the other boundary.

Sampling now computes both the interpolated CDF and survival probability in log space,
then takes their log ratio. Tests verify both tails against their analytic probability
and reject artificial endpoint piles. This fix applies to existing checkpoints without
retraining. Its prevalence in the latest trained model is unknown: the available local
Housing and MAGIC checkpoint files are older than the run under review.

## Controlled representation pilot

MAGIC: 2,048 training rows, 1,024 validation rows, 20 representation epochs, batch 128,
64 dimensions, context/predictor/flow depths 2/1/2. All arms use independent initialization,
EMA .99 to .999, the same train/validation split and stochastic training seed. Existing
base modules initialize identically; separate heads necessarily introduce extra parameters.
Each arm restores its best aggregate representation checkpoint. No flow was trained;
the measure below decodes real validation target embeddings, not generated flow samples.

| Arm | Clean weight | Separate heads | Target numeric NLL | True-target retention |
|---|---:|---|---:|---:|
| Control | 0 | no | 6.0309 | 8.33% |
| Shared reconstruction | .25 | no | 4.9005 | 42.59% |
| Separate reconstruction | .25 | yes | 4.9218 | 38.79% |

This supports direct encoder supervision in the small experiment. It does **not** establish
that separate heads outperform shared heads, that faster EMA independently helps, or that
either architecture beats the latest full model. The pilot control is much smaller and
less trained than the successful full baseline. The candidate therefore favors shared
reconstruction while exposing separated heads as an ablation.

Script and results: `artifacts/diagnostics/20260912-encoder/pilot.py`, `pilot.log`, and
`pilot-results.json`. Run from the repository root with
`PYTHONPATH=src .venv/bin/python artifacts/diagnostics/20260912-encoder/pilot.py`.
The pilot never uses the held-out test split.

## Hyperparameter choice for the next comparison

| Setting | Existing full control | Encoder candidate |
|---|---|---|
| Representation epochs | 40 | 60 |
| Flow epochs | 120 | 120 |
| Joint epochs | 30 | 0 for this first comparison |
| Clean reconstruction weight | 0 | .25 |
| Separate decoder heads | false | false; true is an explicit ablation |
| Independent transformer initialization | false | true |
| EMA start / end | .996 / .9999 | .99 / .999 |
| Early stopping patience | 5 | 8 |
| Width / depths | 192 / 6-3-6 | unchanged |
| Learning rate | .0003 | unchanged |
| Backbone dropout | .1 | unchanged |
| Mixture components | 5 | unchanged |
| Mask curriculum, flow normalization, sampling | current settings | unchanged |

Joint training is off in the candidate so the improved encoder's latent coordinates stay
fixed while learning the flow. This is an isolation choice, not a claim that joint tuning
is always harmful: MAGIC's latest run selected joint epoch 28. Once a candidate is trained,
compare a joint-enabled run separately. The larger representation budget and new objective
also make this a candidate bundle, not a causal attribution to one parameter.

The new files write to separate `*-encoder` output directories. Start with MAGIC because
the representation pilot used that dataset; then test Housing. Judge generation on
univariate fidelity, strong-pair retention, detection AUC, and utility together. Keep the
successful existing configs for reference rather than treating a pilot as grounds to
replace them. Changing model width, adding an autoregressive decoder, or enlarging numeric
mixtures at the same time would make the result harder to interpret.

## Validation

The full test suite passes (108 tests), and changed Python files pass Ruff. Tests cover
both logistic tails, teacher determinism, within-column collapse detection, independent
initialization with exact EMA copying, auxiliary gradient isolation, and mask-independent
teacher supervision for the separated generative head.

Both encoder smoke runs exercised **separate heads**, representation training, normalized
flow calibration, one joint epoch, checkpoint save/reload, and sampling with refinement.
The current shared-head candidate uses the already-supported shared architecture. Smoke
logs are in `artifacts/diagnostics/20260912-encoder/smoke.log`; temporary checkpoints are
under `/tmp/tabjepa-encoder-smoke/`. Full candidate training and benchmark wins have not
been established locally.
