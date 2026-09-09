# Architecture and training review — 2026-09-09

**Follow-up:** The subsequent full run regressed on joint structure. The .5 clean-reconstruction and zero-flow-dropout defaults below have been rolled back. Read [the follow-up review](TRAINING_REVIEW_20260909.md) for the actual learning curves, selected epochs, corrected log availability, and current configuration. The remainder records the earlier review.

The main weakness is preservation of joint structure, not hard-constraint validity.
The changes below fix a conditional-flow mismatch and add a direct information-preserving
objective. They have passed mechanism tests and short training runs; **a new full benchmark
is needed to establish whether they close the TabSyn/TabularARGN gap**.

## Evidence

Sources: `artifacts/runs/20260907-150011/eval/*.json`, that run's `summary.md`, and
`baselines/output/{tabsyn,tabularargn}/*.eval.json`. Higher is better in this table.
A dash means no evaluation file was present.

| Dataset | JEPA overall | TabSyn overall | ARGN overall | JEPA strong-pair retention | JEPA relative utility |
|---|---:|---:|---:|---:|---:|
| Adult | .9041 | .9394 | .9796 | 67.3% | .9566 |
| California Housing | .8768 | .9903 | .9667 | 42.0% | .7492 |
| Bank Marketing | .8883 | .9759 | .9711 | 36.1% | .8216 |
| Heart Disease | .9196 | .8962 | .8981 | 20.2% | 1.1000 |
| Online Shoppers | .8644 | .9646 | — | 20.7% | .9287 |
| MAGIC Gamma | .9136 | .9873 | .9627 | 53.5% | 1.0096 |
| Credit Card Fraud | .9006 | .9563 | .9746 | 5.3% | .5977 |

Credit Card's whole-matrix association fidelity is .9756 despite 5.3% retention on
strong pairs. Many weak pairs make the aggregate look healthy. Its synthetic-trained
balanced accuracy is .5228 versus .8747 for real-trained, so aggregate fidelity is not
an adequate selection criterion. Heart's utility comparison has only 12 test rows and
should not decide architecture. The historical run reports an unknown source commit;
these files document observed outcomes, not a controlled attribution to today's code.
Some baseline real-trained utility scores differ slightly; compare new runs with identical
splits, evaluator settings, sample counts, and seeds.

## Architecture and failure mechanisms

1. The preprocessor maps numeric columns to a bounded quantile representation and
   encodes categorical values and missing states. Type-aware tokens combine values,
   column identity, feature type, and value state.
2. A relationship-biased transformer encodes visible context. A query decoder predicts
   every column's embedding. The EMA encoder sees the complete real row and supplies
   stop-gradient JEPA targets.
3. A transformer rectified flow models the joint residual between the clean EMA targets
   and context predictions. Generation starts from Gaussian residual noise.
4. Heterogeneous heads independently sample categorical values, discretized logistic
   mixtures, and missingness given the generated embeddings. Derived columns and hard
   constraints are handled after decoding. Refinement re-conditions on generated values.
5. Training has representation, frozen-backbone flow, and joint fine-tuning stages.

**Observed-column leakage in the flow:** previously, all columns' residuals were noised
from their full-row EMA targets, while loss was charged only on masked columns. Flow
self-attention could read the unsupervised observed residuals. Those EMA tokens themselves
contain hidden-column information. Sampling instead evolved Gaussian residuals for every
column, including the unsupervised ones. This mismatch affects conditional generation and
refinement, even when the first synthesis pass is unconditional. Observed residual tokens
are now held at zero during both training and every solver evaluation. Their actual values
remain available through context memory. No extra mask parameter or embedding is needed.

**No direct clean reconstruction gradient:** the decoder previously read clean EMA targets
under `no_grad`, while the differentiable reconstruction path read predictions from masked
context. In an all-mask batch, none of the value embedding modules received a value-learning
gradient. A clean online-encoder reconstruction path now supplies that gradient and feeds
into the same numeric, categorical, and missingness losses. The EMA branch remains frozen.
This complements the predictive task; it does not remove it. The hypothesis is that more
recoverable target embeddings will reduce residual uncertainty in the output heads. The
current tests establish gradient flow, not improved downstream fidelity.

**Integration:** evaluating velocity at a midpoint time while retaining the left-endpoint
state was not a second-order midpoint method. Euler now uses the left endpoint consistently;
optional Heun evaluates a predicted endpoint and averages both velocities. Heun uses two
network calls per step and improves accuracy on the tested state-dependent ODE at equal
compute. Its effect on learned-model fidelity still needs a sampler sweep.

**Joint selection:** epoch zero is now eligible for restoration. Previously joint training
always replaced the incoming flow checkpoint, even if every fine-tuning epoch worsened the
same validation score. This guard protects the validation objective, not every possible
sample quality metric.

## Hyperparameters

All seven full and seven smoke configs now explicitly set:

| Setting | Value | Reason / ablation |
|---|---:|---|
| `model.clean_reconstruction_weight` | 0.5 | Moderate additional supervision; compare 0, .5, 1 on validation. |
| `model.flow_dropout` | 0 | Remove stochastic dropout from velocity fitting; backbone dropout stays unchanged. Compare to the prior .1 (Heart .2). |
| `model.flow_solver` | heun | Proper second-order solver. Compare 64 Heun steps to 128 Euler steps for equal velocity-call cost. |

These are starting candidates, not tuned optima. The clean path adds one encoder pass in
representation/joint training and validation. Its weighted losses are included in
`decode_numeric`, `decode_categorical`, and `missing`; those totals are no longer directly
comparable to historical loss curves. At the unchanged 128 sampling steps, Heun doubles
velocity evaluations. Refinement still multiplies sampling cost by roughly three at two
rounds. Historical configs without the new keys use clean weight 0, the existing dropout,
and Euler. Checkpoint tensor shapes have not changed, but the corrected masking and Euler
timing change sampling behavior; retrain before judging the flow fix.

Other settings were retained deliberately:

- **Width/depth:** 192 dimensions with 6/3/6 layers is already substantial for these table
  sizes. The evidence does not justify adding capacity. After fixing the objectives,
  compare a 96-dimension, 3/2/3 model on Housing and Shoppers to test whether the larger
  model helps held-out structure. Heart's smaller model is sensible, but 212 training
  patients still require repeated seeds and particular attention to memorization.
- **Learning rates:** .0003 and .00003 for joint tuning are reasonable starting candidates.
  No saved per-epoch training logs were present in the supplied run folder, so the
  evaluation files cannot establish whether these rates, patience, or epoch budgets
  are optimal. Compare .0001 and .0003 before increasing epoch limits.
- **EMA:** .996 has a half-life of about 173 updates; .9999 has a half-life of about 6,931.
  Joint tuning uses .9999 throughout. For Heart's roughly 700 joint updates, only about
  6.8% of the final EMA is contributed by those updates. This can leave clean targets
  behind the online encoder; compare joint momentum .999 in a controlled follow-up.
  EMA should be assessed in optimizer updates rather than epochs.
- **Masking:** retain 30% explicit unconditional rows and mixed conditional training.
  Random-subset masks also produce fully masked rows, and singleton relationship groups
  also produce single-target rows, so branch probabilities are not output frequencies.
  Raising rare-target masking does **not** increase the number of minority-class rows
  seen by the optimizer. Credit Card needs class-conditional evaluation and minority
  counts; blindly weighting its classification head could distort prevalence.
- **Mixtures/RBFs:** keep 5 mixture components (Heart 3) and existing RBF counts while
  testing the representation change. More mixture components can improve marginal fit
  but do not by themselves guarantee stronger cross-column dependence.
- **Selection:** keep association weighting as configured instead of tuning it against
  the test results. Credit Card's 2,000-row diagnostic expects only a few fraud rows,
  so it cannot reliably measure fraud-conditional structure. Heart's disabled association
  selection is appropriate for its tiny validation set.

## Validation and next experiment

The full suite passes (98 tests), and Ruff passes for all changed Python files.
Regression tests cover leakage invariance, clamped observed residuals for both solvers,
Heun accuracy against an analytic solution at equal compute, clean-encoder gradients with
all columns masked, frozen EMA gradients, and rollback of harmful joint fine-tuning.
Adult and MAGIC smoke configs completed representation, flow, and two joint epochs on CPU,
including checkpoint save and constrained sample generation. Outputs are in
`/tmp/tabjepa-review-smoke`; logs are in `/tmp/tabjepa-review-smoke.log`.

Four pre-existing test failures were reproduced from HEAD in an isolated source copy:
a mismatched strict zip, random missingness in a value-imputation test, a refinement test
that ignored reconstructed placeholders, and branch-frequency assertions that ignored
other routes to identical masks. Their assumptions were corrected without changing the
production imputation or masking code.

For an attributable quality comparison, run Housing and Shoppers first with fixed splits
and seeds 17/29/43: corrected flow alone (clean weight 0, old flow dropout), then clean
weight .5, then flow dropout 0. Sweep Euler 128 versus Heun 64/128 and refinement 0/2
on validation samples. Select before touching the test split. Report univariate fidelity,
strong-pair retention, detection AUC, utility, and sampling runtime; for Credit Card also
report synthetic fraud prevalence and fraud-conditional distributions. The short smoke
runs are not evidence of a full-quality improvement.
