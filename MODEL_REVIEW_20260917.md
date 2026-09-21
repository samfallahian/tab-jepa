# Code and run review — September 17, 2026

Scope: run `artifacts/runs/20260917-123251/` against the three baselines in `baselines/output/`,
the forty commits since the baseline harness landed (`c2dd1bf..7648fee`), and the run review
`RUN_REVIEW_20260917_123251.md`. Everything quantitative below was recomputed from the run's own
`synthetic/*.csv`, `checkpoints/*/holdout.csv` and `logs/*.log` with the shipped torch-free
modules (`tabjepa.association`, `tabjepa.data.preprocessing`); nothing is taken from the review
on trust. Torch is not importable in the sandbox this was written in, so the torch-dependent
tests were written but not run — `pytest` still needs to run locally (see "Verification").

Two defects were found and fixed, one of them the largest single quality lever this project has
had since the refinement rounds. Two diagnostics were added so the defects cannot hide again.
Config recommendations are listed separately and were **not** applied, to keep the run chain at
one variable per run.

## 1. Where the model stands

Same evaluator, same holdout rows, same generated row counts (`baselines/common/evaluate.py`
reproduces `tabjepa-evaluate` exactly, verified 2026-09-07):

| Dataset | Overall: TabJEPA / best baseline | Detect AUC: TabJEPA / best | Retention: TabJEPA / best baseline |
|---|---|---|---|
| adult | 0.969 / **0.980** ARGN | **0.527** / 0.519 ARGN | 72.8% / **88.7%** CTGAN, 88.6% ARGN |
| california_housing | 0.966 / **0.990** TabSyn | **0.5045** / 0.5016 TabSyn | 71.0% / **95.9%** TabSyn |
| bank_marketing | 0.958 / **0.976** TabSyn | 0.535 / **0.493** TabSyn | 42.5% / **77.7%** TabSyn |
| heart_disease | 0.833 / **0.898** ARGN | 0.707 / **0.555** ARGN | 41.3% / **74.4%** TabSyn |
| online_shoppers | **0.970** / 0.965 TabSyn | **0.5044** / 0.538 TabSyn | 42.5% / **79.1%** TabSyn |
| magic_gamma | 0.958 / **0.987** TabSyn | 0.538 / **0.504** TabSyn | 85.2% / **96.4%** TabSyn |
| creditcard_fraud | 0.941 / **0.975** ARGN | 0.590 / **0.527** ARGN | 13.2% / **92.2%** TabSyn |

Constraint validity is 1.000 for TabJEPA on every dataset; CTGAN is at 0.27–0.98, TabSyn 0.92–1.0,
ARGN 0.9984–1.0. TabJEPA is competitive on marginals and on the linear detector and loses on
joint structure everywhere. The review attributes that entirely to "flow error and refinement".
That is half the story; the other half is below, and it is a preprocessing defect.

## 2. Confirmed defects (fixed)

### 2.1 The inverse quantile transform smeared the outer bins across the whole tail — FIXED

**What the data shows.** Recover each generated numeric cell's *encoded* value by pushing the
CSV back through the fitted forward transform (exact: the inverse is monotone piecewise-linear
and the round trip reproduces the file to 1e-16). The encoded marginal, which should be uniform
on `[-1, 1]`, has the same shape on essentially every numeric column of every dataset —
shoulders under-filled, extremes over-filled:

| encoded bin | −1.00 | −0.99 | −0.95 | −0.90 | −0.80 | −0.50 | 0.00 | 0.50 | 0.80 | 0.90 | 0.95 | 0.99 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `Amount` syn/real | **2.54** | 0.41 | 0.50 | 0.55 | 0.83 | 0.98 | 1.13 | 1.20 | 1.04 | 0.79 | 0.75 | **4.46** |
| `V14` syn/real | **5.31** | 0.64 | 0.58 | 0.65 | 0.97 | 1.04 | 1.05 | 1.02 | 0.78 | 0.67 | 0.66 | **5.10** |
| housing `total_rooms` | **6.33** | 0.72 | 0.61 | 0.56 | 1.01 | 1.01 | 1.21 | 0.98 | 0.99 | 0.51 | 0.56 | **2.73** |
| adult `age` | **2.14** | 0.68 | 0.55 | 0.72 | 1.04 | 1.12 | 1.06 | 0.89 | 0.76 | 0.76 | 0.73 | **2.87** |

Per dataset, the mass ratio in the outer 1/256 bins (median over numeric columns; count > 1.5):
adult 2.33 (3 of 5), housing 1.78 (7 of 9), bank 2.05 (3 of 4), shoppers 1.03 (1 of 7), magic 1.33
(4 of 10), creditcard **4.03 (29 of 29)**. The shoulders `0.8 < |q| < 0.992` hold 63–82% of their
real mass. This is the signature of a sharp mixture component whose mean the flow's per-cell error
has pushed past ±1: `MixtureLogisticHead.sample` draws from the truncated logistic
(`src/tabjepa/models/decoders.py:284-314`), so a component centred at 1.03 lands in `[0.98, 1]`
instead of at 0.97. Interior shifts are symmetric and invisible; edge shifts are one-sided and pile
up. Working backwards from the pile, the flow's per-cell error is roughly 0.04 encoded units on
Adult and 0.08–0.1 on creditcard (whose flow was cut short, §2.2).

**Why it becomes a 10x standard deviation.** `TabularPreprocessor._fit_numeric` placed 257 evenly
spaced quantile knots and nothing else (`src/tabjepa/data/preprocessing.py:454-470`), so the top
bin `[p = 255/256, 1]` was a single linear segment from the 255/256 quantile to the sample maximum,
and `_inverse_numeric` interpolates linearly inside it (`preprocessing.py:609`). For creditcard
`Amount` that segment runs from 1,641 to 25,691. The 2.19% of generated rows above the top knot
(real 0.42%) therefore had mean 15,213 against a real 2,718, p99 came out 17,179 against 1,013, and
the column's std ratio was 9.8. Every V-column is heavy-tailed and got the same treatment:

| std ratio (syn/real) | V5 | V7 | V20 | V23 | V27 | V28 | Amount | housing `population` | bank `balance` | shoppers `ProductRelated` |
|---|---|---|---|---|---|---|---|---|---|---|
| run 20260917 | 8.21 | 10.54 | 9.67 | 8.84 | 10.17 | 12.80 | 9.83 | 1.62 | 1.71 | 1.53 |

`univariate_fidelity` read 0.964 on creditcard because the KS statistic lives in quantile space and
a tail that is ten times too long moves it by 1–2%.

**Why it is the retention story.** `association.absolute_pearson` is Pearson on **raw** values
(`src/tabjepa/association.py:39-47`), and Pearson on a heavy-tailed column is set by its tail.
Spearman is invariant to the inverse transform, so the two together separate "the flow lost the
structure" from "the inverse transform destroyed it":

| numeric-numeric strong pairs | Pearson retention (shipped) | Spearman retention |
|---|---|---|
| california_housing (12) | 0.624 | **0.926** |
| online_shoppers (21) | 0.480 | **0.837** |
| magic_gamma (22) | 0.867 | 0.853 |
| creditcard_fraud (7) | 0.155 | **0.638** |

housing `total_rooms × population` is 0.875 real / 0.364 synthetic on Pearson and 0.86 / 0.64 on
Spearman; V7 × Amount is 0.405 real on Pearson and 0.026 real on Spearman — that pair *is* its
tail, and a quantile model has no hope of reproducing it unless the tail is decoded faithfully.

**The fix.** `TabularPreprocessor.tail_probabilities` adds knots at ranks 1, 2, 4, 8, … from each
end of the training sample until they meet the uniform grid — dyadic in rank, so they thin out
inward the way a heavy tail does on a log scale (`preprocessing.py:414-452`, applied at
`:463-467`). The interior encoding is unchanged (verified on all seven training splits: interior
codes are bit-identical except where a tie straddles the outer grid knot and the existing
"lowest quantile of the tie" rule resolves 6e-5 more precisely; nothing moves by more than one
outer grid step; the ordering of raw values is preserved exactly — the finer grid in fact
separates tail values the old float32 codes had collapsed), the marginal stays uniform, and the
decoder inherits the
finer bins through `encoded_quantile_knots` (its `bin_edges` never assumed uniform spacing). Old
checkpoints load unchanged: the fitted knots are serialized verbatim and the new `tail_knots` flag
defaults to `False` for payloads that predate it. `MINIMUM_TAIL_STEP = 2e-6` keeps a bin from
dropping below what the head's `MINIMUM_BIN_WIDTH` can represent; columns with fewer rows than grid
knots (heart) get no extra knots because they already have one per observation.

**Measured effect, holding the decoder's encoded output fixed** (re-decode the recovered codes with
the new grid — no retraining, so this is the inverse-transform part only):

| Dataset | retention (shipped metric) | worst std ratio | mean \|log std ratio\| |
|---|---|---|---|
| adult | 0.728 → 0.728 | 1.30 → 1.25 | 0.101 → 0.091 |
| california_housing | 0.710 → **0.770** | 1.62 → 1.13 | 0.118 → 0.045 |
| bank_marketing | 0.425 → 0.427 | 1.71 → 1.28 | 0.195 → 0.107 |
| online_shoppers | 0.425 → **0.465** | 1.53 → 1.32 | 0.181 → 0.115 |
| magic_gamma | 0.852 → 0.870 | 0.82 → 0.77 | 0.098 → 0.106 |
| creditcard_fraud | 0.130 → **0.164** | 12.80 → 3.41 | 1.218 → 0.494 |

Amount's p99 goes 17,179 → 3,733 (real 1,013), V7's 92.9 → 8.5 (real 2.72). What remains is the
2–5x *mass* at the edges, which is the flow's error and is addressed by training, not preprocessing
(§4). A trained run should do somewhat better than this table, because the decoder is now also
scored against the finer tail bins rather than against one bin that spans the whole tail.

Cost: the extreme rows carry a float32 round-trip error of order 1e-5 relative (the encoded value
is stored in float32 and a tail bin is now ~1e-4 wide); the two outermost training rows per column
sit in bins the mixture cannot fully sharpen to (NLL floor ≈ 3.8 nats for those rows, from the
`log_scales` clamp at −7). Both are negligible next to what they replace.

Tests: `tests/test_preprocessing.py` — three new tests (outer-bin decode, serialization/legacy
flag, level construction), all eleven preprocessing tests pass under plain numpy/pandas.

### 2.2 Loss-based early stopping ended a sample-quality-selected flow stage at peak LR — FIXED

`train_flow` selected on sample quality but stopped on the latent loss:
`exhausted = best.update(score, epoch)` at `src/tabjepa/train.py:678` (was unconditional), with
`early_stopping_patience: 8` in every config. `_build_schedule` (`train.py:270-292`) sizes the
cosine decay for the whole budget, so any early stop happens at a high learning rate — where the
validation loss has merely reached its noise floor. On creditcard: `flow early stop epoch=73
best_epoch=65`, LR 2.47e-4 of a 3e-4 peak, quality best at epoch 30 (score 0.151), never seeing the
decay phase. Adult ran its budget and its EMA quality score went 0.075 (epoch 60) → 0.056 (110) →
0.047 (160) → **0.038 (210)** — almost entirely during decay; the loss itself was still improving
at epoch 240 on every dataset that ran the budget (`flow loss_best_epoch=234–240`).

Fix (`train.py:618-621, 679-688, 711-718`): under `flow_selection: sample_quality` a loss plateau is
logged once (`flow loss plateau ... (not stopping)`) and ignored; a new
`training.flow_quality_patience` (default 0 = run the budget) counts consecutive quality
*evaluations* without a new best, raw and EMA variants counted as one evaluation. `flow_selection:
loss` is unchanged. Documented in `CONFIG_INSTRUCTION.md`. Two new tests in
`tests/test_training_pipeline.py` (loss worsens while quality improves → all epochs run; quality
patience 2 stops after the second stale evaluation and restores the quality winner; negative
patience is rejected). **Consequence to plan for:** creditcard's flow stage will now run 240
epochs at ~70 s each (≈4.7 h) unless `flow_epochs` or `flow_quality_patience` is set for it.

## 2c. Run 20260917-193720 — the retrain with §2.1/§2.2 — and what it showed (2026-09-18)

Same seeds, six datasets (heart excluded by the user), `--gpus 0,1`. Against the previous run:

| Dataset | Retention | Worst std ratio | Detect AUC (linear) | AUC (boosted, new) | Overall | Utility |
|---|---:|---:|---:|---:|---:|---:|
| creditcard_fraud | 13.2% → **30.2%** | 12.80 → **2.83** | 0.590 → 0.607 | **0.966** | 0.941 → 0.931 | 1.017 → 1.095 |
| adult | 72.8% → 74.3% | 1.30 → 1.55 | 0.527 → 0.538 | 0.773 | 0.969 → 0.964 | 0.960 → 0.966 |
| magic_gamma | 85.2% → 86.4% | 0.82 → 0.86 | 0.538 → 0.516 | 0.752 | 0.958 → 0.971 | 1.003 → 1.001 |
| california_housing | 71.0% → 74.8% | 1.62 → 1.20 | 0.5045 → 0.542 | 0.867 | 0.966 → 0.951 | 0.901 → 0.873 |
| online_shoppers | 42.5% → 46.9% | 1.53 → 0.79 | 0.504 → 0.526 | 0.791 | 0.970 → 0.959 | 1.026 → 1.002 |
| bank_marketing | 42.5% → 39.1% | 1.71 → 1.23 | 0.535 → 0.533 | 0.725 | 0.958 → 0.958 | 0.977 → 0.985 |

The inverse-transform half of §2.1 landed as simulated: retention up on five of six, creditcard's
V-columns from 3-13x to 1.1-2.8x. Three things the diagnostics then made visible, each of which
led to a change below. One training seed against one; training-trajectory variance is still
unmeasured, so single-dataset moves of a few points are not individually attributable.

**(i) The edge pile is untouched, and it is what the boosted detector sees.** `outer_bin_mass_ratio`
reads 2-2.8x on adult, 2-2.4x on housing, 4-6x on every creditcard column — the same as before the
grid change, which is exactly what §2.1 predicted (the grid changed where the pile *lands*, not the
pile). Adult's `capital-gain` std ratio *rose* 1.25 → 1.55 for the same reason: its top bin is the
top-coded 99999 tie, so the pile now decodes to 99999 (p99 read 1e5 against 1.5e4 real) instead of
being smeared below it. The linear detector cannot see any of this (0.51-0.54); the gradient-boosted
one reads 0.73-0.97. The pile *is* the marginal defect that remains, and it is the same size on
every dataset.

**Mechanism, confirmed by replay.** Truth uniform on `[-1, 1]`; decoder component mean = truth +
N(0, σ), scale 0.01; sample by truncation to `[-1, 1]` (as `MixtureLogisticHead.sample` did):

| σ | outer-bin mass ratio | shoulder (0.9 < \|q\| < 0.992) ratio | measured on the run |
|---|---:|---:|---|
| 0.04 (Adult's estimate) | 2.7 | 0.96 | adult 2.3-2.8 |
| 0.10 (creditcard's estimate) | 5.6 | 0.77 | creditcard 4-6, shoulders ~0.74 |

Truncation is one-sided for a *shifted* component: a sharp component pushed to 1.03 has all its
truncated mass within a scale of 1.0, while the value it came from sat at 0.97. **Folding the mass
back through the edge instead gives outer-bin ratio 1.00 and shoulder 1.00 at both σ** — for a
uniform marginal, fold(U ⊛ noise) = U exactly for any symmetric noise narrower than the range. The
flow's per-cell error can then move a value along the axis but cannot distort the encoded marginal.

**Change: `model.numeric_boundary: reflect`** (`decoders.py` — `MixtureLogisticHead.__init__`,
`_component_log_probability`, `sample`; `HeterogeneousDecoder.__init__`). The sampler draws on
`[-3, 3]` and folds once at each edge; the likelihood scores a bin as the mass of the bin plus its
two mirror images, divided by the mass on `[-3, 3]`, so training and sampling agree exactly (numpy:
sums to 1 and matches a 400k-draw histogram to 1e-3 for means 1.03, 0.97, −1.2, 0.0, scales 0.001-20).
A point mass on an edge — a top-coded maximum, a zero atom — is still representable by a sharp
component centred on the edge, which folds onto itself. The code default stays `truncate`, so
checkpoints saved without the key decode exactly as trained; **every config now sets `reflect`**.
Four new tests in `tests/test_numeric_likelihood.py`, including the mechanism replay above as an
assertion (truncate > 2.5x, reflect = 1.00 ± 0.08) and the normalize/match test parametrized over
both boundaries and both zero-inflation likelihoods.

**(ii) The representation stage is being cut at a random epoch by a score at its noise floor.**
The same early-stop-at-peak-LR defect as §2.2, one stage earlier, with a second cause. The stage's
selection score is `decode_*_uncond`: the decoder's loss on the *predictor's* output under an all-mask
context, where that output is one constant per column, so the floor is the binned marginal entropy
and is reached in a dozen epochs. After that the score is noise (sd 0.02-0.08) and
`early_stopping_patience: 8` fires at random: across both runs the stage ended at epochs 23, 24, 34,
38, 48, 53, 55 with the cosine schedule at 75-90% of peak. Meanwhile `target_decode_*` — the
decoder's loss on real target embeddings, which is what the flow's output is *in* — was still
falling at the end in 10 of 12 dataset-runs (monotone-down in 71-100% of epoch transitions).
california_housing, cut at epoch 16 this run against 47 last run, is the dataset whose detection
AUC and utility regressed.

**Change: `_generation_score` adds `target_decode_numeric` + `target_decode_categorical`** with
the decode weights (`train.py`). Right sign for collapse (a collapsed target decodes to nothing),
and replayed on the twelve logged windows it selects a later epoch wherever the old rule stopped
early (housing 16 → 22, bank 26 → 34, shoppers 30 → 35) and never triggered patience. Test added.

**(iii) Two config changes I am sure enough of to apply.** `flow_ema_decay: 0.99 → 0.999` on the
six large datasets: the averaged flow beat the raw weights at all 25 quality evaluations of the
Adult run, usually by ~2x on the score and still at epoch 240 with LR at 1.5e-5; 0.99 at ~102
steps/epoch averages one epoch, 0.999 ten. And heart_disease to `flow_selection: loss`,
`flow_ema_decay: 0.0`, `association_rows: 0`: its validation split is 45 rows, a sample-quality
score on it is noise, and it was the only dataset that picked the raw flow.

**Not changed, and why.** The categorical/mixed pair losses (bank `day × month` 0.47 → 0.07 real →
synthetic, shoppers `OperatingSystems × VisitorType` 0.41 → 0.03) are unchanged by any of this and
remain the largest structural gap; oracle retention is 88-97%, so the structure is in the target space
and the flow's joint sample loses it. That is a flow-capacity/training question, not one I can settle
from logs, and it is what the run review's frozen-checkpoint refinement comparison is for.

**What to look for in the next run**, in order: `outer_bin_mass_ratio` near 1.0 on every numeric
column (the reflect change; if it is not, the change did not do what the replay says); `std_ratio`
within ~0.9-1.1 including adult `capital-gain`; `roc_auc_boosted` falling well below this run's
0.73-0.97; representation stages running to or near epoch 60 with `best_epoch` late; then retention.
Note that with `reflect` the decoder is trained under a different likelihood, so the representation
stage's absolute `decode_numeric` numbers are not comparable with earlier runs.

## 2d. Run 20260918-130942 — reflect + selection + EMA 0.999 — and the budget fix (2026-09-18)

| Dataset | Retention | Worst std ratio | outer-bin ratio (median) | Detect AUC lr / boosted | Overall | Utility |
|---|---:|---:|---:|---:|---:|---:|
| creditcard_fraud | 30.2% → 24.8% | 2.83 → **0.75** | 4.4 → **0.75** | 0.607 → 0.592 / 0.966 → 0.952 | 0.931 → 0.937 | 1.095 → 1.056 |
| adult | 74.3% → 72.8% | 1.55 → 0.91 | 2.3 → 0.86 | 0.538 → 0.527 / 0.773 → 0.785 | 0.964 → 0.969 | 0.966 → 0.966 |
| magic_gamma | 86.4% → **87.8%** | 0.86 → 0.73 | 1.5 → 0.45 | 0.516 → 0.531 / 0.752 → 0.749 | 0.971 → 0.964 | 1.001 → 1.000 |
| california_housing | 74.8% → **80.5%** | 1.20 → 0.86 | 1.8 → 0.91 | 0.542 → 0.563 / 0.867 → 0.840 | 0.951 → 0.944 | 0.873 → **0.925** |
| online_shoppers | 46.9% → **48.3%** | 0.79 → 0.60 | 2.9 → 0.72 | 0.526 → 0.546 / 0.791 → 0.789 | 0.959 → 0.950 | 1.002 → 1.042 |
| bank_marketing | 39.1% → 39.2% | 1.23 → 0.69 | 1.8 → 0.80 | 0.533 → 0.557 / 0.725 → 0.722 | 0.958 → 0.946 | 0.985 → 0.981 |

**Reflect did exactly what the replay said.** The outer-bin pile is gone on every column of every
dataset (median ratio 1.5-4.4x → 0.45-0.91). Adult `capital-gain` went 1.55 → 1.06 as the pile stopped
landing on the 99999 tie. The representation stage ran to 58-60 of 60 on four datasets (was cut at
16-30) and the decoder-on-target NLL improved everywhere (housing 2.50 → 1.81, oracle retention
0.915 → 0.950); housing utility recovered 0.873 → 0.925 and its retention rose to 80.5%.

**What removing the pile exposed: systematic under-dispersion.** Every dataset's median std ratio is now *below* one
(0.80-0.95; column minima 0.60-0.91) and the outer bins are *under*-filled (0.3-0.9). Truncation had been compensating —
over-filling the edges by roughly the mass the generator was failing to put in the shoulders (the
old shoulders read 0.63-0.82 of real while the pile explained only about a quarter of that
deficit; the rest was in the interior, at 1.05-1.2). So the generator was already shrinking toward
the centre in the earlier runs; the pile hid it in the std ratio and the boosted detector saw it
either way (0.73-0.97 both runs, essentially unchanged). This is now the dominant marginal defect
and the reason the boosted AUC did not move.

Where the shrinkage comes from is not settled by the logs. It is not the weight average: at
epoch 240 the EMA flow's association error is equal to or better than raw on every dataset (bank
0.181 vs 0.178, shoppers 0.189 vs 0.205, housing 0.113 vs 0.117, adult 0.065 vs 0.062) while its
marginal and detection errors are far better, so `flow_ema_decay: 0.999` stays. The two
candidates are the flow's own output dispersion in embedding space and the two refinement rounds —
each re-draw is a *conditional* sample whose residual is small in the unconditionally-normalized
units, and a flow that under-produces conditional variance regresses every re-drawn cell toward
its conditional mean; two rounds compound. The Aug-17 sweep already showed marginal fidelity
falling slightly with rounds (0.9638 → 0.9603 → 0.9596 at R = 0/2/4), which is consistent.

**Cheapest decisive check, on this run's checkpoints, no training:** sample each dataset at
`--refinement-rounds 0` into a scratch directory and compare `std_ratio` / `outer_bin_mass_ratio`
with the shipped R=2 sample. If R=0 reads ~1.0 the shrinkage is the refinement's conditionals; if
it reads the same 0.6-0.9 it is the flow itself and longer flow training (below) is the lever.

```bash
R=artifacts/runs/20260918-130942; S=artifacts/diagnostics/r0-vs-r2; mkdir -p $S
for d in california_housing online_shoppers magic_gamma; do
  tabjepa-sample --checkpoint $R/checkpoints/$d/checkpoint.pt --rows 20000 --seed 17 \
    --refinement-rounds 0 --output $S/$d.r0.csv
  tabjepa-evaluate --real $R/checkpoints/$d/holdout.csv --generated $S/$d.r0.csv \
    --metadata metadata/$d.yaml --checkpoint $R/checkpoints/$d/checkpoint.pt --output $S/$d.r0.json --seed 17
done
```

A new per-evaluation diagnostic, `sample_std_ratio` (encoded-axis spread of the sampled batch
over the validation split's, geometric mean over numeric columns; `train.py`
`_association_metrics`), now reads this during training, before it reaches a report.

**Both epoch budgets were binding — fixed with a plateau-triggered anneal.** Representation best
epoch 58-60 of 60 on four datasets; flow quality score still falling at 240 of 240 on four
(adult picked 230, magic and shoppers 240, and the last six EMA scores on adult and magic are
still trending down). The cosine schedule cannot fix this: it lays the decay over the budget, so
any early stop is at a high learning rate and any budget large enough to be safe is spent in full
everywhere. `training.lr_schedule: plateau_anneal` (`train.py` `_Schedule`) holds the peak rate
while the stage's selection metric improves — the target-decode score for the representation
stage, the quality score (in evaluations) for the flow — then decays once over
`*_anneal_epochs` and stops; if the remaining budget is exactly one anneal it starts regardless.
Configs: `representation_epochs 120 / representation_anneal_epochs 20`, `flow_epochs 600 /
flow_anneal_epochs 60 / flow_quality_patience 6`. The `cosine` mode is bit-identical to the old
schedule (tested) and remains the code default; smoke configs stay on it. Verified with a
torch-free stub: peak held, anneal of exactly the configured length to the floor, stop on
completion, budget-forced anneal landing on the last epoch, invalid configurations rejected.

Cost: the peak phase now runs until the metric stalls, so adult is roughly 60-80 representation
epochs and 250-350 flow epochs (the quality curve was still improving at 240); creditcard, whose
quality best was at epoch 100-110 in both runs, should stall by ~170 and end near 230 — close to
its current cost. Worst case (never stalls) is 120 + 600 epochs; on creditcard that is ~10 h.

**Not changed.** The categorical/mixed pair losses remain as in §2c. `capital-gain`, `balance` and
several zero-inflated columns still under-produce zeros or edge atoms by 20-50%; with the pile gone
those are now the generator's own errors and belong with the under-dispersion question.

## 2e. Run 20260918-195538 — plateau anneal — and the two decisive checks (2026-09-18, later)

Four datasets, same seeds. Against 20260918-130942:

| Dataset | Retention | Overall | Detect AUC lr / boosted | Utility | Worst std ratio | Rep. epochs (stall → stop, best) | Flow epochs (stall → stop, best) |
|---|---:|---:|---:|---:|---:|---|---|
| magic_gamma | 87.8 → **89.5%** | 0.964 → **0.978** | 0.531 → **0.506** / 0.749 → 0.700 | 1.000 → 1.004 | 0.73 → 0.82 | 97 → 116, 114 | 301 → 360, **360** |
| california_housing | 80.5 → 80.9% | 0.944 → **0.972** | 0.563 → **0.512** / 0.840 → 0.812 | 0.925 → 0.922 | 0.86 → 0.86 | 80 → 99, 92 | 291 → 350, 340 |
| online_shoppers | 48.3 → **57.3%** | 0.950 → 0.962 | 0.546 → 0.530 / 0.789 → 0.757 | 1.042 → 1.009 | 0.60 → 0.70 | 51 → 70, 63 | 441 → 500, **500** |
| bank_marketing | 39.2 → **53.6%** | 0.946 → 0.955 | 0.557 → 0.548 / 0.722 → 0.722 | 0.981 → 1.024 | 0.69 → 0.73 | 48 → 67, 62 | 401 → 460, 450 |

The plateau schedule behaved as designed on all eight stage-runs: every anneal was triggered by a
plateau, none by the budget, and the best epoch was in the anneal every time. Retention moved by
+9 and +14 points on the two datasets that had been stuck since September 7, and the linear
detector reached 0.506 / 0.512 on magic and housing. The boosted detector improved on three of four
but still reads 0.70-0.81: the under-dispersion of §2d is still there (worst std ratios 0.70-0.86).

**Decisive check 1 — refinement is not the shrinkage.** R=0 samples from both runs' checkpoints
(`artifacts/diagnostics/r0-vs-r2`, `r0-vs-r3`) are as under-dispersed as the shipped R=2 samples or
more so (shoppers median std ratio 0.66 at R=0 vs 0.80 at R=2 on the earlier run; 0.82 vs 0.90 on
this one), with worse detection AUC and association fidelity. Refinement slightly *helps* every
metric, so it stays at 2 and is off the suspect list; the shrinkage is in the flow's unconditional
sample.

**Decisive check 2 — it is a ceiling of the trained flow, not undertraining.** `sample_std_ratio`
(encoded-axis spread of the diagnostic sample over the validation split's) rises from 0.4-0.6 at
epoch 1 to 0.93 by epoch ~120 and then holds at 0.93-0.94 for 200+ epochs at peak learning rate on
every dataset, moving again only during the anneal (magic 0.942 → 0.962, housing 0.941 → 0.954).
The raw weights scatter around the same mean (0.80-1.07 evaluation to evaluation), so the
averaging is not what contracts. Whatever limits the flow's dispersion at ~0.94 in encoded units —
which the tails then turn into 0.7-0.9 in raw units — it is not more of the same training.

**Two diagnostics added to partition the remaining 6%** (`flow.py`, `train.py`): `flow_residual_std`,
the flow's own normalized-residual spread on its unconditional pass (calibration makes the real value
exactly 1.0), and `oracle_std_ratio`, the decoder's spread when fed *real* target embeddings. Flow at
0.94 with oracle at 1.0 puts it in the flow; oracle below 1.0 puts it in the decoder or the target
encoder's compression of edge values. Read these first on the next run.

**Applied: longer anneals.** The anneal delivered 4-7% of the *total* score reduction but 15-30% of
the *remaining* score (magic 0.053 → 0.037, bank 0.091 → 0.069) in its 60 epochs, with the best
epoch at its end on all four datasets, and the representation best epochs at 114/116, 92/99, 63/70,
62/67 -- all inside the anneal. `flow_anneal_epochs` 60 → 120, `representation_anneal_epochs`
20 → 30; maxima raised to 800 / 160 so they stay ceilings (the flow stalled at 291-441, the
representation at 48-97). Expected cost: +60 flow epochs and +10 representation epochs per dataset.

**Next experiments for the dispersion ceiling, in order of cost.** (1) Free, on this run's
checkpoints: sample at `--flow-steps 512 --refinement-rounds 0` and compare `std_ratio` with the
128-step R=0 sample — the Aug-17 step sweep showed 32 steps under-dispersing marginals with
diminishing returns to 512, so some of the 6% may still be integration error at 128. (2) One
variable: `model.flow_dropout: 0.0`. Dropout regularizes the velocity field toward a smoother
one, and a smoother field contracts samples toward density; flow-matching models are commonly
trained without it. (3) One variable: `model.flow_layers: 6 → 8` — an MSE-trained field that lacks
capacity for the sharp parts of the target (categorical clusters, quantile-uniform edges) is
smoothed the same way. (4) If the two new diagnostics put the shrinkage in the *decoder*
(`oracle_std_ratio` < 1), the target encoder is compressing edge values and the lever is the
tokenizer's RBF resolution (`numerical_rbf_bins: 32`) or the clean-reconstruction weight, not the
flow.

## 2f. Run 20260919-010038 — longer anneals — and the partition of the dispersion ceiling (2026-09-19)

Only the anneal lengths changed (60 → 120, 20 → 30), and nothing moved beyond noise: retention
magic 89.5 → 90.8, housing 80.9 → 82.0, shoppers 57.3 → 57.0, bank 53.6 → 53.4; worst std ratios
0.63-0.83 either way; boosted AUC ±0.02. The anneal's score gain was the same size as at 60 epochs,
and on bank the best flow epoch (360) came *before* the anneal began (421). The schedule is saturated:
training budget is no longer where quality is left.

**The two partition diagnostics answered the question.** On every dataset `oracle_std_ratio` =
1.00 (decoder unbiased on real target embeddings), `flow_residual_std` = 0.97-1.00 (the flow
reproduces its target's per-dimension variance), and yet `sample_std_ratio` = 0.93-0.96. Not the
decoder, not refinement (r0-vs-r4 again: R=0 equal or worse), not undertraining, not the average,
and not the flow's marginal variances. The flow puts the right *amount* of variance into each of
the 192 dimensions but not along the *directions* the decoder's linear readout uses: the real
target embeddings are low-rank (effective rank ~40-75 of 192), per-dimension normalization inflates
mid-variance dimensions to unit scale, the flow matches every dimension, and the result has a more
isotropic covariance than the truth — so `W·h` sees ~7% less variance along `W`. Matching 192
marginal variances is not matching the covariance.

**Implemented, at the user's request, all three candidates** (ablate one flag at a time):

1. **`model.flow_residual_whitening: true`** (`flow.py` `set_residual_covariance`, `normalize`,
   `denormalize`; `train.py` `_calibrate_flow_residuals` accumulates the full per-column
   covariance with a Welford merge). Each column's residual is rotated into the principal basis of
   its training covariance and scaled per eigen-axis, floored at `flow_residual_scale_floor` so a
   near-null axis is neither inflated nor divided by zero. In that basis per-axis variance *is*
   variance along the data-bearing directions, which is the quantity that was 7% short. Verified in
   numpy: the streaming covariance matches `np.cov` to 2e-14, normalize/denormalize invert to
   4e-14, data axes come out at unit variance with vanishing cross-correlation, floored noise axes
   stay below one. Checkpoints gain two `(C, D, D)` buffers; `run_flow_from_checkpoint` refuses to
   change it. The calibration log now prints the eigen-spectrum and the residual covariance's
   effective rank — read that number: it is how many axes the flow actually has to model.
2. **`model.flow_dropout: 0.0`** (was 0.1 via the model dropout).
3. **`model.flow_layers: 8`** (was 6).

Tests: whitening inverse/unit-variance/floor/validation, and a calibrate → checkpoint → reload
round trip on the Adult fixture. What to read first on the next run: `flow_residual_std` should
still be ~1.0 (now per principal axis) and `sample_std_ratio` should move off 0.93-0.96 toward 1.0
if the covariance argument is right; if it does not, the shrinkage is nonlinear in the embedding and
the remaining lever is the target encoder, not the flow.

## 2g. Run 20260919-203732 — residual whitening was wrong; reverted (2026-09-19)

| Dataset | Retention | Assoc | Overall | Utility | Detect AUC | Univariate | Std ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| magic_gamma | 90.8 → **26.5%** | 0.962 → 0.812 | 0.977 → 0.907 | 1.008 → 0.994 | 0.509 → 0.569 | 0.965 → 0.954 | 0.83 → 0.82 |
| california_housing | 82.0 → **28.2%** | 0.941 → 0.797 | 0.969 → 0.919 | 0.932 → 0.708 | 0.520 → 0.543 | 0.976 → 0.962 | 0.82 → 0.86 |
| online_shoppers | 57.0 → **15.9%** | 0.931 → 0.875 | 0.970 → 0.890 | 1.038 → 0.993 | 0.513 → 0.632 | 0.976 → 0.950 | 0.63 → 0.65 |
| bank_marketing | 53.4 → **25.7%** | 0.942 → 0.912 | 0.941 → 0.884 | 1.011 → 0.867 | 0.573 → 0.665 | 0.969 → 0.953 | 0.70 → 0.48 |

**My change, my error.** Univariate fidelity and std ratio barely moved while joint structure
collapsed, which localizes the damage to the flow; `oracle_assoc_retention` (0.91-0.98) and
`oracle_std_ratio` (0.98-1.00) confirm the representation and the decoder were untouched. The
calibration line says the rest:

```
flow calibration ... whitening=principal eigen_sd_min=0.0500 eigen_sd_median=0.0500
                     eigen_sd_max=8.3580 floor=0.0500 effective_rank_median=2.5
```

The median eigen-standard-deviation *equals the floor* on all five datasets, and the residual
covariance's effective rank is **2.5-3.3 of 192**. §2f justified whitening on the target
embeddings having effective rank ~40-75; that number comes from `collapse_diagnostics`, which
measures **L2-normalized embeddings pooled across columns**. The quantity whitening actually acts
on is the **per-column residual covariance**, and it is nearly rank 3 — a column's target embedding
is dominated by that column's own value, so it lies near a one-dimensional curve in 192 dimensions.
I cited one quantity as evidence for a claim about a different one.

The consequence is mechanical. Whitening a rank-3 covariance yields ~3 unit-variance axes and ~189
axes pinned at the floor. The flow transports isotropic noise in all 192 dimensions, so its MSE
objective is dominated by driving 189 null directions to zero while the axes that carry the data —
and every cross-column correlation — get a ~3/192 share of the gradient. The flow stalled almost
immediately: best epoch 20-70 of a 200-250 epoch stage, against 360-460 in the run before. Per-
dimension scaling leaves the normalized residual full-rank and well conditioned (fitted scales
0.039-2.19, essentially all clear of the floor), which is why it had been working.

**Fix.** All sixteen configs reverted to the `20260919-010038` model block, verified field by field
against that run's saved configs: whitening off, `flow_layers` 8 → 6, `flow_dropout` 0.0 removed.
The two depth/dropout flags were bundled with whitening and were never evaluated on their own; if
retried, one at a time against that baseline. `ResidualFlow.set_residual_covariance` now **raises**
when more than half the principal axes sit at the scale floor, reporting the floored share and the
median effective rank, so this cannot be produced silently again. The `flow_residual_std` diagnostic's
docstring is corrected: its 1.0 reference holds only under per-dimension scaling. Tests replace the
two whitening tests with four: an exact-inverse/unit-variance test on a well-conditioned covariance,
a guard test built on a rank-3 fixture that reproduces the real spectrum (91% floored, effective rank
2.8 of 32), a checkpoint round trip, and the misuse checks.

**What this does not overturn.** The under-dispersion of §2f is still real and still unexplained:
`sample_std_ratio` sat at 0.93-0.96 with the flow matching per-dimension variance and the decoder
unbiased. Whitening was one hypothesis about it and it is now refuted. The next attempt should not
be another normalization scheme — the residual being effectively rank 3 per column is itself the
interesting finding, and it says the flow is modelling a very low-dimensional object inside a
192-dimensional token. Worth measuring before changing anything: the *joint* rank of the residual
across columns (whether the columns share those 3 axes or use different ones), which decides whether
the flow's cross-column job is small or large.

## 2h. Run 20260920-013947 — recovered, plus what heart_disease actually needs (2026-09-20)

The revert landed exactly: magic_gamma and california_housing reproduce the last good run to
four decimals (0.9772 / 90.8% and 0.9694 / 82.0%), bank_marketing improved (0.9413 -> 0.9669,
detection AUC 0.573 -> 0.526) and adult, back in the set, reached its best retention yet at
**77.4%** (was 72.8%). online_shoppers is 0.9704 -> 0.9596 / 57.0 -> 55.8%, inside run-to-run
noise. heart_disease is the outlier at 0.8183 overall, 34.6% retention and 0.742 detection AUC.

**Most of heart's deficit is the measurement, and that is quantifiable.** Its holdout is 45
rows and its utility test is 12 rows. Two simulations on the real data, using the shipped
association code and a classifier matched to the evaluator's objective:

| measured against heart's 45-row holdout | perfect generator | TabJEPA | real-vs-real floor |
|---|---:|---:|---:|
| association retention | **0.724** ± 0.003 | 0.346 | — |
| detection AUC (45 vs 45, mean over 20 subsamples) | 0.533 ± 0.063 | 0.607 ± 0.077 | 0.481 ± 0.062 |

A "perfect generator" here is 20,000 rows resampled from heart's own training split — a model
that has learned the training distribution exactly. It scores **0.724** retention, not 1.0,
because the 45-row reference declares **48 of 91 column pairs structured** where the full
302-row dataset has 33, and only 29 of those 48 are structured in the full data: the threshold
picks up 19 spurious pairs that nothing can reproduce. Against a well-estimated reference the
same generator scores 0.954. So heart's 34.6% is roughly *half of what is achievable*, not a
third — still real headroom, but the metric is biased against it by ~28 points before the model
is involved. Detection tells the same story: at n=45 a perfect generator already scores 0.53
and the spread across subsamples is ±0.08, so the single reported 0.742 carries an enormous
error bar. TabJEPA is about one standard deviation above the perfect generator — a real gap,
modestly sized.

**Change 1 (applied, well-supported): heart gets weight averaging.** It was the only dataset
without it, because `flow_ema_decay > 0` used to require `flow_selection: sample_quality` and
heart selects on loss. That restriction was an implementation detail of the raw/averaged
*comparison*, not of averaging: under loss selection the two variants can be compared on the
validation loss the stage already computes, with no sampling. `train_flow` now does that, and
heart's config sets `flow_ema_decay: 0.999`. Weight averaging is the most consistently positive
thing in this project (it won 25 of 25 comparisons on Adult), and heart is where it should
matter most: 212 training rows at batch 32 is **seven optimizer steps per epoch**, the noisiest
gradients in the suite. `best` is still updated once per epoch with the winning variant
installed, so patience and the anneal trigger are unchanged; the sample-quality path is
untouched. Two tests cover the new branch, including one asserting patience is not
double-counted.

**Change 2 (applied, a candidate — not the default): `configs/heart_disease-small.yaml`.** The
shared architecture is 11.1M parameters trained on 212 rows. Two arguments for less: ordinary
small-data regularization, and the September 19 finding that a column's residual has effective
rank 2.5-3.3 *regardless* of `embedding_dim`, so most of a 192-dimensional token is null space.
The candidate is ~1.4M parameters (dim 96, depths 3/2/3) and is **untested** — it is a separate
config rather than a default precisely because I cannot validate it here, and heart trains in
ten minutes, so the ablation is cheap. The file carries the commands. Read univariate fidelity
first: heart's is already the lowest in the suite (0.9057), and if the capacity cut makes it
worse, that is the signal to stop.

**Change 3 (applied): the reference size is now visible.** `summary.md` gains a `Ref rows`
column, and the legend states the ceiling measured above. `Retention` and `Detect AUC` are only
comparable between datasets at similar reference sizes, and nothing in the table said so.

**Not changed.** heart's `association_rows: 0` stays — the sampled diagnostic would score
against a 45-row matrix. The §2f under-dispersion (`sample_std_ratio` 0.93-0.96 on the other
datasets) remains open and still should not be attacked with another normalization scheme; the
next measurement there is the joint cross-column residual rank.

## 3. Diagnostics added (so §2 cannot hide again)

- `tabjepa-evaluate` numeric column reports gain `std_ratio` and `outer_bin_mass_ratio` (candidate
  mass beyond the real 1/256 and 255/256 quantiles, relative to the real mass; 1.0 is faithful)
  (`src/tabjepa/evaluation.py:222-231, 257-283`). Documented in `EVALUATION.md`.
- `scripts/run_benchmarks.sh` `summary.md`/`summary.csv` gain a **Std ratio** column: the numeric
  column furthest from 1.0 (`run_benchmarks.sh:523-536, 588, 607`). On the reviewed run it would
  have read `12.80x` next to creditcard's `0.9640` univariate score. Old reports show `n/a`.
- `detection.roc_auc_boosted`: a cross-validated `HistGradientBoostingClassifier` on the same folds
  and features (`evaluation.py:479-498`). The headline `roc_auc` is *logistic regression*
  (`evaluation.py:455`) — a linear detector that cannot see a lost pairwise interaction and barely
  reacts to a tail, which is how housing reads 0.5045 with `population` at 1.62x and its strongest
  correlations at 40%. The boosted number enters no aggregate and no selection score, so nothing
  becomes incomparable with the baseline reports; it is there to be read. Test added in
  `tests/test_evaluation.py`.

## 4. What is left, and what to run next (not applied)

The remaining gap after §2.1 has two parts and both are training-side.

**a. The edge mass (flow per-cell error).** It reads directly off the outer-bin ratio and will fall
as the flow improves. The evidence in the logs points at the flow being noisy rather than
under-parameterized: on Adult the EMA variant (`flow_ema_decay: 0.99`) beat the raw weights at all
25 quality evaluations, typically by a factor of two on the quality score (raw 0.08–0.18 vs EMA
0.04–0.06; raw detection AUC 0.60–0.68 vs EMA 0.51–0.54), and did so even at epoch 240 with the LR
at 1.5e-5. That is the classic diffusion-model finding that raw weights jitter while the average is
smooth. Two cheap, one-variable experiments, in order: `flow_ema_decay: 0.999` (a ~10-epoch
window at 102 steps/epoch instead of ~1), then a longer flow budget — the loss was still falling at
epoch 240 everywhere. Larger batch for the flow stage only is the third option if the first two
saturate.

**b. Genuine joint-structure loss on categorical/mixed pairs.** bank `day × month` 0.467 real →
0.065; `age × job` 0.601 → 0.240; shoppers `OperatingSystems × VisitorType` 0.410 → 0.034 where
TabSyn reaches 0.509. The oracle (decode real EMA targets, `train.py:_oracle_metrics`) retains 92%
on bank and 87% on shoppers, so the target space carries the structure and the flow's joint
sample does not. This is the part the run review's frozen-checkpoint refinement comparison is
aimed at, and that plan stands. Note for that experiment: the quality-selection metric's detection
term is the linear detector; use `roc_auc_boosted` from the report when judging arms, not the
selection score.

**c. heart_disease selects its flow on 45 validation rows** (`association_rows: 2000` capped by
the split; it picked `variant=raw`, the only dataset to do so). Either `flow_selection: loss` or
exclusion from architecture decisions, as the run review already says.

**d. Zero rates** are 2–7x real on some zero-inflated columns (Amount 0.7% → 1.7%,
`ProductRelated` 0.2% → 1.5%). For count columns this is the bottom edge of §2.1 decoding to 0;
for `Amount` under `zero_inflated_likelihood: legacy` the sampler draws the atom with probability
σ(z) *and* the mixture can land in the zero bin, which the legacy likelihood never scores as a zero
(`decoders.py:229-235`) — the double count the `mixture` option was written to remove. The user's
paired Bank experiment found `mixture` cost utility, so this stays a documented trade-off.

## 4b. Hardware: 2x H200 NVL, 96-thread EPYC (added after the review)

### Throughput: where the time actually goes

Per-epoch timings from the run's own logs, split by whether the epoch carried a
sample-quality evaluation:

| Dataset | representation | flow, plain epoch | flow, quality epoch | quality evals |
|---|---:|---:|---:|---:|
| adult | 9.3 s x 23 | 4.7 s x 215 | 27.6 s x 25 | 9.6 min of a 31 min run |
| magic_gamma | 5.9 s x 60 | 2.9 s x 215 | 20.2 s x 25 | 7.2 min of 24.5 min |
| heart_disease | 0.8 s x 60 | 0.5 s x 215 | 6.3 s x 25 | 2.4 min of 5.2 min |
| creditcard_fraud | 101.9 s x 60 | 32.7 s x 64 | 69.9 s x 9 | 10.5 min of 2h28m |

Two readings. First, the **quality diagnostic is the dominant cost of a flow epoch**
wherever it runs -- 23 s of adult's 27.6 s -- and on heart it is 46% of the entire
run, against a 45-row reference. Second, adult runs 46 ms per step for an 11M-parameter
model at batch 256. Ideal fp32 work for that step is roughly 17 ms and ideal TF32 work
roughly 3 ms, so the GPU is nowhere near its limit; the per-step cost scales with tokens
at about the same rate on creditcard (229 ms for 3.9x the token-positions), which points
at small-kernel and framework overhead rather than at any single bottleneck.

**Do not raise batch size to "use the GPU".** With 143 GB there is no memory pressure
anywhere, but batch size is an optimization knob here, not a throughput one: creditcard's
cost already scales close to linearly with tokens, so a larger batch buys little wall clock
while cutting the number of updates -- and adult's quality score improved steadily until
epoch 210 of 240, i.e. updates were still paying. Likewise leave `data.num_workers: 0`:
the encoded table is one in-memory tensor and a batch is now a single gather, so worker
processes would add IPC around work that no longer exists.

### Applied (perf only, no statistical change)

1. **The constant oracle metric is computed once per flow stage** (`train.py:639`,
   `validate(..., oracle=)`), removing 239 of 240 executions per dataset. Each one decoded
   `association_rows` validation rows through the decoder and built an association matrix.
   Provably free: it reads only the EMA target encoder and the generation decoder, both
   frozen for the whole stage, and it re-seeds its generator per call -- which is why the
   logs show exactly one distinct value per dataset across the flow stage and 21-58 distinct
   values across the representation stage, where those modules do train.
2. **Batched dataset fetch** (`data/dataset.py:__getitems__`, `train.py:_loader`): one
   advanced index per batch instead of `batch_size` Python-level row lookups plus a
   `default_collate` stack. Row selection and order are unchanged -- a test asserts the
   batch sequence is identical to the old path at a fixed seed.
3. **`float32_matmul_precision`**, an optional top-level config key, default `highest`
   (current behaviour). `high` enables TF32 and is the single largest per-step win
   available on an H200; it changes numerics, so it stays opt-in. Sampling and imputation
   inherit the checkpoint's setting.

### Using both GPUs

`scripts/run_benchmarks.sh --gpus 0,1` runs **one dataset per GPU**, each in its own
process with `CUDA_VISIBLE_DEVICES` pinned, taking datasets from a shared queue.
`--gpus auto` uses every visible device and degrades to the ordinary sequential path on a
single-GPU machine, so the flag is safe to leave in a shared command line. Per-dataset
numbers are identical to a sequential run; only wall clock changes.

Data-parallel training of one dataset (DDP) was deliberately not built. The model is 11M
parameters over ~30 tokens per row and a step is overhead-bound, so an all-reduce would be
added to a step that is already not compute-limited, and it would change both the effective
batch and the RNG stream -- so the numbers would move, which is the opposite of what a
speedup should do.

Projected sweep cost, using measured per-epoch times and assuming the 2.2 fix lets
creditcard run its full 240-epoch flow budget:

| | wall clock |
|---|---:|
| six non-creditcard datasets | 2h17m |
| creditcard alone (240 flow epochs; was 2h35m at the 73 it stopped at) | 4h15m |
| sequential, all seven | 6h33m |
| `--gpus 0,1`, creditcard scheduled **first** | 4h15m (1.54x) |

The speedup is capped at 1.54x because creditcard alone is now two thirds of the sweep, and
no dataset is split across GPUs. **Schedule creditcard first** -- the queue is dynamic, so
whichever GPU takes it keeps working while the other clears the remaining six; if it is
scheduled last, a GPU idles for up to 1h57m. The ordering to use:

```bash
nohup bash scripts/run_benchmarks.sh --gpus 0,1 --isolate-checkpoints \
  --datasets creditcard_fraud,adult,magic_gamma,california_housing,online_shoppers,bank_marketing,heart_disease \
  --training-seed 42 --seed 17 > /dev/null 2>&1 &
```

Operational note for the 96-thread EPYC: two workers each run scikit-learn (the detection
classifier in the quality diagnostic, and the evaluator) and each will spawn BLAS threads
across all 96 cores. If the two processes appear to thrash, pin them with
`OMP_NUM_THREADS=24`. This is left to the operator rather than set in the script because
thread count can change floating-point reduction order.

### Ranked experiment list, one variable per run (not applied)

1. **`training.flow_ema_decay: 0.99 -> 0.999`.** The strongest signal in the logs: the
   averaged flow beat the raw weights at **all 25** quality evaluations on adult, usually by
   about 2x on the quality score (raw 0.08-0.18 vs EMA 0.04-0.06; raw detection AUC 0.60-0.68
   vs EMA 0.51-0.54), and still at epoch 240 with the learning rate at 1.5e-5. That is a noisy
   optimizer, not an undersized model. At ~102 steps per epoch, 0.99 averages over roughly one
   epoch and 0.999 over ten. Free, and it changes one number.
2. **`float32_matmul_precision: high`.** Pure throughput; expect the largest single
   improvement in per-step time. Run it alone first so the speed claim is attributable, then
   keep it on.
3. **`heart_disease`: `flow_selection: loss`** (or `association_rows: 0`). Its
   sample-quality selection scores 45 validation rows, and it is the only dataset that chose
   `variant=raw` -- consistent with noise. This is a protocol fix, not a tuning choice, and it
   also removes 46% of that dataset's runtime.
4. **`training.flow_quality_patience`** (new, default 0 = run the budget). With the 2.2 fix
   the flow stage no longer stops early at all. If creditcard's 4h15m is not worth it, set 6
   (= 60 epochs at `flow_quality_interval: 10`) as insurance; adult's best epoch was 210 of
   240, so do not set it below about 5.
5. **Longer flow budget**, only after 1 and 2. The flow loss was still falling at epoch 240
   on every dataset that ran the full budget (`flow loss_best_epoch=234-240`), so 240 is a
   floor rather than a converged point.
6. **`cross_val_predict(n_jobs=...)` in the detection metric** (`evaluation.py:455`) is
   currently 1. Raising it does not change results, only speed, but it interacts with the
   two-worker mode above -- worth doing only if the diagnostic is measured to be CPU-bound.

Not recommended: raising batch size for throughput, raising `data.num_workers`, or lowering
`association_flow_steps`/`flow_quality_interval` to save diagnostic time -- the first two are
explained above, and the third changes the quantity selection is computed from.

## 5. Checked and found correct

- `ResidualFlow.loss`/`sample`: masking of observed tokens is identical in training and
  integration; Heun uses `t + h` for the corrector; `predicted` is detached only where it defines
  the regression target. Stratified time draw is unbiased.
- `_calibrate_flow_residuals`: Welford merge is correct; statistics are fitted on the training
  split under the all-mask regime and then frozen; buffers survive the EMA copy
  (`_update_flow_average` copies buffers, lerps parameters).
- EMA-variant selection: `_BestWeights` snapshots `model.state_dict()` while `model.flow` is the
  averaged module, so the restored and saved flow is the winner; `best_variant` bookkeeping matches.
- `train_joint` is off (`joint_epochs: 0`) in every config; `initial_metrics` baseline at epoch 0 is
  correct when it is on.
- `_refine`/`_placeholder_cells`: reconstructed derived cells are hidden from refinement context;
  forced constraint cells are context. Adult reports `constraint_repairs={}`.
- `HeterogeneousDecoder.loss` skips reconstructed columns and non-nullable missingness heads;
  `constraint_penalty` skips non-discrete sources (bank's `previous == 0` rules contribute nothing,
  as documented).
- The retention numbers in `summary.md` and in `baselines/output/*.eval.json` are the same
  measure (`tabjepa.association.retention`, threshold 0.2, real matrix from the same holdout); the
  comparison in §1 is apples to apples. Recomputed adult 72.8% / ARGN 88.6% from the CSVs.
- The run's reference association matrices match the September 15 run to 2e-15 (review's claim,
  reproduced).

## 6. Verification

Run locally:

```
pytest tests/test_preprocessing.py tests/test_evaluation.py tests/test_training_pipeline.py tests/test_model.py -q
bash -n scripts/run_benchmarks.sh
```

Then, to see §2.1 without retraining anything, re-evaluate the existing run: the fitted grid lives
in the checkpoint, so the *existing* checkpoints still decode with the old grid — the effect
requires retraining (the preprocessor is fitted in `train.run`). The expected signature of a
successful retrain, in order of reliability: creditcard `Std ratio` ≤ 3.5x in `summary.md`;
`outer_bin_mass_ratio` unchanged or lower (it measures the flow, not the grid); Pearson retention
on housing/shoppers/creditcard moving toward their Spearman values (0.93 / 0.84 / 0.64).

Files changed: `src/tabjepa/data/preprocessing.py`, `src/tabjepa/train.py`,
`src/tabjepa/evaluation.py`, `src/tabjepa/models/decoders.py` (docstring),
`scripts/run_benchmarks.sh`, `CONFIG_INSTRUCTION.md`, `EVALUATION.md`, `METADATA_INSTRUCTION.md`,
`tests/test_preprocessing.py`, `tests/test_evaluation.py`, `tests/test_training_pipeline.py`.
No config was changed.
