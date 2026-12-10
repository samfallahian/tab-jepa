# Model review: final TabJEPA-Flow benchmark

Reviewed September 24, 2026. Run: [`20260923-171525`](artifacts/runs/20260923-171525/summary.md).

## Assessment

**TabJEPA-Flow produces strong marginals, valid repaired outputs and useful predictive
samples, but remains weaker than the strongest available baseline on joint structure.**
The final run supports keeping the current implementation as a working generator;
it does not support a claim of general superiority over TabSyn or TabularARGN.

TabSyn retains more structured association strength on all six completed datasets.
TabJEPA beats CTGAN on the aggregate score on all six, but CTGAN retains more
association strength on Adult, Bank Marketing, Heart Disease and Online Shoppers.
Good marginal fidelity and a near-chance linear detector therefore do not establish
that the joint distribution has been recovered.

The remaining weaknesses match the original concerns: categorical/numeric dependence
is attenuated, and several numeric distributions remain contracted. This final
benchmark measures output quality; it does not by itself locate that contraction
inside the encoder, flow, decoder or refinement stages.

## Scope and comparison protocol

Six datasets have completed training, sampling and evaluation. **Credit Card Fraud
is incomplete in the supplied snapshot:** there is no evaluation JSON or completed
stage entry, and its log ends at representation epoch 17/160. This is not evidence
of a failed run, nor a seventh completed result. TabularARGN also lacks an Online
Shoppers evaluation; its available run metadata records the training stage only.

The run used training seed 42, sampling/evaluation seed 17, 20,000 generated rows
per completed dataset, 128 flow steps and two refinement passes. Checkpoints were
isolated, and the training-overlap guard was not overridden. The server manifest
records host `IBHS-ML-02`, Python 3.12.3 and PyTorch 2.14.0+cu130. Git commit is
`unknown`; retain the supplied source hashes and config snapshots for provenance.
Of the 49 entries in the source manifest, all 39 files still present locally match
their recorded hashes. The other ten entries are removed experiment modules and
launchers. The active evaluator, association code and metadata therefore match
the supplied run's manifest.

The baseline values below come from the existing CTGAN, TabularARGN and TabSyn
JSON reports in [`baselines/output/`](baselines/output/), not from published paper
benchmarks or new runs. Their README's “not executed” status is stale relative to
these artifacts. All available matched reports have the same reference-row counts,
20,000 candidate rows and evaluation seed 17. Their real association matrices agree
to floating-point precision (maximum discrepancy below 2e-15), providing strong
support for a shared association reference. The harness is designed to reproduce
the same training split; this review did not independently reconstruct every
baseline's training history or certify identical dependency versions.

TabJEPA outputs undergo deterministic constraint repair. Baseline alignment does
not repair violations by default, so constraint and aggregate scores compare the
saved end-to-end outputs, including their different postprocessing. CTGAN/TabSyn
also use reversible indicators for numeric missingness where required by the
harness. These are method differences, not interchangeable raw-model comparisons.

This is one saved result per model/dataset, with unequal training budgets. There
are no independent training-seed confidence intervals. The run's generated-row
bootstrap bands condition on a fixed reference and checkpoint; they do not cover
training variation or small-reference uncertainty.

## Final run results

| Dataset | Holdout rows | Overall | Marginal fidelity | Structured retention | Logistic AUC | Boosted AUC | Utility ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adult | 3,256 | 0.9716 | 0.9806 | 76.3% | 0.5241 | 0.7647 | 0.9794 |
| California Housing | 2,064 | 0.9694 | 0.9755 | 82.0% | 0.5195 | 0.8025 | 0.9323 |
| Bank Marketing | 1,116 | 0.9562 | 0.9734 | 53.0% | 0.5449 | 0.6515 | 1.0246 |
| Heart Disease | 45 | 0.8839 | 0.9062 | 32.1% | 0.6089 | 0.5931 | 1.1000 |
| Online Shoppers | 1,233 | 0.9646 | 0.9733 | 58.3% | 0.5237 | 0.7159 | 1.0199 |
| MAGIC Gamma | 1,902 | 0.9772 | 0.9652 | 90.8% | 0.5092 | 0.7161 | 1.0078 |

All six saved outputs have constraint validity 1.0000 after repair.

**Read the metrics separately.** Overall is the unweighted mean of marginal
fidelity, whole-matrix association fidelity, logistic detection quality and
constraint validity. It excludes utility, boosted detection, structured retention
and numeric spread. Association fidelity averages across all pairs, including weak
ones; it can look strong while important relationships are lost.

Structured retention averages `min(synthetic association, real association) / real
association` over pairs whose real strength exceeds 0.2. It measures retained
strength, not complete joint-distribution fidelity: inflated associations are
capped, and numeric associations use absolute Pearson correlation, losing the sign.
AUC targets **0.5**, including values below 0.5; lower is not always better.

The boosted detector exposes differences the logistic detector misses, notably
California Housing (0.8025 versus 0.5195) and Adult (0.7647 versus 0.5241). No saved
baseline report includes boosted AUC, so those values cannot rank models fairly.

## Comparison with baselines

Each row below uses a saved report; missing results are not estimated. Higher
marginal fidelity, retention and utility ratio are desirable; AUC should be close
to 0.5. Overall is included for continuity, subject to the limitations above.

| Dataset | Model | Overall | Marginal fidelity | Retention | Logistic AUC | Utility ratio | Constraint validity |
|---|---|---:|---:|---:|---:|---:|---:|
| Adult | TabJEPA-Flow | 0.9716 | 0.9806 | 76.3% | 0.5241 | 0.9794 | 1.0000 |
| Adult | CTGAN | 0.7442 | 0.8939 | 88.7% | 0.6945 | 0.9408 | 0.5099 |
| Adult | TabularARGN | 0.9796 | 0.9854 | 88.6% | 0.5193 | 0.9954 | 0.9995 |
| Adult | TabSyn | 0.9394 | 0.9820 | 84.5% | 0.5536 | 1.0050 | 0.9188 |
| California Housing | TabJEPA-Flow | 0.9694 | 0.9755 | 82.0% | 0.5195 | 0.9323 | 1.0000 |
| California Housing | CTGAN | 0.8516 | 0.9425 | 81.1% | 0.6753 | 0.7799 | 0.9247 |
| California Housing | TabularARGN | 0.9667 | 0.9785 | 78.7% | 0.5242 | 0.8969 | 1.0000 |
| California Housing | TabSyn | 0.9903 | 0.9827 | 95.9% | 0.5016 | 0.9800 | 1.0000 |
| Bank Marketing | TabJEPA-Flow | 0.9562 | 0.9734 | 53.0% | 0.5449 | 1.0246 | 1.0000 |
| Bank Marketing | CTGAN | 0.8347 | 0.9140 | 74.3% | 0.7362 | 0.8279 | 0.9588 |
| Bank Marketing | TabularARGN | 0.9711 | 0.9783 | 73.5% | 0.4754 | 0.9957 | 0.9984 |
| Bank Marketing | TabSyn | 0.9759 | 0.9752 | 77.7% | 0.4931 | 1.0140 | 0.9799 |
| Heart Disease | TabJEPA-Flow | 0.8839 | 0.9062 | 32.1% | 0.6089 | 1.1000 | 1.0000 |
| Heart Disease | CTGAN | 0.7495 | 0.8608 | 66.2% | 0.7447 | 1.2000 | 0.7360 |
| Heart Disease | TabularARGN | 0.8981 | 0.9164 | 6.0% | 0.5551 | 1.0000 | 1.0000 |
| Heart Disease | TabSyn | 0.8962 | 0.9108 | 74.4% | 0.6158 | 1.1000 | 1.0000 |
| Online Shoppers | TabJEPA-Flow | 0.9646 | 0.9733 | 58.3% | 0.5237 | 1.0199 | 1.0000 |
| Online Shoppers | CTGAN | 0.6742 | 0.8808 | 73.6% | 0.6932 | 0.9284 | 0.2730 |
| Online Shoppers | TabularARGN | — | — | — | — | — | — |
| Online Shoppers | TabSyn | 0.9646 | 0.9780 | 79.1% | 0.5379 | 1.0084 | 1.0000 |
| MAGIC Gamma | TabJEPA-Flow | 0.9772 | 0.9652 | 90.8% | 0.5092 | 1.0078 | 1.0000 |
| MAGIC Gamma | CTGAN | 0.8982 | 0.9310 | 83.9% | 0.6200 | 0.9794 | 0.9788 |
| MAGIC Gamma | TabularARGN | 0.9627 | 0.9732 | 87.5% | 0.5335 | 1.0007 | 1.0000 |
| MAGIC Gamma | TabSyn | 0.9873 | 0.9849 | 96.4% | 0.5042 | 0.9919 | 1.0000 |

TabSyn's retention advantage over TabJEPA is 8.2 percentage points on Adult,
13.9 on California Housing, 24.7 on Bank, 42.3 on Heart Disease, 20.8 on Online
Shoppers and 5.6 on MAGIC. These are observed differences, not significance tests.
The Heart Disease comparison is particularly sensitive to its 45-row reference.

Against TabularARGN, TabJEPA has higher retention on California Housing, Heart
Disease and MAGIC, but lower retention on Adult and Bank. TabularARGN's 6.0%
Heart Disease retention alongside 0.8981 overall is an especially clear example
of why the aggregate should not determine the winner.

CTGAN's lower aggregate scores partly reflect constraint violations: validity is
only 51.0% on Adult and 27.3% on Online Shoppers. Its stronger retention on four
datasets remains relevant, but does not imply stronger overall output quality.

Baseline Credit Card Fraud reports exist, but are excluded from these matched
comparisons because the final TabJEPA run has no corresponding evaluated output.

## Joint structure and remaining spread loss

Retention broken down by the schema's pair types, using the same threshold of 0.2:

| Dataset | Categorical/categorical | Mixed categorical/numeric | Numeric/numeric |
|---|---:|---:|---:|
| Adult | 86.6% (10 pairs) | 70.2% (17 pairs) | — |
| California Housing | — | 90.2% (5 pairs) | 78.9% (13 pairs) |
| Bank Marketing | 69.6% (9 pairs) | 41.5% (13 pairs) | — |
| Heart Disease | 51.0% (11 pairs) | 26.1% (29 pairs) | 27.6% (8 pairs) |
| Online Shoppers | 49.5% (6 pairs) | 44.7% (8 pairs) | 66.1% (21 pairs) |
| MAGIC Gamma | — | 86.2% (3 pairs) | 91.4% (22 pairs) |

“—” means no pairs exceed the threshold, not that the dataset lacks those column
types. Bank's mixed retention is only 41.5%; the matching baseline values are 63.6%
for CTGAN, 62.9% for TabularARGN and 70.8% for TabSyn. Online Shoppers loses both
categorical structure (49.5%) and mixed structure (44.7%).

Examples of weakened pairs in the final output:

| Dataset | Pair | Real association | Synthetic association |
|---|---|---:|---:|
| Adult | education × capital-gain | 0.227 | 0.061 |
| Bank Marketing | campaign × poutcome | 0.206 | 0.028 |
| Bank Marketing | job × pdays | 0.293 | 0.075 |
| Online Shoppers | PageValues × OperatingSystems | 0.515 | 0.032 |
| Online Shoppers | PageValues × Browser | 0.517 | 0.034 |
| California Housing | total_rooms × population | 0.875 | 0.635 |

These are pairwise diagnostics on the supplied holdout, not causal relationships.

For numeric spread, the table reports the column furthest from a standard-deviation
ratio of one, selected by absolute deviation. These are decoded values in original
units, not latent residual variances.

| Dataset | Column | Synthetic / real standard deviation |
|---|---|---:|
| Adult | capital-loss | 0.908× |
| California Housing | households | 0.824× |
| Bank Marketing | campaign | 0.753× |
| Heart Disease | thalach | 0.721× |
| Online Shoppers | ProductRelated_Duration | 0.619× |
| MAGIC Gamma | Fwidth | 0.826× |

Online Shoppers has the broadest visible contraction: ProductRelated_Duration is
0.619×, Administrative_Duration 0.724× and PageValues 0.807×. Bank's campaign is
0.753× even though balance, pdays and previous are around or above one. MAGIC's
numeric columns all have standard-deviation ratios below one despite 90.8%
association retention. Matching dependence strength does not guarantee full spread.

The baselines are not uniformly better on tails. TabularARGN's population spread
in California Housing is 2.285× and its Bank balance spread is 1.767×; TabSyn's
corresponding ratios are 1.320× and 1.429×. TabJEPA's ratios are 0.908× and 1.074×.
A stronger association result can coexist with excessive numeric dispersion.

## Utility, small samples and privacy screening

Utility uses a simple downstream predictor: logistic regression for classification
and Ridge for regression. The evaluator splits the supplied real holdout 75/25,
trains the real comparator on the 75% portion, trains the synthetic comparator on
all generated rows, and tests both on the remaining 25%. It does **not** compare
against a predictor trained on the generator's full real training split. The larger
synthetic training set can help the ratio; a value above one is not evidence that
synthetic data generally outperforms real data.

For classification, the ratio uses balanced accuracy. Adult's ratio is 0.9794,
but macro-F1 falls from 0.7501 for the real comparator to 0.7130 for synthetic.
Online Shoppers has a ratio above one (1.0199), while macro-F1 falls from 0.7529
to 0.7204; positive-class recall improves with lower precision. For California
Housing, synthetic-trained RMSE is 74,769 versus 69,709 for the real comparator,
with R² 0.6133 versus 0.6639. That is a substantive utility gap despite a 0.9694
overall score.

Heart Disease utility is based on only **12 test rows**, six per class. Its 1.1000
ratio corresponds to balanced accuracy 0.9167 versus 0.8333—one additional correct
prediction. It should not support a model-ranking claim. Its 45-row association
reference is also unstable; the narrow generated-row bootstrap cannot fix that.

The saved real-comparator utility scores match across models to numerical precision
except TabSyn Adult (a 0.00259 difference in balanced accuracy). The cause is not
established by these artifacts, so small Adult utility rankings should be treated
cautiously rather than assumed to reflect identical evaluation execution.

Online Shoppers contains 12 exact matches to the supplied real holdout (0.06%) and
a candidate duplicate-row rate of 0.08%. Other completed TabJEPA reports record
zero exact matches and zero duplicate rate. These are screening statistics against
the holdout, not a training-set membership test or a privacy guarantee.

## Training behavior and final recommendation

The selected flow checkpoints were EMA for Adult (epoch 330), California Housing
(430), Bank (490) and Online Shoppers (480); MAGIC selected raw weights at epoch
370. Heart Disease selected raw weights at epoch 330 using loss selection. Other
completed datasets used sample-quality selection. Training took approximately
61, 56, 38, 12, 45 and 49 minutes respectively in the dataset order used above;
20,000-row generation took 84–141 seconds. These are observed stage times, not a
hardware-normalized efficiency comparison with the baselines.

Keep the cleaned code and standard configs as the final implementation. This run
provides no controlled evidence for another auxiliary loss, whitening change or
hyperparameter adjustment. Close the current tuning series without claiming that
joint-structure attenuation or tail contraction has been solved.

For reporting, describe TabJEPA as competitive on marginal fidelity and simple
predictive utility, with exact output constraints enforced by repair. Present its
joint-structure deficit explicitly. TabSyn is the strongest observed comparator
for structured retention in this set; TabularARGN remains competitive but uneven.
A complete seven-dataset claim requires the finished Credit Card Fraud artifact.
Any future general model-superiority claim would also require repeated training
seeds and common boosted-detector evaluation for every model.

## Evidence and reproducibility

- [Run summary](artifacts/runs/20260923-171525/summary.md), [machine-readable summary](artifacts/runs/20260923-171525/summary.csv), [stage status](artifacts/runs/20260923-171525/status.tsv) and [run environment](artifacts/runs/20260923-171525/run.env).
- [Full TabJEPA evaluations](artifacts/runs/20260923-171525/eval/), [training logs](artifacts/runs/20260923-171525/logs/), [config snapshots](artifacts/runs/20260923-171525/configs/) and [source hashes](artifacts/runs/20260923-171525/source.sha256).
- Saved baseline evaluations: [CTGAN](baselines/output/ctgan/), [TabularARGN](baselines/output/tabularargn/) and [TabSyn](baselines/output/tabsyn/), named `<dataset>.eval.json`.
- Metric definitions and implementation: [evaluation](src/tabjepa/evaluation.py), [associations](src/tabjepa/association.py) and [baseline evaluation harness](baselines/common/evaluate.py).

The comparison tables were extracted from the saved JSON reports. Retention and
pair-type breakdowns were recomputed from their stored association matrices;
reference-matrix parity, row counts, seeds and saved baseline retention values
were checked. No models were retrained or rescored for this review.
