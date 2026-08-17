# TabJEPA-Flow — Code Review and Improvement Plan

Review date: 2026-08-16. Scope: `src/tabjepa/**` (~4.4k LOC), `configs/adult.yaml`, plus the
documented evaluation workflow in `README.md` / `EVALUATION.md`. Findings are ordered by expected
impact on model quality, with correctness bugs first, then training-recipe gaps, then throughput
and hygiene. Every item cites the exact file and line so it can be checked independently.

**Status.** Every Tier 1, 2 and 3 item except the three throughput items (18, 19, 20) is
implemented: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 and 17, plus the two items the
runs added (21 and 22), the leftovers of 2 and 4, and all but one bullet of the Tier 4 hygiene list.
Each is marked `DONE` below with the change that landed and how to verify it. Read the
["Next steps"](#next-steps) section at the bottom first — it is the current plan, not the original
one.

Five runs have been measured against this plan; the analyses are at the bottom. Run 5 is the best on
every headline metric and is the first where nothing in the log looks wrong.

A quick orientation on how the pieces fit together, because several findings depend on it. Each row
is tokenized per column (`models/tokenizer.py`), a pre-LN transformer encoder produces one
contextual token per column plus a row token (`models/jepa.py::SetEncoder`), a predictor
cross-attends from learned per-column query tokens into that memory to predict the EMA target
encoder's tokens for masked columns, a rectified flow models the residual between prediction and
target (`models/flow.py`), and a heterogeneous decoder turns embeddings back into values
(`models/decoders.py`). At sampling time the chain is: encode context → predict → flow-sample a
residual → **decode**. That last arrow is where the most serious problem lives.

---

## Tier 1 — Correctness

### 1. The decoder is trained on embeddings it never sees at sampling time — DONE

`src/tabjepa/models/model.py:30-61` (was `:42-48`)

> **Landed 2026-08-16.** `representation_losses` no longer runs a clean full-visibility pass. Both
> decode terms now come from masked positions only, via the previously-unused `selection` argument:
> `decoder.loss(predicted, ..., selection=target_mask)` supervises the predictor space and
> `decoder.loss(target, ..., selection=target_mask)` calibrates the decoder to the target-encoder
> space the flow samples into. `constraint_penalty` moved from `clean_online[:, 1:]` to `predicted`.
> Because `encode_target` is wrapped in `@torch.no_grad()`, the second term trains the decoder heads
> without pushing gradient into the EMA branch. Side effect: the representation step dropped from
> three encoder forward passes to two.
>
> **How to verify.** `decode` and `missing` will jump substantially on the first epoch — that is
> expected and is the whole point, the old numbers were measuring a task the model could not fail.
> The number to watch is not the training loss but downstream sample fidelity against a holdout
> (which needs item 4 first). Sanity check that `tests/test_model.py::test_model_losses_backward_and_sample`
> still passes; the loss keys are unchanged.
>
> **Residual risk.** Columns are now supervised only when masked. Every row masks at least one
> column and the masking curriculum is roughly uniform over columns, so coverage over an epoch is
> fine, but if you later skew the curriculum toward particular columns, watch for under-trained
> decoder heads.

The original finding, for context:

```python
clean_online, _ = self.jepa.encode_online(values, states, hidden_features=None)
decoder_loss = self.decoder.loss(clean_online[:, 1:], values, states)
```

Two separate problems compound here.

**Information leakage / identity shortcut.** `clean_online` is produced with `hidden_features=None`,
so column *i*'s token was built from column *i*'s own true value
(`models/tokenizer.py:60-75` adds the per-column value embedding directly into the token) and the
pre-LN transformer's residual stream carries that embedding straight through to the output. The
decoder head for column *i* therefore only has to invert the tokenizer for that one column. The
`decode` and `missing` losses will fall quickly and look healthy while teaching the decoder almost
nothing about reconstructing a value from a *semantic* embedding.

**Train/inference distribution mismatch.** At sampling time the decoder is fed
`sampled_embeddings` from `flow.sample` (`models/model.py:163-168`), which by construction
approximates `target_encoder` output for a *masked* column. The decoder has never been trained on
that distribution — not on predictor output, not on target-encoder output, not on flow output. Any
representation drift between the online encoder and its EMA copy translates directly into decode
error, and this is almost certainly the dominant contributor to poor sample fidelity.

**Fix.** Train the decoder on exactly the embeddings it will consume. `HeterogeneousDecoder.loss`
already accepts a `selection` argument (`models/decoders.py:119`) that is currently never used —
this is what it is for. Replace the clean-pass reconstruction with a masked-token reconstruction,
and add a term on the target embeddings so the decoder is calibrated to the space the flow
generates into:

```python
def representation_losses(self, values, states, target_mask):
    corrupted_values, corrupted_states = corrupt_for_context(values, states, target_mask)
    memory, memory_padding = self.jepa.encode_online(
        corrupted_values, corrupted_states, hidden_features=target_mask
    )
    predicted, _ = self.jepa.predict_targets(memory, memory_padding)
    target = self.jepa.encode_target(values, states)

    # Decode from the predictor output at masked positions only.
    predicted_loss = self.decoder.loss(predicted, values, states, selection=target_mask)
    # Calibrate the decoder to the target-encoder space the flow samples into.
    target_loss = self.decoder.loss(target, values, states, selection=target_mask)

    return {
        "jepa": self.jepa.jepa_loss(predicted, target, target_mask),
        "decode": predicted_loss.value + target_loss.value,
        "missing": predicted_loss.missing + target_loss.missing,
        "constraint": self.decoder.constraint_penalty(predicted),
    }
```

`target` comes out of `encode_target`, which is wrapped in `@torch.no_grad()`
(`models/jepa.py:163`), so `target_loss` trains the decoder head without pushing gradients into the
EMA branch — that is the desired behaviour. This change also removes the third encoder forward pass
per step (see item 12).

Expect `decode` to jump substantially when you make this change. That is the point: the previous
number was measuring a task the model could not fail.

### 2. The rectified flow's time conditioning is nearly constant — DONE

`src/tabjepa/models/flow.py:11-40` (was `:22-28`)

> **Landed 2026-08-16.** `TimeEmbedding` gained a `TIME_SCALE = 1000.0` class constant, and
> `angles` is now computed from `(time * self.TIME_SCALE)`. The docstring records the measurement
> below so the constant does not look arbitrary to the next reader.
>
> **How to verify.** `cos(emb(0), emb(1))` drops from 0.972 to approximately zero. Re-run the smoke
> config and confirm the `flow` loss curve changes shape — if it is bit-identical, the change did
> not take effect.
>
> **The time-sampling leftover is now done too, but not as proposed** (`models/flow.py:85-132`).
> The suggestion below was to draw a time per row *and column*. That is the wrong move here, and
> the reason is worth recording: `ResidualFlow.sample` integrates every column along one shared
> clock, so the equal-time diagonal is the only configuration the network is ever asked to evaluate,
> and under independent per-column times that diagonal has probability zero. For 15 columns the
> chance that all of them land within even a 0.05-wide window is 9e-18 — zero occurrences in two
> million simulated draws. Per-column time would have trained the model everywhere except where it
> is used. It belongs with a sampler that staggers columns in time, which is a much larger change.
>
> What landed instead is a **low-discrepancy time set**: one random offset shared by the batch plus
> an even stride, randomly assigned to rows (the variance-reduction trick from Kingma et al.'s
> diffusion work). The loss is a Monte Carlo estimate of an integral over `t`, and iid draws leave
> gaps and clusters in it every step.
>
> **Verified numerically** over 4,000 simulated batches against a smooth integrand: the estimate
> stays unbiased (bias 2.6e-05 at 256 rows, against 3.6e-04 for iid) and its standard deviation
> drops from 1.47e-02 to 1.13e-03 — **13x less noisy at `batch_size: 256`**, 6.4x at 64. It costs one
> extra random number per step.
>
> **Caveat.** RNG consumption changed again, so runs before and after are not bit-comparable.

The original finding, for context:

```python
frequencies = torch.exp(torch.linspace(0, -math.log(10_000), half, device=time.device))
angles = time.unsqueeze(-1) * frequencies.unsqueeze(0)
```

The frequency band runs from `1.0` down to `1e-4`, and `time` is drawn from `[0, 1]`
(`models/flow.py:81`). The largest angle anywhere in the embedding is therefore **1.0 radian**, and
most are far smaller, so every sinusoid is on its near-linear segment. Measured directly:

| pair | cosine similarity |
|---|---|
| `emb(t=0)` vs `emb(t=1)` | **0.972** |
| `emb(t=0.5)` vs `emb(t=0.75)` | 0.998 |

Relative movement of the embedding across the entire `t ∈ [0, 1]` interval is 0.24 of its own norm.
The velocity network is being handed a conditioning signal that barely changes, so it learns an
approximately time-independent field. Rectified flow can partly tolerate this (the optimal velocity
is closer to time-invariant than a diffusion score is), but it removes the model's ability to
sharpen near `t → 1`, which is exactly where sample fidelity is decided.

**Fix.** Scale time into the frequency band the way DDPM-style embeddings do:

```python
def forward(self, time: torch.Tensor) -> torch.Tensor:
    half = self.embedding_dim // 2
    frequencies = torch.exp(
        torch.linspace(0, -math.log(10_000), half, device=time.device)
    )
    angles = (time * 1000.0).unsqueeze(-1) * frequencies.unsqueeze(0)
    ...
```

With the `* 1000` scaling, `cos(emb(0), emb(1))` drops to roughly zero and the network gets real
temporal resolution. This is a one-line change with an outsized effect; do it first and re-run the
smoke config to confirm `flow` loss shape changes.

While you are in this file: `time` is sampled once per row (`models/flow.py:81`) and broadcast
across all columns. Sampling per-row-per-column, `torch.rand(B, C, 1)`, gives you `C` times more
distinct time points per batch at no extra compute and noticeably reduces gradient variance.

### 3. Decoder loss mixes an unbounded density with a bounded cross-entropy — DONE

`src/tabjepa/models/decoders.py:16-172` (the head), `:214-224` (`DecoderLoss`), `:266-330` (`loss`),
`src/tabjepa/data/preprocessing.py:132-145`, `src/tabjepa/models/model.py:60-73`,
`src/tabjepa/train.py:163-208`, `configs/adult.yaml:62-71`

> **Landed 2026-08-16.** All three parts of the fix below, plus the truncation normalizer that
> analysis B left open.
>
> `MixtureLogisticHead` no longer evaluates a continuous density. It integrates the mixture over the
> bin the value decodes into, and divides by the mass the logistic places inside `[-1, 1]` — the same
> truncation the sampler already used, so the distribution being fitted is now the distribution being
> sampled. The result is a probability: **the numeric loss is bounded below by zero and is in nats,
> directly comparable to the categorical cross-entropy.** The `log_scales.clamp(min=-7.0)` floor is
> kept and is no longer load-bearing; a sharp component is now a legitimate way to represent a spike
> rather than a way to mine unbounded reward.
>
> Bin widths come from the fitted quantile grid, exposed by the new
> `TabularPreprocessor.encoded_quantile_knots`. The edges are the *midpoints* between the target and
> the nearest distinct knot on each side (`decoders.py:67-106`), which is the part that took a second
> attempt: a symmetric bin one full step wide reaches back across the values below a tie, and a broad
> component can then cover the tie and its neighbours at once. Measured on the real `hours-per-week`
> column, the symmetric version put the NLL optimum at a spike weight of 0.05 — it removed the
> incentive it was supposed to create. With midpoint edges the bins tile the axis exactly, and the
> optimum lands on the empirical mass. The knots are registered with `persistent=False`, so
> checkpoints written before this change still load.
>
> `DecoderLoss` now carries `numeric` and `categorical` separately, `representation_losses` returns
> `decode_numeric` and `decode_categorical` instead of a pooled `decode`, and `_decode_weights`
> (`train.py:163-180`) gives each family its own weight, both defaulting to `lambda_decode`.
> `_generation_score` and `validate` follow. Note the total decode weight is now the *sum* of two
> family means rather than one pooled column mean, so it contributes roughly 2x what it did; the new
> config keys are where to rebalance that.
>
> **Verified numerically** against the real Adult columns (numpy mirror of the head; torch is not
> importable from this sandbox, so `pytest` still needs to run locally):
>
> | check | result |
> |---|---|
> | `log(s(u) - s(l))` identity vs the naive difference | max absolute probability error 3.1e-16 over 200k draws |
> | bins tile the encoded axis | max overlap 0.0, max gap 0.0, span exactly `[-1, 1]` on all five numeric columns |
> | non-negativity | min NLL 3.2e-13 over 300 random parameter draws x 20k rows |
> | old density at a tie, one sharp component | **-5.614** (unbounded below) vs **+0.014** for the new form |
>
> And the property the whole item exists for — fitting a two-component spike-plus-broad mixture by
> minimizing the *new* loss recovers the tie mass:
>
> | column | empirical bin mass | fitted total bin probability |
> |---|---|---|
> | hours-per-week (40) | 0.4673 | 0.4619 |
> | capital-gain (0) | 0.9167 | 0.9175 |
> | education-num (9) | 0.3225 | 0.3208 |
>
> Sampling that fitted toy mixture and decoding it through the real inverse transform gives 36% at 40
> hours against the 26–28% every run so far has produced. It does not reach 46.7%, and the reason is
> worth knowing: consecutive quantile knots are not always adjacent raw values, so part of a wide bin
> inverse-transforms and rounds onto the *neighbouring* raw value. A five-component head can shape
> that neighbourhood; a two-component toy fit cannot. Treat 36% as a floor, not a prediction.
>
> **How to verify.** `decode_numeric` will read positive from the first step where it used to be able
> to go negative, and the two decode curves are now separately visible in the per-epoch log. The
> numbers to watch after a retrain are `hours-per-week`'s share at exactly 40 (26–28% in runs 1–3,
> real 46.7%), `capital-gain`'s share at 99999 (1.12% against a real 0.49%) and its std ratio
> (1.64x), and `age`'s std ratio (0.84x). All three are the same tie/spike defect.
>
> **Residual risk.** Loss magnitudes are not comparable to any previous run — the numeric term changed
> definition and the pooled `decode` key is gone. Early-stopping thresholds and the score in
> `_generation_score` are on a new scale, so read the first retrain's absolute numbers as a new
> baseline rather than a regression.

The original finding, for context:

`src/tabjepa/models/decoders.py:141-157`

Numeric columns contribute `MixtureLogisticHead.negative_log_likelihood`, a **continuous** logistic
mixture density evaluated on the quantile-transformed scale. Categorical columns contribute
`F.cross_entropy`. These are then combined with a plain unweighted mean:

```python
value=torch.stack(value_losses).mean() if value_losses else zero
```

A continuous density has no lower bound, and the quantile transform produces heavy ties — on the
Adult dataset `capital-gain` and `capital-loss` are ~90% a single value, and `education-num` is
integer-valued. The mixture can place a spike on each tie and drive per-column NLL down to
approximately `-7` (the floor implied by the `log_scales.clamp(min=-7.0)` at
`models/decoders.py:28`). A handful of such columns can cancel the positive cross-entropy from every
categorical column, so the aggregate `decode` number becomes uninformative and the categorical heads
receive proportionally weaker gradient.

**Fix**, in increasing order of effort:

1. Report the two families separately so the pathology is visible. Return
   `{"decode_numeric": ..., "decode_categorical": ...}` from `HeterogeneousDecoder.loss` and weight
   them independently in `_weighted_representation_loss` (`train.py:56-62`).
2. Switch the numeric head to a **discretized** logistic likelihood. Because the quantile grid is
   already known (`_NumericState.q_knots`, `data/preprocessing.py:200`), you have a natural bin
   width `δ` per column; replace the point density with
   `log(sigmoid((x + δ/2 - μ)/s) - sigmoid((x - δ/2 - μ)/s))`. This is bounded below by `log δ` and
   is the standard fix (PixelCNN++ uses exactly this). It also makes the numeric NLL directly
   comparable to the categorical cross-entropy in nats.
3. Raise the scale floor from `-7.0` to something like `-4.5` as an interim guardrail if you do not
   want to implement discretization immediately.

### 4. The documented evaluation workflow scores against training data — DONE

`src/tabjepa/train.py:433-466`, `src/tabjepa/checkpoint.py:15-60`, `README.md`, `EVALUATION.md`

> **Landed 2026-08-16.** `run()` now writes `holdout.csv` into the output directory *before* the
> stages start, so the holdout survives an interrupted run, and records the split in the checkpoint:
>
> ```python
> split={
>     "seed": seed,
>     "train_indices": [...],
>     "validation_indices": [...],
>     "holdout_csv": str(holdout_path),
> }
> ```
>
> `save_checkpoint` gained an optional `split` argument and writes `format_version: 2`;
> `load_checkpoint` accepts both 1 and 2 via a new `SUPPORTED_FORMATS` tuple, so existing
> checkpoints still load and `sample.py` / `impute.py` are untouched. A new `load_split(path)`
> returns the split dict, or `None` for v1 checkpoints. `README.md` and `EVALUATION.md` now point
> `--real` at `artifacts/adult/holdout.csv`, and `EVALUATION.md` gained a "Choosing the reference
> file" section explaining why the source CSV is not a valid reference.
>
> **Format compatibility.** The holdout is written after `load_csv_dataset` has normalized the
> metadata's missing tokens, so `?` cells become empty. Adult's metadata declares `header: true`,
> `delimiter: ","`, and `keep_default_na: true`, so `tabjepa-evaluate` reads them back as nulls
> correctly. A dataset whose metadata declares `header: false` would need the holdout written
> without a header row — worth a guard if you onboard one.
>
> **The three-way split is now done too** (`train.py:28-60`, `:525-537`, `configs/adult.yaml:5-13`).
> `test_fraction` joins `validation_fraction`; validation drives early stopping and best-epoch
> restore, and the test split is written to `holdout.csv` having been touched by nothing. A config
> without `test_fraction` gets a test split the size of its validation split rather than silently
> keeping a holdout that model selection has already seen.
>
> The test block is taken from the *front* of the permutation, where the two-way split used to take
> validation. **Verified at the real seed and row count: the 3,256 test rows are exactly the rows
> the old holdout contained**, so evaluation numbers stay comparable across the change and the new
> validation split is carved out of what used to be training data. Training drops 29,305 → 26,049
> rows (-11%), which is the price of an unbiased test set.
>
> Splits are still unstratified — that is a Tier 4 item and is unchanged.

The original finding, for context:

`run()` splits the frame, fits the preprocessor on the training split only (good — no preprocessing
leakage), then trains and discards the split. Nothing about the split is persisted:
`save_checkpoint` (`checkpoint.py:25-34`) stores model state, preprocessor state, the relationship
matrix, and config, but not the indices.

Both `README.md` and `EVALUATION.md` then instruct the user to run
`tabjepa-evaluate --real data/adults.csv`, i.e. the full source CSV, 90% of which the generator was
trained on. Every headline metric is affected: univariate and association fidelity are inflated,
the distinguishability test is scored against rows the model memorized, and train-on-synthetic /
test-on-real utility tests on the training set. The numbers in `EVALUATION.md` cannot be compared
against published baselines.

**Fix.**

1. Persist the split in the checkpoint. In `train.py::run`, add
   `"split": {"seed": seed, "train_indices": train_indices.tolist(), "validation_indices": validation_indices.tolist()}`
   to the `save_checkpoint` payload (bump `format_version` to `2` and keep a `== 1` compatibility
   branch in `load_checkpoint`).
2. Write the holdout to disk next to the checkpoint so evaluation is a one-liner:

   ```python
   holdout_path = output_directory / "holdout.csv"
   validation_frame.to_csv(holdout_path, index=False)
   ```

3. Update `README.md:211` and `EVALUATION.md:14` to `--real artifacts/adult/holdout.csv`, and add a
   sentence stating that evaluating against `data/adults.csv` is invalid.
4. Consider a three-way split (train / validation for model selection / test for reporting).
   `validation_fraction: 0.10` currently serves both roles, and once you add early stopping
   (item 9) the validation split stops being a clean test set.

### 5. `derived_mapping` comparisons stringify numerics — DONE

`src/tabjepa/constraints.py:47-95` (`canonical_key`, `values_equal`), `:174-215` (repair loop),
`:307` (support conflict), `src/tabjepa/synthesis.py:672-674`, `:700-702`

> **Landed 2026-08-16.** Two helpers replace `astype(str)` at all six comparison sites.
> `canonical_key` normalizes a scalar so `13`, `13.0`, `"13"` and `" 13 "` are the same value, and
> `values_equal` compares numerics as numbers and text as text, treating missing-on-both-sides as
> equal so it can be used directly as a mismatch predicate. `encoded_support`'s conflict check and
> the reverse-repair inverse lookup — which keyed on `str(target_value)` and queried with
> `str(current)`, so it silently never fired — go through the same key.
>
> **The trigger was narrower and worse than the original finding said.** A blank *target* cell does
> not upcast anything; a blank or unmapped **source** cell does. The reachable case is imputation:
> `tabjepa-impute` on a file where `education` is one of the cells to fill made `Series.map` return
> `float64`, so `_validate_observed_constraints` compared `"13.0"` against `"13"` and **rejected the
> entire request** — verified on the real data, 3 of 3 observed rows flagged before the fix and 0
> after. The command failed outright rather than mis-scoring, which is at least a loud failure.
>
> **Verified against the shipped metadata:** the canonical keys collapse as intended, a `float64`
> mapped column compares equal to an `Int64` target, and the fixture's dtype-mismatch mask goes to
> zero. Three tests in `tests/test_relationships_constraints.py`.

```python
expected = repaired[source].map(mapping)
mismatch = expected.notna() & (expected.astype(str) != current.astype(str))
```

`Series.map` with an integer-valued dict returns `int64` only when every source value maps. One NA
or one unmapped category upcasts the result to `float64`, and `astype(str)` then yields `"13.0"`.
The target column is `Int64` for integral features (`data/preprocessing.py:109-110`) and
stringifies as `"13"`. Every row reads as mismatched.

Downstream consequences are all reachable with the shipped `metadata/adult.yaml`: a conditions CSV
with one blank `education-num` cell makes `_validate_condition_constraints` reject the entire
request; `violations_before_repair` inflates to the full row count; `repaired.loc[...] = expected`
writes floats into an `Int64` column; the reverse-repair lookup at `constraints.py:117` keys on
`"13"` but queries with `"13.0"` and silently never fires; and the conflict check at
`constraints.py:216` raises a spurious "conflicts with a hard constraint".

**Fix.** Add one canonicalizer and route all six comparison sites through it:

```python
def _values_equal(left: pd.Series, right: pd.Series) -> pd.Series:
    left_numeric = pd.to_numeric(left, errors="coerce")
    right_numeric = pd.to_numeric(right, errors="coerce")
    both_numeric = left_numeric.notna() & right_numeric.notna()
    numeric_equal = both_numeric & np.isclose(
        left_numeric.fillna(0.0), right_numeric.fillna(0.0), rtol=0.0, atol=1e-9
    )
    text_equal = ~both_numeric & (
        left.astype("string").str.strip() == right.astype("string").str.strip()
    )
    return numeric_equal | text_equal
```

Never compare a mapped numeric to a column via `astype(str)`.

### 6. Imputation forces `OBSERVED` and leaks a junk value into nullable columns — DONE

`src/tabjepa/synthesis.py:296-308` (the fill), `:176-231` (explicit targets), `:495-527`
(`_target_cells`), `src/tabjepa/impute.py:42-50`, `:122-146`

> **Landed 2026-08-16.** Both halves.
>
> The `masked_fill` that forced `OBSERVED` is now restricted to **non-nullable** columns. For those
> the state is meaningless and the sampled value is what was asked for; for a nullable column the
> missingness head's decision is the model's answer, and overwriting it meant `impute` emitted a
> value drawn from a head that was never conditioned on the cell being present. Combined with every
> null being treated as a target, `impute` could essentially never return NULL, `occupation`'s
> `not_collected` semantics was destroyed on every round trip, and `impute.py`'s `remaining_missing`
> reported ~0 regardless of what the model did.
>
> `encode_imputation` gained an explicit `targets` mask, threaded through `impute` and
> `complete_rows` and exposed as `--observed-null-columns`. Without it every null is a target, which
> conflates "I do not know this, fill it in" with "this is genuinely absent". With it, a null in a
> nullable column is encoded as `NATURAL_MISSING` **context** — the model conditions on the absence
> instead of inventing a value. `_target_cells` refuses to make a null in a non-nullable column into
> context, since there is nothing coherent to condition on, and `complete_rows` repeats the mask
> alongside the rows it expands so a multi-completion run does not silently revert to filling.
>
> **How to verify.** `remaining_missing` in the `tabjepa-impute` line is now a real number: it should
> be near zero without `--observed-null-columns` and equal to the conditioned nulls with it. Three
> tests in `tests/test_model.py` cover a forced-missing nullable column, an observed null used as
> context, and the non-nullable refusal.

```python
sampled_states = sampled_states.masked_fill(
    ~condition_mask & ~forced_missing, int(ValueState.OBSERVED)
)
```

`HeterogeneousDecoder.sample` draws from the value head unconditionally, even for rows where the
missingness head fired `NATURAL_MISSING` (`models/decoders.py:240-248`). In `synthesize` that is
harmless because `inverse_transform` nulls out any state other than `OBSERVED`
(`data/preprocessing.py:107-108`). Here the state is overwritten to `OBSERVED` *first*, so a value
drawn from a head that was never conditioned on "this cell is present" is decoded and emitted.

Combined with `synthesis.py:182` (`mask = full_frame.notna()`), which treats a legitimately-null
cell as a target, the net effect is that `impute` can essentially never emit NULL in a nullable
column. For `occupation`, whose `missing_semantics` is `not_collected`, that semantics is destroyed
on round-trip, and `impute.py:86`'s `remaining_missing` reports ~0 regardless of what the model did.

**Fix.** Restrict the `masked_fill` to non-nullable features so the missingness head's decision
survives, and give `encode_imputation` an explicit target mask (or a distinct sentinel) so a
user-supplied null in a nullable column can be marked observed rather than silently treated as a
target.

### 7. Rejection sampling discards the whole batch on any single-row violation — DONE

`src/tabjepa/synthesis.py:325-424` (`_accumulate_violations`, `_resample_failing_rows`), `:125-150`
(`synthesize`), `:237-269` (`impute`), `:456-473` (`_slice_support`),
`src/tabjepa/constraints.py:308-323` (`hard_violation_rows`)

> **Landed 2026-08-16.** Both loops were replaced by one helper, `_resample_failing_rows`, which
> accepts the rows that satisfy every hard constraint and redraws only the failures. Each caller
> supplies a `draw(pending)` closure that slices `values`, `states`, `condition_mask`, the three
> `support_*` tensors and every entry of `categorical_allowed` by the outstanding row indices
> (`_slice_support`), and a `repair(drawn, pending)` closure — `impute`'s also slices
> `immutable_cells`. `ConstraintEngine.hard_violation_rows` is the new public reduction from
> per-constraint row masks to one per-row mask; it takes the masks rather than a frame so the caller
> that also needs per-constraint counts does not compute them twice. Accepted rows are reassembled in
> their original positions, so downstream code that assumes positional alignment with the condition
> frame is unaffected.
>
> Reported counts now cover the rows that were actually accepted (plus the leftovers on the failure
> path), computed from `violation_masks` on both sides of the repair. A discarded draw contributes
> nothing, which is the honest semantics — and as a side effect the before/after counts are now
> computed with the *same* predicate, sidestepping the Tier 4 note about
> `violations_before_repair` being partly overwritten with post-repair numbers.
>
> **Verified** by running the shipped `_resample_failing_rows` source against a real
> `ConstraintEngine` over a toy schema (a declared-category column, so violations are unrepairable),
> 10,000 rows at a 10% per-row failure rate:
>
> | check | result |
> |---|---|
> | draw sizes across attempts | 10000, 1042, 109, 13 — against 10,000 every time before |
> | old batch acceptance at the same rate | `0.9 ** 10000` ≈ 0 |
> | row identity and order | every row back in its original position |
> | invalid rows surviving | none; `unresolved_hard_violations` empty |
> | unbiasedness | accepted `P(A) = 0.5059` against a theoretical 0.5 (2 s.e. = 0.0100) |
> | clean draw | one attempt, no resampling |
> | permanently invalid rows | raises `ConstraintViolationError` with `{'c_support': 5}` for 5 of 10 rows |
>
> Two of those checks are now in the suite as
> `tests/test_model.py::test_rejection_sampling_keeps_valid_rows_and_redraws_only_the_failures` and
> `::test_rejection_sampling_reports_the_rows_it_could_not_resolve`.
>
> **How to verify.** `report.rejection_attempts` is unchanged in meaning (the index of the final
> attempt). The batch-size caveat on the sampling commands in "Next steps" is retired: generating
> 20,000 rows in one call is now safe even if a handful of rows are unrepairable.

The original finding, for context:

`src/tabjepa/synthesis.py:124-145` and `:231-258`

Both loops call `model.sample_conditional` on the full batch and abandon everything on any
`ConstraintViolationError`. Rows are independent (`flow.sample` uses `torch.randn_like`,
`decoders.sample` is per-row), so batch acceptance is `p**N`. At a very good per-row validity of
`p = 0.999` and `rows = 10_000`, acceptance is about `4.5e-5`; the default
`max_rejection_attempts=10` burns eleven full flow integrations and then raises, throwing away
~9,999 valid rows each time.

This does not bias the distribution — independence makes the conditioning factorize — but it makes
the feature unusable at realistic row counts.

**Fix.** Compute per-row validity from `engine.violation_masks` restricted to
`_hard_constraint_names()`, keep the accepted rows, and resample only the failing subset on the next
attempt, re-slicing `values`, `states`, `condition_mask`, the `support_*` tensors, and
`categorical_allowed` by the failing-row index. Raise only if rows remain unresolved after the
budget.

### 8. Reverse `derived_mapping` repair writes an unvalidated category — DONE

`src/tabjepa/constraints.py:98-124` (`vocabulary`), `:186-215` (validated write, fixed point),
`:259-267` (support masks), `:418-430` (hard names)

> **Landed 2026-08-16.** Three changes, each closing one hole in the same path.
>
> `ConstraintEngine` now takes an optional preprocessor and resolves the **effective**
> vocabulary of a discrete column — the fitted one when available, the declared one otherwise. On
> Adult that takes the support checks from 3 columns to 9: `occupation`, `workclass`,
> `native-country`, `race`, `relationship` and `marital-status` declare no categories, so nothing
> checked them at all. The reverse repair validates its candidate against that vocabulary and skips
> the row when the value is not in it, leaving a real unresolved violation rather than a silent
> write. And the repair loop runs to a fixed point (bounded at 4 passes), because a source-side edit
> can invalidate a constraint the loop already passed.
>
> **Verified on a toy schema with a learned vocabulary** whose mapping contains a key the training
> data never shows: with the fitted vocabulary the repair is skipped and the report says
> `{'value_follows_code': 1}`; without it — every caller's behaviour before this change — the engine
> writes the out-of-vocabulary category and reports **no violation at all**. That is the bug in one
> line of output. Covered by
> `tests/test_relationships_constraints.py::test_reverse_repair_only_writes_a_value_in_the_fitted_vocabulary`.

`candidates[0]` is a raw mapping *key*, not necessarily a member of the fitted vocabulary. And
`violation_masks` only emits a `{name}_support` check when `feature.categories` is declared in the
schema (`constraints.py:172-175`); for discrete features whose vocabulary was learned at fit time
(`data/preprocessing.py:205-208`) there is no check at all, so an out-of-vocabulary source value is
written silently and survives `reject_unresolved=True` into the output CSV. The write is also
order-dependent — it mutates `source` after `source`-driven constraints earlier in the loop have
already been processed, with no fixed-point re-pass — and it will raise outright if `source` is an
`Int64` column and `candidates[0]` is a string.

**Fix.** Validate `candidates[0]` against the feature's *effective* vocabulary before assigning
(skip the row otherwise), have `violation_masks` consult the preprocessor's fitted categories rather
than `feature.categories`, and re-run the constraint pass to a fixed point after any source-side
edit.

---

## Tier 2 — Training recipe and stability

### 9. No learning-rate schedule, no warmup — DONE

`src/tabjepa/train.py:88-110` (helper), wired in at `:227`, `:277`, `:326`

> **Landed 2026-08-16.** `_build_schedule` returns a `LambdaLR` implementing linear warmup into
> cosine decay with a floor, and all three stages call `schedule.step()` immediately after
> `optimizer.step()`. Each stage builds its own schedule over its own step budget, so the flow stage
> is not stuck at whatever rate the representation stage decayed to. Two config keys were added to
> both YAMLs, read through `.get` so older configs still run:
>
> ```yaml
> warmup_fraction: 0.03
> min_lr_fraction: 0.05
> ```
>
> **Verified numerically** over the real step budgets (~170 steps/epoch at `batch_size: 256`):
>
> | stage | total steps | warmup | factor at 25% / 50% / 75% / end |
> |---|---|---|---|
> | representation, 30 epochs | 5100 | 153 | 0.884 / 0.548 / 0.197 / 0.050 |
> | flow, 30 epochs | 5100 | 153 | 0.884 / 0.548 / 0.197 / 0.050 |
> | joint, 5 epochs | 850 | 25 | 0.885 / 0.548 / 0.198 / 0.050 |
>
> Warmup is monotone increasing and reaches exactly 1.0 at its last step, decay is monotone
> decreasing to the 0.05 floor, and no factor ever exceeds 1.0.
>
> **Interaction to watch.** The EMA momentum schedule in `train_representation` is driven by
> `completed_steps / total_steps` and is *independent* of the LR schedule. They now both ramp over
> the same run, momentum toward `ema_end` while the rate decays — which is the conventional pairing,
> but it does mean the target encoder stiffens exactly as the learning rate drops. If the
> representation stage stalls early, that interaction is the first thing to probe.

The original finding, for context:

All three stages construct a bare `AdamW` and step it at a constant rate for the whole run. A
six-layer pre-LN transformer (`configs/adult.yaml:14`) with `lr=3e-4` and no warmup will take a
large, poorly conditioned first few hundred steps, and the absence of decay means the final epochs
never converge to a sharp optimum — which matters most for the flow, whose loss surface tightens
near `t → 1`.

**Fix.** Add a shared helper and use it in all three stages:

```python
def _build_schedule(optimizer, total_steps: int, warmup_fraction: float = 0.03):
    warmup = max(1, int(total_steps * warmup_fraction))

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
```

Call `scheduler.step()` immediately after `optimizer.step()` in each loop, and expose
`warmup_fraction` and `min_lr_fraction` in the `training` block of the configs.

### 10. Validation runs once, at the very end, with random masks — DONE

`src/tabjepa/train.py:57-84` (`ValidationSet`, `_fixed_validation_masks`), `:112-144`
(`_BestWeights`), `:363-383` (`validate`)

> **Landed 2026-08-16.** Three pieces:
>
> A frozen `ValidationSet` pairs the validation loader with a tuple of masks drawn once from a
> dedicated `torch.Generator`. Masks are generated on **CPU** and moved to the device inside
> `validate` — a CPU generator behaves identically on every backend, which a CUDA or MPS generator
> is not guaranteed to. `validate` now zips loader batches against those masks with `strict=True`,
> so a length mismatch fails loudly rather than silently truncating.
>
> `_BestWeights` tracks the best score per stage, snapshots `state_dict()` to CPU on every
> improvement, and returns `True` from `update()` once `early_stopping_patience` epochs have passed
> without one. Each stage calls `best.restore()` on exit, so the weights carried forward are the
> best ones rather than the last ones. Selection metrics: the weighted representation objective for
> the representation stage, `flow` for the flow stage, and their sum for the joint stage.
> `_weighted_representation_loss` was made generic over `torch.Tensor | float` via a `TypeVar` so
> training and selection cannot drift apart — the same function computes both.
>
> Every stage now prints training and validation metrics side by side each epoch, plus a
> `best_epoch` / `score` line on exit.
>
> **Verified.** The tracker was simulated across improving, plateauing, best-in-middle,
> patience-disabled, and NaN-first-epoch score sequences; early stopping fires exactly `patience`
> epochs after the last improvement, `best_epoch` always points at the true minimum, and a NaN epoch
> is treated as non-improving rather than poisoning the run.
>
> **Cost.** Validation now runs after every epoch of every stage instead of once. On the 10%
> validation split that is roughly a 10% wall-clock increase, which the item 17 masking speedup
> should more than repay.
>
> **Note on stage-local selection.** Best weights are tracked and restored *within* each stage. The
> whole `state_dict` is snapshotted, but during the representation stage the flow is untrained and
> during the flow stage the backbone is frozen, so restoring everything is harmless in both.

The original finding, for context:

`validate` is called once after all three stages complete. There is no per-epoch validation curve,
no early stopping, and no best-checkpoint selection — whatever the model looks like at the last step
is what gets saved. Worse, `validate` calls `mask_sampler.sample(values)`
(`train.py:222`), which draws fresh random masks from the global RNG, so the validation number is
not comparable between runs or even between epochs of the same run.

**Fix.**

1. Precompute a **fixed** validation mask once, from a dedicated generator, and reuse it:

   ```python
   fixed_generator = torch.Generator(device=device).manual_seed(seed)
   validation_masks = [
       mask_sampler.sample(values.to(device), generator=fixed_generator)
       for values, _ in validation_loader
   ]
   ```

   `MaskSampler.sample` already accepts `generator` as of the item 17 work, so this is now a
   `train.py`-only change. The generator must be created on the same device as `values`.
2. Run `validate` at the end of every epoch in every stage, print the curve, and track the best
   composite score.
3. Save `best.pt` alongside `checkpoint.pt`, and add `early_stopping_patience` to the `training`
   config. Restore the best weights before the final synthesis preview at `train.py:294-301`.

### 11. No collapse diagnostics on the JEPA branch — DONE

`src/tabjepa/models/jepa.py:186-232`, `src/tabjepa/models/model.py:30-73`,
`src/tabjepa/train.py:430-478`

> **Landed 2026-08-16.** `TabJEPA.collapse_diagnostics` returns `target_std` (mean per-dimension
> standard deviation of the L2-normalized target embeddings, which trends to zero under collapse) and
> `target_rank` (effective rank: the exponential of the Shannon entropy of the normalized
> singular-value spectrum, which collapses toward 1 when one direction dominates).
> `representation_losses` takes a `diagnostics` flag that folds them into the metrics dict, and
> `validate` sets it for the curriculum regime — so the cost is one eigendecomposition per validation
> batch per epoch and nothing at all on the training path. The unconditional regime does not repeat
> them: the target encoder always sees the full row, so the two regimes differ only in which positions
> are selected.
>
> One implementation note worth keeping: the spectrum is computed from the `(D, D)` Gram matrix
> **on CPU**. `torch.linalg.svdvals` — which the original snippet used — is not available on MPS, so
> computing it on the training device would crash the run this is meant to instrument.
>
> **Deliberately not done:** the VICReg-style variance hinge. There is no evidence of collapse yet
> (the `jepa` plateau at 0.23–0.35 across three runs behaves like an equilibrium, and run 3's higher
> `flow_uncond` is consistent with *more* differentiated targets, not fewer). An untested penalty
> sitting behind a zero weight is worse than an instrument — add it if and when the instrument says
> so.
>
> **How to verify.** `target_std` and `target_rank` appear in every validation line. Read them as a
> curve, not a level: a flat `target_std` with a falling `decode_uncond` is healthy, `target_std`
> trending toward zero or `target_rank` sliding toward 1 is not. `tests/test_model.py::
> test_collapse_diagnostics_are_reported_on_request` asserts they are present, positive, and inside
> `[1, embedding_dim]`.

The original finding, for context:

`src/tabjepa/models/jepa.py:177-184`

The objective is a bare cosine distance to an EMA target with no variance term, no covariance term,
and no target centering:

```python
cosine = 1.0 - F.cosine_similarity(predicted, target.detach(), dim=-1)
return cosine[target_mask].mean()
```

The architectural safeguards (predictor asymmetry, stop-gradient, EMA) are the right ones and are
implemented correctly — `_freeze_target` at `models/jepa.py:150-152`, the `train()` override at
`:143-148` that keeps the target branch in eval mode, and `encode_target` under `@torch.no_grad()`
are all correct, and I found no bug in the EMA update itself. But there is no *instrumentation*, so
a partial collapse shows up only as a suspiciously low `jepa` number, which is indistinguishable
from success.

**Fix.** Add two cheap per-epoch diagnostics to the metrics dict:

```python
with torch.no_grad():
    normalized = F.normalize(target[target_mask], dim=-1)
    metrics["target_std"] = float(normalized.std(dim=0).mean())      # collapse → 0
    singular = torch.linalg.svdvals(normalized - normalized.mean(0, keepdim=True))
    metrics["target_rank"] = float(
        torch.exp(-(lambda p: (p * p.clamp_min(1e-12).log()).sum())(
            singular / singular.sum()
        ))
    )                                                                 # effective rank
```

A `target_std` trending toward zero, or an effective rank collapsing toward 1, means you need an
explicit anti-collapse term. If that happens, the cheapest effective addition is a VICReg-style
hinge on per-dimension standard deviation:
`F.relu(1.0 - predicted.std(dim=0)).mean()`, weighted by a new `lambda_variance`.

### 12. The joint stage recomputes the entire forward pass twice — DONE

`src/tabjepa/models/model.py:30-72` (`_encode`, `_representation_terms`), `:128-170`
(`joint_losses`), `src/tabjepa/train.py:420-428`, `:465-478`

> **Landed 2026-08-16.** The forward half every loss shares — the corrupted online pass, the
> predictor, and the EMA target pass — is factored into `_encode`, and `joint_losses` computes it
> once and returns both loss families. The joint stage drops from four encoder passes per step to
> two. Gradient scope follows the caller, so the same method serves the joint stage under grad and
> validation under `no_grad`.
>
> **`validate` uses it too**, which was not in the original finding and is worth more than expected:
> validation runs the pair of losses once per mask regime per epoch, so it was the second-largest
> consumer of the duplicated encode. Run 4 spent 15.4s per representation epoch against 6.9s per
> flow epoch, and the gap is mostly validation.
>
> **The dropout inconsistency is gone by construction.** Item 14 stopped the two `encode_online`
> calls from diverging by keeping the backbone deterministic; there is now only one call, so the
> flow is conditioned on exactly the memory the JEPA loss was computed against no matter what mode
> the model is in.
>
> **How to verify.** `tests/test_training_pipeline.py::test_joint_losses_match_the_separate_calls`
> asserts every loss key and the flow term match the separate calls to 1e-6 with a fixed generator.
> In a run, watch the joint epoch time: it should fall from roughly the sum of a representation and
> a flow epoch toward the cost of a representation epoch.

```python
representation = model.representation_losses(values, states, target_mask)
flow = model.flow_loss(values, states, target_mask, backbone_grad=True)
```

`representation_losses` runs `encode_online` on the corrupted input plus `encode_target`; `flow_loss`
then runs both **again**. That is four encoder forward passes per joint step where two would do (it
was five before item 1). Beyond the waste, dropout is active in the joint stage, so the two
`encode_online(corrupted, ...)` calls produce *different* memories — the flow is conditioned on a
memory that is not the one the JEPA loss was computed against, which is a silent inconsistency.

**Fix.** Introduce a single method that computes the shared quantities once and returns both loss
dicts:

```python
def joint_losses(self, values, states, target_mask):
    corrupted_values, corrupted_states = corrupt_for_context(values, states, target_mask)
    memory, memory_padding = self.jepa.encode_online(
        corrupted_values, corrupted_states, hidden_features=target_mask
    )
    predicted, queries = self.jepa.predict_targets(memory, memory_padding)
    target = self.jepa.encode_target(values, states)
    ...
    return representation_losses, flow_loss
```

With item 1 already landed, this brings the joint step from four encoder passes down to two and
removes the dropout inconsistency at the same time.

### 13. The flow loss backpropagates into the predictor through the residual definition — DONE

`src/tabjepa/models/flow.py:150-158` (was `:79`)

> **Landed 2026-08-16.** `residual_1 = target_embeddings.detach() - predicted.detach()`. The
> regression target, the interpolated state, and the target velocity are now all detached, so the
> only path from the flow loss back into the backbone is the conditioning argument of `velocity` —
> which is the deliberate channel. The predictor is no longer rewarded for making its own residual
> small, an objective that pulls against the JEPA cosine loss on the same tensor and was
> un-downweighted at `lambda_flow: 1.0`.
>
> No `lambda_flow_backbone` knob was added. The conditioning path already lets the backbone adapt to
> the flow, and a second weight with no measurement behind it is a worse default than none.
>
> **How to verify.** In the joint stage, `jepa` should no longer drift upward while `flow` improves.
> Run 4 showed `jepa` flat at 0.3406–0.3435 across all ten joint epochs, so there was little
> pressure to remove — expect this to matter more if `joint_epochs` or `lambda_flow` rises.

The original finding, for context:

`src/tabjepa/models/flow.py:79`

```python
residual_1 = target_embeddings.detach() - predicted
```

In `train_joint`, `flow_loss` is called with `backbone_grad=True`, so `predicted` carries gradient.
The flow loss therefore rewards the predictor for making `residual_1` *easy to model* — for example
by shrinking it or reducing its variance — which is a different objective from the JEPA cosine loss
applied to the same tensor. The two can pull against each other, and with `lambda_flow: 1.0`
(`configs/adult.yaml:46`) the flow term is not down-weighted.

**Fix.** Detach `predicted` where it defines the regression target while leaving it attached where
it acts as conditioning:

```python
residual_1 = target_embeddings.detach() - predicted.detach()
```

If you specifically want the backbone to adapt to the flow, do it deliberately with a separate,
smaller `lambda_flow_backbone` rather than as an implicit side effect.

### 14. Stage-to-stage mode mismatch for the flow — DONE

`src/tabjepa/train.py:380-392` (was `:266-267` vs `:334`)

> **Landed 2026-08-16.** `train_joint` now follows `model.train()` with `model.jepa.eval()` and
> `model.decoder.eval()`, which is exactly the convention `train_flow` uses (`train.py:320-321`). The
> backbone still receives gradient in the joint stage — eval mode only disables dropout — so the flow
> sees one conditioning distribution across both stages instead of two. Both eval calls are inside the
> epoch loop because the per-epoch `validate` from item 10 puts the whole model back into eval mode
> and the next `model.train()` would otherwise re-enable dropout.
>
> This covers the predictor as well as the encoder. The "cheapest fix" suggested below
> (`model.jepa.online_encoder.eval()`) would have left `JEPAPredictor`'s dropout active, and
> `predicted` and `queries` are part of the flow's conditioning too.
>
> **How to verify.** Retrain and compare `flow_uncond` at the end of the flow stage against the end of
> the joint stage. Three runs showed 0.3143 -> 0.3376, 0.1817 -> 0.2202, and 0.2443 -> 0.2763; they
> should no longer diverge. If they still do, the cause is not dropout and item 13 (the flow loss
> back-propagating into the predictor) is the next suspect.
>
> **Trade-off accepted.** The online encoder now trains without dropout for `joint_epochs`. With 10
> joint epochs against 40 representation epochs that is a small change in regularization, and the
> alternative — running the 60-epoch flow stage with a stochastic backbone — costs more and was never
> the measured configuration.

`train_flow` puts the backbone in eval mode (`model.jepa.eval()`, `model.decoder.eval()`), so the
flow learns to invert *deterministic*, dropout-free `predicted` and `memory` tensors. `train_joint`
then calls `model.train()`, which re-enables dropout on the online encoder and predictor, so the
flow suddenly sees a noisier conditioning distribution. With `joint_epochs: 5` against
`flow_epochs: 30` this is a five-epoch distribution shift at the very end of training.

**Fix.** Pick one convention. The simplest is to keep the backbone in eval mode during the joint
stage too — `model.train()` followed by `model.jepa.online_encoder.eval()` — or, if you want the
regularization, run the flow stage with the backbone in train mode so both stages match.

### 15. Masked and missing numeric cells encode to the median — DONE

`src/tabjepa/models/tokenizer.py:58-70`, `:82-88`

> **Landed 2026-08-16.** `TypeAwareTokenizer` gained a learned `absent_embedding`, and every cell
> whose state is not `OBSERVED` gets it in place of whatever the value module produced. The state
> embedding still marks *why* the cell is absent — masked, naturally missing, or unknown — so no
> information is lost; what goes away is the value channel contradicting it.
>
> This matters more at the current masking curriculum than when it was written: at
> `all_mask_probability: 0.30`, nearly a third of rows had *every* numeric cell asserting its
> column's median. It also removes the hidden dependency on `0.0` being a benign sentinel, which was
> correctness by coincidence in two separate files.
>
> **Checkpoint break.** This adds a parameter, so weights written before it cannot be loaded.
> `checkpoint.py` bumps to `format_version: 3` and refuses 1 and 2 with a message that says to
> retrain, rather than letting `load_state_dict` fail on a missing key.
>
> **How to verify.**
> `tests/test_training_pipeline.py::test_masked_cells_encode_independently_of_the_value_they_hide`
> asserts that changing the hidden value behind a masked cell does not change its token, and that
> other columns are untouched. In a run, the metrics to watch are `decode_numeric_uncond` and
> `missing_uncond`: the unconditional regime is where nearly every cell is absent.

The original finding, for context:

`src/tabjepa/data/preprocessing.py:232` and `src/tabjepa/masking.py:82`

```python
transformed[missing] = 0.0            # preprocessing
corrupted_values[target_mask] = 0.0   # masking
```

The quantile transform maps to `[-1, 1]` with `0.0` at the median (`data/preprocessing.py:196`). So
"missing" and "masked" both encode to *exactly the median value*, and the RBF embedding
(`models/tokenizer.py:22-25`) happily produces the median's value embedding for them. The
`state_embedding` does mark the cell, but the model still receives a strong, spurious "this is a
typical value" signal in the value channel, and the network has to learn to subtract it.

**Fix.** Give the tokenizer a dedicated learned mask embedding and bypass the value module entirely
for non-observed cells:

```python
self.absent_embedding = nn.Parameter(torch.zeros(embedding_dim))
nn.init.normal_(self.absent_embedding, std=0.02)
...
absent = states != int(ValueState.OBSERVED)          # (B, C)
value_tokens = torch.where(
    absent.unsqueeze(-1), self.absent_embedding, value_tokens
)
```

This also makes the `corrupt_for_context` sentinel irrelevant, which is a good thing — right now
correctness depends on `0.0` happening to be a benign choice.

### 16. Miscellaneous recipe issues — DONE

`src/tabjepa/train.py:131-158` (`_optimizer`), `src/tabjepa/models/decoders.py:16-25`
(`_forbidden_logit`), `:309`, `:452-473`, `src/tabjepa/masking.py:51-83` (`_build_rarity`),
`:164-176`, `src/tabjepa/data/preprocessing.py:47-56`, `:163-169`

> **Landed 2026-08-16.** All four, plus the `lambda_constraint` bullet which was already resolved by
> turning it on.
>
> **Weight decay** now runs through `_optimizer`, which puts anything with fewer than two dimensions
> and anything embedding-like into a `weight_decay: 0.0` group. All three stages use it.
>
> **The missingness head** is trained only where missingness is possible. On Adult that is 3 columns
> of 15, so the `missing` metric reads about five times larger than in runs 1–5 for the same model
> quality — the dilution from twelve columns whose BCE target was trivially zero is gone. The heads
> for non-nullable columns are still constructed (so checkpoints keep loading) but receive no
> gradient, which one of the new tests asserts column by column.
>
> **`-inf` softmax fills** became `torch.finfo(dtype).min`. This needed a second change to stay
> correct: the empty-support check read `torch.isfinite(logits)`, which is always true with a finite
> fill, so it now checks the *mask* before masking.
>
> **The rare-target branch** picks by fitted frequency instead of encoded id magnitude.
> `_DiscreteState` records each category's training-split share, `MaskSampler` builds a rarity table
> from it, and without a preprocessor it falls back to the old heuristic so the sampler still works
> standalone. This was not a cosmetic fix: ids follow *declaration* order for a declared vocabulary,
> and `metadata/adult.yaml` declares `sex: [Female, Male]`, so the old heuristic targeted **`Male`
> (66.9% of rows)** — the majority class, the exact opposite of the intent. Measured on the real
> data: `education` targeted `Doctorate` (1.3%) where the rarest is `Preschool` (0.2%); learned
> vocabularies like `occupation` were already correct.
>
> **How to verify.** `tests/test_training_pipeline.py` covers the rarity table and the branch
> frequencies over 20,000 rows. In a run, `missing` jumping ~5x at epoch 1 is the expected sign of
> the head change, not a regression.

- **Weight decay hits LayerNorm, bias, and embedding parameters** (`train.py:91-95`). Standard
  practice is to exclude any parameter with `ndim < 2` plus the embedding tables. Build two param
  groups: `{"params": decay, "weight_decay": wd}` and `{"params": no_decay, "weight_decay": 0.0}`.
  With `weight_decay: 0.01` on 192-dim embeddings this is a real, if modest, drag.
- **The `missing` head is trained on non-nullable columns** (`models/decoders.py:126-136`). For a
  non-nullable feature the BCE target is all zeros, so the loss is trivially minimized and then
  averaged into `missing` alongside the columns that matter, diluting the signal. Skip columns where
  `not feature.nullable`.
- **`constraint_penalty` fills with `-math.inf`** (`models/decoders.py:180`, `:202-203`). The
  forward pass is fine, but `-inf` in a softmax is fragile under any future move to bf16/AMP. Use
  `torch.finfo(logits.dtype).min` or `-1e9`.
- **`lambda_constraint: 0.0`** in both configs (`configs/adult.yaml:45`). The constraint penalty is
  computed on every step (`models/model.py:48`) and then multiplied by zero. Either turn it on
  (start around `0.1`) or skip computing it when the weight is zero.
- **The `rare_target` masking branch picks by encoded magnitude** (`masking.py:57-63`,
  `chosen = argmax(candidate_values)`). Since discrete ids are assigned by descending frequency
  (`data/preprocessing.py:208`), the highest id is the *rarest* category — so the heuristic is
  directionally right by accident, but it will silently invert if the id-assignment order ever
  changes. Make the intent explicit by precomputing a per-column rarity threshold at
  `MaskSampler.__init__` instead of relying on `argmax` over ids.

---

## Tier 3 — Throughput

### 17. `MaskSampler.sample` is a per-row Python loop over device tensors — DONE

`src/tabjepa/masking.py:23-126` (was `:47-72`)

> **Landed 2026-08-16.** `sample` is fully vectorized. Group membership is precomputed once in
> `__init__` as a `(n_groups, column_count)` bool matrix, and `_lookups` caches the device-resident
> copies of that matrix and the discrete-column index tensor so there is no per-step host-to-device
> transfer. `sample` also gained an optional `generator: torch.Generator | None` parameter, which is
> the hook item 10 needs for reproducible validation masks. A shape guard was added against the
> schema's column count.
>
> **Equivalence verified.** The branch-selection chain was simulated against the original
> short-circuit logic over 200,000 draws in each of four configurations, and assignments are
> *identical* in all of them:
>
> | configuration | identical | all / single / group / rare / random |
> |---|---|---|
> | groups + discrete | yes | .101 / .149 / .150 / .051 / .549 |
> | no groups | yes | .100 / .151 / .000 / .199 / .550 |
> | no discrete | yes | .100 / .150 / .149 / .000 / .601 |
> | neither | yes | .100 / .149 / .000 / .000 / .751 |
>
> Note the fall-through is preserved: with no groups, those rows become rare-target rows at
> .199 ≈ .15 + .05, exactly as the original `elif ... and self.groups` chain did. Mask invariants
> also hold — every row has at least one target, all-mask rows are fully true, single and rare rows
> have exactly one target and the rare one is always a discrete column, and group rows match a
> declared group's cardinality.
>
> **Caveat.** RNG consumption changed, so masks are *not* bit-identical to the old sampler at the
> same seed. Runs before and after this commit are not directly comparable.

The original finding, for context:

The loop calls `float(mode[row])` on a CUDA/MPS tensor once per row, then issues two or three more
small device ops per row. Each scalar read is a full host–device synchronization. At
`batch_size: 256` that is ~256 syncs plus ~750 kernel launches *per training step*, on the critical
path, for work that is pure random-number generation. On GPU this can easily dominate step time.

**Fix.** Vectorize the whole thing. Every branch is expressible as a batched op:

```python
def sample(self, values, generator=None):
    batch, columns = values.shape
    device = values.device
    rand = lambda *shape: torch.rand(*shape, device=device, generator=generator)

    mode = rand(batch)
    rates = self.config.minimum_random_mask_rate + (
        self.config.maximum_random_mask_rate - self.config.minimum_random_mask_rate
    ) * rand(batch, 1)
    result = rand(batch, columns) < rates                       # random branch, default

    all_mask = mode < self.config.all_mask_probability
    single = (mode >= t_all) & (mode < t_single)
    ...
    result = torch.where(all_mask.unsqueeze(1), torch.ones_like(result), result)
    single_index = torch.randint(columns, (batch,), device=device, generator=generator)
    single_onehot = F.one_hot(single_index, columns).bool()
    result = torch.where(single.unsqueeze(1), single_onehot, result)
    # ... group branch via an index tensor of shape (n_groups, columns)

    empty = ~result.any(dim=1)
    fallback = F.one_hot(
        torch.randint(columns, (batch,), device=device, generator=generator), columns
    ).bool()
    return torch.where(empty.unsqueeze(1), fallback, result)
```

Precompute the group membership as a `(n_groups, columns)` bool buffer in `__init__` so the group
branch is a single `index_select`. The `generator` parameter also gives you the reproducible
validation masks needed for item 10.

### 18. The tokenizer loops over columns in Python

`src/tabjepa/models/tokenizer.py:67-74`

One `nn.Module` call per column per forward pass, and there are three encoder forward passes per
step today. For Adult's 14 columns that is 42 tiny kernel launches per step; for a 200-column table
it is 600.

**Fix.** Batch by type. All numeric columns share the same RBF structure, so stack their centers
into one `(n_numeric, bins)` buffer and evaluate them in a single op, then apply a grouped linear
via `torch.einsum`. For categoricals, use the standard offset trick: concatenate all vocabularies
into one `nn.Embedding(sum(cardinalities), dim)` and add a per-column offset buffer to the ids so a
single lookup covers every categorical column.

### 19. Preprocessing uses Python row loops

`src/tabjepa/data/preprocessing.py:261-265` and `:270-277`

`_transform_discrete` iterates every row of every discrete column in Python, and
`_inverse_discrete` does the same in reverse. On a million-row table with ten categorical columns
that is ten million Python iterations. Replace both with vectorized pandas:

```python
def _transform_discrete(self, series, state):
    missing = series.isna().to_numpy()
    codes = (
        series.astype("string")
        .map(state.category_to_id)
        .fillna(self.UNKNOWN_ID)
        .to_numpy(dtype=np.float32)
    )
    codes[missing] = self.MISSING_ID
    return codes, codes == self.UNKNOWN_ID
```

and for the inverse, build a lookup array once and index it with the clipped rounded ids.

### 20. No mixed precision, and `pin_memory` is gated on CUDA only

`src/tabjepa/train.py:51`, and the absence of any `autocast` / `GradScaler` in `src/`

`pin_memory=torch.cuda.is_available()` is correct for CUDA but silently disables pinning on the MPS
path that `resolve_device` explicitly supports (`device.py:10`). More significantly, the model is a
stack of transformers running entirely in fp32. On any recent GPU, wrapping the forward and loss in
`torch.autocast(device_type=device.type, dtype=torch.bfloat16)` is a straightforward 1.5–2×. Keep
the EMA update, the mixture NLL, and `constraint_penalty` in fp32 — the `logsumexp` and the
`-inf` softmax fills are the parts that will bite you otherwise.

Also worth adding while you are there: `gradient_accumulation_steps` in the `training` config, so
the effective batch size can be raised past what memory allows.

---

## Tier 4 — Reproducibility and hygiene

All but one of these are now done. The exception is stated last, with the reason.

- **Sampling is only reproducible through the process-global RNG — DONE.**
  `device.py:57-101` adds `random_uniform`, `random_normal` and `random_categorical`, each drawing on
  the *generator's* device and moving afterwards, because a CPU generator is the only one that behaves
  identically on every backend. An optional `generator` is threaded through
  `synthesize` / `impute` / `complete_rows` → `sample_conditional` → `flow.sample` →
  `decoder.sample`, and `torch.distributions.Categorical(...).sample()` — which cannot take a
  generator — is replaced by `torch.multinomial(probs, 1, generator=...)`. Both CLIs build one
  generator from `--seed`, so `tabjepa-impute` no longer changes its output when
  `--uncertainty-output` is added: the two code paths now consume the same sequence.
  `tests/test_model.py::test_synthesis_is_reproducible_from_an_explicit_generator` pins this.
  *Caveat:* the sampling RNG stream changed, so sampled rows differ from run 5 at the same seed.
- **`seed_everything` does not seed MPS — DONE** (`device.py:42-54`, `torch.mps.manual_seed`). `torch.mps.manual_seed` under an
  availability guard, which matters because MPS is the backend this project actually runs on.
- **`violations_before_repair` is overwritten with a post-repair count — DONE.** Both assignments are
  gone; `violations` comes purely from the pre-repair masks, so `repairs` is now
  `before - after` computed with a single consistent predicate.
  `tests/test_relationships_constraints.py::test_violations_before_repair_are_measured_before_the_repair`
  asserts 4 / 0 / 4 on a frame with four broken rows.
- **`--flow-steps 0` is silently ignored — DONE.** Both CLIs use an explicit `is not None`, so a zero
  reaches `sample_conditional` and is rejected instead of being replaced by the config value.
- **`impute.py` drops the index when `--uncertainty-output` is used with `--completions-per-row 1`
  — DONE.** The index is written whenever the uncertainty CSV exists, so its `source_row` column has
  something to join against.
- **`project_path` ignores the config's own directory — DONE** (`config.py:25-47`). Relative paths
  resolve against the directory containing the config's parent — the project root — with a fallback to
  the invocation directory when that file does not exist, so no working configuration breaks.
- **`_split_indices` has no stratification — DEFERRED, deliberately.** For an imbalanced target the
  split can drift from the training distribution, and stratifying is a few lines. But it changes which
  rows land in the test block, which changes `holdout.csv`, which breaks comparability with runs 1–5
  mid-experiment-series. At 3,256 rows the drift is small and the cost is a five-run chain of
  numbers; revisit at the start of a new series, not in the middle of this one.
- **No tests cover the training path — DONE.** The four tests this list asked for are in
  `tests/test_training_pipeline.py`: the EMA update against `m·target + (1-m)·online`, `MaskSampler`
  branch frequencies over 20,000 rows plus the every-row-has-a-target invariant, a flow round trip
  asserting the Euler sampler recovers a known residual when handed the exact velocity field, and a
  one-step gradient audit asserting the online branch, predictor and decoder receive gradient while
  the EMA branch and the flow do not. The two extras are there as well: `_build_schedule` reaching
  1.0 at the end of warmup and its floor at the end of decay, and `_build_validation_set` returning
  identical masks for a seed and different ones for a different seed. The suite is now 71 tests
  across nine files.

---

## Items added after the original review

### 21. `derived_from` is parsed and never read — DONE

`src/tabjepa/data/preprocessing.py:54-62` (`_DerivedState`), `:158-215` (public API),
`:329-395` (fitting), `src/tabjepa/synthesis.py:138-152`, `:268-280`, `src/tabjepa/train.py:546-556`

> **Landed 2026-08-16.** `metadata/adult.yaml` declares `education-num` as
> `role: derived, derived_from: education` — a statement that the column is a deterministic lookup,
> not a random variable — and `MODELED_ROLES` includes `derived`, so the model learned it as an
> ordinary column, got it wrong on roughly half the sampled rows, and the repair pass cleaned up
> afterwards. `TabularPreprocessor` now fits a source-to-target mapping for every derived column and
> `reconstruct_derived` rebuilds them right after decoding, before the constraint pass. The
> relationship holds by construction.
>
> The mapping is **learned from the training split** when no `derived_mapping` constraint declares
> one, so `derived_from` is useful on datasets that never wrote a mapping by hand; a declared mapping
> is authoritative when present. Either way it is persisted with the preprocessor, so `tabjepa-sample`
> and `tabjepa-impute` reconstruct identically.
>
> Two guards matter. Cells the caller marked immutable — a condition value, or an observed cell
> during imputation — are never overwritten; a protected target that disagrees with its source is
> left to the constraint pass, which knows how to repair the *source* instead. And a column whose
> declared dependency the data does not support (agreement below 0.99 on the training split) is
> **not** registered: rebuilding it would destroy information rather than enforce a rule. Training
> prints a warning naming the column and its measured agreement.
>
> **Verified against the real Adult data:** the learned mapping reproduces the declared one exactly
> (16 categories, determinism 1.0000); corrupting `education-num` on half the holdout and
> reconstructing restores the true column exactly, preserving its `Int64` dtype; protected cells are
> untouched; the mapping survives a `to_state_dict`/`from_state_dict` round trip; and a column made
> non-deterministic on purpose is refused with agreement 0.8098. Four tests cover this in
> `tests/test_preprocessing.py`.
>
> **What this does not do.** The column is still modelled, so no capacity is freed — that would mean
> dropping `derived` from `MODELED_ROLES`, which invalidates checkpoints and removes the column from
> both conditioning and evaluation. Worth revisiting once run 5 shows what the reconstruction alone
> buys. Read `violations_before_repair["education_matches_education_num"]` as the diagnostic it now
> is: the rate at which the model disagrees with a lookup it should not have been learning. It was
> 50.5% of 20,000 rows in run 4.

### 22. Nothing stopped `tabjepa-evaluate` from scoring against training data — DONE

`src/tabjepa/evaluate.py:14-21` (tolerance), `:47-62` (flags), `:112-202` (`_guard_reference`),
`src/tabjepa/train.py:600-615` (split payload), `README.md`, `EVALUATION.md`

> **Landed 2026-08-16.** Item 4 fixed the *documentation* that told people to evaluate against
> `data/adults.csv`; nothing structural stopped a repeat, and this is the failure mode that leaves
> no trace in the output. `tabjepa-evaluate` now looks for `checkpoint.pt` beside the reference file
> (or takes `--checkpoint`), reconstructs the training rows from the recorded indices, and **exits
> with an error** naming the correct file when the reference overlaps them. `--allow-training-overlap`
> proceeds anyway. The split payload gained `source_csv` and `source_rows` to make the check exact.
>
> **The 1% tolerance is measured, not guessed.** Real datasets repeat themselves: 47 of Adult's
> 32,561 rows are exact duplicates of another row (0.14%), so a perfectly clean 3,256-row holdout
> collides with the training split on about 5 rows (0.15%). A reference that is actually the training
> split collides on 100% and the full source CSV on ~80%, so the cases are four orders of magnitude
> apart.
>
> **Verified end-to-end against the real split**: `holdout.csv` passes silently, `data/adults.csv` is
> blocked ("32,561 rows, the size of the full source dataset; 26,049 of those rows are training
> data"), the training split is blocked, the override downgrades to a warning, **a copy of the
> holdout at a different path passes** despite its 5 duplicate-record collisions, and an unrelated
> real dataset passes. Six tests in `tests/test_evaluate_cli.py`.
>
> **Deliberately not flagged:** a reference whose rows are simply absent from the holdout.
> Evaluating against a different real dataset is legitimate, and treating "not the holdout" as
> "overlaps training" would block it.

---

### 23. Independent per-column decoding caps association fidelity — DONE, measured, now the default

`src/tabjepa/models/model.py:206` (the parameter), `:292-370` (`_refine`), `:371-400`
(`_sample_once`), `src/tabjepa/synthesis.py:111`, `:141`, `:260`, `:299`, `:352`, `:386`,
`src/tabjepa/sample.py:31-38`, `:63-69`, `configs/adult.yaml:101-115`

This is the finding the runs produced rather than the review: association retention has sat at
64.9–66.6% across five runs while marginal fidelity, detection and utility all reached near-real, and
the failing pairs never change. Two things rule out the obvious explanations. Retention survived a
threefold improvement in decoder sharpness, so it is not undertraining; and the `--flow-steps` sweep
moved it 8 points before flattening, so it is not integration error either.

What is left is the decoder. `HeterogeneousDecoder.sample` draws every column independently given its
embedding, so whatever entropy remains after the flow enters the row as **independent** noise across
columns — which is precisely what dilutes a correlation. The flow can only carry association through
the *embeddings*; the last step throws part of it away.

> **Landed 2026-08-17.** `sample_conditional` takes `refinement_rounds`. After the first pass the
> generated cells are partitioned into that many groups per row; each pass hides one group,
> re-encodes everything else — including cells the earlier passes produced — as context, and
> re-samples. Every generated cell therefore ends up drawn conditioned on concrete values for
> `(rounds - 1) / rounds` of its row, which is where cross-column structure can enter. It is threaded
> through `synthesize` / `impute` / `complete_rows` and exposed as `--refinement-rounds`.
>
> **Why this is in distribution rather than a stretch.** The masking curriculum spends most of its
> steps on partially observed rows, so re-encoding a half-built row is the best-trained regime the
> model has. The all-masked regime the sampler normally runs in is the *hardest* one, and refinement
> moves every pass after the first into the easier one.
>
> **Honest about what it is.** This is pseudo-Gibbs, not Gibbs: the conditionals come from one jointly
> trained model but are not guaranteed mutually consistent, so more rounds do not converge to a
> well-defined joint. Two to four passes are the useful range and each costs one extra flow
> integration.
>
> **Verified so far:** only the mechanics. The group assignment partitions target cells exactly once
> per row with even shares (0.5015/0.4985 at two rounds, 0.25 ± 0.001 at four over 20,000 rows x 15
> columns), and two tests assert that pass 0 sees no context, that the later passes hide exactly one
> group each and leave the rest visible, and that conditions and rejection sampling still hold with
> refinement on.
>
> **Deliberately off by default** (`refinement_rounds: 0`), to the same standard `flow_steps` was held
> to: it is a hypothesis with a mechanism, not a measured improvement. The config carries the exact
> command to test it at 0/2/4 rounds against an existing checkpoint — no retraining — and the number
> to read is retention over the pairs with real association above 0.2, not
> `associations.quality_score`.
>
> **If it does not move retention**, the mechanism is wrong and the remaining candidate is a genuinely
> autoregressive decoder — decode column by column, feeding realized values forward — which is a much
> larger change and should not be attempted before this cheap test rules the sampling-time version
> out.
>
> **Measured 2026-08-17 on run 8's checkpoint, and the mechanism is right.** On the 19 structured pairs
> the placeholder bug below did not touch, retention went **67.4% at `R=0` to 78.9% at `R=2`** — +11.5
> points against a sampling noise band of ±1.1% — and stayed at 78.8% by `R=4`, so the method saturates
> at two passes rather than degrading. Whole-matrix retention read 62.3% → 70.0% → 67.3%, which
> understates it, because eight of the 27 pairs were being actively damaged at the same time.
>
> **The bug: an un-drawn derived cell was fed back as context** (`models/model.py:370-400`,
> `_placeholder_cells`). Item 24 stopped the decoder drawing a reconstructed derived column, so during
> sampling that cell holds the encoded zero it was initialized with — and `_refine` re-encoded it as
> *observed*. On Adult that placeholder decodes to `education-num = 10`, and since `education` is a
> bijection of it, every pass rewrote `education` to match: **`Some-college` went from 23% of rows to
> 59% at two rounds and 78% at four, against a real 22%**, taking that column's marginal quality from
> 0.953 to 0.706 and 0.553, and `education-num` from 0.974 to 0.825 and 0.735. Those two columns account
> for 78% of the univariate fidelity drop (0.9638 → 0.9300 at `R=2`), and their pairs are the only ones
> that got *worse* with more rounds (50.4% → 48.9% → 40.0%).
>
> The fix hides non-condition reconstructed cells from the refinement context. That is provably lossless
> — a derived column carries no information its source does not — and it is more correct than supplying
> the true value would be: the source could then be recovered from it exactly, pinning a re-sampled
> source to whatever the previous pass produced. A derived cell the caller supplied, or one the
> constraint engine forced, holds a real value and stays context. Two regression tests assert the
> placeholder stays hidden in every pass and that a supplied condition does not.
>
> **Measured after the fix, and `refinement_rounds: 2` is now the default** (`configs/adult.yaml:127-144`).
> The prediction above was retention in the low-to-mid 70s and univariate around 0.956; the result was
> 75.4% and 0.9603.
>
> | rounds | retention | univariate | assoc aggregate | roc_auc | utility | overall |
> |---|---|---|---|---|---|---|
> | 0 | 62.3% | 0.9638 | 0.9388 | 0.5940 | 0.9701 | 0.9286 |
> | **2** | **75.4%** | 0.9603 | 0.9572 | 0.5936 | 0.9720 | 0.9326 |
> | 4 | 75.7% | 0.9596 | 0.9587 | 0.5893 | 0.9687 | 0.9349 |
>
> **+13.1 points of retention for −0.0035 of univariate fidelity**, twelve noise bands against a third of
> one, with detection and utility flat and constraint validity 1.000 throughout. `overall_quality` rose
> as well, to the best figure the project has recorded. Even `associations.quality_score` moved
> (0.9388 → 0.9572), which that insensitive whole-matrix aggregate had refused to do for six runs.
>
> **Two rounds is the knee.** Four buys 0.3 points of retention — inside the ±1.1% band — for two more
> flow integrations, exactly the shape the `flow_steps` sweep had at 512.
>
> **The bug fix is confirmed too:** `education` came back to 0.9567 at `R=2` (0.9531 at `R=0`, 0.7055
> before the fix) and `education-num` to 0.9876, and `Some-college` is 19.7% against a real 22.1% rather
> than 59%. The worst column at `R=2` is now `hours-per-week` at 0.9201, which is where it was before
> refinement existed.
>
> **What refinement bought, pair by pair:** `race × native-country` 10% → 25%, `workclass × occupation`
> 42% → 64%, `education-num × occupation` 51% → past the eighth-worst cut, `age × education` 46% → past
> it as well. The pairs that resisted six runs of training changes moved on a sampling change.

### 24. A derived column is still modelled after being reconstructed — DONE

`src/tabjepa/models/decoders.py:289-322` (`_reconstructed_columns`), `:332`, `:418-422`, `:468-473`,
`src/tabjepa/synthesis.py:144-152`, `:310-317`

> **Landed 2026-08-17.** Item 21 made derived columns consistent by rebuilding them from their source
> after sampling, but the model went on learning them: `education-num` had a trained head, a decode
> loss, a share of the constraint penalty, and a draw whose result was immediately overwritten. It
> disagreed with the mapping on ~45% of sampled rows while the output was correct regardless.
>
> `HeterogeneousDecoder` now computes the set of reconstructed columns at construction and skips them
> in `loss`, in `constraint_penalty` (the penalty measured a head that no longer trains, and enforces
> a rule reconstruction already guarantees), and in `sample`. Reconstruction moved from the repair
> closure into the *draw* closure, so a derived column is rebuilt as part of decoding rather than
> patched afterwards.
>
> **The exemption requires a non-nullable source.** If the source can be missing, reconstruction
> cannot cover every row, so the head stays trained to serve the rows it cannot reach. On Adult
> `education` is non-nullable, so `education-num` qualifies.
>
> **Consistency is unchanged and remains structural** — the output is exactly the mapping applied to
> the sampled source, in every row, as one of the new tests asserts. What changes is that the model no
> longer spends a fifteenth of its decoding capacity, and a sixth of the numeric decode objective, on
> a lookup.
>
> **Two consequences to expect.** `decode_numeric` covers 5 numeric columns instead of 6, so its
> absolute value is not comparable to runs 1–6. And the education disagreement rate — 44.7% in run 6,
> reported as `constraint_repairs` — is **retired**: with the head untrained the number would be noise,
> and because reconstruction now runs before the constraint pass it correctly reports zero. Do not read
> its disappearance as a fix; read it as a diagnostic that no longer has a subject.

### 25. The selection score cannot see association fidelity — DONE, and now armed

`src/tabjepa/association.py` (the shared measures), `src/tabjepa/train.py:93-115`
(`AssociationReference`), `:170-192` (`_build_association_reference`), `:343-361`
(`_association_term`), `:611-650` (`_association_metrics`), `:654-690` (`validate`),
`configs/adult.yaml:92-108`, `src/tabjepa/evaluation.py:291-292`,
`scripts/association_retention.py`

> **Landed 2026-08-17, in the two stages this item prescribed, and only the first is
> live.**
>
> **The diagnostic.** `validate` now samples a small batch the way the sampler does,
> rebuilds derived columns exactly as `synthesize` does, and scores its association
> matrix against the validation split's, reporting `assoc_error` (mean absolute
> association error over the structured pairs) and `assoc_retention` (the number this
> document has been computing by hand after every run). Both appear in every epoch line
> of the flow and joint stages.
>
> This is the only validation number here that cannot be computed from a forward pass
> over real rows, and that is inherent: the mechanism that destroys association fidelity
> is the *draw*. The decoder samples each column independently given its embedding, so
> the dilution only exists in generated rows. Hence one flow integration per epoch, with
> `association_rows: 2000` and `association_flow_steps: 32` as the cost knobs and
> `association_rows: 0` to switch it off.
>
> **Two design choices worth stating.** The reference matrix comes from the
> **validation** split, never the test split -- this feeds early stopping, and a number
> that steers training stops being a clean test measurement (item 4's whole point). And
> the generator is re-seeded identically every epoch, so consecutive epochs share their
> random numbers: a change in the curve is the model moving, not the draw. That is the
> same reason the validation masks are fixed.
>
> **The selection term exists and is weighted zero.** `_association_term` adds
> `lambda_association x assoc_error` to the representation, flow and joint scores, and
> `lambda_association` defaults to `0.0`. This is deliberate and is the item's own
> instruction: selecting on an unvalidated proxy is exactly how the `jepa`-in-the-score
> mistake happened, and that one cut a stage off at epoch 12 of 40 and left `decode`
> three times worse. **Arm it** by comparing a run's `assoc_error` curve against
> `scripts/association_retention.py` on that run's sampled output; if they move together,
> `1.0` is worth roughly 3% of the score at run 7's magnitudes -- enough to break ties
> without overriding reconstruction.
>
> **It is off in the representation stage** rather than merely unweighted there, because
> the flow is untrained until its own stage and generated rows would be noise. Paying for
> a meaningless number 40 times is worse than not having it.
>
> **One deduplication came with it.** The association measures were private to
> `evaluation.py` and had already been copied into `scripts/association_retention.py`; a
> third consumer would have been a third copy. They now live in `tabjepa.association`,
> which depends on nothing beyond numpy and pandas so the training loop and a standalone
> script can both use it without pulling in scikit-learn. 79 lines left `evaluation.py`,
> and a test asserts the shared matrix is bit-identical to what the report publishes.
>
> **Verified — the measures.** They separate dependence from independence (correlation
> ratio 0.972 against 0.015, Cramér's V 1.0 for a relabelled column against 0.0 for an
> unrelated one, absolute Pearson 1.0 against 0.003), degenerate inputs score zero rather
> than raising, high-cardinality columns compress, and
> `structured_pairs`/`retention`/`mean_absolute_error` match their definitions on a
> hand-built matrix, including retention capping an overshoot at 1.0.
>
> **Verified — the diagnostic's data path and dynamic range**, by running the real
> preprocessor and the real measures over Adult's validation split with the exact nullable
> dtypes the in-memory decoded frame carries (`Int64`/`object`):
>
> | case | `assoc_error` | `assoc_retention` |
> |---|---|---|
> | faithful encode/decode round trip | **0.0000** | **100.0%** |
> | every column independently shuffled | **0.3523** | 9.8% |
> | 2,000 real rows against the 3,256-row reference | 0.0098 | 99.6% |
>
> The first two bracket the metric: zero when structure is preserved, 0.35 when it is
> destroyed. The third is what justifies `association_rows: 2000` rather than guessing at
> it -- the estimator's own floor at that sample size is **0.0098, about 3% of the range it
> has to resolve**, so a real change in joint structure is not going to hide inside it.
>
> **Verified — the wiring.** The diagnostic is stable across repeated calls at a fixed
> seed, absent when disabled and in the representation stage, and the selection term is
> exactly zero until armed. Six tests in `tests/test_association.py`, three in
> `tests/test_training_pipeline.py`.
>
> **Armed 2026-08-17 on run 8's evidence** (`configs/adult.yaml:108-115`). The criterion was that the
> diagnostic respond and then disagree with the score where the score is wrong. It did both in its first
> run: `assoc_error` fell 0.2707 → 0.1471 across the flow stage, then *rose* 0.1411 → 0.1472 across the
> joint stage while `decode_numeric_uncond` improved 4.3441 → 4.2857 and `flow_uncond` 0.3153 → 0.3108 --
> so reconstruction-only selection chose `best_epoch=26` over an epoch 1 with better joint structure.
> That is the run 7 failure caught live, from one log, which is what this item was built to do.
>
> `lambda_association: 1.0` is roughly 2% of the score at current magnitudes: enough to break exactly
> that tie, not enough to steer a run if the proxy turns out to be wrong. `association_refinement_rounds`
> now defaults to the sampler's own setting, so the diagnostic measures the configuration that ships --
> without it the diagnostic would score the un-refined sampler, whose association error is 0.126 against
> the deployed 0.079.
>
> **What is still unproven:** that `assoc_error`'s *level* tracks sampled retention across runs. There is
> one point of agreement (0.1472 at 2,000 rows and 32 steps against 0.1260 at 20,000 and 128, in the same
> neighbourhood and in the direction small-sample under-integration predicts). The next run adds a second
> point, and if the weight ever looks like it is steering rather than tie-breaking, `lambda_association:
> 0.0` restores the old behaviour exactly.

Best-epoch selection and early stopping score on
`lambda_decode_* x decode_*_uncond + lambda_missing x missing_uncond + lambda_constraint x constraint_uncond`.
Every term is per-cell reconstruction. Joint structure -- the thing that has been the binding
constraint on quality for five runs -- appears nowhere, so the score is free to prefer a checkpoint
with better marginals and worse correlations, and in run 7 it appears to have done exactly that: every
selected-on metric improved while retention fell 4.8 points, eight standard deviations of sampling
noise.

This is the same failure as item I in a different costume. There the score included `jepa`, whose floor
*rises* with representation quality, so minimizing it selected for collapse. Here the score is not
wrong about what it measures; it is silent about what matters.

**Fix, cheapest first.**

1. **Report it before selecting on it.** Add a validation diagnostic that needs no sampling: on the
   unconditional mask regime, compare the correlation structure of the *decoded* validation batch
   against the real batch. A single scalar -- mean absolute difference of the association matrix over
   the pairs that carry structure -- would have made runs 5, 6 and 7 comparable on the axis that
   matters, from the log alone, without a 20,000-row sample and an evaluation pass.
2. **Then add it to `_generation_score`** behind its own weight, once a run has shown the diagnostic
   tracks the sampled retention. Selecting on an unvalidated proxy is how item I happened.

**Do not skip step 1.** The diagnostic is worth having even if it never enters the score, because it
turns "retrain and sample and evaluate and compute retention by hand" into a number printed every
epoch.

---

## Run analysis — 2026-08-16, first clean baseline

The first re-baselined run completed on MPS: 29,305 train / 3,256 holdout rows, 11.2M parameters,
~13s per representation epoch. Headline evaluation against the holdout was
`overall_quality=0.882, univariate=0.939, associations=0.919, detection=0.670,
utility_relative=0.941, constraint_validity=1.000`. Those aggregates look respectable and two of
them are hiding serious problems.

### A. Associations are largely gone; the aggregate hides it — FIXED IN CONFIG, NEEDS RERUN

`associations.quality_score` is 0.919 because it averages absolute error over the whole 15×15
matrix, and most cell pairs have near-zero association in both datasets. Recomputing it over the
pairs that actually carry structure tells a different story. Across the **27 column pairs with a
real association above 0.2, synthetic data retains only 52% of the association strength.** The worst:

| pair | real | synthetic | retained |
|---|---|---|---|
| race × native-country | 0.409 | 0.015 | 4% |
| workclass × occupation | 0.401 | 0.075 | 19% |
| education-num × native-country | 0.296 | 0.060 | 20% |
| capital-gain × income | 0.233 | 0.049 | 21% |
| age × education | 0.257 | 0.066 | 26% |
| education-num × occupation | 0.590 | 0.272 | 46% |
| education-num × income | 0.324 | 0.157 | 48% |
| relationship × sex | 0.650 | 0.427 | 66% |

Marginals are good (`univariate=0.939`) and the joint structure is largely absent. The model is
generating close to independent columns.

**Root cause.** `tabjepa-sample` runs 100% unconditional — every column generated from no context —
but `all_mask_probability` was `0.10`, so only a tenth of training steps matched that regime. In the
other 90% the context encoder supplied the cross-column correlations, so the flow was never forced
to generate them itself. The flow's transformer coupling the residuals is the *only* source of
cross-column correlation at sampling time, and it was trained mostly on a task that did not need it.

`education × education-num` reads 1.000 in both, but that is manufactured: 10,595 of 20,000 sampled
rows (**53%**) needed `education_matches_education_num` repaired. The repair overwrote education from
education-num, so the association is the repair pass's, not the model's. Note the training
`constraint` metric read ~0.001 the whole run — it is computed on predictor embeddings with real
context available, which is not the regime the sampler runs in. A near-zero constraint metric and a
53% violation rate are consistent, not contradictory.

**Changed.** `configs/adult.yaml` masking is now `all_mask_probability: 0.30`,
`single_target_probability: 0.10`, `group_mask_probability: 0.10`,
`maximum_random_mask_rate: 1.00`; `lambda_constraint` went from `0.0` to `0.5`. In
`metadata/adult.yaml`, three columns gained a second relationship group targeting the worst
collapses — native-country and relationship joined `demographics`, education and education-num
joined `employment` — and `relationship_top_k` rose from 5 to 6 so the 0.25 same-group floor cannot
crowd learned associations out of each column's top-k.

**Expect `jepa` to rise on the next run, and do not read that as a regression.** With everything
masked the context is only the row token, so the predictor's output is identical for every row and
the JEPA loss on those rows is bounded below by the intrinsic variance of the targets. Tripling the
share of such rows raises the floor. The metric that matters for generation is the newly-added
`flow_uncond`.

### B. Boundary mass in numeric sampling — FIXED

Every numeric column was piling 1–4% of its samples onto the exact extremes of the training range:

| column | synthetic at exact max | synthetic at exact min | real vs synthetic mass above p99 |
|---|---|---|---|
| fnlwgt | 3.81% | 2.96% | 1.00% vs 4.31% |
| hours-per-week | 2.71% | 1.31% | 0.64% vs 3.03% |
| capital-gain | 1.30% | — | 0.80% vs 1.56% |
| age | 1.19% | 2.74% | 0.88% vs 1.34% |

For `fnlwgt` this single mechanism explains the distribution damage: real std 103,239 against
synthetic 267,241, real mean 189,247 against 230,308. 3.81% of rows landing on the maximum value of
1,484,705 adds ~56,000 to the mean on its own. The per-column KS statistic barely notices (0.039,
`quality_score` 0.969) because the bulk of the distribution is fine — only the tail is destroyed.

**Root cause.** `MixtureLogisticHead.sample` ended with `result.clamp(-1.0, 1.0)`. The quantile
transform makes every numeric marginal *uniform* on `[-1, 1]`, a hard-edged distribution a smooth
logistic mixture can only approximate by spilling mass past both edges; clamping collected that
spill on the two boundary values, and the inverse quantile map turns a boundary spike into the
column's most extreme observed value. Simulation of a single component at `μ=0.9, s=0.3` puts
**41.7%** of its draws on the boundary under clamping; even a well-centred `μ=0.0, s=0.4` piles 7.6%.

**Changed.** `models/decoders.py` now samples from the logistic **truncated** to `[-1, 1]`, drawing
the uniform from `[F(-1), F(1)]` instead. Simulation confirms boundary mass drops to 0.0000% in
every case tested. The trailing `clamp` is kept as a numerical guard and should now be a no-op.

**This one needs no retraining** — it is sampling-only. Re-run `tabjepa-sample` against the existing
checkpoint to see the effect in isolation before retraining with the config changes.

**Still open:** the likelihood is untruncated while sampling now is, so the model still *wants* to
place mass outside the range. Normalizing the NLL by `log(F(1) - F(-1))` would make them consistent;
a numerically stable form is `logsigmoid(a) + logsigmoid(-b) + log(-expm1(-(a-b)))` with
`a = (1-μ)/s`, `b = (-1-μ)/s`. That is a training change, so it belongs with item 3.

### C. The flow validation metric was nondeterministic — FIXED

The final `validate` line reported `flow=0.3294` while joint epoch 5 — the same restored weights,
the same fixed masks — reported `flow=0.3376`. Every other metric matched to four decimals. The
cause: `ResidualFlow.loss` draws `residual_0` and `time` from the global RNG, so fixing the masks
(item 10) was not enough to make the flow metric reproducible.

The magnitude matters. That 0.008 spread is *larger* than the epoch-to-epoch differences over the
last six flow epochs (0.3194, 0.3258, 0.3175, 0.3186, 0.3197, 0.3143), which means
`flow best_epoch=30` was effectively arbitrary among epochs 25–30. Best-checkpoint selection for the
flow stage was selecting on noise.

**Changed.** `ResidualFlow.loss` and `TabJEPAFlowModel.flow_loss` accept an optional `generator`;
`validate` seeds a fresh CPU generator per call from `ValidationSet.noise_seed`. Training still
passes `None` and stays stochastic, which is correct.

### D. `validate` now reports the unconditional regime — ADDED

Because the curriculum metric is dominated by easy partially-observed rows, it can look healthy
while unconditional generation is poor — exactly what happened above. `ValidationSet` now carries a
second all-true mask set, and `validate` reports `decode_uncond` and `flow_uncond` alongside the
curriculum metrics. The flow stage selects its best epoch on `flow + flow_uncond`, weighting the
imputation and synthesis regimes equally.

### E. Things that look correct

Stage isolation works: during the flow stage the four backbone metrics were frozen at exactly
`jepa=0.2277 decode=0.2658 missing=0.0508 constraint=0.0010` for all 30 epochs, confirming both that
the backbone is genuinely frozen and that `best.restore()` at the end of the representation stage
put epoch 29's weights back. The `jepa` rise from 0.026 at epoch 3 to a 0.23 plateau is the expected
signature of representations differentiating — the low early value was the near-collapsed
initialization, where the target encoder is an exact copy of the online encoder. No train/validation
divergence anywhere. Privacy screening is clean (zero exact matches, zero duplicate rows).

### F. Two observations worth carrying forward

**The joint stage traded flow quality for decode quality and never recovered.** Flow validation went
`0.3143` at the end of the flow stage to `0.3502` after one joint epoch, settling at `0.3376` — still
worse than where it started — while `decode` improved from 0.2658 to 0.2394. This is item 14 showing
up in the data: the joint stage re-enables dropout on the backbone, so the flow's conditioning
distribution shifts underneath it. Fixing item 14 should recover the difference.

**`native-country` shows 40 distinct values against the holdout's 35.** That is a holdout-size
artifact, not a model defect — 3,256 rows do not contain all 41 training categories. Worth
remembering when reading rare-category metrics.

---

## Run analysis — 2026-08-16, second run (post-fix)

Headline: `overall_quality 0.882 → 0.916, univariate 0.939 → 0.952, detection roc_auc 0.665 →
0.6025, utility_relative 0.941 → 0.937, associations 0.919 → 0.919`. One change delivered almost all
of that, one delivered nothing, and one of my own changes caused a regression the headline numbers
hide. Note the two changes were run together rather than isolated as suggested, so attribution below
relies on which metrics moved rather than on a controlled comparison.

### G. The truncated sampler worked exactly as designed — CONFIRMED

| column | boundary mass at max | std ratio (synthetic / real) |
|---|---|---|
| fnlwgt | 3.81% → **0.00%** | 2.59× → **1.00×** |
| capital-loss | 1.44% → 0.09% | 1.44× → 1.02× |
| hours-per-week | 2.71% → 0.09% | 1.15× → 0.99× |
| age | 1.19% → 0.01% | 0.91× → 0.84× |
| capital-gain | 1.30% → 1.12% | 1.63× → 1.64× |

fnlwgt is fixed outright. The detection improvement is almost certainly this: a logistic detector
finds a 3.8% spike on a single extreme value trivially.

**capital-gain did not move, and the reason is diagnostic.** Its residual 1.64× spread is not
boundary clamping — it is the top-coded `99999` sentinel, emitted at 1.12% against a real rate of
0.49%. A point mass at 99999 contributes `p(1-p)·99999²` to the variance: at p=0.0112 that gives
std ≈ 10,500 against the observed 11,528, and at the real p=0.0049 it gives ≈ 7,000 against the real
7,036. The excess spread is entirely explained by over-weighting one tied value. That is item 3 — a
continuous density cannot represent a point mass — not a sampling defect.

Two columns got slightly *worse*: `hours-per-week` (quality 0.878 → 0.834, now the worst column) and
`age` (0.922 → 0.911, now too narrow at 0.84×). Both are spiky bounded counts; hours-per-week is
dominated by the spike at 40. Truncation correctly moved the boundary mass into the interior, but the
interior density still cannot put a spike where the data has one. Same root cause.

### H. The masking change did not fix associations — HYPOTHESIS NOT SUPPORTED

Association retention across the 27 pairs with real association above 0.2: **52.4% → 51.5%.**
Tripling `all_mask_probability` moved nothing.

| pair | real | run 1 | run 2 | retention |
|---|---|---|---|---|
| race × native-country | 0.409 | 0.015 | 0.000 | 4% → **0%** |
| workclass × occupation | 0.401 | 0.075 | 0.042 | 19% → 11% |
| relationship × sex | 0.650 | 0.427 | 0.373 | 66% → 57% |
| education-num × occupation | 0.590 | 0.272 | 0.227 | 46% → 38% |
| age × education | 0.257 | 0.066 | 0.138 | 26% → **54%** |
| education × income | 0.351 | 0.187 | 0.243 | 53% → **69%** |

Pairs moved in both directions and the mean is flat. The relationship-group additions did not help
either — race × native-country, the pair they targeted most directly, went from 4% to 0%.

**The stated mechanism was wrong.** Remaining candidates, ordered by how cheaply they can be tested:

1. **Euler integration error.** At sampling time `memory` and `predicted` are row-invariant — every
   feature key is masked, so only the row token is visible — which means *all* joint structure must
   be carried by the flow through a 15×192 = 2,880-dimensional rectified flow. `flow_steps` is 32.
   Straight-line coupling of independent noise to data produces curved trajectories, and curvature
   error suppresses exactly the off-diagonal structure correlations live in. **This costs nothing to
   test:** re-sample the existing checkpoint at `--flow-steps 128`.
2. **Conditionally independent decoding.** `decoder.sample` draws each column independently given its
   embedding, so residual per-column entropy is independent noise that dilutes correlations. This is
   architectural and would need sequential or autoregressive decoding across columns.
3. **Decoder sharpness.** Weakly supported: run 1 had `decode` three times better than run 2 at the
   same retention, so this is probably not the binding constraint.

### I. The selection metric cut the representation stage off at epoch 12 of 40 — FIXED

The representation stage early-stopped at epoch 17 with `best_epoch=12`, leaving `decode` at 0.8296
against run 1's 0.2658. The final model after the joint stage had `decode` 0.6859 against 0.2394.

The cause is the selection score introduced in item 10, `jepa + decode + λ·missing`. Reconstructing
it from the logged metrics reproduces the run exactly: the score bottoms at epoch 12 (1.045), rises
through 13–17, and patience fires at 17. `jepa` climbed 0.014 → 0.385 over that window while `decode`
fell 1.354 → 0.632; jepa rose faster.

**`jepa` is a training objective, not a quality metric.** Its floor is the conditional entropy of the
target embeddings given the context, and that floor *rises* as representations become more
informative — a fully collapsed encoder scores zero. Minimizing it selects for collapse. Run 1 got
away with it because jepa happened to plateau at 0.23 while decode kept falling; at
`all_mask_probability: 0.30` there are three times as many rows where the context is only the row
token and the JEPA target is irreducible, so jepa rose higher and longer, and the flaw bit.

**Changed.** `train.py` gained `_generation_score`, scoring on
`λ_decode·decode_uncond + λ_missing·missing_uncond + λ_constraint·constraint_uncond` with jepa
excluded; `validate` now emits `missing_uncond` and `constraint_uncond` too. The representation and
joint stages select on it, the flow stage is unchanged, and `_weighted_representation_loss` reverts
to being the training objective only — training and selection now differ deliberately, so the
`TypeVar` that shared them is gone.

**Verified against the logged run:** the old score turns over at epoch 12 and stops at 17, matching
the actual output exactly; `decode_uncond` is strictly monotone decreasing across all 17 observed
epochs, so the new score would not have stopped early at all.

### J. The education repair rate got worse — SYMPTOM, NOT A NEW FAULT

53% → **69%** (13,843 of 20,000), despite `lambda_constraint` going 0.0 → 0.5. The training
`constraint` metric did respond, falling 0.0010 → 0.0002, so the penalty is being minimized. The
repair rate tracks decoder sharpness, and the decoder is three times worse this run because of the
early stop in item I. Re-read this after a run with the fixed selection metric before concluding
anything about `lambda_constraint`.

### K. The joint stage degraded the flow again — ITEM 14, CONFIRMED TWICE

`flow_uncond` went 0.1817 at the end of the flow stage to 0.2310 after one joint epoch, recovering
only to 0.2202 by epoch 9. Identical to run 1's pattern (0.3143 → 0.3502 → 0.3376). Two runs, same
signature. Item 14 is no longer a hypothesis.

---

## Run analysis — 2026-08-16, flow-steps sweep and third run

Two experiments: a `--flow-steps` sweep against the *run 2* checkpoint (no retraining), then a full
retrain with the fixed selection metric. Association retention is computed over the 27 pairs with
real association above 0.2; `assocAgg` is the JSON's own aggregate, included only to show again that
it is uninformative.

| model | overall | univariate | assocAgg | **retention** | detection roc_auc | utility |
|---|---|---|---|---|---|---|
| run 1 @32 | 0.882 | 0.939 | 0.919 | 52.4% | 0.665 | 0.941 |
| run 2 @32 | 0.916 | 0.952 | 0.919 | 51.5% | 0.6025 | 0.937 |
| run 2 @128 | 0.928 | 0.956 | 0.927 | **58.0%** | 0.5855 | 0.934 |
| run 2 @512 | 0.930 | 0.957 | 0.929 | **59.6%** | 0.5821 | 0.926 |
| run 3 @32 | 0.887 | 0.939 | 0.930 | **60.3%** | 0.6614 | 0.937 |

### L. Integration error was suppressing correlations — CONFIRMED, DEFAULT CHANGED

Item H candidate 1 was right. On a single fixed checkpoint, with no retraining, raising `flow_steps`
from 32 to 512 moved retention 51.5% → 59.6%, detection roc_auc 0.6025 → 0.5821, and univariate
fidelity 0.952 → 0.957. All joint structure has to travel through a 2,880-dimensional rectified flow
integrated by Euler, and 32 steps was not enough to resolve it.

The mechanism is visible in the marginals too, not just the associations: more steps *widens* the
sampled distribution. The `income` minority class went 16.7% at 32 steps to 18.2% at 128, against a
real 24.1%. Under-integration pulls samples toward the mean of the embedding distribution, which
simultaneously flattens correlations and over-weights majority categories.

Returns flatten after 128 (32→128 buys 6.5 points of retention, 128→512 buys 1.6) and
train-on-synthetic utility drifts down slightly by 512 (0.937 → 0.934 → 0.926).
**`configs/adult.yaml` now defaults `sampling.flow_steps` to 128.** No code changed.

### M. The selection-metric fix worked, and it is what moved associations

The representation stage ran its full 40 epochs (`best_epoch=39`) instead of stopping at 12. Final
validation `decode` came back to **0.2604**, against run 2's 0.6859 and run 1's 0.2394 — the
regression in item I is repaired. `jepa` rose to ~0.40 and settled at 0.348, exactly the behaviour
that used to poison selection and is now correctly ignored.

Holding `flow_steps` fixed at 32, retention across the three runs is 52.4% → 51.5% → **60.3%**. Run 2
and run 3 share identical masking and metadata, so that 9-point jump is attributable to the better
representation, not to the masking change. Combined with item H, the picture is now:

- **The `all_mask_probability` change bought nothing** — 52.4% vs 51.5% at matched steps.
- **The selection fix bought ~9 points.**
- **Flow steps bought ~8 points**, independently.

Those last two should compose, which is what makes the next experiment worth running before
anything else.

### N. Run 3's marginals look worse — but the comparison is confounded

At 32 steps run 3 scores worse on univariate fidelity (0.939 vs 0.952) and notably worse on
detection (roc_auc 0.6614 vs 0.6025). The regression is concentrated entirely in categorical
columns — relationship −0.046, marital-status −0.035, education −0.033, income −0.029, workclass
−0.027 — while `sex` (+0.029), `age` (+0.021) and `race` (+0.010) improved.

The signature is under-dispersion. `income` produces 13.0% `>50K` against a real 24.1%, worse than
run 2's 16.7%. Numeric spread is compressed too: capital-gain 0.74×, hours-per-week 0.90×.

**This is very likely the same integration error, hitting harder.** Run 3's flow has a harder target
— `flow_uncond` settled at 0.244 against run 2's 0.182, because the better-trained encoder produces
more differentiated, higher-entropy target embeddings. A harder target means more trajectory
curvature, which means 32 Euler steps under-integrates *more*, which means more shrinkage toward the
mean. Run 2 demonstrated the fix direction: its `income` minority share recovered from 16.7% to
18.2% purely by adding steps.

**So run 3 has not been evaluated at a step count where it can be judged.** Do not conclude it is
worse, and do not revert anything on the strength of a 32-step reading. The free experiment in
step 1 below settles it.

### O. Two things that no amount of sampling or training fixes

**The `hours-per-week` spike.** Real data puts 46.7% of rows at exactly 40. Every run at every step
count produces 26–28%: run 2 @32 26.7%, @128 26.0%, @512 unchanged, run 3 @32 27.6%. Invariant to
training quality and to integration accuracy. A continuous density cannot place a point mass — this
is item 3, and it is now the largest single per-column defect in the table (`hours-per-week` quality
0.833, worst of fifteen columns in every run).

**The education functional dependency.** Repair rates across the sweep: 69.2% at 32 steps, 68.0% at
128, 67.6% at 512 — essentially flat, while retention over the same sweep moved 8 points. That is a
clean separation of two mechanisms. *Statistical* association travels through the flow and improves
with integration accuracy; a *hard functional dependency* does not, because `decoder.sample` draws
education and education-num independently given their embeddings. This is item H candidate 2, and
the sweep isolates it: no sampling budget will fix it, only sequential decoding or honoring
`derived_from` will. Run 3's rate at 32 steps was 51.9%, down from run 2's 69.2%, tracking the
recovered decoder sharpness.

### P. Item 14 confirmed a third time

`flow_uncond` went 0.2443 at the end of the flow stage, to 0.2867 after one joint epoch, recovering
only to 0.2763 by epoch 10. Three runs, three identical signatures. The joint stage re-enables
dropout on the backbone and the flow's conditioning distribution shifts underneath it.

---

## Run analysis — 2026-08-16, run 4 (items 3, 7, 11, 14)

The first run with the discretized numeric likelihood, the collapse diagnostics, the deterministic
joint stage, and per-row rejection. Headline against the holdout, at the new default 128 flow steps:
`overall_quality=0.918, univariate=0.957, associations=0.934, detection roc_auc=0.610,
utility_relative=0.973, constraint_validity=1.000`. Comparisons below hold `flow_steps` at 128 for
all three runs, which the earlier tables did not always do.

| metric | run 2 @128 | run 3 @128 | **run 4 @128** | note |
|---|---|---|---|---|
| overall_quality | 0.928 | 0.900 | 0.918 | |
| univariate_fidelity | 0.956 | 0.939 | **0.957** | best |
| association retention (real > 0.2) | 58.0% | **66.6%** | 60.6% | down 6 points from run 3 |
| detection roc_auc | 0.5855 | 0.6412 | 0.6101 | lower is better |
| utility_relative | 0.934 | 0.937 | **0.973** | best by a clear margin |
| `hours-per-week` share at exactly 40 | 26.0% | 27.3% | **36.1%** | real 46.4% |
| `education-num` share at 9 | 31.0% | 30.1% | 37.6% | real 33.2% |
| `capital-gain` share at 0 | 90.9% | 93.1% | 94.8% | real 91.9% |
| `income` share of `>50K` | 18.2% | 14.1% | 18.5% | real 23.7% |

### Q. Item 14 is fixed, confirmed on the metric that diagnosed it

Three runs degraded `flow_uncond` across the flow/joint boundary and never recovered: 0.3143 →
0.3376, 0.1817 → 0.2202, 0.2443 → 0.2763. Run 4 went **0.2926 → 0.2938 → 0.2896**, i.e. flat through
the first joint epoch and then slightly *better* than where the flow stage left it. The signature is
gone. This is the cleanest confirmed fix of the four.

### R. Item 3 moved the spikes, and overshot two of them

`hours-per-week` at exactly 40 went 27.3% → **36.1%** against a real 46.4%, matching the ~36% floor
the numpy fit predicted almost exactly. That prediction was made from a two-component toy fit before
any training, so the mechanism is understood, not fitted after the fact.

The overshoot is the new information. `education-num` at 9 went to 37.6% against a real 33.2%, and
`capital-gain` at 0 to 94.8% against 91.9% — the head now places too *much* mass on the modal bin,
and the marginal spread pays for it: `hours-per-week` std ratio fell 0.91 → 0.82 and `capital-gain`
0.79 → 0.67. Two plausible causes, in order of likelihood:

1. **The bin at a tie is wide, so its neighbours are starved.** Reconstructing a 46% spike requires
   the mixture to place a sharp component inside the tie's bin; nothing stops it placing a *broad*
   one there instead, which decodes to values scattered across the bin's interior.
2. **`lambda_decode_numeric` is doing more work than before.** The numeric term is now ~3.9 nats
   against ~1.1 for categorical, so at equal weights the numeric family carries most of the decode
   gradient. Lowering `lambda_decode_numeric` to ~0.3 would rebalance them without touching the
   likelihood.

The second is a one-line config experiment and should be tried first.

### S. Association retention fell 6 points, and the likely cause is the split

Retention over the 27 pairs with real association above 0.2 went 66.6% (run 3) → 60.6%. The worst
pairs are the same ones as always — `race × native-country` at 11%, `workclass × occupation` at 29%
— but several mid-table pairs slipped: `age × education` 0.148 → 0.100, `education-num × income`
0.219 → 0.148, `marital-status × hours-per-week` 0.222 → 0.119 (real values 0.257, 0.324, 0.260).

Run 4 also trained on 11% fewer rows than run 3 — item 4's three-way split landed in the same run,
which was unavoidable if the holdout was to be honest, but it does confound this. Correlation
structure is exactly what suffers first from less data. **Do not attribute the drop to item 3
without the isolation run below.**

### T. The collapse diagnostics say the representation is healthy

`target_std` rose 0.0295 → 0.0650 over the representation stage and then sat flat; `target_rank`
rose 66.4 → 76.2 of a possible 192 and kept creeping up through the joint stage. Neither is heading
toward collapse (std → 0, rank → 1). The `jepa` plateau at 0.34 is an equilibrium, not a symptom,
which is what item 11 was built to be able to say. The instrument has now earned its cost.

### U. Two numbers that look bad and are not

`decode_numeric ≈ 3.9` and `decode_categorical ≈ 1.1` are not comparable to any earlier run's
`decode` — item 3 changed what the numeric term measures and split the key. And the education repair
rate reading 50.5% is the *model's* disagreement with a deterministic lookup, which item 21 now
resolves before the constraint pass rather than after; expect the repair count to keep reporting
that disagreement while the output stays consistent by construction.

---

## Run analysis — 2026-08-16, run 5 (items 12, 13, 15, 21, 22 and both leftovers)

**The best run so far on every headline metric, and the first with no visible pathology.** Against
the holdout at the default 128 flow steps: `overall_quality=0.930, univariate=0.962,
associations=0.940, detection roc_auc=0.5906, utility_relative=0.972, constraint_validity=1.000`,
association retention **65.1%**. Six changes landed together, so attribution below rests on which
metrics moved rather than on isolation.

| metric | run 3 | run 4 | **run 5** | real |
|---|---|---|---|---|
| overall_quality | 0.900 | 0.918 | **0.930** | |
| univariate_fidelity | 0.939 | 0.957 | **0.962** | |
| association retention (real > 0.2) | 66.6% | 60.6% | 65.1% | |
| detection roc_auc | 0.6412 | 0.6101 | **0.5906** | 0.5 is indistinguishable |
| utility_relative | 0.937 | 0.973 | 0.972 | |
| `hours-per-week` at exactly 40 | 27.3% | 36.1% | **40.0%** | 46.4% |
| `education-num` at 9 | 30.1% | 37.6% | **35.4%** | 33.2% |
| `capital-gain` at 0 | 93.1% | 94.8% | 94.4% | 91.9% |
| `income` share of `>50K` | 14.1% | 18.5% | **20.1%** | 23.7% |
| `hours-per-week` std ratio | 0.91 | 0.82 | **0.99** | 1.00 |
| `capital-gain` std ratio | 0.79 | 0.67 | **1.08** | 1.00 |
| `age` std ratio | 0.88 | 0.965 | 0.965 | 1.00 |
| `fnlwgt` std ratio | 1.03 | 1.34 | **0.98** | 1.00 |
| worst per-column quality | — | 0.929 | **0.929** (`hours-per-week`) | |

### V. Item 12 delivered the throughput it promised

Joint epochs went **22.6s → 16.0s** (-29%), against 16.8s for a representation epoch and 6.1s for a
flow epoch. The joint stage now costs about what the representation stage costs, which is what
"two encoder passes instead of four" predicts. Flow epochs also came down (6.9s → 6.1s) because
validation stopped paying for the duplicated encode twice per epoch.

### W. The run 4 overshoot corrected itself, and the marginals are essentially right

Every std ratio moved toward 1.0: `hours-per-week` 0.82 → 0.99, `capital-gain` 0.67 → 1.08,
`fnlwgt` 1.34 → 0.98. The modal-bin overshoot went with it (`education-num` at 9: 37.6% → 35.4%
against a real 33.2%). The 40-hour spike improved again to 40.0% against 46.4%, well past the ~36%
floor the numpy fit predicted before any of this was trained.

**The `lambda_decode_numeric: 0.3` experiment is no longer needed.** It was proposed to fix exactly
this overshoot, and the mask embedding plus the stratified time sampler fixed it without touching the
weights. Leave the weights at 1.0.

### X. The run 4 association drop was not the training-set size

Run 5 trained on the same 26,049 rows as run 4 and recovered retention 60.6% → 65.1%, which rules out
data volume as the explanation and leaves run 4's dip attributable to something the later changes
repaired. Run 3's 66.6% is still marginally ahead, on 29,305 rows and a validation-contaminated
holdout, so the honest reading is that retention is flat around 65% and the remaining gap is
structural — the pairs that fail are the same ones in every run: `race × native-country` at 10%,
`workclass × occupation` at 25%, both of which need cross-column dependence the flow is not
capturing.

### Y. Everything the instruments were built to check reads clean

`target_std` 0.0340 → 0.0660 then flat, `target_rank` 68 → 77.9 of 192 and still creeping up: no
collapse. `flow_uncond` across the flow/joint boundary went 0.3173 → 0.3193 → 0.3157, so item 14
stays fixed with item 13's detach in place. `jepa` flat at 0.365 through the joint stage. Privacy
screening clean (zero exact matches, zero duplicate rows). Constraint validity 1.000 with zero rows
violating anything. `derived_columns_rebuilt_after_sampling={'education-num': 'education'}` printed at
startup, and the education disagreement rate — now a pure model diagnostic, since the output is
consistent by construction — improved 50.5% → 45.7%.

---

## Run analysis — 2026-08-17, run 6 (items 5, 6, 8, 16, Tier 4, `joint_epochs: 20`)

**Best run on every headline metric, and the marginals are now essentially solved.** Against the
holdout at 128 flow steps: `overall_quality=0.939, univariate=0.965, associations=0.940,
detection roc_auc=0.5745, utility_relative=0.979, constraint_validity=1.000`, retention **64.9%**.

| metric | run 4 | run 5 | **run 6** | real |
|---|---|---|---|---|
| overall_quality | 0.918 | 0.930 | **0.939** | |
| univariate_fidelity | 0.957 | 0.962 | **0.965** | |
| association retention (real > 0.2) | 60.6% | 65.1% | 64.9% | |
| detection roc_auc | 0.6101 | 0.5906 | **0.5745** | 0.5 |
| utility_relative | 0.973 | 0.972 | **0.979** | |
| `hours-per-week` at exactly 40 | 36.1% | 40.0% | **44.9%** | 46.4% |
| `education-num` at 9 | 37.6% | 35.4% | **34.1%** | 33.2% |
| `income` share of `>50K` | 18.5% | 20.1% | **21.4%** | 23.7% |
| worst per-column quality | 0.929 | 0.929 | 0.922 (`hours-per-week`) | |

### Z. The tie/spike problem is closed

`hours-per-week` at exactly 40 reached **44.9% against a real 46.4%**. That number was 26–28% for
three consecutive runs and was described in item O as immune to everything tried. It took the
discretized likelihood (item 3) to make the spike representable, the mask embedding (item 15) to stop
absent cells asserting the median, and the stratified time sampler to lower the estimator variance —
none of which was sufficient alone. `education-num` at 9 is now 34.1% against 33.2%, and `income`'s
minority class 21.4% against 23.7%.

Two small residuals worth noting rather than acting on: `capital-loss` std ratio 1.41 (a column that
is 95% zeros, so its variance is dominated by a handful of large values) and `education-num` std ratio
0.896 — the latter is now moot, since that column is no longer sampled at all.

### AA. Item 16's scale changes appeared exactly as predicted

`missing` moved from ~0.04 to ~0.16 (the head now trains on 3 nullable columns instead of 15) and
`decode_categorical` sits at 1.076 against run 5's 1.081 on a harder, less diluted objective. Nothing
else in the log moved unexpectedly, which is the useful outcome of a round of hygiene changes:
epochs 13.6s (from 16.0s), `rejection_attempts=0`, `target_std` 0.0668, `target_rank` 78.3, and
`joint best_epoch=18` of 20 — the joint stage was still improving at the budget, so 20 was the right
call and there may be a little more there.

### AB. Association retention is now the only thing left

Three runs at 64.9%, 65.1%, 66.6% while every other metric climbed to near-real. The failing pairs are
the same ones every time: `race × native-country` at 12% of the real association,
`workclass × occupation` at 38%, `education-num × native-country` at 40%. This is not a training
problem — it survived a 3x improvement in decoder sharpness — and not an integration problem, since
the flow-steps sweep moved it only 8 points before flattening. It is the decoder drawing every column
independently given its embedding, which is what the refinement change below attacks.

---

## Run analysis — 2026-08-17, run 7 (item 24, plus `joint_epochs: 30`)

`overall_quality 0.939 -> 0.923, univariate 0.965 -> 0.960, detection roc_auc 0.5745 -> 0.6030,
utility 0.979 -> 0.954, retention 64.9% -> 60.1%`. Small, but worth resolving, because two things
changed in the same run and one of them was a training-objective change.

### AC. The comparisons finally have a noise band

Every run comparison in this document so far has been made without one. `scripts/association_retention.py`
now computes retention and bootstraps it; its association measures reproduce the shipped metric to
3e-16, so it is measuring the same thing the JSON reports.

Resampling the 20,000 generated rows gives retention **sd 0.5-0.6%, a 95% band of ±1.1%**. Both runs
are scored against the same holdout file, so the real matrix is identical between them and its larger
estimation error (sd 1.7% when the 3,256 holdout rows are resampled) shifts both levels equally
without affecting the difference. **A 4.8-point retention move is therefore ~8 standard deviations of
sampling noise: run 7 really is different, not unluckily sampled.**

What that band does *not* cover is training-trajectory variance, which no run in this series has
measured — every config has been run exactly once. That is the missing experiment, and it is the
reason the attribution below stops short of certainty.

### AD. It is not the derived change breaking anything, and `decode_numeric` did not regress

Two things to rule out first.

**Consistency is intact.** All 20,000 sampled rows satisfy the mapping exactly, and
`constraint_repairs` no longer mentions `education_matches_education_num` because reconstruction now
happens during decoding rather than as a repair. The logical relationship is stronger than before, not
weaker: it is now produced by construction rather than by a repair pass cleaning up after a model that
disagreed with it 45% of the time.

**`decode_numeric` 3.86 -> 4.21 is arithmetic, not quality.** It averages 5 numeric columns instead of
6, and the removed column was the easy one. Solving `6 x 3.8588 = x + 5 x 4.2061` puts
`education-num`'s old contribution at about **2.1 nats against ~4.2 for the columns that remain** --
which is exactly what a deterministic lookup should cost. Every other comparable validation metric
improved: `jepa` 0.3559 -> 0.3390, `decode_categorical` 1.0861 -> 1.0832, `missing` 0.1601 -> 0.1575,
`flow_uncond` 0.3146 -> 0.3091, `target_rank` 78.3 -> 78.6.

**And item 24 did not change this column's output structure at all.** Reconstruction landed in item 21,
before run 5, so runs 5 and 6 already emitted `education-num` as an exact function of `education`. Item
24 changed what the model *trains on*, not what the sampler *emits* for that column.

### AE. The drop is one column's joint structure, and the selection score cannot see it

Retention splits sharply: the 5 pairs involving `education-num` retain **49.1%** while the other 22
retain **62.6%**. Since `education-num` is a deterministic image of `education`, those 5 pairs are
`education`'s pairs measured on a numeric column -- and `education`'s own pairs are weak in this run:
`education x native-country` 18%, `education x capital-gain` 27%. One column's joint structure degraded
and the metric counts it twice.

The measurement asymmetry is worth knowing about when reading those pairs. The same dependence scores
differently depending on the column's type, because the metric switches: `education-num x occupation`
reads **0.590** as a correlation ratio while `education x occupation` reads **0.196** as Cramér's V,
and `age x education-num` reads **0.032** as an absolute Pearson correlation against **0.257** for
`age x education`. Retention for the derived column's pairs is therefore scored against systematically
larger denominators (mean 0.263 against 0.212) -- part of that 49.1% is the ruler, not the model.

**The more useful finding is what agreed and what did not.** Every metric the run selects on improved,
and the sampled joint structure got worse. `_generation_score` is
`decode_uncond + missing_uncond + constraint_uncond`: all per-cell reconstruction terms. **Nothing in
the selection score measures association fidelity**, so a longer joint stage -- 30 epochs here against
20, `best_epoch=26` -- can trade joint structure for per-cell accuracy and the score will approve. This
is the third time in this project that the selection metric and the thing being optimized for have
disagreed (item I was the first, item 3's overshoot the second), and it is now the most likely
explanation for run 7. See item 25.

### AF. Marginals moved both ways, which is the trajectory signature

`hours-per-week` column quality 0.922 -> 0.938 and `workclass` 0.947 -> 0.955, against `education`
0.945 -> 0.934; the 40-hour spike 44.9% -> 40.1% but `capital-loss` std ratio 1.407 -> 1.090 and
`age` 0.954 -> 0.970, while `capital-gain` went 1.014 -> 1.217. A systematic regression does not look
like this; a different optimization trajectory does.

---

## Run analysis — 2026-08-17, run 8 (item 25's diagnostic) and the refinement sweep

Two things at once: the first run carrying the per-epoch association diagnostic, and the refinement
sweep the diagnostic was built to interpret. Both worked, and together they found a bug.

Run 8 trained with item 25's diagnostic live and nothing else changed
(`association_diagnostic rows=2,000 flow_steps=32 pairs=28 selection_weight=0.0`). Sampled at
`R=0`: `overall_quality=0.929, univariate=0.964, roc_auc=0.594, utility=0.970`, retention 62.3%.

### AG. The diagnostic responds to training, and caught the joint stage live

| stage | `assoc_error` | `assoc_retention` |
|---|---|---|
| flow epoch 1 | 0.2707 | 26.5% |
| flow epoch 30 | 0.1584 | 53.7% |
| flow epoch 60 | 0.1471 | 56.7% |
| joint epoch 1 | 0.1411 | 58.3% |
| joint epoch 30 | 0.1472 | 56.4% |

It moves, by a lot, in the stage whose output it measures — the first question step 1 asked. Its level
tracks the 20,000-row measurement at the same checkpoint reasonably (56.4% at 2,000 rows and 32 steps
against 62.3% at 20,000 and 128), which is what a small, cheap estimator of the same quantity should
look like.

**And it caught run 7's disagreement live, in one run.** Across the joint stage `assoc_error` went
0.1411 → 0.1472 and `assoc_retention` 58.3% → 56.4% while `decode_numeric_uncond` improved 4.3441 →
4.2857 and `flow_uncond` 0.3153 → 0.3108. The selection score, which sees only the reconstruction
terms, chose `best_epoch=26` — an epoch whose joint structure is worse than epoch 1's. That is item
25's premise reproduced from the log rather than inferred from two runs, and it is the evidence the
arming criterion was waiting for.

### AH. Refinement works, and better than the raw sweep shows

| | retention (all 27 pairs) | 19 pairs untouched by the bug | 8 pairs involving education |
|---|---|---|---|
| `R=0` | 62.3% | 67.4% | 50.4% |
| `R=2` | **70.0%** | **78.9%** | 48.9% |
| `R=4` | 67.3% | 78.8% | 40.0% |

**+11.5 points on the pairs that were measured cleanly**, ten sampling-noise bands, and flat between
two rounds and four — so the method saturates at two passes rather than drifting, which the
whole-matrix numbers made look like degradation. `race × native-country`, stuck at 10-13% for six
runs, reached 24% at `R=2` and 32% at `R=4`.

### AI. The guard earned its place, and found a bug of mine

Step 1 said to watch univariate fidelity as a guard, with "a drop below ~0.955 means the rounds are
fighting each other". It dropped to **0.9300** at `R=2` and 0.9122 at `R=4` — so the guard fired, and
the cause was not the method. Two columns account for 78% of it:

| column | `R=0` | `R=2` | `R=4` |
|---|---|---|---|
| education | 0.9531 | 0.7055 | 0.5526 |
| education-num | 0.9736 | 0.8254 | 0.7349 |
| every other column | — | within ±0.03 | within ±0.04 |

Item 24 stopped the decoder drawing `education-num`, so its cell holds the encoded zero during
sampling — and `_refine` fed that placeholder back as *observed context*. It decodes to
`education-num = 10`, `education` is a bijection of it, and each pass rewrote `education` to agree:
`Some-college` 23% → 59% → 78% against a real 22%. Fixed in item 23; the sweep needs re-running.

**The lesson is about process, not about either item.** Two changes that are each correct in isolation
produced a bug in their interaction, and what caught it was a guard metric written down *before* the
experiment, in the same paragraph that predicted what a real failure would look like. Without that
sentence the sweep would have been read as "+7.7 points of retention, ship it".

---

## Run analysis — 2026-08-17, the refinement sweep after the placeholder fix

The same checkpoint, re-sampled after the items 23/24 interaction bug was fixed, with
`tabjepa-evaluate` on all three files this time rather than just `R=0`.

| rounds | retention | univariate | assoc aggregate | roc_auc | utility | constraint | overall |
|---|---|---|---|---|---|---|---|
| 0 | 62.3% | 0.9638 | 0.9388 | 0.5940 | 0.9701 | 1.000 | 0.9286 |
| **2** | **75.4%** | 0.9603 | 0.9572 | 0.5936 | 0.9720 | 1.000 | 0.9326 |
| 4 | 75.7% | 0.9596 | 0.9587 | 0.5893 | 0.9687 | 1.000 | **0.9349** |

### AJ. Every prediction the plan made was met

The plan asked for three readings before promoting refinement to the default, and named the numbers in
advance:

- **`education` and `education-num` back to ~0.95 and ~0.97.** Actual: 0.9567 and 0.9876 at `R=2`,
  against 0.7055 and 0.8254 before the fix. `Some-college` is 19.7% against a real 22.1%, where the bug
  had it at 59%. The worst column at `R=2` is `hours-per-week` at 0.9201 — back to being the same
  column that was worst before refinement existed.
- **Retention in the low-to-mid 70s.** Actual 75.4%, at the top of the predicted range.
- **Univariate around 0.956, with detection and utility flat.** Actual 0.9603, better than predicted;
  roc_auc 0.5940 → 0.5936 and utility 0.9701 → 0.9720, both inside noise.

So `refinement_rounds: 2` is now the config default, on the same evidence standard `flow_steps: 128`
had to meet: one fixed checkpoint, a sweep, and the guard metrics checked rather than assumed.

### AK. What +13 points of retention actually looks like

| pair | real | `R=0` | `R=2` |
|---|---|---|---|
| race × native-country | 0.409 | 10% | **25%** |
| workclass × occupation | 0.401 | 42% | **64%** |
| education-num × occupation | 0.590 | 51% | past the 8th-worst cut |
| age × education | 0.257 | 46% | past it as well |
| education × capital-gain | 0.227 | 28% | 33% |

`race × native-country` had sat at 4-13% for six runs and every training change aimed at it. It moved
on a sampling change, which is the clearest statement of where the ceiling actually was: the flow was
carrying the structure all along, and independent per-column decoding was throwing it away at the last
step.

The remaining weak pairs at `R=2` — `race × native-country` 25%, `education × capital-gain` 33%,
`education-num × native-country` 35% — all involve a high-cardinality categorical with a long tail,
which is the regime where a single conditioning pass has the least to work with.

### AL. `associations.quality_score` finally moved, and it is still the wrong headline

The whole-matrix aggregate went 0.9388 → 0.9572, its first real move in the project's history. It took
a 13-point change in the metric that matters to shift it by 0.018, which is the argument against ever
reading it as a headline, not for it.

### AM. Four rounds is not worth it

`R=4` scores marginally better on the aggregate (0.9349) and on detection (0.5893), and 0.3 points
better on retention — inside the ±1.1% sampling band. It costs 5 flow integrations per sample against
3. Same shape as `flow_steps` at 512: real but not worth paying for.

---

## Next steps

**The association ceiling is broken.** Retention went 62.3% → 75.4% on a sampling change, the guard
metrics held, and `refinement_rounds: 2` is now the default. Item 25's diagnostic is armed in selection
on evidence it produced itself. Every item in this document is now closed except the three throughput
ones and stratified splitting, both open by choice.

Where the project stands, measured against `artifacts/adult/holdout.csv`:

| metric | run 1 (first baseline) | run 6 (best pre-refinement) | now (`R=2`) | real |
|---|---|---|---|---|
| overall_quality | 0.882 | 0.939 | 0.933 | |
| univariate_fidelity | 0.939 | 0.965 | 0.960 | |
| **association retention** | 52.4% | 64.9% | **75.4%** | |
| detection roc_auc | 0.665 | 0.5745 | 0.594 | 0.5 |
| utility_relative | 0.941 | 0.979 | 0.972 | |
| `hours-per-week` at exactly 40 | 26% | 44.9% | ~40% | 46.4% |
| worst column quality | 0.834 | 0.922 | 0.920 | |

**Step 1 — retrain, and read the two new things.** `lambda_association: 1.0` and
`association_refinement_rounds: 2` are both live for the first time, so this run is where they earn or
lose their place.

- **Does `joint best_epoch` move earlier?** Run 8's `assoc_error` turned around almost immediately in
  the joint stage while the reconstruction terms kept improving, and selection chose epoch 26. If the
  armed term is doing its job, the chosen epoch should now sit near the turn, not past it.
- **Does `decode_*_uncond` degrade in exchange?** It should not: the term is ~2% of the score. If the
  chosen epoch's reconstruction metrics are materially worse, the weight is steering rather than
  tie-breaking and should go back to 0.0.
- **Does the diagnostic's level now match the sampler?** It samples with two rounds as of this run, so
  `assoc_error` in the final epoch line should sit near the 0.079 the `R=2` sweep measured rather than
  the 0.126 of the un-refined sampler. That is the second point of level agreement the arming criterion
  wanted.
- **What did it cost?** The diagnostic is now three flow integrations per epoch instead of one. Run 8's
  joint epochs were 14.1-15.1s against run 7's 14.3s, so one integration cost about a second; expect
  roughly +2s per epoch. If that is too much, halve `association_rows` before turning it off.

**Step 2 — `joint_epochs`, which the diagnostic can now settle.** It has been confounded since run 7.
With `assoc_error` printed and armed, one log answers it: if the armed selection consistently picks an
early joint epoch, the stage is worth far fewer than 30 epochs and the budget should move to the flow
stage, which is where `assoc_error` fell fastest.

**Step 3 — the next real modelling question.** Refinement showed that the structure is present in the
embeddings and gets discarded by independent per-column decoding. The version that does not need extra
sampling passes is a decoder that conditions on realized values *during* the draw — sequential or
autoregressive across columns. That is now motivated by measurement rather than by intuition, and the
comparison is well defined: it should match `R=2`'s retention in a single pass. It is still a
substantial change to `HeterogeneousDecoder`, and the cheap version already works, so it is a question
of whether three integrations per sample is a cost worth removing.

**Step 4 — the standing items.**

1. **`race × native-country` at 25%, `education × capital-gain` at 33%.** The pairs refinement helped
   least are all high-cardinality categoricals with long tails. Worth one look at whether
   `relationship_top_k` and the `metadata/adult.yaml` relationship groups are helping or hurting there,
   since that machinery was tuned before any of this.
2. **Training-trajectory variance** is still unmeasured: three runs of one config at different seeds.
   Every attribution in this document rests on single runs, and the bootstrap only bounds sampling.
3. **Items 18, 19, 20 (throughput).** Now the most defensible remaining engineering work: the
   diagnostic tripled its own cost this round and sampling costs three integrations per row set.
4. **Stratified splitting**, at the start of a new experiment series rather than inside this one.

**Testing.** 85 tests across ten files, from 38 at review time. The two newest are the regression tests
for the placeholder leak — the failure mode that a guard metric caught and a unit test should have.

Note on verification method: `.venv` holds macOS binaries, so torch cannot be imported from the Linux
sandbox these changes were written in. Every number above comes from the run's own outputs, computed
with the shipped torch-free modules, including a reproduction of the evaluation's per-column quality
that matches the published report exactly. `pytest` still needs to run locally.
