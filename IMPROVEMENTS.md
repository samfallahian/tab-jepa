# TabJEPA-Flow — Code Review and Improvement Plan

Review date: 2026-08-16. Scope: `src/tabjepa/**` (~4.4k LOC), `configs/adult.yaml`, plus the
documented evaluation workflow in `README.md` / `EVALUATION.md`. Findings are ordered by expected
impact on model quality, with correctness bugs first, then training-recipe gaps, then throughput
and hygiene. Every item cites the exact file and line so it can be checked independently.

**Status.** Items 1, 2, 4, 9, 10, and 17 were implemented on 2026-08-16 and are marked `DONE` below
with the change that landed and how to verify it. Everything else is still open. Read the
["Next steps"](#next-steps) section at the bottom first — it is the current plan, not the original
one.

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
> **Not done, still open:** the per-row/per-column time sampling suggested at the end of this item.
> `time` is still drawn once per row (`models/flow.py:81`). Sampling `torch.rand(B, C, 1)` instead
> gives `C` times more distinct time points per batch at no extra compute. It is deliberately held
> back so that the effect of the scaling fix can be measured on its own.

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

### 3. Decoder loss mixes an unbounded density with a bounded cross-entropy (high)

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
> **Still open:** the three-way split suggested below. `validation_fraction: 0.10` now serves both
> model selection (item 10) and reporting, so `holdout.csv` is a validation set being used as a test
> set. That is a real caveat on any number produced from it.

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

### 5. `derived_mapping` comparisons stringify numerics (high)

`src/tabjepa/constraints.py:107`, `:117`, `:183`, `:216`;
`src/tabjepa/synthesis.py:419-422`, `:450-451`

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

### 6. Imputation forces `OBSERVED` and leaks a junk value into nullable columns (high)

`src/tabjepa/synthesis.py:238-240`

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

### 7. Rejection sampling discards the whole batch on any single-row violation (high)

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

### 8. Reverse `derived_mapping` repair writes an unvalidated category (medium)

`src/tabjepa/constraints.py:112-119`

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

### 11. No collapse diagnostics on the JEPA branch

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

### 12. The joint stage recomputes the entire forward pass twice (partially addressed)

`src/tabjepa/train.py:188-189`

> **Update 2026-08-16.** Item 1 removed the clean-pass encode, so `representation_losses` is down
> from three encoder passes to two. The joint stage still calls `representation_losses` and
> `flow_loss` separately, so it remains at four passes where two would do, and the dropout
> inconsistency described below is unchanged. The `joint_losses` refactor is still needed.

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

### 13. The flow loss backpropagates into the predictor through the residual definition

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

### 14. Stage-to-stage mode mismatch for the flow (still open)

`src/tabjepa/train.py:266-267` vs `:334`

> **Note 2026-08-16.** Item 10 introduced per-epoch `validate` calls, which put the *whole* model
> into eval mode. `train_flow` re-enters training mode for the flow only, so the backbone stays
> deterministic across every epoch exactly as before — the behaviour described below is unchanged,
> not accidentally fixed. There is now a comment at `train.py:266` recording that dependency.

`train_flow` puts the backbone in eval mode (`model.jepa.eval()`, `model.decoder.eval()`), so the
flow learns to invert *deterministic*, dropout-free `predicted` and `memory` tensors. `train_joint`
then calls `model.train()`, which re-enables dropout on the online encoder and predictor, so the
flow suddenly sees a noisier conditioning distribution. With `joint_epochs: 5` against
`flow_epochs: 30` this is a five-epoch distribution shift at the very end of training.

**Fix.** Pick one convention. The simplest is to keep the backbone in eval mode during the joint
stage too — `model.train()` followed by `model.jepa.online_encoder.eval()` — or, if you want the
regularization, run the flow stage with the backbone in train mode so both stages match.

### 15. Masked and missing numeric cells encode to the median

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

### 16. Miscellaneous recipe issues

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

- **Sampling is only reproducible through the process-global RNG** (`device.py:42-49`,
  `models/flow.py:104`, `models/decoders.py:244`, `:269`). No API accepts a `torch.Generator`, so a
  library caller cannot get reproducible output without `seed_everything` mutating `random`,
  `np.random`, and torch process-wide. Worse, because `impute.py:55` switches between `impute` and
  `complete_rows` based on whether `--uncertainty-output` was passed, adding that flag changes RNG
  consumption and therefore the imputed values at the same seed. Thread an optional
  `generator: torch.Generator | None` through `sample_conditional` → `flow.sample` →
  `decoder.sample`, and replace `torch.distributions.Categorical(...).sample()` with
  `torch.multinomial(probs, 1, generator=...)`, which accepts one.
- **`seed_everything` does not seed MPS** (`device.py:48`). Add
  `torch.mps.manual_seed(seed)` under an availability guard.
- **`violations_before_repair` is overwritten with a post-repair count** (`constraints.py:108`,
  `:126`). Line 82 already populates `violations` from the pre-repair masks; lines 108 and 126
  overwrite two entries with counts computed on the *repaired* frame using a slightly different
  predicate. The `repairs` figure at `constraints.py:139` is therefore wrong, and the `max(0, ...)`
  clamp hides the negatives. Delete both assignments.
- **`--flow-steps 0` is silently ignored** (`sample.py:46`, `impute.py:48`). `args.flow_steps or
  config[...]` treats `0` as unset instead of letting `sample_conditional` reject it
  (`models/model.py:153`). Use an explicit `is not None` check.
- **`impute.py:79` drops the index when `--uncertainty-output` is used with
  `--completions-per-row 1`**, so the uncertainty CSV's `source_row` column has nothing to join
  against. Change to `index=args.completions_per_row > 1 or args.uncertainty_output is not None`.
- **`_split_indices` has no stratification** (`train.py:27-33`). For an imbalanced target the
  validation split can drift materially from the training distribution at small
  `max_validation_rows`. Stratify on the metadata target when one is declared.
- **`project_path` ignores the config's own directory** (`config.py:25-27`) even though
  `load_config` records `_config_path` (`config.py:21`). Relative paths in a YAML resolve against
  the *invocation* directory, so a config only works from the repo root. Resolve relative paths
  against `Path(config["_config_path"]).parent` instead.
- **No tests cover the training path.** The suite (38 tests) covers ingestion, preprocessing,
  constraints, evaluation, and sampling, but there is nothing for `train.py`, `masking.py`,
  `models/flow.py`, or the EMA update in `models/jepa.py`. At minimum add: (a) an EMA test asserting
  `target = m·target + (1-m)·online` for a known momentum; (b) a `MaskSampler` test asserting every
  row has at least one target and that the branch frequencies match the configured probabilities
  within tolerance over many samples; (c) a flow round-trip test asserting that with a perfectly
  trained velocity the Euler sampler recovers a known residual; (d) a one-step `train_representation`
  test asserting every intended parameter received a gradient and no unintended one did.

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

Six items are done: the three modelling and throughput fixes (1, 2, 17) and the measurement
apparatus around them (4, 9, 10). The apparatus was deliberately landed second so that everything
after this point can be evaluated rather than argued about. Nothing further should be changed until
the re-baseline below has been run.

The first clean baseline is in (see the run analysis above). The reference numbers to beat, all
measured against `artifacts/adult/holdout.csv`:

| metric | baseline | note |
|---|---|---|
| overall_quality | 0.882 | |
| univariate_fidelity | 0.939 | marginals are already good |
| **association retention (real > 0.2)** | **52%** | the real headline; not in the JSON, compute it |
| detection roc_auc | 0.665 | lower is better; 0.5 is indistinguishable |
| utility_relative | 0.941 | |
| education repair rate | 53% | 10,595 of 20,000 rows |
| fnlwgt std ratio | 2.59× | 267,241 synthetic vs 103,239 real |

Note that `associations.quality_score` in the JSON (0.919) is not a useful headline — it averages
over a mostly-empty matrix. Compute retention over the pairs that carry structure instead.

**Step 1 — isolate the sampling fix (no retraining).** Change B is sampling-only, so run it against
the *existing* checkpoint first to measure it on its own:

```bash
tabjepa-sample --checkpoint artifacts/adult/checkpoint.pt --rows 20000 \
  --output outputs/adult-synthetic-truncated.csv
tabjepa-evaluate --real artifacts/adult/holdout.csv \
  --generated outputs/adult-synthetic-truncated.csv \
  --metadata metadata/adult.yaml --output outputs/eval-truncated.json
```

Expect `fnlwgt`, `capital-gain`, and `hours-per-week` std ratios to move toward 1.0 and
`detection_quality` to improve — a logistic-regression detector finds a 3.8% spike at a single
extreme value very easily. Association retention should be unchanged; that is a training problem.

**Step 2 — retrain with the config and metadata changes.**

```bash
tabjepa-train --config configs/adult.yaml
tabjepa-sample --checkpoint artifacts/adult/checkpoint.pt --rows 20000 \
  --output outputs/adult-synthetic.csv
tabjepa-evaluate --real artifacts/adult/holdout.csv \
  --generated outputs/adult-synthetic.csv \
  --metadata metadata/adult.yaml --output outputs/adult-evaluation.json
```

The run is longer now (40/60/10 epochs against 30/30/5). What to watch:

- **`flow_uncond`** is the new metric that tracks generation quality. It is the one to judge the
  masking change by; `flow` alone will look worse simply because the mask distribution got harder.
- **`jepa` will rise.** Expected, explained in the run analysis. Not a regression.
- **Early stopping** should now be reachable. If a stage stops well short of its budget, the budget
  is right; if every stage runs to the end again, raise them further.
- **The education repair rate** in the `tabjepa-sample` line is the cheapest read on whether
  `lambda_constraint: 0.5` worked. It should fall well below 53%.

One caveat on the sampling commands: item 7 is still open, so a batch-wide constraint rejection
would discard all 20,000 rows at once. Unconditional synthesis should be safe — with no immutable
condition cells, the repair pass at `constraints.py:99-129` can always resolve Adult's two declared
constraints — but if `tabjepa-sample` raises `ConstraintViolationError`, generate in smaller batches
until item 7 lands rather than raising `--max-rejection-attempts`.

**Step 3 — the next modelling changes, in this order.**

1. **Item 14, promoted to the top** — the run showed the joint stage actively degrading the flow
   (0.3143 → 0.3376, never recovering) because it re-enables dropout on the backbone. Cheapest fix
   is `model.train()` followed by `model.jepa.online_encoder.eval()` in `train_joint`. Do this
   before spending more epochs there.
2. **Item 3** — discretized logistic likelihood, now with the truncation normalizer from change B
   folded in. The largest remaining modelling defect: `hours-per-week` has the worst per-column
   score in the run (0.847, KS 0.153) because the spike at 40 cannot be represented by a continuous
   density, and the same mechanism blunts `capital-gain` and `capital-loss`.
3. **Item 11** — collapse diagnostics on the JEPA branch. The plateau at 0.23 looks like a healthy
   equilibrium rather than collapse, but with `all_mask_probability` tripled the branch is under new
   pressure and this is the instrument that would tell you.
4. **Item 12** — the `joint_losses` refactor. The run confirms the cost estimate: joint epochs took
   20.0s against 13.0s for representation plus 5.8s for flow, almost exactly the sum.
5. **Item 13** — detach `predicted` in the flow's residual target.
6. **Item 15** — dedicated learned mask embedding, so masked cells stop encoding as the median.
   This matters more now: at `all_mask_probability: 0.30`, nearly a third of rows have *every*
   numeric cell encoding as its column median.
7. **Item 2's leftover** — per-column time sampling in the flow loss.
8. **Item 4's leftover** — a genuine three-way split. `holdout.csv` is currently a validation set
   doing double duty as a test set, which mildly optimistically biases any number selected on it.
9. **New — honor `derived_from`.** `metadata/adult.yaml` declares `education-num` as
   `role: derived, derived_from: education`, but `MODELED_ROLES` in `data/metadata.py:21` includes
   `derived`, so it is modelled as an ordinary independent column and `derived_from` is parsed and
   never read. The model spends capacity learning a deterministic lookup, gets it wrong half the
   time, and the repair pass cleans up. Reconstructing derived columns from their mapping after
   sampling would guarantee consistency and free capacity. The metadata contract is already correct;
   only the code ignores it.
10. **New — a `--real` guard in `tabjepa-evaluate`.** Nothing stops someone passing
    `data/adults.csv` again. If the checkpoint is available, compare the reference file's row count
    and content hash against the persisted split and warn on overlap.

**In parallel, independent of the training work.** Items 5, 6, 7, and 8 are all in the
constraint/imputation path and touch no shared code with the above. Item 7 (batch-wide rejection
resampling) is the one that makes a shipped feature unusable at realistic row counts, so it is the
highest-value of the four.

**Testing debt is now the largest risk.** Six changes have landed against a suite that covers none
of the modified files. `train.py`, `masking.py`, and `models/flow.py` still have no tests at all,
and `models/model.py` is exercised only incidentally by
`tests/test_model.py::test_model_losses_backward_and_sample`. The four tests proposed at the end of
Tier 4 should now be treated as blocking rather than nice-to-have, and two more are worth adding:
one asserting `_build_schedule` reaches 1.0 at the end of warmup and its floor at the end of decay,
and one asserting `_fixed_validation_masks` returns identical masks for the same seed and different
ones for a different seed.
