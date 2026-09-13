# Next experiment: a longer flow budget with the encoder fixed

The September 12 encoder run improved oracle reconstruction, but generated rows
still lose associations. Housing oracle retention rose from 80.49% to 89.38%;
MAGIC rose from 90.44% to 97.48%. Generated retention was 67.3% and 80.5%,
respectively. Oracle reconstruction is a diagnostic, not a guaranteed generation
ceiling. Both selected flow epoch 119/120. From epoch 60 to 119, validation selection
scores improved from 1.0193 to 0.9194 (Housing) and 1.0339 to 0.9326 (MAGIC),
about 9.8% in each case. This supports testing a longer flow
budget, although a late best epoch alone does not prove generation will improve.

The implemented next step is **240 flow epochs versus a 120-epoch control**, using
the same frozen encoder checkpoint. Width, loss, learning rate, batch size and
sampling settings stay fixed. The cosine schedule spans the selected budget, so
this tests a longer training schedule rather than resuming a decayed optimizer.
Early stopping and best-checkpoint restoration remain enabled.

I tested two alternative flow formulations first. Gaussian velocity preconditioning
barely changed a small pilot's retention (35.6% -> 36.3%). Decoder-direction-weighted
velocity loss was inconsistent across seeds at both 0.5 and 0.1. Neither is included
in the final implementation or recommended configs. Their results are below.

## Run without repeating encoder training

Run these commands on the machine holding the **September 12 encoder checkpoints**.
The full latest checkpoints are not in this local workspace; its legacy checkpoints
are from September 9. Use the original unchanged source CSVs.

The new `--flow-from-checkpoint` mode creates a fresh flow and reuses the checkpoint's
encoder, decoder, preprocessing, relationship matrix, and exact split indices.
It calibrates flow statistics on training rows, uses validation for selection, and
only exports test rows. It forces representation/joint epochs to zero and rejects
changes to non-flow model settings or overwriting the source checkpoint. Older
checkpoints lack CSV content hashes, so unchanged row count cannot detect reordering.

Run both a control and candidate on each frozen representation:

```bash
set -e
for dataset in magic_gamma california_housing; do
  case "$dataset" in
    magic_gamma) artifact=magic-gamma ;;
    california_housing) artifact=california-housing ;;
  esac
  source="artifacts/${artifact}-encoder/checkpoint.pt"
  for variant in control candidate; do
    config="configs/${dataset}-encoder.yaml"
    if [ "$variant" = candidate ]; then config="configs/${dataset}-flow.yaml"; fi
    output="artifacts/${artifact}-flow-${variant}"
    tabjepa-train --config "$config" --flow-from-checkpoint "$source" \
      --output-directory "$output" > "${artifact}-flow-${variant}.log" 2>&1
    tabjepa-sample --checkpoint "$output/checkpoint.pt" --rows 20000 \
      --seed 17 --output "$output/synthetic.csv"
    tabjepa-evaluate --real "$output/holdout.csv" \
      --generated "$output/synthetic.csv" --metadata "metadata/${dataset}.yaml" \
      --checkpoint "$output/checkpoint.pt" --seed 17 --output "$output/evaluation.json"
  done
done
```

Run the loop in a shell with `set -e` so training failures stop the experiment.
The regular benchmark runner is unchanged; it does not automatically use these
candidate configs or flow-only mode.

The candidate configs retain width 192, six flow layers, batch 256, LR 0.0003,
dropout 0.1, Heun 128 steps and two refinement rounds. Only `flow_epochs` changes
from 120 to 240 relative to their encoder configs (plus the output directory).
`--flow-from-checkpoint` is a fresh flow fit, not optimizer/checkpoint continuation.

Decide using the same evaluation suite: association error and retention, univariate
fidelity, detection AUC, and downstream utility. Lower association error matters
alongside retention because overshooting correlations can inflate retention.
Compare best epochs and validation curves as well. If the longer budget improves
loss but not generated structure, more epochs are not a sufficient remedy; then
investigate flow expressiveness and latent distribution diagnostics. Do not roll
these settings out to the other datasets before validating the comparison.

## Verification

109 tests pass. The new test verifies exact preservation of all non-flow state
and split indices through flow-only training, flow overrides, changed flow weights,
and rejection of overwriting the source checkpoint. A 512-row MAGIC CLI smoke also
checks training, checkpoint reload, and generation. Ruff passes on changed Python
files; repository-wide Ruff has existing import-order issues in `checkpoint.py`
and `sample.py`.

## Small-pilot evidence

These CPU pilots freeze the **older September 9 MAGIC checkpoint**, use 2,048
training rows, 360 optimizer steps, batch 128, LR 0.0003, normalized residuals,
flow dropout zero, unconditional masks, Heun 32, no refinement, and 512 generated
rows. Reference associations use the saved validation split, not the test split.
Each pair shares initialization, minibatches, noise, and sampling seeds. These
are development diagnostics, not full evaluations of the latest encoder.

Weight 0.5 was inconsistent and should not be promoted:

| Flow initialization seed | Control retention | Weight 0.5 retention | Control error | Weight 0.5 error |
|---|---:|---:|---:|---:|
| 31 | 35.6% | 43.7% | 0.3041 | 0.2590 |
| 47 | 39.7% | 19.4% | 0.2799 | 0.3763 |
| 59 | 40.9% | 55.1% | 0.2748 | 0.2089 |

Weight 0.1 also failed to improve consistently:

| Flow initialization seed | Control retention | Weight 0.1 retention | Control error | Weight 0.1 error |
|---|---:|---:|---:|---:|
| 31 | 35.6% | 46.3% | 0.3041 | 0.2532 |
| 47 | 39.7% | 24.9% | 0.2799 | 0.3516 |
| 59 | 40.9% | 32.2% | 0.2748 | 0.3064 |

These pilots do not establish how either loss would perform after a full run with
the latest encoder. They provide insufficient evidence to recommend the extra
complexity. The final change retains the original flow objective.
