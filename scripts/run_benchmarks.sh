#!/usr/bin/env bash
#
# Train -> sample -> evaluate every configured benchmark dataset, one at a time.
#
# Built to be started and left alone. Each dataset is isolated: a failure is
# recorded and the run continues with the remaining datasets. Everything a run produces lands in a single timestamped directory with a
# `latest` symlink, and the summary is regenerated after every dataset rather
# than only at the end -- so a partial run is still readable, and so is a run you
# killed.
#
#   nohup scripts/run_benchmarks.sh > /dev/null 2>&1 &
#   tail -f artifacts/runs/latest/run.log
#   cat artifacts/runs/latest/summary.md
#
# Imputation is deliberately not run here; this covers unconditional generation
# only. See `tabjepa-impute` and scripts/make_imputation_datasets.py for that.

set -Eeuo pipefail

DATASET_TABLE=(
  "adult|configs/adult.yaml|5000"
  "california_housing|configs/california_housing.yaml|5000"
  "bank_marketing|configs/bank_marketing.yaml|5000"
  "online_shoppers|configs/online_shoppers.yaml|5000"
  "magic_gamma|configs/magic_gamma.yaml|5000"
  "heart_disease|configs/heart_disease.yaml|5000"
  "creditcard_fraud|configs/creditcard_fraud.yaml|50000"
)

SMOKE_ROWS=200

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
SMOKE=0
DEVICE="auto"
SEED=17
TRAINING_SEED=""
SAMPLER="flow"
FLOW_STEPS=""
REFINEMENT_ROUNDS=""
CONFIG_SUFFIX=""
ROWS_OVERRIDE=""
STAGE="all"
SKIP_EXISTING=0
ISOLATE_CHECKPOINTS=0
GPUS_ARG=""
WORKER=0
WORKER_GPU=""
FAIL_FAST=0
ALLOW_OVERLAP=""
BOOTSTRAP=60
DETECTION_REPEATS=20
FROM_RUN=""
CHECKPOINT_NAME=""
DRY_RUN=0
RUN_ROOT=""
SELECTED=""

usage() {
  cat <<'USAGE'
Usage: scripts/run_benchmarks.sh [options]

Trains, samples from, and evaluates each benchmark dataset in sequence.

Options:
  --datasets a,b,c      Only these datasets, in the order given.
                        Defaults: adult california_housing bank_marketing
                               online_shoppers magic_gamma
                        Optional: heart_disease creditcard_fraud
  --smoke               Use the -smoke.yaml configs and 200 generated rows.
                        Proves the pipeline end to end in minutes. Run this
                        first; it says nothing about quality.
  --stage STAGE         all (default) | train | sample | evaluate | postprocess
                        postprocess generates AND evaluates; never trains.
                        `--stage evaluate` re-scores existing synthetic CSVs
                        without retraining, which is what you want after fixing
                        an evaluation-only failure.
  --rows N              Override generated rows for every dataset.
  --device DEV          auto (default) | cuda | mps | cpu. Passed to sampling;
                        training reads `device:` from its own config.
  --seed N              Seed for sampling and evaluation ONLY (default 17).
  --training-seed N     Override training randomness, preserving config split/validation seed.
  --sampler METHOD      flow (default) or matching (uses private training records).
  --flow-steps N        Override sampling.flow_steps from the config.
  --config-suffix NAME  Use configs/<dataset>-<NAME>.yaml without editing the table.
  --refinement-rounds N Override sampling refinement (0 disables it).
  --bootstrap N         Bootstrap draws for the association noise band
                        (default 60; 0 disables). Disabled for matching.
  --detection-repeats N Score the linear detector on N draws of candidate rows and
                        report their mean and spread beside the single-draw
                        `Detect AUC` (default 20; 1 = the single draw only). The
                        single draw moves by 0.006-0.016 (sd) between draws, which
                        is half that again in `Overall`.
  --from-run DIR        Sample and evaluate the checkpoints of an earlier
                        --isolate-checkpoints run into a NEW run directory, leaving
                        DIR untouched. Reads DIR/checkpoints/<dataset>/ and the
                        config archived in DIR/configs/. Requires --stage
                        postprocess or evaluate. With evaluate, copy and score
                        the original CSVs without sampling. Use postprocess to try
                        another --refinement-rounds
                        or --flow-steps on an isolated run: `--isolate-checkpoints
                        --out DIR --stage postprocess` would overwrite DIR's results.
  --checkpoint-name F   With --from-run: load DIR/checkpoints/<dataset>/F instead of
                        the config's checkpoint_name, e.g. checkpoint-final.pt as
                        written by training.flow_checkpoint: both.
  --skip-existing       Skip training when a checkpoint is already present.
  --isolate-checkpoints Train into <run>/checkpoints/<dataset>, preserving shared weights.
                        Use the same flag and --out for later postprocess/evaluate.
                        Fresh training requires a new run directory; no --skip-existing.
  --gpus LIST|auto      Run datasets in parallel, one per GPU, e.g. --gpus 0,1 or
                        --gpus auto to use every visible CUDA device. Each dataset
                        runs in its own process pinned with CUDA_VISIBLE_DEVICES, so
                        it still sees a single device and its numbers are identical
                        to a sequential run -- only the wall clock changes. Datasets
                        are handed out from a shared queue, so a long one does not
                        idle the other GPU; put the longest dataset first for the
                        best balance. Omitted, or a single GPU, runs exactly as
                        before. This does NOT split one dataset across GPUs.
  --allow-overlap       Pass --allow-training-overlap to tabjepa-evaluate.
                        Off by default on purpose: that guard catches an
                        evaluation scored against training rows, which silently
                        inflates every fidelity number.
  --fail-fast           Stop at the first failing dataset instead of continuing.
  --out DIR             Run directory (default artifacts/runs/<timestamp>).
  --dry-run             Print the commands without running them.
  -h, --help            This message.

Results land in <run>/summary.md, <run>/summary.csv, <run>/eval/*.json,
<run>/synthetic/*.csv and <run>/logs/*.log. Checkpoints stay in each config's
own output.directory unless --isolate-checkpoints stores them with this run.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --datasets)      SELECTED="${2:?--datasets needs a value}"; shift 2 ;;
    --smoke)         SMOKE=1; shift ;;
    --stage)         STAGE="${2:?--stage needs a value}"; shift 2 ;;
    --rows)          ROWS_OVERRIDE="${2:?--rows needs a value}"; shift 2 ;;
    --device)        DEVICE="${2:?--device needs a value}"; shift 2 ;;
    --training-seed) TRAINING_SEED="${2:?--training-seed needs a value}"; shift 2 ;;
    --isolate-checkpoints) ISOLATE_CHECKPOINTS=1; shift ;;
    --gpus)          GPUS_ARG="${2:?--gpus needs a value}"; shift 2 ;;
    # Internal: one worker process running a single dataset on an already-pinned
    # GPU. The parent owns the run directory, provenance and summary.
    --worker-internal) WORKER=1; WORKER_GPU="${2:?--worker-internal needs a value}"; shift 2 ;;
    --seed)          SEED="${2:?--seed needs a value}"; shift 2 ;;
    --sampler)       SAMPLER="${2:?--sampler needs a value}"; shift 2 ;;
    --flow-steps)    FLOW_STEPS="${2:?--flow-steps needs a value}"; shift 2 ;;
    --config-suffix) CONFIG_SUFFIX="${2:?--config-suffix needs a value}"; shift 2 ;;
    --refinement-rounds) REFINEMENT_ROUNDS="${2:?--refinement-rounds needs a value}"; shift 2 ;;
    --bootstrap)     BOOTSTRAP="${2:?--bootstrap needs a value}"; shift 2 ;;
    --detection-repeats) DETECTION_REPEATS="${2:?--detection-repeats needs a value}"; shift 2 ;;
    --from-run)      FROM_RUN="${2:?--from-run needs a value}"; shift 2 ;;
    --checkpoint-name) CHECKPOINT_NAME="${2:?--checkpoint-name needs a value}"; shift 2 ;;
    --skip-existing) SKIP_EXISTING=1; shift ;;
    --allow-overlap) ALLOW_OVERLAP="--allow-training-overlap"; shift ;;
    --fail-fast)     FAIL_FAST=1; shift ;;
    --out)           RUN_ROOT="${2:?--out needs a value}"; shift 2 ;;
    --dry-run)       DRY_RUN=1; shift ;;
    -h|--help)       usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; echo >&2; usage >&2; exit 2 ;;
  esac
done

case "$STAGE" in
  all|train|sample|evaluate|postprocess) ;;
  *) echo "--stage must be all, train, sample, evaluate or postprocess (got '$STAGE')" >&2; exit 2 ;;
esac
if [[ "$SAMPLER" != flow && "$SAMPLER" != matching ]]; then
  echo "--sampler must be flow or matching" >&2; exit 2
fi
if [[ "$SAMPLER" == matching && ( -n "$FLOW_STEPS$REFINEMENT_ROUNDS" || "$STAGE" == evaluate || "$STAGE" == train ) ]]; then
  echo "Matching requires a sampling stage without flow overrides" >&2; exit 2
fi
# A row bootstrap would treat the dependent rows of a matching permutation as IID.
if [[ "$SAMPLER" == matching ]]; then BOOTSTRAP=0; fi
case "$DEVICE" in
  auto|cuda|mps|cpu) ;;
  *) echo "--device must be auto, cuda, mps or cpu (got '$DEVICE')" >&2; exit 2 ;;
esac
for pair in "ROWS_OVERRIDE:$ROWS_OVERRIDE" "FLOW_STEPS:$FLOW_STEPS" "REFINEMENT_ROUNDS:$REFINEMENT_ROUNDS" "TRAINING_SEED:$TRAINING_SEED"; do
  value="${pair#*:}"
  if [[ -n "$value" && ! "$value" =~ ^[0-9]+$ ]]; then
    echo "${pair%%:*} must be a nonnegative integer (got '$value')" >&2; exit 2
  fi
done
if [[ ! "$SEED" =~ ^[0-9]+$ ]] || [[ ! "$BOOTSTRAP" =~ ^[0-9]+$ ]]; then
  echo "--seed and --bootstrap must be nonnegative integers" >&2; exit 2
fi

if [[ -n "$CONFIG_SUFFIX" && ! "$CONFIG_SUFFIX" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "--config-suffix must contain only letters, digits, underscores or hyphens" >&2; exit 2
fi
if [[ ! "$DETECTION_REPEATS" =~ ^[1-9][0-9]*$ ]]; then
  echo "--detection-repeats must be a positive integer (got '$DETECTION_REPEATS')" >&2; exit 2
fi
if [[ -n "$FROM_RUN" ]]; then
  if [[ "$STAGE" != postprocess && "$STAGE" != evaluate ]]; then
    echo "--from-run requires --stage postprocess or evaluate (it never trains, and it writes a new run)" >&2; exit 2
  fi
  if [[ "$STAGE" == evaluate && -n "$CHECKPOINT_NAME$FLOW_STEPS$REFINEMENT_ROUNDS$ROWS_OVERRIDE" ]]; then
    echo "Use --stage postprocess for checkpoint, sampling or row overrides" >&2; exit 2
  fi
  if [[ "$ISOLATE_CHECKPOINTS" -eq 1 || "$SKIP_EXISTING" -eq 1 ]]; then
    echo "--from-run reads another run's checkpoints; drop --isolate-checkpoints / --skip-existing" >&2; exit 2
  fi
fi
if [[ -n "$CHECKPOINT_NAME" ]]; then
  if [[ -z "$FROM_RUN" ]]; then
    echo "--checkpoint-name requires --from-run" >&2; exit 2
  fi
  if [[ ! "$CHECKPOINT_NAME" =~ ^[a-zA-Z0-9._-]+$ ]]; then
    echo "--checkpoint-name is a file name, not a path (got '$CHECKPOINT_NAME')" >&2; exit 2
  fi
fi

# ---------------------------------------------------------------------------
# Repo root and environment
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# Python writes through a pipe here, and an unattended run whose log is hours
# behind the work is useless for telling "slow" from "hung".
export PYTHONUNBUFFERED=1

if ! command -v tabjepa-train >/dev/null 2>&1; then
  if [[ -f "$REPO_ROOT/.venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$REPO_ROOT/.venv/bin/activate"
  fi
fi
if ! command -v tabjepa-train >/dev/null 2>&1; then
  cat >&2 <<'MISSING'
tabjepa-train is not on PATH and no usable .venv was found.

Install the package into the environment you intend to run in:

    python -m venv .venv && source .venv/bin/activate
    pip install -e '.[dev]'

Note that a .venv created on macOS will not work on a Linux server -- build a
fresh one there.
MISSING
  exit 1
fi

# The entry points must execute THIS checkout. `tabjepa-train` on PATH belongs
# to whichever checkout was last `pip install -e`'d into the environment, which
# is not necessarily the one this script lives in; run.env would then record
# this checkout's commit for a run that executed different code. Resolved
# without importing the package (find_spec), using the entry point's own
# interpreter when its shebang names one.
TABJEPA_PACKAGE=unknown
if [[ -d "$REPO_ROOT/src/tabjepa" ]]; then
  ENTRY_PYTHON="$(head -n 1 "$(command -v tabjepa-train)" 2>/dev/null | sed -n 's/^#! *//p' | awk '{print $1}')"
  case "$(basename -- "${ENTRY_PYTHON:-none}")" in
    python*) [[ -x "$ENTRY_PYTHON" ]] || ENTRY_PYTHON=python3 ;;
    *) ENTRY_PYTHON=python3 ;;
  esac
  TABJEPA_PACKAGE="$("$ENTRY_PYTHON" -c '
import importlib.util, os
spec = importlib.util.find_spec("tabjepa")
print(os.path.realpath(list(spec.submodule_search_locations)[0]))' 2>/dev/null || echo unknown)"
  EXPECTED_PACKAGE="$(cd "$REPO_ROOT/src/tabjepa" && pwd -P)"
  if [[ "$TABJEPA_PACKAGE" == unknown ]]; then
    echo "warning: could not locate the installed tabjepa package; cannot confirm it is this checkout" >&2
  elif [[ "$TABJEPA_PACKAGE" != "$EXPECTED_PACKAGE" && "${TABJEPA_ALLOW_FOREIGN_PACKAGE:-0}" != 1 ]]; then
    cat >&2 <<FOREIGN
tabjepa-train would not run this checkout.

    entry point:        $(command -v tabjepa-train)
    package it imports: $TABJEPA_PACKAGE
    this checkout:      $EXPECTED_PACKAGE

Results would be attributed to this checkout's commit while a different source
tree did the work. Point the environment at this checkout and re-run:

    pip install -e '.[dev]'        (from $REPO_ROOT)

Set TABJEPA_ALLOW_FOREIGN_PACKAGE=1 to run anyway.
FOREIGN
    exit 1
  fi
fi

# ---------------------------------------------------------------------------
# GPU selection
#
# Parallelism here is across *datasets*, never inside one. The model is ~11M
# parameters over ~30 tokens per row, so a training step is dominated by kernel
# launch and Python overhead rather than arithmetic; splitting one such step
# across two GPUs would add an all-reduce to a step that is already overhead
# bound, and would change the effective batch and the RNG stream, so the numbers
# would move. The seven datasets are independent, so running them side by side is
# near-linear in wall clock and leaves every per-dataset number untouched.
# ---------------------------------------------------------------------------
GPUS=()
if [[ "$WORKER" -eq 0 && -n "$GPUS_ARG" ]]; then
  if [[ "$GPUS_ARG" == auto ]]; then
    GPUS_ARG="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null \
      | tr -d ' ' | paste -sd, - || true)"
    if [[ -z "$GPUS_ARG" ]]; then
      GPUS_ARG="$(python3 -c 'import torch; print(",".join(str(i) for i in range(torch.cuda.device_count())))' 2>/dev/null || true)"
    fi
    if [[ -z "$GPUS_ARG" ]]; then
      echo "--gpus auto found no CUDA device; continuing on the default device" >&2
    fi
  fi
  if [[ -n "$GPUS_ARG" ]]; then
    IFS=',' read -r -a REQUESTED_GPUS <<< "$GPUS_ARG"
    for gpu in "${REQUESTED_GPUS[@]}"; do
      gpu="${gpu// /}"
      [[ -z "$gpu" ]] && continue
      if [[ ! "$gpu" =~ ^[0-9]+$ ]]; then
        echo "--gpus takes comma-separated device indices or 'auto' (got '$gpu')" >&2; exit 2
      fi
      for seen in "${GPUS[@]-}"; do
        [[ "$seen" == "$gpu" ]] && { echo "--gpus lists device $gpu twice" >&2; exit 2; }
      done
      GPUS+=("$gpu")
    done
  fi
fi
# A single device needs no orchestration at all: pin it and take the ordinary
# sequential path, which is also what a single-GPU machine gets from --gpus auto.
if [[ "${#GPUS[@]}" -eq 1 ]]; then
  export CUDA_VISIBLE_DEVICES="${GPUS[0]}"
fi

# Line-buffer the child processes when coreutils is available, so `tail -f`
# tracks progress instead of showing 4KB blocks.
STDBUF=()
if command -v stdbuf >/dev/null 2>&1; then
  STDBUF=(stdbuf -oL -eL)
fi

# ---------------------------------------------------------------------------
# Run directory
# ---------------------------------------------------------------------------
TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
if [[ -z "$RUN_ROOT" ]]; then
  RUN_ROOT="artifacts/runs/$TIMESTAMP"
  [[ "$SMOKE" -eq 1 ]] && RUN_ROOT="artifacts/runs/$TIMESTAMP-smoke"
fi
RUN_ROOT="$(python3 -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$RUN_ROOT")"
if [[ "$ISOLATE_CHECKPOINTS" -eq 1 && "$SKIP_EXISTING" -eq 1 ]]; then
  echo "--isolate-checkpoints cannot be combined with --skip-existing" >&2; exit 2
fi
if [[ "$WORKER" -eq 0 && "$ISOLATE_CHECKPOINTS" -eq 1 \
      && ( "$STAGE" == all || "$STAGE" == train ) && -e "$RUN_ROOT" ]]; then
  echo "Isolated training requires a new --out directory: $RUN_ROOT" >&2; exit 2
fi
if [[ -n "$FROM_RUN" ]]; then
  FROM_RUN="$(python3 -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$FROM_RUN")"
  if [[ ! -d "$FROM_RUN/checkpoints" || ! -d "$FROM_RUN/configs" ]]; then
    echo "--from-run needs a run made with --isolate-checkpoints (no checkpoints/ and configs/ in $FROM_RUN)" >&2; exit 2
  fi
  if [[ "$FROM_RUN" == "$RUN_ROOT" || "$RUN_ROOT" == "$FROM_RUN/"* ]]; then
    echo "--from-run and --out are the same directory; the point is to leave $FROM_RUN untouched" >&2; exit 2
  fi
fi
# Saved matching samples still have dependent rows when they are re-scored.
# Consult the source run before writing any new provenance.
REPORT_SAMPLER="$SAMPLER"
if [[ "$STAGE" == evaluate ]]; then
  REPORT_SAMPLER=saved
  saved_manifest="${FROM_RUN:-$RUN_ROOT}/run.env"
  if [[ -f "$saved_manifest" ]]; then
    if grep -qx 'sampler=matching' "$saved_manifest"; then
      REPORT_SAMPLER=matching
      BOOTSTRAP=0
    elif grep -qx 'sampler=flow' "$saved_manifest"; then
      REPORT_SAMPLER=flow
    fi
  fi
fi
RUN_LOG="$RUN_ROOT/run.log"
STATUS_TSV="$RUN_ROOT/status.tsv"

LOG_PREFIX=""
[[ "$WORKER" -eq 1 ]] && LOG_PREFIX="[gpu $WORKER_GPU] "

log() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[%s] %s%s\n' "$(date +%H:%M:%S)" "$LOG_PREFIX" "$*"
  else
    # Workers append to the same log. Each call is one short write to a file
    # opened O_APPEND, so lines interleave whole rather than tearing.
    printf '[%s] %s%s\n' "$(date +%H:%M:%S)" "$LOG_PREFIX" "$*" | tee -a "$RUN_LOG"
  fi
}
rule() { log "------------------------------------------------------------------"; }

record() {
  # dataset, stage, status, seconds, detail
  #
  # Safe to call from parallel workers: `>>` opens the file O_APPEND and one
  # `printf` of a line this short is a single write well under PIPE_BUF, which
  # Linux will not interleave with another writer's. No lock is needed, and the
  # summary reads the file back keyed by dataset rather than by position.
  printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "${5:-}" >> "$STATUS_TSV"
}

# ---------------------------------------------------------------------------
# Config reader: single source of truth for paths
# ---------------------------------------------------------------------------
read_config() {
  # Emits paths resolved exactly as training resolves them; "-" means no source.
  python3 - "$1" <<'PY'
import sys
from pathlib import Path
from tabjepa.config import load_config, project_path, run_input_path
config = load_config(sys.argv[1])
data = config.get("data") or {}
output = config.get("output") or {}
missing = [k for k, v in (("data.metadata_path", data.get("metadata_path")),
                          ("data.csv_path", data.get("csv_path")),
                          ("output.directory", output.get("directory"))) if not v]
if missing:
    sys.exit(f"{sys.argv[1]} is missing: {', '.join(missing)}")
run = Path(sys.argv[1]).parent.parent
for key in ("csv_path", "metadata_path"):
    if Path(data[key]).is_absolute():
        data[key] = run_input_path(data[key], run)
artifact = project_path(output["directory"], config)
checkpoint = artifact / output.get("checkpoint_name", "checkpoint.pt")
source = config.get("flow_source_checkpoint")
print("\t".join(map(str, [project_path(data["metadata_path"], config),
    project_path(data["csv_path"], config), artifact, checkpoint,
    project_path(source, config) if source else "-"])))
PY
}

# ---------------------------------------------------------------------------
# Build the plan
# ---------------------------------------------------------------------------
PLAN_NAME=(); PLAN_CONFIG=(); PLAN_META=(); PLAN_CSV=()
PLAN_ARTIFACT=(); PLAN_ROWS=(); PLAN_CHECKPOINT=(); PLAN_SOURCE=()

table_lookup() {
  local want="$1" entry
  for entry in "${DATASET_TABLE[@]}"; do
    [[ "${entry%%|*}" == "$want" ]] && { printf '%s\n' "$entry"; return 0; }
  done
  return 1
}

ORDER=()
if [[ -n "$SELECTED" ]]; then
  IFS=',' read -r -a ORDER <<< "$SELECTED"
else
  ORDER=(adult california_housing bank_marketing online_shoppers magic_gamma)
fi

for name in "${ORDER[@]}"; do
  name="${name// /}"
  [[ -z "$name" ]] && continue
  for planned in "${PLAN_NAME[@]-}"; do
    if [[ "$planned" == "$name" ]]; then
      echo "Duplicate dataset '$name'" >&2; exit 2
    fi
  done
  if ! entry="$(table_lookup "$name")"; then
    echo "Unknown dataset '$name'. Known: $(printf '%s ' "${DATASET_TABLE[@]%%|*}")" >&2
    exit 2
  fi
  IFS='|' read -r _ config rows <<< "$entry"
  [[ -n "$CONFIG_SUFFIX" ]] && config="configs/${name}-${CONFIG_SUFFIX}.yaml"
  if [[ "$SMOKE" -eq 1 ]]; then
    config="${config%.yaml}-smoke.yaml"
    rows="$SMOKE_ROWS"
  fi
  [[ -n "$ROWS_OVERRIDE" ]] && rows="$ROWS_OVERRIDE"

  # Later stages use the archived config rather than a subsequently edited YAML.
  if [[ -n "$FROM_RUN" ]]; then
    config="$FROM_RUN/configs/$name.yaml"
  elif [[ "$ISOLATE_CHECKPOINTS" -eq 1 && "$STAGE" != all && "$STAGE" != train ]]; then
    config="$RUN_ROOT/configs/$name.yaml"
  fi

  if [[ ! -f "$config" ]]; then
    echo "Missing config: $config" >&2
    [[ -n "$CONFIG_SUFFIX" ]] && echo "Supplied configs use standard dataset names; omit --config-suffix unless using a custom variant." >&2
    exit 1
  fi
  if ! fields="$(read_config "$config")"; then
    echo "Could not read $config" >&2; exit 1
  fi
  IFS=$'\t' read -r meta csv artifact checkpoint source <<< "$fields"
  if [[ -n "$FROM_RUN" ]]; then
    if [[ "$STAGE" == evaluate && "$DRY_RUN" -eq 0 ]]; then
      [[ -f "$FROM_RUN/synthetic/$name.csv" ]] || { echo "Missing saved sample for $name" >&2; exit 1; }
      if [[ "$WORKER" -eq 0 && -e "$RUN_ROOT/synthetic/$name.csv" ]]; then
        echo "Choose a new --out to avoid overwriting an existing sample for $name" >&2; exit 2
      fi
      rows=saved
    fi
    artifact="$FROM_RUN/checkpoints/$name"
    checkpoint="$artifact/${CHECKPOINT_NAME:-$(basename "$checkpoint")}"
    if [[ "$DRY_RUN" -eq 0 && ! -f "$checkpoint" ]]; then
      echo "No checkpoint for $name in the source run: $checkpoint" >&2; exit 1
    fi
  elif [[ "$ISOLATE_CHECKPOINTS" -eq 1 ]]; then
    artifact="$RUN_ROOT/checkpoints/$name"
    checkpoint="$artifact/$(basename "$checkpoint")"
  fi
  [[ -f "$meta" ]] || { echo "Missing metadata for $name: $meta" >&2; exit 1; }
  [[ -f "$csv"  ]] || { echo "Missing CSV for $name: $csv" >&2; exit 1; }

  if [[ "$DRY_RUN" -eq 0 && ( "$STAGE" == all || "$STAGE" == train ) && "$source" != "-" ]]; then
    if [[ ! ( "$SKIP_EXISTING" -eq 1 && -f "$checkpoint" ) && ! -f "$source" ]]; then
      echo "Missing flow source checkpoint for $name: $source" >&2
      echo "Restore the encoder checkpoint or correct flow_source_checkpoint in $config." >&2
      exit 1
    fi
  fi
  PLAN_CHECKPOINT+=("$checkpoint"); PLAN_SOURCE+=("$source")
  PLAN_NAME+=("$name"); PLAN_CONFIG+=("$config"); PLAN_META+=("$meta")
  PLAN_CSV+=("$csv"); PLAN_ARTIFACT+=("$artifact"); PLAN_ROWS+=("$rows")
done

if [[ "${#PLAN_NAME[@]}" -eq 0 ]]; then
  echo "Nothing to run." >&2; exit 2
fi

# Create outputs only after the plan is validated. Dry runs never write files.
# Workers inherit a prepared directory: re-running this would reset status.tsv
# and re-copy configs underneath a sibling that is already training.
if [[ "$DRY_RUN" -eq 0 && "$WORKER" -eq 0 ]]; then
  mkdir -p "$RUN_ROOT"/{logs,eval,synthetic,configs} "$REPO_ROOT/artifacts/runs"
  if [[ ! -f "$STATUS_TSV" || "$STAGE" == all || "$STAGE" == train ]]; then
    printf 'dataset\tstage\tstatus\tseconds\tdetail\n' > "$STATUS_TSV"
  fi
  ln -sfn "$RUN_ROOT" "$REPO_ROOT/artifacts/runs/latest"
  printf '%s\n' "${PLAN_NAME[@]}" > "$RUN_ROOT/.plan"
  for i in "${!PLAN_NAME[@]}"; do
    if [[ -n "$FROM_RUN" && "$STAGE" == evaluate ]]; then
      cp "$FROM_RUN/synthetic/${PLAN_NAME[$i]}.csv" "$RUN_ROOT/synthetic/${PLAN_NAME[$i]}.csv"
    fi
    if [[ "$ISOLATE_CHECKPOINTS" -eq 1 && ( "$STAGE" == all || "$STAGE" == train ) ]]; then
      python3 - "${PLAN_CONFIG[$i]}" "$RUN_ROOT/configs/${PLAN_NAME[$i]}.yaml" \
        "${PLAN_ARTIFACT[$i]}" "$TRAINING_SEED" <<'PY'
import sys, yaml
from tabjepa.config import load_config, project_path
c = load_config(sys.argv[1])
for key in ("csv_path", "metadata_path"):
    c["data"][key] = str(project_path(c["data"][key], c))
if c.get("flow_source_checkpoint"):
    c["flow_source_checkpoint"] = str(project_path(c["flow_source_checkpoint"], c))
c["output"]["directory"] = sys.argv[3]
c.setdefault("training", {})["seed"] = int(sys.argv[4]) if sys.argv[4] else int(
    c.get("training", {}).get("seed", c.get("seed", 17)))
c = {k: v for k, v in c.items() if not k.startswith("_")}
with open(sys.argv[2], "w") as handle:
    yaml.safe_dump(c, handle, sort_keys=False)
PY
    elif [[ ! -f "$RUN_ROOT/configs/${PLAN_NAME[$i]}.yaml" ]]; then
      cp "${PLAN_CONFIG[$i]}" "$RUN_ROOT/configs/${PLAN_NAME[$i]}.yaml"
    fi
  done
fi

# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
if [[ "$DRY_RUN" -eq 0 && "$WORKER" -eq 0 ]]; then
MANIFEST="$RUN_ROOT/run.env"
[[ -f "$MANIFEST" ]] && MANIFEST="$RUN_ROOT/last-invocation.env"
{
  echo "timestamp=$TIMESTAMP"
  echo "host=$(hostname 2>/dev/null || echo unknown)"
  echo "repo_root=$REPO_ROOT"
  echo "git_commit=$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "git_dirty=$(test -n "$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null)" && echo yes || echo no)"
  echo "tabjepa_package=$TABJEPA_PACKAGE"
  echo "python=$(python3 --version 2>&1)"
  echo "torch=$(python3 -c 'import torch; print(torch.__version__)' 2>/dev/null || echo unavailable)"
  echo "smoke=$SMOKE"
  echo "stage=$STAGE"
  echo "config_suffix=$CONFIG_SUFFIX"
  echo "refinement_rounds=${REFINEMENT_ROUNDS:-from-config}"
  echo "device=$DEVICE"
  echo "seed=$SEED"
  echo "training_seed=${TRAINING_SEED:-from-config}"
  echo "isolate_checkpoints=$ISOLATE_CHECKPOINTS"
  echo "sampler=$REPORT_SAMPLER"
  echo "flow_steps=${FLOW_STEPS:-from-config}"
  echo "bootstrap=$BOOTSTRAP"
  echo "detection_repeats=$DETECTION_REPEATS"
  echo "from_run=${FROM_RUN:-none}"
  echo "checkpoint_name=${CHECKPOINT_NAME:-from-config}"
  echo "allow_training_overlap=$([[ -n "$ALLOW_OVERLAP" ]] && echo yes || echo no)"
  echo "datasets=${PLAN_NAME[*]}"
} > "$MANIFEST"
# Fingerprint the executed source even when the training machine has no Git metadata.
if [[ ! -f "$RUN_ROOT/source.sha256" ]]; then
  python3 - "$RUN_ROOT/source.sha256" <<'PY'
import hashlib, sys
from pathlib import Path
paths = sorted(set(Path('src').rglob('*.py')) | set(Path('scripts').glob('*.py'))
               | set(Path('scripts').glob('*.sh')) | set(Path('metadata').glob('*.yaml')))
Path(sys.argv[1]).write_text(''.join(
    f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n' for p in paths))
PY
fi
fi

if [[ "$WORKER" -eq 0 ]]; then
  log "TabJEPA-Flow benchmark run $TIMESTAMP"
  log "run directory: $RUN_ROOT"
  log "stage=$STAGE smoke=$SMOKE device=$DEVICE seed=$SEED"
  [[ -n "$FROM_RUN" ]] && log "checkpoints from: $FROM_RUN${CHECKPOINT_NAME:+ ($CHECKPOINT_NAME)}"
  [[ "${#GPUS[@]}" -gt 1 ]] && log "gpus=${GPUS[*]} (one dataset per gpu)"
  rule
  log "DATASET                CONFIG                                 ROWS"
  for i in "${!PLAN_NAME[@]}"; do
    log "${PLAN_NAME[$i]}  ${PLAN_CONFIG[$i]}  ${PLAN_ROWS[$i]}"
  done
  rule
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  log "DRY RUN -- commands only"
  for i in "${!PLAN_NAME[@]}"; do
    name="${PLAN_NAME[$i]}"
    printf '\n# %s\n' "$name"
    if [[ "$STAGE" == all || "$STAGE" == train ]]; then
      if [[ "$SKIP_EXISTING" -eq 1 && -f "${PLAN_CHECKPOINT[$i]}" ]]; then
        printf '# Reuse checkpoint: %s\n' "${PLAN_CHECKPOINT[$i]}"
      else
        command=(tabjepa-train --config "${PLAN_CONFIG[$i]}")
        [[ "$ISOLATE_CHECKPOINTS" -eq 1 ]] && command+=(--output-directory "${PLAN_ARTIFACT[$i]}")
        [[ -n "$TRAINING_SEED" ]] && command+=(--training-seed "$TRAINING_SEED")
        [[ "${PLAN_SOURCE[$i]}" != "-" ]] && command+=(--flow-from-checkpoint "${PLAN_SOURCE[$i]}")
        printf '%q ' "${command[@]}"; printf '\n'
      fi
    fi
    if [[ "$STAGE" == all || "$STAGE" == sample || "$STAGE" == postprocess ]]; then
      command=(tabjepa-sample --checkpoint "${PLAN_CHECKPOINT[$i]}" --rows "${PLAN_ROWS[$i]}"
               --output "$RUN_ROOT/synthetic/$name.csv" --device "$DEVICE" --seed "$SEED")
      [[ "$SAMPLER" == matching ]] && command+=(--sampler matching --metadata "${PLAN_META[$i]}" --source-csv "${PLAN_CSV[$i]}")
      [[ -n "$FLOW_STEPS" ]] && command+=(--flow-steps "$FLOW_STEPS")
      [[ -n "$REFINEMENT_ROUNDS" ]] && command+=(--refinement-rounds "$REFINEMENT_ROUNDS")
      printf '%q ' "${command[@]}"; printf '\n'
    fi
    if [[ "$STAGE" == all || "$STAGE" == evaluate || "$STAGE" == postprocess ]]; then
      if [[ -n "$FROM_RUN" && "$STAGE" == evaluate ]]; then
        printf '%q ' cp "$FROM_RUN/synthetic/$name.csv" "$RUN_ROOT/synthetic/$name.csv"; printf '\n'
      fi
      command=(tabjepa-evaluate --source-csv "${PLAN_CSV[$i]}" --real "${PLAN_ARTIFACT[$i]}/holdout.csv"
               --generated "$RUN_ROOT/synthetic/$name.csv" --metadata "${PLAN_META[$i]}"
               --checkpoint "${PLAN_CHECKPOINT[$i]}" --output "$RUN_ROOT/eval/$name.json" --seed "$SEED")
      [[ "$REPORT_SAMPLER" != saved ]] && command+=(--sampler "$REPORT_SAMPLER")
      command+=(--detection-repeats "$DETECTION_REPEATS")
      [[ -n "$ALLOW_OVERLAP" ]] && command+=("$ALLOW_OVERLAP")
      printf '%q ' "${command[@]}"; printf '\n'
    fi
  done
  echo
  exit 0
fi

# ---------------------------------------------------------------------------
# Summary generation. Called after every dataset so a killed run is still
# readable, and again at the end.
# ---------------------------------------------------------------------------
write_summary() {
  python3 - "$RUN_ROOT" <<'PY' || echo "(summary generation failed)" >&2
import csv, json, math, sys
from pathlib import Path

run = Path(sys.argv[1])
env = {}
env_file = run / "run.env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        if "=" in line:
            key, _, value = line.partition("=")
            env[key] = value

rows_by_dataset, order = {}, []
# Parallel workers append to status.tsv as they finish, so first-appearance order
# is completion order. `.plan` records the requested order, which keeps summary.md
# row-comparable with a sequential run of the same datasets.
planned = []
plan_file = run / ".plan"
if plan_file.exists():
    planned = [line.strip() for line in plan_file.read_text().splitlines() if line.strip()]

status_file = run / "status.tsv"
if status_file.exists():
    with status_file.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            name = row["dataset"]
            if name not in rows_by_dataset:
                rows_by_dataset[name] = {}
                order.append(name)
            # A later evaluation-only invocation did not undo training/sampling.
            # Keep the last attempted stage's outcome and duration when skipped.
            if row["status"] != "skipped" or row["stage"] not in rows_by_dataset[name]:
                rows_by_dataset[name][row["stage"]] = row


def num(value):
    return value if isinstance(value, (int, float)) else None


def fmt(value, spec="{:.4f}"):
    return spec.format(value) if isinstance(value, (int, float)) else "n/a"


if planned:
    order = [name for name in planned if name in rows_by_dataset] + [
        name for name in order if name not in planned
    ]

records = []
for name in order:
    stages = rows_by_dataset[name]
    record = {"dataset": name}
    for stage in ("train", "sample", "evaluate", "associations"):
        entry = stages.get(stage)
        record[f"{stage}_status"] = entry["status"] if entry else "skipped"
        record[f"{stage}_seconds"] = entry["seconds"] if entry else ""
    detail = (stages.get("associations") or {}).get("detail", "")
    record["retention"] = detail or ""

    payload = None
    report = run / "eval" / f"{name}.json"
    if report.exists() and record["evaluate_status"] == "ok" and record["sample_status"] in ("ok", "skipped"):
        try:
            payload = json.loads(report.read_text())
        except (json.JSONDecodeError, OSError):
            payload = None
    if payload:
        aggregate = payload.get("aggregate") or {}
        utility = payload.get("utility") or {}
        detection = payload.get("detection") or {}
        privacy = payload.get("privacy") or {}
        overview = payload.get("overview") or {}
        training = privacy.get("training") or {}
        associations = payload.get("associations") or {}
        structured = associations.get("structured") or {}
        if structured:
            record["retention"] = fmt(structured.get("retention"), "{:.1%}")
        # The numeric column whose spread is furthest from the real spread, as a
        # ratio. The aggregates cannot see this: run 20260917 scored creditcard at
        # 0.964 univariate fidelity while V28 had a 12.8x standard deviation.
        worst_ratio = None
        for column in payload.get("columns") or []:
            ratio = num(column.get("std_ratio"))
            if ratio is None or ratio < 0:
                continue
            if worst_ratio is None or ratio == 0 or (worst_ratio and abs(math.log(ratio)) > abs(math.log(worst_ratio))):
                worst_ratio = ratio
        record.update(
            worst_std_ratio=worst_ratio,
            overall=num(aggregate.get("overall_quality")),
            univariate=num(aggregate.get("univariate_fidelity")),
            associations=num(aggregate.get("association_fidelity")),
            detection_quality=num(aggregate.get("detection_quality")),
            constraint_validity=num(aggregate.get("constraint_validity")),
            roc_auc=num(detection.get("roc_auc")),
            roc_auc_mean=num((detection.get("resampled") or {}).get("roc_auc_mean")),
            roc_auc_sd=num((detection.get("resampled") or {}).get("roc_auc_sd")),
            detection_repeats=num((detection.get("resampled") or {}).get("repeats")),
            overall_resampled=num(aggregate.get("overall_quality_resampled")),
            utility_relative=num(utility.get("relative_score")),
            utility_metric=utility.get("metric"),
            real_train_score=num(utility.get("real_train_score")),
            candidate_train_score=num(utility.get("candidate_train_score")),
            real_train_rows=num(utility.get("real_train_rows")),
            candidate_train_rows=num(utility.get("candidate_train_rows")),
            utility_test_rows=num(utility.get("test_rows")),
            roc_auc_boosted=num(detection.get("roc_auc_boosted")),
            train_match_rate=num(training.get("candidate_rate")),
            train_predictor_match_rate=num((training.get("predictors") or {}).get("candidate_rate")),
            adjusted_retention=num((associations.get("bias_corrected") or {}).get("retention")),
            reference_status=(overview.get("reference") or {}).get("status"),
            exact_match_rate=num(privacy.get("exact_match_rate")),
            candidate_duplicate_rate=num(privacy.get("candidate_duplicate_row_rate")),
            real_rows=num(overview.get("real_rows")),
            candidate_rows=num(overview.get("candidate_rows")),
            warnings=" ".join(payload.get("warnings") or []),
        )
    records.append(record)

columns = [
    "dataset", "train_status", "train_seconds", "sample_status", "sample_seconds",
    "evaluate_status", "evaluate_seconds", "real_rows", "candidate_rows",
    "overall", "univariate", "associations", "detection_quality", "roc_auc",
    "utility_relative", "constraint_validity", "worst_std_ratio", "exact_match_rate",
    "candidate_duplicate_rate", "retention", "warnings",
    # Appended, so the positions of the columns above are what they always were.
    "roc_auc_mean", "roc_auc_sd", "detection_repeats", "overall_resampled",
    "utility_metric", "real_train_score", "candidate_train_score", "real_train_rows",
    "candidate_train_rows", "utility_test_rows", "roc_auc_boosted", "train_match_rate",
    "train_predictor_match_rate", "adjusted_retention", "reference_status",
]
with (run / "summary.csv").open("w", newline="") as handle:
    # Rows are rebuilt key by key from `columns` below, so no extras can reach
    # the writer and no `extrasaction` is needed.
    writer = csv.DictWriter(handle, fieldnames=columns)
    writer.writeheader()
    for record in records:
        writer.writerow({key: record.get(key, "") for key in columns})


def hms(seconds):
    try:
        total = int(float(seconds))
    except (TypeError, ValueError):
        return "-"
    return f"{total // 3600:d}h{total % 3600 // 60:02d}m{total % 60:02d}s" if total >= 3600 \
        else f"{total // 60:d}m{total % 60:02d}s"


lines = [
    f"# Benchmark run {env.get('timestamp', '?')}",
    "",
    f"- host: `{env.get('host', '?')}`  ",
    f"- commit: `{env.get('git_commit', '?')}` (dirty: {env.get('git_dirty', '?')})  ",
    f"- torch: `{env.get('torch', '?')}`  device: `{env.get('device', '?')}`  seed: `{env.get('seed', '?')}`  ",
    f"- stage: `{env.get('stage', '?')}`  smoke: `{env.get('smoke', '?')}`  ",
    f"- sampler: `{env.get('sampler', 'unknown')}`  ",
    f"- training-overlap guard overridden: **{env.get('allow_training_overlap', '?')}**",
    "",
    "## Results",
    "",
]
if env.get("from_run", "none") not in ("none", ""):
    lines[-3:-3] = [
        f"- checkpoints from: `{env['from_run']}`"
        + ("" if env.get("checkpoint_name", "from-config") == "from-config"
           else f" (`{env['checkpoint_name']}`)") + "  ",
    ]
if env.get("sampler") == "flow" and env.get("stage") != "evaluate":
    lines.insert(-3, f"- refinement rounds `{env['refinement_rounds']}`, flow steps `{env['flow_steps']}`")
# The repeated-draw columns appear only when an evaluation in this run produced them,
# so a summary regenerated for an older run keeps the table it always had.
resampled = any(isinstance(record.get("roc_auc_mean"), (int, float)) for record in records)
header = ["Dataset", "Status", "Overall", "Univariate", "Assoc", "Detect AUC"]
if resampled:
    header += ["AUC mean ± sd", "Overall (mean AUC)"]
header += ["Utility", "Constraints", "Retention", "Std ratio", "Ref rows", "Train"]
lines += [
    "| " + " | ".join(header) + " |",
    "|---|---|" + "---:|" * (len(header) - 2),
]
for record in records:
    statuses = [record.get(f"{s}_status") for s in ("train", "sample", "evaluate")]
    if all(s in ("ok", "skipped", "reused") for s in statuses):
        status = "ok"
    else:
        failed = [s for s in ("train", "sample", "evaluate")
                  if record.get(f"{s}_status") not in ("ok", "skipped", "reused")]
        status = "FAILED: " + ",".join(failed)
    steadier = ""
    if resampled:
        if isinstance(record.get("roc_auc_mean"), (int, float)):
            steadier = " {} ± {} | {} |".format(
                fmt(record.get("roc_auc_mean")), fmt(record.get("roc_auc_sd")),
                fmt(record.get("overall_resampled")))
        else:
            steadier = " n/a | n/a |"
    lines.append(
        "| `{dataset}` | {status} | {overall} | {univ} | {assoc} | {auc} |{steadier} {util} | {cons} | {ret} | {spread} | {refrows} | {train} |".format(
            dataset=record["dataset"], status=status, steadier=steadier,
            overall=fmt(record.get("overall")), univ=fmt(record.get("univariate")),
            assoc=fmt(record.get("associations")), auc=fmt(record.get("roc_auc")),
            util=fmt(record.get("utility_relative")),
            cons=fmt(record.get("constraint_validity")),
            ret=record.get("retention") or "n/a",
            spread=fmt(record.get("worst_std_ratio"), "{:.2f}x"),
            refrows=fmt(record.get("real_rows"), "{:,.0f}"),
            train=hms(record.get("train_seconds")),
        )
    )

lines += [
    "",
    "Compare retention on the same holdout. It caps each pair's retained strength at 100%",
    "for real associations above 0.2. Small holdouts can inflate apparent structure.",
    "Adjusted retention applies small-sample corrections. Std ratio shows the largest",
    "departure from 1 on a log scale. Both detector AUCs target 0.5.",
    "",
]
if resampled:
    repeats = next(int(record["detection_repeats"]) for record in records
                   if isinstance(record.get("detection_repeats"), (int, float)))
    lines += [
        f"Use **Overall (mean AUC)** for comparisons. It uses logistic AUC on {repeats} draws.",
        "Overall and Detect AUC retain the first draw. Boosted AUC uses that draw too.",
        "",
    ]
lines += [
    "## Utility and training overlap", "",
    "Real and candidate models use their own labeled training rows and the same full labeled",
    "test set. Higher balanced accuracy and lower RMSE are better. Utility is the ratio",
    "oriented so higher is better. Match rates count candidate rows found in training.",
    "",
    "| Dataset | Metric | Real fit rows | Candidate fit rows | Test rows | Real score | Candidate score | Boosted AUC | Adjusted retention | Train matches | Predictor matches |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for r in records:
    cells = [r["dataset"], r.get("utility_metric") or "n/a"]
    cells += [fmt(r.get(k), "{:,.0f}") for k in ("real_train_rows", "candidate_train_rows", "utility_test_rows")]
    cells += [fmt(r.get(k)) for k in ("real_train_score", "candidate_train_score", "roc_auc_boosted")]
    cells += [fmt(r.get(k), "{:.2%}") for k in ("adjusted_retention", "train_match_rate", "train_predictor_match_rate")]
    lines.append("| " + " | ".join(cells) + " |")
lines.append("")

problems = [r for r in records if any(
    r.get(f"{s}_status") not in ("ok", "skipped", "reused")
    for s in ("train", "sample", "evaluate"))]
if problems:
    lines += ["## Failures", ""]
    for record in problems:
        # `associations` is deliberately absent: it is non-fatal by design and a
        # table with no pair above the threshold reports nothing, which is not a
        # failure of the run.
        for stage in ("train", "sample", "evaluate"):
            state = record.get(f"{stage}_status")
            if state not in ("ok", "skipped", "reused", None):
                lines.append(
                    f"- `{record['dataset']}` failed at **{stage}** ({state}). "
                    f"Log: `logs/{record['dataset']}.log`"
                )
    lines.append("")

warned = [r for r in records if r.get("warnings")]
if warned:
    lines += ["## Evaluator warnings", ""]
    for record in warned:
        lines.append(f"- `{record['dataset']}`: {record['warnings']}")
    lines.append("")

lines += [
    "## Files", "",
    "- `summary.csv` -- the table above plus privacy screening columns, machine readable",
    "- `eval/<dataset>.json` -- full evaluation report, per column and per pair",
    "- `synthetic/<dataset>.csv` -- the generated rows that were scored",
    "- `logs/<dataset>.log` -- train/sample/evaluate output for one dataset",
    "- `status.tsv` -- per-stage status and wall clock",
    "",
]
(run / "summary.md").write_text("\n".join(lines) + "\n")
PY
}

if [[ "$WORKER" -eq 1 ]]; then
  # Only the parent writes summary.md/summary.csv. Two workers rewriting the same
  # two files from a partially-filled status.tsv would race, and the parent
  # already refreshes them while the workers run.
  write_summary() { :; }
fi

CHILD_PID=""
CURRENT_DATASET=""
CURRENT_STAGE=""
CURRENT_STARTED=0
WORKER_PIDS=()

kill_tree() {
  # A worker is a subshell running this script again, which runs tabjepa-*.
  # TERM to the subshell alone would leave the python process holding a GPU, so
  # walk the tree depth-first. `pgrep -P` is procps; without it we can still
  # signal the immediate child.
  local pid="$1" child
  if command -v pgrep >/dev/null 2>&1; then
    for child in $(pgrep -P "$pid" 2>/dev/null || true); do kill_tree "$child"; done
  fi
  kill -TERM "$pid" 2>/dev/null || true
}

on_signal() {
  # Stop the training/sampling process first. Without this the signal is only
  # handled once the foreground child exits on its own, so `kill` on a run that
  # is 20 minutes into a training stage looks like a hang.
  if [[ -n "$CHILD_PID" ]]; then
    log "!! interrupted -- stopping current step (pid $CHILD_PID)"
    kill -TERM "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
    # Record the stage that was cut off, or the summary of a killed run comes
    # out empty and says nothing about how far the run got.
    [[ -n "$CURRENT_DATASET" ]] && \
      record "$CURRENT_DATASET" "$CURRENT_STAGE" interrupted \
        "$((SECONDS - CURRENT_STARTED))" "stopped by signal"
  elif [[ "${#WORKER_PIDS[@]}" -gt 0 ]]; then
    log "!! interrupted -- stopping ${#WORKER_PIDS[@]} gpu worker(s)"
    : > "$RUN_ROOT/.stop" 2>/dev/null || true
    for pid in "${WORKER_PIDS[@]}"; do kill_tree "$pid"; done
    for pid in "${WORKER_PIDS[@]}"; do wait "$pid" 2>/dev/null || true; done
  else
    log "!! interrupted"
  fi
  write_summary || true
  log "partial results in $RUN_ROOT"
  exit 130
}
trap on_signal INT TERM

# ---------------------------------------------------------------------------
# Stage runner. Isolates failures so the loop can continue.
# ---------------------------------------------------------------------------
run_stage() {
  local dataset="$1" stage="$2" logfile="$3"; shift 3
  local started elapsed status=0

  log "  $stage: $*"
  started=$SECONDS
  CURRENT_DATASET="$dataset"; CURRENT_STAGE="$stage"; CURRENT_STARTED=$started
  # Backgrounded and waited on rather than run in the foreground, so that a
  # trapped INT/TERM is handled immediately: bash defers traps until a
  # foreground child exits, but `wait` is interruptible.
  set +e
  ${STDBUF[@]+"${STDBUF[@]}"} "$@" >> "$logfile" 2>&1 &
  CHILD_PID=$!
  wait "$CHILD_PID"
  status=$?
  set -e
  CHILD_PID=""; CURRENT_DATASET=""; CURRENT_STAGE=""
  elapsed=$((SECONDS - started))

  if [[ $status -eq 0 ]]; then
    record "$dataset" "$stage" ok "$elapsed"
    log "  $stage: ok (${elapsed}s)"
  else
    record "$dataset" "$stage" "exit-$status" "$elapsed"
    log "  $stage: FAILED (exit $status, ${elapsed}s) -- see $logfile"
  fi
  return $status
}

# ---------------------------------------------------------------------------
# Parallel dispatch: one dataset per GPU, from a shared queue
#
# Each dataset is handed to a fresh invocation of this same script with
# `--datasets <one> --worker-internal <gpu>` and CUDA_VISIBLE_DEVICES pinned, so
# the work itself runs down the identical sequential code path below and every
# number it produces is what a sequential run would have produced. A queue
# rather than a static split, because the datasets differ by two orders of
# magnitude in cost (credit-card fraud is longer than the other six combined)
# and a static split would idle a GPU for hours.
# ---------------------------------------------------------------------------
if [[ "${#GPUS[@]}" -gt 1 && "${#PLAN_NAME[@]}" -gt 1 ]]; then
  if ! command -v flock >/dev/null 2>&1; then
    log "flock not found; running sequentially on GPU ${GPUS[0]}"
    export CUDA_VISIBLE_DEVICES="${GPUS[0]}"
  else
    SELF="$SCRIPT_DIR/$(basename -- "${BASH_SOURCE[0]}")"
    QUEUE="$RUN_ROOT/.queue"
    printf '%s\n' "${PLAN_NAME[@]}" > "$QUEUE"
    : > "$QUEUE.lock"
    rm -f "$RUN_ROOT/.stop" "$RUN_ROOT/.failed"

    WORKER_ARGS=(--sampler "$SAMPLER" --out "$RUN_ROOT" --stage "$STAGE" --device "$DEVICE"
                 --seed "$SEED" --bootstrap "$BOOTSTRAP"
                 --detection-repeats "$DETECTION_REPEATS")
    [[ -n "$FROM_RUN" ]] && WORKER_ARGS+=(--from-run "$FROM_RUN")
    [[ -n "$CHECKPOINT_NAME" ]] && WORKER_ARGS+=(--checkpoint-name "$CHECKPOINT_NAME")
    [[ "$SMOKE" -eq 1 ]] && WORKER_ARGS+=(--smoke)
    [[ -n "$ROWS_OVERRIDE" ]] && WORKER_ARGS+=(--rows "$ROWS_OVERRIDE")
    [[ -n "$TRAINING_SEED" ]] && WORKER_ARGS+=(--training-seed "$TRAINING_SEED")
    [[ -n "$FLOW_STEPS" ]] && WORKER_ARGS+=(--flow-steps "$FLOW_STEPS")
    [[ -n "$CONFIG_SUFFIX" ]] && WORKER_ARGS+=(--config-suffix "$CONFIG_SUFFIX")
    [[ -n "$REFINEMENT_ROUNDS" ]] && WORKER_ARGS+=(--refinement-rounds "$REFINEMENT_ROUNDS")
    [[ "$SKIP_EXISTING" -eq 1 ]] && WORKER_ARGS+=(--skip-existing)
    [[ "$ISOLATE_CHECKPOINTS" -eq 1 ]] && WORKER_ARGS+=(--isolate-checkpoints)
    [[ -n "$ALLOW_OVERLAP" ]] && WORKER_ARGS+=(--allow-overlap)

    pop_dataset() {
      # Serialize the read-and-remove so two GPUs cannot claim one dataset.
      local claimed=""
      exec 9>>"$QUEUE.lock"
      flock 9
      if [[ -s "$QUEUE" ]]; then
        claimed="$(head -n 1 "$QUEUE")"
        tail -n +2 "$QUEUE" > "$QUEUE.rest.$$" && mv "$QUEUE.rest.$$" "$QUEUE"
      fi
      flock -u 9
      exec 9>&-
      printf '%s' "$claimed"
    }

    worker_loop() {
      local gpu="$1" dataset failures=0
      while :; do
        [[ -f "$RUN_ROOT/.stop" ]] && break
        [[ "$FAIL_FAST" -eq 1 && -f "$RUN_ROOT/.failed" ]] && break
        dataset="$(pop_dataset)"
        [[ -z "$dataset" ]] && break
        if ! CUDA_VISIBLE_DEVICES="$gpu" "$SELF" "${WORKER_ARGS[@]}" \
             --datasets "$dataset" --worker-internal "$gpu"; then
          failures=1
          : > "$RUN_ROOT/.failed"
        fi
      done
      return "$failures"
    }

    RUN_STARTED=$SECONDS
    for gpu in "${GPUS[@]}"; do
      worker_loop "$gpu" &
      WORKER_PIDS+=($!)
      log "gpu $gpu: worker started (pid ${WORKER_PIDS[-1]})"
    done

    # Keep summary.md current while the workers run, which is the same promise the
    # sequential path makes by rewriting it after every dataset. Poll on a short
    # interval so the run ends promptly, but rewrite the summary on a slower one.
    POLL=0
    while :; do
      alive=0
      for pid in "${WORKER_PIDS[@]}"; do
        kill -0 "$pid" 2>/dev/null && alive=1
      done
      [[ "$alive" -eq 0 ]] && break
      sleep 2
      POLL=$((POLL + 1))
      if (( POLL % 10 == 0 )); then write_summary || true; fi
    done

    PARALLEL_FAILED=0
    for pid in "${WORKER_PIDS[@]}"; do
      wait "$pid" || PARALLEL_FAILED=1
    done
    WORKER_PIDS=()
    rm -f "$QUEUE" "$QUEUE.lock" "$RUN_ROOT/.stop"

    rule
    write_summary
    TOTAL=$((SECONDS - RUN_STARTED))
    log "finished ${#PLAN_NAME[@]} dataset(s) on ${#GPUS[@]} gpu(s) in $((TOTAL / 3600))h$((TOTAL % 3600 / 60))m$((TOTAL % 60))s"
    if [[ "$PARALLEL_FAILED" -ne 0 || -f "$RUN_ROOT/.failed" ]]; then
      rm -f "$RUN_ROOT/.failed"
      log "one or more datasets FAILED -- see the Failures section"
      log "summary: $RUN_ROOT/summary.md"
      exit 1
    fi
    log "all datasets ok"
    log "summary: $RUN_ROOT/summary.md"
    exit 0
  fi
fi

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
FAILED=()
RUN_STARTED=$SECONDS

for i in "${!PLAN_NAME[@]}"; do
  name="${PLAN_NAME[$i]}"
  config="${PLAN_CONFIG[$i]}"
  meta="${PLAN_META[$i]}"
  artifact="${PLAN_ARTIFACT[$i]}"
  rows="${PLAN_ROWS[$i]}"
  logfile="$RUN_ROOT/logs/$name.log"
  synthetic="$RUN_ROOT/synthetic/$name.csv"
  report="$RUN_ROOT/eval/$name.json"
  checkpoint="${PLAN_CHECKPOINT[$i]}"
  source="${PLAN_SOURCE[$i]}"
  holdout="$artifact/holdout.csv"

  rule
  log "[$((i + 1))/${#PLAN_NAME[@]}] $name  (config $config, $rows rows)"
  {
    echo "=============================================================="
    echo "dataset:   $name"
    echo "config:    $config"
    echo "metadata:  $meta"
    echo "artifacts: $artifact"
    echo "rows:      $rows"
    echo "started:   $(date)"
    echo "=============================================================="
  } >> "$logfile"

  dataset_ok=1

  # -- train ---------------------------------------------------------------
  if [[ "$STAGE" == all || "$STAGE" == train ]]; then
    if [[ "$SKIP_EXISTING" -eq 1 && -f "$checkpoint" ]]; then
      log "  train: reusing existing checkpoint ($checkpoint)"
      record "$name" train reused 0
    else
      train_cmd=(tabjepa-train --config "$config")
      [[ "$ISOLATE_CHECKPOINTS" -eq 1 ]] && train_cmd+=(--output-directory "$artifact")
      [[ -n "$TRAINING_SEED" ]] && train_cmd+=(--training-seed "$TRAINING_SEED")
      [[ "$source" != "-" ]] && train_cmd+=(--flow-from-checkpoint "$source")
      if ! run_stage "$name" train "$logfile" "${train_cmd[@]}"; then
        dataset_ok=0
      fi
    fi
  else
    record "$name" train skipped 0
  fi

  # -- sample --------------------------------------------------------------
  if [[ "$dataset_ok" -eq 1 && ( "$STAGE" == all || "$STAGE" == sample || "$STAGE" == postprocess ) ]]; then
    if [[ ! -f "$checkpoint" ]]; then
      log "  sample: FAILED -- no checkpoint at $checkpoint"
      record "$name" sample no-checkpoint 0
      dataset_ok=0
    else
      sample_cmd=(tabjepa-sample --checkpoint "$checkpoint" --rows "$rows"
                  --output "$synthetic" --device "$DEVICE" --seed "$SEED")
      [[ "$SAMPLER" == matching ]] && sample_cmd+=(--sampler matching --metadata "$meta" --source-csv "${PLAN_CSV[$i]}")
      [[ -n "$FLOW_STEPS" ]] && sample_cmd+=(--flow-steps "$FLOW_STEPS")
      [[ -n "$REFINEMENT_ROUNDS" ]] && sample_cmd+=(--refinement-rounds "$REFINEMENT_ROUNDS")
      if ! run_stage "$name" sample "$logfile" "${sample_cmd[@]}"; then
        dataset_ok=0
      fi
    fi
  elif [[ "$STAGE" != all && "$STAGE" != sample && "$STAGE" != postprocess ]]; then
    record "$name" sample skipped 0
  fi

  # -- evaluate ------------------------------------------------------------
  if [[ "$dataset_ok" -eq 1 && ( "$STAGE" == all || "$STAGE" == evaluate || "$STAGE" == postprocess ) ]]; then
    if [[ ! -f "$holdout" ]]; then
      log "  evaluate: FAILED -- no holdout at $holdout (train writes it)"
      record "$name" evaluate no-holdout 0
      dataset_ok=0
    elif [[ ! -f "$synthetic" ]]; then
      log "  evaluate: FAILED -- no synthetic CSV at $synthetic"
      record "$name" evaluate no-synthetic 0
      dataset_ok=0
    else
      eval_cmd=(tabjepa-evaluate --source-csv "${PLAN_CSV[$i]}" --real "$holdout" --generated "$synthetic"
                --metadata "$meta" --checkpoint "$checkpoint" --output "$report" --seed "$SEED")
      [[ "$REPORT_SAMPLER" != saved ]] && eval_cmd+=(--sampler "$REPORT_SAMPLER")
      eval_cmd+=(--detection-repeats "$DETECTION_REPEATS")
      [[ -n "$ALLOW_OVERLAP" ]] && eval_cmd+=("$ALLOW_OVERLAP")
      if ! run_stage "$name" evaluate "$logfile" "${eval_cmd[@]}"; then
        dataset_ok=0
        # The checkpoint and synthetic CSV both exist. Reuse the exact inputs.
        log "  evaluate: rerun just this step with"
        retry_cmd=(scripts/run_benchmarks.sh --datasets "$name" --stage evaluate --out "$RUN_ROOT"
                 --seed "$SEED" --bootstrap "$BOOTSTRAP")
      [[ -n "$CONFIG_SUFFIX" ]] && retry_cmd+=(--config-suffix "$CONFIG_SUFFIX")
      [[ "$ISOLATE_CHECKPOINTS" -eq 1 ]] && retry_cmd+=(--isolate-checkpoints)
      [[ "$DETECTION_REPEATS" -ne 20 ]] && retry_cmd+=(--detection-repeats "$DETECTION_REPEATS")
      [[ "$SMOKE" -eq 1 ]] && retry_cmd+=(--smoke)
      [[ -n "$ALLOW_OVERLAP" ]] && retry_cmd+=(--allow-overlap)
      [[ -n "$FROM_RUN" ]] && retry_cmd=("${eval_cmd[@]}")
      log "    $(printf '%q ' "${retry_cmd[@]}")"
      fi
    fi
  elif [[ "$STAGE" != all && "$STAGE" != evaluate && "$STAGE" != postprocess ]]; then
    record "$name" evaluate skipped 0
  fi

  # -- association retention (non-fatal) -----------------------------------
  # The metric whole-matrix association_fidelity hides. Non-fatal on purpose:
  # it returns nothing meaningful for a table with no pair above the 0.2
  # threshold, which is the expected case for Credit Card Fraud's orthogonal
  # PCA components, and that must not mark an otherwise good dataset failed.
  if [[ "$dataset_ok" -eq 1 && "$STAGE" != train && -f "$synthetic" && -f "$holdout" && -f "scripts/association_retention.py" ]]; then
    started=$SECONDS
    set +e
    verify=()
    [[ -f "$report" && "$STAGE" != sample ]] && verify=(--verify "$report")
    retention_out="$(${STDBUF[@]+"${STDBUF[@]}"} python3 scripts/association_retention.py \
      --real "$holdout" --generated "$synthetic" --metadata "$meta" \
      --seed "$SEED" --bootstrap "$BOOTSTRAP" ${verify[@]+"${verify[@]}"} 2>&1)"
    retention_status=$?
    set -e
    printf '\n--- association retention ---\n%s\n' "$retention_out" >> "$logfile"
    if [[ $retention_status -eq 0 ]]; then
      headline="$(printf '%s\n' "$retention_out" | sed -n 's/^retention=\([0-9.]*%\).*/\1/p' | head -1)"
      record "$name" associations ok "$((SECONDS - started))" "${headline:-n/a}"
      log "  associations: retention=${headline:-n/a}"
    else
      record "$name" associations "exit-$retention_status" "$((SECONDS - started))" ""
      log "  associations: not available (see log) -- not treated as a failure"
    fi
  fi

  if [[ "$dataset_ok" -eq 0 ]]; then
    FAILED+=("$name")
    if [[ "$FAIL_FAST" -eq 1 ]]; then
      log "--fail-fast: stopping after $name"
      write_summary
      log "results in $RUN_ROOT"
      exit 1
    fi
  fi

  # Rewritten every dataset, so `cat summary.md` is useful mid-run.
  write_summary
done

write_summary
TOTAL=$((SECONDS - RUN_STARTED))
if [[ "${#FAILED[@]}" -gt 0 ]]; then
  log "FAILED: ${FAILED[*]}"
  [[ "$WORKER" -eq 0 ]] && log "summary: $RUN_ROOT/summary.md"
  exit 1
fi
if [[ "$WORKER" -eq 0 ]]; then
  rule
  log "finished ${#PLAN_NAME[@]} dataset(s) in $((TOTAL / 3600))h$((TOTAL % 3600 / 60))m$((TOTAL % 60))s"
  log "all datasets ok"
  log "summary: $RUN_ROOT/summary.md"
fi
