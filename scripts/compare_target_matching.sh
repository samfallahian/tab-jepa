#!/usr/bin/env bash
# Compare both matching modes on the same two frozen checkpoints and generation seeds.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
source_run="${1:?Usage: bash scripts/compare_target_matching.sh RUN [--gpus auto]}"
shift
if [[ ! -f "$source_run/run.json" ]]; then
  echo "Missing benchmark manifest in $source_run" >&2
  exit 1
fi
source_run="$(cd "$source_run" && pwd -P)"
dry_run=false
for arg in "$@"; do
  if [[ "$arg" == --dry-run ]]; then dry_run=true; fi
done
if "$dry_run"; then
  comparison="$root/artifacts/target-matching-preview"
else
  mkdir -p "$root/artifacts"
  comparison="$(mktemp -d "$root/artifacts/target-matching-XXXXXX")"
  echo "Comparison directory $comparison"
fi
for seed in 17 18 19; do
  for mode in vector logistic; do
    run="$comparison/$seed-$mode"
    "$root/scripts/run_benchmarks.sh" "$@" --stage postprocess --from-run "$source_run" \
      --datasets bank_marketing,online_shoppers --target-matching "$mode" --seed "$seed" \
      --out "$run"
    if ! "$dry_run"; then
      if [[ ! -f "$comparison/summary.csv" ]]; then
        head -n 1 "$run/summary.csv" > "$comparison/summary.csv"
      fi
      tail -n +2 "$run/summary.csv" >> "$comparison/summary.csv"
    fi
  done
done
if ! "$dry_run"; then
  echo "Paired results $comparison/summary.csv"
  cat "$comparison/summary.csv"
fi
